---
title: "07 - ANN Search and Vector Indexing"
tags: [interviews, retrieval, ann, vector-search, hnsw, product-quantization, faiss, diskann]
---

# 07. ANN search and vector indexing

[Contents](../README.md) | [Previous: Bi-encoders and contrastive learning](./06_bi_encoders_and_contrastive_learning.md) | [Next: Cross-encoders, late interaction and distillation](./08_cross_encoders_late_interaction_and_distillation.md)

> *An index is a bet about which queries you will ask; recall is how you find out whether you won.*

## Why this matters at Staff and Principal level

Every dense retriever, every two-tower candidate generator and every RAG pipeline ends in an approximate nearest neighbour index. The model team optimises embeddings with exact dot products in a notebook; production serves them through a graph or quantised index that silently loses 2 to 10% of the true neighbours, behaves differently under filters, degrades with deletes, and costs more in memory than the GPUs that trained the model. A Staff engineer must be able to choose and tune an index from first principles, quantify the recall, latency and memory trade-offs with numbers, and debug the interaction between embedding geometry and index structure.

At Principal level the questions become economic and architectural: should we serve a billion vectors from RAM, SSD or GPU; buy a vector database or build on a library; how do we re-index when the model changes every month; how do we handle multi-tenant filtering at scale; and how do we make sure the index never becomes the hidden ceiling on retrieval quality.

Where senior candidates plateau: they know "HNSW is good" and that "PQ compresses vectors", but cannot explain why HNSW recall drops on filtered queries, what efSearch does to the latency curve, why PQ hurts inner-product search on unnormalised vectors, or how to benchmark honestly. They quote QPS numbers without recall, or recall without the query distribution.

## Level calibration

| Dimension | Senior | Staff | Principal |
|---|---|---|---|
| Mechanism depth | Knows IVF, PQ, HNSW at a high level | Explains construction and search algorithms, complexity, parameter effects, quantisation error | Reasons about index families against workload shape, hardware and cost over years |
| Quantitative reasoning | Rough memory estimates | Memory, latency and recall numbers for concrete configurations; sharding math | Total cost of ownership across RAM, SSD and GPU; capacity planning for growth |
| Production judgement | Uses a library with defaults | Filtering, updates, deletes, freshness, re-indexing, monitoring recall in production | Build vs buy, platform strategy, multi-tenancy, migration with model changes |
| Evaluation | Recall@k on a benchmark | Recall-QPS-memory frontiers on in-distribution queries with honest baselines | Ties index recall to end-to-end business metrics and sets organisation-wide SLOs |

## Primer: what you must own

This primer covers approximate nearest neighbour (ANN) search: how a system finds the closest vectors to a query among millions or billions of embeddings in a few milliseconds. It starts with why exact search is too slow and how different similarity measures relate to each other, then walks through the main index families (partitioning, quantisation, graphs, disk and GPU indexes). The later sections cover the production problems: filters, updates, memory budgets, sharding, benchmarking and drift. Each section opens with the idea in one sentence, builds intuition with a small example, and only then gives the formulas.

### 1. The problem, and why we accept approximate answers

**The idea in one sentence.** Finding the true top-$k$ closest vectors means comparing the query with every vector in the database, which is far too slow at large scale, so we accept an index that finds *most* of the true neighbours much faster.

**Building intuition.** Imagine a library with a billion books and no catalogue. To find the ten books most similar to the one in your hand, you would have to open every single book. An index is a catalogue: it lets you walk to a few shelves and look only there. You might occasionally miss a good book sitting on the wrong shelf, but you finish in seconds rather than years.

Now the numbers. We have a database $X = \{x_1, \dots, x_N\} \subset \mathbb{R}^d$ and a query $q$. Here $N$ is the number of stored vectors, $d$ is their dimension, and each $x_i$ is one item embedding. We want the $k$ items that maximise similarity (inner product or cosine) or minimise L2 (Euclidean) distance to $q$.

Exact search, often called brute force or "flat" search, computes the score of $q$ against all $N$ vectors. Each score costs about $d$ multiply-adds, so the cost per query is $O(Nd)$.

Take $N = 10^9$ and $d = 256$:

- Work per query: $10^9 \times 256 = 2.56 \times 10^{11}$, about $2.6 \times 10^{11}$ multiply-adds.
- Storage: each float32 vector is $256 \times 4 = 1{,}024$ bytes, so the database is about 1 TB. That does not even fit on one GPU.
- Time: about 0.1 to 0.5 seconds per query on a high-end GPU, because the search is limited by how fast memory can be read (memory bandwidth), not by arithmetic.

Half a second per query is unacceptable for an online service handling thousands of queries per second.

**When exact search is still the right tool.** Brute force is not obsolete. It is the right choice:

- for small $N$, up to roughly $10^5$ to $10^6$ vectors on CPU with batched BLAS (optimised matrix-multiply libraries), and more on GPU;
- for generating **ground truth**, the true neighbours used to measure an approximate index;
- for **re-scoring a shortlist**, where an index returns, say, 1,000 candidates and you compute exact scores on just those.

Everything else is approximate.

The diagram below shows the decision in its simplest form.

```mermaid
flowchart TD
    A[Need top-k nearest vectors] --> B[How large is the corpus]
    B -->|up to about 1M on CPU| C[Exact brute force search]
    B -->|much larger| D[Approximate index]
    D --> E[Shortlist of candidates]
    E --> F[Exact re-scoring of shortlist]
    C --> G[Top-k results]
    F --> G
```

**Measuring quality: recall@k.** An ANN index is judged by how many of the true neighbours it finds:

$$
\text{Recall@}k = \frac{|\text{ANN}_k(q) \cap \text{Exact}_k(q)|}{k}
$$

Here $\text{ANN}_k(q)$ is the set of $k$ results the index returns for query $q$, $\text{Exact}_k(q)$ is the set of the true $k$ nearest neighbours from brute force, and $|\cdot|$ counts the items in a set. The number is averaged over many queries.

A worked example: with $k = 10$, the index returns 10 items, and 9 of them are in the exact top 10. Recall@10 for this query is $9/10 = 0.9$. If a second query scores $10/10$, the average over the two is 0.95.

**A common confusion.** Recall@k here is measured against the exact neighbours *in the embedding space*, not against what is actually relevant to the user. A 95% recall@100 index loses 5 of the true top-100. Whether that matters depends on how many of those 5 were relevant, and whether the reranker downstream would have promoted them. An embedding model with mediocre quality makes perfect ANN recall pointless; a strong reranker may be very sensitive to missed items. Always connect ANN recall back to the downstream metric.

### 2. Similarity reductions: MIPS, cosine and L2

**The idea in one sentence.** Cosine similarity, inner product and Euclidean distance can be converted into one another with simple tricks, so one index type can serve several similarity measures.

**Building intuition.** Many indexes were designed for one job: find the nearest point by Euclidean (L2) distance. Models, however, are trained with cosine similarity or with a raw dot product. Rather than building a separate index for each measure, we reshape the vectors so that "nearest by L2" gives the same ranking as "highest by our measure". Think of it as converting currencies before comparing prices.

**Cosine to inner product.** Normalise every vector to length 1. Then

$$
\cos(q, x) = q^\top x
$$

Here $q^\top x$ is the inner (dot) product of the query and the item. Because both have length 1, the usual division by their lengths disappears.

**Cosine to L2.** For unit vectors,

$$
\|q - x\|^2 = 2 - 2\, q^\top x
$$

Here $\|q - x\|^2$ is the squared Euclidean distance. It shrinks as $q^\top x$ grows, so the nearest item in L2 is exactly the item with maximal inner product. For example, if $q^\top x = 0.8$, the squared distance is $2 - 1.6 = 0.4$; if $q^\top x = 0.5$, it is $1.0$. Higher similarity, smaller distance.

**MIPS to L2 (Bachrach et al., 2014).** MIPS means maximum inner product search: finding the item with the largest $q^\top x$ when vectors are *not* normalised. Inner product is not a metric. It has no triangle inequality, and a vector $x$ may not even be its own nearest neighbour (a longer vector pointing the same way scores higher against $x$ than $x$ does). This breaks assumptions many indexes rely on.

The fix adds one coordinate. Let $M = \max_i \|x_i\|$ be the largest item norm. Augment each item and the query:

$$
\tilde x_i = \left[x_i;\ \sqrt{M^2 - \|x_i\|^2}\right], \qquad \tilde q = [q;\ 0].
$$

Here $[a; b]$ means "append $b$ as an extra coordinate to $a$", $\tilde x_i$ is the augmented item, and $\tilde q$ is the augmented query with a zero in the new slot.

Step by step, the squared distance becomes:

1. $\|\tilde q - \tilde x_i\|^2 = \|q - x_i\|^2 + \left(0 - \sqrt{M^2 - \|x_i\|^2}\right)^2$.
2. Expand the first term: $\|q\|^2 + \|x_i\|^2 - 2 q^\top x_i$. The second term is $M^2 - \|x_i\|^2$.
3. Add them: the $\|x_i\|^2$ terms cancel, leaving

$$
\|\tilde q - \tilde x_i\|^2 = \|q\|^2 + M^2 - 2 q^\top x_i
$$

Since $\|q\|^2 + M^2$ is the same for every item for a given query, minimising L2 distance is the same as maximising inner product. All augmented items have norm exactly $M$.

**A worked example.** Items $x_1 = (1, 0)$ with norm 1 and $x_2 = (2, 2)$ with norm $\sqrt{8} \approx 2.83$. So $M^2 = 8$. Augmented: $\tilde x_1 = (1, 0, \sqrt{7}) \approx (1, 0, 2.65)$ and $\tilde x_2 = (2, 2, 0)$. Query $q = (1, 1)$, so $\tilde q = (1, 1, 0)$ and $\|q\|^2 = 2$.

| Item | Inner product $q^\top x$ | Squared distance after augmentation |
|---|---|---|
| $x_1$ | 1 | $2 + 8 - 2 = 8$ |
| $x_2$ | 4 | $2 + 8 - 8 = 2$ |

Direct check for $x_2$: $(1-2)^2 + (1-2)^2 + 0 = 2$. The item with the highest inner product is now the nearest in L2.

**The caveat.** If norms vary widely, most items are much shorter than $M$ and get a large extra coordinate. The geometry is then dominated by that one coordinate, which hurts index quality. **Norm-range partitioning** helps: group items by norm, and index each group separately so that within a group $M$ is close to every item's norm.

**Folding a bias into MIPS.** To rank by $q^\top x + b(x)$, where $b(x)$ is a per-item bias such as a popularity score, append $b(x)$ to $x$ and append 1 to $q$. The inner product of the extended vectors is exactly $q^\top x + 1 \cdot b(x)$.

The diagram below summarises which conversion to use.

```mermaid
flowchart TD
    A[How was the model trained] -->|cosine| B[Normalise all vectors]
    B --> C[Inner product or L2 index]
    A -->|raw dot product| D[Norms carry signal such as popularity]
    D --> E[Native MIPS index: ScaNN, FAISS inner product]
    D --> F[MIPS to L2 augmentation]
    F --> G[Norm-range partitioning if norms vary widely]
    E --> H[Test recall carefully]
    G --> H
```

**In practice.** If the model is trained with cosine, normalise and use inner product. If it is trained with an unnormalised dot product (common in recommendation, where norms encode popularity, see [Chapter 2](./02_linear_algebra_optimization_and_information_theory.md)), use an index that supports MIPS natively (ScaNN, or FAISS with the inner-product metric) or the reduction above. Either way, test recall carefully, because graph indexes built for L2 can behave poorly on MIPS.

### 3. Partition-based indexes: IVF

**The idea in one sentence.** An inverted file index (IVF) groups vectors into clusters ahead of time, and at query time scans only the few clusters closest to the query.

**Building intuition.** Think of a post office sorting letters into regional bins. To find letters addressed near a given street, you do not search every bin; you look in the bin for that region, plus a couple of neighbouring bins in case the street sits on a border. IVF does the same thing with vectors.

**How it works.**

1. **Build.** Run k-means on the database (or a sample of it) to get $n_{\text{list}}$ centroids. Each centroid is the centre of one cluster.
2. **Assign.** Put every vector in the list (bin) of its nearest centroid. The lists are the "inverted file".
3. **Query.** Compute the distance from the query to all centroids (the coarse step), pick the $n_{\text{probe}}$ nearest lists, and scan every vector in those lists (the fine step).

```mermaid
flowchart LR
    Q[Query vector] --> C[Compare with all centroids]
    C --> P[Pick nprobe nearest lists]
    P --> S[Scan vectors in those lists]
    S --> K[Keep best k]
    subgraph Offline
        KM[k-means on sample] --> L[Assign each vector to nearest centroid list]
    end
    L --> P
```

**The cost formula.** If lists are balanced, each holds $N / n_{\text{list}}$ vectors. The cost per query is

$$
\text{cost} = n_{\text{list}} \cdot d + n_{\text{probe}} \cdot \frac{N}{n_{\text{list}}} \cdot d
$$

Here the first term is the coarse step (one distance per centroid, each costing $d$ operations), and the second is the fine step ($n_{\text{probe}}$ lists, each of size $N / n_{\text{list}}$).

**Choosing $n_{\text{list}}$.** More lists make the coarse step dearer but the fine step cheaper. To find the balance, hold $n_{\text{probe}}$ fixed, differentiate with respect to $n_{\text{list}}$, and set the result to zero:

$$
d - \frac{n_{\text{probe}} N d}{n_{\text{list}}^2} = 0 \quad \Rightarrow \quad n_{\text{list}} \approx \sqrt{n_{\text{probe}} N}
$$

At this point the two terms are equal. The common heuristic is $n_{\text{list}}$ between $\sqrt{N}$ and $16\sqrt{N}$. FAISS guidance is 65k to 262k lists for 1B vectors. With that many centroids, the coarse search itself becomes expensive, so it is often accelerated by a small HNSW graph (Section 6) over the centroids.

**A worked example.** Take $N = 10^6$, $d = 128$ and $n_{\text{probe}} = 10$. Then $n_{\text{list}} \approx \sqrt{10 \times 10^6} \approx 3{,}162$, and each list holds about $10^6 / 3{,}162 \approx 316$ vectors.

- Coarse: $3{,}162 \times 128 \approx 405{,}000$ operations.
- Fine: $10 \times 316 \times 128 \approx 405{,}000$ operations.
- Total: about $810{,}000$, compared with $10^6 \times 128 = 1.28 \times 10^8$ for brute force. That is roughly 160 times less work.

**What controls recall.** Recall depends on $n_{\text{probe}}$. A true nearest neighbour that sits near a cluster boundary may have been assigned to an adjacent list, so probing only one list misses it. Typically, probing 1% to 5% of lists gives 90 to 95% recall@10, though this is data-dependent.

**List imbalance.** k-means on skewed data produces a few giant lists. Any query that probes one of them scans far more vectors than average, which shows up as tail latency (slow p99). Balanced k-means, or splitting large lists, helps.

**Strengths and weaknesses.**

| Strengths | Weaknesses |
|---|---|
| Simple and cheap to build | Centroids go stale as the data distribution drifts |
| Natural for GPUs and for sharding, since each list is a contiguous block of memory | Boundary effects mean many probes are needed for high recall |
| Easy insertion: assign the new vector to its nearest centroid | Skewed data creates giant lists and tail latency |

### 4. Product quantisation and fast distance tables

**The idea in one sentence.** Product quantisation (PQ) compresses each vector into a few bytes by chopping it into pieces and replacing each piece with the id of its nearest "prototype", and distances to compressed vectors are then computed with table lookups.

**Building intuition.** Imagine describing a person by four features: hair, eyes, height, build. Instead of storing exact measurements, you keep a catalogue of 256 typical hairstyles, 256 typical eye shapes, and so on, and store only four catalogue numbers. You lose some detail, but you can describe billions of people in four bytes each. Because the catalogues are independent, the four numbers can describe $256^4 \approx 4.3$ billion combinations.

**Product quantisation (Jégou et al., 2011).**

1. Split each vector into $m$ subvectors of dimension $d/m$.
2. In each of the $m$ subspaces, run k-means with $k^* = 256$ centroids. Each subspace has its own small codebook.
3. Encode each subvector as one byte: the id of its nearest centroid.

A vector then costs $m$ bytes. For $d = 256$ and $m = 32$, each subvector has 8 dimensions and the code is 32 bytes, against $256 \times 4 = 1{,}024$ bytes in float32: a 32x compression.

**Asymmetric distance computation (ADC).** The database is compressed, but the query stays uncompressed ("asymmetric"). For each subspace $j$ and centroid $c$, precompute a lookup table:

$$
T[j][c] = \|q^{(j)} - \mu_c^{(j)}\|^2
$$

Here $q^{(j)}$ is the $j$-th piece of the query, $\mu_c^{(j)}$ is centroid $c$ in subspace $j$, and $T$ has $m \times 256$ entries. For inner product, use $T[j][c] = q^{(j)\top}\mu_c^{(j)}$ instead. The distance to an encoded vector is then

$$
\hat d(q, x) = \sum_{j=1}^m T[j][\text{code}_j]
$$

Here $\text{code}_j$ is the byte stored for subspace $j$ of vector $x$. That is just $m$ table lookups and adds, with no floating-point work over the full dimension. For $m = 32$ the table has $32 \times 256 = 8{,}192$ entries, computed once per query and reused for every database vector.

**A tiny worked example.** Let $d = 4$, $m = 2$ and, to keep it small, two centroids per subspace. Query $q = (1, 0, 2, 1)$, so $q^{(1)} = (1, 0)$ and $q^{(2)} = (2, 1)$.

| Subspace | Centroid 0 | Distance to query piece | Centroid 1 | Distance to query piece |
|---|---|---|---|---|
| 1 | $(1, 0)$ | 0 | $(0, 1)$ | 2 |
| 2 | $(2, 2)$ | 1 | $(0, 0)$ | 5 |

A database vector with code $(0, 0)$ has approximate distance $0 + 1 = 1$. One with code $(1, 1)$ has $2 + 5 = 7$. No vector was decompressed.

**Fast-scan.** With 4-bit codes (16 centroids per subspace), a whole table row fits in a SIMD register, and the lookups run as register shuffles (fast-scan, as in FAISS and ScaNN). Scanning then reaches billions of codes per second per core.

**IVF-PQ.** IVF and PQ combine naturally. Instead of encoding $x$ itself, encode the residual $x - c(x)$, where $c(x)$ is the coarse IVF centroid of $x$. Residuals have smaller variance than raw vectors, so the same number of bytes gives lower PQ error. This is the classic billion-scale configuration (for example IVF262144, PQ32: 262,144 lists and 32-byte codes), typically followed by **re-ranking** the shortlist with full-precision vectors (or finer codes) to recover recall.

The diagram below shows the IVF-PQ query path.

```mermaid
flowchart LR
    Q[Query] --> C[Coarse search over centroids]
    C --> L[Selected lists of PQ codes]
    Q --> T[Build lookup tables per subspace]
    T --> A[ADC scan: m lookups per code]
    L --> A
    A --> S[Shortlist, for example 1000]
    S --> R[Re-rank with full precision vectors]
    R --> K[Final top-k]
```

### 5. Better quantisers: OPQ, ScaNN and scalar quantisation

**The idea in one sentence.** Plain PQ can be improved by rotating the data first (OPQ), by caring more about the errors that actually change rankings (ScaNN), or replaced by simpler per-dimension compression (scalar and binary quantisation).

**OPQ (Ge et al., 2013).** PQ assumes each subspace deserves the same number of bits. Learned embeddings often have a few high-variance dimensions; if those all land in one subspace, that subspace is badly quantised while others waste their codebook. OPQ learns a rotation $R$, applied before PQ, that balances variance across subspaces and decorrelates them. Here $R$ is an orthogonal matrix, so it changes coordinates without changing distances. The result is lower quantisation error at the same code size.

**Quantisation error and inner product.** For MIPS, the score error caused by quantising $x$ to $\hat x$ is

$$
q^\top x - q^\top \hat x = q^\top (x - \hat x)
$$

Here $\hat x$ is the reconstructed (quantised) vector. The key observation: for pairs that score highly, $q$ points roughly along $x$. So error *parallel* to $x$ shifts the score a lot, while error *orthogonal* to $x$ barely changes it.

**Building intuition with numbers.** Let $x = (1, 0)$ and a high-scoring query $q = (1, 0)$. Consider two quantisations with the same reconstruction error of size 0.1:

| Residual $r = x - \hat x$ | Direction | Score error $q^\top r$ |
|---|---|---|
| $(0.1, 0)$ | parallel to $x$ | 0.1 |
| $(0, 0.1)$ | orthogonal to $x$ | 0 |

Plain PQ treats these as equally bad. For ranking top candidates, the first is far worse.

**ScaNN's anisotropic quantisation (Guo et al., 2020)** penalises the parallel component of the residual more heavily:

$$
\ell(x, \hat x) = h_{\parallel} \, \|r_{\parallel}\|^2 + h_{\perp} \, \|r_{\perp}\|^2, \qquad r = x - \hat x, \quad h_\parallel > h_\perp,
$$

Here $r_\parallel$ is the component of the residual $r$ along $x$, $r_\perp$ is the remaining component orthogonal to $x$, and $h_\parallel$ and $h_\perp$ are weights with $h_\parallel$ larger. Minimising this loss instead of plain reconstruction error gives notably better MIPS recall at equal code size. ScaNN topped ann-benchmarks for inner-product datasets when it was published.

**Scalar quantisation.** Instead of learned codebooks, compress each dimension independently.

- **int8**: store each dimension as an 8-bit integer using a per-dimension range (minimum and maximum). That is 4x compression against float32 with a small recall loss.
- **Binary quantisation**: keep only the sign, 1 bit per dimension, for 32x compression. Distance becomes Hamming distance (count of differing bits), computed with the CPU popcount instruction. On its own, recall is poor, but it is excellent as a first-pass filter followed by re-scoring, particularly for high-dimensional embeddings. For $d = 256$, a binary code is just 32 bytes.

| Method | Bytes per 256-d vector | Learned? | Typical role |
|---|---|---|---|
| float32 | 1,024 | No | Ground truth, re-scoring |
| int8 scalar | 256 | Per-dimension ranges | Main index with small loss |
| PQ, m = 32 | 32 | Codebooks | Billion-scale in-RAM scan |
| OPQ, m = 32 | 32 | Rotation plus codebooks | Same as PQ, lower error |
| ScaNN anisotropic | similar to PQ | Score-aware codebooks | MIPS workloads |
| Binary | 32 | No | First-pass filter, then re-score |

**Rule of thumb.** Compare methods at equal bytes per vector, never at different budgets. And always include a re-scoring step with higher-precision vectors kept in RAM or on SSD. Compression finds the right neighbourhood; re-scoring puts the final order right.

### 6. Graph-based indexes: HNSW

**The idea in one sentence.** HNSW links every vector to a handful of nearby vectors and searches by repeatedly hopping to whichever neighbour is closer to the query, using sparse upper layers as express lanes to cover long distances quickly.

**Building intuition.** Think of travelling to a small village in another country. You take a flight to the nearest major airport, then a train to the nearest town, then a bus to the village. Each layer of transport covers shorter distances with more stops. HNSW layers work the same way: the top layer has a few nodes with long links, and the bottom layer contains every vector with short local links.

**Navigable small world graphs.** A navigable small world (NSW) graph connects each vector to near neighbours plus some long-range links. **Greedy search** starts at some node and moves to whichever neighbour is closest to the query, stopping when no neighbour is closer.

**HNSW (Malkov and Yashunin, 2016/2018)** adds a hierarchy. Each element is assigned a maximum layer

$$
l = \lfloor -\ln(U) \cdot m_L \rfloor, \qquad U \sim \text{Uniform}(0,1), \quad m_L = 1/\ln M
$$

Here $l$ is the highest layer the element appears in, $\lfloor \cdot \rfloor$ rounds down, $U$ is a uniform random number, $M$ is the target number of neighbours per node, and $m_L$ is a normalisation constant. Layer populations shrink exponentially. Upper layers are sparse "express lanes"; layer 0 contains everything.

**A worked example.** With $M = 16$, $m_L = 1/\ln 16 \approx 0.361$. An element reaches layer 1 or above when $-\ln(U) \cdot m_L \ge 1$, that is when $U \le e^{-1/m_L} = e^{-\ln 16} = 1/16$. So each layer holds about $1/16$ of the layer below. For $N = 10^6$: layer 0 has 1,000,000 nodes, layer 1 about 62,500, layer 2 about 3,900, layer 3 about 244, layer 4 about 15, and layer 5 about 1.

**Search.** Start at the entry point in the top layer and greedy-search to the closest node. Use it as the starting point one layer down, and repeat. At layer 0, run a best-first beam search with a dynamic candidate list of size $\text{efSearch}$, and return the best $k$. This requires $\text{efSearch} \ge k$.

```mermaid
flowchart TD
    E[Entry point in top layer] --> G2[Greedy hops in layer 2]
    G2 --> G1[Greedy hops in layer 1]
    G1 --> B0[Beam search in layer 0 with efSearch candidates]
    B0 --> K[Return best k]
```

**Construction.** Insert elements one by one:

1. Search from the top to find $\text{efConstruction}$ candidates at each layer where the new element lives.
2. Choose up to $M$ neighbours with a **heuristic** that favours diversity: a candidate is kept only if it is closer to the new element than to any already-selected neighbour. This preserves connectivity across clusters, because it avoids spending all $M$ edges on one tight cluster.
3. Connect bidirectionally.
4. Prune neighbours' lists that now exceed $M_{\max}$ ($2M$ at layer 0).

**Parameters.**

| Parameter | Typical range | What it does | Cost of raising it |
|---|---|---|---|
| $M$ | 16 to 64 | Out-degree. Improves recall in high-recall regimes and for high intrinsic dimension | Memory, about $2M \times 4$ bytes per vector at layer 0 for int32 ids plus small upper layers; slower build |
| $\text{efConstruction}$ | 100 to 500 | Build-time beam width; better graph quality | Slower build; beyond a point no gain |
| $\text{efSearch}$ | $k$ to several hundred | Query-time beam; the main recall-latency knob, tunable per query | Higher latency |

**Complexity.** Empirical search cost is roughly $O(\log N)$ hops times $O(M \cdot \text{efSearch})$ distance computations. Construction is roughly $O(N \log N)$.

**Memory.** HNSW stores the full vectors plus the graph. For 1B vectors of 256 dimensions in float32 with $M = 32$: vectors take $10^9 \times 1{,}024$ bytes, about 1,024 GB, and the layer-0 graph takes $10^9 \times 64 \times 4$ bytes, about 256 GB. HNSW is the default in-memory index for up to about 100M to a few hundred million vectors per machine-class host. Beyond that, memory forces quantisation, disk or sharding.

**Weaknesses.**

- Memory-hungry: it needs vectors in RAM to compute distances (though HNSW over PQ or SQ codes exists).
- Random memory access, which is cache-unfriendly.
- Slow construction at billion scale.
- Deletes are awkward: mark-and-skip, then rebuild or repair.
- Degraded performance under restrictive filters: if filtering happens inside the loop, the traversal only visits nodes that pass, which breaks connectivity (Section 9).

### 7. Disk-based indexes: DiskANN and Vamana

**The idea in one sentence.** DiskANN serves a billion-vector index from one machine by keeping only compressed vectors in RAM and putting the graph and full vectors on SSD, laid out so that each hop costs a single disk read.

**Building intuition.** RAM is fast and expensive; NVMe SSDs are slower but far cheaper per gigabyte. A random SSD read takes on the order of a hundred microseconds, against roughly a hundred nanoseconds for RAM. So a disk-based graph must reach the answer in as few hops as possible, and must get everything it needs from each hop in one read. DiskANN (Subramanya et al., 2019) is designed around exactly those two goals.

**Components.**

- **Vamana graph.** A single-layer graph (no hierarchy) with out-degree bound $R$ (for example 64), built by iterative greedy search plus **robust pruning** with a parameter $\alpha \ge 1$.
- **In memory.** PQ-compressed vectors (for example 32 bytes each) used for approximate distances during traversal.
- **On SSD.** Full-precision vectors co-located with each node's neighbour list in a 4 KB-aligned block, so one random read returns both the neighbours and the exact vector for re-ranking.
- **Search.** Beam search with beam width $W$, issuing $W$ parallel SSD reads per hop. Typical 1B-point queries take a few milliseconds at 95%+ recall@10 with about 64 GB of RAM.

**Robust pruning.** When choosing neighbours for node $p$, a candidate $p'$ is removed if there is an already-selected neighbour $p^*$ with

$$
\alpha \cdot d(p^*, p') \le d(p, p')
$$

Here $d(\cdot, \cdot)$ is the distance, $p$ is the node whose edges we are choosing, $p'$ is the candidate, and $p^*$ is a neighbour already kept. In words: drop $p'$ if some kept neighbour already "covers" it, being clearly closer to $p'$ than $p$ is. With $\alpha = 1$ this is the HNSW diversity heuristic. With $\alpha > 1$ (for example 1.2), the condition is harder to satisfy, so fewer candidates are pruned and more long edges survive. Longer edges shorten search paths (fewer hops), which is crucial when each hop is an SSD read.

**A worked example.** Suppose $d(p, p') = 10$.

| $d(p^*, p')$ | Test with $\alpha = 1$ | Test with $\alpha = 1.2$ |
|---|---|---|
| 7 | $7 \le 10$, prune | $8.4 \le 10$, prune |
| 9 | $9 \le 10$, prune | $10.8 > 10$, keep |

The edge to $p'$ survives only with the larger $\alpha$: it is a long edge that the stricter rule would have discarded.

The diagram below shows where each piece lives and how one hop works.

```mermaid
flowchart LR
    subgraph RAM
        PQ[PQ codes, about 32 bytes per vector]
    end
    subgraph SSD
        BLK[4 KB block per node: full vector plus neighbour list]
    end
    Q[Query] --> BEAM[Beam of W best candidates]
    BEAM -->|W parallel reads| BLK
    BLK -->|neighbour ids| PQ
    PQ -->|approximate distances| BEAM
    BLK -->|exact vector| RR[Re-rank final candidates]
```

**Variants.** FreshDiskANN adds streaming inserts and deletes with a small in-memory index and periodic merges. Filtered-DiskANN builds label-aware graphs for filtered search.

**When to use it.** DiskANN is the reference design when RAM cost dominates and latencies of a few milliseconds are acceptable.

### 8. GPU search

**The idea in one sentence.** GPUs are superb at dense, regular computation such as brute force and IVF scans, and with GPU-specific graph designs like CAGRA they also handle graph search at very high throughput.

**Building intuition.** A GPU is like a factory with thousands of workers who must all do the same step at the same time. Scanning a contiguous list of vectors suits them perfectly. Graph traversal, where each worker jumps to an unpredictable memory address, historically suited them poorly because the workers wait on scattered memory reads.

**What runs well on GPUs.**

- Brute force for millions of vectors with batched queries.
- FAISS GPU IVF-PQ and IVF-flat.
- **CAGRA** (Ootomo et al., 2023, in NVIDIA RAFT/cuVS). It builds a fixed out-degree graph optimised for GPU parallelism, with warp-level parallel traversal and no hierarchy. It reports large throughput gains over CPU HNSW at batch sizes from one to thousands.

**Where GPU indexes shine.** High-throughput batch workloads, such as offline candidate generation for all users, embedding deduplication, and ANCE-style negative mining (see [Chapter 6](./06_bi_encoders_and_contrastive_learning.md)). Also online serving when QPS is very high.

**Constraints.**

- GPU memory: 80 GB of HBM holds about 300M 256-d int8 vectors without overhead ($80 \times 10^9 / 256 \approx 312$ million).
- Cost per GPU.
- Batching latency for online traffic: waiting to fill a batch adds delay.

**A common pattern.** Build graphs on GPU, because CAGRA build is much faster than HNSW build, then serve on CPU, because CAGRA graphs can be converted to HNSW format.

### 9. Filtered search

**The idea in one sentence.** Real queries come with constraints, and the best way to apply a filter depends on its selectivity: the fraction of items that pass it.

**Building intuition.** Real queries carry constraints: language, region, in-stock, user permissions, tenant id, price range. Picture searching for "running shoes" restricted to one small boutique's catalogue. If only 50 items pass the filter, just score those 50 directly. If 90% of the catalogue passes, search normally and throw away the few that fail. The hard case is in between.

Define selectivity $s$ as the fraction of the corpus passing the filter. Three strategies exist.

**1. Pre-filtering.** Compute the set of items passing the filter, then run exact search over them (or search a dedicated sub-index). This is exact and efficient when the filter is very selective (the passing set is small, for example below about 0.1% to 1% of a large corpus). It is terrible when the filter is broad, because you end up brute-forcing a huge set.

**2. Post-filtering.** Run ANN search for $k' > k$ results, then drop the ones that fail. It is simple and works when $s$ is high. The expected number of passing results is

$$
\mathbb{E}[\text{passing}] = k' s \quad \Rightarrow \quad k' \approx k / s
$$

Here $k'$ is how many results you ask the index for, $k$ is how many you need, and $s$ is the selectivity. At $s = 0.01$ and $k = 100$, you need $k' = 100 / 0.01 = 10{,}000$. HNSW at that depth is slow and may not even find enough. The failure mode is empty or short result lists for restrictive filters.

**3. In-filter (filtered traversal).** Traverse the graph or lists but admit only passing items to the result set, while possibly still routing through failing nodes.

- In IVF this works well: scan the lists and skip failing items.
- In graphs it is subtle. Routing through failing nodes preserves connectivity but wastes work. Skipping them breaks connectivity at low selectivity, because the passing nodes may form disconnected islands.
- Solutions: **ACORN** (Patel et al., 2024) builds a denser graph and searches only on passing nodes, with predicate-agnostic construction (the graph does not need to know the filters in advance). **Filtered-DiskANN** builds label-aware edges. **Qdrant-style payload indexes** add extra edges per filter value.

| Strategy | Works best when | Failure mode |
|---|---|---|
| Pre-filter plus brute force | Very selective, under about 0.1% to 1% | Slow when filter is broad |
| In-filter traversal | Moderate selectivity | Graph connectivity breaks at low selectivity |
| Post-filter | Broad filters, high $s$ | Short or empty results when $s$ is small |
| Physical partition by attribute | A few hard, high-cardinality partitions such as tenant or language | Many small indexes to manage |

**Pragmatic architecture.** A query planner estimates selectivity from attribute statistics and picks the strategy. For a few high-cardinality hard partitions (tenant, language), shard or partition the index physically by attribute.

```mermaid
flowchart TD
    Q[Query with filter] --> P[Planner estimates selectivity from attribute statistics]
    P -->|hard partition such as tenant| PART[Search the dedicated partition index]
    P -->|very selective| PRE[Pre-filter then brute force]
    P -->|moderate| IN[In-filter graph or IVF search]
    P -->|broad| POST[ANN with larger k, then post-filter]
    PRE --> R[Top-k results]
    IN --> R
    POST --> R
    PART --> R
```

**The thing nobody tells you.** Filtered recall must be benchmarked separately per selectivity bucket. An index with 98% unfiltered recall can deliver 60% on 1%-selectivity filters.

### 10. Updates, deletes and freshness

**The idea in one sentence.** Indexes are built for a fixed snapshot of data, so every index family needs a plan for new items, removed items and gradual staleness, usually a periodic rebuild plus a small fresh index on the side.

**Building intuition.** An index is like a printed map. You can pencil in a new road or cross one out, but after enough pencil marks the map becomes hard to read and you reprint it. The questions are how cheap each pencil mark is, and when to reprint.

**By index family.**

- **IVF.** Inserts append to the nearest list, which is cheap. Deletes use tombstones (a "deleted" marker) plus periodic compaction. The real problem is centroid drift: as new data arrives, lists become imbalanced and centroids unrepresentative. Periodically retrain the coarse quantiser and rebuild.
- **HNSW.** Inserts are native, since they are the same operation as construction. Deletes are mark-deleted: the node is still traversed for routing but excluded from results. Heavy deletion degrades graph quality and wastes traversal, so rebuild or repair after about 10 to 20% deletes. An update is a delete plus an insert.
- **DiskANN.** FreshDiskANN uses an in-memory temporary index plus a batched merge into the SSD index.
- **PQ codebooks.** Codebooks trained on old data degrade on drifted data. Monitor quantisation error on new inserts.

**A worked example.** An HNSW index of 50M items receives 1M deletes per week. After 10 weeks, 10M of the 50M nodes (20%) are tombstones: still traversed, never returned. Searches now do noticeably more work for the same recall, which is the signal to rebuild.

**The product pattern.** A base index is rebuilt periodically, and a small real-time delta index holds items added since the last build. Both are searched in parallel and results are merged by score (see [Retrieval system architecture](./04_retrieval_system_architecture.md)).

```mermaid
flowchart LR
    NEW[New and updated items] --> DELTA[Small real-time delta index]
    SNAP[Periodic snapshot] --> BUILD[Rebuild base index]
    BUILD --> BASE[Base index]
    Q[Query] --> BASE
    Q --> DELTA
    BASE --> M[Merge by score, drop tombstones]
    DELTA --> M
    M --> K[Top-k]
```

| Index | Insert | Delete | Main staleness risk |
|---|---|---|---|
| IVF | Cheap: append to nearest list | Tombstone plus compaction | Centroid drift, list imbalance |
| HNSW | Native | Mark-deleted, rebuild after 10 to 20% | Graph quality decay |
| DiskANN | Via FreshDiskANN in-memory index | Via FreshDiskANN | Merge cost |
| PQ codes | Encode with existing codebooks | Same as host index | Codebook drift |

### 11. Recall, latency and memory trade-offs with numbers

**The idea in one sentence.** Every index choice is a point in a three-way trade-off between recall, latency and memory, and you should know the rough numbers for a billion-vector corpus by heart.

**Building intuition.** Start with memory, because it decides which designs are even possible. Reference corpus: $N = 10^9$, $d = 256$.

| Representation | Bytes per vector | Total for 1B |
|---|---|---|
| float32 | 1,024 | 1.02 TB |
| float16 / bfloat16 | 512 | 512 GB |
| int8 scalar quantisation | 256 | 256 GB |
| PQ with m = 64 | 64 | 64 GB |
| PQ with m = 32 | 32 | 32 GB |
| binary, 1 bit per dim | 32 | 32 GB |

Each row is simply bytes per vector times $10^9$. For example, int8 is $256 \times 10^9 = 256$ GB.

**Add the index structure.**

- **HNSW** with $M = 32$ adds about 256 bytes per vector at layer 0 (64 int32 neighbour ids) plus about 5 to 10% for upper layers, so about 270 GB for 1B.
- **IVF** adds 8 bytes per id (or 4 with 32-bit ids per list) plus negligible centroids.
- **DiskANN** keeps only PQ codes in RAM (32 to 64 GB), with about 1.3 to 1.5 TB on SSD for full vectors plus graph.

Putting it together: HNSW over float32 for 1B vectors needs about $1{,}024 + 270 \approx 1{,}300$ GB of RAM, which means many machines. IVF-PQ32 needs about $32 + 8 = 40$ GB, one machine. DiskANN needs about 64 GB of RAM plus a large SSD.

**Indicative operating points** (hardware- and data-dependent, quote with care):

| Setup | Recall@10 | Latency or throughput | Memory |
|---|---|---|---|
| HNSW in RAM, 100M x 128-d, $M = 32$, efSearch 100 to 200 | 0.95 to 0.98 | About 1 ms per query single-threaded; about 1,000 QPS per core | Full vectors plus graph |
| IVF-PQ in RAM, 1B, PQ32, re-rank 1,000 candidates | 0.8 to 0.9 | A few ms per query | 32 to 64 GB per index |
| DiskANN, 1B on one machine with NVMe | 0.95 | 3 to 5 ms | About 64 GB RAM |
| GPU IVF or CAGRA | High | Tens of thousands to millions of QPS at batch sizes in the thousands; single-query latency sub-ms to a few ms | GPU HBM |

**The shape to remember.** Latency grows roughly linearly with efSearch or nprobe, while recall saturates. The last 1% of recall often costs 2 to 3x latency. For example, if efSearch 100 gives 0.97 recall at 1 ms, reaching 0.98 might need efSearch 250 and 2.5 ms.

**Why it matters in practice.** Decide the recall target from the downstream reranker's sensitivity, not by aesthetics.

### 12. Sharding and distribution

**The idea in one sentence.** When an index outgrows one machine's memory or QPS, you split it into shards, and the main choice is whether to split randomly (simple, every query hits every shard) or by cluster (less work per query, but uneven load).

**Building intuition.** Think of a supermarket chain. Random sharding is like stocking every store with a random tenth of the products: every shopping trip visits all ten stores, but each store is equally busy. Cluster sharding is like putting all dairy in one store and all produce in another: most trips visit one or two stores, but the dairy store is mobbed while the hardware store is empty.

**The options.**

- **Random sharding.** Each of $S$ shards holds $N/S$ vectors with its own index. Every query is scattered to all shards and the results are gathered, merging the top-$k$. Recall is preserved, since each shard returns its local top-$k'$. Latency is governed by the slowest shard. Total compute grows with $S$, since each shard does a full graph search. Search cost is logarithmic in shard size, so $S$ searches over $N/S$ each cost more than one search over $N$.
- **Partitioned (cluster) sharding.** Shard by IVF cluster, and route each query only to the few shards owning the nearest centroids. This reduces fan-out and total compute dramatically, but load becomes skewed (popular regions get hot), and recall depends on routing.
- **Replication** of shards, for QPS and availability.

**A worked example of the compute cost.** With $N = 10^9$ and $S = 10$, a graph search costs roughly in proportion to $\log_2 N$. One search over $10^9$ costs about $\log_2 10^9 \approx 30$ units. Ten searches over $10^8$ each cost about $10 \times \log_2 10^8 \approx 10 \times 26.6 = 266$ units, roughly 9 times more total work, in exchange for fitting in memory and parallel latency.

| Scheme | Fan-out per query | Recall | Load balance | Total compute |
|---|---|---|---|---|
| Random | All $S$ shards | Preserved | Even | Grows with $S$ |
| Cluster | A few shards | Depends on routing | Skewed, hot regions | Much lower |
| Replication | Unchanged | Unchanged | Spreads QPS | Unchanged per query |

Per-shard depth math (how deep each shard must search, via a Binomial argument) is in [Retrieval system architecture](./04_retrieval_system_architecture.md).

### 13. Benchmarking methodology

**The idea in one sentence.** An honest ANN benchmark uses realistic queries, reports whole trade-off curves rather than single points, and checks that the numbers transfer to production conditions and downstream quality.

**Building intuition.** Vendor benchmarks often show one impressive number: "99% recall at 1 ms". That number may come from database vectors used as queries, a tiny corpus, a warm cache, and no filters. Each of those choices flatters the index. The checklist below removes them.

1. **Ground truth** by exact search on the same metric, on a sample of realistic queries (from logs, encoded with the production query tower). Do not use database vectors as queries. Query embeddings often lie in a different region of the space (out-of-distribution, or OOD, queries, notoriously in text-to-image retrieval), and indexes tuned on in-distribution queries degrade on OOD ones.
2. **Report frontiers, not points.** Plot recall@k against QPS (or latency p50/p99) for a sweep of parameters, alongside memory and build time.
3. **Fix the hardware and threading model.** Single-query latency and batched throughput are different regimes.
4. **Include filters, updates and deletes** if production has them.
5. **Measure at production scale.** Recall and latency behave differently at 10M and at 1B, so at least extrapolate with care.
6. **Measure the downstream metric**: final recall against the reranker, or end-to-end relevance at the chosen operating point, because 0.95 versus 0.98 embedding recall may or may not matter.
7. **Warm versus cold cache**, especially for disk indexes.

**Public references.** ann-benchmarks (Aumüller et al.) and big-ann-benchmarks (the NeurIPS 2021 and 2023 competitions, including filtered, streaming and OOD tracks).

### 14. Embedding drift and re-indexing

**The idea in one sentence.** Indexes silently lose recall as the data, the embedding model or the queries change, so production systems monitor recall continuously and rebuild on a schedule plus triggers.

**Building intuition.** An index is fitted to the data it was built on: IVF centroids, PQ codebooks and graph edges all reflect yesterday's vectors. When the world moves, the index still runs and still returns results, so nothing crashes. It just quietly misses more true neighbours. That is why drift must be measured rather than noticed.

**Three kinds of drift.**

| Kind | What changes | Symptoms | Remedy |
|---|---|---|---|
| **Data drift** | New items cluster in regions the coarse quantiser or PQ codebooks under-represent | Growing list imbalance, rising quantisation error on new items, falling recall on fresh items | Periodic codebook retraining and rebuild |
| **Model drift** | A new embedding model means a new space | Old index is incompatible with new query vectors | Rebuild the whole index and switch the query tower atomically |
| **Query drift** | New query patterns, such as a new surface or language, land in sparse regions | Recall falls for those queries even if database recall probes look fine | Sample production queries continuously for recall monitoring |

On model drift: with backward-compatible training, partial backfill is possible, but index structure (graph edges, centroids) built on old vectors may be suboptimal for new ones (see [Chapter 6](./06_bi_encoders_and_contrastive_learning.md)).

**Operational practice.** Keep a **recall probe** service. It runs exact search for a small sample of production queries against the live index (offline, using a brute-force GPU job) and tracks recall daily. Gate index publication on it. Rebuild on a cadence plus triggers: a recall drop, the deletion fraction, or the insert fraction.

**A worked example.** The probe samples 10,000 queries per day. Last month recall@100 averaged 0.96. This week it reads 0.91, and the fraction of items inserted since the last build has reached 25%. Either trigger alone justifies a rebuild; together they make it urgent.

```mermaid
flowchart LR
    S[Sample production queries daily] --> E[Brute force GPU job for exact top-k]
    S --> L[Query live index]
    E --> C[Compute recall]
    L --> C
    C -->|recall drop| RB[Rebuild index]
    T[Delete or insert fraction above threshold] --> RB
    RB --> G[Gate: new index must pass recall probe]
    G --> P[Publish]
```

### Key takeaways

- Exact search costs $O(Nd)$ per query, about $2.6 \times 10^{11}$ operations and 1 TB for 1B 256-d float32 vectors; keep it for small corpora, ground truth and re-scoring shortlists.
- Recall@k is measured against exact neighbours in embedding space, not relevance; set the target from the downstream reranker's sensitivity, since the last 1% of recall often costs 2 to 3x latency.
- Cosine reduces to inner product by normalising; MIPS reduces to L2 by appending $\sqrt{M^2 - \|x\|^2}$, with norm-range partitioning when norms vary widely.
- IVF scans the $n_{\text{probe}}$ nearest of $n_{\text{list}} \approx \sqrt{n_{\text{probe}} N}$ clusters; PQ compresses to $m$ bytes and scores with $m$ table lookups; OPQ and ScaNN's anisotropic loss reduce the errors that matter. Compare at equal bytes and always re-score.
- HNSW is the default in-memory graph (knobs $M$, efConstruction, efSearch) up to a few hundred million vectors per host; DiskANN serves 1B from SSD with about 64 GB RAM using $\alpha > 1$ pruning for fewer hops; GPUs and CAGRA win on high-throughput batch work.
- Filtered search needs a planner: pre-filter for very selective filters, in-filter for moderate, post-filter ($k' \approx k/s$) for broad, physical partitions for tenant or language; benchmark recall per selectivity bucket.
- Plan for freshness and scale: base index plus delta index, rebuild after about 10 to 20% deletes, random versus cluster sharding trade fan-out against load skew.
- Benchmark with real production queries, report frontiers, and run a recall probe that gates publication and triggers rebuilds on data, model or query drift.

## Question bank

The questions build from geometry to index internals to platform strategy; always ask candidates for numbers.

### Foundations

#### Q07.1 — Memory for a billion vectors
`Level: Foundations` · `Type: Math` · `Time: ~8 min`

**Ask:** You have 1 billion 256-dimensional float32 embeddings. How much memory do the raw vectors take, how much does an HNSW graph with $M = 32$ add, and what are your options to fit on a machine with 512 GB of RAM?

**Listen for:**

- 1.024 TB raw; ~256 GB for HNSW layer 0 with int32 ids
- Options: float16, int8, PQ, DiskANN, sharding
- Re-scoring with higher-precision vectors
- Trade-off reasoning, not just arithmetic

<details markdown="1">
<summary>Model answer</summary>

Raw: $10^9 \times 256 \times 4 = 1.024 \times 10^{12}$ bytes, about 1 TB. HNSW layer 0 stores up to $2M = 64$ neighbour ids per node; with 4-byte ids that is 256 bytes per vector, 256 GB, plus a few percent for upper layers and metadata. Total ~1.3 TB: does not fit in 512 GB.

Options:

1. **Scalar quantisation**: int8 gives 256 GB for vectors; plus a lighter graph ($M = 16$: 128 GB) totals ~400 GB, fits but tight; recall loss from int8 is small for well-behaved embeddings.
2. **PQ**: IVF-PQ with 32 to 64-byte codes: 32 to 64 GB, with full or int8 vectors on SSD (or in a second tier) for re-scoring the top few hundred. Fits comfortably, recall lower without re-scoring.
3. **DiskANN**: PQ codes in RAM (~32 to 64 GB), graph plus full vectors on NVMe; recall@10 ~0.95 at a few ms.
4. **Reduce dimension**: Matryoshka prefix to 128-d halves everything.
5. **Shard** across 3 or more machines with HNSW in float16 or int8.

Choice depends on latency target and QPS: HNSW with int8 for the lowest latency at high QPS; DiskANN for cost; IVF-PQ on GPU for very high throughput.

</details>

**Follow-ups:**

- What does 64-bit vs 32-bit ids cost? (For >4B items need 64-bit; doubles graph memory.)

**Red flags:**

- Arithmetic off by 1,000x.

#### Q07.2 — MIPS vs cosine vs L2
`Level: Foundations` · `Type: Math` · `Time: ~10 min`

**Ask:** Your two-tower model uses unnormalised dot products. Can you use an index built for L2 distance? Show the reduction and its pitfalls.

**Listen for:**

- Inner product is not a metric
- Augmentation with $\sqrt{M^2 - \|x\|^2}$
- Pitfall with wide norm distribution; norm-range partitioning
- Option to normalise and retrain with cosine; native MIPS indexes

<details markdown="1">
<summary>Model answer</summary>

Inner product violates metric properties: a point need not be its own nearest neighbour, and there is no triangle inequality, so graph and tree methods that rely on locality can misbehave.

Reduction: let $M = \max_i \|x_i\|$. Map $x_i \mapsto [x_i; \sqrt{M^2 - \|x_i\|^2}]$ and $q \mapsto [q; 0]$. Then $\|\tilde q - \tilde x_i\|^2 = \|q\|^2 + M^2 - 2q^\top x_i$; the first two terms are constant per query, so the L2 nearest neighbour is the max inner product item.

Pitfalls: if norms vary a lot (popular items with large norms in recommendation), the extra coordinate is large for most items, and they become nearly equidistant from all queries in the original subspace's terms; the index's partitioning and graph edges are then dominated by the norm coordinate, hurting recall. Mitigations: partition by norm ranges and index each range separately (with per-range $M$), or use MIPS-native methods (ScaNN anisotropic quantisation, FAISS inner-product IVF), or retrain with cosine plus a separately handled popularity term (fold as an extra dimension if needed).

For cosine: just normalise and use inner product or L2.

</details>

**Follow-ups:**

- How would you add a per-item bias to MIPS? (Append the bias to $x$ and 1 to $q$.)

**Red flags:**

- Claims cosine and dot product are interchangeable for unnormalised vectors.

#### Q07.3 — IVF parameters
`Level: Foundations` · `Type: Concept` · `Time: ~8 min`

**Ask:** Explain an IVF index and how you would choose nlist and nprobe for 100M vectors.

**Listen for:**

- k-means coarse quantiser; lists; probe nearest
- Cost model and $\sqrt{N}$ heuristic
- Recall-latency sweep for nprobe
- Imbalance and boundary effects

<details markdown="1">
<summary>Model answer</summary>

IVF clusters the database with k-means into nlist centroids and stores each vector in its centroid's list. A query computes distances to centroids, picks the nprobe closest, and scans those lists (with exact or PQ distances).

Cost: $\text{nlist} \cdot d$ for the coarse step plus $\text{nprobe} \cdot (N/\text{nlist}) \cdot d$ for scanning. Balancing the two suggests nlist around $\sqrt{\text{nprobe} \cdot N}$; common practice is $4\sqrt{N}$ to $16\sqrt{N}$, so for $10^8$, nlist of 40k to 160k (say 65,536), using an HNSW over centroids for the coarse step. Train k-means on a sample of at least 30 to 256 vectors per centroid (several million points).

nprobe: sweep (e.g., 16, 32, 64, 128, 256) and plot recall@k vs latency on real queries; choose the smallest meeting the recall target. With 65k lists of ~1,500 vectors each, nprobe 64 scans ~100k vectors (0.1% of the database).

Watch for imbalanced lists (one giant list dominates latency) and drift (new data shifting cluster sizes).

</details>

**Follow-ups:**

- Why encode residuals in IVF-PQ? (Lower variance, lower quantisation error.)

**Red flags:**

- No idea how nprobe trades recall for latency.

#### Q07.4 — When brute force beats an index
`Level: Foundations` · `Type: Math` · `Time: ~8 min`

**Ask:** A team wants to stand up HNSW for a 2M-item catalogue of 768-d embeddings serving 200 QPS. Before you approve it, estimate the cost of exact (flat) search on CPU and on one GPU, and tell me when you would skip the ANN index altogether.

**Listen for:**

- Memory and FLOP arithmetic done out loud: $N \cdot d \cdot$ bytes and $2Nd$ FLOPs per query.
- Recognition that unbatched flat search is memory-bandwidth bound and batched flat search is compute bound.
- Concrete conditions where flat wins: small $N$, highly selective filters, ground-truth generation, frequent full rewrites.
- Awareness that exact search removes a whole class of recall bugs and tuning knobs.

<details markdown="1">
<summary>Model answer</summary>

**Sizes.** $2 \times 10^6 \times 768 \times 4$ bytes $\approx 6.1$ GB in fp32, about 3.1 GB in fp16, 1.5 GB in int8. Fits in RAM on any serving box and on any datacenter GPU.

**CPU, one query at a time.** Each query touches every vector once, so it streams 6.1 GB. A server socket sustains roughly 100-200 GB/s of memory bandwidth, so a single query costs about 30-60 ms and is bandwidth bound. FLOPs are $2Nd \approx 3.1$ GFLOP per query, trivially available. At 200 QPS that is 1.2 TB/s of streamed bytes: not viable on one box unbatched.

**CPU, batched.** Group queries into a $B \times d$ matrix and compute $Q X^\top$ as a GEMM. Now each byte of the corpus is reused $B$ times. With $B = 32$ and a 30 ms batching window, you need $200 \times 3.1 = 620$ GFLOP/s, which a modern 32-64 core AVX-512 or AMX box delivers with headroom. Int8 halves bandwidth again. So exact search at 2M and 200 QPS is roughly one or two CPU boxes plus a replica.

**GPU.** In fp16, 3.1 GB sits in HBM. A batch of 1,000 queries is $2 \times 10^3 \times 2 \times 10^6 \times 768 \approx 3.1$ TFLOP; at a realistic 300-500 TFLOP/s on tensor cores that is under 10 ms plus top-$k$ selection. One GPU handles tens of thousands of exact QPS at this size.

**When I skip the index.**

- $N$ up to a few million and QPS modest: flat search with batching is cheap and has recall exactly 1.0.
- Filters that leave a small candidate set (say under 50-100k survivors): pre-filter, then brute-force the survivors. Graph indexes degrade badly here anyway.
- Ground-truth generation for benchmarks: always exact, usually on GPU.
- Corpora rewritten wholesale every few hours: index build time can exceed the benefit.

**When I need the index.** $N$ in the hundreds of millions, tight per-query latency with no batching window, or memory budget that forces compression. HNSW at 2M items buys perhaps 1-3 ms latency instead of 10-30 ms, at the cost of extra memory for links (roughly $2M_{\text{hnsw}} \times 4$ bytes per node), build time, and a recall knob that someone will mistune.

The thing nobody tells you: many vector-search incidents happen in systems that never needed approximate search. Do the arithmetic first.

</details>

**Follow-ups:**

- How does the answer change if the latency SLO is 5 ms p99 and you cannot batch?
- At what $N$ does flat search on one GPU stop fitting, and what do you do next (IVF-Flat on GPU, sharding)?
- How do you compute top-$k$ efficiently after the GEMM?

**Red flags:**

- Reaching for HNSW reflexively without any size or throughput arithmetic.
- Treating flat search as compute bound at batch size one.
- Not knowing that exact search is the reference against which recall is defined.

#### Q07.5 — Why ANN works at all in 768 dimensions
`Level: Foundations` · `Type: Concept` · `Time: ~8 min`

**Ask:** Textbooks say nearest-neighbour search is hopeless in high dimensions because distances concentrate. Yet HNSW gets 95% recall on 768-d embeddings by visiting a tiny fraction of the corpus. Reconcile these two facts, and tell me what hubness is and why it matters in production.

**Listen for:**

- The distance-concentration result applies to i.i.d. high-dimensional data, not to learned embeddings.
- Intrinsic dimension versus ambient dimension.
- Hubness: a few points appear in very many $k$-NN lists; anti-hubs appear in none.
- Practical consequences: per-query recall variance, popularity skew, centering and normalisation.

<details markdown="1">
<summary>Model answer</summary>

**Concentration.** For points drawn i.i.d. from a distribution with independent coordinates, the relative contrast between the farthest and nearest neighbour shrinks as dimension grows:

$$
\frac{D_{\max} - D_{\min}}{D_{\min}} \to 0 \quad \text{as } d \to \infty .
$$

If every point is nearly equidistant from the query, "nearest" carries little information and any sublinear search structure must fail. That is the worst-case argument.

**Why embeddings escape it.** Learned embeddings are not i.i.d. noise. They lie near a low-dimensional, clustered manifold: the intrinsic dimension (estimated by, say, maximum-likelihood or two-NN estimators) of a 768-d text embedding is often in the tens, not hundreds. Search difficulty scales with intrinsic dimension. Clusters give IVF something to partition, and local neighbourhoods are well separated enough that greedy graph walks make steady progress. ANN-Benchmarks style datasets confirm this: the same algorithm is easy on embeddings and hard on random Gaussian vectors of the same $d$.

**Relative contrast is per query.** Some queries sit in dense, well-separated regions and are easy; others sit between clusters where many candidates are almost tied. Average recall of 95% often hides a tail of queries at 60%. Always look at the recall distribution, not just its mean.

**Hubness.** In high dimension, points near the data mean tend to be close to everything. They appear in a disproportionate number of $k$-NN lists (hubs), while points on the periphery appear in none (anti-hubs). Effects you will see in production:

- A handful of items get retrieved for unrelated queries: "why does this generic product show up everywhere?"
- Anti-hub items are effectively unretrievable, which looks like a cold-start or coverage bug.
- Graph indexes route lots of traffic through hub nodes, which is good for navigation but concentrates errors if a hub is stale.

**Mitigations.** Mean-centre embeddings before normalising (removes the common direction that creates hubs), use cosine rather than raw dot product unless norms carry meaning, train with in-batch negatives that penalise popular items (logQ correction), and monitor the item-level retrieval frequency distribution. Coverage (fraction of catalogue retrieved at least once per day) is a cheap hubness alarm.

The production lesson: the curse of dimensionality is not a reason to avoid ANN, but it does tell you where your recall and coverage problems will come from.

</details>

**Follow-ups:**

- How would you estimate intrinsic dimension on a sample of your embeddings?
- Why can mean-centring change retrieval results when you use dot product but not when you use L2 on unnormalised vectors?
- How would you detect anti-hub items at catalogue scale?

**Red flags:**

- Claiming high dimension simply makes ANN impossible, or simply does not matter.
- Reporting only mean recall.
- Never having looked at item retrieval frequency.

### Depth

#### Q07.6 — HNSW internals and parameters
`Level: Senior` · `Type: Concept` · `Time: ~15 min`

**Ask:** Walk me through HNSW construction and search. What do M, efConstruction and efSearch do, and how would you tune them for 200M vectors at 98% recall@10 with p99 under 5 ms?

**Listen for:**

- Layer assignment with exponential decay; greedy descent; beam search at layer 0
- Neighbour selection heuristic for diversity
- Parameter effects on recall, memory, build time and latency
- Tuning procedure with real queries; per-query efSearch
- Memory check for 200M vectors

<details markdown="1">
<summary>Model answer</summary>

Construction: each new element draws a max layer $l = \lfloor -\ln U \cdot m_L \rfloor$; most nodes live only in layer 0, a fraction $\approx 1/M$ reach layer 1, and so on. Insertion searches greedily from the global entry point down to layer $l+1$, then at each layer from $l$ to 0 runs a beam search with width efConstruction to get candidates, selects up to $M$ neighbours with the diversity heuristic (keep a candidate only if it is closer to the new node than to any already selected neighbour), adds bidirectional edges, and prunes neighbours exceeding $M_{\max}$ ($2M$ at layer 0) using the same heuristic.

Search: greedy descent through upper layers (beam 1), then layer-0 beam search with candidate list size efSearch, return top $k$.

Parameters:

- $M$: higher improves connectivity and recall ceiling, especially for high intrinsic dimension, at memory cost $\approx 8M$ bytes per vector at layer 0 and slower build and search per hop.
- efConstruction: build quality; going 100 to 400 improves recall at a fixed efSearch; build time roughly linear in it.
- efSearch: query beam; the main runtime knob; latency roughly linear, recall saturating.

Tuning for 200M at 98% recall@10, p99 < 5 ms: memory first: 200M x 128-d x 4 bytes = 102 GB vectors (or 51 GB float16), graph with $M = 32$: 51 GB; fits one large host or shard in two. Build with $M = 32$, efConstruction 200 to 400 (build on many cores takes hours). Sample 10k production queries, compute exact top-10, sweep efSearch from 32 to 512, plot recall vs p50/p99 under realistic concurrency. If 98% requires efSearch so high that p99 exceeds 5 ms, increase $M$ (48 or 64), or shard (two shards of 100M search faster each, in parallel), or use int8 vectors for faster distance computation with float re-scoring. Consider per-query adaptive efSearch (early termination when the candidate list stabilises).

</details>

**Follow-ups:**

- Why does the diversity heuristic matter? (Without it, neighbours cluster, and the graph loses bridges between clusters.)
- What happens to HNSW when you delete 30% of nodes? (Mark-deleted nodes still route; quality and efficiency degrade; rebuild.)

**Red flags:**

- Confuses efSearch with $M$.
- Cannot estimate graph memory.

#### Q07.7 — Product quantisation mechanics
`Level: Senior` · `Type: Math` · `Time: ~12 min`

**Ask:** Explain PQ encoding and asymmetric distance computation, compute the size of the lookup table and the cost per distance, and explain why anisotropic quantisation helps MIPS.

**Listen for:**

- Subspace split, 256 centroids per subspace, $m$ bytes per vector
- ADC lookup table $m \times 256$ floats; $m$ lookups per distance
- Residual encoding with IVF; OPQ rotation
- Parallel vs orthogonal error and ScaNN's loss
- Re-scoring

<details markdown="1">
<summary>Model answer</summary>

Encoding: split $x \in \mathbb{R}^d$ into $m$ subvectors of $d/m$ dims; for each subspace, k-means with 256 centroids trained on a sample; encode each subvector by its nearest centroid id (1 byte). The implicit codebook has $256^m$ reconstruction points with only $256 \cdot d$ floats stored.

ADC: for query $q$, build table $T_{j,c} = \|q^{(j)} - \mu^{(j)}_c\|^2$ (or inner products): $m \times 256$ values. For $d = 256$, $m = 32$: 8,192 floats = 32 KB, fits in L1/L2 cache. Distance to a code is $\sum_j T_{j, \text{code}_j}$: 32 lookups and adds vs 256 multiply-adds for float vectors, and 32 bytes of memory traffic vs 1,024, which is what matters since scanning is memory-bound. With 4-bit PQ (16 centroids) the table fits in SIMD registers (fast-scan), giving another large speedup.

Error: PQ is lossy; ranking among close candidates suffers. Remedies: IVF residual encoding (smaller variance), OPQ rotation (balance variance across subspaces), larger $m$, and re-ranking the top candidates with exact vectors.

Anisotropic: for MIPS, the score error is $q^\top r$ with $r = x - \hat x$. For queries that matter (those for which $x$ is a top result), $q$ is closely aligned with $x$, so the parallel component $r_\parallel$ contributes directly to score error while the orthogonal component contributes less. ScaNN's loss weights $\|r_\parallel\|^2$ more heavily than $\|r_\perp\|^2$; the resulting codebooks may have larger total reconstruction error but smaller error in the scores of top candidates, giving better recall at the same bytes.

</details>

**Follow-ups:**

- Why 256 centroids? (One byte; larger codebooks make table and training costlier.)

**Red flags:**

- Thinks PQ decompresses vectors before computing distances.

#### Q07.8 — Filtered vector search
`Level: Senior` · `Type: Design` · `Time: ~15 min`

**Ask:** A marketplace's semantic search must apply filters: country (50 values), category (5,000 values), price range, and in-stock. Selectivity ranges from 60% to 0.001%. Design filtered ANN search.

**Listen for:**

- Pre-, post- and in-filter strategies and when each fails
- Selectivity estimation and a query planner
- Physical partitioning by high-level attributes (country)
- Filter-aware graph indexes (ACORN, Filtered-DiskANN) or IVF with filtering
- Benchmarking per selectivity bucket

<details markdown="1">
<summary>Model answer</summary>

Failure modes: post-filtering needs $k' \approx k/s$; at $s = 0.001\%$ that is impossible. In-graph filtering at low selectivity disconnects the traversal (passing nodes are rarely adjacent), so search terminates early with too few results. Pre-filtering with brute force over the passing set is perfect at low selectivity but too slow when the passing set is large.

Design:

1. **Partition physically by country**: queries always specify country; 50 indexes (with big countries possibly sharded). Removes the most common filter and improves locality.
2. **Selectivity estimation**: maintain attribute statistics (counts per category, price histograms, stock rates) to estimate passing set size for a query's filter conjunction (assume independence or use sampled joint estimates).
3. **Query planner**:
   - Passing set below ~20k to 50k vectors: pre-filter via an inverted attribute index (bitmap intersection), then brute-force exact scoring (50k x 128-d int8 is a few ms on CPU, faster on GPU).
   - Moderate selectivity (0.5% to 30%): filter-aware traversal (ACORN-style denser graph, or IVF with filtered list scanning and higher nprobe).
   - Broad (>30%): post-filter with $k' = k/s \times 1.5$.
4. **Index structure for frequent filters**: for very common category filters, maintain per-category sub-indexes (category is hierarchical; index at a level where sizes are manageable).
5. **In-stock and price** change frequently; keep them as filterable attributes in a fast bitmap updated in real time, not baked into index structure.

Evaluate recall per selectivity bucket and per filter type against exact filtered search; set an SLO for minimum result count (no empty pages).

</details>

**Follow-ups:**

- How do you handle a filter on a continuous attribute (price) inside a graph? (Range bitmaps from sorted attribute index; or bucketed price labels.)

**Red flags:**

- "Post-filter with a bigger k" as the only answer.

#### Q07.9 — DiskANN design
`Level: Senior` · `Type: Concept` · `Time: ~12 min`

**Ask:** Explain how DiskANN serves a billion vectors from SSD at a few milliseconds. What design choices make it work, and when would you choose it over in-memory HNSW?

**Listen for:**

- Vamana with robust pruning and $\alpha > 1$ for fewer hops
- PQ in RAM for routing, full vectors on SSD co-located with neighbour lists
- Beam search with parallel I/O; hops times SSD latency
- Cost comparison RAM vs SSD; latency and QPS limits
- Freshness via FreshDiskANN

<details markdown="1">
<summary>Model answer</summary>

Latency budget: an NVMe random read is ~100 microseconds, with high parallelism (hundreds of thousands of IOPS). A search with ~30 to 50 hops, each requiring a read, would be 3 to 5 ms if sequential; beam search with width $W$ issues $W$ reads in parallel per round, reducing round trips.

Design choices:

- **Vamana graph** with bounded degree $R$ and robust pruning with $\alpha > 1$: keeps some long edges, so the graph diameter in hops is small, which matters more on SSD than distance computations.
- **PQ codes in RAM** (~32 bytes per vector, 32 GB for 1B) to compute approximate distances to neighbours and decide which nodes to expand without reading their vectors.
- **SSD layout**: each node's full-precision vector and neighbour list are packed in one 4 KB sector-aligned block, so one read gives both the exact vector (for re-ranking) and the next hop's neighbours.
- **Caching**: nodes near the entry point (BFS levels) cached in RAM.

Choose DiskANN when RAM cost dominates (1B+ vectors, moderate QPS per machine), latency of a few ms is acceptable, and SSD throughput suffices. Choose in-memory HNSW (or GPU) when latency must be sub-millisecond, QPS per node is very high, or the index is small enough. Back-of-envelope: 1 TB of RAM across machines vs one machine with 64 GB RAM and 2 TB NVMe; DiskANN can be an order of magnitude cheaper per billion vectors at moderate QPS.

</details>

**Follow-ups:**

- What limits DiskANN QPS? (SSD IOPS; each query needs ~$W \times$ hops reads.)

**Red flags:**

- Thinks DiskANN reads full vectors for every distance computation.

#### Q07.10 — Benchmarking honestly
`Level: Senior` · `Type: Design` · `Time: ~12 min`

**Ask:** A vendor claims their vector database does 50,000 QPS at 99% recall on 100M vectors. What questions do you ask, and how would you run your own benchmark?

**Listen for:**

- Recall definition, k, ground truth, query distribution (in-distribution vs OOD)
- Hardware, batching, concurrency, latency percentiles
- Filters, updates, memory, build time
- Frontier curves at fixed hardware cost
- End-to-end evaluation on own data

<details markdown="1">
<summary>Model answer</summary>

Questions: recall@k for which $k$ (recall@1 at 99% is very different from recall@100)? Ground truth computed how? Which dataset and metric (SIFT and GloVe are not your embeddings)? Were queries drawn from the same distribution as the database (often they are database points, which is easy) or real query-tower outputs? What hardware, how many cores or GPUs, what cost? Batched throughput or single-query latency? p99? Concurrent writes? Filters? Memory footprint and build time? Was data in RAM or on disk, warm cache?

My benchmark:

1. Use our embeddings (100M items) and 10k real queries from logs encoded by our query tower; ground truth by exact GPU brute force.
2. Fix hardware equivalent in cost across candidates.
3. Sweep parameters; plot recall@k (our $k$, e.g., 100) vs p50 and p99 latency at our concurrency, and vs throughput; also memory and build time.
4. Repeat with our filter mix (per selectivity bucket) and with concurrent upserts and deletes at our rates.
5. Run the end-to-end pipeline at two or three operating points to see whether recall differences matter for the final metric.
6. Operational evaluation: rebuild time, failure recovery, observability, cost.

Decide on the frontier at our operating point, not on a headline number.

</details>

**Follow-ups:**

- Why do OOD queries matter? (Index built on database distribution; query embeddings may lie elsewhere; graph routing degrades.)

**Red flags:**

- Accepts the headline number; compares QPS without recall.

#### Q07.11 — Re-indexing on model change
`Level: Senior` · `Type: Design` · `Time: ~12 min`

**Ask:** The embedding model is retrained monthly. The index holds 800M vectors and takes 10 hours to build. Design the re-index and cutover process, including validation and rollback.

**Listen for:**

- Backfill compute, build, validation, canary, atomic cutover with query tower
- Blue-green indexes and memory cost
- Delta handling during build window
- Recall probes and quality gates
- Rollback path

<details markdown="1">
<summary>Model answer</summary>

Pipeline:

1. **Backfill**: re-embed 800M items with the new item tower (batch GPU job; e.g., 10k items per second per GPU means 22 GPU-hours; parallelise to finish in an hour or two).
2. **Build**: train quantisers on a sample of new embeddings, build index shards in parallel (10 hours on one host becomes about 1 hour across 10 hosts with sharding).
3. **Catch-up**: items created or updated during backfill and build are re-embedded from a change log and inserted into the new delta index.
4. **Validate**: recall probes (exact vs ANN on sampled production queries encoded with the new query tower), embedding health (norms, effective rank), offline retrieval metrics vs the old model, and end-to-end offline replay through the ranker.
5. **Canary**: serve the new stack (new query tower plus new index) to 1% of traffic; compare latency, candidate overlap, source share, engagement.
6. **Cutover**: switch per request atomically by version (the router selects both query tower and index by version). Ramp 1% to 10% to 50% to 100%.
7. **Rollback**: keep the old stack serving for a defined window (e.g., 7 days), which costs 2x index memory; or keep the old index on cold standby that can be reloaded within an hour if memory is tight.

Monitor: recall probe trend, latency, empty-result rate, freshness lag.

</details>

**Follow-ups:**

- How do you avoid 2x memory during migration? (Shard-by-shard rolling replacement with version-aware routing; or compatible embeddings.)

**Red flags:**

- Swaps the index without swapping the query tower.

#### Q07.12 — p99 creeping up on a mutable HNSW index
`Level: Senior` · `Type: Debugging` · `Time: ~12 min`

**Ask:** A marketplace listing index (HNSW, 40M items) receives about 8% of items deleted or updated per day. Over three weeks, p99 latency has drifted from 9 ms to 21 ms and offline recall@10 at fixed `efSearch` dropped from 0.96 to 0.89. No code or model changed. Diagnose it and propose a fix.

**Listen for:**

- Deletes in HNSW are usually tombstones: nodes stay in the graph, are traversed, and are filtered from results.
- Updates are typically delete plus insert, so the graph accumulates dead nodes fast.
- Mechanism for both symptoms: wasted distance computations (latency) and dead-end neighbourhoods plus effective shrinkage of the candidate list (recall).
- Fixes ranked by cost: raise `ef` as a stopgap, neighbour repair or consolidation, segment-based rebuilds, scheduled full rebuilds.

<details markdown="1">
<summary>Model answer</summary>

**Back of envelope.** 8% churn per day over 21 days is about 1.7 tombstone-generating events per live item. If dead nodes are never reclaimed, the graph now holds more dead nodes than live ones (roughly 40M live, tens of millions tombstoned). That alone explains a lot.

**Why latency rises.** A greedy search expands neighbours and computes distances regardless of tombstone status, because dead nodes are still needed for navigation. If half the nodes visited are dead, you need roughly twice the expansions to collect `efSearch` live candidates. Memory footprint also grows, so cache hit rates drop and each distance computation is more likely to miss to DRAM. Both push p99.

**Why recall falls.** Three effects:

1. The result heap of size `efSearch` contains dead entries, so the effective beam for live results is smaller than configured.
2. New items inserted after deletion pick neighbours from a graph whose local structure is stale; with heuristic neighbour selection, they may link to dead nodes that are close in vector space, so their in-degree from live nodes is low and they are hard to reach.
3. Live nodes whose neighbours were mostly deleted become near-isolated. Updated items (new embedding) hit this hardest, which is why recall loss is concentrated on fresh listings. Check that by slicing recall by item age.

**Confirm.** Export index stats: tombstone ratio, average live out-degree, number of live nodes with live in-degree zero, distance computations per query over time. Plot recall against tombstone ratio; you should see a near-linear relationship.

**Fixes.**

- *Stopgap:* raise `efSearch` proportionally to the dead fraction. Restores recall, worsens latency further.
- *Consolidation:* periodically, for every live node with dead neighbours, replace dead neighbours with candidates drawn from the dead nodes' neighbour lists, re-run the pruning heuristic, then physically remove the dead nodes. FreshDiskANN formalised this; hnswlib supports marking deleted and reusing slots via `replace_deleted`. Run when the tombstone ratio exceeds 10-20%.
- *Segment architecture:* write new and updated items to small fresh segments, merge segments in the background (Lucene-style), and drop tombstones at merge time. Search fans out over segments and merges top-$k$. This bounds dead fraction by design.
- *Full rebuild:* at 40M items, a parallel HNSW build is hours on a large box; schedule weekly blue/green rebuilds as a backstop.

**Alerting.** Treat tombstone ratio and live in-degree-zero count as first-class SLO indicators. Latency is the lagging indicator; graph health is the leading one.

</details>

**Follow-ups:**

- Why can't you simply remove a node and its edges immediately?
- How would you size the merge policy so the number of segments, and thus fan-out, stays bounded?
- How does an IVF index behave under the same churn, and why is it more forgiving?

**Red flags:**

- Blaming "data drift" without a mechanism.
- Assuming deletes physically remove nodes.
- Only proposing to raise `efSearch`.

#### Q07.13 — Implement PQ asymmetric distance with exact re-ranking
`Level: Senior` · `Type: Coding` · `Time: ~20 min`

**Ask:** In NumPy, implement product-quantisation encoding and an asymmetric-distance (ADC) search for squared L2, followed by exact re-ranking of the top `R` candidates using the full-precision vectors. State the cost of each step.

**Listen for:**

- Split $d$ into $M$ subspaces of size $d/M$, a $K$-centroid codebook per subspace, codes stored as `uint8` when $K = 256$.
- ADC: the query stays unquantised; build an $M \times K$ lookup table once per query, then each database distance is $M$ table lookups and adds.
- `argpartition` rather than a full sort; re-rank only $R$ candidates.
- Correct complexity: table $O(Kd)$, scan $O(NM)$, re-rank $O(Rd)$.

<details markdown="1">
<summary>Model answer</summary>

```python
import numpy as np

def kmeans(X, K, iters=20, seed=0):
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), K, replace=False)].copy()
    for _ in range(iters):
        d2 = (X**2).sum(1)[:, None] - 2 * X @ C.T + (C**2).sum(1)[None, :]
        a = d2.argmin(1)
        for k in range(K):
            pts = X[a == k]
            if len(pts):
                C[k] = pts.mean(0)
    return C

def train_pq(X, M, K=256):
    d = X.shape[1]
    assert d % M == 0
    s = d // M
    return np.stack([kmeans(X[:, m*s:(m+1)*s], K) for m in range(M)])  # M x K x s

def encode(X, books):
    M, K, s = books.shape
    codes = np.empty((len(X), M), dtype=np.uint8)
    for m in range(M):
        sub = X[:, m*s:(m+1)*s]
        C = books[m]
        d2 = (sub**2).sum(1)[:, None] - 2 * sub @ C.T + (C**2).sum(1)[None, :]
        codes[:, m] = d2.argmin(1)
    return codes

def adc_search(q, codes, books, X_full, k=10, R=200):
    M, K, s = books.shape
    q_sub = q.reshape(M, 1, s)
    lut = ((books - q_sub) ** 2).sum(-1)               # M x K
    approx = lut[np.arange(M), codes].sum(1)           # N
    R = min(R, len(approx))
    cand = np.argpartition(approx, R - 1)[:R]
    exact = ((X_full[cand] - q) ** 2).sum(1)
    order = np.argsort(exact)[:k]
    return cand[order], exact[order]
```

Note `lut[np.arange(M), codes]` broadcasts the row index `(M,)` against `codes` of shape `(N, M)`, giving an `(N, M)` array of partial distances.

**Why ADC is exact in the decomposition.** Squared L2 is additive across disjoint coordinate blocks:

$$
\lVert q - \hat{x} \rVert^2 = \sum_{m=1}^{M} \lVert q^{(m)} - c^{(m)}_{i_m(x)} \rVert^2 ,
$$

so the only error is from replacing $x$ by its reconstruction $\hat{x}$, not from quantising $q$. That is why ADC beats symmetric distance, which quantises both sides.

**Costs.** Training: $O(\text{iters} \cdot n_{\text{train}} \cdot K d)$, done once. Lookup table: $K \cdot d$ multiply-adds per query, about 200k for $K=256$, $d=768$: negligible. Scan: $N \cdot M$ lookups and adds; for $N = 10^7$, $M = 96$ that is about $10^9$ byte-indexed loads, tens of milliseconds in plain NumPy, a few milliseconds with SIMD in-register tables (the 4-bit "fast scan" trick used by FAISS and ScaNN keeps 16-entry tables in registers). Re-rank: $R \cdot d$, about 150k for $R = 200$, but each candidate is a random read of 3 KB, so in a disk-resident design this is the real cost.

**Production notes.** In practice you combine with IVF and encode residuals $x - c_{\text{coarse}}$, which makes PQ much more accurate. For inner product, the table holds $\langle q^{(m)}, c^{(m)}_j \rangle$ and you take the top rather than bottom. Choose $R$ by measuring recall@k after re-rank against $R$; the curve typically saturates at 10-50 times $k$.

</details>

**Follow-ups:**

- Modify it for inner product and for IVF residual encoding.
- Why does 4-bit PQ with fast scan often beat 8-bit PQ at equal memory?
- How would you pick $M$ for a 64-byte budget per vector?

**Red flags:**

- Quantising the query (symmetric distance) without saying why.
- Full sort of $N$ distances.
- Recomputing subspace distances per database vector instead of using a table.

### Staff

#### Q07.14 — Choosing an index for a workload
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** Pick and justify index designs for three workloads: (a) 20M items, 5k QPS, p99 3 ms, frequent updates; (b) 3B items, 500 QPS, p99 30 ms, daily batch updates, tight budget; (c) nightly batch: compute top-500 candidates for each of 300M users against 50M items.

**Listen for:**

- (a) in-memory HNSW with replicas and delete handling
- (b) DiskANN or IVF-PQ with SSD re-ranking; cost focus
- (c) GPU brute force or IVF batch; throughput-oriented
- Numbers supporting each choice

<details markdown="1">
<summary>Model answer</summary>

(a) **In-memory HNSW** (or HNSW over int8). 20M x 128-d float32 = 10 GB plus 5 GB graph; fits on one host; replicate for 5k QPS (each replica ~2k to 5k QPS with multiple cores at efSearch ~100) plus failover. Frequent updates: native inserts, mark-deleted deletes, nightly rebuild to clean up; or base plus delta index.

(b) **DiskANN** (or IVF-PQ with SSD re-ranking). 3B x 128-d float32 = 1.5 TB; RAM for in-memory serving across machines is expensive; DiskANN with PQ codes in RAM (3B x 32 bytes = 96 GB, split over 2 to 3 hosts) and vectors on NVMe gives ~10 ms latency at 95%+ recall; 500 QPS is well within SSD IOPS. Daily batch rebuilds suit DiskANN's offline build. Alternatively IVF-PQ in RAM (96 GB) with re-ranking from SSD.

(c) **GPU batch search**. 300M queries x 50M items x 128-d is $1.9 \times 10^{18}$ multiply-adds ($3.8 \times 10^{18}$ FLOPs) brute force; at ~100 TFLOPS effective per GPU in fp16, that is ~38,000 GPU-seconds, about 11 GPU-hours, feasible as brute force with tiling on a modest cluster in under an hour. Brute force gives exact results and avoids index build entirely; IVF on GPU could cut cost 10x if approximate is acceptable. Write top-500 per user (300M x 500 x 8 bytes = 1.2 TB) to a key-value store for serving.

</details>

**Follow-ups:**

- Would you ever use brute force online? (Yes, for small or heavily filtered sets, and for re-scoring.)

**Red flags:**

- Same answer for all three.

#### Q07.15 — Debugging a recall regression
`Level: Staff` · `Type: Debugging` · `Time: ~12 min`

**Ask:** Offline, your new retriever beats the old by 4% recall@100 using exact search. Online, through the ANN index, it is flat. What is going on?

**Listen for:**

- ANN recall differs across embedding geometries
- Quantisation sensitivity (PQ trained on old distribution, anisotropy, norm distribution)
- Index parameters tuned for old model
- MIPS vs cosine mismatch with index metric
- Measure ANN recall vs exact for both models

<details markdown="1">
<summary>Model answer</summary>

The offline gain was measured without the index. The new model's geometry may be less ANN-friendly:

- **Quantisation**: PQ codebooks or scalar ranges trained on old embeddings, or the new embeddings have more energy in few dimensions (needs OPQ) or higher intrinsic dimension; PQ error erases fine distinctions the new model learned.
- **Norms**: the new model uses unnormalised dot products with a wider norm distribution, but the index uses L2 or cosine, or the MIPS reduction degrades.
- **Graph parameters**: $M$ and efSearch tuned for the old model; higher intrinsic dimension needs more.
- **Anisotropy or hubness**: embeddings concentrated in a cone create hub nodes that attract searches.
- **Pipeline bugs**: index built with a different model version than the query tower; normalisation applied on one side only.

Diagnosis: for both models, compute ANN recall@100 against their own exact top-100 on production queries. If the new model's ANN recall is, say, 88% vs 96% for the old, the index is eating the gain. Then re-tune (retrain codebooks, OPQ, raise $M$ or efSearch, re-scoring depth), or train the model with quantisation awareness. Make "ANN recall vs exact" a standard part of model evaluation and launch checklists.

</details>

**Follow-ups:**

- How would you make training quantisation-aware? (Simulate PQ or int8 in the forward pass with straight-through estimators; or train with Matryoshka plus binary-aware losses.)

**Red flags:**

- Blames the A/B test without checking the index.

#### Q07.16 — Implement IVF search
`Level: Staff` · `Type: Coding` · `Time: ~20 min`

**Ask:** Implement a minimal IVF-Flat index in NumPy: train centroids with k-means, add vectors, and search with nprobe for inner-product similarity. Discuss what you would change for production.

**Listen for:**

- Correct k-means and list assignment
- Probing nearest centroids and merging top-k across lists
- Vectorised scoring and heap or argpartition
- Production: PQ, SIMD, balanced lists, HNSW over centroids, threading

<details markdown="1">
<summary>Model answer</summary>

```python
import numpy as np

class IVFFlatIP:
    def __init__(self, nlist, iters=20, seed=0):
        self.nlist, self.iters = nlist, iters
        self.rng = np.random.default_rng(seed)

    def train(self, x):
        c = x[self.rng.choice(len(x), self.nlist, replace=False)].copy()
        for _ in range(self.iters):
            # L2 assignment for clustering (works with normalised vectors)
            d = (x ** 2).sum(1, keepdims=True) - 2 * x @ c.T + (c ** 2).sum(1)
            a = d.argmin(1)
            for j in range(self.nlist):
                members = x[a == j]
                c[j] = members.mean(0) if len(members) else x[self.rng.integers(len(x))]
        self.centroids = c
        self.lists_vec = [np.empty((0, x.shape[1]), dtype=x.dtype) for _ in range(self.nlist)]
        self.lists_ids = [np.empty(0, dtype=np.int64) for _ in range(self.nlist)]

    def add(self, x, ids):
        d = (x ** 2).sum(1, keepdims=True) - 2 * x @ self.centroids.T + (self.centroids ** 2).sum(1)
        a = d.argmin(1)
        for j in np.unique(a):
            m = a == j
            self.lists_vec[j] = np.vstack([self.lists_vec[j], x[m]])
            self.lists_ids[j] = np.concatenate([self.lists_ids[j], ids[m]])

    def search(self, q, k, nprobe):
        # probe lists whose centroids have highest inner product with q
        probe = np.argpartition(-(self.centroids @ q), nprobe - 1)[:nprobe]
        vecs = np.vstack([self.lists_vec[j] for j in probe])
        ids = np.concatenate([self.lists_ids[j] for j in probe])
        if len(ids) == 0:
            return np.empty(0, dtype=np.int64), np.empty(0)
        s = vecs @ q
        top = np.argpartition(-s, min(k, len(s)) - 1)[:k]
        top = top[np.argsort(-s[top])]
        return ids[top], s[top]
```

Notes: for normalised vectors, L2 clustering and inner-product probing agree. For unnormalised MIPS, probing by centroid inner product is a heuristic; the MIPS-to-L2 reduction or norm-aware partitioning is more principled.

Production changes: PQ or SQ codes with ADC and SIMD fast-scan; residual encoding; HNSW over centroids for the coarse step when nlist is large; contiguous memory per list (no vstack at query time); balanced k-means; multi-threading across queries or lists; re-ranking with full vectors; batched queries via matrix multiply; tombstones for deletes.

</details>

**Follow-ups:**

- How do you choose nprobe adaptively per query? (Stop when the next centroid's score is far below the current $k$-th result's bound.)

**Red flags:**

- Scans all lists or sorts the full database.

#### Q07.17 — Binary, int8 and Matryoshka: a tiered retrieval design
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** You have 1B documents with 1024-d embeddings from a model trained with Matryoshka representation learning. The memory budget for the in-RAM tier is 64 GB per shard group. Design a retrieval path using binary and int8 quantisation plus truncated dimensions, with numbers, and tell me how you would decide whether quality is acceptable.

**Listen for:**

- Byte arithmetic for each representation.
- Coarse-to-fine cascade: cheap tier for recall, richer tier for rescoring, oversampling factor.
- Hamming distance via XOR and popcount, and why it is so fast.
- Model dependence: binary works well for some models and badly for others; quantisation-aware training helps.
- Evaluation on downstream metrics, not only neighbour overlap.

<details markdown="1">
<summary>Model answer</summary>

**Byte budget for 1B vectors.**

| Representation | Bytes per vector | Total |
|---|---|---|
| fp32, 1024-d | 4,096 | 4.1 TB |
| int8, 1024-d | 1,024 | 1.0 TB |
| binary, 1024-d | 128 | 128 GB |
| binary, 512-d Matryoshka prefix | 64 | 64 GB |
| int8, 256-d prefix | 256 | 256 GB |

**Design.**

1. *Tier 1, RAM:* 512-d binary codes (sign of each of the first 512 dimensions after mean-centring), 64 GB, either flat-scanned per shard or indexed with a graph or IVF over Hamming space. Hamming distance on 512 bits is 8 XORs and 8 popcounts: an order of magnitude cheaper than a float dot product and fully cache friendly.
2. *Oversample:* take the top $k \cdot \alpha$ candidates, with $\alpha$ typically 4-10. For $k = 100$, retrieve 500-1,000.
3. *Tier 2, rescoring:* compute an asymmetric score between the fp32 query and the int8 1024-d document vectors for those candidates. The int8 vectors (1 TB) live on NVMe; 1,000 random 1 KB reads per query is about 4 MB of I/O at 4 KB page granularity and 1,000 IOPS per query; a single NVMe drive delivers on the order of 1M random-read IOPS, so a few drives cover hundreds of QPS, or keep them in RAM on a separate rescoring tier if QPS is high.
4. *Optional tier 3:* the cross-encoder or ranker, which is where precision actually comes from.

Using the asymmetric form (float query against binary or int8 doc) rather than Hamming at rescoring time recovers a meaningful slice of quality for free, because the query side has no quantisation error.

**What quality to expect.** With modern 1024-d models trained for it, published results and my experience put binary plus int8 rescoring at roughly 90-97% of fp32 retrieval quality, and int8 alone at 97-99%. With small models (384-d) binary can fall to 80% or worse. Truncation and binarisation compound, so measure the combination, not each in isolation. Mean-centring before taking signs matters: if one dimension has a large mean, its bit is nearly constant and wasted.

**How I decide acceptability.**

- Neighbour overlap (recall@100 of the cascade against fp32 exact) to tune $\alpha$ and the prefix length.
- Downstream metric on the actual task: nDCG@10 after the ranker, on a frozen eval set, sliced by query class (tail queries degrade first).
- An online interleaving or A/B test, because a 1-point recall loss at the candidate stage is often invisible after a strong ranker, and sometimes it is not.
- Cost curve: plot quality against GB per billion vectors and pick the knee. The win here is 4.1 TB down to 64 GB in RAM, roughly 60 times, which changes the number of machines from dozens to a handful.

**Risks.** Quantisation thresholds are tied to the model; a model upgrade invalidates the codes and the tuned $\alpha$. Store the centring vector and prefix length alongside the index version.

</details>

**Follow-ups:**

- How would quantisation-aware training of the embedding model change this design?
- When would you prefer PQ at 64 bytes over 512-bit binary?
- How does the oversampling factor interact with filters?

**Red flags:**

- Rescoring with Hamming distance when float query scoring is available.
- Accepting a binary scheme because recall@100 looks fine without checking the downstream metric.
- No byte arithmetic.

#### Q07.18 — Fan-out, tail latency and per-shard k
`Level: Staff` · `Type: Math` · `Time: ~15 min`

**Ask:** Your 3B-vector index is randomly sharded across 100 shards. Each shard's p99 is 10 ms and p50 is 4 ms. Product wants a 15 ms p99 end to end. Do the tail-latency math, tell me how many results each shard should return for a global top-100, and compare random sharding against cluster-routed sharding.

**Listen for:**

- Order statistics of the maximum: query latency is the slowest shard.
- $1 - 0.99^{100} \approx 0.63$: most queries hit at least one shard's p99.
- Per-shard $k'$ from a binomial or Poisson argument, not $k' = k$.
- Mitigations: hedging, deadlines with partial results, fewer larger shards, replicas, routing.
- Routing trades fan-out for recall loss and hot shards.

<details markdown="1">
<summary>Model answer</summary>

**Tail math.** Assume shard latencies are roughly independent. The query finishes when the slowest of $S$ shards finishes, so

$$
P(T_{\text{query}} \le t) = P(T_{\text{shard}} \le t)^{S} .
$$

With $S = 100$ and per-shard p99 of 10 ms, $P(T_{\text{query}} \le 10\text{ ms}) = 0.99^{100} \approx 0.37$. The per-shard p99 is roughly the query median. For a query-level p99 at time $t$ you need a per-shard quantile of $0.99^{1/100} \approx 0.9999$: the shard p99.99 must be under budget. Shard p99.99 is where GC pauses, page faults, noisy neighbours and compaction live. Reality is worse than independence because shards share network and hosts; correlated slowness fattens the tail further.

**Per-shard k.** With random sharding, each of the global top-100 lands on a given shard with probability $1/S$, so the count on one shard is $\text{Binomial}(100, 0.01) \approx \text{Poisson}(1)$. Then $P(X > 5) \approx 6 \times 10^{-4}$ and $P(X > 7) \approx 10^{-5}$. Returning $k' = 8$ truncates only when $X > 8$, with probability about $10^{-6}$, so across 100 shards the expected number of truncating shards is about $10^{-4}$ per query. Returning $k' = 100$ from every shard is 12 times more network payload and merge work for no recall gain. Note the per-shard search beam (`efSearch` or `nprobe`) is set by the ANN recall target, not by $k'$.

**Getting to 15 ms p99.**

- *Hedged requests:* after the shard p95 elapses, send a duplicate to a replica and take the first response. Costs a few percent extra load and cuts the far tail dramatically.
- *Deadline with partial results:* at 13 ms, merge whatever has arrived. With $k' = 8$ and random sharding, missing one shard loses on average one of the top-100. Track the fraction of partial responses as an SLO.
- *Fewer, bigger shards:* going from 100 to 25 shards makes the exponent 25; $0.99^{25} \approx 0.78$. Bigger shards are slower per query, so this is a curve to measure, not a free lunch.
- *Tail hygiene:* lock index memory, avoid compaction on serving replicas, isolate tenants.

**Cluster-routed sharding.** Partition by coarse k-means centroid so each shard holds a region of space, then send each query only to the top $n$ shards by centroid distance. Fan-out drops from 100 to, say, 8, which transforms the tail: $0.99^{8} \approx 0.92$. Costs:

- Recall loss for queries near cluster boundaries; you need a recall-versus-$n$ curve.
- Hot shards: popular regions of embedding space get most traffic, so you replicate unevenly and rebalance as traffic shifts.
- Re-partitioning on every embedding model change.

I default to random sharding with hedging for corpora up to a few billion, and adopt routing when fan-out cost (CPU on idle shards, network) dominates or the tail is unfixable otherwise.

</details>

**Follow-ups:**

- How does the per-shard $k'$ argument break for cluster-routed shards?
- How would you set the hedging threshold without doubling load during an incident?
- What does correlated slowness do to the formula, and how would you measure it?

**Red flags:**

- Averaging shard latencies to get query latency.
- Having every shard return the global $k$ without thought.
- Proposing routing without mentioning recall loss or hot shards.

### Principal

#### Q07.19 — Build vs buy for vector search
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Your company has five teams each running their own FAISS or HNSW deployments. Leadership asks whether to adopt a commercial vector database, an open-source engine, or build an internal platform. What is your recommendation and how do you decide?

**Listen for:**

- Requirements inventory: scale, QPS, latency, filters, updates, multi-tenancy, hybrid sparse plus dense, compliance
- TCO: licence or cloud cost vs engineering headcount vs hardware efficiency
- Strategic control: index tuning, custom quantisation, integration with feature stores and model versioning
- Migration risk and phased evaluation with real workloads
- Decision reversibility and abstraction layers

<details markdown="1">
<summary>Model answer</summary>

Decision process, not a reflex.

1. **Inventory requirements across teams**: corpus sizes (10M to 5B), QPS, latency SLOs, filter complexity, update rates, hybrid lexical-plus-dense needs, multi-tenancy, data residency, availability targets. Separate the workloads where retrieval quality is a competitive differentiator (main search and recommendation retrieval) from commodity ones (internal RAG, dedup, analytics).
2. **TCO model** over three years: (a) commercial or managed: licence or usage cost, often priced per vector-GB or per query, which at billion scale can be very large; (b) open-source engine self-hosted: hardware plus a team of 3 to 6 engineers to operate and extend; (c) internal platform on libraries (FAISS, hnswlib, DiskANN, cuVS): hardware plus a larger team (6 to 10) but full control. Include hardware efficiency: at billion scale, a 2x memory efficiency difference (custom quantisation, DiskANN) is worth millions per year.
3. **Bake-off** on our data and query distributions, including filters and updates, at equal hardware cost (see Q07.10).

Typical recommendation: a hybrid strategy.

- **Core differentiating retrieval** (billion-scale recommendation and search): an internal platform built on proven libraries or a heavily customised open-source engine, because we need custom quantisation, version-aware routing, tight integration with model release pipelines, and cost control at scale.
- **Long tail of smaller use cases** (RAG, internal tools): standardise on one open-source or managed engine to stop proliferation; low ops cost per team.
- **Abstraction layer**: a common retrieval API (vectors, filters, versions, provenance) so backends can change.

Governance: a platform team owns both tiers; teams migrate over 12 to 18 months; success measured by cost per million queries, time to launch a new index, and recall SLO compliance.

Revisit annually; the managed market moves fast, and the right answer for the long tail may flip.

</details>

**Follow-ups:**

- What would make you choose a commercial vendor for the core? (If scale is moderate, team is small, and vendor meets latency, filters and cost; reversibility via the abstraction layer.)

**Red flags:**

- Picks a vendor based on a benchmark blog post.
- Ignores operational cost of self-hosting.

#### Q07.20 — Planning for 10x corpus growth
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Your ANN tier serves 500M vectors from RAM across 40 machines. The corpus will grow to 5B in two years, and the model team wants to double the embedding dimension. Lay out the plan.

**Listen for:**

- Cost projection of naive scaling (20x memory)
- Levers: quantisation, dimension (Matryoshka), tiering to SSD, routed partitioning, GPU
- Does all of the corpus need to be in the hot tier? Eligibility and tiering by popularity or freshness
- Pushback and negotiation with model team using quality-per-byte data
- Phased roadmap with milestones and risk

<details markdown="1">
<summary>Model answer</summary>

Naive projection: 10x vectors and 2x dimension is 20x memory: 800 machines. Unacceptable; so the plan is about changing bytes per vector and what lives in the hot tier.

Levers:

1. **Question the corpus**: does every one of 5B items need to be retrievable at the same latency? Usually not. Tier by value: hot tier (items with recent engagement or freshness, maybe 10 to 20%) in RAM with high recall; cold tier on SSD (DiskANN) with higher latency, searched in parallel with a smaller quota, or only for certain query types.
2. **Bytes per vector**: move from float32 to int8 or PQ with re-scoring; with Matryoshka, serve a 128-d or 256-d prefix in the index regardless of the model's full dimension, and re-score with the full vector from SSD. Negotiate with the model team using a quality-per-byte frontier: does the 2x dimension improve end-to-end metrics after quantisation? Often the answer is that a bigger model with the same serving dimension captures most of the gain.
3. **Routed partitioning**: shard by coarse cluster so each query touches a fraction of shards; reduces total compute at 5B.
4. **Hardware**: evaluate GPU (CAGRA, IVF-PQ) for high QPS and NVMe-rich hosts for DiskANN; price per QPS at recall target.
5. **Build pipeline**: at 5B, builds take long; GPU builds and incremental indexes (FreshDiskANN-style) are needed.

Roadmap: Q1 to Q2: measure quality-per-byte frontier, adopt int8 and MRL prefixes (likely 2 to 4x savings immediately). Q2 to Q4: introduce SSD cold tier and value-based tiering; routed sharding. Year 2: GPU build pipeline; re-evaluate hardware. Milestones each with cost and recall SLOs. Expected outcome: 5B served at 1.5 to 3x today's cost rather than 20x.

</details>

**Follow-ups:**

- The model team insists 2x dimension gives +1% offline recall. How do you decide? (Measure after quantisation and end to end; compare against equal-cost alternatives.)

**Red flags:**

- Linear scaling of hardware as the plan.

#### Q07.21 — Post-mortem: filtered search outage
`Level: Principal` · `Type: Strategy` · `Time: ~15 min`

**Ask:** After migrating a multi-tenant enterprise search product to a new vector engine, small tenants started getting empty or irrelevant results, and one tenant saw another tenant's documents in a debug log. Write the post-mortem and the systemic fixes.

**Listen for:**

- Post-filtering with tenant filter on a shared index: low selectivity for small tenants
- Security: tenant isolation enforced in an approximate path, cache or debug leakage
- Testing gaps: benchmarks on unfiltered or large-tenant workloads
- Fixes: physical isolation or per-tenant partitions, filter enforcement as a hard security boundary, selectivity-aware planning, tests per tenant size
- Process: security review for retrieval changes

<details markdown="1">
<summary>Model answer</summary>

Likely mechanism: the new engine used a shared global HNSW with post-filtering (or in-graph filtering) on tenant id. For a tenant holding 0.01% of vectors, searching top-$k'$ globally and filtering leaves few or no results; in-graph filtering fails to connect. The engine then returned partial or empty lists, and a fallback path relaxed filters or returned global results that were then filtered in the application, where a debug log printed pre-filter candidates including other tenants' documents. Quality incident plus security incident.

Contributing factors: benchmarks measured unfiltered recall and latency on large tenants; no tests by tenant size; tenant isolation treated as a relevance filter rather than a security boundary; debug logging of unfiltered candidates; migration rolled out to all tenants at once.

Fixes:

1. **Isolation by design**: tenant id is a hard partition: per-tenant indexes for small tenants (brute-force over small sets is fast and exact), sharded partitions for large tenants. Never retrieve across tenants and filter afterwards.
2. **Defence in depth**: authorisation check on every returned document at the API layer; no logging of unauthorised candidates; security review for any retrieval path change.
3. **Selectivity-aware planning** for remaining filters within a tenant.
4. **Testing**: benchmark and regression suites stratified by tenant size and filter selectivity; minimum result count SLO; synthetic small tenants.
5. **Rollout**: migrate tenants gradually by size class with shadow comparison of results.

Lesson: in multi-tenant retrieval, filters are not just relevance features; some are security boundaries, and approximate algorithms must never be on the enforcement path.

</details>

**Follow-ups:**

- How many per-tenant indexes can one host hold? (Memory per tenant plus per-index overhead; group small tenants into brute-force buckets.)

**Red flags:**

- Treats the leak as a logging bug only.

#### Q07.22 — A three-year bet on the retrieval substrate
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Your company runs a dedicated vector-search platform alongside a Lucene-based lexical stack. Leadership hears three pitches: generative retrieval will make ANN indexes obsolete, long-context LLMs will make retrieval less important, and multi-vector late interaction is the future. You own the three-year retrieval infrastructure roadmap. What do you invest in, what do you hedge, and what do you stop?

**Listen for:**

- Separating what is changing (representations, scoring) from what is durable (a fast, filterable, updatable top-$k$ primitive).
- Evidence-based view of each pitch, including where it genuinely wins.
- Convergence of lexical and vector stacks into one engine as an explicit option.
- Portfolio thinking: a core bet, hedges sized as options, explicit kill criteria.
- Organisational consequences: team shape, migration cost, who owns embeddings.

<details markdown="1">
<summary>Model answer</summary>

**Frame first.** Every candidate future still needs a primitive that takes a query representation and returns the top few hundred items from a large, changing, filtered corpus within tens of milliseconds. What varies is the representation (dense, sparse, multi-vector, semantic IDs) and where scoring happens. So the durable asset is a retrieval engine that is representation-agnostic, supports filters and freshness, and has strong evaluation tooling. The bet is on that, not on a specific index type.

**Assessing the pitches.**

- *Generative retrieval* (see [generative retrieval](./09_generative_retrieval.md)): strong in recommendation with semantic IDs, where it can model sequences and share capacity with the ranker. Weak spots are corpus churn (new items need IDs and often retraining), hard filters, and serving cost of beam decoding. I expect it to become a complementary candidate source, not a replacement, within three years. Hedge: one production experiment in recsys with clear success criteria.
- *Long context:* reduces the need for precise top-1 retrieval in RAG and raises the value of recall at 50-200. It does not remove retrieval over millions of documents; token cost and latency at that scale are prohibitive. Net effect: shift tuning from precision to recall, invest in cheaper candidate generation. No platform change needed.
- *Late interaction* (see [late interaction](./08_cross_encoders_late_interaction_and_distillation.md)): real quality gains, especially out of domain, but storage is tens of vectors per document. Compression (residual codes, token pruning) makes it viable for mid-sized corpora. Hedge: make the engine support multi-vector documents so teams can opt in.

**What I invest in (core, roughly 60-70% of effort).**

1. One hybrid engine: dense, learned sparse (see [learned sparse retrieval](./05_lexical_and_learned_sparse_retrieval.md)) and lexical in one index with shared filtering, deletes and segment management. Running two stacks doubles freshness bugs and makes hybrid scoring a cross-system join.
2. Quantisation tiers (int8, binary, PQ) with float rescoring as a standard feature, because memory cost dominates the bill.
3. Embedding lifecycle tooling: versioned indexes, dual-serving during migration, backfill pipelines. This is what slows every model team today.
4. Evaluation: exact ground truth sampling, recall monitoring in production, downstream-metric dashboards.

**Hedges (20-30%).** Multi-vector support; a semantic-ID serving path shared with the recsys team; GPU search for batch and offline workloads.

**Stop.** Bespoke per-team indexes and forks of open-source libraries without an upstream plan; custom index research that does not move a product metric.

**Kill and promote criteria.** Decide in writing: for example, if generative retrieval matches the dense candidate source on recall@500 and freshness lag under a day in two surfaces, promote it to core; if late interaction does not show at least a 2-point nDCG gain after the ranker on our data, keep it opt-in only.

**Org.** Platform owns the engine and lifecycle; model teams own embeddings and evaluation sets; a small applied research pod owns the hedges with a twice-yearly review. The roadmap is a portfolio reviewed against evidence, not a bet on one paper.

</details>

**Follow-ups:**

- What would make you merge the vector platform into the lexical team, or the reverse?
- How do you prevent the hedge projects from becoming permanent orphans?
- Which signal in the next twelve months would most change your plan?

**Red flags:**

- Betting the platform on one trend without evidence on your own data.
- Dismissing all three pitches as hype.
- No kill criteria, no org implications.

#### Q07.23 — The vector platform bill doubled in a year
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Your internal multi-tenant vector-search platform serves 30 teams. Its infrastructure cost doubled in twelve months while query volume grew only 25%. Finance wants a plan. Walk me through how you would diagnose where the money goes, what levers you pull, and what governance you put in place so this does not recur.

**Listen for:**

- Decomposing cost into memory-resident bytes, compute per query, replicas, and build or re-index jobs.
- Recognising the usual culprits: duplicated indexes per model version, higher-dimensional fp32 embeddings, over-provisioned replicas, idle tenants.
- Levers with quantified impact: quantisation, dimension truncation, tiering by access pattern, TTLs on old versions, right-sizing.
- Unit economics and chargeback or showback so tenants see the cost of their choices.
- Quality guardrails so cost cuts do not silently degrade products.

<details markdown="1">
<summary>Model answer</summary>

**Diagnose with a cost model, not anecdotes.** Cost scales roughly as

$$
\text{cost} \approx \sum_{\text{indexes}} \Big( N \cdot b \cdot r \cdot c_{\text{mem}} + \text{QPS} \cdot w \cdot c_{\text{cpu}} \Big) + \text{build and backfill},
$$

where $N$ is vectors, $b$ bytes per vector including index overhead, $r$ replicas, and $w$ CPU work per query. Since QPS rose only 25%, the doubling almost certainly came from the memory term or from builds. Produce a per-tenant, per-index table of $N$, $b$, $r$, QPS and last-queried time.

**What I usually find.**

- *Version sprawl:* teams migrated from a 384-d to a 1024-d fp32 model and kept the old index "just in case". Bytes per vector went from 1.5 KB to 4 KB and the corpus is stored twice.
- *Defaults no one revisited:* fp32 everywhere, HNSW with large $M$ adding hundreds of bytes per node, three replicas for internal tools at 2 QPS.
- *Zombie indexes:* experiments never torn down. Often 10-20% of memory has not served a query in thirty days.
- *Re-index churn:* daily full rebuilds where incremental updates would do.

**Levers, ordered by impact per unit of risk.**

1. Delete zombies and old versions with a TTL after migration (bounded dual-serving window, for example 30 days). Pure savings.
2. Right-size replicas to measured QPS and availability tier; separate latency-critical tenants from batch ones.
3. Make int8 the platform default (4 times smaller than fp32, typically under 1 point of recall loss), and offer binary or PQ with rescoring for large corpora. Offer Matryoshka truncation where the model supports it.
4. Tier storage: hot tier in RAM, warm tier on SSD with a DiskANN-style graph, cold tier as flat files for batch jobs. Many long-tail tenants fit the warm tier at a fraction of RAM cost.
5. Move offline and batch similarity workloads to GPU brute force at scheduled times rather than keeping always-on serving replicas.

Combined, these typically cut the bill by 40-60% without measurable product impact, but every lever ships behind a quality check.

**Guardrails.** For each tenant, the platform runs a recall probe (sampled exact search) and the tenant owns a downstream metric. Any cost change that drops recall@k below the tenant's declared floor is rolled back automatically.

**Governance so it does not recur.**

- *Showback, then chargeback:* monthly per-team bill in units teams understand (cost per million vectors stored, per million queries). Visibility alone changes behaviour; chargeback once the numbers are trusted.
- *Quotas and admission:* new indexes declare size, QPS, SLO tier, owner and expiry. Defaults are cheap; expensive options need a justification.
- *Unit-cost OKR for the platform team:* cost per million queries at fixed recall, tracked quarterly, so the platform is rewarded for efficiency rather than headcount growth.
- *Embedding model reviews:* a new embedding dimension or precision is a capacity decision; platform signs off with a cost estimate.

The principal-level point is that cost is a product of defaults and incentives. Fix the defaults, make costs visible, and the bill follows.

</details>

**Follow-ups:**

- A tenant refuses int8 claiming quality loss. How do you resolve it?
- How would you price the warm tier so teams actually use it?
- What do you do when one tenant's growth will exceed the platform's capacity plan next quarter?

**Red flags:**

- Jumping to "switch vendor" or "rewrite the index" without a cost breakdown.
- Cost cuts with no quality guardrail.
- No mechanism to change tenant behaviour.

## Case study / design exercise

**Prompt.** Design the vector retrieval tier for a global image-and-text marketplace search: 2B listing embeddings (512-d from a CLIP-style model), 60k peak QPS across three regions, retrieval p99 budget 25 ms, filters on country, category and availability, 20M listing changes per day, model refreshed quarterly.

**Constraints to provide on request.** Re-ranker takes 500 candidates. 70% of traffic hits 15% of listings. Budget roughly equal to 200 high-memory machines (1 TB RAM, 64 cores, 4 TB NVMe each) across all regions, or a mix with GPUs at 3x the price per machine.

**Expected phases.**

1. Requirements and numbers (5 min): memory per representation, QPS per region, filter selectivity distribution.
2. Index choice and layout (10 min): quantisation, dimension, tiering, sharding, replication.
3. Filters and freshness (10 min): partitioning by country, planner, delta index, deletes.
4. Model refresh and validation (5 min): backfill, build, cutover.
5. Benchmarking and monitoring (5 to 10 min): recall probes, SLOs, cost.

| Area | Meets bar (Staff) | Exceeds bar (Principal) |
|---|---|---|
| Capacity math | Correct memory and QPS arithmetic | Cost-optimal mix of RAM, SSD and GPU with headroom and regional failover |
| Index design | Reasonable index with tuned parameters | Tiering by popularity, MRL prefixes, quantisation chosen on equal-byte frontiers |
| Filters and freshness | Partitioning and delta index | Selectivity planner, per-bucket recall SLOs, deletion and drift management |
| Operations | Re-index plan with validation | Version-aware routing, canaries, recall probes, rollback, cost tracking |

<details markdown="1">
<summary>Reference solution sketch</summary>

**Numbers.** 2B x 512-d float32 = 4 TB; int8 = 1 TB; MRL 256-d prefix int8 = 512 GB; PQ64 = 128 GB. 60k QPS global, say 25k peak in the largest region.

**Layout per region.** Partition by country groups (queries always specify country), which splits the corpus unevenly; within large partitions, shard by size. Hot tier: the 15% of listings receiving 70% of traffic plus fresh listings, 300M vectors, served from RAM as HNSW over 256-d int8 prefixes ($300\text{M} \times 256 = 77$ GB of vectors plus ~40 GB graph with $M = 16$), re-scored with full 512-d vectors held in RAM for the top 2,000 (300M x 512 bytes in int8 = 154 GB, still fits within a few hosts). Cold tier: remaining 1.7B in DiskANN on NVMe with PQ in RAM (1.7B x 32 bytes = 54 GB), queried in parallel with a smaller quota (e.g., 150 of 500 candidates), latency ~10 ms.

**Replication.** Hot-tier HNSW replica handles ~3k to 5k QPS per host at efSearch tuned for 95% recall@500; 25k QPS needs ~8 replicas per shard group plus N+2. DiskANN cold tier: IOPS-bound; replicas sized to keep SSD utilisation below 50%.

**Filters.** Country by partition; category via planner (pre-filter brute force for small categories, in-filter for medium, post-filter for broad); availability via real-time bitmap.

**Freshness.** 20M changes per day into a delta HNSW per partition, merged nightly into the hot tier; tombstones for removals; cold-tier rebuild weekly.

**Refresh.** Quarterly model: GPU backfill of 2B items (~a day on a modest GPU pool), GPU-built graphs, recall probes, blue-green per region with version-aware routing, canary, ramp.

**Monitoring.** Recall probes daily per tier and per filter-selectivity bucket, latency per tier, empty-result rate, freshness lag, cost per million queries.

</details>

## Rapid-fire round

1. Memory for 100M x 768-d float32?
2. What does efSearch control?
3. Typical HNSW $M$ range?
4. Bytes per vector for PQ with $m = 16$ and 8-bit codes?
5. Size of the ADC lookup table for $m = 16$?
6. Why does post-filtering fail at low selectivity?
7. What does $\alpha > 1$ do in Vamana?
8. Why is inner product not a metric?
9. Rule-of-thumb nlist for 1B vectors?
10. What is fast-scan PQ?
11. Why benchmark with real query-tower outputs rather than database vectors?
12. What is a recall probe?
13. When is brute force the right answer?
14. What does ScaNN's anisotropic loss penalise more?

<details markdown="1">
<summary>Answers</summary>

1. $10^8 \times 768 \times 4 = 307$ GB.
2. Beam width (candidate list size) during layer-0 search: recall vs latency.
3. 16 to 64.
4. 16 bytes.
5. $16 \times 256$ entries (4,096 floats, 16 KB).
6. You need $k' \approx k/s$ candidates; for small $s$ that is impractically large, and lists come back short or empty.
7. Keeps longer edges during pruning, reducing hop count (crucial on SSD).
8. No triangle inequality, and a point need not be its own nearest neighbour.
9. Roughly 65k to 262k (between $\sqrt{N}$ and $16\sqrt{N}$, often with HNSW over centroids).
10. 4-bit PQ with lookup tables held in SIMD registers for very fast scanning.
11. Query embeddings can be out of distribution relative to database vectors, changing index behaviour.
12. A periodic job comparing ANN results to exact search on sampled production queries.
13. Small corpora, small filtered subsets, re-scoring shortlists, ground truth, and GPU batch jobs.
14. The component of the quantisation residual parallel to the data vector.

</details>

## Preparation notes for candidates

- Do the arithmetic fluently: bytes per vector for every representation, graph overhead, QPS per replica, shard counts.
- Build an HNSW and an IVF-PQ index with FAISS on a million real embeddings; sweep parameters and plot recall-latency curves; then add a filter and watch recall collapse at low selectivity.
- Understand the MIPS reduction and when it hurts.
- Know the design ideas of DiskANN and why they matter on SSD.
- Traps: quoting QPS without recall; benchmarking with database vectors as queries; ignoring filters, deletes and model refreshes; treating approximate filtering as a security boundary.

## Further reading

- Jégou, Douze and Schmid, 2011, *Product Quantization for Nearest Neighbor Search* — PQ and ADC.
- Ge et al., 2013, *Optimized Product Quantization* — OPQ rotations.
- Malkov and Yashunin, 2018, *Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs* — HNSW.
- Subramanya et al., 2019, *DiskANN: Fast Accurate Billion-point Nearest Neighbor Search on a Single Node* — Vamana and SSD-resident search.
- Singh et al., 2021, *FreshDiskANN: A Fast and Accurate Graph-Based ANN Index for Streaming Similarity Search*.
- Guo et al., 2020, *Accelerating Large-Scale Inference with Anisotropic Vector Quantization* — ScaNN.
- Johnson, Douze and Jégou, 2019, *Billion-scale Similarity Search with GPUs* — FAISS GPU.
- Ootomo et al., 2023, *CAGRA: Highly Parallel Graph Construction and Approximate Nearest Neighbor Search for GPUs*.
- Bachrach et al., 2014, *Speeding Up the Xbox Recommender System Using a Euclidean Transformation for Inner-Product Spaces* — MIPS to L2 reduction.
- Patel et al., 2024, *ACORN: Performant and Predicate-Agnostic Search Over Vector Embeddings and Structured Data* — filtered graph search.
- Gollapudi et al., 2023, *Filtered-DiskANN: Graph Algorithms for Approximate Nearest Neighbor Search with Filters*.
- Aumüller, Bernhardsson and Faithfull, 2020, *ANN-Benchmarks: A Benchmarking Tool for Approximate Nearest Neighbor Algorithms*.
- Simhadri et al., 2022, *Results of the NeurIPS'21 Challenge on Billion-Scale Approximate Nearest Neighbor Search*.
- Douze et al., 2024, *The Faiss Library* — a modern overview of index families and trade-offs.
