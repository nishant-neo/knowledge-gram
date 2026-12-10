---
title: "25 - Graph Learning and Knowledge Graphs"
tags: [interviews, graphs, gnn, knowledge-graphs, link-prediction, recommendation, search, graphrag]
---

# 25. Graph learning and knowledge graphs

[Contents](../README.md) | [Previous: Staff and principal leadership](./24_staff_and_principal_leadership.md) | [Next: Reinforcement learning for recommendation](./26_reinforcement_learning_for_recommendation.md)

> *Every interaction log is already a graph; the only question is how many hops you can afford to believe.*

## Why this matters at Staff and Principal level

Search, recommendation and ads systems are graphs whether or not anyone draws them. Users click items, queries click documents, advertisers bid on keywords, people follow people, items co-occur in sessions, and entities relate to entities in a knowledge base. Matrix factorisation is a one-hop graph model; a two-tower model whose user tower consumes the engagement history is a one-hop neighbourhood aggregator with a learned pooling. Graph learning is the discipline of exploiting the second, third and fourth hop: the signal that a cold item is engaged by users who also engaged a warm item that is semantically close to a query you have seen before.

At Staff level the bar is mechanism plus scale. A candidate should derive the GCN propagation rule from the spectral view, explain why LightGCN throws away the very parts of GCN that make it a neural network and still wins on collaborative filtering, quantify the neighbourhood explosion of a three-layer GNN with realistic fan-outs, and know how PinSage and Pixie actually run on billions of nodes. They should spot evaluation leakage in a link-prediction pipeline within minutes, because it is the most common reason graph models look brilliant offline and flat online.

At Principal level the questions become about whether to build graph infrastructure at all. Graph systems are expensive: a separate storage layer, sampling services, distributed training that does not look like the rest of the recsys stack, embedding refresh pipelines, and a knowledge graph that needs curation forever. The strongest Principal candidates can say precisely when a graph beats a well-tuned two-tower with sequence features (sparse users, cold items, multi-hop social signal, entity-centric search) and when it does not (dense engagement, rich content features, tight freshness budgets), and can design a migration that captures most of the graph signal as features before committing to a GNN platform.

Where senior candidates plateau: they can name GCN, GraphSAGE and GAT but cannot say what the normalisation does, believe deeper GNNs are better, evaluate link prediction with random edge splits on a graph that still contains the test edges, and propose "use a GNN" for problems where the user history is already a perfect one-hop neighbourhood. On knowledge graphs, they know TransE as a formula but not which relation patterns it provably cannot model, and they treat GraphRAG as a product rather than an expensive indexing strategy with specific strengths.

## Level calibration

| Dimension | Senior | Staff | Principal |
|---|---|---|---|
| Mechanism | Knows GCN, GraphSAGE, node2vec at the formula level | Derives GCN from spectral filters; explains LightGCN ablations, over-smoothing and over-squashing | Connects graph inductive biases to product properties such as cold start, diversity and social trust |
| Scale | Trains on a sampled subgraph with a library | Quantifies fan-out cost, chooses between sampling, clustering and precomputed propagation; designs MapReduce inference | Owns graph storage, sampling and embedding refresh as a platform with cost and freshness SLOs |
| Evaluation | Random edge split, AUC | Temporal splits, message-passing versus supervision edges, hard negatives, degree-bias checks | Defines offline-to-online contracts for graph candidates; knows which offline wins historically translated |
| Knowledge graphs | TransE formula | RotatE relation patterns, entity linking pipeline, KG features in ranking | KG strategy: build versus license, curation cost, KG plus LLM architectures such as GraphRAG |
| Judgement | Proposes GNN by default | Knows when a two-tower with history features already captures the graph | Sequences investments: graph features first, GNN only where multi-hop signal is measurably missing |

## Primer: what you must own

This primer covers how graphs show up in search, recommendation and ads, and the main families of models that learn from them: random walks, graph neural networks (GNNs), knowledge graph embeddings and graph-augmented LLM retrieval. It moves from the graphs you already have, through walk-based methods and the theory behind GCNs, to the systems that made GNNs work at billions of nodes, and then to the production questions: evaluation leakage, serving, freshness and when a graph is not worth it. Each section starts with the idea in one sentence, builds intuition with a small example, and only then gives formulas, with every symbol defined. Diagrams show the pipelines where the flow matters.

### 1. Graphs that already exist in your stack

**The idea in one sentence.** Before you build any graph model, list the graphs your logs already contain, because each one has its own density, noise and natural use.

**Building intuition.** Every click in your logs is an edge between a user node and an item node; every follow is an edge between two users. You do not need to "create" graphs; you need to notice them.

| Graph | Nodes and edges | Typical use | Main pathology |
|---|---|---|---|
| User-item bipartite | Users, items; click, purchase, watch | Collaborative filtering, candidate generation | Popularity skew, exposure bias |
| Item-item co-engagement | Items; co-click or co-purchase within session or user | Related items, item-to-item retrieval, PinSage-style embeddings | Hub items connect everything |
| Social | Users; follow, friend, message | PYMK, social proof features, feed ranking | Reciprocity leakage, privacy |
| Query-document click | Queries, documents; clicks weighted by position-debiased CTR | Query rewriting, document expansion, weak labels | Position bias, navigational hubs |
| Knowledge graph | Entities; typed relations | Entity cards, query understanding, explainable recs | Incompleteness, curation cost |

Some jargon in the table: a **bipartite** graph has two kinds of nodes, and edges only go between kinds (user to item, never user to user). **PYMK** is "People You May Know". A **hub** is a node with a very large number of edges, such as a viral item or a celebrity account. **Exposure bias** means you only observe engagement on items that were shown, so the graph reflects past ranking decisions as well as taste.

**The bipartite graph is the parent of the others.** The user-item graph is the one everything else derives from. **Projecting** it onto items means linking two items whenever the same user engaged both; that gives the co-engagement graph. Projecting onto users (two users are linked if they engaged the same item) gives a user similarity graph.

The diagram below shows how the derived graphs come from the raw logs.

```mermaid
flowchart LR
    L[Engagement logs] --> B[User-item bipartite graph]
    B -->|project onto items| I[Item-item co-engagement graph]
    B -->|project onto users| U[User-user similarity graph]
    I --> W[Weight by lift or PMI, cap heavy users]
    W --> R[Related items and item-to-item retrieval]
```

**Why projections explode.** Projections densify quadratically in node degree. A user who engaged $n$ items creates $n(n-1)/2$ item pairs. With $n = 1{,}000$, that is $1{,}000 \times 999 / 2 = 499{,}500$, roughly 500,000 item-item pairs from a single user. A handful of heavy users (or bots) can dominate the whole item graph. That is why production pipelines:

- cap per-user contributions (for example, only the most recent few hundred engagements per user count);
- downweight heavy users with an inverse-user-frequency term, analogous to IDF in text search (a word that appears in every document says little; a user who clicks everything says little about any pair);
- threshold edges by a **lift** or **pointwise mutual information (PMI)** score rather than raw co-occurrence count.

**A worked example of lift versus raw counts.** Suppose there are 10,000 users. Two niche items X and Y are each engaged by 100 users, and 20 users engaged both. Two very popular items P and Q are each engaged by 5,000 users, and 2,600 engaged both.

Lift compares how often a pair co-occurs with how often it would co-occur by chance:

$$
\mathrm{lift}(x, y) = \frac{P(x, y)}{P(x)\,P(y)}, \qquad \mathrm{PMI}(x, y) = \log \mathrm{lift}(x, y)
$$

Here $P(x)$ is the fraction of users who engaged item $x$, and $P(x, y)$ is the fraction who engaged both.

- Niche pair: $P(X) = P(Y) = 0.01$, $P(X, Y) = 0.002$, so lift $= 0.002 / 0.0001 = 20$ and PMI $= \ln 20 \approx 3.0$.
- Popular pair: $P(P) = P(Q) = 0.5$, $P(P, Q) = 0.26$, so lift $= 0.26 / 0.25 = 1.04$ and PMI $\approx 0.04$.

The raw count says P and Q (2,600 co-engagements) are 130 times more related than X and Y (20). Lift says the opposite: X and Y co-occur 20 times more than chance, while P and Q co-occur barely more than chance because almost everyone engages popular items. Lift is the better signal for "related items".

**The query-document click graph.** This graph deserves special mention because it powered a generation of search systems before neural retrieval. Queries and documents are nodes; a click is an edge. Random walks on it (Craswell and Szummer, 2007) give query-to-document and query-to-query similarity: two queries that click the same documents are near-synonyms even with no lexical overlap. For example, "cheap flights" and "budget airfare" share no words, but if both lead to clicks on the same travel sites, a two-step walk (query to document to query) connects them. It remains a cheap, strong source of query rewrites and of weak labels for bi-encoder training (see [Search: query understanding and relevance](./16_search_query_understanding_and_relevance.md)).

**Why it matters in practice.** The cheapest graph win is often not a model at all, but a well-cleaned projection (capped, IUF-weighted, lift-thresholded) used directly as a candidate source or as features.

### 2. Random-walk embeddings: DeepWalk and node2vec

**The idea in one sentence.** Treat random walks on a graph as sentences and train word2vec on them, so that nodes which often appear near each other on walks get similar vectors.

**Building intuition.** In word2vec, words that appear in similar contexts ("coffee" and "tea" both appear near "cup") end up with similar embeddings. A random walk on a graph produces a sequence of nodes, which looks exactly like a sentence. If item A and item B keep showing up within a few steps of each other on walks, they are probably related, and word2vec will place them close together.

**DeepWalk.** DeepWalk (Perozzi et al., 2014) generates truncated uniform random walks from every node and feeds them as "sentences" to skip-gram with negative sampling. "Truncated" means each walk stops after a fixed length; "uniform" means each step picks a neighbour with equal probability (or in proportion to edge weight). **Skip-gram** trains each node's vector to predict the nodes around it in a window; **negative sampling** makes this cheap by contrasting each true neighbour with a few random nodes. Nodes that co-occur within a window on walks get similar embeddings.

**node2vec: steering the walk.** node2vec (Grover and Leskovec, 2016) biases the walk with a second-order Markov chain, which means the next step depends on where you are *and* where you just came from. Having just moved from $t$ to $v$, the unnormalised probability of stepping to neighbour $x$ is $\alpha_{pq}(t,x) \cdot w_{vx}$ with

$$
\alpha_{pq}(t,x) = \begin{cases} 1/p & \text{if } d_{tx} = 0 \\ 1 & \text{if } d_{tx} = 1 \\ 1/q & \text{if } d_{tx} = 2 \end{cases}
$$

Here $t$ is the previous node, $v$ the current node, $x$ a candidate next node, $w_{vx}$ the weight of edge $(v, x)$, and $d_{tx}$ the shortest-path distance between $t$ and $x$. Distance 0 means going straight back to $t$; distance 1 means $x$ is also a neighbour of $t$ (staying local); distance 2 means moving away from $t$. The parameter $p$ is the "return" parameter and $q$ the "in-out" parameter.

**A worked example.** You just walked from $t$ to $v$. Node $v$ has three neighbours, all with edge weight 1: $t$ itself ($d = 0$), $x_1$ which is also connected to $t$ ($d = 1$), and $x_2$ which is not ($d = 2$).

| Setting | Weight to $t$ | Weight to $x_1$ | Weight to $x_2$ | Probabilities |
|---|---|---|---|---|
| $p = 4$, $q = 0.5$ | 0.25 | 1 | 2 | 0.08, 0.31, 0.62 |
| $p = 0.25$, $q = 4$ | 4 | 1 | 0.25 | 0.76, 0.19, 0.05 |

(The probabilities come from dividing each weight by the row sum, 3.25 and 5.25 respectively.) The first setting pushes the walk outward; the second keeps it circling near where it started.

Small $p$ encourages backtracking (local, BFS-like); small $q$ pushes outward (DFS-like). Low $q$ captures **homophily** (community membership: nodes in the same cluster get similar vectors), high $q$ captures **structural equivalence** (nodes playing similar roles, such as hubs, get similar vectors even if they are far apart). In recsys the useful regime is almost always homophily, because "users who like this also like that" is a community signal.

**The thing nobody tells you: it is matrix factorisation in disguise.** Qiu et al. (2018, NetMF) showed DeepWalk with window $T$ and $b$ negative samples implicitly factorises

$$
\log\left(\frac{\mathrm{vol}(G)}{bT}\left(\sum_{r=1}^{T} (D^{-1}A)^r\right) D^{-1}\right),
$$

Here $A$ is the adjacency matrix ($A_{ij}$ is the weight of the edge between $i$ and $j$), $D$ is the diagonal degree matrix, $D^{-1}A$ is the random-walk transition matrix (row $i$ gives the probability of stepping from $i$ to each neighbour), $(D^{-1}A)^r$ gives $r$-step transition probabilities, and $\mathrm{vol}(G)$ is the sum of all degrees. The expression is a log of a multi-hop transition matrix, exactly as word2vec factorises a shifted PMI matrix. So DeepWalk is a smoothed multi-hop co-occurrence factorisation: it learns low-rank vectors whose dot products approximate "how likely is a walk from $i$ to reach $j$ within $T$ steps, compared with chance".

**Three limitations to name.**

- **Transductive.** There is no embedding for unseen nodes without retraining. A new item has no vector until the next training run.
- **No node features.** Only graph structure is used, so content (text, images, price) is ignored.
- **Not aligned across retrains.** Two runs give spaces related by an arbitrary rotation, so every downstream consumer (indexes, rankers using the vectors as features) must be refreshed together.

### 3. Pixie: random walks as a serving algorithm

**The idea in one sentence.** Instead of training embeddings, run many short random walks at request time from the user's recent items and recommend whatever the walks visit most.

**Building intuition.** Pinterest's graph links pins (images) to boards (user-curated collections). Hop from a pin you liked to a board containing it, then to another pin on that board, and repeat: you mostly land on pins people group with yours. Do this thousands of times and the most visited pins are good recommendations, with no model training.

Pixie (Eksombatchai et al., 2018) at Pinterest uses random walks not to train embeddings but to answer queries directly. Given a user's recent pins as query nodes on the pin-board bipartite graph, it runs many short random walks with restart from each query pin, counts visits to pins, and returns the top visited pins as recommendations.

The diagram below shows one Pixie request.

```mermaid
flowchart LR
    Q[Recent pins of the user] --> B[Walk budget per query pin]
    B --> W[Short biased walks with restart]
    W --> C[Visit counts per query pin]
    C --> M[Combine with multi-query boost]
    M --> S[Early stop reached]
    S -->|no| W
    S -->|yes| T[Top visited pins returned]
```

**Key engineering ideas.**

- **Walks with restart.** Each walk length is drawn from a geometric-like distribution, so visit counts approximate **personalised PageRank (PPR)** from the query pin. PPR is the stationary probability of being at each node when, at every step, you jump back to the start node with some probability. It measures "how close is this node to my start node, counting all paths".
- **Biased walks.** Edge choice can be biased by user features (language, topic), personalising without retraining anything. A Spanish-speaking user's walks prefer boards with Spanish content.
- **Multiple query pins.** Each query pin gets a walk budget scaled by its importance and degree, and visit counts are combined with a boost that rewards pins reached from several query pins:

$$
V[p] = \left(\sum_{q} \sqrt{V_q[p]}\right)^2
$$

Here $V_q[p]$ is the number of visits to candidate pin $p$ from walks started at query pin $q$, and $V[p]$ is the combined score. Agreement across queries beats a big count from one.

**A worked example of the boost.** A user has two query pins, $q_1$ and $q_2$. Candidate A was visited 25 times from $q_1$ and never from $q_2$. Candidate B was visited 9 times from each. A plain sum gives A 25 and B 18, so A wins. The boost gives A $(\sqrt{25} + 0)^2 = 25$ and B $(\sqrt 9 + \sqrt 9)^2 = (3 + 3)^2 = 36$, so B wins. B is relevant to both of the user's interests, which is usually the better recommendation.

- **Early stopping.** Stop walking when $n_p$ pins have each been visited at least $n_v$ times. The top of the ranking stabilises long before the full budget is spent, giving large latency savings with little quality loss.
- **Graph pruning.** Remove high-entropy boards (topically diffuse boards such as "Stuff I like") and cap pin degree, which both improves quality and shrinks memory.
- **Single-machine in-memory graph.** The pruned graph (billions of nodes and edges) fits in the RAM of one large machine, replicated for throughput. No distributed graph query at serving time.

**Why it matters in practice.** Pixie is the canonical answer to "how do you do real-time graph recommendation without a GNN": the graph is updated by periodic rebuild, the personalisation is entirely in the query set, and new engagements take effect the moment they enter the query set. A pin the user saved ten seconds ago can drive recommendations on the next request.

### 4. From spectral filters to GCN

**The idea in one sentence.** A graph convolutional network (GCN) layer is a cheap, one-hop approximation of a "low-pass filter" on the graph: each node replaces its features with a degree-weighted average of itself and its neighbours, then applies a learned linear map.

**Building intuition.** Put a value on each node, such as "how much this user likes jazz". A **smooth** signal changes little across edges; a **high-frequency** signal flips sign from node to node. Spectral graph theory separates the two using eigenvectors of the Laplacian as a "Fourier basis", and GCN is that theory simplified until it is just "average over neighbours".

The diagram below shows the chain of simplifications covered in this section.

```mermaid
flowchart LR
    S[Spectral convolution: full eigendecomposition] --> C[ChebNet: polynomial of order K, K-hop local]
    C --> K1[Kipf and Welling: K equals 1, lambda max about 2]
    K1 --> T[Tie the two parameters]
    T --> R[Renormalisation trick: add self-loops]
    R --> G[GCN layer: normalised neighbour average then weights]
```

**The spectral setup.** Let $A$ be the adjacency matrix, $D$ the degree matrix (diagonal, with $D_{ii}$ the number or total weight of edges at node $i$), and the symmetric normalised Laplacian

$$
L = I - D^{-1/2} A D^{-1/2} = U \Lambda U^\top
$$

Here $U$ holds the eigenvectors of $L$ as columns and $\Lambda$ is the diagonal matrix of eigenvalues. Eigenvalues lie in $[0, 2]$; eigenvectors are the graph Fourier basis, with small eigenvalues corresponding to smooth signals. A spectral convolution of a node signal $x$ (one number per node) with filter $g_\theta$ is

$$
g_\theta \star x = U \, g_\theta(\Lambda) \, U^\top x.
$$

Read it right to left: $U^\top x$ transforms the signal into the frequency domain, $g_\theta(\Lambda)$ scales each frequency by a learned amount, and $U$ transforms back.

**Making it cheap.** This costs $O(n^2)$ and needs the eigendecomposition, which is hopeless for millions of nodes. ChebNet (Defferrard et al., 2016) approximates $g_\theta(\Lambda)$ by a $K$-th order Chebyshev polynomial in $\tilde\Lambda = 2\Lambda/\lambda_{\max} - I$ (the eigenvalues rescaled to $[-1, 1]$), which turns the filter into a polynomial in $L$. A polynomial of degree $K$ in $L$ only mixes information from nodes up to $K$ hops apart, hence $K$-hop localised and computable with sparse matrix products, without any eigenvectors.

Kipf and Welling (2017) take $K = 1$ and $\lambda_{\max} \approx 2$:

$$
g_\theta \star x \approx \theta_0 x + \theta_1 (L - I) x = \theta_0 x - \theta_1 D^{-1/2} A D^{-1/2} x.
$$

Here $\theta_0$ and $\theta_1$ are the two filter parameters. The step from the middle to the right uses $L - I = -D^{-1/2} A D^{-1/2}$.

Tie parameters with $\theta = \theta_0 = -\theta_1$ to get $\theta (I + D^{-1/2} A D^{-1/2}) x$. The operator $I + D^{-1/2} A D^{-1/2}$ has eigenvalues in $[0, 2]$, so stacking layers can explode or vanish (repeatedly multiplying by numbers up to 2 grows, by numbers near 0 shrinks). The **renormalisation trick** replaces it with $\tilde D^{-1/2} \tilde A \tilde D^{-1/2}$ where $\tilde A = A + I$ (add a self-loop to every node) and $\tilde D$ is its degree matrix. With multi-channel features $H$ and weights $W$:

$$
H^{(l+1)} = \sigma\left(\hat A H^{(l)} W^{(l)}\right), \qquad \hat A = \tilde D^{-1/2} \tilde A \tilde D^{-1/2}.
$$

Here $H^{(l)}$ is the matrix of node representations at layer $l$ (one row per node), $W^{(l)}$ is the learned weight matrix of layer $l$, and $\sigma$ is a nonlinearity such as ReLU.

Per node:

$$
h_i' = \sigma\left(\sum_{j \in N(i) \cup \{i\}} \frac{1}{\sqrt{\tilde d_i \tilde d_j}} W h_j\right)
$$

Here $N(i)$ is the set of neighbours of $i$ and $\tilde d_i$ is the degree of $i$ counting the self-loop. The symmetric normalisation means a hub neighbour contributes less per edge, and a hub node receives a damped sum.

**A worked example.** Take a path of three nodes, 1 to 2 to 3. With self-loops the degrees are $\tilde d = (2, 3, 2)$, and

$$
\hat A \approx \begin{pmatrix} 0.5 & 0.408 & 0 \\ 0.408 & 0.333 & 0.408 \\ 0 & 0.408 & 0.5 \end{pmatrix}
$$

(for example $\hat A_{12} = 1/\sqrt{2 \times 3} \approx 0.408$). Now apply it to the rough, alternating signal $x = (1, -1, 1)$:

- node 1: $0.5 \times 1 + 0.408 \times (-1) = 0.092$;
- node 2: $0.408 - 0.333 + 0.408 = 0.483$;
- node 3: $0.092$.

The sign flips are gone after one step. Apply it instead to the smooth signal $x = (\sqrt 2, \sqrt 3, \sqrt 2) \approx (1.414, 1.732, 1.414)$: node 1 gets $0.5 \times 1.414 + 0.408 \times 1.732 \approx 1.414$, and the whole vector comes back unchanged. That smooth vector is the eigenvector of $\hat A$ with eigenvalue 1.

**Why it matters.** Spectrally, $\hat A$ is a low-pass filter: it keeps smooth components and attenuates high-frequency ones. That single fact explains both why GCNs work on homophilous graphs (neighbours really are similar, so averaging removes noise) and why they over-smooth (average too many times and every node looks the same; see Section 8).

### 5. The message-passing view: GraphSAGE and GAT

**The idea in one sentence.** Almost every GNN layer does the same three things: each neighbour sends a message, the node aggregates the messages with an order-independent function, and the node updates its own vector from the old vector plus the aggregate.

**Building intuition.** Picture each node as a person at a party. In each round, every person hears a short summary from each friend (message), pools what they heard (aggregate), and revises their own opinion (update). After two rounds, you have indirectly heard from friends of friends. That is a two-layer GNN.

The diagram below shows one layer for one node.

```mermaid
flowchart LR
    N1[Neighbour j1 vector] --> M[Message function psi]
    N2[Neighbour j2 vector] --> M
    N3[Neighbour j3 vector] --> M
    M --> A[Aggregate: sum, mean, max or attention]
    S[Own vector at layer l] --> U[Update function phi]
    A --> U
    U --> O[Own vector at layer l plus 1]
```

**The template.** All modern GNNs fit one template. For layer $l$:

$$
m_i^{(l)} = \mathrm{AGG}\left(\{\psi(h_i^{(l)}, h_j^{(l)}, e_{ij}) : j \in N(i)\}\right), \qquad h_i^{(l+1)} = \phi\left(h_i^{(l)}, m_i^{(l)}\right).
$$

Here $h_i^{(l)}$ is node $i$'s vector at layer $l$, $e_{ij}$ holds optional edge features (such as edge type or weight), $\psi$ builds a message from a neighbour, $\mathrm{AGG}$ combines the messages into $m_i^{(l)}$, and $\phi$ produces the new vector.

**Choosing the aggregator.** The aggregator must be permutation-invariant (sum, mean, max, attention), because neighbours have no natural order. Sum is the most expressive: GIN (Xu et al., 2019) shows sum aggregation with an injective update matches the 1-Weisfeiler-Lehman test (a classic algorithm for telling graphs apart by repeatedly hashing neighbour multisets), while mean and max cannot distinguish some multisets.

A tiny example: node A has one neighbour with feature 1; node B has two neighbours, both with feature 1. Mean gives 1 for both and max gives 1 for both, so A and B look identical. Sum gives 1 and 2, so they differ.

In recsys this expressiveness argument matters less than degree robustness, and mean or degree-normalised sums usually win. With sum, a user with 5,000 clicks gets a vector hundreds of times larger than a user with 10, which destabilises training.

**GraphSAGE: inductive and samplable.** GraphSAGE (Hamilton et al., 2017) made GNNs inductive and samplable:

$$
h_i^{(l+1)} = \sigma\left(W^{(l)} \left[ h_i^{(l)} \,\Vert\, \mathrm{AGG}\left(\{h_j^{(l)} : j \in S(i)\}\right) \right]\right),
$$

Here $S(i)$ is a fixed-size uniform sample of neighbours, $\Vert$ is concatenation, and $W^{(l)}$ is the layer's weight matrix. Three design choices matter:

- **Sampling.** A fixed-size $S(i)$ bounds compute, whether the node has 3 neighbours or 3 million.
- **Concatenation of self and neighbourhood**, which preserves the node's own signal and partly resists over-smoothing.
- **Optional L2 normalisation of outputs**, which keeps vector lengths comparable.

Because the parameters are aggregation functions over features rather than per-node embeddings, a new node with features and a few edges gets an embedding immediately. This is the property that matters for cold-start items. Compare with DeepWalk (Section 2), which must retrain to embed a new node. **Inductive** means "can embed nodes not seen in training"; **transductive** means it cannot.

**GAT: learned edge weights.** GAT (Velickovic et al., 2018) learns edge weights:

$$
e_{ij} = \mathrm{LeakyReLU}\left(a^\top [W h_i \Vert W h_j]\right), \qquad \alpha_{ij} = \mathrm{softmax}_{j \in N(i)}(e_{ij}), \qquad h_i' = \sigma\left(\sum_j \alpha_{ij} W h_j\right),
$$

Here $W$ is a shared projection, $a$ is a learned attention vector, $e_{ij}$ is a raw compatibility score, and $\alpha_{ij}$ are attention weights that sum to 1 over $i$'s neighbours. Multiple heads are concatenated or averaged.

**A subtle flaw: static attention.** Brody et al. (2022, GATv2) showed the original form computes only **static** attention: because $a$ is applied linearly before the nonlinearity, the ranking of neighbours $j$ is the same for every query node $i$. To see why, split $a$ into two halves, so $a^\top [W h_i \Vert W h_j] = a_1^\top W h_i + a_2^\top W h_j$. The first term is the same for all neighbours of $i$, and LeakyReLU is monotonic, so the order of neighbours is decided by $a_2^\top W h_j$ alone. If neighbour X beats neighbour Y for one node, it beats Y for every node. GATv2 moves the nonlinearity inside, $a^\top \mathrm{LeakyReLU}(W[h_i \Vert h_j])$, giving dynamic attention.

**Trade-offs.** In noisy engagement graphs, attention is useful for down-weighting accidental clicks, but in practice a well-chosen edge weight (dwell time, recency, debiased CTR) often captures most of the benefit at a fraction of the cost.

| Layer | Neighbour weights | Inductive | Main strength | Main cost |
|---|---|---|---|---|
| GCN | Fixed by degree | Yes with features, but full-graph by design | Simple low-pass filter | Needs whole neighbourhood |
| GraphSAGE | Uniform over a sample | Yes | Bounded compute, cold start | Sampling variance |
| GAT | Learned, static | Yes | Down-weights noisy edges | Extra compute per edge |
| GATv2 | Learned, dynamic | Yes | Query-dependent weights | Same, slightly more |
| GIN | Sum, injective update | Yes | Maximal 1-WL expressiveness | Sensitive to degree |

### 6. PinSage: GNNs at billions of nodes

**The idea in one sentence.** PinSage showed that a GraphSAGE-style model can run on a web-scale graph if you pick neighbours by random-walk importance, keep the graph on CPUs and the model on GPUs, mine hard negatives carefully, and run inference as a batch job.

**Building intuition.** A naive GNN at Pinterest scale fails in four places: huge neighbourhoods, a graph too big for a GPU, negatives that teach nothing, and inference that repeats work billions of times. PinSage has one idea for each. PinSage (Ying et al., 2018) trained a GraphSAGE-style model on a Pinterest graph of about 3 billion nodes and 18 billion edges. The ideas that made it work are more important than the architecture.

The diagram below shows how the pieces fit together.

```mermaid
flowchart TD
    G[Pin-board graph in CPU memory] --> RW[Short random walks per node]
    RW --> NB[Top T visited nodes as neighbourhood with importance weights]
    RW --> HN[PPR rank 2000 to 5000 as hard negatives]
    NB --> CPU[CPU workers sample and fetch features]
    CPU --> GPU[GPU runs model with importance pooling]
    HN --> L[Max-margin loss with curriculum]
    GPU --> L
    L --> MR[Layer-wise MapReduce inference]
    MR --> ANN[Embeddings served through ANN]
```

**1. Importance-based neighbourhoods.** Instead of uniform neighbour sampling, run short random walks from each node and define its neighbourhood as the top-$T$ nodes by visit count (approximate PPR). This:

- yields a fixed-size neighbourhood;
- can reach beyond one hop;
- filters noisy edges;
- supplies **importance weights** used in a weighted-mean aggregator ("importance pooling"), so a neighbour visited 40 times counts more than one visited twice.

The paper reports this was a large share of the gain.

**2. Producer-consumer minibatching.** CPUs sample neighbourhoods and fetch features while GPUs run the model; the graph and features stay in CPU memory. The GPU never waits for graph access because the next batch is prepared while the current one trains.

**3. Max-margin loss with curriculum hard negatives.** Positives are item pairs from engagement (a user saved item $j$ right after engaging item $i$). The loss is

$$
\max(0, \; z_q \cdot z_n - z_q \cdot z_p + \Delta)
$$

Here $z_q$ is the query item's embedding, $z_p$ the positive item's, $z_n$ a negative item's, and $\Delta$ the margin. The loss is zero once the positive beats the negative by at least $\Delta$.

A worked example with $\Delta = 0.1$ and $z_q \cdot z_p = 0.8$:

- a random negative with $z_q \cdot z_n = 0.1$ gives $\max(0, 0.1 - 0.8 + 0.1) = 0$: no loss, no gradient, nothing learned;
- a hard negative with $z_q \cdot z_n = 0.75$ gives $\max(0, 0.75 - 0.8 + 0.1) = 0.05$: the model is pushed to separate them.

Random negatives are too easy at billions of items. Hard negatives are items ranked roughly 2,000 to 5,000 by PPR from the query: related but not the positive. Training starts with random negatives only and adds hard negatives epoch by epoch (curriculum), because hard negatives from the start slow convergence.

**4. MapReduce inference.** Naively computing each node's embedding from its own sampled computation tree recomputes the shared lower layers billions of times. Instead, compute layer 1 for all nodes in one MapReduce pass, join, compute layer 2 for all nodes, and so on: each node's representation per layer is computed once.

A rough count shows the saving. With two layers and $T = 50$ neighbours, the naive approach needs, per node, 50 layer-2 inputs, each built from 50 layer-1 inputs: about $50 + 50 \times 50 = 2{,}550$ neighbour reads. The layer-wise approach needs 50 reads per node per layer, so 100. That is about 25 times less work, and the gap grows with depth. Inference over billions of nodes then completes in hours on a cluster, and the embeddings are served through ANN like any two-tower item embedding (see [ANN search and vector indexing](./07_ann_search_and_vector_indexing.md)).

**The deeper lesson.** PinSage succeeded because it reused the Pixie random-walk machinery (Section 3) for both neighbourhood construction and hard negative mining, and because inference was designed as a batch data job, not an online service.

### 7. LightGCN: subtracting the neural network

**The idea in one sentence.** For collaborative filtering on ID embeddings, the best GCN is one with no weight matrices and no nonlinearities: just repeatedly average embeddings over the user-item graph and combine the layers.

**Building intuition.** If your nodes have no content features, only IDs, then each node's starting vector is simply a learned row in an embedding table. A weight matrix applied on top of a freely learned vector adds nothing the table could not learn by itself. What the graph *does* add is smoothing: a user's vector is pulled towards the items they engaged, and those items' vectors towards their other users.

NGCF (Wang et al., 2019) applied GCN-style propagation with feature transforms and nonlinearities to ID embeddings for collaborative filtering. LightGCN (He et al., 2020) ablated it and found that removing the per-layer weight matrices and activations improved recall substantially. The model becomes

$$
e_u^{(k+1)} = \sum_{i \in N(u)} \frac{1}{\sqrt{|N(u)|}\sqrt{|N(i)|}} e_i^{(k)}, \qquad e_i^{(k+1)} = \sum_{u \in N(i)} \frac{1}{\sqrt{|N(i)|}\sqrt{|N(u)|}} e_u^{(k)},
$$

Here $e_u^{(k)}$ and $e_i^{(k)}$ are the user and item embeddings after $k$ propagation steps, $N(u)$ is the set of items user $u$ engaged, $N(i)$ is the set of users who engaged item $i$, and $|\cdot|$ counts them.

The final representation is a layer combination

$$
e_u = \sum_{k=0}^{K} \alpha_k e_u^{(k)}, \qquad \alpha_k = \frac{1}{K+1} \text{ by default},
$$

with score $e_u^\top e_i$ and BPR loss (Bayesian personalised ranking: for each user, a pairwise logistic loss that pushes an engaged item's score above a sampled non-engaged item's score). The only trainable parameters are the layer-0 ID embeddings. In matrix form, with $\hat A$ the normalised bipartite adjacency (no self-loops),

$$
E = \sum_{k=0}^{K} \alpha_k \hat A^k E^{(0)}.
$$

Here $E^{(0)}$ stacks all layer-0 user and item embeddings and $E$ the final ones.

**A worked example.** User $u$ engaged two items. Item $i_1$ is popular within this tiny graph (4 users); item $i_2$ was engaged only by $u$. Let $e_{i_1}^{(0)} = (1, 0)$, $e_{i_2}^{(0)} = (0, 1)$ and $e_u^{(0)} = (0.2, 0.2)$.

- Weight on $i_1$: $1/\sqrt{2 \times 4} \approx 0.354$. Weight on $i_2$: $1/\sqrt{2 \times 1} \approx 0.707$.
- One propagation step: $e_u^{(1)} = 0.354\,(1, 0) + 0.707\,(0, 1) = (0.354, 0.707)$.
- With $K = 1$ and $\alpha_0 = \alpha_1 = 0.5$: $e_u = 0.5\,(0.2, 0.2) + 0.5\,(0.354, 0.707) \approx (0.277, 0.454)$.

The niche item pulls twice as hard as the popular one, which is the symmetric normalisation damping hubs. The layer-0 term keeps some of the user's own identity.

**Why removing parts helps.**

- **Inputs are IDs, not features.** A one-hot ID times an embedding table already is a free linear transform. Stacking $W^{(l)}$ on top adds nothing representationally, only parameters and optimisation difficulty. GCNs were designed for nodes with rich features where transforms and nonlinearities extract signal.
- **Optimisation.** With BPR on sparse data, the extra layers overfit and train worse; the paper shows training loss is also lower for LightGCN, so it is not just regularisation.
- **Layer combination** does three jobs: it mitigates over-smoothing (layer 0 keeps node-specific information), it lets different-hop signals contribute (1-hop is collaborative similarity, 2-hop is user-user or item-item similarity), and it behaves like a truncated personalised PageRank, $\sum_k \alpha_k \hat A^k$, as in APPNP (Klicpera et al., 2019).

**A debate worth knowing.** LightGCN is effectively matrix factorisation with a graph-smoothing regulariser on the embeddings. Gains over well-tuned MF are real on sparse academic benchmarks (Gowalla, Yelp, Amazon-Book) but shrink when MF or iALS is tuned carefully (Rendle et al., 2022, *Revisiting the Performance of iALS on Item Recommendation Benchmarks*). In an interview, citing this shows you know that baselines are often under-tuned in papers.

### 8. Over-smoothing and over-squashing

**The idea in one sentence.** Stacking many GNN layers fails in two different ways: representations of all nodes converge to the same thing (over-smoothing), and information from far away cannot squeeze through narrow parts of the graph (over-squashing).

**Building intuition.** Over-smoothing is like repeatedly mixing paint: mix red and blue once and you can still tell which bucket was which; mix everything ten times and every bucket is the same purple. Over-squashing is like a game of telephone through a single bridge: two large groups connected by one person, who has to summarise everything one side knows into one short message for the other side.

**Over-smoothing.** Repeated application of $\hat A$ converges to its dominant eigenvector. For $\hat A = \tilde D^{-1/2} \tilde A \tilde D^{-1/2}$ on a connected non-bipartite graph,

$$
\hat A^k x \to (u_1^\top x)\, u_1, \qquad u_1 \propto \tilde D^{1/2} \mathbf{1}
$$

Here $u_1$ is the eigenvector with eigenvalue 1 (normalised to length 1), $\mathbf{1}$ is the all-ones vector, and $u_1^\top x$ is how much of $x$ lies along $u_1$. After normalising by degree, every node ends up with the same representation.

Continue the three-node path from Section 4, with $\tilde d = (2, 3, 2)$ and $x = (1, -1, 1)$. The limit is proportional to $\sqrt{\tilde d}$, and dividing each node's value by $\sqrt{\tilde d_i}$ gives the same number for every node: $(1 \cdot \sqrt 2 - 1 \cdot \sqrt 3 + 1 \cdot \sqrt 2)/7 \approx 0.157$ at nodes 1, 2 and 3. All the original information about which node had which sign is gone.

A cleaner measure is the Dirichlet energy

$$
\sum_{(i,j)} \left\Vert \frac{h_i}{\sqrt{\tilde d_i}} - \frac{h_j}{\sqrt{\tilde d_j}} \right\Vert^2
$$

summed over edges $(i, j)$. It measures how different neighbours are; it decays geometrically with depth at a rate governed by the spectral gap (the distance between the top eigenvalue and the next one). In small-world engagement graphs the diameter is tiny (often 4 to 6), so three or four layers already mix much of the graph.

Remedies for over-smoothing:

- residual or initial connections (APPNP, GCNII), which feed the original features back in at every layer;
- layer combination (LightGCN, JK-Net), which keeps early-layer outputs in the final vector;
- normalisation such as PairNorm, which keeps the total pairwise distance between nodes constant;
- simply staying at 2 to 3 layers.

**Over-squashing.** Over-squashing (Alon and Yahav, 2021; Topping et al., 2022) is a different failure. The $L$-hop receptive field grows exponentially, but its information must pass through fixed-width vectors and through bottleneck edges. The sensitivity

$$
\frac{\partial h_i^{(L)}}{\partial x_j}
$$

(how much node $i$'s output after $L$ layers changes when node $j$'s input changes) is bounded by a term proportional to $(\hat A^L)_{ij}$, which is tiny for distant nodes reachable only through bridges. Topping et al. tie bottlenecks to negative Ricci curvature, a geometric measure that is negative on edges like bridges where neighbourhoods do not overlap. Remedies: graph rewiring (add edges, for example PPR-based or curvature-based), virtual nodes (one extra node connected to everyone), or graph transformers with global attention.

The diagram below contrasts the two failures.

```mermaid
flowchart TD
    D[More GNN layers] --> OS[Over-smoothing]
    D --> OQ[Over-squashing]
    OS --> OS1[Repeated averaging, low-pass filter]
    OS1 --> OS2[All node vectors become similar]
    OQ --> OQ1[Exponential receptive field through narrow bridges]
    OQ1 --> OQ2[Distant signal never arrives]
    OS2 --> F1[Fix: residuals, layer combination, PairNorm, shallow]
    OQ2 --> F2[Fix: rewiring, virtual nodes, global attention]
```

**A common confusion.** Over-smoothing says representations become too similar; over-squashing says long-range information cannot arrive at all. More depth makes both worse, but the fixes differ: residuals help smoothing yet do nothing for a bottleneck, while rewiring helps the bottleneck and can make smoothing worse.

### 9. Scaling: sampling, clustering, precomputation

**The idea in one sentence.** GNN training at scale is limited by the size of multi-hop neighbourhoods and by feature fetching, and there are three families of fixes: sample neighbours, train on subgraphs, or precompute the propagation once and train an ordinary MLP.

**Building intuition.** Full-batch GCN needs $\hat A$ and all activations in memory: infeasible beyond tens of millions of nodes. Minibatch training of $L$ layers on node $i$ needs its $L$-hop neighbourhood, which explodes: with average degree 100 and $L = 3$, $10^6$ nodes per seed (a **seed** is a node whose embedding is being trained in the batch). Three families of fixes follow.

**Neighbour sampling (GraphSAGE, PinSage).** Fan-outs $(s_1, \ldots, s_L)$ bound the tree at $\prod_l s_l$ leaves, where $s_l$ is the number of neighbours sampled at hop $l$. With $(25, 10)$, at most $25 \times 10 = 250$ two-hop nodes per seed. Counting the seed, its 25 one-hop and its 250 two-hop nodes, a 1,024-seed batch touches up to $1{,}024 \times 276 \approx 280{,}000$ node feature rows. Variance from sampling acts partly as regularisation. Layer-wise samplers (FastGCN, LADIES) sample per layer instead of per node to avoid the multiplicative blow-up.

**Subgraph training (Cluster-GCN, Chiang et al., 2019; GraphSAINT, Zeng et al., 2020).** Partition the graph with METIS (a standard graph-partitioning tool that minimises edges cut between parts) into dense clusters, and train full GCN on a random union of a few clusters per step. Cost is linear in edges inside the batch; between-cluster edges are dropped, which biases the estimate, hence the random union of clusters to restore some of them. GraphSAINT samples subgraphs and applies normalisation corrections for unbiasedness.

**Precomputed propagation (SGC, Wu et al., 2019; SIGN, Frasca et al., 2020).** If the propagation is linear, precompute $X, \hat A X, \hat A^2 X, \ldots$ once with sparse matrix multiplies in a batch job, then train an MLP on the concatenation. Here $X$ is the node feature matrix and $\hat A^k X$ is features smoothed over $k$ hops. Training becomes ordinary tabular minibatching with no graph access. SIGN also allows different operators (PPR, triangle-based adjacency). LightGCN-style models fall in this family when features are fixed. This is the most production-friendly approach and often loses little.

The diagram below shows the precomputation pattern.

```mermaid
flowchart LR
    X[Node features X] --> P1[Batch job: sparse multiplies]
    A[Normalised adjacency] --> P1
    P1 --> F[Concatenate X, AX, A2X, A3X per node]
    F --> T[Store as a feature table]
    T --> M[Train plain MLP with ordinary minibatches]
    M --> E[Node embeddings or predictions]
```

The table below compares the three families.

| Family | Examples | Graph access during training | Bias | Production fit |
|---|---|---|---|---|
| Neighbour sampling | GraphSAGE, PinSage, FastGCN, LADIES | Every step | Unbiased but noisy | Good, needs a sampling service |
| Subgraph training | Cluster-GCN, GraphSAINT | Every step, local | Dropped cross-cluster edges unless corrected | Medium |
| Precomputed propagation | SGC, SIGN | None after precompute | Linear propagation only | Best |

**Serving.** For serving, the same choices recur: online k-hop sampling at request time is expensive and tail-latency dangerous; the common pattern is batch inference of node embeddings (MapReduce, as in PinSage) plus ANN, with inductive updates for new nodes (Section 17 covers this in detail).

**Sizing numbers to keep in your head.**

- **Adjacency.** A graph of 1 billion nodes and 20 billion edges stored as CSR (compressed sparse row: one array of neighbour ids plus one offset per node) with 4-byte neighbour ids is about $20 \times 10^9 \times 4 = 80$ GB of adjacency, small enough for one large-memory machine (which is why Pixie can be single-node).
- **Features.** Node features are usually the bigger problem: 1 billion nodes with 256 fp16 features is $10^9 \times 256 \times 2$ bytes $= 512$ GB, so features live in a sharded feature store or are compressed (product quantisation, hashed ids).
- **The real bottleneck.** In distributed GNN training (DistDGL, PyG with a remote feature store, AliGraph, GraphLearn), the bottleneck is almost never GPU FLOPs; it is feature fetching across the network for sampled neighbourhoods.

The standard mitigations are graph partitioning that keeps most sampled neighbours local, caching the features of high-degree nodes (they appear in most sampled neighbourhoods, so a small cache gives a high hit rate), and pipelining sampling with compute as PinSage did. See [Recsys training infrastructure](./35_recsys_training_infrastructure.md) for the wider training-platform view.

### 10. Heterogeneous graphs: metapaths, R-GCN, HGT

**The idea in one sentence.** When a graph has several node and edge types, give each type its own parameters or its own walk pattern, so that a "follow" and a "purchase" are not treated as the same thing.

**Building intuition.** Real recsys graphs have multiple node types (user, item, query, creator, advertiser) and edge types (click, purchase, follow, authored, bids-on). Treating them as one homogeneous graph mixes semantics: a "follow" edge and a "purchase" edge should not share weights. Following a creator says "I want to see more from this person"; buying a blender says nothing about wanting more blenders.

The diagram below shows a small heterogeneous schema and two metapaths over it.

```mermaid
flowchart LR
    U[User] -->|clicks or buys| I[Item]
    C[Creator] -->|authored| I
    U -->|follows| C
    Q[Query] -->|clicked result| I
    A[Advertiser] -->|bids on| Q
```

**Metapaths.** A metapath is a typed path schema, such as User-Item-User (users who engaged the same item) or User-Item-Creator-Item (items by creators of items you engaged). In the schema above, User-Item-Creator-Item reads: from a user, go to an item they bought, then to its creator, then to another item by that creator.

- **metapath2vec** (Dong et al., 2017) runs walks constrained to a metapath and trains skip-gram with type-aware negative sampling (negatives are drawn from the same node type as the positive).
- **HAN** (Wang et al., 2019) applies node-level attention within each metapath-induced graph and semantic-level attention across metapaths, so it learns which metapaths matter most.

Metapaths encode domain knowledge cheaply and are interpretable, but someone has to choose them, and the number of plausible metapaths grows combinatorially.

**R-GCN: one transform per relation.** R-GCN (Schlichtkrull et al., 2018) gives each relation its own transform:

$$
h_i^{(l+1)} = \sigma\left(W_0^{(l)} h_i^{(l)} + \sum_{r \in R} \sum_{j \in N_r(i)} \frac{1}{c_{i,r}} W_r^{(l)} h_j^{(l)}\right).
$$

Here $R$ is the set of relation types, $N_r(i)$ the neighbours of $i$ under relation $r$, $c_{i,r}$ a normalising constant (often $|N_r(i)|$), $W_r^{(l)}$ the weight matrix for relation $r$, and $W_0^{(l)}$ a self-connection weight.

With hundreds of relations (a knowledge graph), per-relation matrices overfit and blow up parameter count, so R-GCN uses **basis decomposition**

$$
W_r = \sum_{b=1}^{B} a_{rb} V_b
$$

where relations share $B$ basis matrices $V_b$ with relation-specific scalar coefficients $a_{rb}$, or block-diagonal decomposition.

**A worked parameter count.** With 200 relations and hidden size 128, full per-relation matrices need $200 \times 128 \times 128 = 3{,}276{,}800$ parameters per layer. With $B = 10$ bases you need $10 \times 128 \times 128 = 163{,}840$ for the bases plus $200 \times 10 = 2{,}000$ coefficients, about 166,000 in total: roughly 20 times fewer. Rare relations also borrow strength from common ones through the shared bases.

**HGT: a heterogeneous transformer.** HGT (Hu et al., 2020) projects keys, queries and values with node-type-specific matrices, and attention includes an edge-type-specific matrix:

$$
\mathrm{ATT}(i, j) \propto \left(K_{\tau(j)} h_j\right)^\top W^{\mathrm{ATT}}_{\phi(e)} \left(Q_{\tau(i)} h_i\right)
$$

Here $\tau(i)$ is the type of node $i$, $\phi(e)$ the type of edge $e$, $K_{\tau}$ and $Q_{\tau}$ are key and query projections for that node type, and $W^{\mathrm{ATT}}_{\phi(e)}$ is a learned matrix for that edge type. HGT also adds a relative temporal encoding of edge timestamps. Parameters scale with the number of types, not the number of metapaths, and the model learns which implicit metapaths matter.

| Approach | Who decides what matters | Parameters scale with | Strength | Weakness |
|---|---|---|---|---|
| metapath2vec, HAN | Human picks metapaths | Number of metapaths | Interpretable, cheap | Combinatorial choice |
| R-GCN with bases | Learned per relation | Number of relations, shared bases | Simple, robust | No per-node mixing |
| HGT | Learned attention | Number of node and edge types | Learns implicit metapaths | Costlier, harder to tune |

**Production judgement.** Start with a small set of edge types and type-specific projections (R-GCN-style with basis sharing); add attention only if edge-type mixtures vary sharply across nodes. Heterogeneity also complicates sampling: sample per edge type with separate fan-outs, otherwise the dominant edge type (clicks) crowds out the rare but informative one (purchases). If a user has 1,000 clicks and 5 purchases and you sample 20 neighbours uniformly, you expect $20 \times 5 / 1{,}005 \approx 0.1$ purchases in the sample; with a separate purchase fan-out of 5, you keep all five.

### 11. Temporal graphs: snapshots, TGAT and TGN

**The idea in one sentence.** Engagement graphs are streams of timestamped events, so you either cut them into periodic snapshots or model each event in continuous time, and in both cases you must never let the model see the future.

**Building intuition.** A user's taste on Monday morning depends on what they did on Sunday night, not on what they will do on Tuesday. A static graph flattens three years of clicks into one picture and loses that ordering. Temporal graph models keep it.

Engagement graphs are event streams, not static objects. Two modelling choices:

- **Discrete-time snapshots.** Build a graph per day, run a GNN per snapshot, and model evolution with an RNN over snapshot embeddings (EvolveGCN and relatives). Simple, compatible with batch pipelines, but loses intra-snapshot ordering and lags by one snapshot.
- **Continuous-time dynamic graphs.** Treat each interaction $(u, v, t, e)$ as an event: user or node $u$ interacted with $v$ at time $t$ with edge features $e$.

**TGAT.** TGAT (Xu et al., 2020) uses attention over temporal neighbours with a functional time encoding

$$
\Phi(\Delta t) = [\cos(\omega_1 \Delta t + b_1), \ldots, \cos(\omega_d \Delta t + b_d)]
$$

Here $\Delta t$ is how long ago a neighbour interaction happened, and the frequencies $\omega_k$ and phases $b_k$ are learned. Like positional encodings in transformers, low frequencies capture "weeks ago versus months ago" and high frequencies capture "seconds ago versus minutes ago".

**TGN.** TGN (Rossi et al., 2020) generalises TGAT with a per-node **memory** $s_i(t)$, a vector summarising node $i$'s history. The memory is updated by a GRU whenever $i$ participates in an event, from a message built from both endpoints' memories, the time gap and the edge features; an embedding module then attends over recent temporal neighbours on top of the memory.

The diagram below shows how one event flows through TGN.

```mermaid
flowchart LR
    E[New event: u, v, time, features] --> P[Predict using memories from before this time]
    P --> L[Loss on the event]
    E --> MS[Message from both memories, time gap, edge features]
    MS --> G[GRU updates memory of u and v]
    G --> MEM[Node memory store]
    MEM --> EMB[Embedding module attends over recent neighbours]
    EMB --> P
```

**The critical rule: no information from the future.** When predicting an event at time $t$, sampled neighbours and memories must only reflect events strictly before $t$. If you are predicting a click at 10:00, a neighbour interaction at 09:55 is allowed; one at 10:05 is leakage, even if it sits in the same training batch.

TGN's training processes batches in time order and updates memory with a batch's events only after predicting them, which introduces a staleness within a batch (larger batches are faster but stale). For example, with a batch of 200 events, the 150th event is predicted with memories that do not yet include events 1 to 149 of the same batch.

**Relation to user modelling.** In recsys, a TGN-style memory is conceptually close to a streaming user state (see [User modeling and embeddings](./13_user_modeling_and_embeddings.md)): the main argument for the graph version is that item and creator nodes also carry evolving memory, so a creator's sudden trend propagates to their audiences within minutes.

**The cheaper path.** Many production teams get most of the temporal benefit more cheaply:

- time-decayed edge weights (for example, an edge's weight halves every 14 days);
- recency-bounded neighbour sampling ("only edges in the last 30 days");
- a sequence model for the user side with a static graph embedding for items.

### 12. Graph candidate generation and People You May Know

**The idea in one sentence.** Link prediction asks which edges will appear next, and in production it is a recsys funnel: cheap structural heuristics and embeddings generate candidates, and a pairwise ranker trained on suggestion acceptances picks the final list.

**Building intuition.** If Alice and Bob have 12 mutual friends, they probably know each other. That one observation, counting shared neighbours, is surprisingly hard to beat. The refinements are about which shared neighbours count most and how to do it for a billion users.

Link prediction asks: given the graph at time $t$, which edges will appear after $t$? It powers PYMK, follow recommendations, item-to-item retrieval and "users like you" candidate sources.

**Heuristics are strong baselines.** For nodes $u, v$ with neighbour sets $N(u), N(v)$:

- Common neighbours: $\mathrm{CN}(u,v) = |N(u) \cap N(v)|$.
- Jaccard: $|N(u) \cap N(v)| / |N(u) \cup N(v)|$.
- Adamic-Adar: $\mathrm{AA}(u,v) = \sum_{w \in N(u) \cap N(v)} \frac{1}{\log |N(w)|}$. A shared friend who has 20 friends is far more informative than a shared "friend" who is a celebrity with 10 million followers; the log damps hubs.
- Resource allocation: $\sum_{w} 1/|N(w)|$ over the same shared neighbours, a harsher hub penalty that often beats Adamic-Adar on social graphs.
- Katz index: $\sum_{l \ge 1} \beta^l (A^l)_{uv}$, all paths, geometrically discounted; here $(A^l)_{uv}$ counts paths of length $l$ from $u$ to $v$ and $\beta < 1$ shrinks long paths. Personalised PageRank is the random-walk analogue.

**A worked example.** Alice has 50 friends, Bob has 30, and they share two: Wen, who has 20 friends, and a celebrity with 10 million followers.

| Heuristic | Calculation | Value |
|---|---|---|
| Common neighbours | two shared | 2 |
| Jaccard | $2 / (50 + 30 - 2)$ | 0.026 |
| Adamic-Adar | $1/\ln 20 + 1/\ln 10^7 = 0.334 + 0.062$ | 0.396 |
| Resource allocation | $1/20 + 1/10^7$ | 0.0500001 |

Adamic-Adar gives Wen more than five times the weight of the celebrity; resource allocation gives Wen half a million times more. Both say "this pair is linked through Wen", which is the right reading.

**Why learned models struggle here.** On the OGB link-prediction leaderboards (Hu et al., 2020) such heuristics remain surprisingly competitive, and the best learned methods for link prediction explicitly inject pairwise structural features. That is because plain node-embedding GNNs compute $h_u$ and $h_v$ independently and score $h_u^\top h_v$; they cannot count common neighbours between $u$ and $v$, and two automorphic nodes (nodes that look identical under some symmetry of the graph) get identical embeddings even if one is adjacent to the target and the other is not.

- **SEAL** (Zhang and Chen, 2018) fixes this by running a GNN on the enclosing subgraph around the pair with node labels encoding distance to both endpoints.
- **NBFNet** and **ELPH/BUDDY** (Chamberlain et al., 2023) recover pairwise features more efficiently.

The trade-off is the classic one: pairwise models are cross-encoders (accurate, cannot be indexed for ANN), node-embedding models are bi-encoders (indexable, less accurate). See [Cross-encoders, late interaction and distillation](./08_cross_encoders_late_interaction_and_distillation.md) for the same trade-off in text retrieval.

**The production PYMK funnel** therefore looks like the rest of recsys (see [Recommender systems end to end](./14_recommender_systems_end_to_end.md)):

```mermaid
flowchart LR
    G[Social graph snapshot] --> FOF[Friends of friends with AA scores]
    G --> EMB[Node embeddings via GNN or walks]
    EMB --> ANN[ANN retrieval]
    CT[Contact book and co-membership] --> M[Candidate merge]
    FOF --> M
    ANN --> M
    M --> R[Pairwise ranker with graph features]
    R --> P[Policy filters privacy and blocks]
```

Friends-of-friends (FoF) generation is the workhorse, but computing it for every user is the expensive part: a user with 500 friends each having 500 friends yields $500 \times 500 = 250{,}000$ two-hop paths. Production systems cap per-intermediate fan-out, prioritise intermediates by tie strength, and precompute FoF in batch with incremental updates for new edges. The ranker uses pairwise features (common neighbour counts, Adamic-Adar, shared groups, interaction recency, embedding similarity) and is trained on impressions of PYMK suggestions with accept/connect labels, not on raw future edges, because the product objective is acceptance of a suggestion.

**Negative sampling for link prediction** determines what the model learns:

- Uniform random node pairs are trivially easy (most are far apart); models trained on them learn "degree and distance", which heuristics already know.
- Degree-proportional negatives (corrupting an endpoint with probability $\propto d^{0.75}$, as in word2vec, where $d$ is the node's degree) stop the model from just scoring popularity.
- Hard negatives: 2- or 3-hop non-neighbours, or high-PPR non-edges (PinSage's rank 2,000 to 5,000 trick). Beware false negatives: a 2-hop non-edge in a social graph is often a future edge, so a fraction of "hard negatives" are actually unlabelled positives.
- For PYMK specifically, the best negatives are impressed-but-not-accepted suggestions; they match the serving distribution.

**Constraints interviews love.** Social graphs add constraints that interviews love, and the Staff answer names them unprompted:

- **Reciprocity.** If $A$ follows $B$, $B$ following $A$ is highly likely and trivially predictable, so exclude reverse edges or treat them separately.
- **Privacy.** Do not surface a hidden connection through recommendations; contact-book-derived candidates may need consent.
- **Harm.** Do not recommend an abuser to a victim through a shared contact.

These are policy filters (see [Responsible AI, fairness and LLM security](./33_responsible_ai_fairness_and_llm_security.md)).

### 13. Knowledge graph embeddings: TransE to RotatE

**The idea in one sentence.** Knowledge graph embeddings give every entity a vector and every relation a geometric operation (a translation, a scaling or a rotation), chosen so that applying the relation to the head entity lands near the tail entity for true facts.

**Building intuition.** A knowledge graph is a set of triples $(h, r, t)$: head, relation, tail. For example, (Inception, directed_by, Christopher_Nolan). KG embedding learns vectors so that a scoring function $f(h, r, t)$ is high for true triples. The simplest idea, TransE, says: the vector for Inception plus the vector for directed_by should land close to the vector for Christopher_Nolan, much as "king minus man plus woman" lands near "queen" in word embeddings.

A tiny example in two dimensions: let Paris $= (1, 0)$, capital_of $= (0, 1)$ and France $= (1, 1)$. Then Paris plus capital_of $= (1, 1)$, exactly France, so the TransE score $-\Vert h + r - t\Vert$ is 0, the best possible. For a false triple with Germany $= (3, 1)$, the score is $-\Vert (1,1) - (3,1)\Vert = -2$.

**Training.** Training uses negative triples made by corrupting the head or tail (replace Christopher_Nolan with a random entity), with a margin or logistic loss. RotatE adds **self-adversarial negative sampling**, which weights each negative by its current model score (softmax with temperature), so hard negatives dominate the gradient.

For example, three negatives with current scores 2, 0 and $-2$ and temperature 1 get weights $e^2, e^0, e^{-2}$ divided by their sum $8.52$: about 0.87, 0.12 and 0.02. The negative the model currently finds most plausible gets almost all the attention.

**The model family.**

| Model | Score | Relation patterns it can model |
|---|---|---|
| TransE | $-\Vert h + r - t \Vert$ | Inversion, composition; not symmetry, not 1-to-N |
| DistMult | $\langle h, r, t \rangle$ trilinear | Symmetry only; no antisymmetry, no inversion |
| ComplEx | $\mathrm{Re}\langle h, r, \bar t \rangle$ in $\mathbb{C}^d$ | Symmetry, antisymmetry, inversion; not composition |
| RotatE | $-\Vert h \circ r - t \Vert$, unit-modulus $r$ in $\mathbb{C}^d$ | Symmetry, antisymmetry, inversion, composition |

Here $\langle h, r, t \rangle = \sum_k h_k r_k t_k$ is the trilinear product, $\bar t$ is the complex conjugate of $t$, $\mathrm{Re}$ takes the real part, $\circ$ is element-wise multiplication, and "unit-modulus" means every coordinate of $r$ is a complex number of length 1. The relation patterns are:

- **symmetry**: $(a, r, b)$ implies $(b, r, a)$, as in married_to;
- **antisymmetry**: $(a, r, b)$ implies not $(b, r, a)$, as in parent_of;
- **inversion**: $r_2$ is the reverse of $r_1$, as in parent_of and child_of;
- **composition**: $r_3$ is $r_1$ followed by $r_2$, as in mother's husband is father;
- **1-to-N**: one head has many tails, as in a director with many films.

**Why TransE fails on symmetry.** If $h + r \approx t$ and $t + r \approx h$, adding gives $2r \approx 0$, so $r \approx 0$ and $h \approx t$, collapsing the two entities.

**Why TransE fails on 1-to-N relations.** If (Nolan, directed, Inception) and (Nolan, directed, Interstellar) both hold, then Inception $\approx$ Interstellar $\approx$ Nolan $+ r$, so all films by a director collapse together. TransH and TransR project entities into relation-specific spaces to relieve this.

**RotatE.** RotatE (Sun et al., 2019) represents each relation as an element-wise rotation $r_k = e^{i\theta_k}$ in the complex plane. Then:

- symmetry is $\theta_k \in \{0, \pi\}$ (rotating twice by $\pi$ returns you to the start);
- inversion is the conjugate rotation (rotate by $-\theta_k$);
- composition is addition of angles (rotate by $\theta_1$, then $\theta_2$, equals rotating by $\theta_1 + \theta_2$).

**DistMult's flaw.** DistMult cannot distinguish $(h, r, t)$ from $(t, r, h)$, because the trilinear product is unchanged when you swap $h$ and $t$. That is a fatal flaw for "parent_of".

**A debated point worth knowing.** Ruffinelli et al. (2020) showed that with a careful training setup (loss, negatives, regularisation, tuning) older models such as RESCAL and ComplEx close most of the gap to newer ones, so leaderboard ordering is partly a tuning artefact.

**Evaluation and the benchmark leak.** KG embeddings are evaluated with filtered MRR (mean reciprocal rank) and Hits@k on link prediction: for each test triple, rank the true tail among all entities after **filtering** other known true triples, otherwise the model is penalised for ranking a different correct answer first.

For example, the test triple is (Nolan, directed, Tenet). The model ranks Inception first, Interstellar second and Tenet third. Raw reciprocal rank is $1/3$. But (Nolan, directed, Inception) and (Nolan, directed, Interstellar) are both true triples in the data, so filtering removes them and Tenet's filtered rank is 1, a reciprocal rank of 1.

Benchmarks FB15k and WN18 leaked through inverse relations (a test triple's inverse was in training), which is why FB15k-237 and WN18RR exist: a simple rule "if (t, r_inverse, h) is in training, predict it" scored near state of the art on the originals.

### 14. Knowledge graphs in search and recommendation

**The idea in one sentence.** Most production value from knowledge graphs comes not from KG embeddings but from entity-centric plumbing: linking text to entities, then using those entities for answers, query understanding, expansion, ranking features and cold-start recommendations.

**Building intuition.** When a user types "nolan movies", the search engine does far better if it knows "nolan" means the person Christopher Nolan, that he is a director, and that "movies" asks for entities of type film connected to him. Getting from a string to that structured understanding is entity linking; everything else builds on it.

**Entity linking** maps text spans to KG entities in three stages:

1. **Mention detection.** Decide which spans are entities.
2. **Candidate generation.** Look up an alias table with prior $P(e \mid \text{mention})$ from anchor text and click logs, plus fuzzy and embedding-based retrieval. Here $P(e \mid \text{mention})$ is the probability that a given surface string refers to entity $e$.
3. **Disambiguation.** Score candidates by context, often with a bi-encoder retrieving entities from their descriptions and a cross-encoder reranking, as in BLINK (Wu et al., 2020).

**A worked example.** Suppose the alias table says "jaguar" refers to the car brand 70% of the time, the animal 25% and a band 5%. The alias prior alone is a strong baseline: "jaguar" maps to the car brand for most queries, to the animal on a wildlife site. For the query "jaguar top speed in the wild", context words ("in the wild") should overturn the prior and pick the animal; that is the disambiguator's job.

Query entity linking is harder than document linking because queries are short, lowercase and misspelt, so search systems rely heavily on click-derived priors (a query that clicks the Wikipedia page of an entity links to it).

**Uses in search** (see [Search: query understanding and relevance](./16_search_query_understanding_and_relevance.md)):

- **Entity cards and direct answers.** Linked entity plus its attributes render a knowledge panel; a relation lookup answers "height of Eiffel Tower" without retrieval.
- **Query understanding.** Linking "nolan movies" to the person entity plus a type constraint turns a keyword query into a structured one (films where director = Nolan); entity types become features for intent classification and vertical triggering.
- **Query expansion and rewriting.** Aliases and canonical names expand recall ("NYC" to "New York City"); entity relations drive related searches.
- **Ranking features.** Entity match between query and document is a strong, explainable relevance feature, robust to vocabulary mismatch.

**Uses in recommendation.** Item-attribute graphs (item, brand, category, actor, director) connect cold items to warm ones through shared entities and give explanations ("because you watched films by this director"). A brand-new film with no views is still linked to its director and cast, who have plenty of engagement.

- **KGAT** (Wang et al., 2019) builds a collaborative knowledge graph, the union of user-item interactions and item-entity triples, and runs attentive propagation where attention scores use a TransR-style relation-aware term, jointly trained with a TransR loss.
- **RippleNet** propagates user preferences outward over KG relations, like ripples spreading from the items a user engaged.

**The honest production verdict.** KG-enhanced recommenders help mainly for cold-start items and explanation; for warm items with abundant engagement, the engagement graph dominates and KG gains on benchmarks are often within tuning noise. A cheaper first step is to use KG entities as categorical features in a two-tower or ranker.

**The cost nobody budgets for.** KGs are:

- **incomplete** (most entities miss most attributes);
- **stale** (prices, availability, roles change);
- **expensive to maintain**: they need curation, deduplication and conflict resolution forever.

Licensing a public KG (Wikidata) covers head entities; tail and domain-specific entities (product SKUs, local businesses) require extraction pipelines from your own catalogue, which today are increasingly LLM-based with human review for high-traffic entities.

### 15. GraphRAG and knowledge graphs with LLMs

**The idea in one sentence.** Graphs help LLM retrieval on two question types that plain vector search handles badly, multi-hop questions and whole-corpus questions, but building the graph with an LLM is expensive, so check your question mix first and prefer an existing curated KG used as a tool.

**Building intuition.** Vector RAG (retrieval-augmented generation) retrieves chunks similar to the question. It struggles with two question classes:

- **Multi-hop** questions whose evidence is spread across documents linked by entities ("which suppliers of our top-selling brand also had recalls?"). No single chunk mentions both the brand's sales and the recall; you have to hop from brand to suppliers to recall notices.
- **Global sensemaking** questions about a whole corpus ("what are the main themes in these support tickets?") where no single chunk is similar to the question.

**GraphRAG.** GraphRAG (Edge et al., 2024, Microsoft) addresses the second class with an expensive indexing pipeline:

1. An LLM extracts entities, relations and claims from every chunk.
2. Duplicate entities are merged into a graph; community detection (Leiden, an algorithm that groups densely connected nodes) builds a hierarchy of communities.
3. An LLM writes a summary for every community at every level.
4. **Global search** answers a question map-reduce style over community summaries (each summary produces a partial answer, then the partial answers are combined); **local search** starts from entities linked in the question and gathers their neighbourhood, relations and source chunks.

**The trade-offs a Staff candidate should state.**

- **Indexing cost.** Indexing costs LLM calls proportional to corpus size, often orders of magnitude more tokens than embedding the corpus. As an illustration, a corpus of 1 million chunks of 500 tokens is 500 million tokens to embed once with a small encoder; if extraction wraps each chunk in a 1,500-token prompt and produces 500 tokens of output, that is about 2 billion tokens through a large LLM, before any community summaries.
- **Error propagation.** The graph inherits extraction errors, and entity merge mistakes are silent and compounding: if two different "J. Smith" entities are merged, every community and summary built on them is wrong.
- **Updates.** Incremental updates are awkward because community structure and summaries shift as documents arrive.

**Lighter variants.** LightRAG, entity-linked chunk graphs, and HippoRAG's PPR over an extracted KG trade some global-summary ability for much cheaper indexing. For local multi-hop questions, a well-tuned hybrid retriever plus query decomposition by an agent is often competitive (see [LLM agents, tool use and reasoning](./29_llm_agents_tool_use_and_reasoning.md)); evaluate on your question mix before building a graph.

**KG as a tool.** Where a curated KG already exists (product catalogue, entity graph), the strongest pattern is usually **KG as a tool**: the LLM generates a structured query (SPARQL, Cypher or an API call), gets exact facts, and grounds its answer, which beats both pure vector retrieval and LLM-extracted graphs for factual precision. See [LLMs for search and recommendation](./19_llms_for_search_and_recommendation.md).

The decision flow below summarises when to use which approach.

```mermaid
flowchart TD
    Q[What questions do users ask] --> K[Curated KG exists]
    K -->|yes, factual lookups| T[KG as a tool: LLM writes structured query]
    K -->|no| G[Mostly global sensemaking]
    G -->|yes| GR[GraphRAG with community summaries]
    G -->|no, local multi-hop| H[Hybrid retriever plus query decomposition first]
    H -->|still failing| L[Lighter graph: entity-linked chunks or HippoRAG]
```

### 16. Link-prediction evaluation and leakage

**The idea in one sentence.** Graph models leak more easily than any other model family, because the thing you are predicting (an edge) can sneak into the input (the graph used for message passing), so every split must control what graph and what timestamp each embedding was computed from.

**Building intuition.** Suppose you hold out the edge "Alice follows Bob" as a test positive, but leave it in the graph the GNN propagates over. Alice's embedding is then partly built from Bob's embedding. Of course the model scores Alice-Bob highly: it is looking at the answer. Offline metrics soar; online, where the edge does not exist yet, nothing improves.

Graph models fail offline-to-online translation more often than any other family, and evaluation leakage is the usual cause. The common forms:

- **Test edges still in the message-passing graph.** If you hold out edge $(u, v)$ as a test positive but leave it in the adjacency used for propagation, $h_u$ is computed from $h_v$ directly. The model scores the test edge highly because it can see it. Splits must remove test (and validation) edges from the graph used to compute embeddings at evaluation time.
- **Training edges used both as messages and supervision.** If an edge is both in the message-passing graph and a training target, the model learns to detect "is this edge in my neighbourhood", which does not generalise. Standard practice (used by PyG's `RandomLinkSplit` with `disjoint_train_ratio`) splits training edges into message-passing edges and supervision edges.
- **Random splits on a temporal process.** Random edge splits let the model use future edges to predict past ones. A random 10% of edges held out from a three-year graph lets the model see a user's later friends when predicting an earlier one. Use a **temporal split**: graph and features up to $T$, targets are edges formed in $(T, T + \Delta]$. This is the only split that matches serving.
- **Feature leakage.** Node features computed over the full time range (degree, follower count, aggregate CTR) encode the future. Freeze features at $T$.
- **Reciprocal and duplicate edges.** In directed social graphs, $(v, u)$ in training trivially predicts $(u, v)$ in test; in multi-edge graphs, repeat interactions make "predict a known edge" a trivial win. Decide whether the product needs new links only and filter accordingly.
- **Easy negatives.** AUC against uniform random negatives is often above 0.95 for any reasonable model and says nothing. Report ranking metrics (Recall@K, MRR, Hits@K) against all candidates or against hard negatives, as OGB's HeaRT benchmark (Li et al., 2023) advocates.
- **Degree bias.** Aggregate metrics are dominated by high-degree nodes. Slice by degree bucket; cold nodes are where graph models are supposed to help.

The diagram below shows a leak-free temporal split.

```mermaid
flowchart LR
    H[All events up to time T] --> MP[Message-passing graph frozen at T]
    H --> FT[Node features frozen at T]
    H --> SUP[Training edges split: messages versus supervision]
    MP --> EMB[Embeddings for evaluation]
    FT --> EMB
    F[Edges formed between T and T plus delta] --> TGT[Test targets: new links only]
    EMB --> EV[Ranking metrics against hard negatives, sliced by degree]
    TGT --> EV
```

**A worked example of why random-negative AUC is meaningless.** A trivial scorer that ranks pairs by "do they share at least one neighbour" will beat almost every random pair, because in a sparse social graph of a billion users a random pair almost never shares a friend. Its AUC against random negatives can be near 1. Yet ask it to rank Alice's 300 friends-of-friends, which all share at least one neighbour, and it cannot tell them apart. Recall@10 over that realistic candidate set is the number that predicts online impact.

**The one audit question.** The leakage audit question "what graph was used to compute the embedding of the query node when scoring this test edge, and what timestamp was it frozen at?" catches most of these at once (see [Evaluation, metrics and the online-offline gap](./21_evaluation_metrics_and_the_online_offline_gap.md)).

### 17. Serving graph embeddings and freshness

**The idea in one sentence.** Almost every production graph model is served as precomputed embeddings plus an ANN index, often with a light online user layer, because live multi-hop graph queries are slow and graph embeddings have freshness and versioning problems of their own.

**Building intuition.** Training a GNN is a batch problem; serving one is a latency problem. A live three-hop query is slowest exactly when it hits a celebrity with millions of contacts, so teams move as much work as possible offline.

**Three serving patterns, in increasing cost.**

1. **Batch embeddings plus ANN.** A daily or hourly job computes embeddings for all nodes (layer-wise MapReduce or SIGN-style precomputation), publishes them to a feature store and ANN index (see [ANN search and vector indexing](./07_ann_search_and_vector_indexing.md)). Simple, cheap, robust. Staleness equals the refresh interval plus pipeline lag.
2. **Batch item embeddings, online user embedding.** Items (which change slowly) come from the batch GNN; the user embedding is computed at request time by an inductive aggregator over the user's recent engagements, using those precomputed item embeddings as inputs. This is a one-hop GraphSAGE layer evaluated online, and it is just a two-tower user tower with a graph-trained item tower. Most production "GNN recommenders" end up here.
3. **Online k-hop sampling.** Query a graph store at request time for neighbourhoods and run the GNN. Tail latency grows with hub fan-out and multi-hop dependency chains; reserve for small graphs or high-value requests.

The diagram below shows pattern 2, the most common.

```mermaid
flowchart LR
    subgraph Offline
        G[Engagement graph] --> GNN[Batch GNN inference]
        GNN --> IE[Item embeddings, one version]
        IE --> IDX[ANN index]
    end
    subgraph Online
        R[Request with recent engagements] --> LK[Look up item embeddings]
        LK --> AG[One-hop aggregator builds user vector]
        AG --> Q[ANN query]
    end
    IE --> LK
    IDX --> Q
    Q --> C[Candidates to ranker]
```

**Freshness problems specific to graphs.**

- **Cold nodes.** A new item has no edges, so its graph embedding is undefined in transductive models. Inductive models use content features and whatever few edges exist; a common pattern is a content-only tower that predicts the GNN embedding (distillation), used until the item accumulates edges.
- **Version alignment.** Retraining changes the embedding space. User and item embeddings must come from the same model version; mixing versions in an index silently destroys retrieval quality. Publish embeddings atomically per version, or train with an alignment loss to the previous version so partial refreshes are safe.
- **Neighbour drift.** In inductive serving, a node's embedding changes when its neighbours' embeddings change even if the node itself did not. Hourly refresh of items without refreshing their neighbours produces subtle inconsistencies; refresh in layer order.
- **Feedback loops.** Graph candidates trained on engagement with graph candidates amplify existing communities (filter bubbles, rich-get-richer for hubs). Exploration and diversity constraints on graph candidate sources matter more than for content-based sources.

**A worked example of version mixing.** Version 7 of the model places "running shoes" near $(0.9, 0.1)$. Version 8, retrained from scratch, happens to rotate the space by 90 degrees, so running shoes now sit near $(-0.1, 0.9)$. If the index still holds version 7 items but the user vector comes from version 8, a running fan's vector, now near $(-0.1, 0.9)$, has a dot product with the version 7 running shoes of $-0.09 + 0.09 = 0$. The best match scores no better than an unrelated item, and nothing errors or alerts. That is why the version must be published atomically.

### 18. When graphs do not beat a good two-tower

**The idea in one sentence.** A strong two-tower model with a sequence-based user tower already captures most one-hop graph structure, so a graph model earns its cost only where data is sparse, cold items have edges but weak content, the signal is genuinely multi-hop, or the graph contains information the towers never see.

**Building intuition.** This is the judgement question at Staff and Principal level. A two-tower whose user tower consumes the recent engagement sequence with a strong item tower (content plus ID) already captures one-hop structure: "this user engaged these items" is literally its input. With in-batch negatives it implicitly learns item-item co-engagement, because items that appear in the same users' histories get pulled together (see [Bi-encoders and contrastive learning](./06_bi_encoders_and_contrastive_learning.md) and [User modeling and embeddings](./13_user_modeling_and_embeddings.md)). A GNN on the same user-item graph is therefore often re-learning what the two-tower already knows.

**Graphs add value where:**

- **Users or items are sparse.** Users with three interactions benefit from 2-hop smoothing; users with 3,000 do not.
- **Cold items have weak content features but some edges** (board saves, co-listing, shared creator).
- **The signal is inherently relational and multi-hop.** Social recommendations, PYMK, fraud rings, entity-centric search.
- **There is a graph that is not in the logs of the user tower**: social edges, KG relations, query-click graphs from another surface.

**Graphs rarely help where** engagement is dense, content features are rich (modern multimodal encoders), freshness requirements are tight, or the receptive field you would add is already covered by sequence modelling.

**Industry experience is mixed and debated.** PinSage-style item embeddings delivered large wins at Pinterest, while many teams report that GNN embeddings used as extra features in an already strong ranker add a fraction of a percent.

**A disciplined path.** Spend effort in this order; each step must show a measured gain before the next.

1. Add cheap graph features (co-engagement counts, Adamic-Adar, PPR scores, node2vec embeddings) to the existing ranker.
2. Add a graph candidate source (Pixie-style walks or item-item co-engagement) and measure incremental unique coverage: how many good candidates it surfaces that no existing source already returns.
3. Only then train a GNN embedding and test whether it beats the two-tower as a retriever or as a teacher for the item tower.

**Why it matters in practice.** Interviewers at this level care less about the GAT equation than about whether you can say, with numbers, when a graph is worth its pipeline, serving and leakage costs.

### Key takeaways

- Your logs already contain several graphs (user-item, co-engagement, social, query-click, knowledge graph); clean projections with per-user caps, inverse-user-frequency weights and lift or PMI thresholds before modelling.
- Random-walk methods are matrix factorisation in disguise (NetMF); Pixie shows that walks with restart can serve real-time recommendations directly, and PinSage reuses the same walks for neighbourhoods and hard negatives.
- A GCN layer is a one-hop low-pass filter; that explains both why it works on homophilous graphs and why deep stacks over-smooth. Over-squashing is a separate bottleneck failure with different fixes.
- For ID-only collaborative filtering, LightGCN shows that removing weights and nonlinearities helps; it is MF with graph smoothing, and well-tuned MF or iALS narrows the gap.
- At scale the bottleneck is neighbourhood explosion and feature fetching, not GPU FLOPs; sampling, cluster training and especially SIGN-style precomputation make GNNs production-friendly.
- Link prediction is a funnel: heuristics such as Adamic-Adar are strong, node-embedding models cannot count common neighbours, and the ranker should learn from impressed suggestions with acceptance labels plus policy filters.
- KG value in production is mostly entity linking and entity-centric features; KG embeddings and GraphRAG have real but narrower uses, and a curated KG used as an LLM tool is usually the most precise pattern.
- Most graph failures are leakage (test edges in the propagation graph, random splits, future features) or serving issues (version mixing, cold nodes); a temporal split, version-atomic publishing and a cheap-features-first path protect you.

## Question bank

Eighteen questions, from mechanics an interviewer can check in five minutes to strategy questions that separate a strong Staff engineer from someone who can set a multi-year graph agenda.

### Foundations

#### Q25.1 — What DeepWalk and node2vec actually learn
`Level: Foundations` · `Type: Concept` · `Time: ~8 min`

**Ask:** Explain how DeepWalk and node2vec produce node embeddings, what the $p$ and $q$ parameters do, and what matrix these methods are implicitly factorising. Would you use them for item-to-item recommendations today?

**Listen for:**

- Walks as sentences, skip-gram with negative sampling over window co-occurrence
- $p$ controls return, $q$ controls in-out; low $q$ for homophily, which is what recsys usually wants
- The NetMF result: a log of multi-hop transition matrices, so walks are smoothed matrix factorisation
- Transductive, featureless, unaligned across retrains
- A reasoned answer on current use: cheap strong baseline and feature, rarely the final model

<details markdown="1">
<summary>Model answer</summary>

DeepWalk samples truncated uniform random walks from each node, treats each walk as a sentence, and trains skip-gram with negative sampling: maximise $\log \sigma(z_u^\top z_v') + \sum_{n} \log \sigma(-z_u^\top z_n')$ for pairs $(u, v)$ within window $T$ on some walk, with negatives drawn from a smoothed degree distribution. Nodes that frequently appear near each other on walks become similar.

node2vec uses a second-order walk: after moving $t \to v$, the weight of stepping to $x$ is multiplied by $1/p$ if $x = t$, 1 if $x$ neighbours $t$, $1/q$ otherwise. Large $p$ discourages backtracking; small $q$ pushes outward and explores further (DFS-like) while large $q$ keeps the walk local (BFS-like). Counter-intuitively, the paper associates DFS-like walks with homophily (communities) and BFS-like walks with structural roles. For item recommendation you want homophily: items that live in the same engagement community.

Qiu et al. (NetMF, 2018) showed DeepWalk implicitly factorises $\log\left(\frac{\mathrm{vol}(G)}{bT}\sum_{r=1}^{T}(D^{-1}A)^r D^{-1}\right)$, the graph analogue of word2vec factorising shifted PMI. So the embedding is a low-rank approximation of a multi-hop, degree-normalised co-occurrence matrix; one can compute it directly with sparse matrix methods (NetMF, NetSMF, ProNE) faster than sampling walks.

Limitations: transductive (new nodes need retraining or ad hoc fold-in), no node features, embedding spaces not aligned across retrains (any rotation is equally optimal), and weights on edges must be handled explicitly via transition probabilities.

Would I use them? As a baseline and as features, yes: on an item co-engagement graph, node2vec item embeddings are a cheap item-to-item candidate source and a useful ranker feature. As the main retrieval model, no: a two-tower with content features and in-batch negatives or a GraphSAGE-style model handles cold items and features, which walks cannot.

</details>

**Follow-ups:**

- How would you get an embedding for a brand-new item? (Average embeddings of its first few co-engaged items, or train a content model to regress onto walk embeddings.)
- Why are the embeddings not comparable across two training runs, and what does that break? (Rotation invariance of the objective; downstream models and indexes must be refreshed together or aligned with Procrustes.)

**Red flags:**

- Thinks node2vec embeddings work for unseen nodes out of the box.
- Cannot relate walk co-occurrence to any matrix or to word2vec.

#### Q25.2 — Derive the GCN propagation rule
`Level: Foundations` · `Type: Math` · `Time: ~12 min`

**Ask:** Starting from spectral graph convolution, derive the Kipf and Welling GCN layer. Explain the renormalisation trick and what the normalisation $\tilde D^{-1/2} \tilde A \tilde D^{-1/2}$ does to high-degree nodes.

**Listen for:**

- Normalised Laplacian eigenbasis as graph Fourier basis; spectral filter $U g_\theta(\Lambda) U^\top$
- Chebyshev polynomial approximation makes it localised and avoids eigendecomposition
- First-order approximation, $\lambda_{\max} \approx 2$, parameter tying
- Renormalisation for numerical stability with depth (eigenvalues of $I + D^{-1/2} A D^{-1/2}$ up to 2)
- Low-pass filter interpretation; symmetric normalisation damps hubs on both ends

<details markdown="1">
<summary>Model answer</summary>

Let $L = I - D^{-1/2} A D^{-1/2} = U \Lambda U^\top$, eigenvalues in $[0, 2]$. The graph Fourier transform of a node signal $x$ is $U^\top x$; a spectral filter multiplies frequencies by $g_\theta(\lambda)$: $y = U g_\theta(\Lambda) U^\top x$. Problems: $O(n^3)$ eigendecomposition, $O(n^2)$ per filter application, and a free-form filter is not spatially localised.

ChebNet approximates $g_\theta(\Lambda) \approx \sum_{k=0}^{K} \theta_k T_k(\tilde \Lambda)$ with $\tilde\Lambda = 2\Lambda/\lambda_{\max} - I$. Because $U T_k(\tilde\Lambda) U^\top = T_k(\tilde L)$, the filter becomes $\sum_k \theta_k T_k(\tilde L) x$, a polynomial of degree $K$ in a sparse matrix, hence exactly $K$-hop localised and computable with $K$ sparse multiplies.

Take $K = 1$, $\lambda_{\max} \approx 2$, so $\tilde L = L - I = -D^{-1/2} A D^{-1/2}$:

$$
y = \theta_0 x + \theta_1 (L - I) x = \theta_0 x - \theta_1 D^{-1/2} A D^{-1/2} x.
$$

Tie $\theta = \theta_0 = -\theta_1$: $y = \theta (I + D^{-1/2} A D^{-1/2}) x$. That operator has eigenvalues in $[0, 2]$; repeated application causes exploding or vanishing signals. Renormalise: add self-loops $\tilde A = A + I$, $\tilde d_i = d_i + 1$, use $\hat A = \tilde D^{-1/2} \tilde A \tilde D^{-1/2}$, whose eigenvalues lie in $(-1, 1]$. Generalise to $C$ input channels and $F$ filters: $H' = \sigma(\hat A H W)$, $W \in \mathbb{R}^{C \times F}$. Stacking layers recovers higher-order filters with nonlinearities between them.

Per node, edge $(i, j)$ carries weight $1/\sqrt{\tilde d_i \tilde d_j}$. A hub neighbour $j$ contributes little to each of its many neighbours (it is uninformative, like a stop word), and a hub receiver $i$ gets a sum damped by $1/\sqrt{\tilde d_i}$ instead of growing with degree. Compared to random-walk normalisation $\tilde D^{-1}\tilde A$ (a plain mean), the symmetric form keeps the operator symmetric (real spectrum) and penalises both endpoints. $\hat A$ is a low-pass filter: its frequency response $1 - \tilde\lambda$ on the renormalised Laplacian is near 1 for smooth signals and small for high frequencies, which is the formal reason GCNs suit homophilous graphs and over-smooth with depth.

</details>

**Follow-ups:**

- What happens on a heterophilous graph, for example a dating graph where edges connect dissimilar users? (Low-pass is the wrong inductive bias; use separate self and neighbour transforms, signed or high-pass filters, as in H2GCN or GPR-GNN.)
- On a bipartite user-item graph, what changes about the spectrum? (Symmetric spectrum with eigenvalue $-1$ present without self-loops; oscillation between sides, one reason LightGCN combines layers.)

**Red flags:**

- Treats the normalisation as an arbitrary engineering choice.
- Claims GCN layers learn per-edge weights.

#### Q25.3 — Heuristics for People You May Know
`Level: Foundations` · `Type: Math` · `Time: ~10 min`

**Ask:** Before any learning, how would you score candidate connections for People You May Know? Define common neighbours, Jaccard and Adamic-Adar, tell me which you would pick and why, and estimate the cost of computing friends-of-friends for 500 million users.

**Listen for:**

- Correct formulas; Adamic-Adar's $1/\log$ degree damping of hub intermediaries
- Intuition: a shared friend with few friends is strong evidence; a shared celebrity is noise
- Cost estimate with average degree, and fan-out caps on intermediates
- Heuristics as features to a learned ranker, not the final scorer
- Product nuance: reciprocity, privacy, already-rejected suggestions

<details markdown="1">
<summary>Model answer</summary>

With $\Gamma(u)$ the neighbour set: common neighbours $\mathrm{CN} = |\Gamma(u) \cap \Gamma(v)|$; Jaccard divides by the union, penalising users with many friends; Adamic-Adar $\mathrm{AA} = \sum_{w \in \Gamma(u) \cap \Gamma(v)} 1/\log|\Gamma(w)|$ weights each shared friend by how selective that friend is. Resource allocation uses $1/|\Gamma(w)|$, an even sharper hub penalty.

I would default to Adamic-Adar or resource allocation for social graphs: in Liben-Nowell and Kleinberg's classic comparison and in many later studies, AA-type scores beat raw common neighbours, because shared low-degree friends indicate a real shared circle (same school, same team) while shared hubs indicate nothing. Jaccard over-penalises sociable users.

Cost: with average degree 200, each user has up to $200^2 = 40{,}000$ two-hop paths before deduplication. For 500 million users that is $2 \times 10^{13}$ path enumerations: too much to do naively every day. Mitigations: cap fan-out per intermediate (for example only the top 100 strongest ties of each friend), skip intermediates above a degree threshold (celebrities contribute almost nothing to AA anyway, by construction), sample, and update incrementally: when edge $(a, b)$ is created, only the FoF lists of $a$'s and $b$'s neighbourhoods change. Computation is a distributed self-join on the edge table keyed by the intermediate node, which is where hubs create skew; salting hub keys or excluding them is standard.

In production these scores become features (CN, AA, mutual groups, mutual contacts, recency of the mutual ties, embedding similarity) to a learned ranker trained on impression-level accept labels. Product constraints: exclude existing connections and pending requests, apply suppression for previously dismissed suggestions, respect blocks and privacy settings, and treat reciprocal follow-backs as a separate surface.

</details>

**Follow-ups:**

- Why does a GNN that scores $h_u^\top h_v$ struggle to learn common-neighbour counts? (Node embeddings are computed independently; pairwise structure needs labelling tricks as in SEAL or explicit pairwise features.)
- How would you handle a user with zero friends? (Contact book, co-membership, location or school signals, onboarding interest graph; no graph signal exists to exploit.)

**Red flags:**

- No cost estimate, or assumes an all-pairs computation.
- Ignores privacy and blocking entirely.

#### Q25.4 — Transductive versus inductive, and why GraphSAGE mattered
`Level: Foundations` · `Type: Concept` · `Time: ~8 min`

**Ask:** What does it mean for a graph embedding method to be inductive, why is GCN as originally formulated considered transductive, and why does this property matter so much for a product catalogue where 5% of items are new every day?

**Listen for:**

- Transductive: parameters include per-node embeddings or the model is trained on a fixed graph
- Inductive: learned aggregation functions over features apply to unseen nodes and graphs
- GraphSAGE: sampled neighbourhoods, concatenation of self and neighbour, feature-based
- Cold-start chain: content features plus a few edges give an immediate embedding
- Caveat: inductive does not mean good with zero edges; content features carry that case

<details markdown="1">
<summary>Model answer</summary>

A transductive method learns representations for a fixed set of nodes; to embed a new node you retrain or approximate. DeepWalk, node2vec and LightGCN (whose only parameters are per-node ID embeddings) are transductive. The original GCN paper trains full-batch on one fixed graph with the full normalised adjacency; the weights $W$ themselves could be applied to new nodes, but the training setup (semi-supervised node classification on that graph, full-graph normalisation) was transductive.

An inductive method learns functions that map a node's features and its neighbourhood's features to an embedding. GraphSAGE's layer $h_i' = \sigma(W[h_i \Vert \mathrm{AGG}(\{h_j : j \in S(i)\})])$ has no per-node parameters, so any node with features and edges can be embedded at inference, including nodes in a graph never seen during training. Fixed-size neighbour sampling also makes compute per node bounded, enabling minibatch training.

For a catalogue with 5% daily churn, transductive models leave new items with no embedding until the next retrain, and the next retrain changes the space for everyone. An inductive model embeds a new item using its content features (title, image embedding, category) at layer 0 and whatever early edges exist (co-views in the first hours) at layer 1 and above; its representation improves as edges accumulate, without retraining. The honest caveat: with zero edges, the GNN reduces to a feature MLP, so the content features carry the cold start. The graph's role is making the first handful of interactions count more by connecting the item to warm neighbours.

</details>

**Follow-ups:**

- Can you make LightGCN inductive? (Replace ID embeddings with a feature encoder at layer 0, or fold in new nodes by propagating from neighbours' embeddings.)
- What changes for a new user versus a new item? (Users often have few features; the online one-hop aggregator over recent engagements is the inductive embedding.)

**Red flags:**

- Equates inductive with "works for nodes with no data".

#### Q25.5 — Personalized PageRank: closed form and how many steps you need
`Level: Foundations` · `Type: Math` · `Time: ~10 min`

**Ask:** Define personalized PageRank from a seed node $s$ with restart probability $\alpha$. Derive its closed form, explain why it is a weighted sum over walk lengths, and estimate how many power-iteration steps or Monte Carlo walks you need for a useful approximation when $\alpha = 0.15$.

**Listen for:**

- The fixed-point equation and the geometric series form.
- Truncation error is exactly the leftover geometric mass, $(1-\alpha)^{K+1}$.
- Expected walk length $1/\alpha$, about 6.7 steps for $\alpha=0.15$.
- Monte Carlo error scales with $1/\sqrt{N\pi(v)}$, so small scores need many walks.
- Mention of local push algorithms that touch only a neighbourhood.

<details markdown="1">
<summary>Model answer</summary>

**Definition.** Let $P$ be the row-stochastic transition matrix of the graph, $P_{uv} = w_{uv} / \sum_{v'} w_{uv'}$, and $e_s$ the row indicator of the seed. A walker at each step restarts at $s$ with probability $\alpha$, otherwise moves along an edge. The stationary distribution $\pi$ (a row vector) satisfies

$$
\pi = \alpha e_s + (1-\alpha)\,\pi P .
$$

**Closed form.** Rearranging, $\pi (I - (1-\alpha)P) = \alpha e_s$. Since $P$ has spectral radius 1 and $1-\alpha < 1$, the inverse exists and the Neumann series converges:

$$
\pi = \alpha\, e_s \left(I - (1-\alpha)P\right)^{-1} = \sum_{k=0}^{\infty} \alpha (1-\alpha)^k \, e_s P^k .
$$

Read it as: $e_s P^k$ is the distribution of a plain random walk after exactly $k$ steps, and $\alpha(1-\alpha)^k$ is the probability that a walk's length before restart is exactly $k$, a geometric distribution with mean $(1-\alpha)/\alpha$, about 5.7 edges for $\alpha = 0.15$ (or $1/\alpha \approx 6.7$ if you count visited nodes including the start). So PPR is a mixture of multi-hop neighbourhoods with geometrically decaying weight. Larger $\alpha$ means more local, more personalised scores; smaller $\alpha$ drifts toward global popularity.

**Truncation.** If you stop after $K$ steps of power iteration starting from $\pi_0 = \alpha e_s$, the missing mass is

$$
\sum_{k=K+1}^{\infty} \alpha(1-\alpha)^k = (1-\alpha)^{K+1} .
$$

For an $L_1$ error of $10^{-3}$ with $\alpha = 0.15$: $K+1 \ge \ln(10^{-3}) / \ln(0.85) \approx 6.91 / 0.163 \approx 42.5$, so about 42 iterations. Each iteration is a sparse matrix-vector product over the whole graph, which is why full power iteration per user is infeasible at billion-edge scale.

**Monte Carlo.** Run $N$ walks from $s$, each terminating with probability $\alpha$ per step, and count terminal (or visited) nodes. The estimate of $\pi(v)$ is a binomial proportion with relative standard error about

$$
\sqrt{\frac{1-\pi(v)}{N\,\pi(v)}} .
$$

For $\pi(v) = 10^{-3}$ and 10 percent relative error you need $N \approx 1/(\pi(v)\cdot 0.01) = 10^5$ walks. But for recommendation you only need the top few hundred nodes, which have much larger scores, so a few thousand walks of average length under 7 steps, a few tens of thousands of edge lookups, is enough. This is the Pixie insight: in-memory walks with early stopping once the top-$k$ stabilises.

**Local push.** The forward-push algorithm (Andersen, Chung and Lang, 2006) maintains a residual and pushes mass only from nodes whose residual exceeds $\epsilon \cdot \text{degree}$; its work is $O(1/(\alpha\epsilon))$, independent of graph size. Production systems often combine push for the near neighbourhood with walks for the tail.

**Practical caveat.** High-degree hubs absorb walk mass and push everyone toward popular items. Common fixes are degree-normalised scores (dividing $\pi(v)$ by a power of $\deg(v)$) and pruning hub edges. See [./14_recommender_systems_end_to_end.md](./14_recommender_systems_end_to_end.md) for where this sits in candidate generation.

</details>

**Follow-ups:**

- How does PPR change on a bipartite user-item graph, where walks alternate sides?
- Why might you score by visit counts instead of terminal-node counts?
- How would you make PPR multi-seed, for a user with 50 recent interactions?

**Red flags:**

- Confuses restart probability with damping in a way that flips the locality intuition.
- Claims power iteration per request is cheap at billion-edge scale.
- Cannot relate walk count to estimation error.

#### Q25.6 — Build an item-item co-engagement graph that is not just popularity
`Level: Foundations` · `Type: Coding` · `Time: ~15 min`

**Ask:** Given interaction logs as (user_id, item_id) pairs, write code that builds a sparse item-item graph for candidate generation. Raw co-occurrence counts make every item's top neighbour the most popular item. Fix that, handle heavy users, and keep the graph small enough to serve.

**Listen for:**

- Co-occurrence as $B^\top B$ on a sparse user-item matrix.
- Normalisation by item popularity: cosine, Jaccard, or PMI-style.
- Down-weighting or capping heavy users, whose quadratic pair count dominates both cost and signal.
- Removing self-loops and keeping top-$k$ neighbours per item.
- Awareness of the memory blow-up of $B^\top B$.

<details markdown="1">
<summary>Model answer</summary>

**Why raw counts fail.** If item $j$ is consumed by 30 percent of users, it co-occurs with everything. Count $c_{ij}$ grows roughly as $n_i n_j / U$ under independence, so ranking neighbours of $i$ by $c_{ij}$ ranks by $n_j$. You need a score that compares observed co-occurrence to what popularity alone predicts.

**Common normalisations.**

- Cosine: $c_{ij} / \sqrt{n_i n_j}$, the default and robust.
- Jaccard: $c_{ij} / (n_i + n_j - c_{ij})$.
- Lift or PMI: $\log \frac{c_{ij}\, U}{n_i n_j}$, which strongly favours rare pairs and needs a minimum-count threshold or smoothing, otherwise two items seen once together by one user score highest.
- Asymmetric conditional, $c_{ij}/n_i$ with a popularity penalty $n_j^{-\beta}$, $\beta \in [0.3, 0.7]$ tuned online, which is what many production "also viewed" systems effectively use.

**Heavy users.** A user with $m$ items contributes $m(m-1)/2$ pairs. One crawler or power user with 20,000 items contributes 200 million pairs, which dominates both compute and the graph. Weight each user's row by $1/\log(1+m)$ or $1/m$ (the latter is like a random-walk transition), and cap $m$ by keeping the most recent items.

```python
import numpy as np
import scipy.sparse as sp

def build_item_graph(user_ids, item_ids, n_users, n_items,
                     max_items_per_user=500, top_k=100, min_count=3):
    user_ids = np.asarray(user_ids)
    item_ids = np.asarray(item_ids)
    B = sp.csr_matrix((np.ones(len(user_ids), dtype=np.float32),
                       (user_ids, item_ids)), shape=(n_users, n_items))
    B.data[:] = 1.0                      # binarise duplicate interactions

    # cap heavy users; in production keep their most recent items instead
    for u in range(n_users):
        s, e = B.indptr[u], B.indptr[u + 1]
        if e - s > max_items_per_user:
            B.data[s + max_items_per_user:e] = 0.0
    B.eliminate_zeros()

    m = np.diff(B.indptr).astype(np.float32)
    w = 1.0 / np.log1p(np.maximum(m, 1.0))          # down-weight heavy users
    Bw = sp.diags(np.sqrt(w)) @ B                   # each pair gets weight w

    C = (Bw.T @ Bw).tocsr()                         # weighted co-occurrence
    raw = (B.T @ B).tocsr()                         # unweighted pair counts
    C = C.multiply(raw >= min_count).tocsr()        # drop rare pairs
    C.setdiag(0.0)
    C.eliminate_zeros()

    n = np.asarray(B.sum(axis=0)).ravel()
    inv_sqrt = sp.diags(1.0 / np.sqrt(np.maximum(n, 1.0)))
    S = (inv_sqrt @ C @ inv_sqrt).tocsr()           # cosine-style score

    indptr, indices, data = [0], [], []
    for i in range(n_items):                        # top-k neighbours per item
        s, e = S.indptr[i], S.indptr[i + 1]
        cols, vals = S.indices[s:e], S.data[s:e]
        if len(vals) > top_k:
            idx = np.argpartition(-vals, top_k)[:top_k]
            cols, vals = cols[idx], vals[idx]
        indices.extend(cols.tolist())
        data.extend(vals.tolist())
        indptr.append(len(indices))
    return sp.csr_matrix((data, indices, indptr), shape=(n_items, n_items))
```

**Scale notes.** At production scale, $B^\top B$ is computed in a distributed join (pairs emitted per user, then reduced), never as a single in-memory product: with 100 million items, even 1,000 neighbours per item is $10^{11}$ entries before pruning. Pruning top-$k$ per item, typically 50 to 200, gives a graph of 5 to 20 billion edges, which fits in a sharded in-memory store. Recompute daily and add a streaming delta for fresh items.

**Evaluation.** Offline, measure recall of the next item a user engaged with among the union of neighbours of their recent items, and report it by popularity bucket; a fix for popularity bias should lift the tail without collapsing the head. See [./14_recommender_systems_end_to_end.md](./14_recommender_systems_end_to_end.md).

</details>

**Follow-ups:**

- How would you make the graph directional, for "bought after" rather than "bought together"?
- What changes if interactions have dwell time or ratings?
- How would you detect that a bot farm has injected edges?

**Red flags:**

- Computes a dense item-item matrix.
- No popularity normalisation, or PMI with no minimum count.
- Ignores heavy users.

### Depth

#### Q25.7 — Real-time recommendations with random walks
`Level: Senior` · `Type: Design` · `Time: ~15 min`

**Ask:** Design a Pixie-style recommender: given a user's last 20 engaged items, return 500 related items in under 60 ms p99 from a bipartite item-collection graph with 3 billion items and 20 billion edges. Explain how walks produce scores, how you combine multiple query items, how you hit the latency budget, and how new engagement shows up.

**Listen for:**

- Walks with restart approximate personalised PageRank; visit counts as scores
- Multi-query combination that rewards agreement across query items
- Early stopping on convergence of the top-K; walk budget per query weighted by importance and degree
- Graph pruning and degree capping; single-machine in-memory compact graph replicated
- Freshness through the query set; graph rebuilds periodically

<details markdown="1">
<summary>Model answer</summary>

**Graph.** Bipartite items and collections (boards, playlists, carts). Prune before loading: drop collections whose topic distribution has high entropy (they connect unrelated items), cap item degree by keeping the most relevant collections, drop spam. Store as CSR: 20 billion edges as 4-byte ids is 80 GB per direction, so about 160 GB, which fits in a large-memory server. Replicate the server for throughput; no sharding, no network hops during a walk.

**Walk.** From query item $q$, repeat: step item to random collection to random item; after each step, with probability $\alpha$ (or at a sampled walk length) restart at $q$. Count visits $V_q[p]$. Visit frequency approximates PPR from $q$. Bias the collection-to-item step towards items matching the user's language or topic for personalisation without retraining.

**Multiple queries.** Allocate steps $N_q$ per query item proportional to its weight (recency, engagement strength) and scaled by a degree-dependent factor so a low-degree item (whose walks stay concentrated) does not need as many steps as a hub. Combine $V[p] = (\sum_q \sqrt{V_q[p]})^2$: an item reached moderately from five query items outranks one reached heavily from a single query item, which favours items consistent with the whole session.

**Latency.** A random step is two memory lookups, roughly 100 ns each with cache misses, so 100,000 steps take on the order of 10 to 20 ms single-threaded; parallelise across query items on multiple cores. Early stopping: stop a query's walks once $n_p$ items have at least $n_v$ visits (say 1,000 items with 4 visits), since the top ranks stabilise well before the full budget. That typically halves the work with negligible quality loss.

**Freshness.** Personalisation lives in the query set, which is the user's real-time history from the event stream, so a click two seconds ago changes the next request. Graph structure refreshes by daily or hourly rebuilds; brand-new items are not reachable until the rebuild, so pair Pixie with a content-based or ANN source for cold items.

**Output.** 500 candidates to the ranker, with visit-count features passed along. Filter seen items and policy-violating content before returning.

</details>

**Follow-ups:**

- Pixie surfaces popular hub items too often. Fix it. (Degree normalisation of visit counts, for example dividing by $d_p^\beta$; pruning; hub-aware walk transitions.)
- How do you test a change to the pruning rule offline? (Replay historical sessions; recall of next engagement; also diversity and coverage; then online.)

**Red flags:**

- Proposes a distributed graph database with network calls per step.
- No mechanism for freshness or for cold items.

#### Q25.8 — Why LightGCN beats NGCF
`Level: Senior` · `Type: Concept` · `Time: ~12 min`

**Ask:** LightGCN removed feature transformations and nonlinearities from NGCF and got better recall. Explain why, write down the model, and tell me whether you would expect it to beat a well-tuned matrix factorisation in production.

**Listen for:**

- Inputs are ID embeddings; a weight matrix on top of a free embedding adds no expressivity
- Training difficulty, not just overfitting (training loss also improves)
- Symmetric normalised propagation, layer combination as truncated PPR, BPR loss
- Layer combination mitigates over-smoothing and mixes hop orders
- Honest view of the iALS/MF tuning debate; production gains depend on sparsity

<details markdown="1">
<summary>Model answer</summary>

**Model.** Only parameters: $E^{(0)}$, ID embeddings for users and items. Propagate on the bipartite graph with $\hat A = D^{-1/2} A D^{-1/2}$ (no self-loops): $E^{(k+1)} = \hat A E^{(k)}$, combine $E = \frac{1}{K+1}\sum_{k=0}^{K} E^{(k)}$, score $\hat y_{ui} = e_u^\top e_i$, train with BPR $-\sum \log \sigma(\hat y_{ui} - \hat y_{uj}) + \lambda \Vert E^{(0)}\Vert^2$, regularising only layer 0.

**Why subtraction helps.** GCN's per-layer $W$ and $\sigma$ are designed to extract signal from rich node features. In collaborative filtering the input is a one-hot ID, so $W x_{\text{id}}$ is just another free embedding; $W$ adds parameters without representational power, and nonlinearities make optimisation of very sparse BPR harder. He et al. show LightGCN achieves lower training loss and better test recall, so it is a better-conditioned problem, not only a regularised one.

**What the propagation buys.** Expanding, $e_u = \sum_k \alpha_k (\hat A^k E^{(0)})_u$. One hop: the user becomes a normalised sum of the items they engaged (like an item-based user tower). Two hops: user-user and item-item similarity weighted by co-engagement and inverse sqrt degrees. The layer combination is a truncated, uniformly weighted random-walk series, similar to APPNP's PPR propagation; keeping layer 0 preserves node identity and prevents over-smoothing at $K = 3$ or 4. Because the propagation is linear, LightGCN is equivalent to MF whose embeddings are constrained to be graph-smoothed: a structural prior that helps most for sparse users and items.

**Versus tuned MF.** On sparse academic benchmarks LightGCN reports 10% or more relative recall gains over MF. Rendle and colleagues showed that carefully tuned iALS closes much of the gap on standard benchmarks, so part of the reported gain is baseline under-tuning. In production with dense engagement, rich side features and a sequence-aware two-tower, I would expect LightGCN-style smoothing to help mainly sparse cohorts. I would test it as an additional candidate source or as a regulariser rather than replace the main retriever. Practical issues: full-graph propagation each step is expensive at billions of edges, so production variants precompute propagation or sample.

</details>

**Follow-ups:**

- Why might weighted layer combination ($\alpha_k$ learned or decaying) help? (Controls effective receptive field; decaying weights resemble PPR with restart.)
- How would you add item content features? (Encode features into layer 0 for items, making it inductive; keep propagation linear.)

**Red flags:**

- "Nonlinearities always help, so the paper must be wrong."
- Cannot write the normalisation or the loss.

#### Q25.9 — Over-smoothing versus over-squashing
`Level: Senior` · `Type: Math` · `Time: ~12 min`

**Ask:** A colleague increased a GraphSAGE model from 2 to 6 layers to "capture longer-range signal" and recall dropped. Explain over-smoothing and over-squashing mathematically, how to tell which one bit you, and what you would do instead.

**Listen for:**

- Repeated low-pass filtering converges to the dominant eigenvector; spectral gap sets the rate
- Small-world diameter of engagement graphs: few layers already cover much of the graph
- Over-squashing as Jacobian sensitivity bounded by powers of the normalised adjacency; bottlenecks
- Diagnostics: pairwise embedding similarity or Dirichlet energy across depth; sensitivity analysis
- Remedies: residual/initial connections, layer combination, PPR propagation decoupled from depth, rewiring

<details markdown="1">
<summary>Model answer</summary>

**Over-smoothing.** Ignoring weights and nonlinearities, $L$ layers apply $\hat A^L$. Write $\hat A = \sum_k \lambda_k u_k u_k^\top$ with $1 = \lambda_1 > |\lambda_2| \ge \ldots$ on a connected non-bipartite graph with self-loops. Then $\hat A^L x = \sum_k \lambda_k^L (u_k^\top x) u_k \to (u_1^\top x) u_1$ at rate $|\lambda_2|^L$, and $u_1 \propto \tilde D^{1/2}\mathbf{1}$, so up to a degree scaling every node gets the same representation. With weights and ReLU the picture is similar unless weight norms grow to counteract it (Oono and Suzuki, 2020, show exponential convergence to a low-dimensional subspace under norm conditions). Engagement graphs are small-world with large spectral gaps, so convergence is fast: two or three layers already mix most of a user's reachable neighbourhood with popular hubs.

**Over-squashing.** The receptive field after $L$ layers grows like $d^L$ nodes, all compressed into one fixed-width vector. Topping et al. bound $\Vert\partial h_i^{(L)}/\partial x_j\Vert \le c^L (\hat A^L)_{ij}$: if $j$ is reachable only through a bottleneck, $(\hat A^L)_{ij}$ is tiny and $j$ cannot influence $i$ no matter how many layers you add. It is about information not arriving, not about representations becoming identical.

**Diagnosis.** Over-smoothing: mean pairwise cosine similarity of node embeddings rises towards 1 with depth; Dirichlet energy collapses; recall drops broadly, especially for distinctive users, and popular items dominate retrieval. Over-squashing: performance on tasks that need specific distant information is poor while embeddings remain diverse; Jacobian sensitivity from distant nodes is negligible. For a recall drop when going 2 to 6 layers on an engagement graph, over-smoothing plus overfitting and neighbourhood explosion noise are the likely causes.

**What to do.** Keep message-passing depth at 2 to 3; if longer-range signal is wanted, decouple propagation from depth with PPR-style propagation $\sum_k \alpha(1-\alpha)^k \hat A^k$ (APPNP), which always retains a share of the node's own features; use initial residual connections (GCNII) or layer combination (LightGCN, JK-Net); or construct neighbourhoods by random walks (PinSage) so one layer already aggregates important multi-hop nodes. For over-squashing, rewire: add PPR or co-engagement shortcut edges, or a virtual node.

</details>

**Follow-ups:**

- Why does PPR propagation not over-smooth as $K \to \infty$? (The geometric series converges to $\alpha(I - (1-\alpha)\hat A)^{-1}X$, which keeps a restart term on each node's own features.)
- Is over-smoothing ever desirable? (Mild smoothing is exactly the denoising that helps sparse nodes; the question is the amount.)

**Red flags:**

- Treats the two as synonyms.
- Answers "add more data" or "add dropout" without a mechanism.

#### Q25.10 — Sizing GNN training and inference
`Level: Senior` · `Type: Math` · `Time: ~12 min`

**Ask:** We want a 2-layer GraphSAGE on an item graph with 2 billion nodes, average degree 50, 256-dimensional fp16 features. Estimate the cost of a training step with fan-outs (25, 10) and batch size 1,024, tell me where the bottleneck is, and design inference for all nodes nightly.

**Listen for:**

- Node counts per batch from fan-outs, feature bytes fetched per step
- Bottleneck is feature fetching and sampling, not GPU compute
- Mitigations: partitioning, hot-node feature caching, pipelining, precomputed propagation
- Inference must not recompute shared computation trees; layer-wise full-graph passes
- Storage numbers for graph and features

<details markdown="1">
<summary>Model answer</summary>

**Storage.** Edges: $2 \times 10^9 \times 50 = 10^{11}$ directed edges; at 4 bytes per neighbour id that is 400 GB (8-byte ids would be 800 GB). Features: $2 \times 10^9 \times 256 \times 2$ bytes $\approx$ 1 TB. Neither fits in one GPU; both need sharding across a CPU cluster or a mix of host memory and SSD.

**Training step.** Seeds 1,024; 1-hop sampled nodes $1{,}024 \times 25 = 25{,}600$; 2-hop $25{,}600 \times 10 = 256{,}000$. Total up to about 283,000 feature rows (fewer after deduplication, which matters a lot for hub-rich graphs). At 512 bytes per row, about 145 MB of features per step. GPU compute: layer 2 aggregates 256,000 rows and applies a $512 \times 256$ matrix at 25,600 nodes, layer 1 at 1,024 nodes; a few GFLOPs, sub-millisecond on a modern GPU. Moving 145 MB from remote shards at, say, 10 GB/s effective is about 15 ms, plus sampling latency. So the step is IO-bound by more than an order of magnitude. With link-prediction training, positives and negatives each need their own computation trees, multiplying the IO.

**Mitigations.** Partition the graph (METIS or streaming partitioners) so most sampled neighbours are local; cache features of the highest-degree nodes on GPU or host (in power-law graphs, a cache of 1 to 5% of nodes can serve a large share of sampled rows); compress features (int8 or product quantisation); pipeline CPU sampling and fetch with GPU compute; reduce fan-out at the expanding layer. If the model can be made linear in propagation, use SIGN-style precomputation and train an MLP with no graph IO at all.

**Inference.** Per-node computation trees overlap massively: computing each of 2 billion nodes independently would refetch each node's features about $1 + 25 + 250$ times. Instead do layer-wise passes, as in PinSage: pass 1 computes $h^{(1)}$ for every node from its sampled (or full, capped) neighbours with one distributed join of edges with features; pass 2 computes $h^{(2)}$ from $h^{(1)}$ of neighbours. Each pass is one shuffle of edge-sized data, about $10^{11}$ edge-rows; with a capped deterministic neighbourhood (top-$k$ by weight) inference is reproducible. A few hours on a Spark or Beam cluster. Then build ANN indexes and publish atomically with a version id.

</details>

**Follow-ups:**

- Your partitioning is good but one partition holds a mega-hub with 50 million edges. (Cap degree for message passing; split hub adjacency across workers; sample neighbours from the hub at read time.)
- How do you keep training and inference neighbourhoods consistent? (Same sampler or same deterministic top-k by importance; mismatch causes train-serve skew.)

**Red flags:**

- Assumes GPU FLOPs are the constraint.
- Proposes per-node online inference for 2 billion nodes.

#### Q25.11 — Relation patterns in KG embeddings
`Level: Senior` · `Type: Math` · `Time: ~10 min`

**Ask:** Prove that TransE cannot model a symmetric relation like "married_to" without collapsing entities, show how RotatE handles symmetry, inversion and composition, and tell me how you would evaluate a KG embedding model without fooling yourself.

**Listen for:**

- The $2r \approx 0$ argument; also the 1-to-N collapse
- RotatE: unit-modulus complex rotations; symmetry as rotation by $0$ or $\pi$, inversion as conjugate, composition as angle addition
- DistMult symmetric by construction; ComplEx handles antisymmetry
- Filtered ranking metrics; inverse-relation leakage (FB15k to FB15k-237)
- Awareness that tuning can reorder leaderboards

<details markdown="1">
<summary>Model answer</summary>

**TransE and symmetry.** TransE wants $h + r \approx t$. If $r$ is symmetric, both $(a, r, b)$ and $(b, r, a)$ hold, so $a + r \approx b$ and $b + r \approx a$. Adding: $2r \approx 0$, so $r \approx 0$, and then $a \approx b$. Every married pair collapses to the same point, contaminating all their other relations. Similarly, for 1-to-N relations, $(h, r, t_1)$ and $(h, r, t_2)$ force $t_1 \approx t_2$.

**RotatE.** Entities in $\mathbb{C}^d$, relation $r$ with $|r_k| = 1$, i.e. $r_k = e^{i\theta_k}$, score $-\Vert h \circ r - t\Vert$. Symmetry: if $r \circ r = 1$ element-wise, i.e. $\theta_k \in \{0, \pi\}$, then $t = h \circ r$ implies $h = t \circ r$, with no collapse since $r \neq 1$ when some $\theta_k = \pi$. Antisymmetry: $r \circ r \neq 1$. Inversion: $r_2 = \bar r_1$ (rotate back). Composition: if $r_3 = r_1 \circ r_2$, i.e. $\theta_3 = \theta_1 + \theta_2$, then $(x, r_1, y), (y, r_2, z) \Rightarrow (x, r_3, z)$. DistMult's trilinear product $\sum_k h_k r_k t_k$ is symmetric in $h, t$, so it cannot model antisymmetric relations at all; ComplEx breaks this with a conjugate on $t$.

**Evaluation.** For each test triple, corrupt the tail (and separately the head) with every entity, rank the true one, and **filter** out corruptions that are themselves known true triples in train, validation or test. Report MRR and Hits@1/3/10. Check for inverse-relation leakage: FB15k and WN18 contained test triples whose inverses were in training, so a trivial rule scored near state of the art; use FB15k-237 and WN18RR, and for production KGs construct splits that remove inverses and duplicates. Add a temporal split if facts are time-stamped. Compare against a well-tuned baseline (Ruffinelli et al., 2020, showed that tuning makes older models competitive), and evaluate on the downstream task you actually care about: entity-card completion precision, or recommendation lift, not just MRR.

</details>

**Follow-ups:**

- Can RotatE model 1-to-N relations? (Not well either; rotation is a bijection. Probabilistic or box-based embeddings, or relation-specific projections, help.)
- Where would KG embeddings actually be used in a recsys? (Cold item features, KG completion to fill missing attributes, candidate expansion via related entities.)

**Red flags:**

- Unfiltered ranking metrics.
- Believes KG completion accuracy directly predicts recommendation lift.

#### Q25.12 — Implement LightGCN propagation
`Level: Senior` · `Type: Coding` · `Time: ~15 min`

**Ask:** In PyTorch, implement the LightGCN forward pass for a bipartite graph given as a list of (user, item) interaction pairs, plus the BPR loss for a batch of (user, positive, negative) triples. Use sparse operations and make it correct for users or items with zero degree.

**Listen for:**

- Builds a symmetric $(U + I) \times (U + I)$ sparse adjacency from both edge directions
- Degree normalisation with safe handling of zero degree
- Layer combination including layer 0
- BPR via `logsigmoid` of score differences; L2 regularisation on layer-0 embeddings of batch nodes
- Awareness of full-graph cost per step and when to cache

<details markdown="1">
<summary>Model answer</summary>

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class LightGCN(nn.Module):
    def __init__(self, num_users, num_items, edges, dim=64, num_layers=3):
        super().__init__()
        self.num_users, self.num_items = num_users, num_items
        self.num_layers = num_layers
        self.emb = nn.Embedding(num_users + num_items, dim)
        nn.init.normal_(self.emb.weight, std=0.1)
        self.register_buffer("adj", self._norm_adj(edges), persistent=False)

    def _norm_adj(self, edges):
        n = self.num_users + self.num_items
        u = edges[:, 0]
        i = edges[:, 1] + self.num_users
        rows = torch.cat([u, i])
        cols = torch.cat([i, u])
        deg = torch.zeros(n).scatter_add_(0, rows, torch.ones_like(rows, dtype=torch.float))
        inv_sqrt = deg.pow(-0.5)
        inv_sqrt[torch.isinf(inv_sqrt)] = 0.0
        vals = inv_sqrt[rows] * inv_sqrt[cols]
        adj = torch.sparse_coo_tensor(torch.stack([rows, cols]), vals, (n, n))
        return adj.coalesce()

    def propagate(self):
        x = self.emb.weight
        out = x / (self.num_layers + 1)
        for _ in range(self.num_layers):
            x = torch.sparse.mm(self.adj, x)
            out = out + x / (self.num_layers + 1)
        return out[: self.num_users], out[self.num_users:]

    def bpr_loss(self, users, pos, neg, reg=1e-4):
        user_e, item_e = self.propagate()
        u, p, n = user_e[users], item_e[pos], item_e[neg]
        loss = -F.logsigmoid((u * p).sum(-1) - (u * n).sum(-1)).mean()
        e0 = torch.cat([self.emb(users), self.emb(pos + self.num_users), self.emb(neg + self.num_users)])
        return loss + reg * e0.pow(2).sum() / users.numel()


edges = torch.tensor([[0, 0], [0, 2], [1, 1], [2, 2]])
model = LightGCN(num_users=3, num_items=3, edges=edges, dim=8)
loss = model.bpr_loss(torch.tensor([0, 1]), torch.tensor([0, 1]), torch.tensor([1, 2]))
loss.backward()
```

Notes worth saying aloud: zero-degree nodes get `inf` from `pow(-0.5)`, which must be zeroed (they then keep only their layer-0 embedding, scaled by $1/(K+1)$); edges are deduplicated by `coalesce` summing values, so deduplicate the input if repeated interactions should not count twice; each training step propagates the whole graph, which is fine for millions of edges but not billions, where you would sample subgraphs around the batch or cache propagated embeddings and refresh periodically. Negatives here are uniform; in practice sample several per positive and exclude known positives.

</details>

**Follow-ups:**

- How would you evaluate it? (Full-ranking Recall@20 and NDCG@20 excluding training interactions, on a temporal split.)
- Make inference cheap. (Propagate once after training, store final embeddings, serve with ANN.)

**Red flags:**

- Forgets the reverse edge direction, giving a non-symmetric operator.
- Applies a nonlinearity or weight matrix per layer.

#### Q25.13 — The link-prediction model that was too good
`Level: Senior` · `Type: Debugging` · `Time: ~12 min`

**Ask:** A team reports a GNN for follow recommendations with offline AUC 0.98 and Recall@50 three times the production model. The A/B test is flat. Walk me through how you would find out what happened.

**Listen for:**

- Checks whether test edges were present in the message-passing graph
- Random versus temporal split; feature timestamps
- Reciprocal edges; repeat interactions
- Easy negatives inflating AUC; ranking metric against realistic candidates
- Offline target versus product target (future edges versus accepted suggestions); candidate overlap with production

<details markdown="1">
<summary>Model answer</summary>

I would go through the pipeline in the order where leakage is most likely and cheapest to check.

1. **Message-passing graph at evaluation.** Ask: when scoring test edge $(u, v)$, which adjacency computed $h_u$ and $h_v$? If the full graph was used, $v$ is literally a neighbour of $u$ and the score is a lookup. Fix by removing validation and test edges from the propagation graph. A quick test: rerun evaluation with the test edges removed from the adjacency; a collapse in metrics confirms it.
2. **Split type.** If edges were split at random over a multi-year graph, training contains edges formed after test edges: the model sees a user's 2025 friends when predicting a 2023 friend. Redo with a temporal split: graph and features frozen at $T$, targets are edges formed in $(T, T + 14\text{ days}]$.
3. **Feature leakage.** Node features such as follower count or degree computed today encode future edges. Recompute as of $T$.
4. **Reciprocity and duplicates.** In a directed follow graph, $(v, u)$ in training predicts $(u, v)$ in test almost perfectly; follow-backs are real but they are not what the follow-recommendation surface is for (the notification system already handles them). Exclude reverse edges of targets, or report them separately. Same for unfollow-refollow duplicates.
5. **Negatives.** AUC against uniformly random pairs is near 1 for any model that knows distance; recompute Recall@K among all non-neighbours or against 2-hop hard negatives, and compare to Adamic-Adar under the same protocol. If the GNN barely beats AA, it learned the heuristic.
6. **Target mismatch.** Production optimises acceptance of shown suggestions; future edges include edges formed through other surfaces (search, contacts, real-world meetings), many of which the system could never influence. Evaluate on logged impressions with accept labels, and measure **incremental** candidates: what fraction of the GNN's top-50 is already produced by the existing FoF and contacts sources? If 80% overlap and the rest is low quality, flat online is expected.
7. **Serving parity.** Confirm the online embeddings came from the same graph snapshot cadence and sampler as offline; a stale weekly embedding against a daily offline graph silently degrades.

Usually items 1, 2 and 6 explain most of the gap. The lasting fix is a standard evaluation harness owned by the platform team so every graph model is measured the same way.

</details>

**Follow-ups:**

- After fixing leakage the GNN beats AA by 4% Recall@50 offline. Is that worth shipping? (Depends on incremental coverage, latency and cost, and which cohorts gain; run an online test focused on low-degree users.)
- How do you construct validation for hyperparameter tuning without leaking? (Nested temporal windows: train on graph up to $T - 2\Delta$, validate on $(T - 2\Delta, T - \Delta]$.)

**Red flags:**

- Blames the A/B test or "novelty effects" first.
- Never asks what graph was used to compute embeddings at evaluation.

#### Q25.14 — The GNN that helped the head and hurt the tail
`Level: Senior` · `Type: Debugging` · `Time: ~12 min`

**Ask:** You replace a two-tower item embedding with a two-layer GraphSAGE-style model over the user-item graph. Overall recall@100 improves 4 percent offline, but when you slice by item degree, items with fewer than 10 interactions lose 8 percent recall and new items are almost never retrieved. Online, creators complain their new uploads get no distribution. Diagnose and fix.

**Listen for:**

- Degree bias: low-degree nodes get few, noisy neighbours, and their representation leans on content features that the GNN may under-use.
- Training signal is dominated by high-degree nodes, since edges are the training examples.
- Normalisation choices affect how much each node's own features count versus neighbours.
- Fixes that are measurable per degree bucket, not just in aggregate.
- Cold-start nodes need an inductive path from content features alone.

<details markdown="1">
<summary>Model answer</summary>

**Why aggregate metrics hid it.** Recall@100 averaged over evaluation interactions weights items by how often they are interacted with, so the head dominates. A 4 percent average gain can coexist with tail regressions. Always report by degree bucket and for zero-degree items separately.

**Mechanisms, in order of likelihood.**

1. **Training signal imbalance.** Link-prediction training samples positive edges; an item with 100,000 edges appears 10,000 times more often than one with 10. The model optimises for the head. The two-tower baseline had the same issue, but its item tower used only content features, so tail items still got a reasonable embedding by generalisation.

2. **Neighbourhood quality.** A degree-3 item's aggregated neighbourhood is an average of three users, often noisy or bot-like. With mean aggregation, that noisy neighbour vector can dominate the item's own content features. In GraphSAGE the self and neighbour vectors are concatenated, which helps, but if training was dominated by the head, the weights learned to trust the neighbour half heavily, since for head items the neighbour signal is excellent.

3. **Symmetric degree normalisation.** In GCN-style or LightGCN-style propagation with $1/\sqrt{d_u d_i}$ weights, embedding norms correlate with degree. If retrieval uses inner product, high-degree items get larger norms and win the top-100 for everyone. This is a well-documented popularity amplification in LightGCN-family models.

4. **New items.** If the serving pipeline computes item embeddings in a nightly batch job, a new item has no embedding until the next run, or an embedding computed with zero neighbours that the model never saw in training.

**How to confirm.** Plot item embedding norm against log degree; a strong positive correlation confirms mechanism 3. Ablate neighbour aggregation for tail items (use self features only) and measure their recall: if it recovers, mechanism 2. Check what fraction of training edges touch the top 1 percent of items.

**Fixes.**

- **Re-weight training**: sample positive edges with probability proportional to $d_i^{-\gamma}$ for item degree $d_i$, with $\gamma$ around 0.5, or apply a logQ-style popularity correction to the softmax loss as in sampled-softmax two-tower training. See [./06_bi_encoders_and_contrastive_learning.md](./06_bi_encoders_and_contrastive_learning.md).
- **Degree-aware gating**: learn a gate $g(d_i)$ that mixes self features and neighbour aggregate, so low-degree nodes rely on content.
- **Neighbour dropout for head items during training**: randomly drop most of a head item's neighbours so the model learns to produce good embeddings from sparse neighbourhoods, mimicking the tail.
- **Normalise embeddings** (cosine retrieval) or explicitly control the norm, removing the degree-norm shortcut.
- **Cold-start path**: for zero-degree items, compute the embedding inductively from content features at upload time, and train with a fraction of items whose edges are masked so this path is actually learned. Then refresh embeddings incrementally as the first interactions arrive.
- **Exploration quota**: a small fresh-content candidate source guarantees impressions to new items, whatever the model does.

**Acceptance criteria.** Ship only when the tail bucket is at least neutral versus baseline and new-item recall is non-zero, even if the aggregate gain shrinks from 4 to 2 percent. The thing nobody tells you is that the creator-side ecosystem cost of tail regression shows up months later in supply, where no short A/B test will see it. See [./13_user_modeling_and_embeddings.md](./13_user_modeling_and_embeddings.md).

</details>

**Follow-ups:**

- How would you design an A/B test that measures the creator-side effect?
- Why might the degree-norm correlation be desirable in some products?
- What does neighbour sampling do to the variance of tail embeddings?

**Red flags:**

- Accepts the aggregate win.
- Proposes "more layers" as the fix.
- Does not separate zero-degree items from low-degree items.

#### Q25.15 — Why sampled-negative link-prediction metrics mislead
`Level: Senior` · `Type: Math` · `Time: ~12 min`

**Ask:** A team reports Hits@10 for a graph recommender by ranking each held-out positive against 100 randomly sampled negative items, from a catalogue of one million. Their new model wins by 3 points. Explain quantitatively what this metric actually measures, why model comparisons can flip under full ranking, and what you would do instead.

**Listen for:**

- The sampled rank of the positive is approximately $1 + \text{Binomial}(100, p)$ where $p$ is its fractional full-catalogue rank.
- Hits@10 over 100 sampled negatives is sensitive to ranks around the top 5 to 10 percent of the catalogue, not the top 10.
- Sampled metrics are not consistent with full metrics: the ordering of two models can reverse.
- Random negatives are too easy; hard or structurally close negatives matter for link prediction.
- Full evaluation is affordable with batched matrix multiplication or exact search on accelerators.

<details markdown="1">
<summary>Model answer</summary>

**Derivation.** Let the positive item have rank $r$ in the full catalogue of $N$ items under the model's scores. Sample $m$ negatives uniformly. Each negative outranks the positive with probability $p = (r-1)/(N-1)$, independently (ignoring sampling without replacement, a negligible effect here). The positive's sampled rank is

$$
R_s = 1 + \text{Bin}(m, p), \qquad \Pr[\text{hit@}k] = \Pr[\text{Bin}(m,p) \le k-1] .
$$

With $m=100$, $k=10$, $N=10^6$:

- Full rank 1,000 ($p=0.001$): hit probability essentially 1.
- Full rank 10,000 ($p=0.01$): about 0.9999999.
- Full rank 50,000 ($p=0.05$): about 0.97.
- Full rank 100,000 ($p=0.1$): about 0.45.
- Full rank 150,000 ($p=0.15$): about 0.06.

So sampled Hits@10 is essentially a smoothed indicator of "is the positive in the top roughly 10 percent of the catalogue". A model that puts the positive at rank 5 and one that puts it at rank 5,000 get identical credit, while serving only ever shows the top tens of items. This is the core result of Krichene and Rendle (2020, "On Sampled Metrics for Item Recommendation").

**Why rankings flip.** Model A might be excellent at the very top but have a long tail of badly ranked positives at full rank 200,000; model B might be mediocre at the top but rarely terrible. Sampled Hits@10 rewards B for avoiding disasters at ranks it barely distinguishes, while full Recall@10 rewards A. Both "wins" are real but measure different things, and only one matches the product.

**Random negatives are also too easy for graphs.** In link prediction, random node pairs are usually far apart in the graph; a model that learns "nodes two hops apart are likely linked" crushes random negatives without learning anything about which of many nearby candidates is right. Li et al. (2023, "Evaluating Graph Neural Networks for Link Prediction: Current Pitfalls and New Benchmarking") showed that harder, per-positive negatives built from structural heuristics change benchmark conclusions substantially.

**What to do instead.**

1. **Full ranking.** For $N = 10^6$ items, $d = 64$, and $10^5$ evaluation queries, scoring all pairs is $10^5 \times 10^6 \times 64 \times 2 \approx 1.3 \times 10^{13}$ FLOPs, seconds to minutes on one modern accelerator in batched matrix multiplies with a running top-$k$. There is rarely an excuse for sampling.
2. **Match the serving path.** If production retrieves with an ANN index, evaluate through the same index so recall loss from the ANN is included. See [./07_ann_search_and_vector_indexing.md](./07_ann_search_and_vector_indexing.md).
3. **Report by slice.** Degree and freshness buckets, as in the head-versus-tail issue.
4. **If you must sample**, use hard negatives (same category, two-hop neighbours, popular items) and treat the metric as a diagnostic, not a launch criterion; corrected estimators exist but add assumptions.
5. **Check temporal splits** so the held-out edges are genuinely in the future, a separate leakage issue covered elsewhere in this chapter.

</details>

**Follow-ups:**

- How would you use sampled metrics to estimate full Recall@10, and what assumption does that require?
- Why is MRR over sampled negatives even more distorted than Hits@10?
- How large must $m$ be for sampled Hits@10 to track the top 1,000 of the catalogue?

**Red flags:**

- "Sampled metrics are an unbiased estimate of full metrics."
- Believes full evaluation over a million items is computationally infeasible.
- Ignores that random negatives are structurally easy in graphs.

### Staff

#### Q25.16 — PinSage-style item embeddings end to end
`Level: Staff` · `Type: Design` · `Time: ~20 min`

**Ask:** You own related-item retrieval for a marketplace with 800 million listings, 30% of which get fewer than five interactions in their lifetime. Design a graph-based item embedding system from graph construction to serving, including training objective, negatives, inference and how you would know it beats the current content-only two-tower.

**Listen for:**

- Item-item graph construction with debiasing and pruning, plus content features as node inputs
- Importance-based neighbourhoods via random walks; inductive aggregator
- Positive pairs from engagement, curriculum hard negatives, in-batch plus random negatives
- Layer-wise batch inference; ANN; inductive embedding for new listings
- Evaluation sliced by item degree and incremental coverage versus current system

<details markdown="1">
<summary>Model answer</summary>

**Graph.** Nodes: listings; also include collections (wishlists, carts, sessions) as a bipartite layer, which is cheaper to store than the projected item-item graph. Edge weights: dwell- or purchase-weighted, time-decayed (half-life 90 days), with per-user caps on contributions and removal of bot traffic. Prune collections with high topical entropy and cap item degree.

**Node features.** Image and text embeddings from a pretrained multimodal encoder, category, price bucket, seller features. This is essential: 30% of listings are nearly edgeless, and features carry them.

**Neighbourhoods.** For each item, run short walks with restart on the bipartite graph and take the top 50 items by visit count as its neighbourhood with normalised visit counts as importance weights. This gives multi-hop reach in one layer and filters noisy edges; it also makes neighbourhoods deterministic enough for consistent training and inference.

**Model.** Two layers of GraphSAGE with importance-weighted mean pooling, concatenation of self and neighbour, and L2 normalisation of the output. For edgeless items, the neighbourhood is empty and the model falls back to the self branch, so train with neighbour dropout to make this regime well-calibrated.

**Objective.** Positive pairs $(q, p)$: items engaged consecutively in a session, or co-purchased. Sampled softmax with in-batch negatives (with logQ correction for popularity, see [Bi-encoders and contrastive learning](./06_bi_encoders_and_contrastive_learning.md)) plus a shared pool of random negatives; add hard negatives from PPR ranks around 2,000 to 5,000 for the query, introduced by curriculum after the first epochs. Watch for false negatives among hard negatives (near-duplicate listings): deduplicate by content hash.

**Inference.** Nightly layer-wise MapReduce over all items: layer 1 for all, then layer 2, each a join of neighbourhood lists with features; publish versioned embeddings and rebuild the ANN index atomically. For listings created during the day, compute embeddings online from content features and any neighbours available, using the stored layer-1 outputs of those neighbours.

**Evaluation.** Offline on a temporal split: Recall@K of next engaged item given current item, sliced by query-item and target-item degree bucket (0 to 5, 5 to 50, 50 plus). The thesis is that the graph helps the sparse cohorts via warm neighbours, so the slicing is the evaluation. Also measure incremental coverage over the current two-tower's candidates and diversity. Online: A/B test as an added candidate source first (lower risk), then as replacement or as a teacher distilled into the content tower.

**Cost guardrails.** Track pipeline hours, ANN memory, and the staleness of embeddings at serving time as SLOs.

</details>

**Follow-ups:**

- The model mostly helps head items. Why, and what do you change? (Neighbourhoods for tail items are noisy or empty; add content-similarity edges, upweight tail positives, check feature quality.)
- How do you prevent seasonal items from staying linked to stale neighbours? (Time decay, recency-bounded walks, refresh cadence.)

**Red flags:**

- Transductive ID-only model for a catalogue with heavy cold start.
- No degree-sliced evaluation.

#### Q25.17 — A heterogeneous graph for sponsored search
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** For sponsored search, we have queries, ads, advertisers, keywords and landing-page entities, with edges for clicks, conversions, bids-on and owns. How would you model this heterogeneous graph to improve query-to-ad retrieval for tail queries, and what are the pitfalls?

**Listen for:**

- Distinct node and edge types with type-specific transforms (R-GCN with basis sharing or HGT)
- Metapaths that matter: query-ad-query, query-keyword-ad, ad-advertiser-ad
- Per-edge-type sampling so sparse conversion edges are not drowned by clicks
- Tail queries attach via lexical or semantic edges to the graph
- Pitfalls: position bias in click edges, advertiser-driven bid edges reflecting intent of advertisers not users, leakage, policy

<details markdown="1">
<summary>Model answer</summary>

**Schema.** Node types: query, ad, keyword, advertiser, entity. Edge types: query-clicks-ad (weighted by position-debiased CTR), query-converts-ad, advertiser-bids-on-keyword, advertiser-owns-ad, ad-mentions-entity, query-mentions-entity, and query-similar-query from a text encoder. The last two connect tail queries, which have no clicks, to the graph through entities and semantic neighbours.

**Model.** A two-layer heterogeneous GNN with type-specific input projections (queries and ads have text features, advertisers have account features) and relation-specific message transforms. R-GCN with basis decomposition is the simple, robust start; HGT adds type-aware attention if mixtures of edge types vary by node. Output: a query embedding and an ad embedding in a shared space trained on click and conversion pairs with sampled softmax, used for ANN retrieval alongside the existing semantic retriever.

**Useful metapaths** as sanity checks and features: query-ad-query (queries with shared clicked ads are near-synonymous), query-keyword-advertiser-ad (bid relationships expand ad coverage for queries matching a keyword), ad-advertiser-ad (sibling ads from the same advertiser, useful for new ads).

**Sampling.** Sample neighbours per edge type with separate fan-outs; clicks outnumber conversions by 100 to 1, so uniform sampling would never see conversions.

**Pitfalls.**

- Click edges carry position and presentation bias: edges reflect what the current system showed. Debias weights and add exploration data where possible.
- Bid edges express advertiser intent, not user relevance; an advertiser bidding on "cheap flights" for a hotel ad is common. Use them for coverage, but train relevance on user feedback and pass candidates through a relevance model ([Computational advertising](./15_computational_advertising.md)).
- Hub advertisers with millions of ads dominate aggregation; cap degree.
- Leakage: features such as ad CTR computed over the evaluation window.
- Freshness: new ads appear every minute; the inductive path via advertiser, keyword and text features must work without click edges.

Evaluation: offline recall and revenue-weighted recall on tail queries with a temporal split; online, the new source's share of auctions won, CTR, conversion rate and advertiser value on tail traffic.

</details>

**Follow-ups:**

- Why not collapse everything into one homogeneous graph with edge-type features? (Feasible with edge features in messages; type-specific projections are more parameter-efficient when node feature spaces differ.)
- How would you know HGT is worth its cost over R-GCN? (Ablate on the slices where type mixtures differ; measure training cost per point of recall.)

**Red flags:**

- Treats bid edges as relevance labels.
- No plan for tail queries that have no edges.

#### Q25.18 — Temporal graph signals within minutes
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** On a creator platform, a creator's new post goes viral and we want their followers' and lookalike audiences' feeds to reflect it within five minutes. The current system uses nightly GNN embeddings. Would you adopt a TGN-style continuous-time model? Describe the alternatives and what you would build.

**Listen for:**

- Understanding of TGN memory, message function, embedding module and temporal neighbour sampling
- No-future-information rule and batch staleness
- Cheaper alternatives: streaming features, time-decayed edges, online one-hop aggregation over fresh item embeddings
- Serving cost: per-event memory updates for millions of nodes
- Decision framed by which part of the system must be fresh

<details markdown="1">
<summary>Model answer</summary>

**TGN mechanics.** Each node has a memory vector $s_i(t)$. When event $(i, j, t, e)$ occurs, both endpoints compute messages $m_i = \mathrm{msg}(s_i, s_j, \Phi(t - t_i^{\text{last}}), e)$, aggregate messages per node within a batch, and update $s_i \leftarrow \mathrm{GRU}(s_i, \bar m_i)$. Embeddings at query time attend over the node's most recent temporal neighbours using their memories and time encodings. Training processes events chronologically; within a batch, events are predicted before their memory updates are applied, so information never comes from the future, at the cost of within-batch staleness that grows with batch size.

**Why it is attractive here.** The creator's node memory updates with every engagement, and via messages so do engaging users; lookalike users who never interacted with the creator are affected only through the embedding module's neighbour attention, which requires that their neighbours' memories changed.

**Why I probably would not start there.** Serving TGN means a stateful service updating memory for every event (billions per day), consistent with the training-time update order, plus online temporal attention at request time. It is a new class of infrastructure with tricky failure modes (replay after outage, memory drift, ordering), and the gain over simpler approaches is often unclear at production scale.

**What I would build first.**

1. **Streaming item and creator features**: engagement velocity over the last 5, 30 and 60 minutes, computed by the stream processor, consumed by the ranker. This catches virality directly.
2. **Real-time candidate injection**: a "fresh from followed creators" source and a trending source; Pixie-style walks from the user's latest engagements over a graph that includes fresh edges via a small in-memory delta graph merged with the nightly snapshot.
3. **Inductive online user tower**: one-hop aggregation over the user's recent engagements using nightly item embeddings plus fresh features, so user representations update per request.
4. **Lookalike propagation** via the nightly embedding: users near the creator's audience centroid get the post as a candidate once it crosses a velocity threshold.

If, after this, offline replay shows a gap that only multi-hop temporal propagation explains (for example, the same virality reaching second-degree audiences hours earlier with a TGN), I would pilot a TGN on a subgraph (creators and their top audiences) with memory kept in a key-value store and updated by the stream processor.

</details>

**Follow-ups:**

- How do you evaluate a temporal model offline fairly? (Chronological replay, predict each event using only prior events, compare against the same replay for the streaming-feature baseline.)
- What breaks when the event stream has a one-hour outage? (Memory misses events; replay in order on recovery or accept drift; snapshot memories periodically.)

**Red flags:**

- Shuffles events across time in training.
- Assumes the nightly batch GNN can deliver minute-level freshness by running more often.

#### Q25.19 — Entity linking and a KG for query understanding
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** Our e-commerce search treats queries as bags of words. Product wants entity cards and better handling of queries like "running shoes like the ones the marathon world record holder wears under 100 euros". Design the entity layer: KG construction, query entity linking, and how entities feed retrieval and ranking.

**Listen for:**

- KG built from catalogue structured data, brand and attribute taxonomies, licensed public KG for head entities
- Entity linking pipeline: mention detection, candidate generation with alias priors, contextual disambiguation
- Query parsing into structured constraints: brand, category, attributes, price
- Entity features in retrieval and ranking; entity cards gated by confidence
- Curation, freshness, evaluation and fallback when linking is wrong

<details markdown="1">
<summary>Model answer</summary>

**KG.** Entities: products (or product groups), brands, categories, attributes (material, size system), people (athletes as endorsers), events. Sources: catalogue structured fields, seller-provided attributes normalised to a taxonomy, an LLM-based attribute extractor over titles and descriptions (human-verified for top entities), and a licensed public KG (Wikidata) for people and brands. Relations: brand-of, category-of, endorsed-by, worn-by, compatible-with. Each fact carries provenance and confidence, and conflicting facts are resolved with source priority.

**Query entity linking.**

1. Mention detection: a token tagger over queries (BIO tags for brand, product, person, attribute, price).
2. Candidate generation: alias table with prior $P(e \mid m)$ from historical query-click data (queries containing the mention and the entity of clicked products), plus fuzzy matching for misspellings and a dense retriever over entity descriptions.
3. Disambiguation: a small cross-encoder scoring (query, candidate entity) using context and entity type compatibility; NIL option for unlinkable mentions.

For the example, "the marathon world record holder" links to the athlete entity (a relation lookup over the KG); "like the ones ... wears" is a relation intent resolved through the worn-by or endorsed-by relation to the relevant shoe models; "running shoes" to category; "under 100 euros" to a price constraint.

**Use in retrieval and ranking.** The parser produces a structured query: category = running shoes, price < 100, boosted entities = shoe models linked to the athlete and similar models. Retrieval runs lexical plus dense retrieval with entity-based filters and an entity-expansion branch. The ranker gets features: entity match between query entities and product entities, attribute satisfaction, entity linking confidence. If the endorsed model costs more than 100 euros, relax to similar models (item-item similarity on the KG plus embeddings) and tell the user why.

**Entity cards.** Shown only when linking confidence exceeds a high threshold and the entity is a known head entity; a wrong card is more damaging than no card.

**Evaluation and operations.** Entity linking precision and recall on a labelled query set stratified by head, torso and tail; end-to-end search relevance (NDCG on human labels) and online conversion. Freshness: new products link via extraction at ingestion; KG facts are refreshed and audited, with a feedback loop from search failures (zero-result queries with linked entities point to missing facts).

</details>

**Follow-ups:**

- When would you use an LLM to do the whole parse instead? (Tail and complex queries, cached by query; latency and cost force a small model or cache for head traffic.)
- How do you prevent the KG from becoming a stale bottleneck? (Ownership, provenance, automated freshness checks, and ranking that degrades gracefully when facts are missing.)

**Red flags:**

- Treats the KG as a one-time build.
- Shows entity cards without confidence gating.

#### Q25.20 — Graph-based detection of coordinated ad fraud
`Level: Staff` · `Type: Design` · `Time: ~20 min`

**Ask:** An ads platform suspects coordinated click fraud: rings of devices and accounts clicking on a set of publisher sites to inflate payouts. Per-event classifiers catch individual bots but miss rings whose members each look normal. Design a graph-based detection system, including how you handle adversarial adaptation and how you decide what to refund.

**Listen for:**

- A heterogeneous graph: devices, accounts, IPs, publishers, advertisers, with edges from shared attributes and click events over time windows.
- Dense-subgraph or co-click signals: groups of nodes with far more shared neighbours than chance.
- Combining unsupervised structure scores with a supervised model on sparse, delayed labels.
- Precision requirements differ by action: refund, throttle, ban.
- Adversaries adapt; features must be costly to fake.

<details markdown="1">
<summary>Model answer</summary>

**Why a graph.** Fraud rings share resources because resources are expensive: devices, residential proxies, accounts, payment instruments. Any single click looks normal; the anomaly is in the joint structure, such as 500 devices that each click the same 30 low-traffic publishers within the same hours. That signal is invisible per event and obvious in a bipartite device-publisher graph.

**Graph construction.**

- Nodes: device fingerprints, user accounts, IP blocks (for example /24), publishers, advertisers, apps.
- Edges: device clicked on publisher (weighted by count, in time windows such as hourly and daily), device logged into account, device used IP block, publisher owned by payee account.
- Build per window, because rings are bursty; a 24-hour graph at large platform scale may have billions of click edges, so pre-aggregate to device-publisher-hour counts.

**Detection layers.**

1. **Dense-subgraph mining.** Find bipartite blocks where a set of devices and a set of publishers have edge density far above what independent behaviour predicts. Algorithms in this family (for example, peeling methods that iteratively remove the lowest-degree node and track the densest remaining subgraph, with degree-based weighting so popular publishers do not trivially form dense blocks) scale linearly in edges. Their output is candidate rings with a suspiciousness score.

2. **Lockstep and synchrony features.** For each publisher, the fraction of clicks from devices whose click-time sequences are highly correlated with many other devices. Real users are asynchronous; scripts are not, even with jitter.

3. **Supervised GNN.** A heterogeneous GNN (relation-specific message passing, see the R-GCN and HGT material in this chapter) over device and publisher nodes, trained on labels from past confirmed fraud, advertiser chargebacks, and manual investigations. Labels are sparse, delayed by weeks, and biased toward what earlier systems caught, so treat the unsupervised layer as the discovery engine and the GNN as generalisation to similar rings.

4. **Label propagation for triage.** Seed with confirmed fraudulent devices and propagate suspiciousness through shared IPs and accounts with decaying weight, so investigators see the neighbourhood of every confirmed case.

**Action ladder.** Precision requirements depend on the action:

- Refunding advertisers for suspicious clicks is low-regret: wrong refunds cost the platform money but no one is harmed. A moderately precise score is acceptable.
- Withholding a publisher's payout needs higher precision and an appeal path.
- Banning accounts needs human review for anything not near-certain.

Measure precision per action with audited samples, not model scores.

**Adversarial adaptation.** Rings respond within weeks: more devices, sparser clicking, residential proxies. Defences:

- Prefer features that are expensive to fake: device attestation, account age, payment history, conversion follow-through (fraud clicks rarely convert, and advertiser conversion data is outside the fraudster's control).
- Keep part of the detection logic out of the feedback loop: delay enforcement, or enforce silently via refunds so the ring cannot learn which signal fired.
- Track the dense-subgraph score distribution over time; a sudden drop in detected rings with no drop in invalid-traffic proxies means adaptation, not victory.

**Serving.** Most of this is batch: hourly graph builds, ring scoring, and refund decisions before billing closes. A lightweight online score (device's ring membership from the last batch) feeds the real-time click filter.

**Evaluation.** Offline: recall on held-out confirmed rings and precision on audited samples. Online: advertiser-reported invalid clicks, conversion rate of filtered traffic versus unfiltered (filtered clicks should convert far less), and the publisher payout distribution. See [./15_computational_advertising.md](./15_computational_advertising.md) and [./33_responsible_ai_fairness_and_llm_security.md](./33_responsible_ai_fairness_and_llm_security.md).

</details>

**Follow-ups:**

- How do you avoid flagging legitimate shared-IP populations such as university campuses or mobile carrier NAT?
- What would make you trust the GNN enough to act without human review?
- How would you size the graph build and keep it inside the billing window?

**Red flags:**

- A per-event classifier with "graph features" bolted on and no ring-level reasoning.
- One threshold for every enforcement action.
- No adversarial thinking.

#### Q25.21 — Keeping graph embeddings stable across retrains
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** Your weekly-retrained graph embeddings for 200 million items are consumed by eight downstream models and a cached ANN index. Each retrain is better offline, but consumers see a quality dip for days after every refresh, and a few complain that their "similar items" carousel changes completely week to week. Design a fix. Include how you would align two embedding spaces.

**Listen for:**

- Embeddings are identifiable only up to rotation (and more); a retrain can produce an equally good but rotated space.
- Consumers trained on the old space break when features silently change meaning.
- Orthogonal Procrustes as a post-hoc alignment, with its closed-form SVD solution.
- Training-time stabilisation: warm start, anchor regularisation.
- Separate metrics for quality and stability, such as top-$k$ neighbour overlap.

<details markdown="1">
<summary>Model answer</summary>

**Root cause.** Most embedding objectives depend only on inner products or distances, which are invariant to any orthogonal transform $Q$: if $E$ is optimal, so is $EQ$. Random initialisation, data order and new edges mean each retrain lands on a different, often rotated, solution. Downstream models that consumed the old coordinates as features now get a rotated input their weights were not trained for; quality dips until each consumer retrains. The neighbour churn in the carousel is a separate phenomenon: genuine changes in local structure, amplified by noise for low-degree items.

**Post-hoc alignment: orthogonal Procrustes.** Given old embeddings $X$ and new embeddings $Y$ for a shared anchor set of $n$ items (rows), find the rotation mapping new to old:

$$
W^\star = \arg\min_{W^\top W = I} \lVert Y W - X \rVert_F^2 .
$$

Expanding, $\lVert YW - X\rVert_F^2 = \lVert Y\rVert_F^2 + \lVert X\rVert_F^2 - 2\,\mathrm{tr}(W^\top Y^\top X)$, so we maximise $\mathrm{tr}(W^\top M)$ with $M = Y^\top X$. Take the SVD $M = U\Sigma V^\top$. Then $\mathrm{tr}(W^\top U \Sigma V^\top) = \mathrm{tr}(\Sigma\, V^\top W^\top U)$, and $V^\top W^\top U$ is orthogonal, so its diagonal entries are at most 1; the maximum is attained when it equals $I$, giving

$$
W^\star = U V^\top .
$$

```python
import numpy as np

def procrustes_align(new_anchor, old_anchor):
    m = new_anchor.T @ old_anchor          # d x d
    u, _, vt = np.linalg.svd(m)
    return u @ vt                          # apply as new_all @ W

# usage: aligned = new_all @ procrustes_align(new_all[anchor_idx], old_all[anchor_idx])
```

Because $W$ is orthogonal, the aligned space has identical inner products among new items, so retrieval quality is unchanged, while coordinates stay close to the old ones for consumers. Choose anchors as stable, high-degree items whose neighbourhoods barely changed; fit on a sample of a few hundred thousand, since $d \times d$ SVD is trivial. Report the residual $\lVert YW-X\rVert_F / \lVert X\rVert_F$ per refresh: a large residual means the space genuinely changed and consumers must retrain rather than rely on alignment.

**Training-time stabilisation.**

- **Warm start** from last week's embeddings for existing items. Cheap and usually removes most rotation.
- **Anchor regularisation**: add $\lambda \sum_i \lVert e_i^{\text{new}} - e_i^{\text{old}} \rVert^2$ over existing items. Tune $\lambda$ against a quality budget; too large freezes the model and blocks real improvements.
- **Ensembling across refreshes** for the carousel: smooth neighbour lists with an exponential moving average of scores, or require a candidate to beat the incumbent by a margin before replacing it, which cuts churn without freezing the embeddings.

**Contract with consumers.**

- Small changes (low Procrustes residual): ship aligned embeddings under the same feature version.
- Large changes (new architecture, new dimension): ship a new versioned feature, dual-serve, and let consumers migrate on their schedule.
- Rebuild the ANN index atomically with the embedding refresh; mixing old index vectors with new query vectors is a classic silent bug.

**Metrics.** Quality (recall, downstream online metrics) and stability (mean top-20 neighbour Jaccard between refreshes, by degree bucket; consumer AUC on the day after refresh versus a week later). Set an explicit stability target, for example neighbour overlap above 0.6 for items whose interaction counts changed less than 10 percent. See [./13_user_modeling_and_embeddings.md](./13_user_modeling_and_embeddings.md) and [./22_production_ml_systems.md](./22_production_ml_systems.md).

</details>

**Follow-ups:**

- Why would you not allow scaling or a general linear map in the alignment, and when would you?
- How do you choose $\lambda$ for anchor regularisation?
- What happens to items whose neighbourhoods genuinely should change, such as a trending item?

**Red flags:**

- "Just fix the random seed."
- Unaware that embeddings are only defined up to rotation.
- Proposes freezing embeddings entirely.

### Principal

#### Q25.22 — Should we build a graph learning platform?
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Three teams (feed, ads, PYMK) each asked for graph infrastructure this year. The recsys stack is a mature two-tower plus ranker setup. As the Principal for ranking, how do you decide whether to build a shared graph learning platform, what it contains, and how you sequence the investment over two years?

**Listen for:**

- Starts from where graph signal is measurably missing, per team, not from technology
- Staged path: graph features, graph candidate sources, then GNN embeddings
- Platform scope: graph store and snapshots, sampling, feature store integration, batch inference, evaluation harness
- Build versus buy versus open source; cost model and staffing
- Kill criteria and success metrics; organisational ownership

<details markdown="1">
<summary>Model answer</summary>

**Diagnose demand.** The three asks have different shapes. PYMK is inherently relational: the graph is the product, and heuristics plus FoF already run somewhere, likely duplicated. Ads wants tail-query coverage, which could be met by graph features or semantic retrieval. Feed wants cold-start and social signal. I would ask each team for the evidence: which cohort is underserved (low-degree users, new items, tail queries), what the offline headroom is from a cheap graph proxy (for example, adding PPR or Adamic-Adar features to the ranker, or a co-engagement candidate source), and what the online value of that cohort is.

**Sequence.**

- *Quarter 1 to 2: common graph data layer.* One versioned graph snapshot service: daily (and hourly delta) snapshots of user-item, item-item, social and query-click graphs, with temporal correctness (as-of-$T$ snapshots for training), privacy filters and lineage. Graph features (degrees, co-engagement counts, AA, PPR top-k) computed as batch features into the existing feature store. This is valuable regardless of GNNs and kills the duplication.
- *Quarter 2 to 3: graph candidate generation.* A Pixie-style in-memory walk service and item-item co-engagement retrieval, evaluated by incremental coverage and online lift. Most teams get the first large win here.
- *Quarter 3 to 6: GNN embeddings where justified.* Distributed sampling and training (adopt an open-source framework such as PyG or DGL with our feature store as the backend rather than writing our own), layer-wise batch inference, versioned publication to ANN. A shared evaluation harness enforcing temporal splits and degree slicing.

**Build versus buy.** Graph databases are rarely the right tool for ML workloads (they optimise transactional traversals, not bulk sampling); the core is batch compute (Spark), an in-memory graph service for walks, and an ML framework. Build the thin integration layer; do not build a graph database.

**Cost and staffing.** Roughly a team of five to eight for the platform; compute dominated by nightly inference and sampling IO. Define cost per point of metric for each consumer.

**Success and kill criteria.** By the end of phase 2, at least two teams ship graph features or sources with significant online lift; if the GNN phase does not beat the graph-feature baseline plus two-tower by a pre-agreed margin on the target cohorts after two serious attempts, stop at features and candidate sources. Ownership: platform team owns data, sampling and harness; product teams own models and objectives.

**Risks.** Privacy (social edges in features must respect visibility settings), feedback loops (graph sources amplify popularity; monitor coverage), and staleness contracts between snapshot and serving.

</details>

**Follow-ups:**

- A team insists their GNN needs online k-hop sampling at 20 ms p99. (Challenge the need; offer batch embeddings plus online one-hop; fund online sampling only with a demonstrated offline-online gap.)
- How do you prevent the platform from becoming shelfware? (Ship features into existing models in phase 1; measure adoption; co-develop with the first consumer.)

**Red flags:**

- Leads with "we need a graph database".
- No kill criteria or measurement of incremental value over the two-tower.

#### Q25.23 — GraphRAG, curated KG, or neither
`Level: Principal` · `Type: Strategy` · `Time: ~15 min`

**Ask:** Leadership saw a GraphRAG demo and wants it for our internal support assistant and for shopping question answering over the catalogue. Lay out the options, what each costs, how you would decide, and what you would commit to for the next year.

**Listen for:**

- Distinguishes global sensemaking from local multi-hop and from factual lookup
- GraphRAG indexing cost, extraction error compounding, update difficulty
- Curated catalogue KG as a tool versus LLM-extracted graph
- Evaluation on a representative question set before building
- Different answers for the two use cases

<details markdown="1">
<summary>Model answer</summary>

**Classify the questions.** Collect a few hundred real questions per use case and label them: single-fact lookup, local multi-hop (entity A related to B related to C), comparative or aggregate over structured data, and global sensemaking ("what are the common reasons for refund complaints this month?").

**Shopping QA over the catalogue.** Questions are mostly attribute lookups and comparisons over structured data ("is this jacket waterproof", "which of these laptops has more RAM"). The catalogue already is a structured KG. The right pattern is KG-as-tool: the LLM produces a structured query against the product and attribute store, retrieves exact facts, and supplements with review and description chunks via hybrid retrieval. Precision matters (wrong attributes create returns and legal risk), so LLM-extracted graphs are inferior to curated data here. Investment goes into attribute completeness and freshness (price, stock), not GraphRAG.

**Internal support assistant.** Corpus: tickets, runbooks, incident reports. Local questions ("how do I fix error X on service Y") are well served by hybrid retrieval plus reranking. Global questions ("what themes recur in last quarter's incidents") are where GraphRAG-style community summaries genuinely help. Cost: LLM extraction over the whole corpus, typically many times the tokens of the corpus itself, plus re-summarising communities as documents arrive. Corpus size and update rate determine whether that is affordable; for a slow-moving corpus of tens of thousands of documents, it often is.

**Decision process.** Build a baseline (hybrid retrieval, reranker, query decomposition) in weeks; prototype a lightweight graph index on a corpus sample; compare on the labelled question set using answer correctness and groundedness judged by humans plus an LLM judge calibrated against humans; measure cost per query and indexing cost. Commit to GraphRAG only for the question classes where it wins by a clear margin.

**One-year commitment.** Shopping: KG-as-tool with attribute-completion investment and a freshness SLO. Support: hybrid RAG baseline in production, plus a scoped GraphRAG index for periodic global analyses (a weekly themes report) rather than interactive queries, revisited after measuring usage. Make the entity layer shared: entity linking built for search serves both.

</details>

**Follow-ups:**

- The extraction LLM merges two different products with similar names. How do you detect and contain this? (Merge audits by sampling, provenance on every node, conservative merge thresholds, use catalogue IDs as anchors.)
- How would you make GraphRAG updates incremental? (Insert new entities and edges, recompute communities locally, re-summarise only affected communities on a schedule.)

**Red flags:**

- Same answer for both use cases.
- No evaluation set or cost estimate before committing.

#### Q25.24 — Post-mortem: the graph candidate source that hurt the ecosystem
`Level: Principal` · `Type: Strategy` · `Time: ~15 min`

**Ask:** Six months after launching a GNN-based candidate source in the home feed, engagement is up 1.5% but creator-side metrics show new creators' share of impressions has fallen 20% and content diversity is down. You are asked to lead the post-mortem and set the policy for graph-based sources going forward. What happened and what do you change?

**Listen for:**

- Mechanism: graph propagation and engagement-trained objectives amplify degree; cold nodes lose
- Feedback loop: graph built from engagement with its own recommendations
- Measurement failure: launch metrics were user-side short-term only
- Remedies at model, system and policy levels
- Org changes: ecosystem metrics in launch criteria, holdouts, ownership

<details markdown="1">
<summary>Model answer</summary>

**Mechanism.** Message passing concentrates on high-degree nodes: popular items appear in many neighbourhoods, receive gradient from many positives, and get embeddings close to many users. New creators have few edges, so their items sit in sparse regions and are rarely retrieved. The graph is rebuilt from engagement that the graph source itself drove, so each refresh further entrenches established creators: a closed loop. Sampled softmax without popularity correction or with hard negatives drawn by PPR (which favour popular items) worsens it.

**Why it shipped.** Launch criteria measured user engagement over two weeks. Creator-side effects (fewer new creators breaking out, reduced posting by creators who get no early audience) materialise over months and are partly invisible in a user-randomised A/B test, because treatment and control share the same creator pool (interference; see [Causal inference beyond A/B tests](./30_causal_inference_beyond_ab_tests.md)).

**Remedies.**

- *Model:* logQ or popularity correction in training; degree-aware normalisation; content features for cold items so they embed near relevant users without edges; evaluation sliced by item age and creator tenure.
- *System:* reserve candidate quota for new creators through a content-based or exploration source; diversity constraints in blending; exclude graph-source-driven edges from graph construction or weight them down (or use exploration traffic to build an unbiased slice of the graph).
- *Measurement:* long-term holdout (a few percent of users without the graph source) to track ecosystem metrics; creator-side metrics (new creator impression share, creators reaching first 100 followers, posting retention) as launch guardrails; creator-side or cluster-randomised experiments where feasible.

**Policy going forward.** Every candidate source declares its expected effect on the ecosystem and is evaluated against guardrails before full launch; graph sources must report coverage and degree distribution of their outputs; feedback loops are documented with a mitigation. Ownership: an ecosystem health owner with veto on launches that breach guardrails.

**Post-mortem framing.** Blameless: the model did what it was asked. The failure was the objective and the launch criteria, which the organisation, not the modelling team, owns.

</details>

**Follow-ups:**

- Leadership asks whether to roll back and lose 1.5% engagement. (Propose a mitigated version and test it against both; quantify the long-term value of creator supply with the holdout.)
- How would you estimate the long-term cost of reduced creator supply? (Creator retention models, surrogate metrics, historical relationships between new-creator share and content supply.)

**Red flags:**

- Treats it as a pure modelling bug fixable by a hyperparameter.
- No change to launch criteria or measurement.

#### Q25.25 — Should we keep funding the curated product knowledge graph?
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Your e-commerce company has spent five years building a curated product knowledge graph: about 50 million products, a taxonomy of 20,000 categories, typed attributes, and compatibility edges ("fits", "replacement for"). It costs a 25-person team plus annotation vendors. An executive argues that LLMs can now extract attributes and answer compatibility questions on the fly, so the graph should be wound down. Make a multi-year recommendation.

**Listen for:**

- Decomposing the KG into its uses and asking which an LLM replaces, which it augments, and which it cannot.
- Cost comparison including LLM inference at catalogue and query scale, not just headcount.
- Determinism, auditability, and latency needs for filters, facets, compliance and ads targeting.
- LLMs as the KG's construction engine rather than its replacement.
- A staged plan with measurable triggers.

<details markdown="1">
<summary>Model answer</summary>

The question is framed as KG versus LLM; the Principal reframes it as "which jobs does the graph do, and what is the cheapest reliable way to do each in three years?"

**1. Inventory the jobs.** A typical product KG serves:

- **Structured filters and facets** in search (size, brand, voltage). Must be exact, fast, and consistent across millions of products.
- **Query understanding**: mapping "usb c charger for pixel" to category and attribute constraints. See [./16_search_query_understanding_and_relevance.md](./16_search_query_understanding_and_relevance.md).
- **Compatibility and substitutes**: "fits model X", which drives returns rate.
- **Ranking and recommendation features**: category and attribute embeddings, especially for cold-start items.
- **Ads targeting and compliance**: restricted categories, age-gated products, regulatory attributes. Needs audit trails.
- **Grounding for the shopping assistant**: facts an LLM should not invent.

**2. Where LLMs genuinely win.** Extraction from titles, descriptions and images is now far cheaper and better than rules or vendor annotation for long-tail attributes. LLMs also handle open-ended queries that no taxonomy anticipated.

**3. Where on-the-fly LLM answers lose.**

- **Cost and latency at query time.** If search serves 50,000 queries per second and every query needs attribute reasoning over hundreds of candidates, on-the-fly inference is orders of magnitude more expensive than a lookup; facets require attributes for every product in the result set, not just the top few.
- **Consistency.** A filter that includes a product today and excludes it tomorrow because of sampling variance is a correctness bug. Precomputed, versioned attributes are deterministic.
- **Auditability.** Compliance and ads targeting require answering "why was this product classified as restricted on this date". A stored fact with provenance answers that; a regenerated answer does not.
- **Compatibility** is high-stakes and long-tail; the cost of an LLM hallucination is a return and a lost customer.

**4. The recommendation: change how the graph is built, not whether it exists.**

- **Year 1:** Replace vendor annotation with LLM extraction at ingestion time, with confidence scores; humans review low-confidence and high-stakes attributes (compatibility, compliance). Precompute once per product change: 50 million products at a few thousand tokens each is a bounded batch cost, re-run only on change. Target: attribute coverage up, annotation spend down by half.
- **Year 2:** Let the taxonomy evolve semi-automatically: LLMs propose new categories and attributes from query logs that fail to map; curators approve. Shrink the curation team toward ontology design, quality measurement, and high-stakes review.
- **Year 3:** The graph becomes the grounding layer for the assistant and the feature source for ranking, with LLMs used at query time only where the long tail of queries justifies it.

**5. Measures and triggers.** Track attribute precision on audited samples by category, facet usage and filter-driven conversion, compatibility-related return rates, and per-query cost. Pre-agree triggers: if LLM query-time reasoning matches facet precision above 99 percent at a cost within some multiple of lookup, revisit; until then, the graph stays.

**6. Org.** Expect the team size to shrink from 25 toward perhaps 12 to 15 over two years, with different skills: fewer annotators and taxonomists, more ML engineers and evaluators. Say this to the executive directly; it is the honest version of their cost goal and avoids discarding the asset.

The thing nobody tells you is that the most valuable part of a mature KG is not the facts, it is the identifiers: stable product and entity IDs that every other system joins on. Removing the graph means rebuilding those joins somewhere else. See [./19_llms_for_search_and_recommendation.md](./19_llms_for_search_and_recommendation.md).

</details>

**Follow-ups:**

- How would you measure attribute precision across 20,000 categories without auditing all of them?
- What would change your recommendation toward winding the graph down?
- How do you keep morale on a team you are telling will shrink?

**Red flags:**

- Defends the graph on sunk cost.
- Accepts the LLM-only plan without pricing query-time inference.
- Ignores compliance and determinism requirements.

#### Q25.26 — Graph signals under tightening privacy and regulation
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Your recommendation and ads systems rely heavily on graph signals: a social graph, cross-product co-engagement, and device-account linkages. Legal warns that over the next two years you should expect stricter consent requirements, limits on combining data across products, and data-subject deletion requests that must propagate within days. Lay out a multi-year technical strategy that preserves as much value as possible.

**Listen for:**

- Inventory of graph signals by legal basis and value, not a blanket response.
- Graph embeddings and GNN outputs can encode deleted or non-consented edges; deletion must reach derived artefacts.
- Architectural levers: per-purpose graphs, consent-aware edge filtering at build time, retraining cadence as a deletion SLA.
- Privacy-preserving techniques with honest limits: aggregation thresholds, differential privacy, on-device computation.
- Measuring the value at risk so leadership can make trade-offs.

<details markdown="1">
<summary>Model answer</summary>

**1. Inventory and value.** Classify every graph and derived artefact by source (first-party in-product interactions, cross-product joins, device linkage, imported contacts), legal basis, and measured value. Value comes from ablations: retrain the main ranking models without each signal family and measure offline and online loss. A typical finding is that a few signals carry most of the value and a long tail of cross-product joins adds little. This turns "regulation will hurt us" into a ranked list with numbers, and the long tail can be dropped pre-emptively at low cost.

**2. Deletion reaches derived artefacts.** When a user deletes their account or withdraws consent, their edges must leave the raw graph and also stop influencing embeddings, neighbour lists, and models. A node embedding computed by a GNN aggregates neighbours; a co-engagement neighbour list was computed partly from that user's behaviour. Practical approach:

- Treat the **retraining and rebuild cadence as the deletion SLA**. If embeddings and co-engagement graphs are rebuilt from consent-filtered sources every 7 days, a deleted user's influence is gone within 7 days. Any artefact rebuilt less often needs a faster path or must be removed.
- Delete the user's own node embedding immediately.
- Exact machine unlearning for large models remains an active research area; do not promise it. Bounded rebuild cadence is the defensible engineering answer today.

**3. Purpose-bound graphs.** Instead of one global graph, build separate graphs per purpose and product, each constructed from sources that are lawful for that purpose, with consent filtering applied at build time from a central consent service. This costs storage and compute but makes compliance auditable: "the ads graph is built only from these sources, filtered by these consent flags". Lineage from every model feature back to graph sources is a prerequisite, not a nice-to-have.

**4. Privacy-preserving computation, with honest limits.**

- **Aggregation thresholds**: publish item-item co-engagement edges only when supported by at least $k$ distinct users. Cheap, removes edges attributable to single individuals, and usually costs little quality because rare pairs were noisy anyway.
- **Differential privacy**: adding calibrated noise to co-occurrence counts gives formal guarantees per user, but the user-level sensitivity of a co-occurrence matrix is large for heavy users, so you must cap per-user contributions, which ties back to heavy-user capping. DP on GNN training is possible but typically costs noticeable utility; pilot on one graph and measure.
- **On-device signals**: some personal graph features (recent contacts, local co-engagement) can be computed and used on-device, sending only model updates or nothing. Federated approaches carry engineering and quality costs; reserve for the highest-sensitivity signals.

**5. Invest in signals that do not need the sensitive graph.** Content understanding and in-session sequence models reduce dependence on cross-product graphs. Recent sequence-based recommenders and strong content embeddings recover a meaningful share of graph value, especially for cold start. See [./27_self_supervised_and_representation_learning.md](./27_self_supervised_and_representation_learning.md).

**6. Roadmap.**

- Quarter 1 to 2: inventory, ablations, lineage, deletion SLA defined and met by rebuild cadence; drop low-value cross-product joins.
- Year 1: purpose-bound graph builds with consent filtering; aggregation thresholds everywhere.
- Year 2: DP pilots on co-engagement graphs, on-device features for the most sensitive signals, and a "regulatory scenario" model that estimates revenue at risk under each plausible rule.

**7. Leadership framing.** Present value at risk per scenario and the cost of preparing now versus scrambling later. The thing nobody tells you is that compliance work done early is mostly data engineering that also improves reproducibility and debugging; done late, it is an emergency that freezes the roadmap. See [./33_responsible_ai_fairness_and_llm_security.md](./33_responsible_ai_fairness_and_llm_security.md).

</details>

**Follow-ups:**

- How would you verify that a deleted user's influence is gone from a neighbour list?
- What is the per-user sensitivity of a co-occurrence count, and how does capping change it?
- Which graph signal would you defend hardest with legal, and how?

**Red flags:**

- Treats deletion as only removing raw rows.
- Promises exact unlearning for production GNNs.
- Proposes differential privacy everywhere without discussing utility cost or per-user caps.

## Case study / design exercise

**Prompt (read aloud).** You run recommendations for a professional networking product with 400 million members, 1.5 billion connections, 60 million companies, groups and schools as entities, and a feed with 20 million new posts a day. Two goals for the next year: (1) increase accepted connection invitations from People You May Know by 10%, especially for members with fewer than 30 connections; (2) improve feed relevance for new members in their first two weeks. Design the graph-based components, how they integrate with the existing two-tower retrieval and ranking stack, and how you will evaluate them.

**Constraints and numbers.**

- PYMK page latency budget: 150 ms p99 for the full candidate generation plus ranking.
- Feed retrieval budget: 40 ms p99; existing two-tower retrieves 1,000 candidates.
- New members: 1 million per day, median 3 connections after day one.
- Privacy: connections can be hidden; contact-book import requires consent; blocked members must never be suggested.
- Compute: one nightly batch window of 6 hours on a shared cluster.

**Expected phases (30 to 45 minutes).**

1. Clarify objectives and metrics (5 min): accepted invites per member, invitation acceptance rate, connections for low-degree cohort; feed engagement and retention for new members; guardrails for spammy invitations and over-notification.
2. Graph inventory and data (5 min): connection graph, member-entity graph (company, school, group), engagement graph (member-post, member-creator), temporal snapshots.
3. PYMK design (10 to 15 min): candidate sources, ranker, cold members, privacy filters.
4. Feed cold start design (5 to 10 min): how graph signal reaches a new member's user tower.
5. Evaluation and rollout (5 to 10 min): leakage-free offline protocol, online experiment design, interference.

**Rubric.**

| Area | Meets bar (Staff) | Exceeds bar (Principal) |
|---|---|---|
| Problem framing | Targets accepted invites, slices by degree | Considers two-sided value: recipient experience, invitation spam, network health |
| Candidate generation | FoF with Adamic-Adar plus embedding ANN plus entity co-membership | Quantifies FoF cost with caps and incremental updates; explains why pairwise features beat node embeddings for ranking |
| Cold start | Uses entity edges (school, company) and onboarding signals | Designs inductive embeddings from member-entity graph and measures the value per day of tenure |
| Evaluation | Temporal split, removes reciprocal leakage, impression-level labels | Addresses interference in network experiments with cluster randomisation; long-term holdout |
| Production judgement | Batch embeddings plus online ranker within latency | Sequences investments and defines kill criteria; privacy and abuse handled as first-class requirements |

<details markdown="1">
<summary>Reference solution sketch</summary>

**Metrics.** Primary: accepted invitations per weekly active member, sliced by degree bucket (0 to 30, 30 to 300, 300 plus). Secondary: acceptance rate (protects recipients from spam), downstream engagement between new connections (a connection that never interacts is low value). Guardrails: invitations per member per week, "I don't know this person" reports, block rate.

**Graphs.** Connection graph (undirected), member-entity bipartite graph (worked at, studied at, member of group, with time ranges), engagement graph (member-post, member-member interactions), all as daily snapshots with as-of timestamps.

**PYMK candidate generation (offline, nightly, with hourly deltas).**

- *FoF with Adamic-Adar*: for each member, two-hop paths through intermediates capped at the 200 strongest ties; skip intermediates with degree above 10,000 (they contribute little AA weight). Compute as a distributed join; incremental updates when edges are created. Store top 500 per member.
- *Entity co-membership*: members sharing a company with overlapping tenure, a school with overlapping years, or a small group. Overlapping time windows matter: two people at the same 100,000-person company ten years apart are weak candidates; a team of 30 at the same time is strong.
- *Embedding ANN*: a GraphSAGE model over the heterogeneous member-entity-connection graph (R-GCN-style relation transforms), trained on connection formation with temporal splits, served via ANN. Primary value: members with few connections, whose embeddings come from entity edges and profile features (inductive).
- *Contacts*: consented address-book matches.

**Ranking (online, 150 ms).** Merge about 2,000 candidates, apply privacy and block filters first, then a ranker (gradient-boosted trees or a DNN) with pairwise features: CN, AA, shared entities with tenure overlap, embedding similarity, recency of mutual connections, the candidate's invitation acceptance propensity and inbound invitation load (protects popular members from floods). Label: invitation sent and accepted from impressions, so the ranker learns what members act on. Calibrated probability of acceptance times a value of the connection.

**Cold members.** Day-zero members have entities from the profile (company, school) and maybe contacts. The member-entity graph gives immediate candidates; the inductive GNN gives embeddings. As the first connections arrive, FoF becomes available; update the member's candidates in near real time by computing FoF for that member on demand (cheap for a single member with few connections).

**Feed cold start.** New member user tower input: profile entities, onboarding follows, first connections. Use graph-derived features: the average embedding of the member's connections' long-term user embeddings (a one-hop aggregation computed online), entity embeddings for company and industry, and posts engaged by FoF in the last day as an extra candidate source. As engagement accumulates, the sequence model takes over.

**Evaluation.** Offline: temporal split (snapshot at $T$, targets are accepted invitations from impressions in the following two weeks), reverse edges excluded, features frozen at $T$, Recall@K and acceptance-weighted NDCG by degree bucket. Online: network interference is severe (treating member A changes invitations received by control member B), so use graph cluster randomisation (partition the graph into clusters, randomise clusters) for the main readout, with standard member randomisation as a sensitivity check. Long-term holdout for network-level effects such as graph densification and inequality of connection growth.

**Sequencing and kill criteria.** Ship entity co-membership with tenure overlap and AA features first (likely most of the cold-member win). Ship the GNN source only if it adds incremental accepted invites in the low-degree cohort beyond those sources.

</details>

## Rapid-fire round

1. Why is matrix factorisation a one-hop graph model?
2. What does Adamic-Adar add over common neighbours?
3. In node2vec, which parameter setting favours homophily?
4. What is the renormalisation trick in GCN?
5. Name two things LightGCN removes from NGCF.
6. Over-smoothing or over-squashing: which one is about information failing to arrive?
7. Fan-outs (20, 10, 5) for a 3-layer GraphSAGE: maximum nodes touched per seed?
8. Why is AUC with random negatives a poor link-prediction metric?
9. What relation pattern can DistMult not model?
10. What is filtered MRR?
11. What does R-GCN's basis decomposition solve?
12. What does TGN's memory module do?
13. Why is PinSage inference done layer by layer?
14. When is GraphRAG worth its indexing cost?
15. What is the cheapest first step to test whether graph signal helps your ranker?

<details markdown="1">
<summary>Answers</summary>

1. It learns embeddings so that observed user-item edges score high; each user's embedding is shaped only by items they directly engaged, and vice versa.
2. It weights each shared neighbour by $1/\log$ of its degree, so shared hubs count little and shared low-degree neighbours count a lot.
3. Low $q$ (outward, DFS-like exploration) captures community membership, i.e. homophily.
4. Adding self-loops and normalising by the degrees of $A + I$, giving $\tilde D^{-1/2}\tilde A \tilde D^{-1/2}$ with eigenvalues in $(-1, 1]$, which keeps deep stacks numerically stable.
5. Per-layer weight matrices and nonlinear activations (also the self-connection term).
6. Over-squashing.
7. $1 + 20 + 200 + 1{,}000 = 1{,}221$ before deduplication.
8. Random pairs are almost always far apart, so any model that encodes distance or degree gets AUC near 1; it says nothing about ranking among plausible candidates.
9. Antisymmetry (and therefore inversion); its score is symmetric in head and tail.
10. Mean reciprocal rank of the true entity after removing other known true triples from the candidate list, so the model is not penalised for ranking another correct answer above it.
11. Parameter explosion and overfitting with many relations: relation matrices are linear combinations of a few shared bases.
12. Keeps a per-node state vector updated by a GRU from messages whenever the node participates in an event, summarising its interaction history in continuous time.
13. To compute each node's representation at each layer once, instead of recomputing overlapping computation trees for every node.
14. For global sensemaking questions over a fairly stable corpus, where no single chunk answers the question; less so for lookups or local questions.
15. Add graph features (co-engagement counts, PPR or Adamic-Adar scores, walk-based embeddings) to the existing ranker and measure lift by degree slice.

</details>

## Preparation notes for candidates

- **Derive, do not recite.** Be able to go from spectral filters to the GCN layer on a whiteboard, write the LightGCN matrix form, and explain over-smoothing as eigenvector convergence. Interviewers at Staff level probe the "why" of each normalisation.
- **Carry numbers.** Fan-out products, bytes per feature row, FoF path counts and CSR memory estimates come up in almost every graph design round. Practise them until they take seconds.
- **Own one production story end to end.** PinSage plus Pixie is the canonical one: neighbourhoods by random walks, curriculum hard negatives, MapReduce inference, single-machine walk serving. Know why each choice was made.
- **Treat evaluation leakage as a reflex.** For any link-prediction result, ask what graph computed the embeddings and at what timestamp. Practise building a temporal split with PyG's link-split utilities on a public dataset and see how much random splits inflate metrics.
- **Have an opinion on when not to use a GNN.** Most interview loops include a variant of "would a graph help here?" The best answers stage graph features, graph candidate sources and GNN embeddings, with measurement at each step (connect to [Recommender systems end to end](./14_recommender_systems_end_to_end.md) and [Production ML systems](./22_production_ml_systems.md)).
- **Know KGs at the plumbing level.** Entity linking, alias priors and confidence-gated entity cards come up more in search loops than TransE does. Still, be able to prove what TransE cannot model.
- **Build something small.** Implement LightGCN on a public interaction dataset, compare against tuned MF, and slice by user degree. Then run node2vec on the same item graph as a candidate source. The intuition this gives is worth more than reading five more papers.

## Further reading

- Perozzi et al., 2014, *DeepWalk: Online Learning of Social Representations*: walks plus skip-gram, the starting point of node embeddings.
- Grover and Leskovec, 2016, *node2vec: Scalable Feature Learning for Networks*: biased second-order walks; homophily versus structural equivalence.
- Qiu et al., 2018, *Network Embedding as Matrix Factorization*: the NetMF result unifying walk-based embeddings with factorisation.
- Kipf and Welling, 2017, *Semi-Supervised Classification with Graph Convolutional Networks*: the GCN layer and renormalisation trick.
- Hamilton et al., 2017, *Inductive Representation Learning on Large Graphs*: GraphSAGE, sampling and inductive embeddings.
- Velickovic et al., 2018, *Graph Attention Networks*; Brody et al., 2022, *How Attentive are Graph Attention Networks?*: attention over neighbours and the static attention limitation.
- Xu et al., 2019, *How Powerful are Graph Neural Networks?*: GIN and the Weisfeiler-Lehman expressiveness bound.
- Ying et al., 2018, *Graph Convolutional Neural Networks for Web-Scale Recommender Systems*: PinSage, the reference for GNNs at billions of nodes.
- Eksombatchai et al., 2018, *Pixie: A System for Recommending 3+ Billion Items to 200+ Million Users in Real-Time*: random walks as a serving algorithm.
- He et al., 2020, *LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation*: the ablation every recsys GNN discussion returns to.
- Rendle et al., 2022, *Revisiting the Performance of iALS on Item Recommendation Benchmarks*: why baselines must be tuned before claiming graph gains.
- Klicpera et al., 2019, *Predict then Propagate: Graph Neural Networks meet Personalized PageRank*: APPNP, decoupling propagation from depth.
- Topping et al., 2022, *Understanding Over-squashing and Bottlenecks on Graphs via Curvature*: the formal account of over-squashing.
- Chiang et al., 2019, *Cluster-GCN*; Frasca et al., 2020, *SIGN: Scalable Inception Graph Neural Networks*: subgraph training and precomputed propagation for scale.
- Schlichtkrull et al., 2018, *Modeling Relational Data with Graph Convolutional Networks*; Hu et al., 2020, *Heterogeneous Graph Transformer*: the two standard heterogeneous GNNs.
- Rossi et al., 2020, *Temporal Graph Networks for Deep Learning on Dynamic Graphs*: memory-based continuous-time GNNs.
- Zhang and Chen, 2018, *Link Prediction Based on Graph Neural Networks*: SEAL, and why pairwise structure matters for link prediction.
- Li et al., 2023, *Evaluating Graph Neural Networks for Link Prediction: Current Pitfalls and New Benchmarking*: realistic negatives and evaluation for link prediction.
- Bordes et al., 2013, *Translating Embeddings for Modeling Multi-relational Data*; Sun et al., 2019, *RotatE: Knowledge Graph Embedding by Relational Rotation in Complex Space*: the KG embedding arc and relation patterns.
- Ruffinelli et al., 2020, *You CAN Teach an Old Dog New Tricks! On Training Knowledge Graph Embeddings*: tuning versus architecture in KG benchmarks.
- Wang et al., 2019, *KGAT: Knowledge Graph Attention Network for Recommendation*: collaborative knowledge graphs for recommendation.
- Wu et al., 2020, *Scalable Zero-shot Entity Linking with Dense Entity Retrieval*: BLINK, the bi-encoder plus cross-encoder entity linking recipe.
- Edge et al., 2024, *From Local to Global: A Graph RAG Approach to Query-Focused Summarization*: GraphRAG's community-summary indexing.
- Hamilton, 2020, *Graph Representation Learning* (book): the most compact rigorous treatment of the whole field.
