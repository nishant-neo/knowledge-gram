---
title: "C - Coding Exercises"
tags: [interviews, coding, pytorch, numpy, exercises]
---

# C. Coding exercises

[Contents](../README.md) | [Previous: Formula sheet](./b_formula_sheet.md) | [Next: Reading list](./d_reading_list.md)

> *The bug is never in the model. It is in the mask, the shift, or the log of zero.*

These are ML coding exercises, not algorithm puzzles. Each one is something a strong engineer on a retrieval, ranking or LLM team has written — or debugged — in production. They are sized for 30-45 minutes in a live interview, or 10-20 minutes if the interviewer supplies scaffolding. Formulas are in the [formula sheet](./b_formula_sheet.md); the theory behind each exercise lives in the chapters, for example [Bi-encoders and contrastive learning](../chapters/06_bi_encoders_and_contrastive_learning.md), [ANN search and vector indexing](../chapters/07_ann_search_and_vector_indexing.md), [Learning to rank](../chapters/10_learning_to_rank.md), [CTR prediction](../chapters/11_ctr_prediction.md) and [Transformers and LLM internals](../chapters/17_transformers_and_llm_internals.md).

Every reference solution ends with a quick self-check. The self-check is part of the answer: candidates who test their own code unprompted are showing the habit we are hiring for.

For the general fundamentals that appear in almost every ML coding loop, such as a two-layer network with a hand-written backward pass, optimisers, normalisation layers, an autograd engine and a correct training loop, start with [Chapter 38: ML coding from scratch](../chapters/38_ml_coding_from_scratch.md). The exercises below build on those habits for retrieval, ranking and LLM work.

## How interviewers should use this appendix

- **Pick one exercise matched to the team's domain** and one follow-up that escalates (numerical stability, vectorisation, or a production twist).
- **Let the candidate choose NumPy or PyTorch** unless the exercise depends on autograd.
- **Do not grade syntax.** Grade the mechanism, the edge cases and the testing strategy. An interviewer who fails a candidate for forgetting `keepdim=True` is measuring the wrong thing.
- **Escalate along the rubric below** rather than adding new problems.

## Interviewer rubric

| Dimension | Below bar | Meets bar (Staff) | Exceeds bar (Principal) |
|---|---|---|---|
| Correctness | Wrong formula or off-by-one in core logic | Correct core, handles main edge cases (empty, ties, padding) | Identifies subtle definitional choices (tie handling, gain form, renormalisation) and states them |
| Numerical stability | Takes log of probabilities, exp of large logits | Uses log-softmax, logsigmoid, clamps, stable sigmoid | Explains *where* instability bites in production (fp16, extreme CTRs, long sequences) and mitigates |
| Vectorisation | Python loops over the batch dimension | Batched tensor ops, correct broadcasting and masking | Reasons about memory (B x N x D blowups), chunking, complexity and device placement |
| Testing | No test, or "it runs" | Brute-force reference comparison, small hand-checked case | Property tests (invariances, monotonicity), randomised comparison, gradient checks |
| Communication | Silent coding | Narrates plan, assumptions and complexity | Proactively connects code to production failure modes and metrics |

Levelling guidance: a Staff hire should meet the bar on all five dimensions on at least one exercise; a Principal hire should exceed it on correctness and testing and be able to say which of these bugs they have personally seen in production and what it cost.

## Exercise index

1. InfoNCE with in-batch negatives and logQ correction
2. NDCG@k and MRR
3. AUC via ranks and GAUC
4. BM25 scorer
5. Brute-force top-k MIPS in batches and recall@k
6. k-means and product quantisation with ADC search
7. Tiny HNSW-style greedy graph search
8. RankNet and LambdaRank losses
9. Factorization machine layer in O(kn)
10. DCN-v2 cross network
11. DIN attention unit
12. ESMM loss
13. Multi-head attention with causal mask and KV cache
14. Rotary position embeddings
15. Beam search constrained by a prefix trie of semantic IDs
16. Thompson sampling for a Bernoulli bandit
17. Isotonic and Platt calibration
18. Negative-downsampling recalibration
19. DPO loss
20. Reservoir sampling and streaming deduplication

## C.1 — InfoNCE with in-batch negatives and logQ correction

**Prompt.** Implement the training loss for a two-tower retriever. You receive query embeddings `q` and item embeddings `d` of shape `[B, D]`, where row `i` of `d` is the positive for row `i` of `q`. Use all other in-batch items as negatives, apply a temperature, and correct for the popularity bias of in-batch sampling using each item's log sampling probability. Handle the case where the same item appears twice in a batch.

**Constraints.** PyTorch; fully vectorised; `B` up to 8192; `item_ids` and `log_q` provided per row.

**What to evaluate.**

- Correct logits matrix and labels (diagonal).
- logQ subtracted from logits of *columns* (items), after temperature scaling.
- Duplicate items masked as negatives (accidental false negatives).
- Normalisation choice stated (cosine vs raw dot product) and temperature role explained.

<details markdown="1">
<summary>Reference solution</summary>

```python
import torch
import torch.nn.functional as F


def infonce_logq(q, d, log_q=None, item_ids=None, tau=0.05, normalize=True):
    """q, d: [B, D]; d[i] is the positive for q[i].
    log_q: [B] log sampling probability of item d[j] under in-batch sampling.
    item_ids: [B] ids, used to mask duplicate positives appearing as negatives."""
    if normalize:
        q = F.normalize(q, dim=-1)
        d = F.normalize(d, dim=-1)
    logits = (q @ d.T) / tau                       # [B, B]
    if log_q is not None:
        logits = logits - log_q[None, :]           # correct every column
    if item_ids is not None:
        same = item_ids[:, None] == item_ids[None, :]
        eye = torch.eye(len(item_ids), dtype=torch.bool, device=q.device)
        logits = logits.masked_fill(same & ~eye, float("-inf"))
    labels = torch.arange(q.size(0), device=q.device)
    return F.cross_entropy(logits, labels)


# quick self-check against an explicit loop
torch.manual_seed(0)
B, D = 6, 8
q, d = torch.randn(B, D), torch.randn(B, D)
ids = torch.tensor([0, 1, 2, 1, 3, 4])
log_q = torch.log(torch.tensor([0.1, 0.3, 0.1, 0.3, 0.05, 0.15]))
loss = infonce_logq(q, d, log_q, ids, tau=0.1)

qn, dn = F.normalize(q, dim=-1), F.normalize(d, dim=-1)
ref = 0.0
for i in range(B):
    cols = [j for j in range(B) if j == i or ids[j] != ids[i]]
    z = torch.stack([qn[i] @ dn[j] / 0.1 - log_q[j] for j in cols])
    ref += -(z[cols.index(i)] - torch.logsumexp(z, 0))
assert torch.allclose(loss, ref / B, atol=1e-5)
```

Notes. Popular items appear as in-batch negatives in proportion to their frequency, so the uncorrected loss over-penalises them and the retriever under-retrieves head items; subtracting $\log Q(j)$ is the sampled-softmax correction. `log_q` is typically estimated with a streaming frequency estimator (count-min sketch or hashed step-gap estimates). Masking duplicates matters most for head items in large batches. Production follow-ups: mixed negatives (in-batch plus uniformly sampled corpus negatives, which need their own $\log Q$), cross-device gathering of negatives, and learnable temperature with clamping.

</details>

## C.2 — NDCG@k and MRR

**Prompt.** Implement NDCG@k (exponential gain) and MRR for a batch of queries. Inputs: `scores` and `rels` of shape `[Q, n]` (graded relevance, 0 means irrelevant). Queries with no relevant documents must not crash the computation.

**Constraints.** NumPy, vectorised across queries; deterministic tie handling.

**What to evaluate.**

- Correct discount $1/\log_2(i+1)$ with 1-based positions.
- IDCG from the *ideal ordering of the labels*, truncated at k.
- Zero-IDCG handling and an explicit policy (score 0 or exclude).
- Tie handling stated; stable sort.

<details markdown="1">
<summary>Reference solution</summary>

```python
import numpy as np


def ndcg_at_k(scores, rels, k):
    scores, rels = np.asarray(scores, float), np.asarray(rels, float)
    k = min(k, scores.shape[1])
    order = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = (2.0 ** np.take_along_axis(rels, order, axis=1) - 1.0) @ disc
    ideal = -np.sort(-rels, axis=1)[:, :k]
    idcg = (2.0 ** ideal - 1.0) @ disc
    return np.where(idcg > 0, dcg / np.maximum(idcg, 1e-12), 0.0)


def mrr(scores, rels):
    scores, rels = np.asarray(scores, float), np.asarray(rels, float)
    order = np.argsort(-scores, axis=1, kind="stable")
    hit = np.take_along_axis(rels, order, axis=1) > 0
    first = hit.argmax(axis=1)                      # 0 if no hit; fix below
    rr = np.where(hit.any(axis=1), 1.0 / (first + 1), 0.0)
    return rr.mean()


# quick self-check
s = np.array([[0.9, 0.8, 0.1], [0.2, 0.3, 0.1], [0.5, 0.4, 0.3]])
r = np.array([[0, 2, 1], [0, 0, 0], [1, 0, 0]])
dcg0 = (2**0 - 1) / 1 + (2**2 - 1) / np.log2(3) + (2**1 - 1) / 2
idcg0 = 3 / 1 + 1 / np.log2(3)
out = ndcg_at_k(s, r, 3)
assert np.isclose(out[0], dcg0 / idcg0) and out[1] == 0 and out[2] == 1
assert np.isclose(mrr(s, r), (1 / 2 + 0 + 1) / 3)
```

Notes. Some libraries use linear gain $rel_i$; results differ for graded labels, so always state the convention. Ties between scores make metrics non-deterministic across frameworks; some evaluation tools average over tie permutations. Excluding zero-relevance queries from the mean versus scoring them 0 changes headline numbers — a frequent source of "offline gain" that is really a denominator change.

</details>

## C.3 — AUC via ranks and GAUC

**Prompt.** Implement ROC AUC in $O(n\log n)$ using the Mann-Whitney rank formulation with correct tie handling, then implement GAUC (per-user AUC weighted by impressions), skipping users with only one class.

**Constraints.** NumPy only (no `sklearn`, no `scipy`). Must agree with a brute-force pairwise definition where ties count one half.

**What to evaluate.**

- Average ranks for ties.
- Formula $(\sum R_+ - n_+(n_+ + 1)/2)/(n_+ n_-)$.
- Grouping without an $O(U\cdot n)$ scan.
- Weighting choice explained (impressions vs clicks) and degenerate users excluded.

<details markdown="1">
<summary>Reference solution</summary>

```python
import numpy as np


def rank_average(x):
    """1-based ranks with ties replaced by their average rank."""
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    _, first, counts = np.unique(x[order], return_index=True, return_counts=True)
    ranks = np.empty(len(x))
    ranks[order] = np.repeat(first + (counts + 1) / 2.0, counts)
    return ranks


def auc(y, s):
    y = np.asarray(y).astype(bool)
    n_pos, n_neg = y.sum(), (~y).sum()
    if n_pos == 0 or n_neg == 0:
        return np.nan
    r = rank_average(s)
    return (r[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def gauc(user_ids, y, s, weight="impressions"):
    user_ids, y, s = map(np.asarray, (user_ids, y, s))
    order = np.argsort(user_ids, kind="stable")
    u, y, s = user_ids[order], y[order], s[order]
    _, starts, counts = np.unique(u, return_index=True, return_counts=True)
    num = den = 0.0
    for st, c in zip(starts, counts):
        a = auc(y[st:st + c], s[st:st + c])
        if np.isnan(a):
            continue
        w = c if weight == "impressions" else y[st:st + c].sum()
        num += w * a
        den += w
    return num / den if den > 0 else np.nan


# quick self-check against O(n^2) definition
rng = np.random.default_rng(0)
y = rng.integers(0, 2, 300)
s = np.round(rng.random(300), 1)          # many ties on purpose
pos, neg = s[y == 1], s[y == 0]
brute = ((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])).mean()
assert np.isclose(auc(y, s), brute)
users = rng.integers(0, 20, 300)
print("AUC", auc(y, s), "GAUC", gauc(users, y, s))
```

Notes. AUC is invariant to any monotone transform of scores, so it is blind to calibration — it can stay flat while an auction breaks. GAUC removes between-user variance that a personalised ranker cannot exploit (the model does not compete across users in a feed), which is why it often correlates better with online metrics than global AUC. In production, compute in a single pass over data sorted by (user, score) in a distributed job.

</details>

## C.4 — BM25 scorer

**Prompt.** Build an inverted index over a tokenised corpus and implement BM25 top-k retrieval for a query. Score only documents that contain at least one query term.

**Constraints.** Pure Python plus `heapq`; parameters `k1=1.2`, `b=0.75`; repeated query terms count multiple times.

**What to evaluate.**

- Postings lists with term frequencies; document lengths and average length.
- Correct BM25 saturation and length normalisation; the non-negative IDF variant.
- Term-at-a-time accumulation; heap-based top-k.
- Discussion of WAND/MaxScore for early termination.

<details markdown="1">
<summary>Reference solution</summary>

```python
import heapq
import math
from collections import Counter, defaultdict


class BM25:
    def __init__(self, docs, k1=1.2, b=0.75):
        self.k1, self.b = k1, b
        self.N = len(docs)
        self.doc_len = [len(d) for d in docs]
        self.avgdl = sum(self.doc_len) / max(self.N, 1)
        self.postings = defaultdict(list)            # term -> [(doc_id, tf)]
        for doc_id, doc in enumerate(docs):
            for term, tf in Counter(doc).items():
                self.postings[term].append((doc_id, tf))
        self.idf = {
            t: math.log(1 + (self.N - len(p) + 0.5) / (len(p) + 0.5))
            for t, p in self.postings.items()
        }

    def search(self, query, k=10):
        acc = defaultdict(float)
        for term, qtf in Counter(query).items():
            if term not in self.postings:
                continue
            idf = self.idf[term]
            for doc_id, tf in self.postings[term]:
                norm = self.k1 * (1 - self.b + self.b * self.doc_len[doc_id] / self.avgdl)
                acc[doc_id] += qtf * idf * tf * (self.k1 + 1) / (tf + norm)
        return heapq.nlargest(k, acc.items(), key=lambda kv: kv[1])


# quick self-check
docs = [
    "the cat sat on the mat".split(),
    "dogs and cats living together".split(),
    "the cat chased the other cat".split(),
    "a quick brown fox".split(),
]
bm = BM25(docs)
top = bm.search("cat mat".split(), k=3)
assert top[0][0] == 0                      # only doc with both terms
assert {d for d, _ in top} == {0, 2}       # 'cats' is a different token
```

Notes. The `log(1 + ...)` IDF avoids negative weights for terms in more than half the documents (the original Robertson-Sparck Jones form goes negative). Term frequency saturates at $k_1 + 1$, which is why BM25 resists keyword stuffing better than TF-IDF. Production systems use document-at-a-time traversal with WAND or block-max WAND for top-k with early termination, impact-ordered or quantised postings, and field weighting (BM25F). Tokenisation choices (stemming "cats" to "cat") typically matter more than tuning $k_1$ and $b$.

</details>

## C.5 — Brute-force top-k MIPS in batches and recall@k

**Prompt.** Given `queries [Q, D]` and a corpus `[N, D]` too large to materialise the full `Q x N` score matrix, compute exact top-k by inner product by streaming over corpus chunks. Then write `recall_at_k(approx_ids, exact_ids)` to evaluate an ANN index against your exact results.

**Constraints.** PyTorch; memory bounded by `Q x (chunk + k)`; works on GPU; `N` may not be divisible by the chunk size.

**What to evaluate.**

- Running top-k merge across chunks with correct global indices.
- Memory reasoning: `Q x N` floats at `Q=10^4`, `N=10^8` is 4 PB — impossible; chunking is mandatory.
- Recall definition: overlap of sets divided by k.
- Ties and `-inf` initialisation.

<details markdown="1">
<summary>Reference solution</summary>

```python
import torch


@torch.no_grad()
def topk_mips(queries, corpus, k, chunk=65536):
    Q = queries.size(0)
    best_s = torch.full((Q, k), float("-inf"), device=queries.device)
    best_i = torch.full((Q, k), -1, dtype=torch.long, device=queries.device)
    for start in range(0, corpus.size(0), chunk):
        block = corpus[start:start + chunk].to(queries.device, non_blocking=True)
        s = queries @ block.T                                   # [Q, chunk]
        cs, ci = s.topk(min(k, s.size(1)), dim=1)
        all_s = torch.cat([best_s, cs], dim=1)
        all_i = torch.cat([best_i, ci + start], dim=1)
        best_s, idx = all_s.topk(k, dim=1)
        best_i = all_i.gather(1, idx)
    return best_s, best_i


def recall_at_k(approx_ids, exact_ids):
    """Both [Q, k]. Fraction of exact top-k found by the approximate method."""
    hits = (approx_ids[:, :, None] == exact_ids[:, None, :]).any(dim=2)
    return hits.float().sum(dim=1).div(exact_ids.size(1)).mean().item()


# quick self-check
torch.manual_seed(0)
qs, xb = torch.randn(64, 32), torch.randn(10_001, 32)
s, i = topk_mips(qs, xb, k=10, chunk=1000)
ref_s, ref_i = (qs @ xb.T).topk(10, dim=1)
assert torch.allclose(s, ref_s) and recall_at_k(i, ref_i) == 1.0
```

Notes. For very large Q also chunk the queries. Use fp16/bf16 matmuls on GPU for throughput, but compute the final re-score in fp32 if ties near the boundary matter. When the corpus is sharded across machines, each shard returns its local top-k and a coordinator merges — exactly the same merge logic. Recall@k against exact top-k measures index fidelity, not relevance: report both.

</details>

## C.6 — k-means and product quantisation with ADC search

**Prompt.** Implement k-means, then a product quantiser: split `D` dimensions into `m` subspaces, learn 256 centroids per subspace, encode vectors to `uint8` codes, and search with asymmetric distance computation (ADC) using per-query lookup tables.

**Constraints.** NumPy; `D % m == 0`; vectorised assignment step; empty clusters handled.

**What to evaluate.**

- k-means assignment via $\lVert x\rVert^2 - 2x^\top c + \lVert c\rVert^2$ (no `[n, k, d]` tensor).
- Empty-cluster reseeding.
- Codebook shape `[m, 256, D/m]`, codes `[n, m]` as `uint8`.
- ADC: table `[m, 256]` per query, distance by gather and sum.
- Memory arithmetic and the difference between ADC and SDC.

<details markdown="1">
<summary>Reference solution</summary>

```python
import numpy as np


def kmeans(x, k, iters=25, seed=0):
    rng = np.random.default_rng(seed)
    c = x[rng.choice(len(x), k, replace=False)].astype(np.float64)
    x2 = (x ** 2).sum(1)[:, None]
    for _ in range(iters):
        d = x2 - 2 * x @ c.T + (c ** 2).sum(1)[None, :]
        a = d.argmin(1)
        sums = np.zeros_like(c)
        np.add.at(sums, a, x)
        counts = np.bincount(a, minlength=k)
        nonempty = counts > 0
        c[nonempty] = sums[nonempty] / counts[nonempty, None]
        empty = np.flatnonzero(~nonempty)
        if empty.size:                        # reseed from random points
            c[empty] = x[rng.choice(len(x), empty.size, replace=False)]
    return c


class ProductQuantizer:
    def __init__(self, m, ksub=256):
        assert ksub <= 256, "codes stored as uint8"
        self.m, self.ksub = m, ksub

    def fit(self, x, iters=25):
        n, d = x.shape
        assert d % self.m == 0
        self.dsub = d // self.m
        self.codebooks = np.stack([
            kmeans(self._sub(x, j), self.ksub, iters, seed=j) for j in range(self.m)
        ])                                                      # [m, ksub, dsub]
        return self

    def _sub(self, x, j):
        return x[:, j * self.dsub:(j + 1) * self.dsub]

    def encode(self, x):
        codes = np.empty((len(x), self.m), dtype=np.uint8)
        for j in range(self.m):
            sub, cb = self._sub(x, j), self.codebooks[j]
            d = (sub ** 2).sum(1)[:, None] - 2 * sub @ cb.T + (cb ** 2).sum(1)[None, :]
            codes[:, j] = d.argmin(1)
        return codes

    def decode(self, codes):
        return np.concatenate([self.codebooks[j][codes[:, j]] for j in range(self.m)], axis=1)

    def adc_search(self, q, codes, k):
        qs = q.reshape(self.m, 1, self.dsub)
        table = ((qs - self.codebooks) ** 2).sum(-1)            # [m, ksub]
        dist = table[np.arange(self.m)[None, :], codes].sum(1)  # [n]
        top = np.argpartition(dist, k)[:k]
        return top[np.argsort(dist[top])], dist


# quick self-check: ADC distance equals exact distance to the decoded vector
rng = np.random.default_rng(0)
xb = rng.standard_normal((5000, 32)).astype(np.float32)
pq = ProductQuantizer(m=8, ksub=64).fit(xb, iters=10)
codes = pq.encode(xb)
q = rng.standard_normal(32)
top, dist = pq.adc_search(q, codes, k=10)
assert np.allclose(dist, ((pq.decode(codes) - q) ** 2).sum(1))
exact = np.argsort(((xb - q) ** 2).sum(1))[:100]
print("recall of exact top-10 within PQ top-100:",
      len(set(np.argsort(dist)[:100]) & set(exact[:10])) / 10)
```

Notes. ADC keeps the query unquantised and costs $m$ table lookups per code; SDC quantises the query too and is less accurate. Memory: `m` bytes per vector versus `4D`, e.g., 16 bytes versus 512 for `D=128` — a 32x reduction. In practice PQ is combined with IVF (coarse quantiser, PQ on residuals) and followed by exact re-ranking of a shortlist; OPQ learns a rotation to balance variance across subspaces. Lookup tables in registers/SIMD ("fast scan" with 4-bit codes) are where real speedups come from.

</details>

## C.7 — Tiny HNSW-style greedy graph search

**Prompt.** Build a small hierarchical proximity graph — each node gets a random level with geometric distribution, and on every level nodes are linked to their `M` nearest neighbours at that level (brute force construction is fine). Implement HNSW search: greedy descent with beam width 1 through the upper levels, then a best-first beam search with width `ef` on level 0.

**Constraints.** NumPy plus `heapq`; construction may be $O(n^2)$; the search must be the real algorithm with two heaps and a visited set.

**What to evaluate.**

- Correct two-heap search: min-heap of candidates, bounded max-heap of results, and the stopping rule (closest candidate worse than the worst result).
- Visited set to avoid revisits.
- Understanding of `ef` as the recall/latency knob and `M` as the memory/recall knob.
- Bidirectional edges and why pruning heuristics matter.

<details markdown="1">
<summary>Reference solution</summary>

```python
import heapq
import numpy as np


def build_hierarchy(x, M=8, seed=0):
    rng = np.random.default_rng(seed)
    n = len(x)
    mL = 1.0 / np.log(M)
    levels = np.floor(-np.log(rng.random(n)) * mL).astype(int)
    graphs = []
    for lev in range(levels.max() + 1):
        nodes = np.flatnonzero(levels >= lev)
        sub = x[nodes]
        sq = (sub ** 2).sum(1)
        d = sq[:, None] - 2 * sub @ sub.T + sq[None, :]
        np.fill_diagonal(d, np.inf)
        deg = M * 2 if lev == 0 else M
        nn = np.argsort(d, axis=1)[:, :min(deg, len(nodes) - 1)]
        g = {int(nodes[i]): set(int(nodes[j]) for j in nn[i]) for i in range(len(nodes))}
        for u in list(g):                       # make edges bidirectional
            for v in g[u]:
                g[v].add(u)
        graphs.append(g)
    entry = int(np.flatnonzero(levels == levels.max())[0])
    return graphs, entry


def search_layer(x, graph, q, entry_points, ef):
    dist = lambda i: float(((x[i] - q) ** 2).sum())
    visited = set(entry_points)
    cand = [(dist(e), e) for e in entry_points]          # min-heap
    heapq.heapify(cand)
    res = [(-d, e) for d, e in cand]                      # max-heap via negation
    heapq.heapify(res)
    while cand:
        d, c = heapq.heappop(cand)
        if d > -res[0][0]:
            break                                         # nothing closer reachable
        for nb in graph[c]:
            if nb in visited:
                continue
            visited.add(nb)
            dn = dist(nb)
            if len(res) < ef or dn < -res[0][0]:
                heapq.heappush(cand, (dn, nb))
                heapq.heappush(res, (-dn, nb))
                if len(res) > ef:
                    heapq.heappop(res)
    return sorted((-nd, i) for nd, i in res)              # (distance, id) ascending


def hnsw_search(x, graphs, entry, q, k=10, ef=50):
    ep = [entry]
    for lev in range(len(graphs) - 1, 0, -1):
        ep = [search_layer(x, graphs[lev], q, ep, ef=1)[0][1]]
    return [i for _, i in search_layer(x, graphs[0], q, ep, ef=max(ef, k))[:k]]


# quick self-check
rng = np.random.default_rng(1)
xb = rng.standard_normal((2000, 16))
graphs, entry = build_hierarchy(xb, M=8)
recalls = []
for _ in range(20):
    q = rng.standard_normal(16)
    exact = set(np.argsort(((xb - q) ** 2).sum(1))[:10])
    recalls.append(len(exact & set(hnsw_search(xb, graphs, entry, q, k=10, ef=64))) / 10)
print("mean recall@10:", np.mean(recalls))
assert np.mean(recalls) > 0.8
```

Notes. Real HNSW builds incrementally: insert each node by searching from the top, connect to `M` neighbours chosen with a diversity heuristic (keep a neighbour only if it is closer to the new node than to any already-selected neighbour), and prune neighbours' lists back to `M_max`. The heuristic is what keeps the graph navigable on clustered data; plain kNN graphs fragment. Deletions, filtered search (post-filtering collapses recall when filters are selective) and memory (graph links often rival the vectors in size) are the production issues worth probing.

</details>

## C.8 — RankNet and LambdaRank losses

**Prompt.** For a padded batch of query lists (`scores`, `rels`, `mask`, each `[B, n]`), implement (a) the RankNet pairwise loss over all pairs with different labels and (b) a LambdaRank loss: the same pairwise logistic loss, with each pair weighted by $\lvert\Delta\mathrm{NDCG}\rvert$ of swapping the two documents in the current ranking, so that autograd produces the LambdaRank gradients.

**Constraints.** PyTorch; vectorised pairwise tensors `[B, n, n]`; padded positions excluded; the NDCG weight must not receive gradient.

**What to evaluate.**

- Pairwise difference via broadcasting; `softplus(-sigma * diff)` rather than `log(1 + exp(...))`.
- Pair mask: label order and padding.
- Current rank computed from scores (detached) and $\lvert\Delta\mathrm{NDCG}_{ij}\rvert = \lvert g_i - g_j\rvert\,\lvert D_i - D_j\rvert / \mathrm{IDCG}$.
- Normalisation choice (per pair, per query) and its effect on long lists.

<details markdown="1">
<summary>Reference solution</summary>

```python
import torch
import torch.nn.functional as F


def _pairs(scores, rels, mask):
    diff = scores[:, :, None] - scores[:, None, :]            # s_i - s_j
    pair = rels[:, :, None] > rels[:, None, :]                # i should rank above j
    pair &= mask[:, :, None] & mask[:, None, :]
    return diff, pair


def ranknet_loss(scores, rels, mask, sigma=1.0):
    diff, pair = _pairs(scores, rels, mask)
    loss = F.softplus(-sigma * diff)
    return (loss * pair).sum() / pair.sum().clamp(min=1)


def lambdarank_loss(scores, rels, mask, sigma=1.0, k=None):
    B, n = scores.shape
    diff, pair = _pairs(scores, rels, mask)
    with torch.no_grad():
        s = scores.masked_fill(~mask, float("-inf"))
        order = s.argsort(dim=1, descending=True)
        ranks = torch.empty_like(order)
        ranks.scatter_(1, order, torch.arange(n, device=scores.device).expand(B, n))
        gains = (2.0 ** rels.float() - 1.0) * mask
        disc = 1.0 / torch.log2(ranks.float() + 2.0)
        ideal_disc = 1.0 / torch.log2(torch.arange(n, device=scores.device).float() + 2.0)
        if k is not None:
            disc = disc * (ranks < k)
            ideal_disc = ideal_disc * (torch.arange(n, device=scores.device) < k)
        ideal = gains.sort(dim=1, descending=True).values
        idcg = (ideal * ideal_disc).sum(1).clamp(min=1e-12)
        delta = (gains[:, :, None] - gains[:, None, :]).abs() \
            * (disc[:, :, None] - disc[:, None, :]).abs() / idcg[:, None, None]
    loss = F.softplus(-sigma * diff) * delta
    return (loss * pair).sum() / B


# quick self-check: gradient of lambdarank loss equals the lambda formula
torch.manual_seed(0)
scores = torch.randn(1, 5, requires_grad=True)
rels = torch.tensor([[2, 0, 1, 0, 3]])
mask = torch.ones(1, 5, dtype=torch.bool)
lambdarank_loss(scores, rels, mask).backward()

s = scores.detach()[0]
ranks = s.argsort(descending=True).argsort()
g = 2.0 ** rels[0].float() - 1
D = 1 / torch.log2(ranks.float() + 2)
idcg = (g.sort(descending=True).values / torch.log2(torch.arange(5.0) + 2)).sum()
lam = torch.zeros(5)
for i in range(5):
    for j in range(5):
        if rels[0, i] > rels[0, j]:
            l_ij = -1.0 / (1 + torch.exp(s[i] - s[j])) * abs((g[i] - g[j]) * (D[i] - D[j])) / idcg
            lam[i] += l_ij
            lam[j] -= l_ij
assert torch.allclose(scores.grad[0], lam, atol=1e-6)
assert ranknet_loss(scores, rels, mask).item() > 0
```

Notes. The memory is $O(Bn^2)$; for lists above a few hundred documents, sample pairs or truncate to top candidates. With a cutoff `k`, pairs where both documents sit below k get zero weight, which can starve learning at depth — LambdaLoss-style weightings or a small floor are common fixes. In gradient-boosted trees (LambdaMART) the same lambdas are used as pseudo-gradients with second-order terms $\sigma^2\lvert\Delta\rvert\rho(1-\rho)$.

</details>

## C.9 — Factorization machine layer in O(kn)

**Prompt.** Implement a factorization machine over sparse categorical features: input is `idx [B, F]` (feature ids, one per field) and `val [B, F]` (values, 1.0 for one-hot). Compute the second-order interaction term in $O(kF)$ per example using the sum-square identity, and verify it against the naive $O(kF^2)$ double loop.

**Constraints.** PyTorch `nn.Module`; shared embedding table across fields; output a logit.

**What to evaluate.**

- The identity $\frac12\sum_f[(\sum_i v_{if}x_i)^2 - \sum_i v_{if}^2x_i^2]$.
- Correct broadcasting of values into embeddings.
- Bias and linear terms.
- Initialisation scale and why large init explodes interactions.

<details markdown="1">
<summary>Reference solution</summary>

```python
import torch
import torch.nn as nn


class FactorizationMachine(nn.Module):
    def __init__(self, num_features, k):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1))
        self.w = nn.Embedding(num_features, 1)
        self.v = nn.Embedding(num_features, k)
        nn.init.zeros_(self.w.weight)
        nn.init.normal_(self.v.weight, std=0.01)

    def forward(self, idx, val):
        linear = self.bias + (self.w(idx).squeeze(-1) * val).sum(1)
        xv = self.v(idx) * val.unsqueeze(-1)                     # [B, F, k]
        inter = 0.5 * (xv.sum(1).pow(2) - xv.pow(2).sum(1)).sum(1)
        return linear + inter                                     # logit [B]


# quick self-check against the O(k F^2) definition
torch.manual_seed(0)
fm = FactorizationMachine(100, 8)
nn.init.normal_(fm.v.weight, std=0.5)
idx = torch.randint(0, 100, (4, 6))
val = torch.rand(4, 6)
out = fm(idx, val)
xv = fm.v(idx) * val.unsqueeze(-1)
naive = torch.zeros(4)
for a in range(6):
    for b in range(a + 1, 6):
        naive += (xv[:, a] * xv[:, b]).sum(-1)
linear = fm.bias + (fm.w(idx).squeeze(-1) * val).sum(1)
assert torch.allclose(out, linear + naive, atol=1e-5)
```

Notes. The identity is why FMs scale: cost is linear in the number of active features. FFM (field-aware) breaks the identity and costs $O(kF^2)$. In deep CTR models (DeepFM) the same embeddings feed both the FM and the MLP. With multi-hot fields, pool per field first (sum or mean with mask) or treat each active id as its own "feature" with val=1; state which, since it changes the interaction semantics.

</details>

## C.10 — DCN-v2 cross network

**Prompt.** Implement a DCN-v2 cross network with `L` layers, $x_{l+1} = x_0 \odot (W_l x_l + b_l) + x_l$, with an option for a low-rank factorisation $W_l = U_l V_l^\top$. Explain what degree of feature interaction `L` layers can represent.

**Constraints.** PyTorch; input `x0 [B, d]` is the concatenation of field embeddings and dense features.

**What to evaluate.**

- Elementwise product with $x_0$ (not $x_l$), residual connection.
- Low-rank variant: `Linear(d, r, bias=False)` followed by `Linear(r, d)`.
- Interaction degree: layer $l$ yields polynomials up to degree $l+1$.
- Stacked vs parallel combination with a deep MLP.

<details markdown="1">
<summary>Reference solution</summary>

```python
import torch
import torch.nn as nn


class CrossNetV2(nn.Module):
    def __init__(self, d, num_layers=3, rank=None):
        super().__init__()
        def make():
            if rank is None:
                return nn.Linear(d, d)
            return nn.Sequential(nn.Linear(d, rank, bias=False), nn.Linear(rank, d))
        self.layers = nn.ModuleList(make() for _ in range(num_layers))

    def forward(self, x0):
        x = x0
        for layer in self.layers:
            x = x0 * layer(x) + x
        return x


# quick self-check: with zero weights and bias the network is the identity
net = CrossNetV2(16, num_layers=3, rank=4)
for p in net.parameters():
    nn.init.zeros_(p)
x0 = torch.randn(5, 16)
assert torch.allclose(net(x0), x0)
# one full-rank layer equals the closed form
net1 = CrossNetV2(16, num_layers=1)
W, b = net1.layers[0].weight, net1.layers[0].bias
assert torch.allclose(net1(x0), x0 * (x0 @ W.T + b) + x0, atol=1e-6)
```

Notes. DCN-v1 used a rank-one cross ($x_0 x_l^\top w$), which is far less expressive; v2's full matrix captures pairwise weights per dimension pair. The low-rank and mixture-of-experts low-rank variants cut cost roughly by $d/r$ with little loss. Typical production: 2-3 cross layers in parallel with a deep MLP, outputs concatenated. Sensitive to input scale — normalise dense features, otherwise high-degree terms blow up.

</details>

## C.11 — DIN attention unit

**Prompt.** Implement the Deep Interest Network activation unit: given a candidate ad embedding `target [B, d]`, a user behaviour sequence `hist [B, T, d]` and a padding `mask [B, T]`, compute attention weights with an MLP over `[e_j, e_A, e_j - e_A, e_j * e_A]` and return the weighted sum of the history.

**Constraints.** PyTorch; padded positions must contribute exactly zero; follow the original (no softmax) but support a softmax option.

**What to evaluate.**

- Correct feature construction and broadcasting of the target across T.
- Masking that does not leak padded items; with softmax, `-inf` fill and all-padded rows handled.
- Understanding why DIN omits softmax (preserves intensity of interest).
- Complexity: $O(BTd\cdot h)$ per candidate — expensive in ranking with many candidates; discuss caching or target-attention alternatives.

<details markdown="1">
<summary>Reference solution</summary>

```python
import torch
import torch.nn as nn


class DINAttention(nn.Module):
    def __init__(self, d, hidden=(80, 40), softmax=False):
        super().__init__()
        layers, inp = [], 4 * d
        for h in hidden:
            layers += [nn.Linear(inp, h), nn.PReLU()]
            inp = h
        layers.append(nn.Linear(inp, 1))
        self.mlp = nn.Sequential(*layers)
        self.softmax = softmax

    def forward(self, target, hist, mask):
        t = target.unsqueeze(1).expand_as(hist)                       # [B, T, d]
        feats = torch.cat([hist, t, hist - t, hist * t], dim=-1)      # [B, T, 4d]
        w = self.mlp(feats).squeeze(-1)                               # [B, T]
        if self.softmax:
            w = w.masked_fill(~mask, float("-inf")).softmax(dim=-1)
            w = torch.nan_to_num(w, nan=0.0)                          # all-padded rows
        else:
            w = w * mask
        return (w.unsqueeze(-1) * hist).sum(dim=1)                    # [B, d]


# quick self-check: padded positions have no influence
torch.manual_seed(0)
att = DINAttention(8)
target, hist = torch.randn(2, 8), torch.randn(2, 5, 8)
mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
out1 = att(target, hist, mask)
hist2 = hist.clone()
hist2[0, 3:] = 100.0
assert torch.allclose(out1, att(target, hist2, mask))
assert torch.allclose(DINAttention(8, softmax=True)(target, hist, torch.zeros(2, 5, dtype=torch.bool)),
                      torch.zeros(2, 8))
```

Notes. The original paper uses the Dice activation and mini-batch-aware regularisation for huge sparse embeddings; PReLU is an acceptable substitute in an interview. DIEN adds a GRU with attentional update gate to model interest evolution; long-sequence variants (SIM, ETA) first retrieve the top related behaviours by category or hashing and then apply target attention, because full target attention over thousands of behaviours per candidate does not fit the latency budget.

</details>

## C.12 — ESMM loss

**Prompt.** Implement the ESMM model head and loss. A shared embedding feeds a CTR tower and a CVR tower. Train on *all impressions* with two losses: CTR on click labels and CTCVR on `click * conversion` labels, where $p_{\mathrm{CTCVR}} = p_{\mathrm{CTR}}\cdot p_{\mathrm{CVR}}$. The CVR tower receives no direct loss.

**Constraints.** PyTorch; numerically stable for very small probabilities (CTCVR rates around $10^{-4}$).

**What to evaluate.**

- Understanding of sample selection bias and why ESMM trains over the entire space.
- Stable computation: work in log space; $\log p_{\mathrm{CTCVR}} = \log\sigma(a) + \log\sigma(b)$ and a stable $\log(1 - p)$.
- Not applying the CVR loss on clicked-only samples (that would reintroduce the bias, though some variants add it deliberately).
- Discussion of delayed conversions.

<details markdown="1">
<summary>Reference solution</summary>

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def log1mexp(x):
    """Stable log(1 - exp(x)) for x <= 0."""
    return torch.where(x > -math.log(2.0), torch.log(-torch.expm1(x)), torch.log1p(-torch.exp(x)))


class ESMM(nn.Module):
    def __init__(self, num_features, d=16, hidden=64):
        super().__init__()
        self.emb = nn.EmbeddingBag(num_features, d, mode="sum")
        tower = lambda: nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.ctr, self.cvr = tower(), tower()

    def forward(self, idx):
        h = self.emb(idx)
        return self.ctr(h).squeeze(-1), self.cvr(h).squeeze(-1)      # logits


def esmm_loss(ctr_logit, cvr_logit, click, conv):
    click, conv = click.float(), conv.float()
    l_ctr = F.binary_cross_entropy_with_logits(ctr_logit, click)
    log_p = F.logsigmoid(ctr_logit) + F.logsigmoid(cvr_logit)        # log p_ctcvr
    y = click * conv
    l_ctcvr = -(y * log_p + (1 - y) * log1mexp(log_p)).mean()
    return l_ctr + l_ctcvr


# quick self-check: matches the naive formula when probabilities are moderate
torch.manual_seed(0)
model = ESMM(1000)
idx = torch.randint(0, 1000, (32, 5))
click = torch.randint(0, 2, (32,))
conv = click * torch.randint(0, 2, (32,))
a, b = model(idx)
p = torch.sigmoid(a) * torch.sigmoid(b)
naive = F.binary_cross_entropy_with_logits(a, click.float()) + F.binary_cross_entropy(p, (click * conv).float())
assert torch.allclose(esmm_loss(a, b, click, conv), naive, atol=1e-5)
# and stays finite for extreme logits
assert torch.isfinite(esmm_loss(torch.tensor([30.0, -30.0]), torch.tensor([30.0, -30.0]),
                                torch.tensor([1, 0]), torch.tensor([0, 0])))
```

Notes. ESMM fixes sample selection bias and data sparsity for CVR, but is not a full causal correction: $p_{\mathrm{CVR}}$ is identified only as $p_{\mathrm{CTCVR}}/p_{\mathrm{CTR}}$, which can be unstable when CTR is tiny. Follow-ups worth asking: ESCM² (counterfactual regularisers), IPS/DR alternatives, delayed-feedback modelling for conversions arriving days later, and how calibration of the product matters to oCPA bidding.

</details>

## C.13 — Multi-head attention with causal mask and KV cache

**Prompt.** Implement causal multi-head self-attention that supports incremental decoding with a KV cache. A forward call on `T` new tokens appends their keys and values to the cache and attends over all cached positions with the correct causal mask. Prove it is correct by comparing token-by-token decoding with a single full forward pass.

**Constraints.** PyTorch; shapes `[B, H, T, d_head]`; works when `T > 1` with a non-empty cache (chunked prefill).

**What to evaluate.**

- Mask offset: query at absolute position `past + i` can attend keys `j <= past + i`.
- Scaling by $1/\sqrt{d_{\text{head}}}$; softmax over keys.
- Cache shapes and memory arithmetic ($2\cdot L\cdot H\cdot d_{\text{head}}\cdot T$ elements per sequence).
- Awareness of GQA/MQA and fused kernels (`scaled_dot_product_attention`).

<details markdown="1">
<summary>Reference solution</summary>

```python
import math
import torch
import torch.nn as nn


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.h, self.dh = n_heads, d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, x, cache=None):
        B, T, D = x.shape
        q, k, v = self.qkv(x).split(D, dim=-1)
        q, k, v = (t.view(B, T, self.h, self.dh).transpose(1, 2) for t in (q, k, v))
        if cache is not None:
            if "k" in cache:
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v
        S = k.size(2)
        past = S - T
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.dh)          # [B, H, T, S]
        q_pos = torch.arange(T, device=x.device)[:, None] + past
        k_pos = torch.arange(S, device=x.device)[None, :]
        att = att.masked_fill(k_pos > q_pos, float("-inf")).softmax(dim=-1)
        y = (att @ v).transpose(1, 2).reshape(B, T, D)
        return self.out(y)


# quick self-check: incremental decoding == full forward; chunked prefill also works
torch.manual_seed(0)
attn = CausalSelfAttention(32, 4).eval()
x = torch.randn(2, 7, 32)
full = attn(x)
cache = {}
steps = [attn(x[:, t:t + 1], cache) for t in range(7)]
assert torch.allclose(full, torch.cat(steps, dim=1), atol=1e-5)
cache = {}
chunked = torch.cat([attn(x[:, :4], cache), attn(x[:, 4:], cache)], dim=1)
assert torch.allclose(full, chunked, atol=1e-5)
```

Notes. Concatenating the cache each step is $O(T^2)$ in copies; production servers preallocate or use paged KV blocks (vLLM-style). With padding in batched decoding, a key-padding mask must be combined with the causal mask. GQA shares K/V across groups of query heads, cutting cache memory by `n_heads / n_kv_heads`. Positional encoding (e.g., RoPE, next exercise) must be applied with the *absolute* positions `past + i`, a classic off-by-cache bug.

</details>

## C.14 — Rotary position embeddings

**Prompt.** Implement RoPE: precompute cosine/sine tables for positions and frequencies $\theta_i = \text{base}^{-2i/d}$, and apply the 2-D rotation to consecutive pairs of dimensions of queries and keys. Verify the relative-position property: $\langle R_m q, R_n k\rangle$ depends only on $n - m$.

**Constraints.** PyTorch; tensors `[B, H, T, d_head]` with even `d_head`; support a position offset for use with a KV cache.

**What to evaluate.**

- Correct frequencies and pairing convention (interleaved pairs here; the "rotate-half" convention pairs $i$ with $i + d/2$ — both are valid if used consistently with the checkpoint).
- Applied to Q and K, not V.
- Offset handling for cached decoding.
- Knowledge of context extension (position interpolation, NTK/YaRN-style base scaling).

<details markdown="1">
<summary>Reference solution</summary>

```python
import torch


def rope_tables(T, d_head, base=10000.0, offset=0, device=None):
    inv_freq = base ** (-torch.arange(0, d_head, 2, device=device).float() / d_head)  # [d/2]
    pos = torch.arange(offset, offset + T, device=device).float()
    ang = pos[:, None] * inv_freq[None, :]                                          # [T, d/2]
    return ang.cos(), ang.sin()


def apply_rope(x, cos, sin):
    """x: [..., T, d]; rotates pairs (x[2i], x[2i+1])."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.flatten(-2).type_as(x)


# quick self-check: relative-position property and norm preservation
torch.manual_seed(0)
d = 16
q, k = torch.randn(d), torch.randn(d)
cos, sin = rope_tables(64, d)
def rot(v, m):
    return apply_rope(v[None, :], cos[m:m + 1], sin[m:m + 1])[0]
assert torch.allclose(rot(q, 3) @ rot(k, 10), rot(q, 20) @ rot(k, 27), atol=1e-4)
assert torch.allclose(rot(q, 5).norm(), q.norm(), atol=1e-5)
# offset tables equal slices of the full table
c2, s2 = rope_tables(4, d, offset=10)
assert torch.allclose(c2, cos[10:14]) and torch.allclose(s2, sin[10:14])
```

Notes. RoPE encodes position multiplicatively, so attention scores depend on relative offsets while the module keeps absolute-position inputs; low-frequency dimensions carry long-range information. Precompute tables in fp32 — computing angles in bf16 at large positions is a real bug that degrades long-context quality. Extending context beyond training length requires interpolation or base rescaling plus some fine-tuning.

</details>

## C.15 — Beam search constrained by a prefix trie of semantic IDs

**Prompt.** In generative retrieval each item has a semantic ID — a fixed-length tuple of codebook tokens (e.g., from residual quantisation). Given a decoder `step_fn(prefixes) -> log-probs [n, V]` for the next token, implement beam search that can only produce valid item IDs, using a prefix trie built from the catalogue. Return the top beams with their scores.

**Constraints.** PyTorch for scoring; the trie may be a Python dict; vectorised top-k across all beams and tokens; fixed ID length `L`.

**What to evaluate.**

- Trie construction and per-beam allowed-token masks.
- Scores accumulated in log space; flat top-k over `[beams x V]` with correct beam/token recovery.
- Explicit choice: mask-only versus renormalising over allowed tokens (changes the ranking; state which matches training).
- Exactness when `beam_size` exceeds the number of valid IDs; the failure mode where good items are pruned early (prefix with low probability).

<details markdown="1">
<summary>Reference solution</summary>

```python
import torch


def build_trie(id_seqs):
    root = {}
    for seq in id_seqs:
        node = root
        for tok in seq:
            node = node.setdefault(int(tok), {})
    return root


@torch.no_grad()
def constrained_beam_search(step_fn, trie, length, vocab_size, beam_size, renormalize=False):
    prefixes = torch.zeros(1, 0, dtype=torch.long)
    scores = torch.zeros(1)
    nodes = [trie]
    for _ in range(length):
        logp = step_fn(prefixes)                                    # [n, V]
        allowed = torch.zeros(len(nodes), vocab_size, dtype=torch.bool)
        for b, node in enumerate(nodes):
            allowed[b, list(node.keys())] = True
        if renormalize:
            logp = logp.masked_fill(~allowed, float("-inf")).log_softmax(dim=-1)
        cand = (scores[:, None] + logp).masked_fill(~allowed, float("-inf"))
        n_keep = min(beam_size, int(allowed.sum()))
        top_s, top_i = cand.view(-1).topk(n_keep)
        beam_idx = torch.div(top_i, vocab_size, rounding_mode="floor")
        tok = top_i % vocab_size
        prefixes = torch.cat([prefixes[beam_idx], tok[:, None]], dim=1)
        scores = top_s
        nodes = [nodes[b][t] for b, t in zip(beam_idx.tolist(), tok.tolist())]
    return prefixes, scores


# quick self-check with a toy bigram "decoder"
torch.manual_seed(0)
V, L = 8, 3
W = torch.randn(L, V + 1, V).log_softmax(-1)            # W[t, prev_token_or_BOS, next]

def step_fn(prefixes):
    t = prefixes.size(1)
    prev = prefixes[:, -1] if t > 0 else torch.full((prefixes.size(0),), V)
    return W[t, prev]

catalogue = {tuple(torch.randint(0, V, (L,)).tolist()) for _ in range(30)}
trie = build_trie(catalogue)
seqs, scores = constrained_beam_search(step_fn, trie, L, V, beam_size=64)
assert all(tuple(s) in catalogue for s in seqs.tolist())

def seq_score(seq):
    prev, total = V, 0.0
    for t, tok in enumerate(seq):
        total += W[t, prev, tok].item()
        prev = tok
    return total

best = max(catalogue, key=seq_score)                  # exhaustive reference
assert tuple(seqs[0].tolist()) == best
assert abs(scores[0].item() - seq_score(best)) < 1e-5
```

Notes. In real systems the trie is stored as dense per-level transition tables or a sorted array of IDs with binary search, built on the accelerator so masking is not a Python loop; catalogue updates require rebuilding or versioning it. Beam search with constraints suffers from early pruning: if a valid item's first token is unlikely, the item cannot be recovered later — larger beams at the first steps or a prefix-score heuristic help. Returning top-k items for retrieval means `beam_size >= k`, and cost grows linearly in beam size times decoder cost per step — that is what makes generative retrieval expensive at high QPS.

</details>

## C.16 — Thompson sampling for a Bernoulli bandit

**Prompt.** Simulate a K-armed Bernoulli bandit (e.g., creative selection for an ad). Implement Thompson sampling with Beta priors and UCB1, run both for `T` rounds, and report cumulative regret. Then discuss how you would deploy this with delayed, batched feedback.

**Constraints.** NumPy; reproducible with a seed; vectorised posterior sampling across arms.

**What to evaluate.**

- Correct posterior updates $\alpha \mathrel{+}= r$, $\beta \mathrel{+}= 1 - r$.
- UCB1 initial round-robin and bonus $\sqrt{2\ln t / n_a}$.
- Regret defined with the true means, not observed rewards.
- Production understanding: delayed feedback, non-stationarity, priors from historical CTR, batch updates.

<details markdown="1">
<summary>Reference solution</summary>

```python
import numpy as np


def run_thompson(p, T, prior=(1.0, 1.0), seed=0):
    rng = np.random.default_rng(seed)
    a = np.full(len(p), prior[0])
    b = np.full(len(p), prior[1])
    regret = np.empty(T)
    for t in range(T):
        arm = int(np.argmax(rng.beta(a, b)))
        r = rng.random() < p[arm]
        a[arm] += r
        b[arm] += 1 - r
        regret[t] = p.max() - p[arm]
    return regret.cumsum()


def run_ucb1(p, T, seed=0):
    rng = np.random.default_rng(seed)
    K = len(p)
    n, s = np.zeros(K), np.zeros(K)
    regret = np.empty(T)
    for t in range(T):
        if t < K:
            arm = t
        else:
            arm = int(np.argmax(s / n + np.sqrt(2 * np.log(t) / n)))
        r = rng.random() < p[arm]
        n[arm] += 1
        s[arm] += r
        regret[t] = p.max() - p[arm]
    return regret.cumsum()


# quick self-check: both are sublinear, and far below uniform play
p = np.array([0.10, 0.12, 0.15, 0.20])
T = 20000
ts, ucb = run_thompson(p, T)[-1], run_ucb1(p, T)[-1]
uniform = T * (p.max() - p.mean())
print(f"TS regret {ts:.1f}  UCB1 regret {ucb:.1f}  uniform {uniform:.1f}")
assert ts < 0.5 * uniform and ucb < uniform
```

Notes. Thompson sampling usually beats UCB1 empirically at low CTRs because UCB1's bonus is loose. In production: feedback arrives in batches and with delay, so the posterior is updated periodically and TS's randomisation keeps exploring sensibly between updates (deterministic UCB would pick the same arm for the whole batch); use informative priors from historical CTR of similar creatives to avoid paying for exploration on every new arm; add discounting for non-stationarity; and log propensities (the probability of choosing each arm, estimable by Monte Carlo for TS) so the data can be used for off-policy evaluation later.

</details>

## C.17 — Isotonic and Platt calibration

**Prompt.** Implement two post-hoc calibrators for a ranker's scores: (a) Platt scaling, fitting $p = \sigma(a s + c)$ by Newton's method on log loss; (b) isotonic regression via the pool-adjacent-violators (PAV) algorithm with interpolation for new scores. Compare them on held-out data.

**Constraints.** NumPy; PAV in $O(n)$ after sorting; ties in scores pooled; stable sigmoid.

**What to evaluate.**

- Newton or IRLS update with Hessian $X^\top W X$; convergence.
- PAV merging adjacent blocks while monotonicity is violated, with weights.
- Tie pooling before PAV; `np.interp` on strictly increasing knots.
- When to use which: Platt for little data or a sigmoid-shaped distortion; isotonic for large data and arbitrary monotone distortion; isotonic overfits steps at the extremes.

<details markdown="1">
<summary>Reference solution</summary>

```python
import numpy as np


def sigmoid(z):
    return np.exp(-np.logaddexp(0.0, -z))


def platt_fit(s, y, iters=50, l2=1e-6):
    X = np.stack([s, np.ones_like(s)], axis=1)
    theta = np.array([1.0, 0.0])
    for _ in range(iters):
        p = sigmoid(X @ theta)
        g = X.T @ (p - y) + l2 * theta
        H = X.T @ (X * (p * (1 - p))[:, None]) + l2 * np.eye(2)
        step = np.linalg.solve(H, g)
        theta -= step
        if np.abs(step).max() < 1e-10:
            break
    return theta                                   # (a, c)


def isotonic_fit(s, y, w=None):
    w = np.ones_like(s, dtype=float) if w is None else np.asarray(w, float)
    xs, inv = np.unique(s, return_inverse=True)    # pool ties
    wsum = np.bincount(inv, weights=w)
    ymean = np.bincount(inv, weights=w * y) / wsum
    vals, wts, cnts = [], [], []
    for v, wt in zip(ymean, wsum):
        vals.append(v); wts.append(wt); cnts.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            wt2 = wts[-2] + wts[-1]
            v2 = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / wt2
            c2 = cnts[-2] + cnts[-1]
            del vals[-2:], wts[-2:], cnts[-2:]
            vals.append(v2); wts.append(wt2); cnts.append(c2)
    fitted = np.repeat(vals, cnts)
    return xs, fitted


def isotonic_predict(xs, fitted, s):
    return np.interp(s, xs, fitted)                # clamps outside the range


# quick self-check
rng = np.random.default_rng(0)
s = rng.normal(size=20000)
y = (rng.random(20000) < sigmoid(2.0 * s - 1.0)).astype(float)
a, c = platt_fit(s, y)
assert abs(a - 2.0) < 0.1 and abs(c + 1.0) < 0.1
xs, fitted = isotonic_fit(s, y)
assert np.all(np.diff(fitted) >= -1e-12)                       # monotone
assert np.isclose(isotonic_predict(xs, fitted, s).mean(), y.mean())  # PAV preserves mean
```

Notes. Fit calibrators on held-out data, not the training set. Calibrate per segment when miscalibration differs by segment (country, ad format) — a global calibrator can be perfect on aggregate while every segment is off. Isotonic produces flat steps, which create ties and can hurt ranking within a step; production systems often use piecewise-linear calibration with monotonic constraints and smoothing. Calibrate *after* any downsampling correction, and monitor the predicted/observed ratio continuously.

</details>

## C.18 — Negative-downsampling recalibration

**Prompt.** A CTR model is trained on data where negatives were kept with probability `w` (all positives kept). Derive and implement the correction from the downsampled prediction $p'$ to the true probability $p$. Demonstrate on synthetic data that the corrected model is calibrated on the original distribution, and show the equivalent logit-shift form.

**Constraints.** NumPy; a simple logistic regression trained by Newton's method is fine.

**What to evaluate.**

- Derivation: odds scale by $1/w$, so $p = p'/(p' + (1 - p')/w)$, equivalently $\mathrm{logit}\,p = \mathrm{logit}\,p' + \log w$.
- Verification on the full (non-downsampled) distribution.
- Understanding that ranking (AUC) is unchanged but auction and bidding require calibrated values.
- Alternative: importance-weight negatives by $1/w$ in the loss.

<details markdown="1">
<summary>Reference solution</summary>

```python
import numpy as np


def sigmoid(z):
    return np.exp(-np.logaddexp(0.0, -z))


def fit_logreg(X, y, iters=30, l2=1e-6):
    Xb = np.hstack([X, np.ones((len(X), 1))])
    theta = np.zeros(Xb.shape[1])
    for _ in range(iters):
        p = sigmoid(Xb @ theta)
        g = Xb.T @ (p - y) + l2 * theta
        H = Xb.T @ (Xb * (p * (1 - p))[:, None]) + l2 * np.eye(len(theta))
        theta -= np.linalg.solve(H, g)
    return theta


def predict(theta, X):
    return sigmoid(np.hstack([X, np.ones((len(X), 1))]) @ theta)


def recalibrate(p_prime, w):
    return p_prime / (p_prime + (1.0 - p_prime) / w)


# quick self-check
rng = np.random.default_rng(0)
n, w = 400_000, 0.05
X = rng.normal(size=(n, 3))
p_true = sigmoid(X @ np.array([0.8, -0.5, 0.3]) - 4.0)        # base CTR around 2-3 percent
y = (rng.random(n) < p_true).astype(float)

keep = (y == 1) | (rng.random(n) < w)
theta = fit_logreg(X[keep], y[keep])
p_down = predict(theta, X)
p_cal = recalibrate(p_down, w)

print(f"base rate {y.mean():.4f}  downsampled-model mean {p_down.mean():.4f}  recalibrated {p_cal.mean():.4f}")
assert abs(p_cal.mean() / y.mean() - 1) < 0.05
logit = lambda p: np.log(p) - np.log1p(-p)
assert np.allclose(logit(p_cal), logit(p_down) + np.log(w), atol=1e-6)
```

Notes. Downsampling saves training compute and is standard for CTR with base rates below a few percent; the correction is exact for well-specified models because only the intercept shifts. When the sampling rate varies by segment or over time, store `w` per example and correct per example. Forgetting the correction is a classic incident: AUC looks fine, eCPMs are inflated by roughly $1/w$ for low-CTR ads, and the auction's ranking of ads against organic content or against differently-sampled models breaks.

</details>

## C.19 — DPO loss

**Prompt.** Implement Direct Preference Optimisation. Given policy and frozen reference logits for chosen and rejected responses (prompt plus response, teacher-forced), compute per-sequence log-probabilities over *response tokens only* and the DPO loss. Also return implicit rewards and the preference accuracy for logging.

**Constraints.** PyTorch; logits `[B, T, V]`, token ids `[B, T]`, `response_mask [B, T]` marking response tokens; handle the one-position shift between logits and labels.

**What to evaluate.**

- Shift: logits at position `t` predict token `t + 1`.
- Mask excludes prompt and padding; sum (not mean) of token log-probs, or a stated alternative.
- Loss $-\log\sigma(\beta[(\log\pi_w - \log\pi^{\mathrm{ref}}_w) - (\log\pi_l - \log\pi^{\mathrm{ref}}_l)])$ via `logsigmoid`.
- Reference model in `no_grad`/eval; understanding of β and of likelihood displacement (both chosen and rejected log-probs can fall).

<details markdown="1">
<summary>Reference solution</summary>

```python
import math
import torch
import torch.nn.functional as F


def sequence_logprob(logits, input_ids, response_mask):
    """Sum of log p(token_t | tokens_<t) over response tokens."""
    logits = logits[:, :-1].float()
    labels = input_ids[:, 1:]
    mask = response_mask[:, 1:].float()
    logp = torch.gather(logits.log_softmax(-1), 2, labels.unsqueeze(-1)).squeeze(-1)
    return (logp * mask).sum(-1)


def dpo_loss(pol_chosen, pol_rejected, ref_chosen, ref_rejected, beta=0.1):
    """Inputs are per-sequence log-probs [B]."""
    chosen_reward = beta * (pol_chosen - ref_chosen)
    rejected_reward = beta * (pol_rejected - ref_rejected)
    margin = chosen_reward - rejected_reward
    loss = -F.logsigmoid(margin).mean()
    metrics = {
        "reward_chosen": chosen_reward.detach().mean(),
        "reward_rejected": rejected_reward.detach().mean(),
        "accuracy": (margin > 0).float().mean().detach(),
    }
    return loss, metrics


# quick self-check
torch.manual_seed(0)
B, T, V = 4, 10, 50
ids_w, ids_l = torch.randint(0, V, (B, T)), torch.randint(0, V, (B, T))
resp = torch.zeros(B, T, dtype=torch.bool)
resp[:, 4:] = True                                            # first 4 tokens are the prompt
ref_logits_w, ref_logits_l = torch.randn(B, T, V), torch.randn(B, T, V)
pol_logits_w = ref_logits_w.clone().requires_grad_(True)
pol_logits_l = ref_logits_l.clone().requires_grad_(True)

lw = sequence_logprob(pol_logits_w, ids_w, resp)
ll = sequence_logprob(pol_logits_l, ids_l, resp)
with torch.no_grad():
    rw = sequence_logprob(ref_logits_w, ids_w, resp)
    rl = sequence_logprob(ref_logits_l, ids_l, resp)
loss, m = dpo_loss(lw, ll, rw, rl)
assert abs(loss.item() - math.log(2)) < 1e-6                 # policy == reference
loss.backward()
assert pol_logits_w.grad[:, :3].abs().sum() == 0             # prompt positions get no gradient
# a gradient step raises the chosen log-prob and lowers the rejected one
with torch.no_grad():
    lw2 = sequence_logprob(pol_logits_w - 1.0 * pol_logits_w.grad, ids_w, resp)
    ll2 = sequence_logprob(pol_logits_l - 1.0 * pol_logits_l.grad, ids_l, resp)
assert (lw2 > lw.detach()).all() and (ll2 < ll.detach()).all()
```

Notes. The prompt-position check uses `[:, :3]` because the logit at position 3 predicts the first response token (position 4). Summed log-probs make DPO sensitive to length; length-normalised variants exist but change the implied reward. Precompute reference log-probs once offline to halve training memory. Monitor implicit rewards: if both fall while accuracy rises, the model is pushing probability mass to unseen sequences (likelihood displacement), which often shows up as verbosity or degeneration. Related variants: IPO (squared loss on the margin), KTO (unpaired), SimPO (reference-free, length-normalised).

</details>

## C.20 — Reservoir sampling and streaming deduplication

**Prompt.** You are consuming an unbounded stream of (user, item) impression events. (a) Maintain a uniform random sample of `k` events using reservoir sampling; (b) extend to weighted sampling (weight proportional to, say, dwell time); (c) drop exact duplicate events using a Bloom filter of fixed memory, and state its false-positive rate.

**Constraints.** Pure Python plus `hashlib`/`random`; one pass, $O(k)$ memory for sampling; deterministic hashing across processes (do not use Python's salted `hash` for strings).

**What to evaluate.**

- Algorithm R: replace a random slot with probability $k/n$.
- Weighted sampling with keys $u^{1/w}$ (A-Res) and a min-heap.
- Bloom filter: $m$ bits, $k$ hash positions by double hashing; no false negatives; FP rate $\approx (1 - e^{-kn/m})^k$, optimal $k = (m/n)\ln 2$.
- Practical issues: Bloom filters cannot delete (use time-bucketed filters for windows), and uniform reservoirs over-represent nothing — which may not be what training wants.

<details markdown="1">
<summary>Reference solution</summary>

```python
import hashlib
import heapq
import math
import random


def reservoir_sample(stream, k, rng=None):
    rng = rng or random.Random(0)
    sample = []
    for n, item in enumerate(stream, start=1):
        if n <= k:
            sample.append(item)
        else:
            j = rng.randrange(n)
            if j < k:
                sample[j] = item
    return sample


def weighted_reservoir(stream, k, rng=None):
    """stream yields (item, weight > 0). A-Res: keep the k largest u ** (1 / w)."""
    rng = rng or random.Random(0)
    heap = []
    for item, w in stream:
        key = rng.random() ** (1.0 / w)
        if len(heap) < k:
            heapq.heappush(heap, (key, item))
        elif key > heap[0][0]:
            heapq.heapreplace(heap, (key, item))
    return [item for _, item in heap]


class BloomFilter:
    def __init__(self, capacity, fp_rate=0.01):
        self.m = math.ceil(-capacity * math.log(fp_rate) / math.log(2) ** 2)
        self.k = max(1, round(self.m / capacity * math.log(2)))
        self.bits = bytearray((self.m + 7) // 8)

    def _positions(self, key):
        h = hashlib.blake2b(key.encode(), digest_size=16).digest()
        h1, h2 = int.from_bytes(h[:8], "little"), int.from_bytes(h[8:], "little") | 1
        return [(h1 + i * h2) % self.m for i in range(self.k)]

    def __contains__(self, key):
        return all(self.bits[p >> 3] & (1 << (p & 7)) for p in self._positions(key))

    def add_if_new(self, key):
        """Return True if key was (probably) unseen, and record it."""
        pos = self._positions(key)
        seen = all(self.bits[p >> 3] & (1 << (p & 7)) for p in pos)
        for p in pos:
            self.bits[p >> 3] |= 1 << (p & 7)
        return not seen


# quick self-check
counts = [0] * 20
for trial in range(4000):
    for x in reservoir_sample(range(20), 5, random.Random(trial)):
        counts[x] += 1
assert all(abs(c / 4000 - 0.25) < 0.04 for c in counts)          # each kept w.p. k/n

bf = BloomFilter(capacity=10_000, fp_rate=0.01)
events = [f"user{i % 3000}|item{(7 * i) % 3000}" for i in range(20_000)]   # 3000 distinct, repeated
unique = [e for e in events if bf.add_if_new(e)]
assert len(unique) == len(set(unique))                            # no repeat ever passes
assert len(unique) >= 0.98 * len(set(events))                     # few uniques lost to false positives
fresh = BloomFilter(capacity=10_000, fp_rate=0.01)
for i in range(10_000):
    fresh.add_if_new(f"a{i}")
fp = sum(f"b{i}" in fresh for i in range(10_000)) / 10_000        # query only, do not insert
print("empirical FP rate", fp)
assert fp < 0.02
```

Notes. The first dedup check verifies the guarantee that matters (a repeat is never let through: no false negatives); the price is that a small fraction of genuinely new events are dropped as false positives, which the second check measures directly. For windowed dedup (e.g., "same impression within 30 minutes"), rotate a ring of Bloom filters by time bucket. For near-duplicate content (not identical keys), use MinHash/LSH instead. In distributed streams, partition by key so each dedup filter sees all copies of a key, and merge reservoirs by keeping the top-k keys across partitions (A-Res merges exactly that way).

</details>

## Interviewer escalation menu

When a candidate finishes early, escalate along one axis rather than switching problems:

- **Numerical:** "Now run it in fp16 with logits around 50. What breaks?" (C.1, C.12, C.13, C.19)
- **Scale:** "The corpus is 10^9 items on 64 machines. What changes?" (C.5, C.6, C.7)
- **Definitional:** "Your metric differs from the library's by 2%. Find out why." (C.2, C.3)
- **Production:** "This number moved after a deploy and nothing else changed. What is your first query?" (C.17, C.18)
- **Testing:** "Write the property test that would have caught the bug you just fixed."
