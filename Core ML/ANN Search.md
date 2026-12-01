# ANN Search for Large-Scale Embeddings — A Primer

> A working reference for approximate nearest neighbour (ANN) search over dense vector embeddings at scale (millions → billions of vectors). Covers intuition, algorithms, indexing tradeoffs, quantisation, distributed serving, and evaluation.

---

## 1. Why ANN Instead of Exact kNN

Given a query vector $q \in \mathbb{R}^d$ and a corpus $\mathcal{C} = \{x_1, \dots, x_N\}$, exact kNN computes:

$$

\text{top-}k = \arg\min_{x \in \mathcal{C}} \; \text{dist}(q, x)

$$
Complexity: $O(N \cdot d)$ per query. For $N = 10^8$, $d = 768$ → ~77B FLOPs per query. Infeasible online.

**ANN** trades a small amount of recall for orders-of-magnitude speedup:

- Target: **recall@10 ≥ 0.95** with **P99 latency < 20 ms**
- Typical speedup: $100$–$10{,}000\times$ over brute force

**Recall@k** is the primary quality metric:
$$

\text{recall@}k = \frac{|\text{ANN top-}k \cap \text{exact top-}k|}{k}

$$

---


## 2. Distance Metrics

| Metric             | Formula                                                 | When to use                          |
| ------------------ | ------------------------------------------------------- | ------------------------------------ |
| L2 (Euclidean)     | $\lVert q - x \rVert_2$                                 | Raw embeddings without normalisation |
| Inner Product (IP) | $q \cdot x$                                             | Recommendation, dot-product models   |
| Cosine             | $\dfrac{q \cdot x}{\lVert q \rVert \, \lVert x \rVert}$ | Text embeddings (semantic search)    |

**Key trick:** if vectors are L2-normalised, cosine = inner product, and:
$$

\lVert q - x \rVert_2^{\,2} = 2 - 2\,(q \cdot x)

$$
So L2 and IP rank identically on normalised data. Most text embedding models (SBERT, E5, BGE) output normalised vectors.

---


## 3. The ANN Algorithm Families

Four dominant families. Most production systems combine two of them.
### 3.1 Tree-Based (KD-Tree, Ball-Tree, Annoy)

- Recursively partition space with hyperplanes.
- **Curse of dimensionality**: performance degrades past $d \sim 20$.
- **Annoy** (Spotify) uses random projection trees — still used for medium-scale (<10M) read-only indices.
- Verdict: **legacy for high-dim embeddings**.

### 3.2 Hashing (LSH — Locality Sensitive Hashing)

- Hash functions where $P[h(q) = h(x)]$ is high iff $q$ and $x$ are close.
- Query = look up bucket, scan candidates.
- Simple, provable, but poor recall/latency tradeoff vs modern methods.
- Verdict: **rarely competitive in 2024+**.

### 3.3 Graph-Based (HNSW, NSG, Vamana/DiskANN) ⭐

- Build a proximity graph; query = greedy walk toward the query vector.
- **HNSW (Hierarchical Navigable Small World)** is the industry default.
- Excellent recall/latency at moderate scale (up to ~100M in-memory).
- **Vamana / DiskANN** (Microsoft) extends graphs to SSD → billion-scale on one machine.

### 3.4 Quantisation / Partition-Based (IVF, PQ, IVF-PQ, ScaNN) ⭐

- **IVF (Inverted File)**: k-means cluster corpus into $n_\text{list}$ Voronoi cells; probe $n_\text{probe}$ cells at query time.
- **PQ (Product Quantisation)**: compress each vector into ~8–32 bytes by splitting into subvectors and k-means-ing each.
- **IVF-PQ**: partition + compress → scales to billions, low memory.
- **ScaNN** (Google) adds anisotropic quantisation loss for better IP recall.


---

## 4. HNSW in Depth

HNSW (Hierarchical Navigable Small World) is the industry-default graph index. To use it well you need to understand three things: the **NSW** base idea, the **hierarchy** that makes it logarithmic, and the **heuristic neighbour selection** that keeps the graph navigable.

### 4.1 Background — Navigable Small World (NSW)

A *small-world graph* has two properties:
- **High clustering** — most neighbours of a node are neighbours of each other (short-range links).
- **Short average path length** — a few long-range links connect distant regions.

Formally, if you do a greedy walk from any start node — "at each step move to the neighbour closest to $q$" — you reach the true nearest neighbour of $q$ in $O(\log N)$ hops **if** the graph has enough long-range links.

Problem with plain NSW: greedy search often gets stuck in local minima, especially in high dimensions. HNSW fixes this with a hierarchy.

### 4.2 The Hierarchy

HNSW builds $L$ layers of graphs stacked on top of each other:

- Layer $0$ contains **all** $N$ points.
- Layer $\ell$ contains a random subset with probability $p^\ell$ where $p = 1/\ln(M)$ (typical $p \approx 1/e \approx 0.37$).
- Each point's max layer is drawn from a geometric distribution:

$$
\ell_\text{max} = \lfloor -\ln(\text{uniform}(0,1)) \cdot m_L \rfloor,\quad m_L = 1/\ln(M)
$$

Result: top layers are sparse (few nodes, long-range hops), bottom layer is dense (all nodes, short-range refinement). Expected number of layers: $O(\log N)$.

### 4.3 Search Algorithm

For a query $q$ and target $k$:

1. Start at the entry point on the top layer.
2. At each layer $\ell$ from top down to $\ell = 1$: run **greedy search** — repeatedly move to the neighbour closest to $q$ until no neighbour improves. This gives an entry point for the next layer.
3. At layer $0$: run **best-first beam search** with a candidate pool of size `efSearch`:
   - Maintain a min-heap of candidates to explore and a max-heap of the current best $k$ results.
   - Pop the closest unexplored candidate; if it's farther than the worst result and the result heap is full, stop.
   - Otherwise, expand its neighbours: push any not-yet-visited neighbour onto both heaps.
4. Return the top-$k$ from the result heap.

Key insight: `efSearch` controls the beam width. `efSearch = k` gives pure greedy (fast, low recall); `efSearch = 500` gives near-exact search (slow, high recall). This is the only knob you tune online.

### 4.4 Build Algorithm

For each new point $x$:
1. Pick its max layer $\ell_\text{max}$ from the geometric distribution.
2. From the current top layer down to $\ell_\text{max} + 1$: run greedy search to find one nearest node (used as entry for the next layer).
3. From $\ell_\text{max}$ down to $0$:
   - Run beam search with pool size `efConstruction` to find $M$ nearest candidates.
   - Select $M$ neighbours from those candidates using the **heuristic** (see below).
   - Add bidirectional edges. If any neighbour now has more than $M_\text{max}$ edges (typically $M_\text{max} = M$ for upper layers, $2M$ for layer 0), prune it using the same heuristic.

### 4.5 The Neighbour-Selection Heuristic (why HNSW works)

Naive "connect to the $M$ closest points" produces clumpy graphs that get stuck. HNSW's heuristic instead promotes **diversity**:

> Iterate candidates in order of distance to $x$. Accept a candidate $c$ only if $c$ is closer to $x$ than to any already-accepted neighbour.

This spreads neighbours around $x$ in different directions, ensuring the greedy walk can always find a "forward" edge. The heuristic is the single most important reason HNSW outperforms earlier NSW variants.

### 4.6 Parameters and How to Tune

| Param | Role | Typical | Effect of increasing |
|---|---|---|---|
| `M` | max neighbours per node (upper layers) | 16–48 | ↑ recall, ↑ memory, ↑ build time |
| `M_max0` | max neighbours at layer 0 | `2*M` | same as above, mostly memory |
| `efConstruction` | beam width during build | 100–500 | ↑ graph quality, ↑ build time (once) |
| `efSearch` | beam width during query | 50–500 | ↑ recall, ↑ query latency |

**Tuning recipe:**
1. Fix `M = 32`, `efConstruction = 200` — good default.
2. Sweep `efSearch` from 16 to 512; plot recall@10 vs latency.
3. If Pareto curve is unsatisfactory, rebuild with larger `M` (48 or 64).
4. Never touch the level-generation constant $m_L$ — the default is optimal.

### 4.7 Complexity, Memory, Limits

- **Query:** $O(M \cdot \log N)$ distance computations on average.
- **Build:** $O(N \cdot M \cdot \log N)$ — build is expensive; a 100M × 768d build takes hours on a beefy box.
- **Memory:** approximately $(4d + 8 M_\text{max0}) \cdot N$ bytes. Example: $N=10^7$, $d=768$, $M=32$ → ~34 GB. **Fully in-memory** — this is HNSW's main limitation.
- **Deletes:** not natively supported. Mark as tombstoned and skip during search; periodically rebuild.
- **Updates:** insertion is supported and online-friendly (build is incremental). Updates = delete + insert.

### 4.8 When HNSW Wins and Loses

Wins:
- Up to ~100M vectors on a single machine with enough RAM.
- Latency-critical serving (P99 < 10 ms is achievable at recall@10 = 0.98).
- Frequent inserts (online updates).

Loses:
- Corpus > 1B vectors (RAM cost prohibitive → use IVF-PQ or DiskANN).
- High-churn workloads with heavy deletes (rebuild pain).
- Cold-start / batch retrieval where throughput matters more than per-query latency (flat IVF is often faster on GPU).

---

## 5. IVF-PQ in Depth

IVF-PQ (Inverted File + Product Quantisation) is the technique behind billion-scale search. It comes from the FAISS paper family (Jégou, Douze, Johnson) and remains the state of the art when RAM is the constraint.

### 5.1 The Two Ideas Combined

- **IVF** — partition the corpus into cells; at query time, only search a few cells (reduces the number of candidates from $N$ to $\approx N \cdot n_\text{probe} / n_\text{list}$).
- **PQ** — compress each vector into a short byte code (reduces memory and speeds up distance computation via table lookups).

Neither alone scales to a billion. IVF alone still stores full float32 vectors ($4d$ bytes each). PQ alone still scans all $N$ codes per query. Their combination is what makes billion-scale on one server feasible.

### 5.2 IVF — the Coarse Quantiser

**Build:**
1. Train k-means on a sample of the corpus (typically 256k–1M points) to get $n_\text{list}$ centroids $\{c_1, \dots, c_{n_\text{list}}\}$.
2. Assign every corpus vector $x$ to its nearest centroid $c_{q(x)}$; the assignment $q(x)$ is called the *coarse quantiser*.
3. Group vectors by centroid into **inverted lists** (each list stores the IDs and — if not quantised — the vectors).

**Query:**
1. Compute distances from $q$ to all $n_\text{list}$ centroids.
2. Pick the $n_\text{probe}$ nearest.
3. Scan only those lists.

**Choosing $n_\text{list}$:**
- Rule of thumb: $n_\text{list} \approx \sqrt{N}$ to $16 \sqrt{N}$.
- Too small → each list is huge (little pruning).
- Too large → too many centroids to compare at query time, and each list is starved (many probes needed).
- Common choices: $N=10^6 \Rightarrow n_\text{list} = 1024$–$4096$; $N=10^9 \Rightarrow n_\text{list} = 65536$–$262144$.

**Recall vs $n_\text{probe}$:** monotonic. Sweep it to find your recall/latency Pareto point. Typical: `nprobe = nlist / 100` to `nlist / 20`.

### 5.3 PQ — Product Quantisation

PQ compresses a vector $x \in \mathbb{R}^d$ into $m$ bytes.

**Build:**
1. Split $x$ into $m$ subvectors, each of dimension $d/m$: $x = [x^{(1)}, x^{(2)}, \dots, x^{(m)}]$.
2. For each subspace $j$, train k-means with $k^* = 256$ centroids on the corresponding subvectors of the training set. Result: $m$ separate codebooks, each with 256 entries.
3. Encode $x$ by finding the nearest centroid in each subspace: $\text{code}(x) = [c_1, c_2, \dots, c_m]$ where each $c_j \in \{0, \dots, 255\}$ (1 byte each).

Total storage per vector: $m$ bytes. With $d = 128$, $m = 16$ → 16 bytes per vector (vs 512 for float32 — a 32× compression).

**Effective codebook size:** $256^m$. With $m = 16$: $256^{16} \approx 3.4 \times 10^{38}$ possible codes — enormous representational power from tiny codebooks.

### 5.4 Asymmetric Distance Computation (ADC)

The elegant part: at query time you **don't** decode PQ codes. Instead:

1. Precompute a lookup table $T$ of shape $[m, 256]$ where $T[j, c] = \lVert q^{(j)} - c_j^{(c)} \rVert^2$ — distance from query subvector $j$ to every centroid in codebook $j$.
2. For each database vector's PQ code $[c_1, \dots, c_m]$, its approximate distance to $q$ is:

$$
\hat{d}(q, x)^2 = \sum_{j=1}^{m} T[j, c_j]
$$

This is $m$ table lookups plus additions per vector — extremely fast (SIMD-vectorised, cache-friendly). No decompression needed.

"Asymmetric" = query stays uncompressed, database is compressed. Symmetric PQ (compress both) is faster but lower recall — always use ADC in practice.

### 5.5 IVF-PQ — Putting It Together

Standard "residual" IVF-PQ:

**Build:**
1. Train the IVF coarse quantiser (yields $n_\text{list}$ centroids).
2. For each vector $x$, compute the residual $r = x - c_{q(x)}$ (distance from $x$ to its centroid). Residuals have much smaller variance than raw vectors, so PQ compresses them more accurately.
3. Train PQ codebooks on the residuals.
4. Store each vector as `(id, PQ_code_of_residual)` in its inverted list.

**Query:**
1. Find the $n_\text{probe}$ nearest centroids to $q$.
2. For each probed cell with centroid $c$:
   - Compute the residual query $q' = q - c$.
   - Build the ADC lookup table for $q'$.
   - Scan the list's PQ codes and compute approximate distances.
3. Merge results across probed cells; return top-$k$.

**Why residuals help:** raw embeddings have global structure that k-means already captured. What's left (the residuals) is nearly zero-mean and lower-variance → PQ codebooks fit them tightly, so recall for a given code size $m$ is significantly higher.

### 5.6 Parameters and Tuning

| Param | Role | Typical | Notes |
|---|---|---|---|
| $n_\text{list}$ | # coarse cells | $\sqrt{N}$ to $16\sqrt{N}$ | Bigger = smaller lists, more centroids to score |
| $n_\text{probe}$ | # cells scanned | 1–5% of $n_\text{list}$ | The main recall/latency knob |
| $m$ | # PQ subvectors | $d/4$, $d/8$, $d/16$ | Must divide $d$; more $m$ = bigger codes, better recall |
| $k^*$ | codes per subspace | 256 (fixed) | Fits in 1 byte; rarely changed |
| training size | k-means sample | 30–100 × $n_\text{list}$ | Undertraining hurts recall a lot |

**Tuning recipe:**
1. Pick $m$ to hit your memory budget: `bytes_per_vec = m`. Add 8 bytes for the ID.
2. Set $n_\text{list} \approx 4 \sqrt{N}$ as a starting point.
3. Sweep $n_\text{probe}$; plot recall@10 vs latency.
4. If recall plateau is too low, increase $m$ (bigger codes) or add **reranking** (see §5.8).
5. If build is slow, reduce training sample size — 100× $n_\text{list}$ is usually enough.

### 5.7 Complexity and Memory

- **Query cost:** $O(n_\text{list} \cdot d)$ for centroid scoring + $O(n_\text{probe} \cdot \bar{L} \cdot m)$ for PQ scanning, where $\bar{L} = N/n_\text{list}$ is the mean list length.
- **Memory:** $(m + 8) \cdot N$ bytes (PQ code + 8-byte ID) + $n_\text{list} \cdot d \cdot 4$ bytes for centroids.
- **Example** ($N=10^9$, $d=128$, $m=16$, $n_\text{list}=65536$): $\approx 24$ GB for codes + IDs + $32$ MB for centroids. Fits comfortably on one server.

### 5.8 Reranking — the Standard Trick

PQ codes lose accuracy. To get recall back:

1. IVF-PQ retrieves top-$K$ candidates with $K = 5k$ to $20k$ (fast, low-precision).
2. Load the **full float vectors** for those $K$ candidates from disk / an on-side store.
3. Compute exact distances; return the top-$k$.

The full-precision fallback is essentially free — $K$ is small — and it typically recovers 5–15 recall@10 points lost to quantisation. Almost every large-scale IVF-PQ system does this. It's called "**IVFPQ + refine**" or "**IVFPQFastScan + reranking**" in FAISS.

### 5.9 IVF-PQ Variants Worth Knowing

- **IVFFlat** — IVF with no PQ (stores full float vectors). Simpler, higher recall, more RAM. Good for $N \leq 100$M.
- **IVFPQ (residual)** — what we described above. The default at scale.
- **IVFPQFastScan** — a re-implementation using SIMD (AVX2/AVX-512) that packs codes for 32× faster scanning. Same recall, much faster. Available in FAISS for $m \leq 32$.
- **OPQ (Optimised PQ)** — learns a rotation matrix $R$ before PQ so that variance is more evenly distributed across subspaces. Adds a few points of recall for free. Use with `OPQ<m>_<d>,IVF<nlist>,PQ<m>`.
- **HNSW as coarse quantiser** — replace flat centroid scoring with an HNSW over centroids for very large $n_\text{list}$ ($\geq 10^6$). FAISS syntax: `IVF<nlist>_HNSW32,PQ<m>`.
- **DiskANN / SPANN** — extends IVF-PQ to SSD: keep coarse index in RAM, spill inverted lists to disk. Handles $10^{10}$-scale on one machine.

### 5.10 When IVF-PQ Wins and Loses

Wins:
- Corpus $\geq 100$M. HNSW's memory blows up here.
- Batch/offline retrieval (throughput matters, GPU IVF-PQ is very fast).
- Cost-constrained deployments.

Loses:
- Small corpora (< 1M) — HNSW dominates on latency.
- Very high recall requirements (recall@10 > 0.99) without reranking — PQ has a ceiling.
- Highly non-stationary corpora — retraining k-means periodically is a maintenance burden.

---

## 6. Using FAISS from Python

FAISS (Facebook AI Similarity Search) is the reference implementation. It ships every algorithm above and is what most vector DBs wrap internally. Learn FAISS and you understand 80% of vector search in practice.

### 6.1 Installation

```bash
# CPU
pip install faiss-cpu

# GPU (CUDA; only via conda reliably)
conda install -c pytorch faiss-gpu
```

FAISS wheels on PyPI are CPU-only and well-maintained. GPU builds are best installed via conda from the `pytorch` channel.

### 6.2 The Mental Model — `Index`, `add`, `search`

Everything is an `Index` object. Three methods matter:

- `index.train(x)` — required for anything with learned components (IVF, PQ). Skip for `IndexFlat`.
- `index.add(x)` — insert vectors. `x` must be `np.float32`, shape `(n, d)`.
- `index.search(q, k)` — returns `(distances, ids)` both of shape `(nq, k)`.

Two conventions:
- All vectors are `float32`, row-major, contiguous NumPy arrays.
- IDs are `int64`. If you don't set them, FAISS uses `0..N-1`.

### 6.3 Flat Index — the Baseline

```python
import faiss
import numpy as np

d = 768
xb = np.random.randn(100_000, d).astype("float32")  # database
xq = np.random.randn(10, d).astype("float32")       # queries

index = faiss.IndexFlatL2(d)     # or IndexFlatIP for inner product
index.add(xb)
D, I = index.search(xq, k=10)    # exact search, no approximation
```

Use `IndexFlatL2` for L2, `IndexFlatIP` for inner product. For cosine similarity, **L2-normalise both database and query**, then use `IndexFlatIP`:

```python
faiss.normalize_L2(xb)
faiss.normalize_L2(xq)
```

Flat is exact — treat it as ground truth for measuring recall of approximate indexes.

### 6.4 HNSW

```python
d = 768
M = 32
index = faiss.IndexHNSWFlat(d, M)
index.hnsw.efConstruction = 200      # build-time
index.hnsw.efSearch = 64             # query-time (tune this)
index.add(xb)                         # no train() needed
D, I = index.search(xq, k=10)
```

Notes:
- `IndexHNSWFlat` stores full float vectors alongside the graph. Use `IndexHNSWSQ` (scalar quant) or `IndexHNSWPQ` to compress.
- `hnsw.efSearch` is the online recall/latency knob — sweep it.
- HNSW does not implement `remove`. To rebuild, save the raw vectors and re-add.

### 6.5 IVF-PQ

```python
d = 128
nlist = 4096
m = 16                # bytes per code; must divide d
nbits = 8             # bits per subquantiser (leave at 8)

quantizer = faiss.IndexFlatL2(d)                         # coarse quantiser
index = faiss.IndexIVFPQ(quantizer, d, nlist, m, nbits)

index.train(xb[:200_000])   # train k-means + PQ codebooks
index.add(xb)               # encode + insert
index.nprobe = 32           # online recall/latency knob
D, I = index.search(xq, k=10)
```

Rules of thumb:
- Train on 30–100× `nlist` samples. More is fine, less hurts recall.
- Increase `nprobe` until recall plateaus; that's your operating point.
- Add `faiss.IndexIVFPQR` or the "refine" wrapper (§6.7) for reranking.

### 6.6 The Factory String — Composable Indexes

Instead of constructing indexes by hand, use the **factory**:

```python
# IVF-PQ with OPQ preprocessing and HNSW coarse quantiser
index = faiss.index_factory(d, "OPQ16_64,IVF65536_HNSW32,PQ16")

# Simple IVF-Flat
index = faiss.index_factory(d, "IVF1024,Flat")

# HNSW with scalar quantisation
index = faiss.index_factory(d, "HNSW32_SQ8")

# IVF-PQ with a refine step (reranks top candidates using full vectors)
index = faiss.index_factory(d, "IVF4096,PQ16,RFlat")
```

The factory grammar is the single most useful thing to learn about FAISS — it lets you A/B index recipes without rewriting code. See the [FAISS wiki: "The index factory"](https://github.com/facebookresearch/faiss/wiki/The-index-factory).

### 6.7 Reranking

Two ways:

```python
# Way 1: index_factory with RFlat suffix — automatic reranking against full vectors
index = faiss.index_factory(d, "IVF4096,PQ16,RFlat")
index.train(xb)
index.add(xb)
index.nprobe = 32
# k_factor controls how many candidates are retrieved before reranking
params = faiss.IVFPQSearchParameters()  # or set on IndexRefine
D, I = index.search(xq, k=10)  # RFlat auto-reranks

# Way 2: explicit IndexRefineFlat wrapper
base = faiss.index_factory(d, "IVF4096,PQ16")
base.train(xb); base.add(xb); base.nprobe = 32
index = faiss.IndexRefineFlat(base)
index.k_factor = 10   # retrieve k*10, rerank to k
D, I = index.search(xq, k=10)
```

Reranking almost always pays for itself when you're already using PQ.

### 6.8 Persistence

```python
faiss.write_index(index, "myindex.faiss")
index = faiss.read_index("myindex.faiss")
```

Files are portable across machines (same architecture). Serialise after `train()` + `add()`.

### 6.9 GPU

```python
res = faiss.StandardGpuResources()
gpu_index = faiss.index_cpu_to_gpu(res, 0, index)   # move to GPU 0
D, I = gpu_index.search(xq, k=10)
```

GPU is worth it for:
- **Building** IVF-PQ on tens of millions of vectors (10–50× faster).
- **Batched** offline retrieval (10k+ queries per call).

CPU is usually better for online serving — batch size is small, latency dominates, and IVFPQFastScan on modern AVX-512 is very close to GPU throughput per dollar.

### 6.10 A Complete Recall Benchmark

The pattern you'll use most often:

```python
import faiss, numpy as np, time

d, N, Nq, k = 128, 1_000_000, 1_000, 10
xb = np.random.randn(N, d).astype("float32")
xq = np.random.randn(Nq, d).astype("float32")

# ground truth
gt = faiss.IndexFlatL2(d); gt.add(xb)
_, I_gt = gt.search(xq, k)

# candidate index
index = faiss.index_factory(d, "IVF1024,PQ16")
index.train(xb); index.add(xb)

for nprobe in [1, 4, 16, 64, 256]:
    index.nprobe = nprobe
    t0 = time.time()
    _, I = index.search(xq, k)
    dt = (time.time() - t0) * 1000 / Nq
    recall = np.mean([len(set(I[i]) & set(I_gt[i])) / k for i in range(Nq)])
    print(f"nprobe={nprobe:4d}  recall@{k}={recall:.3f}  latency={dt:.2f} ms/q")
```

Run this on your real data with your real query distribution — it will tell you more than any blog post.

### 6.11 Common FAISS Gotchas

- **Not `float32`** → silent copy or crash. Always `.astype('float32')`.
- **Non-contiguous arrays** → wrap with `np.ascontiguousarray(x)`.
- **Forgetting `train()`** → `RuntimeError: Index is not trained`.
- **Using cosine but IndexFlatL2** → wrong ranking. Normalise + `IndexFlatIP`.
- **Very small training sets** for IVF/PQ → poor centroids, tanked recall.
- **`nprobe` too low** → recall floor. Sweep it before blaming the index.
- **Adding IDs incorrectly** — use `IndexIDMap` or `IndexIDMap2` if you need custom IDs; the raw indexes only support sequential 0..N-1.


---


## 7. Which to Choose — A Decision Table

  
| Corpus size | RAM budget | Choice                              |
| ----------- | ---------- | ----------------------------------- |
| < 1M        | any        | Brute force on GPU, or HNSW         |
| 1M – 10M    | plenty     | HNSW (best recall/latency)          |
| 10M – 100M  | plenty     | HNSW, or HNSW + PQ                  |
| 100M – 1B   | limited    | IVF-PQ or DiskANN                   |
| > 1B        | any        | IVF-PQ (sharded), or DiskANN on SSD |

**Rule of thumb:**

- Latency-critical + can afford RAM → **HNSW**
- Memory-constrained + very large → **IVF-PQ**
- Billion-scale on one box → **DiskANN**


---

## 8 Compression: Scalar, Product, and Binary Quantisation

| Method              | Bits/dim | Recall loss | Notes                                |
| ------------------- | -------- | ----------- | ------------------------------------ |
| float32             | 32       | 0           | baseline                             |
| float16             | 16       | ~0          | free 2× compression                  |
| int8 (scalar quant) | 8        | small       | 4× compression, hardware-accelerated |
| PQ ($m = d/4$)      | 2        | moderate    | 16× compression                      |
| PQ ($m = d/8$)      | 1        | larger      | 32× compression                      |
| Binary (1-bit)      | 1        | large       | 32× + Hamming distance is very fast  |

**Two-stage retrieval** is standard at scale:

1. **Coarse**: retrieve top-1000 with binary or PQ codes (fast).
2. **Rerank**: rescore top-1000 with full float vectors (accurate).

This recovers most of the recall lost to quantisation.

  
---


## 9. Filtered ANN (Metadata Filtering)

Real workloads need "top-$k$ similar AND `category = shoes` AND `price < 50`".

Three strategies:

1. **Pre-filter**: subset the corpus, then ANN → correct but slow if filter is selective (graph disconnects).
2. **Post-filter**: ANN → filter results → recall collapses on selective filters.
3. **In-graph filtering** (modern): traverse HNSW but only expand nodes matching the filter; oversample `efSearch`.

Vespa, Qdrant, Weaviate implement in-graph filtering. **Test recall on your filter selectivity** — this is where many systems silently underperform.

  
---


## 10. Serving Architecture at Scale

### Sharding

- Partition the corpus by hash or by centroid (IVF): each shard holds a slice.
- Query fan-out: broadcast to all shards, gather, merge top-$k$.
- Cost: latency = slowest shard (tail latency matters); QPS scales linearly.

### Replication

- Replicate each shard for QPS + availability.
- 2–3 replicas per shard is typical.

### Index build vs serve

- **Build offline** (batch, GPU, expensive) on a snapshot.
- **Serve online** (read-only, CPU) with hot-swap on new index version.
- Handle deltas via a small "fresh" HNSW alongside the frozen big index; merge periodically.

### GPU vs CPU

- **Build**: GPU (FAISS-GPU) is 10–50× faster.
- **Serve**: CPU almost always wins on cost/QPS unless queries are batched heavily.


---

  
## 11. Evaluation Protocol


Never trust vendor benchmarks. Always measure on your own data.

Standard sweep:

1. Hold out a query set (10k queries is usually enough).
2. Compute **exact** top-100 offline (ground truth).
3. For each ANN config, measure:
	- recall@10, recall@100 vs ground truth
	- P50 / P95 / P99 latency under target QPS
	- QPS at a fixed latency budget
	- RAM footprint, index build time
4. Plot **recall vs QPS** — the Pareto curve is what matters.


Public benchmarks worth knowing: **ANN-Benchmarks**, **BigANN Challenge** (NeurIPS).


---


## 12. Common Pitfalls

- Not normalising vectors when the model was trained with cosine → silent recall loss.
- Using default `efSearch` in HNSW — always tune per corpus.
- Filtering post-hoc on selective filters → recall collapse.
- Measuring only average latency — tail latency (P99) is what users feel.
- Rebuilding the index on every update — use incremental HNSW or delta indices.
- Ignoring dimension — 1536-dim OpenAI embeddings cost ~2× a 768-dim SBERT for similar quality; consider Matryoshka embeddings.
- Testing recall on random queries — real query distribution is skewed; use production logs.


---


## 13. The Vector DB Landscape (2024–2026)

| System                     | Index              | Strength                                    |
| -------------------------- | ------------------ | ------------------------------------------- |
| FAISS                      | HNSW, IVF-PQ, all  | Library; the reference implementation       |
| ScaNN                      | Anisotropic PQ     | Google; best recall/QPS on IP               |
| HNSWlib                    | HNSW               | Minimal, fast, embeddable                   |
| Vespa                      | HNSW + filters     | Hybrid retrieval + ranking (Walmart, Yahoo) |
| Qdrant                     | HNSW + payload     | Rust, strong filtering                      |
| Weaviate                   | HNSW               | GraphQL, hybrid search                      |
| Milvus / Zilliz            | HNSW, IVF, DiskANN | Cloud-native, sharded                       |
| pgvector                   | HNSW, IVFFlat      | Postgres extension                          |
| Elasticsearch / OpenSearch | HNSW               | Adds vector to existing text index          |
| Pinecone                   | proprietary        | Fully managed                               |


---


## 14. Mental Model — What to Take Away


- ANN is a **recall / latency / memory** tradeoff. Pick two, sacrifice the third.
- **HNSW** dominates when RAM is available; **IVF-PQ** dominates when it isn't.
- **Quantise + rerank** is the pattern that scales.
- **Filtering + ANN** is where most systems break — measure it.
- The best index for your data is empirical — build the sweep, plot the Pareto curve.

---


## 15. Further Reading

- Malkov & Yashunin (2016) — HNSW paper: https://arxiv.org/abs/1603.09320
- Jégou et al. (2011) — Product Quantisation for Nearest Neighbor Search
- Guo et al. (2020) — ScaNN paper: https://arxiv.org/abs/1908.10396
- Subramanya et al. (2019) — DiskANN / Vamana
- ANN-Benchmarks — https://ann-benchmarks.com
- Faiss wiki — https://github.com/facebookresearch/faiss/wiki

  

---

  

#ann #embeddings #vector-search #retrieval #ml-infra