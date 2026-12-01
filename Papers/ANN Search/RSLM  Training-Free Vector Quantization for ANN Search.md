---
title: "RSLM: Training-Free Vector Quantization for Approximate Nearest Neighbor Search"
authors: [Rastislav Lenhardt, Teodora Dobos, Thomas Vecchiato, Jiří Iša, Igor Ginzburg]
affiliations: [Google, Technical University of Munich, University of Copenhagen]
arxiv: 2608.30384
date: 2026-08-31
category: cs.LG
tags: [paper, ann-search, vector-quantization, mips, rslm, training-free, rag]
status: summarized
---

# RSLM: Training-Free Vector Quantization for ANN Search

> [!abstract] TL;DR
> RSLM (Rotated Scaled Lloyd-Max) is a family of **training-free**, **data-oblivious** vector quantization codecs that compress embeddings to **1 to 4 bits per dimension**. They cut memory and DRAM-bandwidth cost in large-scale ANN search while keeping or improving recall. The key ideas are (1) a linear-time block-wise Fast Walsh-Hadamard Transform (FWHT), (2) quantizing **residuals** relative to coarse IVF/tree partitions, and (3) correcting the **L2 norm of the final reconstructed vector**, which matters for Maximum Inner Product Search (MIPS). A 4-bit RSLM codec can match 8-bit ScaNN rescoring, and a 2-bit variant reaches 99%+ recall@20@40.

## 1. Problem

- High-dimensional embeddings power search, recommendation, and [[RAG]].
- Billion-scale ANN search is limited by **DRAM capacity** and **DRAM-to-CPU bandwidth** ([[DiskANN]] discusses the same constraint).
- Typical two-stage pipeline:
  1. **Candidate selection**: coarse partitions via [[IVF]] or tree indexes.
  2. **Approximate scoring**: low-bit quantized codes estimate distances and prune candidates.
  3. **Rescoring**: high-precision vectors (often $\geq 8$ bits/dim, e.g. [[ScaNN]] SQ8) re-rank a shortlist.
- Goal: bring rescoring down from 8 bits to **2–4 bits per dimension**.

## 2. Background: Where Existing Methods Fall Short

| Category | Examples | Limitation |
|---|---|---|
| Data-dependent (trained) | [[Product Quantization]] (PQ), ScaNN AH, Faiss PQ, RQ, Qinco2 | Needs offline k-means training; per-dataset codebooks |
| Data-oblivious, scalar | SQ8, SSQ, SSQ4Lite | Weak at low bit-widths; outliers and coordinate skew cause recall loss |
| Dense rotation (training-free) | [[RaBitQ]], E-RaBitQ, [[TurboQuant]], BlockQuant | Dense orthogonal matrix is $O(D^2)$ in storage and compute; slow compress and query transform at high $D$ |
| Global FWHT (training-free) | EDEN | $O(D \log D)$, but needs zero-padding to a power of 2 (e.g. $D=2049$) |
| Norm-aware | NEQ (Dai et al.), ScaNN anisotropic loss | Need offline training or tuning |

Key insight: MIPS ranking is sensitive to vector **norm**, and most low-bit quantizers distort it.

## 3. Contributions

1. **Linear rotation complexity.** A cascaded 2-pass block-FWHT with fixed block size $B = 128$ (or smaller for $D < 128$). Encoding cost is $O(D \log B)$, which is effectively $O(D)$ because $B$ is a constant.
2. **Final-vector L2 norm correction.** Prior work corrected the residual's norm. RSLM corrects the norm of the **final reconstructed vector**. This matches or beats anisotropic-loss formulations without codebook training.
3. **Zero-byte steganographic metadata (Rslm4Lite).** The per-vector scale is hidden in the most significant bits of the quantized codes. Metadata overhead becomes exactly zero and cache-line alignment is perfect.
4. **Training-free residual quantization.** Evaluated on full-vector and relative (residual) quantization across 5 datasets, plus end-to-end vs [[Faiss]] and [[ScaNN]] on glove and openai.
5. **Memory and bandwidth savings.** For rescoring, 4-bit relative RSLM shows no Recall@20@30 loss vs 8-bit ScaNN. 2-bit variants reach 99%+ Recall@20@40, giving a 4–8× reduction in rescoring DRAM footprint.

## 4. Method: The RSLM Codec Family

### 4.1 Pre-quantization: Cascaded 2-pass rotation

Goal: make coordinate variance uniform and push coordinates toward $\mathcal{N}(0, \sigma^2)$ while preserving inner products.

Components:

- **Block FWHT.** Hadamard matrix $H_n = \frac{1}{\sqrt{n}} \hat{H}_n$, with entries $\pm 1$, so the transform is only additions and subtractions. Runs in place, $O(n \log n)$, and is SIMD-friendly (AVX2). Applied per block of size $B = 128$.
- **Arbitrary dimensions.** If $D < 128$, the block shrinks to the largest power of 2 that fits. If $D$ is not a multiple of $B$, an overlapping final block covers the tail. Operations are inverted in reverse order during decompression.
- **Sign flips.** Static table $S_1$ of 256 pseudo-random $\pm 1$ signs, tiled across coordinates.
- **Dimension permutation.** Static 128-element permutation $P$ within blocks (bit-reversal for small blocks). For $D > 128$, a strided transpose interleaves coordinates across blocks.

Pipeline for $D > 256$, or always for Rslm1/2/3:

1. Sign flips $S_1$
2. FWHT per block
3. Permute within blocks and interleave across blocks
4. Sign flips $S_2$ ($S_1$ offset by 127)
5. FWHT per block

Shortcut: for 4-bit codecs with $D \leq 256$, only steps 1–2 run, to maximize query throughput.

### 4.2 Quantization with fixed Lloyd-Max codebooks

- Scale the rotated vector by $s_{\text{initial}} = \dfrac{\max_i |z_i|}{E_{\max}(D)}$, where $E_{\max}(D)$ is the expected max $|$coordinate$|$ of a $D$-dim standard Gaussian (Extreme Value Theory). This anchors the codebook to the vector's real peak and avoids outlier clipping.
- Codebooks are **data-independent** Lloyd-Max codebooks, built with k-means on synthetic Gaussian samples.

| Bits | Codebook dim | Centroids $K$ |
|---|---|---|
| 1 | 4D | 16 |
| 2 | 2D | 16 |
| 3 | 1D | 8 |
| 4 | 1D | 16 |

- Keeping $K \leq 16$ lets lookups use AVX `VPSHUFB` byte-shuffles in registers. This is critical for SIMD speed.
- Non-multiple dimensions are zero-padded. Trailing query terms are zeroed out during scoring, so inner products stay exact.

### 4.3 Norm correction (the key innovation)

- Store a per-vector scale $s = \dfrac{\|x\|_2}{\|\hat{x}\|_2}$ so the reconstruction $\tilde{x} = s \cdot \hat{x}$ has the same L2 norm as the original.
- Why it matters:
  - **Scaled scalar quantization (SSQ)** inflates the expected norm: $\mathbb{E}[\|\hat{x}\|^2] \approx \|x\|^2 + D\frac{\Delta^2}{12}$.
  - **Product quantization (PQ)** deflates it: $\mathbb{E}[\|q(x)\|^2] = \mathbb{E}[\|x\|^2] - \text{MSE}$.
  - Example on 1536-dim openai (unit-normalized): mean reconstructed norm is **1.82** for SSQ4Lite and **0.72** for 4-bit PQ. RSLM makes it exact.

### 4.4 Scale encoding: UE7M9

| Format | Verdict |
|---|---|
| Float32 (S1E8M23) | Good range and recall, but 4 bytes is expensive |
| BFloat16 (S1E8M7) | Float32-like range, **loses recall** |
| Float16 (S1E5M10) | Recall close to Float32, but **limited range** |
| **UE7M9** (chosen) | Unsigned (scales are non-negative), 7-bit exponent, 9-bit mantissa, no subnormals. Best trade-off from a parameter sweep. |

### 4.5 Codec variants

| Codec | Bits/dim | Codebook type | $K$ | Scale storage |
|---|---|---|---|---|
| Rslm1 | 1 | 4D | 16 | Suffix (2 B) |
| Rslm2 | 2 | 2D | 16 | Suffix (2 B) |
| Rslm3 | 3 | 1D | 8 | Suffix (2 B) |
| Rslm4 | 4 | 1D | 16 | Suffix (2 B) |
| **Rslm4Lite** | 4 | 1D | 16/8 | **Embedded (0 B)** |

**Rslm4Lite trick:** for $D \geq 64$, the first 16 dimensions use $K = 8$ (3-bit). That frees the MSB of each of those 16 codes, which together hold the 16-bit UE7M9 scale. Packed size is exactly $\lceil D/2 \rceil$ bytes. For $D = 256$, a vector fits in 2 cache lines instead of 3.

### 4.6 Relative (residual) quantization

Idea: quantize the residual $r = x - a$, where $a$ is the approximation from a first stage (IVF center plus a coarse PQ residual).

- **Local scaling (RelApprox):** $r$ is quantized with its own norm scale. The dot product reuses the existing query-to-approximation score:
  $$\langle q, a + \tilde{r} \rangle = \langle q, a \rangle + \langle q, \tilde{r} \rangle$$
  Storage: one UE7M9 scale per vector.
- **Global scaling (RelApproxGlobal):** after encoding, $s = \dfrac{\|x\|_2}{\|a + \tilde{r}\|_2}$ is stored as UE4M12, which gives more mantissa bits. The score is $s(\langle q,a\rangle + \langle q,\tilde{r}\rangle)$. Storage: two 2-byte floats per vector. Rslm4Lite hides both scalars in the first 32 dimensions for zero overhead.

Why residuals help: residuals are concentrated near zero, so quantization error is much smaller than for full vectors.

## 5. Evaluation Setup

**Metrics**
- $\text{Recall}@X@Y$: fraction of the true top-$X$ exhaustive neighbors that appear in the top-$Y$ results.
- Default: **Recall@20@30**, which tolerates benign noise (equidistant shuffles, tiny artifacts, adjacent swaps) that strict Recall@20@20 penalizes. Based on the authors' SIGIR '26 work on semantic recall.
- Also: Recall@20@40 (lenient), Recall@20@20 (strict), 1%-tolerant Recall@20.

**Datasets**

| Dataset | Dim | Size | Notes |
|---|---|---|---|
| glove | 100 | 1M | Word embeddings |
| bigann | 128 | 100M | SIFT descriptors, non-negative, not unit-normalized |
| openai | 1536 | 2M | OpenAI text embeddings |
| wiki_full | 3072 | 2M | Gemini embeddings of Wikipedia |
| wiki_pca | 384 | 2M | PCA + random rotation of wiki_full |

**Protocol:** brute force, 500 queries per dataset, evaluated on the true top-500 candidate pool. This isolates quantization error from partitioning error.

**Baselines:** SQ8 (ScaNN's default rescoring codec), SSQ4Lite, TurboQuant, Slm4 (RSLM without rotation), plus EDEN and BlockQuant as references.

## 6. Results

### 6.1 Full-vector quantization (Recall@20@30, Table 5)

| Codec | Bits | wiki_full | wiki_pca | bigann | glove | openai |
|---|---|---|---|---|---|---|
| SQ8 | 8 | 100.0 | 100.0 | 98.8 | 100.0 | 99.6 |
| TurboQuant | 4+s | 100.0 | 99.3 | 92.2 | 96.9 | 99.3 |
| **Rslm4** | 4+s | 99.9 | 99.2 | 92.3 | 97.3 | 98.9 |
| **Rslm4Lite** | 4 | 100.0 | 99.2 | 89.5 | 95.5 | 99.0 |
| Slm4 (no rotation) | 4+s | 79.1 | 98.6 | 60.9 | 93.6 | 57.5 |
| SSQ4Lite | 4 | 89.8 | 98.1 | 60.2 | 93.3 | 60.6 |
| Rslm3 | 3+s | 99.0 | 94.6 | 75.3 | 87.2 | 94.7 |
| Rslm2 | 2+s | 94.2 | 82.2 | 49.7 | 67.9 | 82.2 |
| Rslm1 | 1+s | 79.2 | 56.2 | 25.4 | 39.2 | 61.0 |

**Takeaways**
- **Rotation is essential.** Without it, Slm4 and SSQ4Lite collapse on wiki_full, bigann, and openai, from non-zero means and variance skew. With rotation, Rslm4 and TurboQuant exceed 99% on wiki_full and openai.
- **High dimension helps.** On wiki_full ($D = 3072$), 3-bit gets 99% and 2-bit gets 94%. Signal-to-noise of the inner product scales as $D \cdot 2^{2b}$, so quadrupling $D$ buys about one bit per dimension.
- **Lite vs standard:** the embedded scale costs little in high dimensions, so Rslm4Lite is the best choice for high-dim workloads.

### 6.2 Relative (residual) quantization (Recall@20@30, Table 6)

| Codec | Bits | wiki_full | wiki_pca | bigann | glove | openai |
|---|---|---|---|---|---|---|
| RelApprox-SQ8 | 8 | 100.0 | 100.0 | 99.9 | 100.0 | 100.0 |
| **RelApproxGlobal-Rslm4** | 4+s | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| **RelApproxGlobal-Rslm4Lite** | 4 | 100.0 | 100.0 | 99.9 | 99.8 | 100.0 |
| RelApproxGlobal-Rslm3 | 3+s | 100.0 | 99.6 | 99.6 | 98.9 | 100.0 |
| RelApproxGlobal-Rslm2 | 2+s | 100.0 | 97.2 | 97.2 | 94.2 | 99.7 |
| RelApproxGlobal-Rslm1 | 1+s | 99.5 | 86.9 | 87.7 | 82.1 | 97.3 |
| RelApprox-Rslm1 (local only) | 1+s | 99.2 | 85.1 | 57.6 | 76.0 | 88.6 |

**Recall@20@40 (Table 7):** RelApproxGlobal-Rslm2 scores 100 / 99.4 / 99.3 / 97.7 / 100 across the five datasets. RelApproxGlobal-Rslm1 scores 100 / 93.1 / 93.5 / 88.2 / 99.4.

**Takeaways**
- Relative 4-bit RSLM hits **100% recall** on all datasets, so it can replace 8-bit rescoring.
- Relative 3-bit reaches $\geq 98.9\%$ on all datasets.
- **Global norm fixing is critical.** RelApproxGlobal beats RelApprox by a large margin. The norm of the full reconstruction (approximation + residual) matters most for MIPS.

### 6.3 Other metrics (Table 8)

- On openai, glove, and bigann, the relative RSLM variants score higher than SSQ4Lite across R@20@20, R@20@30, R@20@40, and Tolerant R@20.
- bigann has high 1%-tolerant Recall@20 but weaker strict recall. It contains clusters of near-identical vectors because its values are integers in [0, 255].

### 6.4 Performance and memory (Figure 2 and text)

- Benchmarked on **AMD Milan (AVX2)** and **Intel Cascade Lake (AVX-512)**, with 256-dim random embeddings.
- **OneToMany dot product:** Rslm4Lite beats Rslm4 on the LargePool 128M benchmark, which models random DRAM access. Rslm4Lite also competes with SSQ4Lite, which has no codebook.
- **Compress and query-rotation cost:** at $D = 2049$, TurboQuant compresses about **3.5k items/s** on AMD Milan. Rslm4 compresses about **128k items/s**, which is roughly 36× faster. The dense rotation is the bottleneck.

### 6.5 End-to-end vs Faiss and ScaNN (Section 5.5)

**Setup**
- Partitioning: Faiss IVF4096 Flat (glove) and IVF8192 (openai), and ScaNN's single-level k-means tree. Both use 25 k-means iterations and identical training budgets.
- Residuals are quantized against partition centers. At query time, `nprobe` partitions are scanned.
- Baselines: Faiss SQ/PQ, ScaNN AH (PQ, with MSE or anisotropic loss), and rotated variants.

**Key findings**
- **Low bit-rates favor RSLM.** At `nprobe = 4096` on glove:
  - Rslm1_Global reaches **54.0%** recall, vs ScaNN AVQ 45.6% and Faiss PQ 42.1%.
  - Rslm2_Global beats ScaNN's best by 4.3 points and Faiss by 8.7 points.
- **At 4 bits, partitioning dominates.** Rslm4_Global goes from 54.1% recall at `nprobe = 4` to 95.8% at `nprobe = 410`. Quantization error is negligible here.
- **Training-free matches trained.** Rslm codecs match or beat trained Faiss PQ and ScaNN AH. Faiss PQ is slightly better at 4 bits (81.4% vs 80.1% at `nprobe = 41`).
- **Memory overhead of the extra scalar:**
  - glove, 1-bit: Rslm1 uses 15 B/vector vs Faiss PQ's 13 B (+15%). Two scalars give +31%.
  - openai, 1-bit: 194 B vs 192 B (+1%). Two scalars give +2%.
- **Random rotation helps SQ but not PQ.** PQ already clusters sub-vectors directly.

## 7. Discussion and Limitations

- **Inner product only.** Most modern embeddings are unit-normalized, so MIPS, cosine, and L2 rankings coincide. Dot products are also faster in practice. bigann has minimal norm variance.
- **IVF focus, not HNSW.** Graph indexes like HNSW can have lower single-query latency at a given recall ([[ann-benchmarks]]). IVF wins on memory footprint and batched throughput.
- **Graph compatibility.** Non-relative codecs can compress HNSW node vectors. Relative codecs could work in a multi-stage setup like Milvus's HNSW-PRQ.
- **Evaluation scope.** Quality is measured on brute-force top-500 candidate pools. This isolates quantization error but is not a full system benchmark.
- **Extra scalar on low-dim data.** The extra scalar makes comparisons slightly unfair on low-dim data like glove. It is negligible on high-dim data like openai and wiki_full.
- **Codebook size.** The 16-centroid cap is a SIMD constraint. It trades a bit of theoretical distortion for speed.

## 8. Conclusions

- RSLM is a practical, training-free codec family for 1–4 bits per dimension.
- It optimizes for **residual** vectors and gives roughly **2× to 4×** savings in memory and bandwidth for ANN rescoring and approximate scoring.
- The most important ideas:
  1. Block-wise cascaded FWHT for linear-time rotation at any dimension
  2. Norm correction on the **final reconstructed vector**
  3. Steganographic scale storage in Rslm4Lite (zero overhead, cache-aligned)
  4. Codebooks of at most 16 entries for AVX SIMD
- Freed-up memory could fund other optimizations, e.g. [[SOAR]] indexing.
- Training-free codecs can match trained PQ and AH without k-means, which simplifies deployment and indexing.

## 9. Reproducibility

- Reference Python implementation and a Colab notebook that reproduces glove results (non-relative and relative).
- Code: [google-research/rslm](https://github.com/google-research/google-research/tree/master/rslm)

## 10. Key Terms

- **ANN**: Approximate Nearest Neighbor search
- **MIPS**: Maximum Inner Product Search
- **IVF**: Inverted File index (clustering-based partitioning)
- **PQ**: Product Quantization (trained)
- **SSQ**: Scaled Scalar Quantization (data-oblivious)
- **FWHT**: Fast Walsh-Hadamard Transform
- **Lloyd-Max codebook**: MSE-optimal scalar quantizer for a known distribution
- **EVT**: Extreme Value Theory
- **UE7M9**: Unsigned 16-bit float, 7-bit exponent, 9-bit mantissa
- **Residual quantization**: encode $x - a$ instead of $x$
- **Steganographic metadata**: scale hidden inside quantized codes (Rslm4Lite)

## 11. My Notes / Open Questions

- [ ] Compare Rslm against RaBitQ / IVF-RaBitQ on the same benchmarks (not in this paper).
- [ ] Check how global scaling behaves under filtered search or hybrid (sparse + dense) queries.
- [ ] Test Rslm4Lite on $D < 64$, where it isn't designed to work (the paper requires $D \geq 64$).
- [ ] Try the relative-codec-on-HNSW idea from Section 1.2.
- [ ] Verify whether the 128k vs 3.5k items/s compress gap holds on Intel Cascade Lake.

## Related
- [[Vector Quantization]]
- [[Product Quantization]]
- [[TurboQuant]] / [[RaBitQ]] / [[EDEN]]
- [[ScaNN]] / [[Faiss]]
- [[IVF]] / [[HNSW]]
- [[RAG]]

## References
- [RSLM: Training-Free Vector Quantization for Approximate Nearest Neighbor Search](https://arxiv.org/abs/2608.30384), arXiv:2608.30384v1 (Lenhardt et al., 2026)
- [google-research/rslm](https://github.com/google-research/google-research/tree/master/rslm): reference implementation cited in the paper