**Paper:** Bessa, Mazaré, Szilvasy, Touvron, Picard, Douze, Jégou. *e-means: outperforming k-means (in one-tenth the epochs).* arXiv:2611.09501v1 (cs.LG, 6 Nov 2026). Library: faiss `e_means` module. Website: [https://e-means.github.io](https://e-means.github.io)

> [!abstract] TL;DR
> **e-means** is a mini-batch k-means in which centroids are exponential moving averages (EMA) of batch statistics. It adds a cosine-annealed step size, a dead-cluster revival rule, and a cheap final pass over the data.
>
> - Batch size and step size come from **fitted power laws** in $(k, n, T)$, so no hyperparameter sweep is needed.
> - It reaches Lloyd's test loss at **25 epochs** in **1.4 to 2.6 epochs**, which the paper reports as **9.5x to 45.5x** GPU wall-clock speedups over Flash-KMeans.
> - At convergence it often beats Lloyd with k-means++ initialization.

## 0. Legend

- **[Paper]**: stated in the paper (section, equation, table, or figure cited)
- **[Std]**: standard background, added for context
- **[My calc]**: arithmetic I did from the paper's numbers
- **[My derivation]**: algebra I did from the paper's equations

## 1. Problem Setup

### 1.1 The k-means objective [Paper, Eq. 1]

Given $X = \{x_1,\dots,x_n\} \subset \mathbb{R}^d$ and $k$, find centroids $\mathcal{C} = (c_1,\dots,c_k)$ minimizing

$$
\mathrm{MSE}(X,\mathcal{C}) = \frac{1}{n}\sum_{i=1}^{n}\lVert x_i - c_{a(i)}\rVert^2, \qquad a(i) = \arg\min_{j}\lVert x_i - c_j\rVert^2
$$

This is the mean within-cluster squared distortion. The paper calls it MSE throughout.

**Why it matters** [Paper, Sec. 1]: clustering, vector quantization, IVF indexing for retrieval, image segmentation, data curation, and recently KV-cache compression and attention sparsification in LLM stacks.

### 1.2 Lloyd's algorithm (full batch) [Paper, Sec. 1; Std]

1. **Assign** every point to its nearest centroid.
2. **Update** each centroid to the mean of its assigned points.

Each iteration decreases the objective and converges to a local minimum in finitely many steps. One **epoch** is one full pass over the $n$ points. Assignment dominates the cost, at about $2ndk$ FLOPs per epoch via GEMM-style distance computation [My calc].

### 1.3 Mini-batch k-means and its gap [Paper, Sec. 1-2]

- MacQueen (1967) gave the sequential rule. Sculley (2010) gave the scalable mini-batch version.
- In both, a centroid is the running mean of its points. The per-centroid step is $1/(\text{cumulative count})$, which decays toward zero [Std, Sculley 2010].
- Mini-batch methods are fast but usually converge to a **higher** MSE than Lloyd.
- The paper's stated gaps:
  1. No rule for choosing batch size or step size for a given problem, so practitioners guess.
  2. Dead centroids, which get no points and stay dead, are rarely handled.
  3. EMA centroids in VQ-VAEs and neural audio codecs were designed for moving distributions and were **never compared to Lloyd** on a fixed dataset.

### 1.4 Research goal

Turn the VQ-VAE EMA rule into a solver for the canonical, fixed-dataset k-means problem, then give it a scaling law so it needs no tuning.

## 2. The e-means Algorithm

### 2.1 Notation [Paper, Sec. 3.1]

- $T$: number of epochs
- $B$: batch size
- $M = T\lfloor n/B \rfloor$: total number of updates
- For each cluster $j$: count $N_j \in \mathbb{R}_{+}$ and sum $S_j \in \mathbb{R}^d$
- $\gamma \in [0,1)$: EMA decay, with step $\alpha = 1 - \gamma$

### 2.2 EMA update [Paper, Eq. 2-4]

For a batch $\mathcal{B}$:

$$
N_j \leftarrow \gamma N_j + (1-\gamma)\,n_j, \qquad S_j \leftarrow \gamma S_j + (1-\gamma)\,s_j
$$

$$
n_j = \bigl|\{x \in \mathcal{B} : a(x) = j\}\bigr|, \qquad s_j = \sum_{x \in \mathcal{B},\, a(x)=j} x
$$

The centroid is never stored. It is read off as

$$
c_j = \frac{S_j}{N_j}
$$

**Closed form** [My derivation]. Let $\bar m_j = s_j / n_j$ be the batch mean of cluster $j$. Substituting into $c_j = S_j/N_j$ gives

$$
c_j^{\text{new}} = \underbrace{\frac{\gamma N_j}{\gamma N_j + (1-\gamma)\,n_j}}_{w_{\text{old}}}\, c_j^{\text{old}} \;+\; \underbrace{\frac{(1-\gamma)\,n_j}{\gamma N_j + (1-\gamma)\,n_j}}_{w_{\text{batch}}}\, \bar m_j
$$

What this means:

- A cluster that gets **no** points in a batch ($n_j = 0$) keeps its centroid.
- In steady state $N_j \approx \bar n_j$, the average per-batch count of cluster $j$. If $n_j \approx \bar n_j$, then $w_{\text{batch}} \approx 1-\gamma = \alpha$. So $\alpha$ is "the fraction of the way the centroid moves toward this batch's points," as the paper puts it.
- A cluster that gets an unusually large share of a batch moves further, because its weight depends on $n_j$.

**Initialization** [Paper, Sec. 3.1]: set $N_j = 10^{-10}$ and $S_j = N_j c_j^{(0)}$. Equation 4 then returns the prescribed initial centroids exactly. Because $N_j$ is tiny, the first batch that hits a cluster essentially **overwrites** the initial centroid [My derivation].

### 2.3 Cosine step annealing [Paper, Eq. 5]

$$
\alpha(t) = \alpha_0\left(\varepsilon + (1-\varepsilon)\,\tfrac{1}{2}\bigl(1 + \cos(\pi t / M)\bigr)\right), \qquad \varepsilon = 0.1
$$

with $t \in \{0,\dots,M-1\}$ the batch index.

- Starts at $\alpha_0$ and falls to about $\varepsilon\alpha_0 = 0.1\,\alpha_0$ at the end.
- At the midpoint $t = M/2$: $\alpha = \alpha_0(0.1 + 0.45) = 0.55\,\alpha_0$ [My calc].
- Purpose: progressively stabilize centroid motion. The paper says this has not been used in this setting before.

### 2.4 Dead-cluster revival [Paper, Sec. 3.1, App. H]

- Every **5 batches**, a cluster is dead if $N_j < \tau \cdot \frac{1}{k}\sum_i N_i$, with $\tau = 0.1$.
- Each dead cluster is revived by **splitting a donor**. The donor $j'$ is drawn without replacement with probability proportional to $N_{j'}$.
- Two children are created by a small multiplicative perturbation (Eq. 8):

$$
c_j := c_{j'} \odot [1+\delta,\ 1-\delta,\ 1+\delta,\dots], \qquad c_{j'} := c_{j'} \odot [1-\delta,\ 1+\delta,\ 1-\delta,\dots]
$$

- $\delta$ is the BF16 machine epsilon, which is $2^{-7} \approx 0.0078$ under the standard definition [Std].
- The donor's count is halved, and each child gets $N_{j'}/2$, so total mass is conserved. Both sums are rewritten as $S_j = c_j N_j$.
- The split is a hyperplane through the donor's centroid, so it is geometrically consistent and runs in constant time per revival.

### 2.5 Finalization [Paper, Sec. 3.2, App. I]

Two options, each nearly free:


| Option                          | Goal                | How                                                                    | Effect in paper                                                                                                                              |
| ------------------------------- | ------------------- | ---------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| **Last-epoch mean** (default)   | Lower **train** MSE | Average the points assigned to each cluster in the final epoch         | Guaranteed not to raise train MSE for those assignments [Std: the cluster mean minimizes within-cluster squared error for fixed assignments] |
| **Slow EMA** with half-life $h$ | Lower **test** MSE  | Extra EMAs of counts and sums with slower decay; not used for training | Improves test MSE, can slightly raise train MSE                                                                                              |


### 2.6 Algorithm 1 (simplified from [Paper, Alg. 1])

```text
Input: X (n points), k, T epochs, batch size B, revival threshold tau = 0.1
1. c_1..c_k <- random sample of k points from X           (random init)
2. N_j <- 1e-10;  S_j <- N_j * c_j;  t <- 0
3. for epoch in 1..T:
4.   for each batch Bt of B points from a fresh shuffle of X:
5.     t <- t + 1;  gamma <- 1 - alpha(t)                   (Eq. 5)
6.     a(x) <- argmin_j || x - S_j / N_j ||^2  for x in Bt   (assign)
7.     n_j <- count;  s_j <- sum of x                          (batch stats)
8.     N_j <- gamma*N_j + (1-gamma)*n_j;  S_j <- gamma*S_j + (1-gamma)*s_j  (Eq. 2)
9.     if t mod 5 == 0: revive dead clusters by donor split   (Sec. 2.4)
10. c_j <- mean of points assigned to j in last epoch        (last-epoch mean)
11. return c_1..c_k
```

**Per-batch cost** [My calc]: assignment $O(Bkd)$ distance work, plus $O(Bd + kd)$ for the statistics and centroid update. Revival and finalization add negligible cost.

## 3. Scaling Laws for Hyperparameters (Section 3.3)

The paper fits two power laws, one for the step $\alpha_0$ and one for the batch size $B$, so practitioners can set them from $(n, k, T)$ alone.

### 3.1 Step (decay) law [Paper, Eq. 6, Table 2]

$$
\alpha_0 = \min\!\bigl(c_\alpha\, k^{a_k}\, B^{a_B}\, n^{a_n}\, T^{a_T},\ 1\bigr)
$$

Fitted values:


| Coefficient | $c_\alpha$ | $a_k$ | $a_B$ | $a_n$ | $a_T$ |
| ----------- | ---------- | ----- | ----- | ----- | ----- |
| Value       | 0.824      | -0.46 | 0.90  | -0.45 | -0.11 |


Out-of-distribution regret 0.07%, leave-one-$n$-out regret 0.07%, $R^2 = 0.95$.

**How the target is defined** [Paper, Sec. 3.3]: for fixed $(k, n, T, B)$, validation MSE as a function of $\alpha_0$ has a valley. The target is the $\alpha_0$ at the bottom of that valley (the stars in Figure 2).

**Reading the exponents** [My derivation]:

- $a_B > 0$: bigger batches allow bigger steps, because each step averages less noise.
- $a_n, a_k < 0$: more points or more clusters mean smaller per-cluster steps.
- The exponents for $B$ (+0.90) and $k$ (-0.46) are not equal and opposite, so $\alpha_0$ is not a function of $B/k$ alone.

### 3.2 Batch (knee) law [Paper, Eq. 7, Table 2]

**Definition of the knee**: the largest batch size whose validation MSE is within **+0.2%** of that curve's minimum. Linear interpolation locates it (Figure 2, right).

$$
B = b_c\, k^{b_k}\, n^{b_n}\, T^{b_T}
$$


| Coefficient                    | $b_c$  | $b_k$ | $b_n$ | $b_T$ |
| ------------------------------ | ------ | ----- | ----- | ----- |
| Value (knee at 0.2%)           | 0.035  | 0.13  | 0.88  | 0.81  |
| Value (knee / 8, for $n > 2$M) | 0.0044 | 0.13  | 0.88  | 0.81  |


- Round to the nearest power of two and cap at $n$.
- Held-out median excess MSE: **0.19%** (target 0.2%). OOD regret 0.19%, leave-one-$n$-out 0.20%, $R^2 = 0.96$.
- For $n > 2$M, divide the law by 8. The paper says throughput was equivalent at smaller batches at those scales.

### 3.3 Fitting and sampling [Paper, Sec. 3.3, App. B]

- **Method**: ordinary least squares in log space, so the target is regressed on $\log k, \log n, \log T, \log B$.
- **Data**: fitted on the **DEEP** dataset only. Evaluated on held-out datasets SIFT, SPACEV, AG-News, and arXiv.
- **Decay law**: 62,410 runs (1,142 configurations of $(n,k,B,T)$, each with a geometric ladder of 8 to 31 values of $\alpha_0$, 3 seeds each). Grid: $n \in [10^5, 10^8]$, $k$ powers of 2 from 256 to 65,536, $n/k \ge 8$.
- **Batch law**: 12,219 runs (257 configurations of $(n,k,T)$, 13 to 20 batch sizes each, $n \in [10^5, 10^7]$).
- **Total**: about 75k runs. The "no hyperparameter sweep" claim does not count this one-time fitting cost.

**Alternative functional forms** [Paper, Table 8; regret = median test-MSE excess vs optimal]:


| Form                                | Regret        |
| ----------------------------------- | ------------- |
| Log inputs, log target (**chosen**) | **0.067%**    |
| Log inputs, logit target            | 0.098%        |
| Log inputs, raw target              | 0.158%        |
| Raw inputs, log target              | 0.41 to 0.80% |
| Fully linear                        | 0.44 to 0.79% |


**Leave-one-variable-out** [Paper, Table 7]: dropping $B$ from the decay law raises regret about 8x (0.067% to 0.53 to 0.57%). Dropping $k$, $n$, or $T$ matters less.

**Dimension was dropped.** The authors tried a $d$ exponent, found it "particularly unstable," and removed it. The paper later admits the laws are not optimal for very low-dimensional data (see Section 9).

### 3.4 Worked example [My calc, approximate]

Setting: $n = 10^6$, $k = 1024$, $T = 4$ (close to the DEEP setting in Figure 2).

**Batch law** (unrounded): $B \approx 0.035 \times 1024^{0.13} \times (10^6)^{0.88} \times 4^{0.81} \approx 5.0 \times 10^4$. Nearest power of two in log space: $2^{16} = 65{,}536$.

**Step law** at the unrounded knee $B \approx 5.0 \times 10^4$:

$$
\alpha_0 \approx 0.824 \times 1024^{-0.46} \times (5.0\times10^4)^{0.90} \times (10^6)^{-0.45} \times 4^{-0.11} \approx 0.99
$$

At $B = 65{,}536$ the unclipped value exceeds 1, so the step is clipped to $\alpha_0 = 1$.

**Inference to verify** [My reading]: at this setting, the knee batch size coincides with the step saturating at its cap of 1. If that holds, the knee may be a saturation effect rather than a smooth degradation. Check this against Figure 2 and the released code before relying on it.

### 3.5 Derived quantities [My derivation from Eq. 7]

Updates per epoch and total updates, using the batch law:

$$
\frac{n}{B} \propto n^{0.12}\, k^{-0.13}\, T^{-0.81}, \qquad M = T\cdot\frac{n}{B} \propto n^{0.12}\, k^{-0.13}\, T^{0.19}
$$

So the number of updates grows very slowly with $n$. Large datasets get large batches, and the run is mostly a small number of big, large-step updates. This is consistent with the paper's emphasis on large batches for GPU efficiency (App. E).

## 4. Implementation Details

### 4.1 Exact vs. approximate assignment [Paper, Sec. 3.4, App. M, Table 3]

- **Exact** (default): compute distances from every training vector to every centroid.
- **IVF** (for very large $k$): partition centroids into buckets using meta-centroids. Each query visits only a few nearest buckets.


| Setting               | $n = 100$M, $k = 2^{18}$ | $n = 1$B, $k = 2^{21}$ | $n = 10$B, $k = 2^{24}$ |
| --------------------- | ------------------------ | ---------------------- | ----------------------- |
| Exact (GPU-h)         | 0.028                    | 4.56                   | 779                     |
| IVF (GPU-h)           | 0.030                    | 1.05                   | 22.8                    |
| IVF speedup [My calc] | 0.9x (no gain)           | 4.3x                   | 34x                     |


### 4.2 GPU kernels and distance trick [Paper, App. J.1, Eq. 9-11]

- Implemented in NVIDIA CuTe DSL. Centroids are processed in blocks. Each point keeps only its current nearest centroid, so the $B \times k$ distance matrix is never stored. This follows Flash-KMeans.
- Distances use the expansion
$\lVert c_j\rVert^2 - 2\,\hat x_i^\top \hat c_j = \lVert \hat x_i - \hat c_j\rVert^2 - \lVert \hat x_i\rVert^2$
Since $\lVert \hat x_i\rVert^2$ is the same for every centroid, dropping it does not change the argmin.
- **Key constraint**: $\lVert c_j\rVert^2$ must be computed from the **same converted** centroid used in the dot product. Using the FP32 norm with a low-precision dot product adds a centroid-dependent error term (Eq. 11) and can change the chosen centroid.

### 4.3 Precision options [Paper, App. J.1-J.2, Tables 16-17]

- **BF16** (used in the main GPU runs), **FP8 (E4M3)**, and **INT8**. Only the nearest-centroid search uses reduced precision. Counts, sums, and EMA state stay in FP32.
- **Final test MSE**: FP8 and INT8 stay within **0.13%** of BF16 in every configuration shown (Table 16).
- **Assignment changes** (Table 17): versus a double-precision recomputation, the fraction of changed assignments is about 0.1 to 4% for BF16, about 0.7 to 5% for FP8, and up to about 10% for INT8 on SimSearchNet++.
- Low precision changes many assignments but barely changes the final loss, so the loss is robust to it. The paper does not explain this in depth.

### 4.4 CPU path [Paper, Sec. 4.1]

- Xeon Platinum 8462Y+ (64 physical cores).
- Faiss handles batch-to-centroid assignment. Faiss's automatic subsampling (cap of 256 points per cluster) is disabled.

## 5. Experimental Setup (Section 4.1, Tables 6 and 9)

### 5.1 Datasets [Paper, Table 6]


| Dataset              | Content                     | $d$  | $N$ used      | Eval set         |
| -------------------- | --------------------------- | ---- | ------------- | ---------------- |
| SIFT                 | Image descriptors           | 128  | 1M to 1B      | Provided queries |
| DEEP                 | Image embeddings            | 96   | 1M to 1B      | Provided queries |
| SPACEV               | Text embeddings             | 100  | 1M to 1B      | Index holdout    |
| SimSearchNet++       | Image embeddings            | 256  | 1M to 1B      | Provided queries |
| AG-News (VIBE)       | Text embeddings             | 1024 | 0.75M         | Index holdout    |
| ImageNet-CLIP (VIBE) | Image embeddings            | 512  | 1M            | Index holdout    |
| arXiv (VIBE)         | Text embeddings             | 768  | 1M            | Index holdout    |
| **DINO10B** (new)    | DINO image-patch embeddings | 1024 | 1M to **10B** | Index holdout    |


### 5.2 Choice of $k$

- Main experiments: $k$ from $4\sqrt{n}$ to $32\sqrt{n}$, following Faiss and SuperKMeans practice.
- At 1B scale: $k = 1$M.
- Figure 1 uses $k \approx n/500$, a power of 2.

### 5.3 Baselines [Paper, Sec. 4.1-4.3, App. C, Table 9]


| Baseline                  | Notes                                                                                    |
| ------------------------- | ---------------------------------------------------------------------------------------- |
| Lloyd, random init        | Faiss-CPU, 25 iterations (Faiss default)                                                 |
| Lloyd, k-means++ (greedy) | sklearn-style greedy seeding, which the paper found better than Faiss's original seeding |
| Faiss-GPU, cuML           | GPU Lloyd, fp32                                                                          |
| **Flash-KMeans**          | State-of-the-art GPU Lloyd, fp16, forced to full iteration count                         |
| SuperKMeans               | CPU distance-pruning method (Kuffo et al., 2026)                                         |
| Sculley mini-batch        | sklearn `MiniBatchKMeans`, early stopping off, hyperparameters swept on validation       |
| Staleness-Reduction       | Re-implementation, hyperparameters swept on validation                                   |


### 5.4 Metrics and protocol [Paper, Sec. 4.1]

- **Held-out set**: 20,000 vectors, split 50% validation and 50% test. Deduplicated against training data.
- **Reported**: test MSE. Train MSE is in Appendix F.
- **Relative MSE**: $\dfrac{\text{MSE} - \text{MSE}_{\text{Lloyd}@25}}{\text{MSE}_{\text{Lloyd}@25}}$.
- **No hyperparameter is tuned** for e-means. Batch size and decay come from the laws. The laws were fitted on DEEP only, and DEEP results are marked with an asterisk (DEEP).
- **Epoch cap**: $T \le 25$. The paper says more epochs did not help in practice.
- **Initialization**: random sample without replacement. k-means++ is not combined with e-means because it is sequential and slow.
- **Hardware**: H100 80GB GPUs. One GPU for $n \le 100$M, 8 GPUs at 1B.

## 6. Results

### 6.1 Loss vs. epochs (Figure 1, Figure 3)

- **Figure 1** (DINO10B, 1024-d, 100M training vectors): e-means's test loss curve lies below both Faiss-GPU and Flash-KMeans at every epoch count. It matches their loss at 25 epochs in about **2 epochs**.
- **Figure 3** (DEEP, ImageNet-CLIP, SPACEV, SIFT; train and test; mean over 10 seeds): e-means ends below Lloyd on every dataset and both metrics. The mini-batch baselines (Sculley, Staleness-Reduction) beat Lloyd after one epoch but plateau at a higher MSE.

### 6.2 Epochs and speedups vs. Flash-KMeans (Table 4)


| $n$  | $k$       | DEEP epochs | DINO10B epochs | SPACEV epochs | SimSearchNet++ epochs |
| ---- | --------- | ----------- | -------------- | ------------- | --------------------- |
| 1M   | 16,384    | 2.0         | 2.0            | 2.4           | 1.4                   |
| 10M  | 65,536    | 2.0         | 1.4            | 2.0           | 1.6                   |
| 100M | 262,144   | 2.0         | 1.6            | 1.4           | 2.6                   |
| 1B   | 1,048,576 | 1.6         | 1.6            | 1.4           | 2.0                   |


Wall-clock speedups at those epoch counts: DEEP 12.8x to 36.0x, DINO10B 12.7x to 45.5x, SPACEV 9.5x to 37.9x, SimSearchNet++ 12.9x to 21.2x.

**Note**: the 1B runs use 8 GPUs (Table 4 caption), so this is not a single-GPU comparison.

### 6.3 Fixed-budget MSE (Table 5)

With random init, **3 epochs** of e-means beats Flash-KMeans at **25 iterations** on all 8 configurations. Against Flash-KMeans with greedy k-means++, e-means at 5 epochs still wins on all 8, by a margin of **0.06% to 0.33%**.

Example, DEEP 1M: e-means 3 epochs 3.8788 vs Flash 25 iterations random 3.8926 vs Flash 25 iterations greedy k-means++ 3.8715 (e-means 5 epochs: 3.8692).

### 6.4 Speedups on CPU (Figure 4a, Table 11)

- Figure 4a (CPU, $n = 1$M, $k = 16{,}384$, 64 cores): e-means reaches Faiss's 25-iteration test MSE much earlier than Faiss or SuperKMeans.
- **VIBE benchmark** (11 datasets, $k = 16\sqrt{N}$, Table 11): GPU speedups vs Flash-KMeans 8.0x to 22.8x; CPU speedups vs Faiss 9.0x to 15.0x; epochs to match Lloyd@25 are 1.6 to 2.6.

### 6.5 Converged quality (Figure 5)

Over 40 seeds on AG-News, arXiv, and SPACEV:

- e-means (random init, 25 epochs) reaches lower train and test MSE than Lloyd with random init **and** than Lloyd with greedy k-means++.
- Lloyd is run to convergence with Faiss (train error changes under $10^{-6}$ across 2 epochs).

### 6.6 Other evaluations (Appendix D)

- **High **$n/k$** (**$n/k = 1000$, Table 10): e-means needs 1.0 to 3.0 epochs to match Lloyd@25 on ten datasets, test and train.
- **Synthetic data** (seven distributions, $d=128$, Figures 8-13): median 3.1 epochs across dimensions and 2.3 across dataset sizes. Ends below Lloyd on train error in all 140 runs, and on held-out error in all but ten. In some high-dimensional cells, e-means test MSE rises in late epochs (overfitting).

## 7. Ablations

### 7.1 Component ablation (Table 1)

DEEP, $n = 10^6$, $k = 16{,}384$, $T = 3$, medians over 30 seeds. Lower is better.


| Variant                          | Train MSE (change)  | Test MSE (change)   |
| -------------------------------- | ------------------- | ------------------- |
| **Full recipe**                  | **0.3613**          | **0.3880**          |
| No cosine schedule               | 0.3623 (+0.26%)     | 0.3877 (-0.06%)     |
| No dead-cluster revival          | 0.3721 (**+2.97%**) | 0.3967 (**+2.24%**) |
| Revival by resampling from batch | 0.3688 (+2.06%)     | 0.3925 (+1.15%)     |
| No finalization                  | 0.3618 (+0.14%)     | 0.3881 (+0.02%)     |
| Slow EMA finalization            | 0.3618 (+0.14%)     | 0.3877 (-0.08%)     |
| k-means++ init                   | 0.3607 (-0.18%)     | 0.3875 (-0.11%)     |


Reading:

- **Dead-cluster revival is the largest contributor**, about 2 to 3%.
- The cosine schedule matters for train MSE but is essentially neutral on test MSE in this ablation.
- k-means++ helps slightly at $T = 3$ but costs much more time (see 7.5).

### 7.2 Cosine schedule vs. best constant step (Table 13)

Here $\Delta = (\text{fixed} - \text{cosine}) / \text{cosine}$, so **positive means the cosine schedule is better**. Constant step is retuned on validation for each configuration. $T = 3$, medians over 10 seeds.

- **Train MSE**: cosine is better in **8 of 8** configurations, with $\Delta$ from +0.26% to +1.29%.
- **Test MSE**: cosine is better in **5 of 8**, with $\Delta$ from +0.03% to +0.54%. It is slightly worse in 3 (-0.01% to -0.06%).

### 7.3 Dead-cluster revival strategy (Table 14)

DEEP, $n = 10^6$:


| Policy                 | Dead clusters (of 16,384) | Imbalance | Test MSE    |
| ---------------------- | ------------------------- | --------- | ----------- |
| **Split donor (ours)** | 47 (0.3%)                 | 1.194     | **0.38762** |
| Resample from batch    | 2,343 (14.3%)             | 1.423     | 0.39124     |
| Off                    | 4,313 (26.3%)             | 1.647     | 0.39448     |


Splitting a donor keeps almost all centroids alive. Resampling from the batch does much less.

### 7.4 Finalization (Table 15, Figure 22)

DEEP, $n = 10^7$, $T = 3$, five-seed medians:

- **Last-epoch mean** lowers train MSE slightly at every $K$, by 0.01% to 0.13%, with test effects of about 0.01%.
- **Slow EMA** lowers test MSE by 0.02% to 0.08%, but raises train MSE by up to +0.70% at $K = 131{,}072$.
- The effects are largest when $n/K$ is small (about 76 at $K = 131{,}072$).

Figure 22 shows a train vs. test tradeoff: slow EMA can be tuned to trade train error for test error, which the paper compares to a regularizer.

### 7.5 Initialization (Appendix G.1, G.2, Table 12)

Random init vs. k-means++ init on four datasets, $n = 10^6$, $K = 16{,}384$, 5 seeds:

- k-means++improves train MSE by about 0.09% to 0.16% on DEEP, SIFT, and SPACEV, and is neutral on SimSearchNet++.
- Init time: about **2,850 to 6,080 s** for k-means++vs. about **0.1 s** for random. Training itself takes about 22 to 42 s. So k-means++ costs roughly two orders of magnitude more than training.
- For Lloyd, the **greedy** k-means++(sklearn) significantly improves converged error. Faiss's original k-means++ has null-to-negative influence (Figure 21).

### 7.6 EMA vs. other optimizers (Appendix E, Figures 16-17)

- Compared with Adam, SparseAdam, and SGD at $T = 5$, EMA matches or beats all of them at small batch sizes. At large batch sizes, **all** gradient-based methods degrade, and EMA degrades least.
- SGD collapses above a critical learning rate. The paper's explanation: a gradient step can push a centroid outside the convex hull of its assigned points, whereas an EMA centroid is always a convex combination of data points.
- The paper states an equivalence $\eta = (1-\gamma)/2$ between EMA and SGD, following Łańcucki et al. (2020).

## 8. DINO10B Dataset (Section 1, Appendix K)

- **Content**: 10 billion DINO patch embeddings with $d = 1024$. The paper cites DINOv3 (Siméoni et al., 2025) as the feature extractor.
- **Purpose**: large-scale clustering benchmark and ANN-search benchmark.
- **Scales used**: 1M to 10B vectors. The paper clusters DINO10B into **16.7M centroids** ($k = 2^{24}$) in under one GPU-day with IVF (Table 3).
- **Appendix K details** (source media, image processing, quantization, deduplication, split, distribution) are in the truncated portion of the source, so I have not summarized them.

## 9. Limitations Stated by the Paper

1. **Dimensionality**: the scaling laws were tuned on relatively high-dimensional data. They are not optimal for very low-dimensional or tiny datasets (Figure 11, Appendix D.2). The true variable is the local intrinsic dimensionality, which is generally unknown.
2. **Epoch cap**: runs are limited to $T \le 25$.
3. **Overfitting in high dimensions**: in some synthetic high-dimensional settings, e-means's test MSE rises in later epochs and ends above Lloyd (Figure 10).
4. **Law fitted on one dataset**: the laws were fitted on DEEP. They transfer well in tests, but the paper acknowledges this is one dataset.
5. **Batch law for **$n > 2$**M**: the "divide by 8" rule is a heuristic based on throughput.
6. **Random init in main results**: k-means++ is not combined with e-means in the main experiments.

## 10. Critical Notes (My Reading)

1. **Baseline choice.** "Outperforming k-means" is measured mainly against Lloyd at a fixed 25-iteration budget, which is Faiss's default. Converged Lloyd with greedy k-means++ is a stronger baseline, and Figure 5 covers it. The advantage there is shown on three datasets only.
2. **Mixed precision in speed comparisons.** e-means runs BF16 on GPU, Flash-KMeans runs FP16, and cuML and Faiss-GPU run FP32 (Figure 4 legend). The paper shows low precision barely changes final MSE, so precision is probably not the main driver of speedup. But it is not isolated.
3. **Test-set size.** For datasets with a carved holdout, the test set is about 10,000 vectors. With $k$ up to 262,144 centroids, differences of 0.1% may be close to noise. The paired design (same test set for all methods) and medians over 10 seeds reduce this concern, but do not remove it.
4. **Minor inconsistencies.**
  - Abstract: DINO10B reaches Lloyd@25 in **2.5** epochs. Figure 1 caption: about **2** epochs.
  - Abstract: "10 to 45x." Table 4: 9.5x to 45.5x.
  - Section 4.3 says "10x faster or more" on all datasets, but Table 4 includes 9.5x (SPACEV, 1M).
5. **Dimension is missing from the law.** The authors dropped $d$ because it was unstable, yet the law is then applied to very low-dimensional data where the paper admits it is not optimal. Practitioners with low-dimensional embeddings should check regret themselves.
6. **Possible saturation at the knee** (Section 3.4 worked example). The batch knee and the step cap may coincide. If so, the "knee" might reflect a clipped step rather than a smooth loss of quality. Worth checking against Figure 2 and the code.
7. **Regime.** Under these laws, runs use few updates and large steps (Section 3.5). The benefit may come partly from averaging over large batches, so it is closer to a damped, batched Lloyd than to classic SGD. This is my reading, not a claim the paper makes.
8. **One-time cost.** The "no sweep" claim excludes the roughly 75k runs used to fit the laws. The laws are reusable, but they are not free.
9. **Multi-GPU at 1B.** The 1B speedups use 8 GPUs. The comparison basis (GPU-count matched or not) should be checked before quoting it.
10. **Prior art framing.** The paper says EMA centroids were "never compared to Lloyd." That is a claim about the literature the authors reviewed, so it is worth checking if you rely on it.

## 11. Glossary

- **Distortion / MSE**: mean squared distance from each point to its assigned centroid. The objective of k-means.
- **Lloyd's algorithm**: full-batch alternating assignment and mean update. Also called "k-means" in Faiss.
- **Mini-batch k-means**: centroid updates from random subsets of the data.
- **EMA (exponential moving average)**: running average $y \leftarrow \gamma y + (1-\gamma) x$, with step $\alpha = 1 - \gamma$.
- **Cosine annealing**: step size decreasing along half a cosine from $\alpha_0$ to $\varepsilon\alpha_0$.
- **Dead cluster**: a centroid that receives (almost) no points. Revived here by splitting a donor cluster.
- **Last-epoch mean**: recomputing each centroid as the mean of its points in the final epoch.
- **Slow EMA**: an extra, slower average of centroids, used for test MSE.
- **Knee batch size**: largest batch whose MSE is within 0.2% of the curve minimum.
- **Power law (log-linear regression)**: $y = c \prod x_i^{a_i}$, fitted as a linear regression on logs.
- **OOD / LOSO regret**: out-of-distribution and leave-one-out prediction error of a fitted law, measured against the optimal hyperparameter.
- **IVF (inverted file index)**: partitions centroids into buckets so each query searches only a few buckets.
- **BF16 / FP8 (E4M3) / INT8**: low-precision number formats used for the nearest-centroid search.
- **Epoch**: one pass over all $n$ training points.
- **Relative MSE vs Lloyd@25**: $(\text{MSE} - \text{MSE}_{\text{Lloyd}@25})/\text{MSE}_{\text{Lloyd}@25}$.

## 12. Formula Cheat Sheet

$$
\mathrm{MSE}(X,\mathcal{C}) = \frac{1}{n}\sum_{i=1}^{n}\lVert x_i - c_{a(i)}\rVert^2, \qquad a(i)=\arg\min_j \lVert x_i - c_j\rVert^2
$$

$$
N_j \leftarrow \gamma N_j + (1-\gamma)\,n_j,\qquad S_j \leftarrow \gamma S_j + (1-\gamma)\,s_j,\qquad c_j = \frac{S_j}{N_j}
$$

$$
\alpha(t) = \alpha_0\left(\varepsilon + (1-\varepsilon)\tfrac{1}{2}\bigl(1+\cos(\pi t/M)\bigr)\right),\quad \varepsilon = 0.1
$$

$$
\alpha_0 = \min\!\left(c_\alpha\, k^{a_k} B^{a_B} n^{a_n} T^{a_T},\ 1\right),\qquad (c_\alpha, a_k, a_B, a_n, a_T) = (0.824,\,-0.46,\,0.90,\,-0.45,\,-0.11)
$$

$$
B = b_c\, k^{b_k} n^{b_n} T^{b_T},\qquad (b_c, b_k, b_n, b_T) = (0.035,\,0.13,\,0.88,\,0.81)
$$

$$
\text{Relative MSE} = \frac{\mathrm{MSE} - \mathrm{MSE}_{\text{Lloyd}@25}}{\mathrm{MSE}_{\text{Lloyd}@25}}
$$

$$
\lVert c_j\rVert^2 - 2\,\hat x_i^\top \hat c_j \;=\; \lVert \hat x_i - \hat c_j\rVert^2 - \lVert \hat x_i\rVert^2
$$

## 13. Source

- Bessa, S., Mazaré, P.-E., Szilvasy, G., Touvron, H., Picard, D., Douze, M., & Jégou, H. *e-means: outperforming k-means (in one-tenth the epochs).* arXiv:2611.09501v1, 2026.
- Website: [https://e-means.github.io](https://e-means.github.io)
- Key references: Lloyd (1982); MacQueen (1967); Sculley (2010); van den Oord et al. (2017, VQ-VAE); Douze et al. (2024, Faiss); Yang et al. (2026, Flash-KMeans); Kuffo et al. (2026, SuperKMeans); Zhu et al. (2024, Staleness-Reduction); Łańcucki et al. (2020).