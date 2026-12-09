---
title: "B - Formula Sheet"
tags: [interviews, formulas, reference, math]
---

# B. Formula sheet

[Contents](../README.md) | [Previous: Interview loops and rubrics](./a_interview_loops_and_rubrics.md) | [Next: Coding exercises](./c_coding_exercises.md)

> *If you cannot write it on a whiteboard in thirty seconds, you do not own it yet.*

Dense reference for the formulas that recur across this guide. Notation: $\sigma$ is the logistic function, $\mathbb{1}[\cdot]$ the indicator, $\log$ the natural log unless stated. Each block is the form interviewers expect to see written down; derivations live in the chapters (see [Probability, statistics and experimentation](../chapters/01_probability_statistics_and_experimentation.md), [Learning to rank](../chapters/10_learning_to_rank.md), [Computational advertising](../chapters/15_computational_advertising.md) and others).

## 1. Probability, statistics and experimentation

**Confidence interval for a mean / proportion (CLT).**

$$
\bar{x} \pm z_{1-\alpha/2}\,\frac{s}{\sqrt{n}}, \qquad \hat{p} \pm z_{1-\alpha/2}\sqrt{\frac{\hat{p}(1-\hat{p})}{n}}
$$

**Difference of two means (A/B), Welch standard error.**

$$
\hat{\Delta} = \bar{x}_T - \bar{x}_C, \qquad \mathrm{SE}(\hat{\Delta}) = \sqrt{\frac{s_T^2}{n_T} + \frac{s_C^2}{n_C}}
$$

**Sample size per arm** for a two-sided test detecting absolute effect $\delta$ with power $1-\beta$ (equal arms, common variance $\sigma^2$):

$$
n = \frac{2\,(z_{1-\alpha/2} + z_{1-\beta})^2\,\sigma^2}{\delta^2} \approx \frac{16\,\sigma^2}{\delta^2} \quad (\alpha=0.05,\ 1-\beta=0.8)
$$

For a proportion, $\sigma^2 = p(1-p)$. For a relative lift $r$ on a proportion, $\delta = r\,p$, so $n \approx 16(1-p)/(r^2 p)$.

**Minimum detectable effect** given $n$ per arm: $\mathrm{MDE} = (z_{1-\alpha/2}+z_{1-\beta})\sqrt{2\sigma^2/n}$.

**Delta method** (variance of a function of an estimator):

$$
\mathrm{Var}\big(g(\hat{\theta})\big) \approx \nabla g(\theta)^\top\,\Sigma\,\nabla g(\theta)
$$

For a ratio metric $R = \bar{Y}/\bar{X}$ (e.g., CTR = clicks/impressions with user-level randomisation):

$$
\mathrm{Var}(R) \approx \frac{1}{n\,\mu_X^2}\left(\sigma_Y^2 - 2R\,\sigma_{XY} + R^2\,\sigma_X^2\right)
$$

**Relative lift variance** (delta method): $\mathrm{Var}(\bar{x}_T/\bar{x}_C) \approx \frac{1}{\mu_C^2}\mathrm{Var}(\bar{x}_T) + \frac{\mu_T^2}{\mu_C^4}\mathrm{Var}(\bar{x}_C)$.

**CUPED** with pre-period covariate $X$:

$$
Y^{\mathrm{cv}} = Y - \theta\,(X - \bar{X}), \qquad \theta = \frac{\mathrm{Cov}(X, Y)}{\mathrm{Var}(X)}, \qquad \mathrm{Var}(\bar{Y}^{\mathrm{cv}}) = \mathrm{Var}(\bar{Y})\,(1-\rho_{XY}^2)
$$

**Multiple testing.** Bonferroni: test each at $\alpha/m$. Benjamini-Hochberg: sort p-values, reject $H_{(i)}$ for all $i \le k$ where $k = \max\{i : p_{(i)} \le i\alpha/m\}$.

**Bayes' rule and Beta-Binomial conjugacy.**

$$
p(\theta \mid D) \propto p(D \mid \theta)\,p(\theta), \qquad \mathrm{Beta}(a, b) \xrightarrow{\ s \text{ successes},\ f \text{ failures}\ } \mathrm{Beta}(a+s,\ b+f)
$$

**Sample ratio mismatch** check: $\chi^2 = \sum_{g}(O_g - E_g)^2/E_g$ with $k-1$ degrees of freedom.

## 2. Information theory and contrastive learning

**Entropy, cross-entropy, KL.**

$$
H(p) = -\sum_x p(x)\log p(x), \qquad H(p, q) = -\sum_x p(x)\log q(x), \qquad D_{\mathrm{KL}}(p\,\|\,q) = H(p,q) - H(p) \ge 0
$$

**Binary cross-entropy (log loss).**

$$
\mathcal{L}_{\mathrm{BCE}} = -\frac{1}{N}\sum_i \big[y_i \log \hat{p}_i + (1-y_i)\log(1-\hat{p}_i)\big]
$$

**Softmax gradient.** For logits $z$ and target one-hot $y$: $\partial \mathcal{L}_{\mathrm{CE}}/\partial z = \mathrm{softmax}(z) - y$.

**Mutual information.** $I(X;Y) = D_{\mathrm{KL}}\big(p(x,y)\,\|\,p(x)p(y)\big) = H(X) - H(X\mid Y)$.

**InfoNCE** with query $q$, positive $d^+$, negatives $\{d_j\}$, temperature $\tau$:

$$
\mathcal{L}_{\mathrm{InfoNCE}} = -\log \frac{\exp(s(q, d^+)/\tau)}{\exp(s(q,d^+)/\tau) + \sum_{j=1}^{K}\exp(s(q,d_j)/\tau)}, \qquad I(q; d) \ge \log(K+1) - \mathcal{L}_{\mathrm{InfoNCE}}
$$

**logQ (sampling-bias) correction** for in-batch negatives drawn with probability $Q(d)$ proportional to item frequency:

$$
s^{c}(q, d_j) = \frac{s(q, d_j)}{\tau} - \log Q(d_j)
$$

Apply to every logit in the softmax (positive included, for consistency with the sampled-softmax derivation; many implementations apply it to all in-batch columns). This recovers an estimate of the full-softmax gradient and removes the popularity penalty in-batch sampling imposes.

**Sampled softmax** (general): logits corrected by $-\log Q(j)$ make the sampled loss an asymptotically unbiased estimator of the full-softmax gradient.

**Temperature scaling.** $\hat{p} = \mathrm{softmax}(z/T)$; lower $\tau$ sharpens and concentrates gradient on hard negatives.

## 3. Retrieval and indexing

**TF-IDF.** $w_{t,d} = \mathrm{tf}_{t,d}\cdot \log\frac{N}{\mathrm{df}_t}$.

**BM25.**

$$
\mathrm{BM25}(q, d) = \sum_{t \in q} \mathrm{IDF}(t)\cdot \frac{f(t,d)\,(k_1+1)}{f(t,d) + k_1\left(1 - b + b\,\frac{\lvert d\rvert}{\mathrm{avgdl}}\right)}, \qquad \mathrm{IDF}(t) = \log\left(1 + \frac{N - n_t + 0.5}{n_t + 0.5}\right)
$$

Typical $k_1 \in [1.2, 2.0]$, $b = 0.75$.

**Cosine similarity and its relation to L2.**

$$
\cos(u, v) = \frac{u^\top v}{\lVert u\rVert\,\lVert v\rVert}, \qquad \lVert u - v\rVert^2 = 2 - 2\cos(u,v) \ \text{ for unit vectors}
$$

**MIPS to NN reduction** (augment with $M = \max_i\lVert x_i\rVert$): $\tilde{x} = [x;\ \sqrt{M^2 - \lVert x\rVert^2}]$, $\tilde{q} = [q;\ 0]$, then $\arg\min\lVert\tilde{q}-\tilde{x}\rVert = \arg\max q^\top x$.

**Memory footprint.**

$$
\text{Flat float32: } 4\,N\,d \ \text{bytes}, \qquad \text{PQ with } m \text{ subspaces}, 2^{b} \text{ centroids: } \frac{N\,m\,b}{8} + 4\,m\,2^{b}\,\frac{d}{m} \ \text{bytes}
$$

Example: $N=10^9$, $d=128$: flat is 512 GB; PQ with $m=16$, $b=8$ is 16 GB of codes plus a negligible 128 KB codebook.

**PQ asymmetric distance computation (ADC).** Precompute per query a table $T_j[c] = \lVert q^{(j)} - C_j[c]\rVert^2$, then

$$
\hat{d}(q, x)^2 = \sum_{j=1}^{m} T_j\big[\mathrm{code}_j(x)\big]
$$

**IVF cost per query** $\approx n_{\mathrm{list}}\cdot d + n_{\mathrm{probe}}\cdot\frac{N}{n_{\mathrm{list}}}\cdot c_{\mathrm{code}}$; minimised near $n_{\mathrm{list}} \propto \sqrt{N}$.

**HNSW.** Layer assignment $\ell = \lfloor -\ln(U)\cdot m_L \rfloor$, $U\sim\mathrm{Uniform}(0,1)$, $m_L = 1/\ln M$; expected search complexity $O(\log N)$.

**Recall@k (retrieval vs exact).** $\mathrm{Recall@}k = \lvert \mathrm{ANN}_k \cap \mathrm{Exact}_k\rvert / k$.

**Reciprocal Rank Fusion.** $\mathrm{RRF}(d) = \sum_{r \in R} \frac{1}{k + \mathrm{rank}_r(d)}$, $k \approx 60$.

## 4. Ranking metrics

**DCG and NDCG at cutoff $k$** (exponential gain form):

$$
\mathrm{DCG@}k = \sum_{i=1}^{k}\frac{2^{rel_i} - 1}{\log_2(i+1)}, \qquad \mathrm{NDCG@}k = \frac{\mathrm{DCG@}k}{\mathrm{IDCG@}k}
$$

The linear-gain variant uses $rel_i$ in the numerator; state which you use.

**Mean reciprocal rank.** $\mathrm{MRR} = \frac{1}{\lvert Q\rvert}\sum_{q}\frac{1}{\mathrm{rank}_q}$, where $\mathrm{rank}_q$ is the position of the first relevant item ($1/\mathrm{rank}=0$ if none in the list).

**Average precision and MAP.**

$$
\mathrm{AP} = \frac{1}{R}\sum_{k=1}^{n} P@k \cdot \mathrm{rel}_k, \qquad \mathrm{MAP} = \frac{1}{\lvert Q\rvert}\sum_q \mathrm{AP}_q
$$

with $R$ the total number of relevant items.

**AUC as the Mann-Whitney statistic.** With $n_+$ positives and $n_-$ negatives, and $\mathrm{rank}_i$ the ascending rank of score $i$ among all (average ranks for ties):

$$
\mathrm{AUC} = P(s^+ > s^-) = \frac{\sum_{i \in +}\mathrm{rank}_i - \frac{n_+(n_+ + 1)}{2}}{n_+\,n_-}
$$

**Group AUC** (per user $u$, weighted by impressions or clicks $w_u$, users with only one class excluded):

$$
\mathrm{GAUC} = \frac{\sum_u w_u\,\mathrm{AUC}_u}{\sum_u w_u}
$$

**Precision and recall at $k$.** $P@k = \frac{\#\text{rel in top }k}{k}$, $R@k = \frac{\#\text{rel in top }k}{\#\text{rel}}$.

**Expected reciprocal rank** (cascade): $\mathrm{ERR} = \sum_{r}\frac{1}{r}R_r\prod_{i<r}(1-R_i)$, $R_i = \frac{2^{g_i}-1}{2^{g_{\max}}}$.

## 5. Learning to rank

**RankNet** pairwise probability and loss for pair $(i, j)$ with $S_{ij}\in\{-1,0,1\}$:

$$
P_{ij} = \sigma\big(\sigma_0 (s_i - s_j)\big), \qquad \mathcal{L}_{ij} = \tfrac{1}{2}(1 - S_{ij})\,\sigma_0(s_i - s_j) + \log\big(1 + e^{-\sigma_0(s_i - s_j)}\big)
$$

For $i \succ j$ ($S_{ij}=1$): $\mathcal{L}_{ij} = \log(1 + e^{-\sigma_0(s_i - s_j)})$.

**LambdaRank lambda** for $i \succ j$:

$$
\lambda_{ij} = \frac{-\sigma_0}{1 + e^{\sigma_0(s_i - s_j)}}\,\big\lvert\Delta \mathrm{NDCG}_{ij}\big\rvert, \qquad \lambda_i = \sum_{j: i\succ j}\lambda_{ij} - \sum_{j: j\succ i}\lambda_{ji}
$$

where $\Delta\mathrm{NDCG}_{ij}$ is the change in NDCG from swapping $i$ and $j$. Gradient descent updates $s_i \leftarrow s_i - \eta\,\lambda_i$ (so a negative $\lambda_i$ pushes $s_i$ up).

**ListNet** (top-one): $\mathcal{L} = -\sum_i \mathrm{softmax}(y)_i\log\mathrm{softmax}(s)_i$.

**Position-bias IPS** for click-based LTR with examination propensity $p_k$ at rank $k$: $\hat{\mathcal{L}} = \sum_{\text{clicked } i}\frac{\ell(s_i)}{p_{k_i}}$.

## 6. CTR prediction

**Logistic regression.** $\hat{p} = \sigma(w^\top x + b)$.

**Factorization machine** and the $O(kn)$ identity:

$$
\hat{y} = w_0 + \sum_i w_i x_i + \sum_{i<j}\langle v_i, v_j\rangle x_i x_j, \qquad \sum_{i<j}\langle v_i, v_j\rangle x_i x_j = \frac{1}{2}\sum_{f=1}^{k}\left[\Big(\sum_i v_{i,f}x_i\Big)^2 - \sum_i v_{i,f}^2 x_i^2\right]
$$

**DCN-v2 cross layer.**

$$
x_{l+1} = x_0 \odot \big(W_l\,x_l + b_l\big) + x_l
$$

Low-rank variant: $W_l \approx U_l V_l^\top$ with $U_l, V_l \in \mathbb{R}^{d\times r}$.

**DIN attention pooling.** $v_U = \sum_{j} a(e_j, e_A)\,e_j$, with $a(\cdot)$ an MLP over $[e_j, e_A, e_j - e_A, e_j \odot e_A]$ (no softmax normalisation in the original).

**Negative downsampling recalibration.** If negatives are kept with rate $w$ (positives all kept), the model predicts $p'$; the calibrated probability is

$$
p = \frac{p'}{p' + \frac{1 - p'}{w}}
$$

Equivalently, in logit space: $\mathrm{logit}(p) = \mathrm{logit}(p') + \log w$.

**Normalized entropy** (log loss normalised by the entropy of the background CTR $\bar{p}$):

$$
\mathrm{NE} = \frac{-\frac{1}{N}\sum_i\big[y_i\log\hat{p}_i + (1-y_i)\log(1-\hat{p}_i)\big]}{-\big[\bar{p}\log\bar{p} + (1-\bar{p})\log(1-\bar{p})\big]}
$$

**Calibration.** Expected calibration error $\mathrm{ECE} = \sum_b \frac{n_b}{N}\lvert\bar{y}_b - \bar{p}_b\rvert$; aggregate ratio $\sum\hat{p}_i/\sum y_i$ should be $\approx 1$. Platt scaling: $p = \sigma(a\,s + c)$.

**Hashing trick collision rate.** With $n$ features hashed into $m$ buckets, expected fraction of features in collision $\approx 1 - e^{-n/m}$.

## 7. CVR and multi-task

**ESMM** (entire space): $p_{\mathrm{CTCVR}} = p_{\mathrm{CTR}}\cdot p_{\mathrm{CVR}}$, trained on all impressions:

$$
\mathcal{L}_{\mathrm{ESMM}} = \sum_{i}\ell\big(y_i^{\mathrm{click}},\ p_{\mathrm{CTR}}(x_i)\big) + \sum_i\ell\big(y_i^{\mathrm{click}}\,y_i^{\mathrm{conv}},\ p_{\mathrm{CTR}}(x_i)\,p_{\mathrm{CVR}}(x_i)\big)
$$

**IPS for selection bias** (CVR trained on clicked samples $\mathcal{O}$ with propensity $\hat{o}_i = p_{\mathrm{CTR}}$):

$$
\mathcal{L}_{\mathrm{IPS}} = \frac{1}{\lvert\mathcal{D}\rvert}\sum_{i \in \mathcal{O}}\frac{\ell(y_i^{\mathrm{conv}},\ \hat{p}_i)}{\hat{o}_i}
$$

**Doubly robust.** $\mathcal{L}_{\mathrm{DR}} = \frac{1}{\lvert\mathcal{D}\rvert}\sum_{i\in\mathcal{D}}\Big[\hat{e}_i + \frac{o_i(e_i - \hat{e}_i)}{\hat{o}_i}\Big]$, where $e_i$ is the observed error and $\hat{e}_i$ the imputed error.

**MMoE gate.** $y^k = h^k\Big(\sum_{e} g^k(x)_e\,f_e(x)\Big)$, $g^k(x) = \mathrm{softmax}(W_g^k x)$.

**Uncertainty weighting** (homoscedastic): $\mathcal{L} = \sum_t \frac{1}{2\sigma_t^2}\mathcal{L}_t + \log\sigma_t$.

## 8. Ads and auctions

**Expected CPM.**

$$
\mathrm{eCPM} = 1000 \times \mathrm{bid}_{\mathrm{CPC}} \times \mathrm{pCTR} = 1000 \times \mathrm{bid}_{\mathrm{CPA}} \times \mathrm{pCTR} \times \mathrm{pCVR}
$$

**GSP price** for slot $k$ (ranked by $b_i q_i$, quality $q_i$ e.g. pCTR):

$$
p_k = \frac{b_{k+1}\,q_{k+1}}{q_k} \quad (+\ \text{a minimum increment})
$$

**VCG payment** for bidder $i$: the externality imposed on others,

$$
p_i = \sum_{j \ne i} v_j\big(o^*_{-i}\big) - \sum_{j\ne i} v_j\big(o^*\big)
$$

For position auctions with CTRs $\alpha_1 \ge \alpha_2 \ge \dots$ (per-impression payment of slot $k$): $P_k^{\mathrm{VCG}} = \sum_{j > k}(\alpha_{j-1} - \alpha_j)\,b_j$; VCG revenue $\le$ GSP revenue in every locally envy-free equilibrium, with equality at the bidder-optimal one.

**Myerson reserve** (i.i.d. regular values, distribution $F$, density $f$): $r^*$ solves $r^* - \frac{1 - F(r^*)}{f(r^*)} = 0$.

**Optimal bid under a budget** (Lagrangian dual). Maximise surplus $\sum_t (v_t - c_t)\,x_t$ subject to $\sum_t c_t x_t \le B$ in repeated second-price auctions ($c_t$ = price paid if won). Relaxing the budget with multiplier $\lambda \ge 0$, win iff $v_t - (1+\lambda)c_t > 0$, so

$$
b_t^* = \frac{v_t}{1 + \lambda^*}, \qquad \lambda^* = \arg\min_{\lambda \ge 0}\ \lambda B + \sum_t \big(v_t - (1+\lambda)\,c_t\big)^+
$$

For a value maximiser (objective $\sum_t v_t x_t$) the same argument gives $b_t^* = v_t/\lambda^*$. In practice $\lambda$ is updated online by projected dual descent on spend error, $\lambda \leftarrow \max\big(0,\ \lambda + \eta\,(\text{spend}_t - B/T)\big)$; the pacing multiplier is $\alpha = 1/(1+\lambda) \in (0, 1]$.

**Target CPA bidding.** $b = \mathrm{tCPA}\times\mathrm{pCVR}$ (per click) or $\mathrm{tCPA}\times\mathrm{pCTR}\times\mathrm{pCVR}$ (per impression).

**Bid shading** in first-price: $b^* = \arg\max_b (v - b)\,G(b)$, where $G$ is the distribution of the highest competing bid; FOC $b^* = v - G(b^*)/g(b^*)$.

## 9. Bandits and exploration

**UCB1.**

$$
a_t = \arg\max_a\ \bar{\mu}_a + \sqrt{\frac{2\ln t}{n_a}}
$$

**Thompson sampling (Bernoulli).** Prior $\mathrm{Beta}(\alpha_a, \beta_a)$; sample $\theta_a \sim \mathrm{Beta}(\alpha_a + s_a,\ \beta_a + f_a)$; play $\arg\max_a \theta_a$.

**LinUCB.** $a_t = \arg\max_a\ x_{a}^\top\hat{\theta}_a + \alpha\sqrt{x_a^\top A_a^{-1}x_a}$, $A_a = I + \sum x x^\top$, $\hat\theta_a = A_a^{-1}b_a$.

**Regret.** $R_T = T\mu^* - \sum_t \mu_{a_t}$; UCB1 and TS achieve $O\big(\sum_{a}\frac{\ln T}{\Delta_a}\big)$.

**Off-policy IPS estimator.** $\hat{V}(\pi) = \frac{1}{n}\sum_i \frac{\pi(a_i\mid x_i)}{\mu(a_i\mid x_i)}\,r_i$; SNIPS divides by $\sum_i \pi/\mu$ instead of $n$.

## 10. Transformers and LLMs

**Scaled dot-product attention.**

$$
\mathrm{Attn}(Q, K, V) = \mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)V, \qquad M_{ij} = \begin{cases}0 & j \le i\\ -\infty & j > i\end{cases}
$$

**RoPE.** For each pair of dimensions $(2i, 2i+1)$ at position $m$, with $\theta_i = 10000^{-2i/d}$:

$$
\begin{pmatrix} x'_{2i}\\ x'_{2i+1}\end{pmatrix} = \begin{pmatrix}\cos m\theta_i & -\sin m\theta_i\\ \sin m\theta_i & \cos m\theta_i\end{pmatrix}\begin{pmatrix} x_{2i}\\ x_{2i+1}\end{pmatrix}, \qquad \langle R_m q, R_n k\rangle = \langle q, R_{n-m}k\rangle
$$

**Parameter count** (decoder, standard 4x MLP, ignoring embeddings and norms):

$$
P \approx 12\,L\,d^2 \quad (4d^2 \text{ attention} + 8d^2 \text{ MLP per layer})
$$

Gated MLP (SwiGLU) with hidden $\tfrac{8}{3}d$ keeps $\approx 12 L d^2$. Embeddings add $V d$.

**KV cache size.**

$$
\text{bytes} = 2 \times L \times n_{\mathrm{kv}} \times d_{\mathrm{head}} \times T \times B \times \text{bytes per element}
$$

Example: $L=32$, $n_{\mathrm{kv}}=8$ (GQA), $d_{\mathrm{head}}=128$, $T=8192$, $B=1$, fp16: $2\cdot32\cdot8\cdot128\cdot8192\cdot2 \approx 1.07$ GB.

**Training compute.** $C \approx 6\,N\,D$ FLOPs ($2ND$ forward, $4ND$ backward). Inference $\approx 2N$ FLOPs per token (plus attention $\approx 2\cdot 2 L\, T\, d$ per token for context length $T$).

**Chinchilla scaling.**

$$
L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}}, \qquad \text{compute-optimal: } N^* \propto C^{a},\ D^* \propto C^{b},\ a \approx b \approx 0.5,\ D^* \approx 20\,N^*
$$

**Perplexity.** $\mathrm{PPL} = \exp\big(-\frac{1}{T}\sum_t\log p(x_t\mid x_{<t})\big)$.

**LoRA.** $W = W_0 + \frac{\alpha}{r}BA$, $B\in\mathbb{R}^{d\times r}$, $A\in\mathbb{R}^{r\times k}$; trainable params $r(d+k)$.

**Adam.** $m_t = \beta_1 m_{t-1} + (1-\beta_1)g_t$, $v_t = \beta_2 v_{t-1} + (1-\beta_2)g_t^2$, $\theta_t = \theta_{t-1} - \eta\,\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}$ with $\hat m_t = m_t/(1-\beta_1^t)$, $\hat v_t = v_t/(1-\beta_2^t)$. AdamW adds decoupled $-\eta\lambda\theta_{t-1}$.

**Training memory (mixed precision, Adam).** $\approx 16$ bytes/param (fp16 weights 2 + fp16 grads 2 + fp32 master 4 + Adam moments 8), excluding activations.

## 11. Alignment

**Bradley-Terry preference model** (reward model loss):

$$
P(y_w \succ y_l \mid x) = \sigma\big(r(x, y_w) - r(x, y_l)\big), \qquad \mathcal{L}_{\mathrm{RM}} = -\mathbb{E}\log\sigma\big(r(x,y_w) - r(x,y_l)\big)
$$

**KL-regularised RL objective.**

$$
\max_\pi\ \mathbb{E}_{x, y\sim\pi}\big[r(x,y)\big] - \beta\,D_{\mathrm{KL}}\big(\pi(\cdot\mid x)\,\|\,\pi_{\mathrm{ref}}(\cdot\mid x)\big), \qquad \pi^*(y\mid x) \propto \pi_{\mathrm{ref}}(y\mid x)\exp\big(r(x,y)/\beta\big)
$$

**DPO loss.**

$$
\mathcal{L}_{\mathrm{DPO}} = -\mathbb{E}\left[\log\sigma\left(\beta\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)} - \beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}\right)\right]
$$

**PPO clipped surrogate** with ratio $\rho_t = \pi_\theta(a_t\mid s_t)/\pi_{\theta_{\mathrm{old}}}(a_t\mid s_t)$:

$$
\mathcal{L}^{\mathrm{CLIP}} = \mathbb{E}_t\Big[\min\big(\rho_t\,\hat{A}_t,\ \mathrm{clip}(\rho_t, 1-\epsilon, 1+\epsilon)\,\hat{A}_t\big)\Big]
$$

**GAE.** $\hat{A}_t = \sum_{l\ge 0}(\gamma\lambda)^l\,\delta_{t+l}$, $\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$.

**GRPO group-relative advantage** for $G$ sampled responses with rewards $r_1,\dots,r_G$ to the same prompt:

$$
\hat{A}_i = \frac{r_i - \mathrm{mean}(r_{1:G})}{\mathrm{std}(r_{1:G})}
$$

used in the PPO-style clipped objective (no value network), with a KL penalty to the reference policy.

## 12. Serving and systems

**Little's law.** $L = \lambda W$ (items in system = arrival rate × time in system). Concurrency needed $= \mathrm{QPS}\times\mathrm{latency}$.

**Utilisation and queueing (M/M/1).** $\rho = \lambda/\mu$, mean time in system $W = \frac{1}{\mu - \lambda}$; latency explodes as $\rho \to 1$.

**Arithmetic intensity and roofline.**

$$
I = \frac{\text{FLOPs}}{\text{bytes moved}}, \qquad \text{attainable FLOP/s} = \min\big(\text{peak FLOP/s},\ I \times \text{memory bandwidth}\big)
$$

Decode at batch $B$ for a matmul with weights $d\times d$ in fp16: $I \approx \frac{2Bd^2}{2d^2} = B$ FLOPs/byte; memory-bound until $B$ exceeds peak/bandwidth (hundreds on modern accelerators).

**Decode latency floor.** $t_{\mathrm{token}} \gtrsim \frac{\text{model bytes} + \text{KV bytes}}{\text{memory bandwidth}}$.

**Speculative decoding.** With per-token acceptance rate $\alpha$ and $\gamma$ drafted tokens, expected tokens per target forward pass:

$$
\mathbb{E}[\text{tokens}] = \frac{1 - \alpha^{\gamma+1}}{1 - \alpha}
$$

Speedup $\approx \frac{1-\alpha^{\gamma+1}}{(1-\alpha)(\gamma c + 1)}$, with $c$ the draft-to-target cost ratio.

**Tail latency fan-out.** With $n$ parallel shards each exceeding latency $t$ with probability $p$: $P(\text{request} > t) = 1 - (1-p)^n$.

**Availability in series / parallel.** Series $A = \prod_i A_i$; redundant replicas $A = 1 - \prod_i(1 - A_i)$.

**Quantisation (symmetric int8).** $s = \max\lvert x\rvert/127$, $q = \mathrm{round}(x/s)$, $\hat{x} = s\,q$.
