**Paper:** Gupta, Mohan, Kumar, Chitale, Begwani, Singh, Varma (Microsoft AI, India). *HARNESS-LM: A Three-Phase Training Recipe for Harnessing SLMs in Sponsored Search Retrieval.* arXiv:2605.23572v1 [cs.IR], 22 May 2026.

> [!abstract] TL;DR
> **HARNESS-LM (HLM)** transfers a large SLM-based retriever (Qwen3-Embedding 4B/8B) into a compact online query encoder (0.19B to 0.6B) for Bing Ads sponsored search, while keeping the large document encoder frozen for offline indexing.
>
> - **Phase 1 (Teacher):** train a strong dual encoder, possibly with oracle features.
> - **Phase 2 (Alignment):** train a small query encoder with an unsupervised **L2 loss** to match the teacher's query embeddings. Optionally prune layers and FFN units progressively, re-aligning after each step.
> - **Phase 3 (Contrastive Refinement):** fine-tune the aligned query encoder with a supervised contrastive loss, with the teacher document encoder frozen.
> - Reported results: the 4-layer, 190M model keeps P@100 at 63.1 (vs 64.8 for the 8B teacher), with 27x lower query-encoder latency and 20x higher throughput on A100. An online A/B test on Bing Ads gave +1.0% revenue and about +0.4% clicks.

## 0. Legend

- **[Paper]**: stated in the paper (section, table, figure, or equation cited)
- **[Std]**: standard background, added for context
- **[My calc]**: arithmetic I did from the paper's numbers
- **[My reading]**: my interpretation, not a claim the paper makes

## 1. Problem Setup

### 1.1 Why sponsored search is different [Paper, Sec. 1]

- Sponsored search ranks paid ads (Ads) next to organic results. A **first-stage retriever** picks a small set of ads from a very large corpus (here, 47M ads).
- The retriever is a **dual encoder**: documents are embedded offline and stored in an ANN index (DiskANN). Only the **query encoder** runs online, once per query.
- The latency budget is strict (under 15 ms at web scale) [Paper, Sec. 1].

### 1.2 The central asymmetry [Paper, Sec. 1-2]


| Side             | Runs when            | Can afford    | Constraint                        |
| ---------------- | -------------------- | ------------- | --------------------------------- |
| Document encoder | Offline, once per ad | Large (4B/8B) | Index build cost                  |
| Query encoder    | Online, every query  | Small         | Latency, throughput, GPU/CPU cost |


The paper's central idea: **decouple offline representation quality from online serving efficiency.** Keep the best document space and make only the query side compact.

### 1.3 Why naive asymmetric training is hard [Paper, Sec. 2.2, 3.4]

Fine-tuning a small query encoder and a large document encoder together must learn three things at once:

1. Domain adaptation (sponsored search relevance)
2. Representation transfer (matching a strong teacher space)
3. Cross-tower compatibility (query and doc spaces must agree)

HLM splits these into separate stages.

## 2. The Method

### 2.1 Notation [Paper, Sec. 2]

- $f_Q$, $f_D$: query and document encoders. Embeddings are unit-normalized to $d$ dimensions. [Paper, footnote 3]
- Score: $s(q,d) = \langle f_Q(q), f_D(d) \rangle$
- Teacher encoders: $f_Q^T$, $f_D^T$. Student query encoder: $f_Q^S$.

### 2.2 Phase 1: Teacher [Paper, Sec. 2.1]

**Purpose:** measure how much quality is available if deployment constraints are relaxed. It also defines the target for Phases 2 and 3.

**Two axes to relax:**

1. **Model scale.** Larger backbones (Qwen3-Embedding 4B or 8B). A larger document encoder is easier to justify, since it runs offline.
2. **Feature richness.** "Oracle" features, such as GPT-generated query rewrites, intent explanations, and web-search titles (example in Appendix A). These are not available online, so such models are teachers only.

**Training objective** (Qwen3-Embedding contrastive loss, a modified InfoNCE):

$$
\mathcal{L}_{\text{Qwen}}(i) = -\log \frac{\exp\big(s(q_i, d_i^+)/\tau\big)}{\exp\big(s(q_i, d_i^+)/\tau\big) + \sum_{u \in \mathcal{N}_i} \exp(s_u/\tau)}
$$

Here $\mathcal{N}_i$ is the set of **valid negatives after false-negative masking**. It includes:

- in-batch query-document negatives
- mined hard negatives
- same-tower query-query and document-document negatives [Paper, Eq. 1; Sam-ToNe, ref 16]

Vanilla InfoNCE uses only in-batch negatives. The Qwen3 version is stronger, as the ablation in Section 4.1 shows.

### 2.3 Phase 2: Alignment [Paper, Sec. 2.2]

**Goal:** train a student query encoder $f_Q^S$ that can replace the teacher query encoder $f_Q^T$ at serving time, while still retrieving against the **teacher's frozen document embeddings** $f_D^T$.

**Loss (the paper's main contribution):**

$$
\mathcal{L}_{\text{align}}(f_Q^S) = \sum_{i=1}^{N} \big\lVert f_Q^S(q_i) - f_Q^T(q_i) \big\rVert_2^2
$$

- The alignment corpus $\mathcal{A}$ has 2B query texts [Paper, Sec. 3]. It is unlabeled, so no query-document pairs are needed.
- The teacher query encoder is frozen. Only the student is updated.
- Scoring at serving time: $s_{\text{align}}(q,d) = \langle f_Q^S(q), f_D^T(d) \rangle$.

**Equivalence with cosine [My calc]:** for unit-norm vectors,

$$
\lVert a - b\rVert_2^2 = 2 - 2\langle a, b\rangle
$$

So minimizing the L2 alignment loss is the same as **maximizing cosine similarity** between student and teacher query embeddings. The paper does not state this, but it explains why the loss is simple and stable.

**Why L2 beat the alternatives** [Paper, Sec. 3.2, Table 5, App. B]:

- **KL contrastive distillation** (KaLM-Embedding-V2): matches softened teacher score distributions over a candidate set. Gap 5.8.
- **Kernel matrix alignment** (KUEA): matches pairwise query similarity structure. Gap 3.7. It only constrains similarities, so its solution is identifiable only up to an orthogonal rotation. The paper fixes this with a Procrustes rotation estimated on validation queries.
- **Random initialization**: gap 2.7 (with the same L2 loss).
- **L2 (chosen)**: gap 0.5 with a pretrained student.

The paper's explanation: embedding-level supervision is "denser and more faithful" than matching softened scores or pairwise structure, and it keeps compatibility with the frozen document encoder directly.

**Key implementation details:**

- Student input has **no prompt**. The teacher keeps its prompt, but prompts gave no benefit in alignment (Table 5).
- The alignment corpus was mixed 50/50 with public multilingual text (HPLT 3.0) to avoid losing general embedding quality (Section 4.2 below).

### 2.4 Optional: Progressive Prune-and-Align [Paper, Sec. 2.2.1, Algorithms 1-2]

**Why:** measure how far the query encoder can be compressed, and trace the quality-latency frontier.

**Pruning type:** structured, not unstructured sparsity. Entire layers and FFN units are removed, which gives dense smaller models that run faster on real hardware [Paper, Sec. 1].

**Stage 1: layer pruning (depth).** For each layer $\ell$, compute an importance score from calibration data $C$:

$$
I_{\text{layer}}(\ell) = \mathbb{E}_{x \sim C}\left[\frac{\lVert h_\ell^{\text{out}}(x) \rVert_2}{\lVert h_\ell^{\text{in}}(x) \rVert_2}\right]
$$

- Because of the residual connection, $h^{\text{out}}_\ell = h^{\text{in}}_\ell + F_\ell(h^{\text{in}}_\ell)$. A ratio near 1 means the layer changes the representation little, so it is a removal candidate [Paper, footnote 4].
- Keep the top $K_L$ layers, in their original order.

**Stage 2: FFN pruning (width).** For each retained layer and FFN unit $j$, with a SwiGLU FFN:

$$
I_{\text{ffn}}(\ell, j) = \mathbb{E}_{x \sim C}\Big[\sigma(W_\ell^g h_\ell(x))_j \cdot (W_\ell^u h_\ell(x))_j\Big], \qquad \sigma = \text{SiLU}
$$

- Keep the top $K_F$ units by score. Remove the matching rows of $W^g$ and $W^u$, and the matching columns of $W^d$.

**Progressive pipeline (Algorithm 2):** start from the aligned 0.6B model (28 layers). Prune to 14, then 7, then 4, then 2 layers, reducing FFN width at each step. **After each step, re-align** to the teacher query encoder with the same L2 loss.

**Why progressive:** pruning directly to 4 layers and then aligning gives P@100 **50.2**. Pruning progressively and re-aligning gives **60.4** for the same architecture (Table 6). The paper's reading: aligned checkpoints stay close to the original model, which is a better starting point than a heavily damaged one.

### 2.5 Phase 3: Contrastive Refinement (CR) [Paper, Sec. 2.3]

- Start from the aligned student query encoder.
- **Freeze the teacher document encoder.**
- Continue training only the query encoder with supervised query-document pairs, using the Qwen3 contrastive loss (Eq. 1).
- No retrieval prompt is used, to match the aligned model.

**Claimed roles** [Paper, Sec. 2.3, 3.4]: alignment transfers **compatibility**, and CR recovers **discrimination** (margins between positives and hard negatives).

### 2.6 Full recipe (Algorithm 3)

1. **Phase 1:** train teacher $(f_Q^T, f_D^T)$ with supervised CL (Eq. 1).
2. **Phase 2:** initialize $f_Q^S$ from a pretrained SLM checkpoint. Align to $f_Q^T$ with L2 on $\mathcal{A}$. Optionally prune and re-align (Algorithm 2).
3. **Phase 3:** freeze $f_D^T$. Run supervised CL on $f_Q^S$ with $\mathcal{D}_{\text{sup}}$.
4. Deploy $(\hat f_Q^S, f_D^T)$: the student runs online, and the teacher document index is built offline.

## 3. Experimental Setup [Paper, Sec. 3]

### 3.1 Data


| Use                                 | Data                          | Size                                        |
| ----------------------------------- | ----------------------------- | ------------------------------------------- |
| Phase 1 and Phase 3 (supervised CL) | Bing Ads query-document pairs | 250M pairs                                  |
| Phase 2 (alignment)                 | Unlabeled query texts         | 2B queries                                  |
| Public mix (ablation)               | HPLT 3.0 multilingual text    | 50/50 with Ads queries                      |
| Evaluation                          | Internal Bing Ads benchmark   | 230K queries, 160+ countries, 50+ languages |
| Retrieval corpus                    | Ads index                     | 47M ads                                     |


- Hard negatives: documents with relevance score in (0.2, 0.5] are hard negatives. Scores above 0.5 are positives. Labels come from a "high-quality relevance model" [Paper, Sec. 3].
- Queries are sampled across head, torso, and tail deciles.

### 3.2 Metric

- **P@100:** fraction of the top-100 retrieved ads (inner-product search, DiskANN) that the relevance model predicts as relevant [Paper, Sec. 3].

### 3.3 Compute

- Teacher (Phase 1): 16 NVIDIA A100 80GB GPUs.
- Phases 2 and 3: 16 NVIDIA A100 40GB GPUs.
- Latency and throughput: NVIDIA A100 GPU [Paper, Table 9].

### 3.4 Training settings [Paper, Sec. 3]

- Adam optimizer. Learning rate warmed up linearly over the first 10% of data, then linearly decayed. Peak LR chosen by hyperparameter search (values not given).
- Batch size chosen to maximize GPU utilization (values mostly not given).
- Embedding dimension $d = 128$ by default, for the performance-latency trade-off. Matryoshka Representation Learning (MRL) truncation is used to get smaller dimensions [Paper, footnote 7, Sec. 3.1].
- Default prompt in the teacher: `"Given a web search query, retrieve relevant passages that answer the query.\n {user query:}"`.

### 3.5 Backbone

Qwen3-Embedding at 0.6B, 4B, and 8B. Chosen because it spans sizes, does well on MMTEB, and supports MRL [Paper, Sec. 3].

## 4. Results

### 4.1 Teacher analysis (Section 3.1)

**Model scale and fine-tuning (Table 1, P@100):**


| Model           | Setting    | P@100    |
| --------------- | ---------- | -------- |
| Qwen3-0.6B–0.6B | FFT        | 58.1     |
| Qwen3-0.6B–0.6B | LoRA r=64  | 47.6     |
| Qwen3-0.6B–0.6B | LoRA r=128 | 48.2     |
| Qwen3-4B–4B     | LoRA r=16  | 60.2     |
| Qwen3-4B–4B     | LoRA r=32  | 61.5     |
| Qwen3-4B–4B     | LoRA r=128 | **62.4** |
| Qwen3-4B–4B     | FFT        | 56.4     |
| Qwen3-8B–8B     | LoRA r=256 | **64.8** |


- FFT (56.4) underperforms LoRA (62.4) at 4B. The paper attributes this to overfitting and to smaller batches (32 to 8) caused by memory limits, which reduce in-batch negatives [Paper, Sec. 3.1].
- Scaling 0.6B to 4B and 8B gives roughly 4 to 7 points. [My calc: 62.4 − 58.1 = 4.3; 64.8 − 58.1 = 6.7]

**Embedding dimension (Table 2):**


| Model | Setting    | d=128 | Larger d      |
| ----- | ---------- | ----- | ------------- |
| 4B    | Zero-shot  | 36.1  | 49.3 (d=2560) |
| 8B    | Zero-shot  | 38.5  | 50.0 (d=4096) |
| 4B    | LoRA r=128 | 62.4  | 66.8 (d=2560) |
| 8B    | LoRA r=256 | 64.8  | 67.8 (d=4096) |


- Fine-tuning shrinks the cost of a small embedding. [My calc: zero-shot gap is 13.2 points, LoRA gap is 4.4 points at 4B, as stated in the paper.]
- For fine-tuned models, gains saturate beyond d=2048. [Paper]
- [My calc] At d=128, the 4B LoRA model keeps 62.4 / 66.8 = **93.4%** of its d=2560 score, at about 5% of the embedding storage.
- [My calc] Index storage for 47M ads at d=128 in fp32 is about 47M × 128 × 4 B ≈ **24 GB**, versus about 480 GB at d=2560. The paper does not state the index precision, so this assumes fp32.

**Hard negatives (4B LoRA r=128):**

- 0 → 1 hard negative: 59.2 → 62.4 (+3.2)
- 1 → 5 hard negatives: 62.4 → 62.5 (+0.1). The paper's explanation: a few informative negatives are enough, and more negatives shrink the effective batch (32 to 12).

**Ablations (on Qwen3-0.6B, Table 3):**


| Ablation          | Setting                           | P@100                   |
| ----------------- | --------------------------------- | ----------------------- |
| Prompt, zero-shot | No prompt / with prompt           | 29.5 / 31.9 (+2.4)      |
| Prompt, FFT       | No prompt / with prompt           | 55.6 / 58.1 (+2.5)      |
| Features          | Deployable / Oracle               | 58.1 / **63.7** (+5.6)  |
| Loss              | Vanilla InfoNCE / Qwen3 objective | 45.1 / **58.1** (+13.0) |


- **Oracle features:** a 0.6B teacher with oracle inputs (63.7) beats the 4B deployable teacher (62.4). The paper argues that richer features matter as much as scale.
- **Qwen3 loss:** the largest single gain in the study. It comes from same-tower negatives, hard negatives, and false-negative masking.

**Teachers used downstream:** 8B (64.8), 4B (62.4), and 0.6B oracle (63.7), at d=128 [Paper, Sec. 3.1].

### 4.2 Query alignment (Section 3.2)

**Alignment to different teachers (Table 4, student Qwen3-0.6B):**


| Teacher             | Teacher P@100 | Student P@100 | Gap |
| ------------------- | ------------- | ------------- | --- |
| Qwen3-4B zero-shot  | 36.1          | 36.1          | 0.0 |
| Qwen3-4B LoRA r=32  | 61.5          | 61.2          | 0.3 |
| Qwen3-4B LoRA r=128 | 62.4          | **61.9**      | 0.5 |
| Qwen3-8B LoRA r=256 | 64.8          | 62.5          | 2.3 |


- Stronger teachers give stronger students, but the **transfer gap grows** (0.0 to 2.3).
- **Oracle teacher:** teacher 63.7, student 61.7, gap 2.0. The student using only deployable features matches the 4B-teacher student (61.9). [My reading: most of the oracle benefit is lost in alignment.]

**Ablations (teacher 4B LoRA r=128 = 62.4, Table 5):**


| Setting                         | Student P@100 | Gap |
| ------------------------------- | ------------- | --- |
| Pretrained Qwen3-0.6B (default) | 61.9          | 0.5 |
| Without prompt / with prompt    | 61.9 / 61.9   | 0.5 |
| Ads queries only                | 61.9          | 0.5 |
| Public + Ads (50/50)            | 61.8          | 0.6 |
| Random initialization           | 59.7          | 2.7 |
| KL distillation [8]             | 56.4          | 5.8 |
| Kernel alignment [17]           | 58.7          | 3.7 |


**General embedding quality (MMTEB NDCG@10):**

- Ads-only alignment: **23.0**. The 4B-4B upper bound is 42.1.
- Public + Ads (50/50): **39.8**, with Ads P@100 almost unchanged (61.8 vs 61.9).
- [My reading] Alignment on narrow domain data damages general quality. Mixing in public text fixes most of it. The final 4-layer model's MMTEB score is **not reported**, so the cost of pruning on general quality is unknown.

**Pretraining matters (Figure 2):** a pretrained student starts faster and reaches lower L2 loss. A random initialization reaches 59.7 P@100 and needs about 2.2B training points, versus 0.4B for the pretrained model.

### 4.3 Progressive pruning (Section 3.3, Table 6)

Teacher: Qwen3-4B LoRA r=128 (62.4). Student: Qwen3-0.6B, aligned then pruned and re-aligned at each step.


| Student                   | Layers | FFN dim | P@100    |
| ------------------------- | ------ | ------- | -------- |
| Aligned Qwen3-0.6B        | 28     | 3072    | **61.9** |
| Pruned + aligned          | 14     | 2304    | 61.6     |
| Pruned + aligned          | 7      | 1536    | 61.0     |
| Pruned + aligned          | 4      | 1024    | **60.4** |
| Pruned + aligned          | 2      | 1024    | 56.5     |
| Pruned directly + aligned | 4      | 1024    | 50.2     |


- Performance falls smoothly to 4 layers, then drops sharply at 2 layers. [Paper: capacity is the bottleneck at extreme compression.]
- Progressive pruning beats direct pruning by 10.2 points at 4 layers.

### 4.4 Contrastive Refinement (Section 3.4, Table 7)


| Teacher (frozen doc) | Student             | Before CR | After CR | Gain     |
| -------------------- | ------------------- | --------- | -------- | -------- |
| Qwen3-4B LoRA r=128  | Aligned 0.6B        | 61.9      | 64.2     | +2.3     |
| Qwen3-4B LoRA r=128  | Pruned + aligned 4L | 60.4      | 63.1     | **+2.7** |
| Qwen3-8B LoRA r=256  | Aligned 0.6B        | 62.5      | 64.3     | +1.8     |


- CR improves every checkpoint.
- The gain is larger for the pruned 4-layer model (+2.7) than for the full model (+2.3). The paper reads this as: "alignment transfers compatibility, while CR recovers discrimination."
- **Embedding space diagnostics (Figure 3):** average cos(q, d⁺) is 0.03 for zero-shot, 0.71 after alignment, and 0.78 after CR. These are averages over matched pairs in a 2-D MDS projection.

### 4.5 HLM vs. one-shot asymmetric fine-tuning (Table 8)


| Query encoder    | Document encoder      | Naive CL | HLM  |
| ---------------- | --------------------- | -------- | ---- |
| Qwen3-0.6B (FFT) | Qwen3-4B (FFT)        | 53.4     | 64.2 |
| Qwen3-0.6B (FFT) | Qwen3-4B (LoRA r=128) | 54.6     | 64.2 |
| Qwen3-0.6B (FFT) | Qwen3-8B (LoRA r=256) | 56.2     | 64.3 |


- The paper's claim: HLM beats naive asymmetric fine-tuning by a large margin. The conclusion says "over 10 absolute P@100 points."
- **Ambiguity:** the table layout puts a single HLM value (64.2) across two rows. The text says the gain is "8.1-9.6 P@100." Taking the rows at face value, the gain is 10.8 for the FFT-4B row, 9.6 for the LoRA-4B row, and 8.1 for the 8B row. See Section 7.

### 4.6 Latency vs. quality (Table 9, A100)


| Query encoder           | Hidden | FFN   | Q heads | KV heads | Params | Latency (ms) | Throughput (q/s) | P@100 |
| ----------------------- | ------ | ----- | ------- | -------- | ------ | ------------ | ---------------- | ----- |
| Qwen3-8B (CL)           | 4096   | 12288 | 32      | 8        | 7.57B  | 186.14       | 338              | 64.8  |
| Qwen3-4B (CL)           | 2560   | 9728  | 32      | 8        | 4.02B  | 117.81       | 530              | 62.4  |
| Qwen3-0.6B (Align + CR) | 1024   | 3072  | 16      | 8        | 0.60B  | 40.96        | 1,461            | 64.3  |
| Pruned 4L (Align + CR)  | 1024   | 1024  | 16      | 8        | 0.19B  | **6.80**     | **6,808**        | 63.1  |


**Derived comparisons [My calc]:**

- 8B to pruned 4L latency: 186.14 / 6.80 = **27.4x** (paper: "up to 27x")
- 8B to pruned 4L throughput: 6,808 / 338 = **20.1x** (paper: "20x")
- 8B to 0.6B aligned+CR latency: 186.14 / 40.96 = **4.5x** (paper: "more than 4x")
- 0.6B aligned+CR to pruned 4L latency: 40.96 / 6.80 = **6.0x** (paper: "up to 6x")
- P@100 drop from 8B to pruned 4L: 64.8 − 63.1 = **1.7 points**, or 2.6% relative
- Recovery of 8B quality: 63.1 / 64.8 = **97.4%**. Against the 0.6B aligned+CR reference (64.3), recovery is 63.1 / 64.3 = **98.1%**. The abstract's "over 98%" matches the second reference only (see Section 7).

**Parameter count caveat [My calc, assumes Qwen3 vocabulary size of about 151.7k from the public config, not stated in this paper]:**

- Embedding table: about 151.7k × 1024 ≈ **0.155B**, which is about 82% of the 0.19B pruned model.
- Non-embedding parameters are only about 0.035B, so latency is driven by the transformer body, not by total parameter count.
- The 0.19B figure is therefore a poor proxy for compute. Compare non-embedding parameters when judging speed.

### 4.7 Online A/B test on Bing Ads (Section 3.5, Table 10)

- **Deployed model:** the pruned 4-layer, 190M-parameter query encoder.
- **Baseline:** the production ensemble of retrievers.
- **Metrics:** revenue, clicks, impressions, Quick Back Rate (QBR), and ad defect rate.


| Revenue   | Clicks    | Impressions | QBR | Ad Defect |
| --------- | --------- | ----------- | --- | --------- |
| **+1.0%** | **+0.4%** | **+0.38%**  | ~0% | ~0%       |


- QBR (fraction of clicks that quickly bounce back) and ad defect rate stay at parity.
- [My reading] The abstract and introduction say +0.6% impressions, but Table 10 says +0.38%. See Section 7.

## 5. Key Numbers at a Glance


| Quantity                          | Value                                  | Source      |
| --------------------------------- | -------------------------------------- | ----------- |
| Best teacher P@100                | 64.8 (8B LoRA r=256)                   | Table 1     |
| Teacher used for compression      | 62.4 (4B LoRA r=128), 0.6B oracle 63.7 | Sec. 3.1    |
| Aligned 0.6B student (4B teacher) | 61.9, then 64.2 after CR               | Tables 4, 7 |
| Deployed 4L student after CR      | 63.1                                   | Table 9     |
| Latency, 8B to 4L                 | 186.14 ms to 6.80 ms (27.4x)           | Table 9     |
| Throughput, 8B to 4L              | 338 to 6,808 q/s (20.1x)               | Table 9     |
| Online revenue lift               | +1.0%                                  | Table 10    |
| Alignment data                    | 2B unlabeled queries                   | Sec. 3      |
| Supervised data                   | 250M query-doc pairs                   | Sec. 3      |
| Eval set                          | 230K queries, 47M ads                  | Sec. 3      |


## 6. Design Lessons (What the Paper Argues)

1. **Decouple the three objectives.** Learn the document space first, then transfer the query encoder into it, then fine-tune for the task [Paper, Sec. 3.4].
2. **Freeze the document tower.** The offline index stays anchored, and the query encoder adapts to it. Joint training lets the document encoder co-adapt to the weaker query side [Paper, Sec. 3.4].
3. **Use simple, dense alignment.** Plain L2 on embeddings beats KL distillation and kernel alignment in this setting [Table 5].
4. **Start from a pretrained checkpoint.** Random init needs about 5x more data and loses 2.2 points [Fig. 2, Table 5].
5. **Prune progressively, and re-align after every step.** Direct pruning to 4 layers loses about 10 points [Table 6].
6. **Use a stronger contrastive objective.** The Qwen3 loss beats vanilla InfoNCE by 13 points [Table 3].
7. **Use d=128 with MRL.** Quality is close to the larger dimensions, at a fraction of the index cost [Table 2].
8. **Keep prompts on the teacher, off the student.** Prompts help supervised training but not alignment, and they add online latency [Table 5].

## 7. Inconsistencies in the Paper

1. **Impression lift.** The abstract and Section 1 say **+0.6%** impressions. Table 10 and Section 3.5 say **+0.38%**. [Paper]
2. **"Over 98% of reference precision."** Against the 8B teacher (64.8), the 4-layer model recovers **97.4%**. The 98%+ figure only holds against the 0.6B aligned+CR reference (64.3). The paper does not state which reference the 98% uses. [My calc]
3. **Precision drop.** The introduction says pruning gives "only a 1.1% drop in precision (64.3 → 63.1)." The absolute drop is 1.2 points, which is 1.9% relative. [My calc]
4. **HLM vs. naive gain range.** Text says gains of "8.1 to 9.6" P@100. Table 8, read row by row, gives 10.8 for the FFT-4B row. The conclusion says "over 10 absolute points," which matches 10.8, not the stated range. [My calc]
5. **Which teacher the 0.6B result refers to.** Section 3.4 compares "64.2 vs. 64.8" to the 8B model. 64.2 is the 4B-teacher result, while 64.3 is the 8B-teacher result (Table 7), and Table 9 lists 64.3 without naming the teacher. [Paper]
6. **Upper bound wording.** "Upper bound" means the strongest model trainable within the paper's compute budget. It is not a true bound. The paper says so in a footnote. [Paper, footnote 2]

## 8. Limitations and Gaps (My Critical Reading)

### 8.1 Confounded baseline (Table 8)

Naive CL trains both towers jointly, on supervised data only. HLM also:

- freezes the document tower,
- uses 2B extra unlabeled queries for alignment,
- uses a teacher trained with more compute.

So the 8 to 10 point gap mixes several factors. The paper does not isolate freezing the document tower from the alignment stage.

### 8.2 Missing control: CR alone

The paper compares "aligned + CR" against "aligned" and against "naive CL." It does **not** report:

- CR from a pretrained student with a frozen teacher document tower and **no alignment**, on the same 250M pairs.

Without that control, we cannot tell how much of the final gain comes from alignment and how much from supervised training with a frozen document tower. The alignment-only result (61.9) is also below the teacher (62.4), so the final number (64.2) depends mostly on CR.

### 8.3 Possible label leakage

- Hard negatives are mined using a "high-quality relevance model" [Paper, Sec. 3].
- Evaluation scores retrieved pairs with "a high-quality relevance model" [Paper, Sec. 3].

If these are the same model, P@100 may be partly measuring agreement with the labeler used for training. The paper does not say whether the two models differ.

### 8.4 Statistical strength

- One internal dataset, one reported run per setting. No seeds, error bars, or confidence intervals are reported.
- Several claimed effects are small: the 1-vs-5 hard negatives gap (+0.1), the prompt effect on alignment (0.0), and the 0.6B-vs-8B differences around 0.5 points. These may be within run-to-run noise.

### 8.5 Online A/B test

- No test duration, traffic share, sample size, confidence intervals, or significance tests are reported.
- The baseline is an **ensemble** of production retrievers. The deployed model is one 190M model. The paper does not say whether it replaces the ensemble or is added to it, which changes how to read the +1.0% revenue figure.

### 8.6 Latency measurement

- Latency is reported for the query encoder only, on A100. Batch size, sequence length, precision, and serving stack are not specified.
- End-to-end ANN retrieval latency (DiskANN search over 47M ads) is not reported.
- The paper says the 4-layer model "is suitable to run on CPUs or low-end GPUs," but no CPU latency is measured.

### 8.7 Offline cost not reported

- Indexing 47M ads with the 4B or 8B **document** encoder is not costed.
- Any change to the teacher document tower (for example, a new 8B version) requires re-aligning the query encoder **and** rebuilding the index. The paper does not discuss this maintenance cost.

### 8.8 Pruning heuristics

- The layer importance score is a norm ratio. It ignores direction, so a ratio near 1 does not strictly mean the layer is redundant. The paper gives no ablation against alternatives such as magnitude or random pruning.
- The FFN importance formula is written as a signed product averaged over calibration data. Whether an absolute value is applied is not stated. Signed averages can cancel, which would bias the ranking.
- The calibration corpus $C$ is not described (size, source).

### 8.9 Reproducibility gaps

Not reported: the peak learning rate, batch sizes for Phases 2 and 3, number of training steps, the temperature $\tau$ in Eq. 1, LoRA alpha and target modules, and the calibration corpus. The training data (250M pairs and 2B queries) is proprietary. The only public element is the HPLT 3.0 mix.

### 8.10 Scope of the claims

- Single domain (Bing Ads), single model family (Qwen3). The paper says so in its conclusion as future work.
- Multilingual claims (160+ countries, 50+ languages) come with no per-language breakdown.
- The general-quality cost of the final pruned model (MMTEB) is not reported. Only the 0.6B results are given.

### 8.11 Fairness of the KUEA comparison

KUEA is given a Procrustes rotation as post-processing. The paper does not say whether the L2 method also got rotation, which it does not need, or whether any other method was given equal post-hoc treatment.

## 9. Practical Takeaways (If You Want to Apply This)

- **Start with a strong teacher and freeze its document side.** The document encoder only runs offline, so it can be large.
- **Align cheaply with unlabeled queries.** L2 alignment needs no labels. Mix in general-domain text to keep general quality.
- **Use a pretrained student.** Starting from random weights wastes data and costs quality.
- **If you prune, prune progressively and re-align at each step.** Pick the model size from the quality-latency curve, not from a single target.
- **Measure non-embedding parameters.** Total parameter count can mislead for small models with large vocabularies.
- **Keep the teacher prompt for training, drop it for the student** if prompts add latency without alignment gains.
- **Budget for re-indexing.** If the document tower changes, both the index and the query encoder need updating.

## 10. Glossary

- **ANN (approximate nearest neighbor):** fast search over vectors, here via DiskANN.
- **Dual encoder:** separate query and document encoders that map text into a shared embedding space.
- **FFT / LoRA:** full fine-tuning, versus low-rank adaptation that trains small adapter matrices.
- **FFN (feed-forward network):** the MLP inside each transformer layer. SwiGLU uses gate and up projections.
- **Hard negative:** a document that looks relevant but is not, used to make training harder.
- **HLM (HARNESS-LM):** the three-phase recipe in this paper.
- **InfoNCE:** contrastive loss over one positive and many negatives.
- **MRL (Matryoshka Representation Learning):** embeddings whose leading dimensions are usable on their own, so they can be truncated.
- **Oracle features:** offline-only augmentations (rewrites, intents, web titles) available only to the teacher.
- **P@100:** precision of the top 100 retrieved ads, judged by a relevance model.
- **Procrustes rotation:** the orthogonal map that best aligns two sets of vectors.
- **QBR (Quick Back Rate):** share of ad clicks where the user returns quickly, a dissatisfaction proxy.
- **SLM (small language model):** here, Qwen3-Embedding models from 0.6B to 8B parameters.
- **Structured pruning:** removing whole layers or neurons, which gives smaller dense models.

## 11. Formula Cheat Sheet

$$
\mathcal{L}_{\text{Qwen}}(i) = -\log \frac{\exp(s(q_i,d_i^+)/\tau)}{\exp(s(q_i,d_i^+)/\tau) + \sum_{u\in\mathcal{N}_i}\exp(s_u/\tau)}
$$

$$
\mathcal{L}_{\text{align}}(f_Q^S) = \sum_{i=1}^{N}\lVert f_Q^S(q_i) - f_Q^T(q_i)\rVert_2^2
$$

$$
\lVert a-b\rVert_2^2 = 2 - 2\langle a,b\rangle \quad\text{(unit vectors)}
$$

$$
I_{\text{layer}}(\ell) = \mathbb{E}_{x\sim C}\left[\frac{\lVert h_\ell^{\text{out}}(x)\rVert_2}{\lVert h_\ell^{\text{in}}(x)\rVert_2}\right]
$$

$$
I_{\text{ffn}}(\ell,j) = \mathbb{E}_{x\sim C}\left[\sigma(W_\ell^g h_\ell(x))_j\cdot(W_\ell^u h_\ell(x))_j\right]
$$

$$
s(q,d) = \langle f_Q(q), f_D(d)\rangle
$$

## 12. Related Work (Brief)

- **Dense retrieval:** DPR (ref 1), ANCE (ref 14), TwinBERT (ref 15), SamToNe same-tower negatives (ref 16).
- **SLM embedders:** RepLLaMA (ref 3), LLM2Vec (ref 4), NV-Embed (ref 5), GRIT-LM (ref 6), Qwen3-Embedding (ref 7), KaLM-Embedding-V2 (ref 8), Llama-Embed-Nemotron-8B (ref 9), EmbeddingGemma (ref 10).
- **Compression:** Ministral 3 (ref 12) for cascade pruning, Minitron (ref 13) for pruning plus distillation.
- **Alignment:** KaLM-Embedding-V2 KL distillation (ref 8), kernel-based unsupervised alignment (ref 17).

HLM's stated novelty is the combination: a teacher, an L2 alignment that keeps the frozen document space, progressive pruning, and contrastive refinement, all tuned for asymmetric production retrieval.

## 13. Source

- Gupta, V., Mohan, S., Kumar, L., Chitale, P., Begwani, N., Singh, A., & Varma, M. *HARNESS-LM: A Three-Phase Training Recipe for Harnessing SLMs in Sponsored Search Retrieval.* arXiv:2605.23572v1 [cs.IR], 2026.
- Key references: Karpukhin et al. (2020, DPR); Subramanya et al. (2019, DiskANN); Zhang et al. (2025, Qwen3-Embedding); Kusupati et al. (2022, Matryoshka); Hu et al. (2022, LoRA); Liu et al. (2026, Ministral 3); Muralidharan et al. (2024, Minitron); Zhao et al. (2025, KaLM-Embedding-V2); Gong et al. (2025, kernel-based alignment); Oepen et al. (2025, HPLT 3.0).