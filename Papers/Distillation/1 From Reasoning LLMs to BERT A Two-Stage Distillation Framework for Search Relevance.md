
| Field                                          | Details                                                                              |
| ---------------------------------------------- | ------------------------------------------------------------------------------------ |
| **Title**                                      | From Reasoning LLMs to BERT: A Two-Stage Distillation Framework for Search Relevance |
| **Venue**                                      | WWW '26, Dubai, UAE (April 13–17, 2026)                                              |
| **Authors**                                    | Runze Xia, Yupeng Ji, Yuxi Zhou, Haodong Liu, Teng Zhang (Meituan); Piji Li†         |
| **ArXiv**                                      | arXiv:2510.11056v3 cs.IR — 24 Jan 2026                                               |
| **DOI**                                        | [https://doi.org/10.1145/3774904.3792801](https://doi.org/10.1145/3774904.3792801)   |
| **Platform**                                   | Meituan e-commerce search advertising system                                         |
| **Equal contribution, † Corresponding author** |                                                                                      |


---

## 1. Motivation & Problem Statement

### 1.1 The Core Challenge

E-commerce search requires **query-service relevance prediction** — given a user query $q$ and a candidate service $s$, predict their relevance degree $y \in 0, 1, 2$ (irrelevant, moderate, relevant).

**Production constraints:** The relevance model must handle **hundreds of millions** of query-service evaluations daily → strict millisecond-level latency requirements.

### 1.2 Why BERT Alone is Insufficient

Traditional BERT-based relevance models:

- ✅ Fast inference (encoder-only architecture)
- ❌ Lack deep reasoning — fail on semantically equivalent but lexically different pairs
- ❌ Insufficient general world knowledge

**Example (from paper):**

> Query: *"skin rejuvenation treatment"* → Service: *"facial hydrotherapy session"*
> These describe the same beauty service but look entirely different. BERT-style models often miss this equivalence.

### 1.3 Why LLMs Alone are Insufficient

LLMs (GPT-4, DeepSeek-R1, Qwen3) offer:

- ✅ Strong reasoning via Chain-of-Thought (CoT)
- ✅ Advanced semantic understanding
- ❌ **Too slow** for real-time production inference
- ❌ **Domain knowledge gap** — lack platform-specific service/product terminology
- ❌ **Inconsistent standards** — don't align with platform-specific relevance definitions

### 1.4 Two Key Technical Obstacles in Standard Distillation

1. **Architectural Heterogeneity** — decoder-only LLM vs encoder-only BERT → direct feature alignment is infeasible
2. **Output Imitation vs Process Understanding** — standard KD mimics final output, not the internal logical reasoning process

---

## 2. Framework Overview: Reasoning-then-Distilling

Two stages:

```
Stage 1: Domain-Adapted Reasoning LLM (Teacher Mt)
   CPT → SFT → GRPO (with multi-dim reward)
         ↓
   Generates: (query, service, reasoning_chain, label) for 2.68M pairs
         ↓
Stage 2: Contrastive Reasoning Self-Distillation (CRSD)
   Lightweight 6-layer BERT (Student Ms)
   Trained with: Lsce + γ·Ltce + δ·Lalign
```

**Key insight of Stage 2:** Rather than aligning BERT to an external sentence encoder (cross-model), CRSD uses the **same BERT model** under two input configurations as a teacher-student pair — eliminating architectural heterogeneity entirely.

---

## 3. Stage 1: Building the Domain-Adapted Reasoning LLM

### 3.1 Base Model

**Qwen3-8B** selected as the base open-source LLM.

### 3.2 Step 1 — Domain-Adaptive Continued Pre-Training (CPT)

**Goal:** Inject platform-specific knowledge (service taxonomy, user behavior, business rules) before teaching the model to reason.

**Corpus:** 7 million domain-specific samples across 7 task types:

| Task                  | Description                                   |
| --------------------- | --------------------------------------------- |
| Query Understanding   | Given a query, describe user intent           |
| Service Understanding | Given a service, describe it                  |
| Query2service         | Given query, generate a plausible service     |
| Service2query         | Given service, generate a plausible query     |
| Pointwise Relevance   | Predict relevance for a (query, service) pair |
| Pairwise Relevance    | Which of two services is more relevant?       |
| Setwise Relevance     | Which service in a list is most relevant?     |

**Output model:** $M_{cpt}$

**Training config:**

- Batch size: 32
- Learning rate: $1e{-5}$ (cosine scheduler, warm-up ratio 0.1)
- Optimizer: AdamW
- Epochs: 2
- Max input length: 2,048 tokens
- Final loss convergence: ~0.6

### 3.3 Step 2 — Supervised Fine-Tuning (SFT)

**Goal:** Teach the CPT model to produce human-like reasoning chains before delivering a relevance label.

**Training data:** ~34,002 human-annotated samples, each containing:

- Input: $(q_i, s_i)$ — query and service
- Output: $(r_i, a_i)$ — reasoning chain and final answer

**SFT Loss** (standard autoregressive cross-entropy over full output sequence):

$$\mathcal{L}*{SFT} = -\sum*{i=1}^{N} \left[ \log P_\theta(r_i, a_i \mid q_i, s_i) \right] \tag{1}$$

where $N$ is the total number of training samples, $\theta$ are model parameters.

**Output model:** $M_{SFT}$ — can produce logically consistent, business-rule-compliant reasoning chains.

**Training config:** Same as CPT except batch size = 16, epochs = 3.

### 3.4 Step 3 — Preference Optimization with Multi-Dimensional Reward Model

#### 3.4.1 Why Not Just Use Outcome Reward?

A naive RL approach (reward only final answer correctness) suffers from:

1. **Sparse reward** — multi-step reasoning process gets no intermediate signal
2. **Reward hacking** — model generates correct answers via flawed reasoning

#### 3.4.2 Reward Model Construction ($M_{RM}$)

Built by:

1. Using multiple LLMs to generate diverse $\langle\text{reason, answer}\rangle$ pairs for each $\langle q, s \rangle$
2. Domain experts annotate each output across **5 dimensions** (scored 0–4):

| Dimension                                       | What it Evaluates                                                   |
| ----------------------------------------------- | ------------------------------------------------------------------- |
| $\text{Score}_{qu}$ — Query Understanding       | Accuracy in capturing user's search intent                          |
| $\text{Score}_{su}$ — Service Understanding     | Accuracy in describing core service attributes                      |
| $\text{Score}_{brc}$ — Business Rule Compliance | Adherence to platform's business logic during reasoning             |
| $\text{Score}_{rc}$ — Reasoning Consistency     | Degree to which reasoning rationale logically supports final answer |
| $\text{Score}_{ac}$ — Answer Correctness        | Whether generated answer matches ground-truth label                 |

$M_{RM}$ is initialized from $M_{SFT}$ and fine-tuned to predict these 5 scores.
Input: $\langle\text{query, service, reason, answer, truelabel}\rangle$ → Output: 5-dim score vector.
**Agreement rate with expert evaluations on held-out test set: 89.77%**

#### 3.4.3 Composite Reward Function

Two reward sub-signals are derived from the 5 dimensions:

$$R_{thinking} = \text{mean}(\text{Score}*{qu}, \text{Score}*{su}, \text{Score}*{brc}, \text{Score}*{rc}) \quad \text{(process reward)}$$

$$R_{label} = \text{Score}_{ac} \quad \text{(outcome reward)}$$

$$R_{final} = \alpha \cdot R_{thinking} + \beta \cdot R_{label} \tag{2}$$

where $\alpha$ and $\beta$ are balancing weights. This disentangles *how well it reasons* from *whether it got the right answer*.

#### 3.4.4 GRPO Optimization

The SFT model is optimized via **GRPO** (Group Relative Policy Optimization). For a given prompt $x = (q, s)$, the policy model samples $G$ independent outputs $o_i_{i=1}^G$.

**GRPO objective:**

$$\mathcal{J}*{GRPO}(\theta) = \mathbb{E}*{(q,a) \sim \mathcal{D},\ o_i*{i=1}^G \sim \pi*{\theta_{old}}(\cdot|q)} \left[ \frac{1}{G} \sum_{i=1}^{G} \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \left( \min\left(\rho_{i,t}(\theta)\hat{A}*{i,t},\ \text{clip}\left(\rho*{i,t}(\theta), 1{-}\varepsilon, 1{+}\varepsilon\right)\hat{A}*{i,t}\right) - \beta D*{KL}(\pi_\theta  \pi_{ref}) \right) \right] \tag{3}$$

where the **probability ratio** is:

$$\rho_{i,t}(\theta) = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{old}}(o_{i,t} \mid q, o_{i,<t})} \tag{4}$$

and the **normalized advantage** (group-relative) is:

$$\hat{A}*{i,t} = \frac{R^i*{final} - \text{mean}\left(R^i_{final}*{i=1}^G\right)}{\text{std}\left(R^i*{final}_{i=1}^G\right)}$$

This normalizes each output's quality relative to the group — outputs better than group average get positive advantage, worse get negative.

**GRPO Training Config:**

- Framework: VERL
- Samples per prompt: 16
- Prompt batch size: 64 (mini-batch: 32)
- LR: $6e{-7}$
- Reward model served via vLLM (API calls to prevent OOM)

**Output model:** $M_t$ — final teacher model (CPT + SFT + GRPO with weighted reward)

---

## 4. Stage 2: Contrastive Reasoning Self-Distillation (CRSD)

### 4.1 Target Student Model

**6-layer Chinese BERT** — selected for production deployment due to low latency.

### 4.2 Baseline Approach & Its Limitation (Prior Work)

The naive baseline (Agrawal et al., 2025) uses an external sentence encoder:

1. Encode reasoning path $r$ via a pre-trained sentence model (e.g., BGE-M3) → $\mathbf{emb}_r$
2. BERT processes $\langle q, s \rangle$ → $[\text{CLS}]$ representation
3. Project $[\text{CLS}]$ → $\mathbf{emb}_c$
4. Align $\mathbf{emb}_c$ to $\mathbf{emb}_r$ via cosine similarity loss

$$\mathcal{L}*{total} = \mathcal{L}*{CE} + \mu \mathcal{L}_{cos} \tag{5}$$

**Fundamental problem:** Two independently trained models have **misaligned semantic spaces** → the alignment signal is indirect surface-level imitation, not deep reasoning internalization.

### 4.3 CRSD: Core Hypothesis

> If a model learns to process a reasoning-augmented input $\langle q, s, r \rangle$ during training, this reasoning pattern can be **internalized into the model's parameters**. At inference, given only $\langle q, s \rangle$, the model can **spontaneously apply the same logic** — transitioning from "explicit reliance on reasoning" to "implicit autonomous reasoning."

### 4.4 Two Configurations of the Same BERT Model


| Configuration                     | Input                                               | [CLS] Output     |
| --------------------------------- | --------------------------------------------------- | ---------------- |
| **Teacher (reasoning-augmented)** | $\langle q, s, r \rangle$ — appended reasoning path | $\mathbf{cls}_r$ |
| **Student (standard)**            | $\langle q, s \rangle$ — standard input             | $\mathbf{cls}$   |


**Crucial insight:** Both configurations use the **same BERT weights** — eliminating the architectural heterogeneity problem entirely. The teacher is not a separate model; it's the same model seeing richer input.

**Input token limits:**

- Student config: max 64 tokens → `[CLS] query [SEP] service`
- Teacher config: max 150 tokens → `[CLS] query [SEP] service [SEP] reason`

### 4.5 CRSD Loss Functions

#### Loss 1 & 2 — Classification Losses for Both Configurations

$$\mathcal{L}_{sce} = \text{CE}(y_s, y) \quad \text{(student classification loss)} \tag{6a}$$

$$\mathcal{L}_{tce} = \text{CE}(y_r, y) \quad \text{(teacher classification loss)} \tag{6b}$$

where $y_s$ = prediction from standard input, $y_r$ = prediction from reasoning-augmented input, $y$ = ground-truth label.

A **smaller weight** $\gamma$ is assigned to $\mathcal{L}_{tce}$ to prevent the student from becoming overly reliant on the reasoning path — the primary task must still work without it.

#### Loss 3 — In-Batch Contrastive Alignment (InfoNCE)

For a batch of $N$ samples, the $i$-th sample forms:

- **Positive pair:** $(\mathbf{cls}*i, \mathbf{cls}*{r_i})$ — same sample's standard vs reasoning-augmented representation
- **Negative pairs:** $(\mathbf{cls}*i, \mathbf{cls}*{r_j})$ for all $j \neq i$ — standard from sample $i$ vs reasoning-augmented from other samples

$$\mathcal{L}*{align} = -\sum*{i=1}^{N} \log \frac{\exp\left(\text{sim}(\mathbf{cls}*i, \mathbf{cls}*{r_i}) / \tau\right)}{\sum_{j=1}^{N} \exp\left(\text{sim}(\mathbf{cls}*i, \mathbf{cls}*{r_j}) / \tau\right)} \tag{7}$$

where $\text{sim}(\cdot, \cdot)$ is cosine similarity and $\tau$ is the temperature hyperparameter.

**Effect:** Forces the standard-input representation to become as semantically rich as the reasoning-augmented representation. The student learns to "see" the reasoning implicitly.

#### Final CRSD Loss

$$\mathcal{L}*{CRSD} = \mathcal{L}*{sce} + \gamma \mathcal{L}*{tce} + \delta \mathcal{L}*{align} \tag{8}$$

where:

- $\gamma = 0.01$ — weight for teacher classification loss
- $\delta = 0.01$ — weight for contrastive alignment loss

**CRSD Training Config:**

- Base model: 6-layer Chinese BERT
- Optimizer: AdamW, LR = $5e{-5}$ (constant)
- Effective batch size: 4,096
- Training steps: 5,000
- Distributed: PyTorch DDP

---

## 5. Datasets

### 5.1 LLM Training Data


| Stage | Data                                                                 | Size              |
| ----- | -------------------------------------------------------------------- | ----------------- |
| CPT   | Multi-task domain corpus (search logs + LLM auto-annotation)         | 7 million samples |
| SFT   | Human-annotated $\langle q, s, \text{reason}, \text{answer} \rangle$ | 34,002 samples    |
| GRPO  | Independent subset (same format, non-overlapping with SFT)           | 11,634 samples    |


### 5.2 Reasoning Distillation Data

- **Source:** ~2.68 million $\langle q, s \rangle$ pairs sampled from Meituan's search logs
- **Labels:** Generated by the fine-tuned LLM teacher (3-class: irrelevant, moderate, relevant) + reasoning path per pair
- **Label distribution:**


| Class      | Percentage |
| ---------- | ---------- |
| Relevant   | 72.1%      |
| Irrelevant | 16.2%      |
| Moderate   | 11.7%      |


### 5.3 Evaluation Dataset

- ~12,000 manually annotated samples
- Cross-validated for label accuracy
- Same 3-class labeling scheme as distillation data

---

## 6. Evaluation Metrics


| Metric          | Formula                                                                |
| --------------- | ---------------------------------------------------------------------- |
| **Accuracy**    | $\frac{1}{n}\sum_{i=1}^{n} \mathbf{1}(\hat{y}_i = y_i)$                |
| **Macro F1**    | Unweighted average of per-class F1 scores (treats all classes equally) |
| **Weighted F1** | Per-class F1 weighted by support (sample counts per class)             |


---

## 7. Experimental Results

### 7.1 Teacher LLM Ablation (Table 3)

Evaluates each stage's contribution. Baseline = SFT on human-annotated data without CPT.


| Method                    | Accuracy   | Macro F1   | Weight F1  |
| ------------------------- | ---------- | ---------- | ---------- |
| Qwen3-8B (Zero-shot)      | 0.5480     | 0.3955     | 0.5748     |
| Qwen3-8B (Few-shot)       | 0.5893     | 0.4375     | 0.6254     |
| DeepSeek-R1 (Zero-shot)   | 0.5140     | 0.4067     | 0.5827     |
| DeepSeek-R1 (Few-shot)    | 0.6197     | 0.4696     | 0.6638     |
| SFT Baseline              | 0.7708     | 0.6980     | 0.7485     |
| CPT + SFT                 | 0.7762     | 0.7032     | 0.7538     |
| + GRPO ($R_{label}$ only) | 0.7812     | 0.7101     | 0.7634     |
| **+ GRPO (Weighted)**     | **0.7873** | **0.7174** | **0.7701** |


**Key findings:**

- General-purpose LLMs (Qwen3-8B, DeepSeek-R1) achieve only 0.39–0.47 Macro F1 — domain knowledge gap is real
- CPT adds +0.0052 Macro F1 over SFT alone — validates domain pre-training
- GRPO with label-only reward adds +0.0069 Macro F1 over CPT+SFT
- **Multi-dimensional weighted reward adds another +0.0073 Macro F1** — fine-grained process calibration matters

### 7.2 Distillation Ablation (Table 4)


| Method                                     | Accuracy   | Macro F1   | Weight F1  |
| ------------------------------------------ | ---------- | ---------- | ---------- |
| Baseline (label distill only)              | 0.7645     | 0.6945     | 0.7461     |
| Baseline Reasoning Distill. (cosine align) | 0.7678     | 0.6959     | 0.7486     |
| CRSD + $\mathcal{L}_{align}$ only          | 0.7707     | 0.6993     | 0.7522     |
| **CRSD Full (Ours)**                       | **0.7761** | **0.7076** | **0.7583** |


**Key findings:**

- Baseline reasoning distillation (external sentence encoder alignment) gives only marginal gain over pure label distillation (+0.0014 Macro F1)
- $\mathcal{L}_{align}$ alone already provides significant boost over both baselines — contrastive self-alignment is the critical component
- Full CRSD retains **~98.6% of teacher Macro F1** (0.7076 vs teacher's 0.7174) in a model orders of magnitude smaller
- McNemar's test: $p < 10^{-8}$ — improvement is statistically significant

### 7.3 Reasoning Path Validity Ablation (Table 5)

Sanity check: are gains from *semantic content* of reasoning, or just longer input?


| Method                                   | Accuracy | Macro F1 | Weight F1 |
| ---------------------------------------- | -------- | -------- | --------- |
| CRSD Full (Ours)                         | 0.7761   | 0.7076   | 0.7583    |
| w/o Reasoning Path (same input for both) | 0.7639   | 0.6947   | 0.7463    |
| w/ Random Reasoning (noise injected)     | 0.7624   | 0.6918   | 0.7440    |


**Key findings:**

- Without reasoning: contrastive loss becomes trivial (same representation on both sides) → performance regresses to baseline level
- With random reasoning: **worse than baseline** — irrelevant reasoning actively degrades predictions. The semantic content of the reasoning path is genuinely necessary.

---

## 8. Online A/B Test Results (Table 6)

**Setup:** 2-week test, 10% traffic to CRSD model vs 30% to baseline (original 6-layer BERT)


| Metric                         | CRSD Improvement |
| ------------------------------ | ---------------- |
| Ad CTR (Click-Through Rate)    | **+0.91%**       |
| Ad CVR (Conversion Rate)       | **+1.06%**       |
| GTV (Gross Transaction Volume) | **+0.40%**       |
| UVCTR (UV-level CTR)           | **+0.11%**       |
| PVCTR (PV-level CTR)           | **+0.18%**       |


**Qualitative:** Manual expert review of top-5 results for 5,521 sampled queries → **30.5 percentage point reduction in bad case rate**.

---

## 9. Critical Comparisons & Insights

### 9.1 CRSD vs Baseline Reasoning Distillation


| Aspect             | Baseline (External Encoder)             | CRSD                                            |
| ------------------ | --------------------------------------- | ----------------------------------------------- |
| Architecture       | BERT + separate sentence encoder        | Single BERT, two input modes                    |
| Alignment target   | External embedding (BGE-M3)             | Same model's reasoning-augmented representation |
| Semantic space     | **Misaligned** — two independent models | **Perfectly aligned** — same model              |
| Knowledge transfer | Surface-level imitation                 | Deep internalization                            |
| Inference overhead | None (reasoning dropped)                | None (reasoning dropped)                        |


### 9.2 Why Weighted GRPO Reward > Label-Only Reward

$$\Delta \text{Macro F1} = +0.0073 \quad (\text{label-only: } 0.7101 \rightarrow \text{weighted: } 0.7174)$$

Multi-dimensional reward prevents:

- **Sparse signal:** Process reward $R_{thinking}$ provides dense per-step guidance
- **Reward hacking:** Model can't score well on $R_{thinking}$ (query/service understanding, business rule compliance, reasoning consistency) with flawed logic, even if the final answer is coincidentally correct

### 9.3 Distillation Efficiency


| Model                       | Parameters | Macro F1 | Ratio vs Teacher  |
| --------------------------- | ---------- | -------- | ----------------- |
| Teacher (Qwen3-8B)          | ~8B        | 0.7174   | 100%              |
| CRSD Student (6-layer BERT) | ~67M       | 0.7076   | **98.6%**         |
| Size ratio                  |            |          | **~120× smaller** |


---

## 10. Connections to Prior Work

| Paper                                             | Relation                                                                                                                                  |
| ------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| Hinton et al. (2015) — KD                         | Original KD paradigm: soft targets from teacher                                                                                           |
| Hofstätter et al. (2020) — Margin-MSE             | Cross-architecture KD; this work addresses same-architecture heterogeneity differently                                                    |
| Shang et al. (2025) — Walmart KD (WWW '25)        | Directly cited; uses Margin-MSE for output distillation; CRSD goes further by distilling *reasoning process*                              |
| Agrawal et al. (2025) — Rationale-guided distill. | Closest related: encodes LLM reasoning with external encoder + cosine alignment; CRSD identifies the cross-model semantic gap as the flaw |
| DeepSeek-R1 (Guo et al., 2025)                    | Motivates using GRPO for reasoning LLM training                                                                                           |
| SimCSE (Gao et al., 2021)                         | InfoNCE contrastive learning foundation for $\mathcal{L}_{align}$                                                                         |
| Zhao et al. (2025) — Multi-dim distillation       | Transfers score distributions + CoT; CRSD avoids explicit CoT transfer at inference                                                       |


---

## 11. Quick Reference — Symbol Glossary


| Symbol                | Meaning                                                                                    |
| --------------------- | ------------------------------------------------------------------------------------------ |
| $q$                   | User query                                                                                 |
| $s$                   | Platform service (product/listing)                                                         |
| $r$                   | Reasoning chain generated by teacher LLM                                                   |
| $a$                   | Final relevance answer generated by teacher LLM                                            |
| $y \in 0,1,2$         | Ground-truth relevance label (irrelevant, moderate, relevant)                              |
| $M_{cpt}$             | Model after Continued Pre-Training                                                         |
| $M_{SFT}$             | Model after Supervised Fine-Tuning                                                         |
| $M_{RM}$              | Reward model (initialized from $M_{SFT}$)                                                  |
| $M_t$                 | Final teacher model (CPT + SFT + GRPO)                                                     |
| $M_s$                 | Student model (6-layer BERT)                                                               |
| $\mathbf{cls}$        | [CLS] token representation from standard BERT input $\langle q, s \rangle$                 |
| $\mathbf{cls}_r$      | [CLS] token representation from reasoning-augmented input $\langle q, s, r \rangle$        |
| $R_{thinking}$        | Process reward — avg of 4 reasoning quality dimensions                                     |
| $R_{label}$           | Outcome reward — answer correctness score                                                  |
| $R_{final}$           | Composite reward $= \alpha R_{thinking} + \beta R_{label}$                                 |
| $\hat{A}_{i,t}$       | Group-normalized advantage in GRPO                                                         |
| $\rho_{i,t}(\theta)$  | Importance sampling ratio (new policy / old policy) in GRPO                                |
| $\mathcal{L}_{SFT}$   | SFT cross-entropy loss over (reason, answer) sequence                                      |
| $\mathcal{L}_{sce}$   | Student classification CE loss (standard input)                                            |
| $\mathcal{L}_{tce}$   | Teacher configuration CE loss (reasoning-augmented input)                                  |
| $\mathcal{L}_{align}$ | InfoNCE contrastive loss aligning $\mathbf{cls}$ to $\mathbf{cls}_r$                       |
| $\mathcal{L}_{CRSD}$  | Full CRSD loss $= \mathcal{L}*{sce} + \gamma\mathcal{L}*{tce} + \delta\mathcal{L}_{align}$ |
| $\tau$                | Temperature in InfoNCE contrastive loss                                                    |
| $\gamma, \delta$      | Balancing hyperparameters in CRSD (both = 0.01)                                            |
| $\alpha, \beta$       | Reward weighting hyperparameters in composite reward                                       |
| $\varepsilon$         | PPO clipping threshold in GRPO                                                             |


