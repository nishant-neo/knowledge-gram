

## Knowledge Distillation for Enhancing Walmart E-commerce Search Relevance Using Large Language Models

| Field                     | Details                                                                                                                                                   |
| ------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Title**                 | Knowledge Distillation for Enhancing Walmart E-commerce Search Relevance Using Large Language Models                                                      |
| **Venue**                 | WWW Companion '25, Sydney, Australia (April 28 – May 2, 2025)                                                                                             |
| **Authors**               | Hongwei Shang†, Nguyen Vo, Nitin Yadav, Tian Zhang, Ajit Puthenputhussery, Xunfan Cai, Shuyi Chen, Prijith Chandran, Changsung Kang (Walmart Global Tech) |
| **ArXiv**                 | arXiv:2505.07105v1 cs.IR                                                                                                                                  |
| **DOI**                   | [https://doi.org/10.1145/3701716.3715242](https://doi.org/10.1145/3701716.3715242)                                                                        |
| **Production Deployment** | October 2024, Walmart.com tail query re-ranking                                                                                                           |


---

## 1. Motivation & Context

### 1.1 E-commerce Search Pipeline

Product search ranking at Walmart operates in two sequential stages:

1. **Retrieval Stage** — retrieves candidate products from millions of catalog items using a bi-encoder (two-tower) model. Embeddings are precomputed offline; similarity at query time is computed via cosine distance. Strict latency constraints.
2. **Re-rank Stage** — re-scores the retrieved candidates using a cross-encoder. Less strict latency since it operates on a small candidate set (~100 items).

### 1.2 Cross-encoder vs Bi-encoder Trade-off


| Model Type        | Mechanism                                           | Latency  | Effectiveness |
| ----------------- | --------------------------------------------------- | -------- | ------------- |
| **Bi-encoder**    | Independent query/doc embeddings, cosine similarity | Very Low | Lower         |
| **Cross-encoder** | Concatenated input, full attention across tokens    | Higher   | Higher        |


Cross-encoders benefit from **cross-attention** over all tokens in the concatenated (query, item) input, capturing fine-grained query-item interactions that bi-encoders miss.

### 1.3 The LLM Latency Problem

Fine-tuned LLMs (7B+ parameters) achieve near-human accuracy on relevance labeling tasks but cannot be served in real-time due to high inference latency. The paper addresses: *how to transfer LLM ranking capability into a fast, deployable BERT-Base model?*

---

## 2. Problem Formulation

**Notation:**

| Symbol                   | Meaning                                                                                         |
| ------------------------ | ----------------------------------------------------------------------------------------------- |
| $q$                      | A search query                                                                                  |
| $d$                      | A product/document with attributes: title, product type (PT), brand, color, gender, description |
| $\mathcal{D}_q$          | The collection of documents for query $q$                                                       |
| $t(q, d) \in \mathbb{R}$ | Predicted relevance score from the **teacher** model                                            |
| $s(q, d) \in \mathbb{R}$ | Predicted relevance score from the **student** model                                            |
| $y_{q,d}$                | Soft relevance label for pair $(q, d)$, converted from editorial ratings                        |


**Relevance label mapping:**


| Rating | Description                 | Class Label | Soft Target $y_{q,d}$ |
| ------ | --------------------------- | ----------- | --------------------- |
| 4      | Excellent — perfect match   | 2           | **1.0**               |
| 3      | Good — mismatched attribute | 1           | **0.5**               |
| 2      | Okay                        | 0           | **0.0**               |
| 1      | Bad — Irrelevant            | 0           | **0.0**               |
| 0      | Embarrassing                | 0           | **0.0**               |


**Key design choice:** Collapse the 3-class problem into a **binary classification with soft targets** (outputting a single scalar instead of a 3-dim softmax vector). This makes knowledge distillation more effective — the teacher produces a single comparable output value for margin computation.

---

## 3. Model Architecture

### 3.1 Previous Production Model (XEv1 — Baseline)

- **Base model:** Walmart in-house pre-trained BERT-Base (masked LM + prediction task pre-training)
- **Task:** Multi-class classification over 3 classes (class 0, 1, 2)
- **Input format:** `[CLS] query [SEP] title [SEP_t] PT [SEP_p] brand [SEP_b] color [SEP_c] gender [SEP_g]`
- **Head:** Non-linear layers → 3-dim classification vector → softmax → cross-entropy loss
- **Limitation:** Small training data (~6M QIPs due to human annotation cost), insufficient negative examples, label noise

---

### 3.2 Teacher Model — LLM (Mistral-7B / Llama2-7B)

**Architecture:**

- 7B-parameter open-source LLMs fine-tuned with **cross-encoder** architecture
- Classification based on the **last token** hidden state (causal LM convention)
- MLP head transforms last token representation → single scalar output $t(q, d)$
- Fine-tuning uses **LoRA** (Low-Rank Adaptation) for efficiency

**LoRA Hyperparameters:**

| Param         | Value                           |
| ------------- | ------------------------------- |
| LoRA rank     | 256                             |
| LoRA $\alpha$ | 128                             |
| Dropout       | 0.05                            |
| Learning rate | $1e{-5}$ (with decay scheduler) |
| Hardware      | 8× NVIDIA A100 40GB GPUs        |
| Optimizer     | AdamW                           |

**Input to teacher** (richer than student — includes item description):

```
Prompt: (query, item title, description, PT, brand, color, gender)
```

**Teacher Training Loss:**

The teacher is trained as a **binary classification model with soft targets** using cross-entropy loss:

$$\mathcal{L}*{teacher}(q) = \sum*{d \in \mathcal{D}*q} \left[ -y*{q,d} \cdot \log t(q,d) - (1 - y_{q,d}) \cdot \log(1 - t(q,d)) \right]$$

where $y_{q,d} \in 0, 0.5, 1$ is the soft relevance label derived from editorial feedback.

**Why soft targets?** The single scalar output (vs. 3-class softmax) makes knowledge distillation tractable — the student can directly regress the *margin* between teacher scores for different items.

---

### 3.3 Student Model — BERT-Base Cross-Encoder (XEv2)

**Architecture:**

- **Base:** BERT-Base (110M parameters), cross-encoder
- **Input:** `[CLS] query [SEP] [SEP_t] title [SEP_p] PT [SEP_b] brand [SEP_c] color [SEP_g] gender`
  - Unique separator tokens `[SEP_t]`, `[SEP_p]`, `[SEP_b]`, `[SEP_c]`, `[SEP_g]` are distinct `[unused]` BERT vocab tokens
  - **Item description excluded** — too long, violates production latency requirements
- **Representation:** `[CLS]` token hidden state after encoder pass
- **Head:** MLP → single scalar output $s(q, d)$

---

## 4. Knowledge Distillation Framework

### 4.1 Core Idea

Rather than training the student on raw teacher scores (pointwise), train it to **preserve the relative ranking margin** between any two items for a given query. This is motivated by the observation that different model architectures converge to different absolute scoring ranges — the *margin* is architecture-invariant.

### 4.2 Score Margin Definitions

For a query $q$ and any two documents $d_i, d_j \in \mathcal{D}_q$:

$$\Delta^t_{q, d_i, d_j} = t(q, d_i) - t(q, d_j) \quad \text{(teacher margin)}$$

$$\Delta^s_{q, d_i, d_j} = s(q, d_i) - s(q, d_j) \quad \text{(student margin)}$$

The student's goal: make $\Delta^s_{q,d_i,d_j} \approx \Delta^t_{q,d_i,d_j}$ for all item pairs.

### 4.3 Extended Margin-MSE Loss (Student Training Loss)

The student loss is computed over **all possible item pairs** for a given query $q$ (not just positive/negative sampled triplets):

$$\mathcal{L}_{student}(q) = \frac{2}{|\mathcal{D}_q|(|\mathcal{D}*q| - 1)} \sum*{\substack{d_i, d_j \in \mathcal{D}*q  1 \leq i < j \leq |\mathcal{D}q|}} \left( \Delta^t{q,d_i,d_j} - \Delta^s*{q,d_i,d_j} \right)^2$$

**Key differences from Hofstätter et al. (2020):**


| Aspect            | Hofstätter et al.                                 | This Work                                         |
| ----------------- | ------------------------------------------------- | ------------------------------------------------- |
| Triplet sampling  | $(q, d^+, d^-)$ — requires known relevance labels | All pairs $(q, d_i, d_j)$ — no true labels needed |
| Training data     | Same labeled set for teacher & student            | Student uses massive **unlabeled augmented** data |
| Label requirement | True labels required                              | Only teacher predictions required                 |


### 4.4 Pointwise CE Loss (Baseline for Ablation — XEv1.2)

The alternative pointwise cross-entropy loss using teacher's predictions as targets:

$$\mathcal{L}*{student'}(q) = \sum*{d \in \mathcal{D}*q} \left[ -t*{q,d} \cdot \log s(q,d) - (1 - t_{q,d}) \cdot \log(1 - s(q,d)) \right]$$

**Empirical finding:** Margin-MSE outperforms this significantly (see Section 6 ablation), especially on precision/recall.

---

## 5. Data Augmentation Strategy

### 5.1 Dataset Overview


| Dataset         | Total QIPs | Unique Queries | Unique Items | Class 2 % | Class 1 % | Class 0 % |
| --------------- | ---------- | -------------- | ------------ | --------- | --------- | --------- |
| human-judged_v1 | 6.0M       | 709K           | 2.3M         | 64.2%     | 19.7%     | 16.1%     |
| human-judged_v2 | 10M        | 1M             | 3.7M         | 63.6%     | 19.8%     | 16.6%     |
| llm-judged_v1   | **50M**    | 5.2M           | 15M          | N/A       | N/A       | N/A       |
| llm-judged_v2   | **110M**   | 5.2M           | 22.6M        | N/A       | N/A       | N/A       |
| llm-judged_v3   | **170M**   | 5.2M           | 29.4M        | N/A       | N/A       | N/A       |


**Note:** llm-judged datasets have no class distribution listed — they are unlabeled query-item pairs from **search log data**, pseudo-labeled by the Mistral-7B teacher model. Human-judged data is created by manually assessing the top-k (usually 10) items for sampled queries, following a 5-scale relevance guideline.

### 5.2 Augmentation Pipeline

```
Search Log Data (user queries + impressions)
        ↓
Sample query-item pairs (tail query focus)
        ↓
Run Mistral-7B teacher → generate t(q, d) for each pair
        ↓
Compute Δᵗ_{q,dᵢ,dⱼ} for all item pairs per query
        ↓
Train student with Margin-MSE on teacher-labeled pairs
```

**Why this matters:** Human annotation is expensive and sparse, especially for tail queries. LLM pseudo-labeling enables 28× scale-up (6M → 170M) with no manual effort.

### 5.3 Test Dataset

- **2,354 queries** randomly sampled from tail segment of search traffic
- Per query: top 10 products + up to 10 random products from remaining results
- Total: **32,586 QIPs**
- Collected *after* all training data — no data leakage
- Offline metrics from this set shown to correlate closely with online human evaluations

---

## 6. Experimental Setup

### 6.1 Teacher Model Training


| Config              | Value                              |
| ------------------- | ---------------------------------- |
| Models              | Llama2-7B, Mistral-7B-v0.1         |
| Framework           | PyTorch + HuggingFace Transformers |
| Fine-tuning method  | LoRA (cross-encoder architecture)  |
| Starting checkpoint | HuggingFace pretrained             |
| Training data       | human-judged_v1 (~6M QIPs)         |
| LoRA rank           | 256                                |
| LoRA α              | 128                                |
| Dropout             | 0.05                               |
| Learning rate       | $1e{-5}$ (decay scheduler)         |
| Hardware            | 8× NVIDIA A100 40GB                |


### 6.2 Student Model Training


| Config              | Value                                   |
| ------------------- | --------------------------------------- |
| Base model          | BERT-Base (cross-encoder)               |
| Starting checkpoint | XEv1.1 (soft-target CE fine-tuned BERT) |
| Learning rate       | $1e{-5}$                                |
| Loss                | Extended Margin-MSE                     |
| Training data       | llm-judged_v1/v2/v3 (50M–170M QIPs)     |


### 6.3 Online Serving Optimizations (XEv2 Production)

1. **Offline precomputation** — XEv2 scores for frequent (query, item) pairs cached as *query signals* via an offline pipeline
2. **Score caching** — real-time cache to minimize live inference calls
3. **TensorRT optimization** — operator fusion and intermediate representation optimization for runtime cross-encoder inference

---

## 7. Evaluation Metrics

### 7.1 Classification Task — Recall at Fixed Precision

Measures percentage of relevant products retrieved at a fixed precision operating point on the golden test set:

- $R@P=95$ — Recall when precision is fixed at 95%
- $R@P=90$ — Recall when precision is fixed at 90%

All reported as **relative improvement (%)** over XEv1 baseline.

### 7.2 Ranking Task — NDCG

Standard **Normalized Discounted Cumulative Gain**:

$$\text{NDCG}@k = \frac{\text{DCG}@k}{\text{IDCG}@k}, \quad \text{DCG}@k = \sum_{i=1}^{k} \frac{2^{rel_i} - 1}{\log_2(i+1)}$$

- $\text{NDCG}@5$ — ranking quality for top 5 documents
- $\text{NDCG}@10$ — ranking quality for top 10 documents

Reported as relative improvement over XEv1 baseline.

---

## 8. Offline Experiment Results

### 8.1 Teacher Model Comparison (Table 4)

All models fine-tuned on human-judged_v1. Baseline = XEv1.


| Model           | Train Data     | Start Ckpt        | R@P=95%     | R@P=90%    | NDCG@5     | NDCG@10    |
| --------------- | -------------- | ----------------- | ----------- | ---------- | ---------- | ---------- |
| XEv1 (Baseline) | human-judged_1 | Walmart BERT-Base | 0%          | 0%         | 0%         | 0%         |
| Llama2-7B       | human-judged_1 | HuggingFace       | +11.84%     | +5.57%     | +1.02%     | +0.8%      |
| **Mistral-7B**  | human-judged_1 | HuggingFace       | **+13.27%** | **+6.52%** | **+1.33%** | **+1.03%** |


→ **Mistral-7B selected as teacher** for pseudo-labeling the augmented dataset.

### 8.2 BERT-Base Student Ablation (Table 5)


| Model           | Train Data     | Loss           | Start Ckpt          | R@P=95%     | R@P=90%    | NDCG@5    | NDCG@10    |
| --------------- | -------------- | -------------- | ------------------- | ----------- | ---------- | --------- | ---------- |
| XEv1 (baseline) | human-judged_1 | multi-class CE | Walmart pre-trained | 0%          | 0%         | 0%        | 0%         |
| XEv1.1          | human-judged_2 | soft-target CE | Walmart pre-trained | +9.99%      | +4.38%     | +0.77%    | +0.66%     |
| XEv1.2          | llm-judged_1   | **CE**         | XEv1.1              | -2.28%      | +2.01%     | +1.16%    | +0.89%     |
| XEv1.3          | llm-judged_1   | **Margin MSE** | XEv1.1              | +12.55%     | +5.92%     | +1.24%    | +0.92%     |
| XEv1.4          | llm-judged_2   | Margin MSE     | XEv1.1              | **+13.27%** | +5.92%     | +1.36%    | +1.04%     |
| **XEv2**        | llm-judged_3   | Margin MSE     | XEv1.1              | +12.84%     | **+6.04%** | **+1.5%** | **+1.04%** |


---

## 9. Ablation Study — Research Questions

### RQ1: Margin-MSE vs. Cross-Entropy Loss (Same Architecture)

**Experiment:** XEv1.2 vs XEv1.3 — identical data (llm-judged_1), only loss function differs.

**Results:**

- XEv1.2 (CE) at R@P=95%: **−2.28%** (degrades vs baseline!)
- XEv1.3 (Margin-MSE) at R@P=95%: **+12.55%**
- Relative gain of Margin-MSE over CE: **+14.83% at R@P=95%**, **+3.91% at R@P=90%**

**Insight:** Even when teacher and student share the same cross-encoder architecture (same scoring range), learning the *relative margin* between item pairs is significantly more effective than regressing teacher's pointwise scores. Pointwise CE on LLM-labeled data can even hurt precision/recall.

---

### RQ2: Does Large-Scale Unlabeled Data Help?

**Experiment:** XEv1.3 (50M) → XEv1.4 (110M) → XEv2 (170M), all using Margin-MSE.

**Results:**


| Dataset Size  | NDCG@5    | NDCG@10    | R@P=95% |
| ------------- | --------- | ---------- | ------- |
| 50M (XEv1.3)  | +1.24%    | +0.92%     | +12.55% |
| 110M (XEv1.4) | +1.36%    | +1.04%     | +13.27% |
| 170M (XEv2)   | **+1.5%** | **+1.04%** | +12.84% |


**Insight:**

- NDCG metrics improve consistently as data scales from 50M → 170M
- Precision/recall appears to **plateau** around 110M–170M
- More LLM-labeled data = better knowledge transfer, but with diminishing returns

---

### RQ3: Can a 110M Student Match a 7B Teacher?

**Comparison: XEv1.4 / XEv2 vs. Mistral-7B teacher**


| Metric  | Mistral-7B Teacher | XEv1.4 Student      | XEv2 Student        |
| ------- | ------------------ | ------------------- | ------------------- |
| R@P=95% | +13.27%            | **+13.27%** (tie)   | +12.84%             |
| R@P=90% | +6.52%             | +5.92%              | +6.04%              |
| NDCG@5  | +1.33%             | **+1.36%** (better) | **+1.5%** (better)  |
| NDCG@10 | +1.03%             | **+1.04%** (better) | **+1.04%** (better) |


**Insight:** The 110M student is **60× smaller** than the 7B teacher yet achieves comparable or better performance on ranking (NDCG) metrics. This demonstrates that with enough augmented teacher-labeled data, model capacity is not the bottleneck for knowledge distillation.

---

### RQ4: Can the Student Learn Without Item Description?

The teacher model includes item description in its input — LLMs can effectively process long text. The student excludes it for latency compliance.

**Finding:** Despite fewer input features, the student achieves performance on par with the teacher.

**Implication:** The item description signal is implicitly captured in the teacher's output scores and transferred to the student through the Margin-MSE loss — even without explicit access to that feature.

---

## 10. Online Experiments

### 10.1 Manual Human Evaluation (Table 6)

Human assessors rated top-10 results for tail queries, comparing XEv2 (variation) vs XEv1 (control):


| Metric  | Lift       | P-value            |
| ------- | ---------- | ------------------ |
| NDCG@5  | **+1.07%** | 0.00 (significant) |
| NDCG@10 | **+0.87%** | 0.01 (significant) |


### 10.2 Interleaving Test

- **Method:** Each user shown interleaved results from control (XEv1) and variation (XEv2) models over 14 days
- **Metric:** ATC@40 (Add-to-Cart count in top 40 positions)
- **Result:** ATC-lift of **+0.06%** (P-value = 0.00) — significant improvement in user engagement

### 10.3 Online A/B Test (Table 7)

**Period:** August 26 – September 9, 2024 (2 weeks), production tail traffic


| Metric                          | Improvement |
| ------------------------------- | ----------- |
| ATC Rate per Session            | **+0.8%**   |
| ATC Rate per Visitor            | **+1.2%**   |
| Search Session Abandonment Rate | **−0.6%**   |
| Clicks Needed before ATC Event  | **−1.1%**   |


All results statistically significant (p < 0.05). These results directly led to **XEv2's production deployment in October 2024**.

---

## 11. Key Insights & Takeaways

### 11.1 Architectural Insights

- **Soft-label single-output training** of the teacher (vs multi-class) is critical for effective distillation — it produces a single comparable scalar for margin computation
- **Margin-MSE loss** works even when teacher and student share the same architecture — the pairwise learning signal is inherently more robust than pointwise regression
- **LoRA** is sufficient for fine-tuning 7B LLMs on $O(10^6)$ datasets; full fine-tuning does not add value at this scale

### 11.2 Data Scaling Insights

- LLM pseudo-labeling scales the training set by **28×** (6M → 170M) at near-zero cost
- Scaling data improves NDCG consistently but precision/recall plateaus beyond ~110M QIPs
- The student model does not need *labeled* data for distillation — only teacher predictions

### 11.3 Production Engineering Insights

- Precomputing and caching scores for frequent pairs eliminates most real-time inference overhead
- TensorRT operator fusion enables practical serving latency for cross-encoders in production
- The XEv2 model now powers **tail queries** specifically — head/torso queries are a future target

---

## 12. Limitations & Future Work


| Limitation                                                      | Planned Future Work                                           |
| --------------------------------------------------------------- | ------------------------------------------------------------- |
| Teacher trained only on human-judged_v1 (not v2)                | Experiment with larger human-labeled teacher training data    |
| Query attributes (e.g., query product type) not used in teacher | Incorporate query attributes into teacher inputs              |
| Student optimizes relevance only                                | Multi-objective loss combining relevance + engagement metrics |
| XEv2 deployed only for tail queries                             | Expand to head/torso query segments                           |


---

## 13. Connections to Prior Work


| Reference                                    | Relation                                                                                                       |
| -------------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| Hofstätter et al. (2020) — Margin-MSE        | Direct extension: original requires labeled data; this work removes that constraint via unlabeled augmentation |
| Vo et al. (2024) — SIGIR eCom                | Predecessor work from same team on KD for e-commerce                                                           |
| Mehrdad et al. (2024) — LLMs for Relevance   | Source of teacher LLM fine-tuning methodology and hyperparameters                                              |
| Sun et al. (2023) — Instruction Distillation | Alternative approach: pairwise → pointwise ranking distillation                                                |
| Hinton (2015)                                | Original KD paper: knowledge transfer via soft targets from large model                                        |


---

## 14. Quick Reference — Symbol Glossary


| Symbol                  | Meaning                                                               |
| ----------------------- | --------------------------------------------------------------------- |
| $q$                     | Search query                                                          |
| $d$                     | Product document                                                      |
| $\mathcal{D}_q$         | Document collection for query $q$                                     |
| $t(q,d)$                | Teacher relevance score (scalar)                                      |
| $s(q,d)$                | Student relevance score (scalar)                                      |
| $y_{q,d} \in 0, 0.5, 1$ | Soft relevance label                                                  |
| $\Delta^t_{q,d_i,d_j}$  | Teacher score margin between $d_i$ and $d_j$ for query $q$            |
| $\Delta^s_{q,d_i,d_j}$  | Student score margin between $d_i$ and $d_j$ for query $q$            |
| $\mathcal{L}_{teacher}$ | Teacher binary cross-entropy loss with soft targets                   |
| $\mathcal{L}_{student}$ | Student extended Margin-MSE loss                                      |
| XEv1                    | Previous production cross-encoder (BERT-Base, multi-class CE)         |
| XEv2                    | Deployed student model (BERT-Base, Margin-MSE, 170M LLM-labeled QIPs) |
| QIP                     | Query-Item Pair                                                       |
| ATC                     | Add-to-Cart                                                           |
| R@P=k%                  | Recall at Precision fixed at k%                                       |


