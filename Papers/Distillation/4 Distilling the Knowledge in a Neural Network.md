## Distilling the Knowledge in a Neural Network


| Field                    | Details                                                                                                                                      |
| ------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------- |
| **Title**                | Distilling the Knowledge in a Neural Network                                                                                                 |
| **Authors**              | Geoffrey Hinton†, Oriol Vinyals†, Jeff Dean (Google Inc.)                                                                                    |
| **ArXiv**                | arXiv:1503.02531v1 stat.ML — 9 Mar 2015                                                                                                      |
| **† Equal contribution** |                                                                                                                                              |
| **Significance**         | The foundational paper that coined the term "distillation" and defined the modern KD paradigm. Cited by virtually every subsequent KD paper. |


## 1. Core Intuition & Motivation

### 1.1 The Biological Analogy

> "Many insects have a larval form optimized for extracting energy and nutrients, and a completely different adult form optimized for traveling and reproduction."

Training stage ↔ larva: optimized for learning structure from vast data, no real-time constraints.
Deployment stage ↔ adult: optimized for latency and compute efficiency.

**Key insight:** We should be willing to train extremely cumbersome models at training time if it helps us extract structure from data, then *separately* compress that knowledge into a deployable model.

### 1.2 What is "Knowledge" in a Trained Model?

Traditional view: knowledge = learned parameter values (weights).

**Hinton's view:** Knowledge is a **learned mapping from input vectors to output vectors** — specifically, the *generalization behavior* encoded in the probability distributions over all classes, not just the argmax prediction.

A model trained to classify BMW images vs. garbage trucks vs. carrots assigns:

- $P(\text{garbage truck} \mid \text{BMW image}) \gg P(\text{carrot} \mid \text{BMW image})$

Even though both are tiny, their **ratio** carries rich semantic similarity information. This structure is completely lost when using hard (one-hot) targets.

### 1.3 The Problem with Hard Targets

Standard training maximizes $\log P(\text{correct class})$ — a **one-hot target** of 1 for the correct class, 0 for all others. This discards the relative probability structure over incorrect classes entirely.

**Soft targets** from a trained model encode:

- Which classes are similar/confusable
- The degree of inter-class similarity
- Implicit data augmentation signal (a "2" that looks like a "3" vs. one that looks like a "7")

This information provides **more signal per training example** and **lower gradient variance** than hard targets → the student can learn more from less data.

## 2. The Distillation Mechanism

### 2.1 Temperature-Scaled Softmax

Standard softmax for class $i$ with logit $z_i$:

$$q_i = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)} \tag{1}$$

- $T = 1$: standard softmax (sharp distribution)
- $T > 1$: **softer** probability distribution — smaller classes get higher relative probability, more information in the distribution
- $T \to \infty$: uniform distribution

**Purpose of high $T$:** The teacher model at $T=1$ produces near-zero probabilities for incorrect classes. Raising $T$ amplifies these small probabilities, revealing the rich inter-class similarity structure that is otherwise invisible.

### 2.2 The Distillation Training Procedure

**Step 1:** Train the teacher (cumbersome) model to convergence.

**Step 2:** Run teacher at temperature $T = T^*$ to generate soft targets $p_i$ for each training example.

**Step 3:** Train the student model with the **same** high temperature $T = T^*$ to match these soft targets (minimize cross-entropy against $p_i$).

**Step 4:** At inference time, the student uses $T = 1$.

### 2.3 Combined Objective (When Hard Labels Are Available)

When the correct hard labels $y$ are known, the student is trained with a **weighted combination** of two losses:

$$\mathcal{L} = \alpha \cdot \mathcal{L}*{\text{soft}} + (1 - \alpha) \cdot \mathcal{L}*{\text{hard}} \tag{combined}$$

where:

- $\mathcal{L}_{\text{soft}} = \text{CE}(\text{soft targets from teacher at } T^*, \text{ student at } T^*)$ — cross-entropy against teacher soft targets, computed at high temperature
- $\mathcal{L}_{\text{hard}} = \text{CE}(\text{hard labels}, \text{ student at } T=1)$ — standard cross-entropy against one-hot labels

**Best results:** $\alpha \gg (1-\alpha)$ — much higher weight on soft targets than hard labels.

### 2.4 The $T^2$ Gradient Scaling Correction

**Critical implementation detail:** The soft target gradients are scaled by $1/T^2$. When both objectives are used, to keep their relative contributions constant as $T$ is varied, the soft-target loss must be **multiplied by $T^2$**:

$$\mathcal{L} = T^2 \cdot \mathcal{L}*{\text{soft}} + \mathcal{L}*{\text{hard}}$$

Without this correction, increasing $T$ would disproportionately shrink the soft-target gradients, making them negligible.

## 3. Theoretical Analysis: Matching Logits is a Special Case

### 3.1 Gradient of the Distillation Loss

Each training example contributes a cross-entropy gradient $\partial C / \partial z_i$ with respect to each logit $z_i$ of the student. Let:

- $z_i$ = student logits
- $v_i$ = teacher logits
- $q_i$ = student soft probabilities (at temperature $T$)
- $p_i$ = teacher soft probabilities (at temperature $T$)

The gradient is:

$$\frac{\partial C}{\partial z_i} = \frac{1}{T}(q_i - p_i) = \frac{1}{T}\left(\frac{e^{z_i/T}}{\sum_j e^{z_j/T}} - \frac{e^{v_i/T}}{\sum_j e^{v_j/T}}\right) \tag{2}$$

### 3.2 High-Temperature Approximation

When $T$ is high relative to logit magnitudes ($|z_i/T| \ll 1$), use first-order Taylor expansion $e^x \approx 1 + x$:

$$\frac{\partial C}{\partial z_i} \approx \frac{1}{T}\left(\frac{1 + z_i/T}{N + \sum_j z_j/T} - \frac{1 + v_i/T}{N + \sum_j v_j/T}\right) \tag{3}$$

### 3.3 Zero-Meaned Logits Simplification

Assume logits are zero-meaned separately for each transfer case: $\sum_j z_j = \sum_j v_j = 0$. Then equation (3) simplifies to:

$$\frac{\partial C}{\partial z_i} \approx \frac{1}{NT^2}(z_i - v_i) \tag{4}$$

**Key result:** In the high-temperature limit with zero-meaned logits, distillation is equivalent to minimizing:

$$\frac{1}{2}(z_i - v_i)^2$$

i.e., **logit matching (MSE between student and teacher logits)** is a special case of distillation.

### 3.4 Implications

- At **low temperatures**: the gradient is dominated by the large positive logits (correct class). The network ignores the very negative logits — these might be noisy since they are barely constrained by the training objective.
- At **high temperatures**: all logits receive roughly equal gradient weight, including the informative but small negative logits.
- **Intermediate temperatures work best** when the student is much smaller than the teacher — small student benefits from seeing the full similarity structure but not the noise in very negative logits.

## 4. Experiment 1: MNIST

### 4.1 Setup


| Model                     | Architecture                      | Regularization                        | Test Errors |
| ------------------------- | --------------------------------- | ------------------------------------- | ----------- |
| Large teacher net         | 2 hidden layers × 1200 ReLU units | Dropout + weight constraints + jitter | **67**      |
| Small student (baseline)  | 2 × 800 ReLU, no regularization   | None                                  | **146**     |
| Small student (distilled) | 2 × 800 ReLU                      | Soft targets from teacher @ $T=20$    | **74**      |


**Finding:** Distillation from teacher soft targets alone (no hard label regularization) reduces student errors from 146 → 74, nearly matching the heavily regularized large teacher.

### 4.2 Effect of Temperature and Model Size

- **300+ units/layer:** All temperatures $T > 8$ give similar results — large student captures enough capacity to absorb the full soft-target distribution.
- **30 units/layer:** Temperatures $T \in [2.5, 4]$ work significantly better than higher or lower — intermediate $T$ optimal when student is severely capacity-limited.

### 4.3 Generalization to Unseen Classes (Zero-Shot Transfer)

**Experiment:** Remove all "3"s from the distillation transfer set. The student never sees a "3" during training.

Results:

- Student makes 206 total test errors, **133 on 1010 test 3s**
- Root cause: learned bias for class "3" is too low (the student never saw this class explicitly)
- After correcting bias by +3.5: **109 errors total, only 14 on 3s** → **98.6% of test 3s correctly classified**

**Insight:** The soft targets from the teacher *implicitly teach the student about class 3* through the inter-class similarity structure encoded in the distributions for classes 2, 8, etc. This is knowledge that no hard-label training could transfer.

## 5. Experiment 2: Speech Recognition (ASR)

### 5.1 System Architecture


| Component      | Details                                           |
| -------------- | ------------------------------------------------- |
| Task           | DNN acoustic model for ASR (Android voice search) |
| Architecture   | 8 hidden layers × 2560 ReLU units + softmax       |
| Output classes | 14,000 HMM states                                 |
| Input          | 26 frames × 40 Mel-scaled filterbank coefficients |
| Parameters     | ~85M                                              |
| Training data  | ~~2,000 hours of English speech (~~700M examples) |


**Training objective:**

$$\boldsymbol{\theta} = \arg\max_{\boldsymbol{\theta}'} P(h_t \mid \mathbf{s}_t; \boldsymbol{\theta}')$$

where $\mathbf{s}_t$ = acoustic observations at time $t$, $h_t$ = correct HMM state from forced alignment.

### 5.2 Ensemble + Distillation Results (Table 1)


| System                     | Test Frame Accuracy | WER       |
| -------------------------- | ------------------- | --------- |
| Baseline (single model)    | 58.9%               | 10.9%     |
| 10× Ensemble               | 61.1%               | 10.7%     |
| **Distilled single model** | **60.8%**           | **10.7%** |


**Key finding:** A single distilled model achieves the same WER as an ensemble of 10 models, while being as cheap to serve as a single model. **>80% of the ensemble's frame accuracy improvement is transferred to the distilled model.**

### 5.3 Implementation Details

- Temperatures tried: $T \in 1, 2, 5, 10$
- Hard target weight: 0.5 (relative to soft target loss)
- Best temperature: $T = 2$ (bold in the paper)
- 10 independently trained models with random initialization for diversity (data subsetting gave no additional benefit)

## 6. Soft Targets as Regularizers

### 6.1 The Regularization Effect

Soft targets encode a compact representation of all the **regularities discovered** by the teacher from the full training set. A student trained on soft targets effectively "inherits" the teacher's generalization knowledge.

**Demonstration (speech model, Table 5):**


| System           | Training Set          | Train Frame Acc | Test Frame Acc  |
| ---------------- | --------------------- | --------------- | --------------- |
| Baseline         | 100% (~700M examples) | 63.4%           | **58.9%**       |
| Baseline         | 3% (~20M examples)    | 67.3%           | 44.5% (overfit) |
| **Soft Targets** | **3%**                | **65.4%**       | **57.0%**       |


Training on **3% of data with soft targets** recovers 57.0% test accuracy vs 58.9% with full data using hard labels. This is a **remarkable regularization effect** — the soft targets carry enough information about the full data distribution that even 20M examples suffice.

**Additional observation:** The soft-target model did not require early stopping — it simply converged to 57% without overfitting, unlike the hard-label 3% model which peaked at 44.5% and deteriorated.

### 6.2 Why Soft Targets Are Such Effective Regularizers

1. **High entropy distributions** → more information per example → lower gradient variance
2. **Implicit data augmentation** → soft targets encode which samples look like which other classes
3. **Knowledge of incorrect answers** → the similarity structure over all classes constrains the student's learned manifold

## 7. Specialist Models for Very Large Datasets

### 7.1 Motivation

For datasets with 15,000+ classes (e.g., Google's JFT: 100M images, 15K labels), training a full ensemble is computationally infeasible. **Specialist models** offer a practical alternative.

### 7.2 Specialist Model Design

**Generalist model:** Trained on all classes.

**Specialist model $m$:** Trained on data enriched in a confusable subset $S^m$ of classes:

- Training set: 50% from $S^m$, 50% random sample from rest
- All non-specialist classes collapsed into a single **dustbin class** → reduced softmax size
- Initialized from the generalist's weights → retains lower-level feature representations
- Bias correction: logit of dustbin class incremented by $\log(\text{oversample ratio})$

### 7.3 Assigning Classes to Specialists

Apply **K-means clustering** to columns of the **covariance matrix** of the generalist's predictions. Classes frequently predicted together are grouped into the same specialist's subset.

Example clusters (Table 2):

- JFT 1: Tea party, Easter, Bridal shower, Baby shower, Easter Bunny
- JFT 2: Bridge, Cable-stayed bridge, Suspension bridge, Viaduct, Chimney
- JFT 3: Toyota Corolla E100, Opel Signum, Opel Astra, Mazda Familia

### 7.4 Inference with Specialist Ensembles

Given input $\mathbf{x}$:

**Step 1:** Run generalist → find $k$ = top-$n$ most probable classes (in experiments, $n=1$).

**Step 2:** Identify active specialist set $A_k$ = all specialist models $m$ where $S^m \cap k \neq \emptyset$.

**Step 3:** Find full probability distribution $\mathbf{q}$ over all classes that minimizes:

$$KL(\mathbf{p}^g, \mathbf{q}) + \sum_{m \in A_k} KL(\mathbf{p}^m, \mathbf{q}) \tag{5}$$

where $\mathbf{p}^g$ is the generalist distribution and $\mathbf{p}^m$ is each specialist's distribution. Solved via gradient descent on logits $\mathbf{z}$ where $\mathbf{q} = \text{softmax}(\mathbf{z})$.

### 7.5 JFT Results (Table 3 & 4)


| System                 | Conditional Test Acc | Test Acc  |
| ---------------------- | -------------------- | --------- |
| Baseline (generalist)  | 43.1%                | 25.0%     |
| + 61 Specialist models | 45.9%                | **26.1%** |


Accuracy improvement increases monotonically with the number of specialists covering a given class:


| # Specialists Covering Class | Relative Accuracy Improvement |
| ---------------------------- | ----------------------------- |
| 0                            | 0.0%                          |
| 1                            | +3.4%                         |
| 3                            | +8.8%                         |
| 5                            | +11.1%                        |
| 9                            | **+16.6%**                    |
| 10+                          | +14.1%                        |


**Practical advantage over Mixtures of Experts:** Specialists train independently in parallel (a few days vs. many weeks for the generalist). Gating is done post-hoc by the generalist, not jointly — fully parallelizable.

## 8. Relationship to Mixtures of Experts


| Aspect                | Specialist Models (Hinton)               | Mixtures of Experts                                        |
| --------------------- | ---------------------------------------- | ---------------------------------------------------------- |
| Expert assignment     | Post-hoc via generalist predictions      | Learned jointly by gating network                          |
| Training dependencies | **Independent** — fully parallelizable   | Coupled — each expert's training set depends on all others |
| Gating                | Based on generalist top-$n$ predictions  | Learned discriminative performance                         |
| Scalability           | Excellent — train independently          | Poor — gating network creates serial dependency            |
| Subset definition     | Confusion matrix / covariance clustering | Emergent from joint training                               |


## 9. Key Theoretical Contributions

### 9.1 The Temperature Abstraction

Equation (1) with temperature $T$ unifies several existing approaches:


| $T$                      | Behavior                      | Equivalent To                            |
| ------------------------ | ----------------------------- | ---------------------------------------- |
| $T = 1$                  | Standard softmax              | Hard-label training                      |
| $T \to \infty$           | Uniform distribution          | Matches logits (MSE) in zero-meaned case |
| $T = T^*$ (intermediate) | Soft probability distribution | Full distillation                        |


### 9.2 Logit Matching as Special Case of Distillation

From Section 3.3, in the limit $T \to \infty$ with zero-meaned logits:

$$\frac{\partial C}{\partial z_i} \approx \frac{1}{NT^2}(z_i - v_i)$$

This corresponds to minimizing $\frac{1}{2}(z_i - v_i)^2$, which is exactly the **logit-matching objective** proposed by Caruana et al. (2006). Hinton et al. subsume it as a limiting case.

### 9.3 Why the Ratio of Small Probabilities Matters

For MNIST: one version of a "2" might have:

- $P(\text{3} \mid \text{2-image}) = 10^{-6}$
- $P(\text{7} \mid \text{2-image}) = 10^{-9}$

And for another version the ratio is reversed. This ratio ($10^{-6}$ vs $10^{-9}$) defines the *similarity structure* — which 2s look like 3s and which look like 7s. At $T=1$, both are effectively 0 in the CE loss. At $T=20$, these ratios become visible gradients, and the student learns this structure.

## 10. Practical Guidelines Derived from the Paper


| Scenario                             | Recommendation                                                                                              |
| ------------------------------------ | ----------------------------------------------------------------------------------------------------------- |
| Large student model                  | Use high temperature ($T > 8$), outcome similar across temperatures                                         |
| Small/limited-capacity student       | Use intermediate temperature ($T \approx 2.5$–$4$)                                                          |
| Hard labels available                | Combine: $T^2 \cdot \mathcal{L}*{\text{soft}} + \mathcal{L}*{\text{hard}}$, weight soft targets much higher |
| Rare/missing classes in transfer set | Distillation still transfers knowledge; adjust biases post-hoc                                              |
| Large dataset, many classes          | Use specialist models initialized from generalist                                                           |
| Specialist overfitting               | Use soft targets from generalist for non-specialist classes                                                 |
| Transfer set                         | Can use original training set; unlabeled data also works                                                    |


## 11. Connection to the Other KD Papers in This Reading List

### 11.1 Shang et al. (WWW '25) — Walmart KD

- Directly extends Hinton's soft-target framework
- Teacher trained with **soft targets** ($y \in 0, 0.5, 1$) — analogous to Hinton's temperature-scaled distribution
- Student trained with **Margin-MSE** rather than CE — goes beyond output matching to *margin* matching
- Augments the transfer set massively (6M → 170M) — Hinton's paper notes unlabeled transfer data works; Shang et al. scale this to an extreme
- **Connection to logit matching:** Margin-MSE is a generalization of the logit-matching special case (Eq. 4), applied to *score differences* between item pairs rather than individual logits

### 11.2 Xia et al. (WWW '26) — Meituan CRSD

- Addresses Hinton's framework limitation: output-only imitation doesn't transfer the *reasoning process*
- CRSD goes beyond distilling *what* the teacher outputs to distilling *how* the teacher reasons (via CoT reasoning paths)
- The InfoNCE contrastive loss ($\mathcal{L}_{align}$) can be seen as a more sophisticated version of Hinton's "soft target" — instead of soft class probabilities, it uses the full representation vector of the reasoning-augmented model as the target
- The temperature $\tau$ in InfoNCE plays the same role as $T$ in Hinton: controlling the sharpness of the similarity distribution

### 11.3 The Evolution of KD from Hinton to Today

```
Hinton 2015: Soft targets via temperature-scaled softmax
     ↓ Output-level → distribution matching
Hofstätter 2020: Margin-MSE → pairwise score matching
     ↓ Still output-level, but pairwise
Shang 2025: Scale transfer set 28× via LLM pseudo-labels
     ↓ Output-level with massive data augmentation
Xia 2026: CRSD → process-level reasoning internalization
     ↓ Self-distillation eliminates architectural gap
```

## 12. Quick Reference — Symbol Glossary


| Symbol                      | Meaning                                                                  |
| --------------------------- | ------------------------------------------------------------------------ |
| $z_i$                       | Logit (pre-softmax activation) for class $i$ in the student              |
| $v_i$                       | Logit for class $i$ in the teacher (cumbersome) model                    |
| $q_i$                       | Student's soft probability for class $i$ at temperature $T$              |
| $p_i$                       | Teacher's soft probability for class $i$ at temperature $T$              |
| $T$                         | Softmax temperature ($T=1$: standard; $T>1$: softer distribution)        |
| $N$                         | Number of classes                                                        |
| $\partial C / \partial z_i$ | Cross-entropy gradient w.r.t. student logit $z_i$                        |
| $\mathcal{L}_{\text{soft}}$ | Cross-entropy loss against teacher's soft targets (at temperature $T^*$) |
| $\mathcal{L}_{\text{hard}}$ | Standard cross-entropy loss against one-hot labels (at $T=1$)            |
| $\alpha$                    | Weight on soft-target loss in combined objective                         |
| $S^m$                       | Specialist model $m$'s confusable class subset                           |
| $A_k$                       | Active set of specialists for input with top-$n$ classes $k$             |
| $\mathbf{p}^g$              | Generalist model's probability distribution                              |
| $\mathbf{p}^m$              | Specialist model $m$'s probability distribution                          |
| $h_t$                       | HMM state at time $t$ (speech experiment)                                |
| $\mathbf{s}_t$              | Acoustic observations at time $t$ (speech experiment)                    |
| WER                         | Word Error Rate                                                          |


