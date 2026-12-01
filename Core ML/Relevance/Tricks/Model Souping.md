## Model Souping

Model souping is a technique where you **average the weights of multiple fine-tuned checkpoints** of the same base model to produce a single, better-performing model — no additional training required.

Introduced in **"Model Soups: Averaging Weights of Multiple Fine-Tuned Models Improves Accuracy and Out-of-Distribution Generalization"** (Wortsman et al., ICML 2022).

---

## The Core Idea

Instead of picking the single best checkpoint from a hyperparameter sweep, you **merge several of them**:

Copy

```
Base Model
    │
    ├──► Fine-tune (lr=1e-4, wd=0.01)  ──► θ₁
    ├──► Fine-tune (lr=5e-5, wd=0.001) ──► θ₂
    ├──► Fine-tune (lr=2e-4, wd=0.1)   ──► θ₃
    └──► Fine-tune (lr=1e-4, aug=heavy) ──► θ₄
                                            │
                            θ_soup = (θ₁ + θ₂ + θ₃ + θ₄) / 4
```

The "soup" is just the **unweighted arithmetic mean** of the weight tensors.

---

## Why Does This Work?

This seems like it shouldn't work — averaging parameters from different runs sounds like it would just produce a confused model. The reason it works comes down to the **loss landscape geometry**.

### Key insight — flat loss basins

When multiple models are fine-tuned from the **same pre-trained checkpoint**, they tend to converge into the **same loss basin** rather than separate basins:

Copy

```
Loss
 │        Basin A              Basin B
 │    ╲               /    ╲           /
 │     ╲  θ₁  θ₂  θ₃/      ╲         /
 │      ╲____________/       \_______/
 │
 └──────────────────────────────────── θ space
         ↑
    θ_soup sits in the same basin,
    often at a flatter/lower point
```

If models are in **different basins** (e.g., different random initializations), averaging collapses into a high-loss ridge between them — that's why this only works when starting from the same base.

### Why the average is often better than any individual:

1. **Variance reduction** — each checkpoint overfits slightly to its hyperparameters; averaging cancels out these idiosyncratic errors
2. **Flatter minima** — the average point tends to sit in a flatter region of the loss surface, which correlates with better generalization
3. **Implicit ensembling** — you get ensemble-like diversity benefits without the inference cost of running multiple models

---

## The Three Types of Soups

The paper introduced three variants:

|Type|Method|When to use|
|---|---|---|
|**Uniform soup**|Simple unweighted average of all models|Default — this is what EmbeddingGemma uses|
|**Greedy soup**|Add models one by one; only keep if validation performance improves|When you want to filter bad checkpoints|
|**Learned soup**|Learn scalar weights $\alpha_i$ per model via a small held-out set|When checkpoints vary significantly in quality|

Python

Copy

```python
# Uniform soup — as simple as it gets
soup = {}
for key in model_1.state_dict():
    soup[key] = (model_1[key] + model_2[key] + model_3[key]) / 3
```

---

## Results from the Paper

Tested on CLIP fine-tuned for ImageNet:

|Method|ImageNet Acc|Out-of-Distribution Acc|
|---|---|---|
|Best single model|75.6%|59.2%|
|Uniform soup (72 models)|76.6%|60.8%|
|Greedy soup|**76.6%**|**61.0%**|

The gains on **out-of-distribution** data are more significant than in-distribution — souping improves generalization, not just peak accuracy.

---

## How EmbeddingGemma Uses It

From the [[EmbeddingGemma Paper Summary]]:

> Unweighted averaging of multiple fine-tuning checkpoints (different epochs, learning rates, data mixtures). Best individual checkpoint scored **60.4**; the soup scored **61.2** — a free +0.8 MTEB points with zero extra training.

Copy

```
SFT checkpoint @ epoch 2  ──┐
SFT checkpoint @ epoch 4  ──┼──► average weights ──► final model (61.2)
SFT checkpoint @ epoch 6  ──┘        vs
Best single checkpoint alone ──────────────────────► 60.4
```

---

## Model Souping vs SLERP (Qwen3's approach)

This is the key contrast between the two papers:

| Model             | Souping                                   | SLERP                                                                                              |
| ----------------- | ----------------------------------------- | -------------------------------------------------------------------------------------------------- |
| **Interpolation** | Arithmetic mean — Euclidean straight line | Geodesic on unit hypersphere                                                                       |
| **Weight space**  | Linear                                    | Angular / spherical                                                                                |
| **Formula**       | $\theta = \frac{1}{N}\sum_i \theta_i$     | $\theta(t) = \frac{\sin(1-t)\Omega}{\sin\Omega}\theta_A + \frac{\sin t\Omega}{\sin\Omega}\theta_B$ |
| **Preserves**     | Euclidean midpoint                        | Angular structure between weight vectors                                                           |
| **# models**      | Any number                                | Typically pairwise (then chained)                                                                  |
| **Used by**       | EmbeddingGemma                            | Qwen3 Embedding                                                                                    |

**When does SLERP matter over simple averaging?** When the weight vectors are significantly different in direction (large $\Omega$), the straight-line midpoint undershoots the surface of the hypersphere — SLERP stays on it. For small angular differences, both are nearly identical.

---

## SLERP, TIES, and DARE — Model Merging in Depth

All three are **model merging** techniques — combining multiple fine-tuned models into one without retraining. They each solve a different problem with naive weight averaging.

---

### The Setup — Task Vectors

All three methods are built around the concept of a **task vector** (introduced by Ilharco et al., 2023):

$$\tau_i = \theta_{\text{fine-tuned}_i} - \theta_{\text{pretrained}}$$

This is the _delta_ — what fine-tuning added on top of the base model. Merging models is really about merging these deltas intelligently.

Copy

```
θ_pretrained
     │
     ├──► fine-tune on Task A ──► θ_A   →   τ_A = θ_A - θ_pretrained
     ├──► fine-tune on Task B ──► θ_B   →   τ_B = θ_B - θ_pretrained
     └──► fine-tune on Task C ──► θ_C   →   τ_C = θ_C - θ_pretrained
Naive merge: θ_merged = θ_pretrained + (τ_A + τ_B + τ_C) / 3
```

Naive averaging works okay for model souping (same task, different hyperparameters), but breaks down when merging **different tasks or significantly different checkpoints**. That's what TIES and DARE fix.

---

### 1. SLERP — Spherical Linear Interpolation

**Paper:** Applied to model merging from computer graphics quaternion interpolation; popularized for LLMs by the mergekit community (~2023–2024).

#### The problem with linear interpolation

When you linearly interpolate between two weight vectors:

$$\theta(t) = (1-t),\theta_A + t,\theta_B$$

the midpoint has a **smaller magnitude** than either endpoint — it cuts through the interior of the hypersphere:

Copy

```
         θ_A
        /
       /  ← linear path (cuts through sphere interior)
      /        magnitude shrinks here
     /
   θ_B
```

For normalized weight vectors, this means the merged model's weights are systematically smaller in magnitude than the original models — distorting scale.

#### SLERP stays on the surface

$$\theta(t) = \frac{\sin((1-t),\Omega)}{\sin\Omega},\theta_A + \frac{\sin(t,\Omega)}{\sin\Omega},\theta_B$$

$$\Omega = \arccos!\left(\frac{\theta_A \cdot \theta_B}{|\theta_A|,|\theta_B|}\right)$$

$\Omega$ is the **angle** between the two weight vectors. SLERP travels along the arc — the geodesic on the sphere — keeping magnitude constant throughout:

```
         θ_A
        / ← SLERP path (stays on sphere surface)
       🔵
      /
     /
   θ_B
```

#### Key properties

|Property|Linear interp|SLERP|
|---|---|---|
|Constant speed along path|❌ (speeds up/slows down)|✅|
|Preserves magnitude|❌|✅|
|Handles 2 models|✅|✅|
|Handles N models|✅ (just average)|⚠️ Chain pairwise|
|Complexity|O(1)|O(1) per pair|

#### Chaining for multiple models

SLERP is inherently pairwise. For N models, you chain it:

```python
step1 = slerp(θ_A, θ_B, t=0.5)   # merge A and B
step2 = slerp(step1, θ_C, t=0.33) # merge result with C
# ... order matters!
```

### When SLERP ≈ linear interpolation

When $\Omega$ is small (models are very similar), $\sin\Omega \approx \Omega$ and the formula collapses to linear interpolation — the distinction only matters for **large angular differences**.

---

### 2. TIES-Merging — Trim, Elect Sign & Merge

**Paper:** "Resolving Interference When Merging Models" (Yadav et al., NeurIPS 2023)

#### The problem: sign conflicts

When merging task vectors from different fine-tuning runs, individual parameters often point in **opposite directions**:

Copy

```
Parameter p[42]:
  τ_A[42] = +0.3   (task A wants this weight higher)
  τ_B[42] = -0.5   (task B wants this weight lower)
  τ_C[42] = +0.1
Naive average: (+0.3 - 0.5 + 0.1) / 3 = -0.033
→ Destructive interference — tasks A and C get hurt
```

This sign conflict happens constantly across thousands of parameters, causing the merged model to degrade on all tasks.

#### TIES in 3 steps

##### Step 1 — Trim

For each task vector $\tau_i$, zero out all parameters except the **top-k% by absolute magnitude**:

$$\hat{\tau}_i[p] = \begin{cases} \tau_i[p] & \text{if } |\tau_i[p]| \geq \text{top-k percentile} \ 0 & \text{otherwise} \end{cases}$$

This removes **small, noisy updates** that are likely to be spurious fine-tuning artifacts rather than meaningful task learning. Typical k = 20% (keep top 20%).

Copy

```
τ_A = [+0.3, -0.001, +0.8, -0.0002, +0.5, ...]
         ↓   trimmed    ↓   trimmed
τ̂_A = [+0.3,    0,   +0.8,    0,    +0.5, ...]
```

##### Step 2 — Elect Sign

For each parameter position $p$, look at all trimmed task vectors and **elect the dominant sign** by total magnitude:

$$\gamma[p] = \text{sign}!\left(\sum_i \hat{\tau}_i[p]\right)$$

i.e., the sign that "wins" is the one with the larger sum of absolute magnitudes across models:

```
Parameter p[42] after trimming:
  τ̂_A[42] = +0.3   |magnitude for + sign| = 0.3 + 0.1 = 0.4
  τ̂_B[42] = -0.5   |magnitude for - sign| = 0.5
  τ̂_C[42] = +0.1
γ[42] = sign(0.3 - 0.5 + 0.1) = sign(-0.1) = -1  → negative wins
```

##### Step 3 — Disjoint Merge

Only average the task vectors that **agree with the elected sign**, ignoring the rest:

$$\tau_\text{merged}[p] = \text{mean}!\left({\hat{\tau}_i[p] : \text{sign}(\hat{\tau}_i[p]) = \gamma[p]}\right)$$

```
γ[42] = -1  →  only use τ̂_B[42] = -0.5  (A and C disagree, get excluded)
τ_merged[42] = -0.5
```

Final merged model: $$\theta_\text{merged} = \theta_\text{pretrained} + \lambda \cdot \tau_\text{merged}$$

where $\lambda$ is a scaling factor (typically 1.0).

#### Why this helps

```
Naive merge:        [destructive interference everywhere]
                    τ_A + τ_B + τ_C cancels itself out
TIES merge:         [only constructive signals remain]
                    Trim noise → elect consensus direction → average agreements
```

---

### 3. DARE — Drop And REscale

**Paper:** "Language Models are Super Mario: Absorbing Abilities from Homologous Models as a Superpower" (Yu et al., 2023)

#### The core observation

Task vectors are **massively redundant**. Most of the delta parameters $\tau = \theta_{ft} - \theta_{pretrained}$ carry little actual task-specific information. You can **randomly drop 90%+ of them** and the model barely notices — because the pretrained weights already encode most of what's needed.

#### The process

For each task vector $\tau_i$:

**Step 1 — Drop:** Randomly zero out parameters with probability $p$ (the drop rate):

$$\tilde{\tau}_i[p] = \begin{cases} 0 & \text{with probability } p \ \tau_i[p] & \text{with probability } 1-p \end{cases}$$

**Step 2 — Rescale:** Multiply surviving parameters by $\frac{1}{1-p}$ to preserve the **expected value**:

$$\hat{\tau}_i = \frac{1}{1-p} \cdot \tilde{\tau}_i$$

This is the same trick as **dropout** in neural network training — rescaling maintains the same expected magnitude so downstream layers aren't thrown off.

**Step 3 — Merge:** Now merge the sparsified task vectors using any method (average, TIES, etc.):

$$\theta_\text{merged} = \theta_\text{pretrained} + \frac{1}{N}\sum_i \hat{\tau}_i$$

#### The surprising result

|Drop rate $p$|Parameters dropped|Performance|
|---|---|---|
|0%|0|Baseline|
|50%|half|≈ same|
|90%|90%|≈ same|
|99%|99%|slight drop|

For LLMs like LLaMA-2, dropping **90–99% of delta parameters** has minimal impact on task performance. This strongly implies that the pretrained model already "knows" most things and fine-tuning only needs to make small, sparse adjustments.

#### Why rescaling is critical

Without rescaling, dropping parameters reduces the effective magnitude of the task vector:

Copy

```
τ = [+0.3, -0.5, +0.8, -0.2, +0.6]   # sum ≈ 1.0
After 60% drop (no rescale):
τ̃ = [  0,    0, +0.8,  0,  +0.6]   # sum ≈ 0.4   ← scale distorted
After 60% drop (with rescale ×2.5):
τ̂ = [  0,    0, +2.0,  0,  +1.5]   # expected sum ≈ 1.0  ← preserved
```

#### DARE + TIES

DARE and TIES are **complementary** and often combined:

Copy

```
Task vectors τ_A, τ_B, τ_C
      ↓ DARE (drop 90% + rescale)    ← reduces redundancy
τ̂_A, τ̂_B, τ̂_C (now sparse)
      ↓ TIES (trim + elect sign + disjoint merge)  ← resolves conflicts
τ_merged
      ↓
θ_merged = θ_pretrained + τ_merged
```

DARE makes the vectors sparse (less redundancy), TIES then resolves any remaining sign conflicts cleanly.

---

### Head-to-Head Comparison
|SLERP|TIES|DARE|
|---|---|---|
|**Core problem solved**|Magnitude shrinkage during interpolation|Sign conflicts / destructive interference|Parameter redundancy|
|**Works on**|2 models (pairwise)|N models|N models|
|**Requires task vectors**|❌ (works on raw weights)|✅ ($\tau = \theta_{ft} - \theta_{pre}$)|✅ ($\tau = \theta_{ft} - \theta_{pre}$)|
|**Key hyperparameter**|$t$ (interpolation ratio)|$k$ (trim %)|$p$ (drop rate)|
|**Typical setting**|$t = 0.5$|keep top 20%|drop 90%|
|**Combines with**|Any other method|DARE|TIES|
|**Used in**|Qwen3 Embedding|Research / community merging|Research / community merging|
|**Inference cost**|1×|1×|1×|


---

### The Bigger Picture

```
Problem with merging          Solution
─────────────────────────────────────────────────────
Magnitude shrinks at          SLERP — stay on the
midpoint (geometry)       ──► hypersphere surface
Signs conflict across         TIES — elect majority
tasks (interference)      ──► sign, merge agreements only
Delta weights are mostly      DARE — drop 90%, rescale
redundant (sparsity)      ──► to preserve expected value
All three together        ──► DARE → TIES → (optional SLERP)
                              for robust multi-task merging
```

All three techniques share the same beautiful insight: **fine-tuning doesn't change everything equally** — most weight changes are small and noisy, a few are large and meaningful, and the direction/sign of those changes matters more than their raw magnitude.
## Limitations

> [!warning] When souping fails
> 
> - **Different initializations** — models trained from different random seeds land in different basins; their average is incoherent
> - **Very different hyperparameters** — if models diverge too far, the average sits in a high-loss region
> - **Task conflicts** — averaging models trained on very different tasks can hurt both
> - **Permutation symmetry** — neurons can be "permuted" equivalently; two models may represent the same function differently, making direct averaging sub-optimal (this is what **Git Re-Basin** addresses)

The critical requirement: all checkpoints must share the **same base model initialization**.