# DPO

## DPO is an offline preference‑training method.

### What goes in

You need:

- **A base model**
- **A reference model**
    - Usually a frozen copy of the base / SFT model
- **A preference dataset** consisting of:
    - prompt **x**
    - chosen answer **y⁺**
    - rejected answer **y⁻**

Each training example looks like:

```
(prompt, better answer, worse answer)
```

---

## What DPO actually computes

For a given prompt, the model assigns probabilities to both answers.

DPO asks:

- Does the **current model** prefer the chosen answer over the rejected one?
- **And does it prefer it more than the reference model does?**

That second question is crucial.

---

## Step‑by‑step

### 1. Start from an SFT model

DPO is usually **not done from scratch**.

Typical process:

1. Pretrain a language model
2. Do SFT
3. Obtain a decent assistant model

This frozen model becomes the **reference model**.

Then:

- **Policy model** = a trainable copy
- **Reference model** = frozen anchor

---

### 2. Use preference pairs

For each prompt:

- **y⁺** = preferred answer
- **y⁻** = rejected answer

No token‑level supervision is required.

---

### 3. Score both answers under both models

For **both** the policy model and the reference model, compute:

- log‑probability of **y⁺**
- log‑probability of **y⁻**

These are **sequence‑level log‑probs**:

```
log π(y | x) = ∑ₜ log π(yₜ | x, y<ₜ)
```

Each full answer gets **one scalar score**.

---

### 4. Compute the preference margin

DPO compares:

- how much **the policy** prefers y⁺ over y⁻
- versus how much **the reference** prefers y⁺ over y⁻

Formally:

```
Δ = β [
  (log πθ(y⁺ | x) − log πθ(y⁻ | x))
− (log πref(y⁺ | x) − log πref(y⁻ | x))
]
```

Where:

- πθ = trainable policy model
- πref = frozen reference model
- β = temperature / scaling factor

---

### 5. Apply a logistic loss

DPO wants **Δ to be large**, so it uses:

```
L = −log σ(Δ)
```

Meaning:

- If the policy strongly prefers y⁺ → **low loss**
- If it prefers y⁻ → **high loss**

This pushes the model to:

- Increase probability of the chosen answer
- Decrease probability of the rejected answer
- Without drifting too far from the reference

---

### 6. Update only the policy model

During backpropagation:

- ✅ Policy model is updated
- ❌ Reference model remains frozen

This repeats over all preference pairs.