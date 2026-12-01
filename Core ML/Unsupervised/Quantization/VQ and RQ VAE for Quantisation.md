# Multi-Code VQ-VAE

## Codebook
$$

E = \{ e_1, e_2, \dots, e_K \}, \quad e_k \in \mathbb{R}^d

$$

---

## Encoder output (multiple vectors)

$$

z_e(x) = [z_e^{(1)}, z_e^{(2)}, \dots, z_e^{(M)}]

$$

$$

z_e^{(i)} \in \mathbb{R}^d

$$

---
## Quantization (per position)

$$

k_i = \arg\min_j \| z_e^{(i)} - e_j \|^2

$$
$$

z_q^{(i)} = e_{k_i}

$$
---
## Discrete latent sequence

$$

z = [k_1, k_2, \dots, k_M]

$$

---
## Decoder input

$$

z_q = [e_{k_1}, e_{k_2}, \dots, e_{k_M}]

$$

---
## Decoder

$$

\hat{x} = g_\phi(z_q)

$$
---
## Loss
$$

L =

\| x - \hat{x} \|^2

+ \sum_{i=1}^{M} \| z_e^{(i)} - e_{k_i} \|^2

+ \beta \sum_{i=1}^{M} \| z_e^{(i)} - e_{k_i} \|^2

$$
---
## Latent space

$$

z \in \{1, 2, \dots, K\}^M

$$

# 🧠 Intuition (this is the real value)

---

## 🔑 What changed vs single-code VQ‑VAE?

### Before:

```

one input → one code  

```

### Now:

```

one input → sequence of codes  

```

---

## 🧩 Think of it like this

Instead of:

```

"this entire image / item = one ID"  

```

you get:

```

"this item = composition of multiple semantic parts"  

```

---

## 🧠 Mental model

This is **exactly like tokenization**:

|Concept|VQ‑VAE|
|---|---|
|word|codebook entry|
|sentence|sequence of codes|
|tokenizer|encoder + quantizer|

---

## 🔬 Example

### Input: product description

```

"black running shoes nike breathable"  

```

### Multi-code output:

```

[12, 87, 45, 203, 11]  

```

Each code might represent:

- 12 → "shoes"
- 87 → "running"
- 45 → "black"
- 203 → "brand-like"
- 11 → "breathable"

👉 Together → full semantics

---

## 🔥 Why this is MUCH more powerful

---

### ✅ 1. Compositionality

Single code:

```

one cluster → coarse meaning  

  

```

Multi-code:

```

combine multiple clusters → rich meaning  

```

---

### ✅ 2. Exponential capacity

Latent space size:

KMK^MKM

Instead of:

KKK

👉 Massive increase in representational power

---

### ✅ 3. Better reconstruction

Decoder sees:

```

sequence of semantic building blocks  

```

instead of one vector

---

### ✅ 4. Works like tokens

You can now:

- build inverted indices
- do sequence modeling
- train transformers on codes
- retrieve via partial matches

---

## 🔁 Connection to real systems

---

### 🖼 Images (VQ‑VAE classic)

Encoder outputs grid:

```

z_e ∈ R^{H × W × d}  

``  

```

Codes:

```

z ∈ K^{H × W}  

``  

```

👉 Each pixel-region → one code

---

### 🎧 Audio (wav2vec style)

```

audio → sequence of discrete tokens  

```

---

### 📦 Retrieval systems

Plain Text

item → [k1, k2, k3, ...]  

query → [q1, q2, q3, ...]  

Show more lines

Match via:

- overlap
- sequence similarity
- learned ranking

---

## 🔑 Key Insight

Multi-code VQ‑VAE turns:

```

latent representation  

```

into:

```

discrete compositional language  

```

---

## 🧠 Final mental model

Single-code VQ‑VAE:

> “assign a category”

Multi-code VQ‑VAE:

> “describe using a vocabulary”


# ✅ Residual + Hierarchical VQ

# Residual Quantization (RQ)

## First quantization

  
$$

k_1 = \arg\min_j \| z - e_j^{(1)} \|^2

$$

$$

z^{(1)} = e_{k_1}^{(1)}

$$
---

## Residual

$$

r_1 = z - z^{(1)}

$$
---
## Second quantization

$$

k_2 = \arg\min_j \| r_1 - e_j^{(2)} \|^2

$$

$$

z^{(2)} = e_{k_2}^{(2)}

$$

---
## Recursive residuals

$$

r_2 = r_1 - z^{(2)}

$$

---
## General form
$$

z \approx \sum_{i=1}^{M} z^{(i)}

$$
$$

z^{(i)} = e_{k_i}^{(i)}

$$

---
## Final representation

$$

z = [k_1, k_2, \dots, k_M]

$$

---
## Latent space
$$

z \in \{1, 2, \dots, K\}^M

$$
---

# ✅ Hierarchical VQ

# Hierarchical VQ

## Level 1 (coarse)

$$

k_1 = \arg\min_j \| z - e_j^{(1)} \|^2

$$

$$

z_1 = e_{k_1}^{(1)}

$$

---
## Level 2 (fine)

$$

k_2 = \arg\min_j \| z - f(z_1, e_j^{(2)}) \|^2

$$
$$

z_2 = e_{k_2}^{(2)}

$$
---
## General multi-level structure

$$

z = [k_1, k_2, \dots, k_L]

$$

---
## Latent space
$$

z \in \prod_{l=1}^{L} \{1, \dots, K_l\}

$$
---

# 🧠 Now the intuition (THIS is what matters)

---

# 🔴 1. Residual Quantization (RQ)

## 🔑 Idea

Instead of:

```

represent z using ONE code  

```

you do:

```

represent z as SUM of multiple codes  

  

```

---

## 🧠 Think of it like error correction

Step-by-step:

1. First code = rough approximation
2. Second code = fix the leftover error
3. Third code = refine further

---

## 🔍 Visual intuition

```
z ≈ coarse + correction + correction + ...  

```

---

## ✅ Why this is powerful

### 1. Much higher precision

```
error is large  
```

Residual:

```
error shrinks at each step  

```

---

### 2. Compact but expressive

Instead of:
```
huge codebook (expensive)  
```

you use:

```
small codebooks + multiple steps  
```

---

### 3. Used in real systems

This is exactly what:

- FAISS (RQ / IVF-RQ)
- ScaNN
- Deep retrieval systems

use for **billion-scale search**

---

## 🔑 Key formula intuition

$$z≈ \sum_{i=1}^{M} e_{k_i}^{(i)}$$

👉 Representation = **additive composition**

---

# 🔵 2. Hierarchical VQ

## 🔑 Idea

Instead of correcting residuals:

```

organize codes in levels (coarse → fine)  

```

---

## 🧠 Think of it like a tree

```

Level 1 → broad category  

Level 2 → subcategory  

Level 3 → fine detail  

```

---

## 🔍 Example

```

k1 = 12 → "shoes"  

k2 = 87 → "running shoes"  

k3 = 45 → "black running shoes"  

```

---

## ✅ Why this matters

---

### 1. Efficient search

You can prune:

```

pick coarse cluster → search inside it  

```

👉 huge speedup

---

### 2. Interpretability

Each level = semantic resolution

---

### 3. Scalable indexing

Used in:

- IVF (inverted file index)
- multi-stage retrieval

---

# ⚖️ Residual vs Hierarchical

|Feature|Residual VQ|Hierarchical VQ|
|---|---|---|
|Structure|additive|tree|
|Idea|error correction|coarse → fine|
|Accuracy|very high|high|
|Search|harder|easier|
|Interpretability|low|high|

---

# 🔥 How They Combine (IMPORTANT)

Real systems **combine both**:

---

## Example pipeline

```

Embedding → Coarse quantization (hierarchical)  

→ Residual quantization (fine)  

```

---

## In practice (FAISS-like)

```

1. Assign to cluster (IVF)  

2. Apply PQ or RQ inside cluster  

  

```

---

# 🧠 Big Picture (connect to your original question)

---

## Single-code VQ‑VAE

```

1 ID → coarse meaning  

```

---

## Multi-code VQ‑VAE

```

sequence of IDs → compositional meaning  

```

---

## Residual VQ

```

sequence of IDs → precise reconstruction  

  

```

---

## Hierarchical VQ

```

tree of IDs → scalable retrieval  

```

---

# 🚀 Final Mental Model

Think of progression as:

```

VQ-VAE → learns vocabulary  

Multi-code → forms sentences  

Residual VQ → refines precision  

Hierarchical VQ → organizes search space  

```

---