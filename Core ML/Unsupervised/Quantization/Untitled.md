# 🔴 Residual Quantization (RQ via k-means)

  

---

  

# 🧠 Core Idea

  

Instead of approximating a vector with one centroid:

  

$$$$

x \approx e_k

$$$$

  

we approximate it as a **sum of multiple centroids**:

  

$$$$

x \approx e_{k_1}^{(1)} + e_{k_2}^{(2)} + \dots + e_{k_M}^{(M)}

$$$$

  

---

  

# 🧱 Algorithm (RQ built from k-means)

  

---

  

## Step 1: First k-means

  

Run k-means on original data:

  

$$$$

k_1 = \arg\min_j \| x - e_j^{(1)} \|^2

$$$$

  

$$$$

z^{(1)} = e_{k_1}^{(1)}

$$$$

  

---

  

## Step 2: Compute residual

  

$$$$

r_1 = x - z^{(1)}

$$$$

  

---

  

## Step 3: Second k-means (on residuals)

  

Run k-means on $$r_1$$:

  

$$$$

k_2 = \arg\min_j \| r_1 - e_j^{(2)} \|^2

$$$$

  

$$$$

z^{(2)} = e_{k_2}^{(2)}

$$$$

  

---

  

## Step 4: Repeat

  

$$$$

r_2 = r_1 - z^{(2)}

$$$$

  

Continue for M stages.

  

---

  

# ✅ Final Approximation

  

$$$$

x \approx \sum_{i=1}^{M} z^{(i)}

$$$$

  

$$$$

z^{(i)} = e_{k_i}^{(i)}

$$$$

  

---

  

# ✅ Semantic ID

  

``