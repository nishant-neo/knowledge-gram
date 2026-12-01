# Losses in VQ-Based Models

---

# 1. VQ-VAE (Original Formulation)

## Total Loss

  

$$

L =

\| x - \hat{x} \|^2

+ \| \text{sg}(z_e) - e_k \|^2

+ \beta \| z_e - \text{sg}(e_k) \|^2

$$

---
## Breakdown

### 1. Reconstruction Loss


$$

\| x - \hat{x} \|^2

$$

- trains encoder + decoder 

- ensures latent captures information 

---
### 2. Codebook Loss

$$

\| \text{sg}(z_e) - e_k \|^2

$$


- updates codebook only 
- moves centroids toward encoder outputs 
- $sg(z_e)$​ is treated as constant
- only $e_k$​ gets gradients
#### note sg(x) is stop gradient where

forward: passthrough
backward: zero gradient

---

### 3. Commitment Loss

$$

\beta \| z_e - \text{sg}(e_k) \|^2

$$


- updates encoder only 
- forces encoder to stay near codes 
- - $sg(z_e)$​ is treated as constant
- only $e_k$​ gets gradients

---

## Key Idea

- separates optimization into two parts 
- mimics k-means alternating updates 

---

# 2. VQ-VAE (EMA Version)

## Total Loss

$$

L =

\| x - \hat{x} \|^2

+ \beta \| z_e - e_k \|^2

$$

---

## Codebook Update (Not Gradient-Based)

$$

N_k \leftarrow \gamma N_k + (1-\gamma) n_k

$$

$$

m_k \leftarrow \gamma m_k + (1-\gamma) \sum z_e

$$


$$

e_k = \frac{m_k}{N_k}

$$


---
## Interpretation

- reconstruction → same as before 

- commitment → keeps encoder stable 

- codebook → updated via moving average 

---

## Key Idea

- replaces codebook loss with EMA 

- more stable and scalable 

- behaves like online k-means 

---

# 3. Multi-Code VQ-VAE

## Total Loss

$$

L =

\| x - \hat{x} \|^2

+ \sum_{i=1}^{M} \| \text{sg}(z_e^{(i)}) - e_{k_i} \|^2

+ \beta \sum_{i=1}^{M} \| z_e^{(i)} - \text{sg}(e_{k_i}) \|^2

$$
  
---
## Interpretation

- same as VQ-VAE but applied per position 
- encourages each code to learn meaningful part 
- enables compositional representations 
---

# 4. Residual Quantization (RQ / RQ-VAE style)

## Latent Approximation

$$

z \approx \sum_{i=1}^{M} z^{(i)}

$$


$$

z^{(i)} = e_{k_i}^{(i)}

$$

---
## Residuals

$$

r_1 = z - z^{(1)}

$$


$$

r_2 = r_1 - z^{(2)}

$$

---
## Loss (Reconstruction Form)

$$

L =

\| x - \hat{x} \|^2

+ \sum_{i=1}^{M} \| z^{(i)} - e_{k_i}^{(i)} \|^2

$$

---
## Interpretation

- each stage approximates residual error 
- loss accumulates across stages 
- encourages progressive refinement 

---

# 5. Unified View of Loss Roles

## Reconstruction

$$

\| x - \hat{x} \|^2

$$

  


→ preserves information 

---
## Codebook Alignment

$$

\| z_e - e_k \|^2

$$

→ clusters latent space 

---
## Commitment

$$

\beta \| z_e - e_k \|^2

$$

→ stabilizes encoder 

---
## Residual Refinement

$$

z \approx \sum z^{(i)}

$$

→ improves precision 

---

# 6. Final Mental Model

VQ-VAE:
- learn discrete codes 

Multi-code:
- codes become sequence 

Residual VQ:
- codes refine approximation 

EMA:
- replaces gradients with clustering 

---

