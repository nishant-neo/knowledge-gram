# CORAL & CORN — Ordinal Regression for Relevance Ranking

tags: #ml #ranking #ordinal-regression #cross-encoder

---

## Why Ordinal Regression?

Standard regression (MSE) treats all label distances as equal. The gap between ratings 0→1 is penalised the same as 3→4. For relevance ranking, **ordering matters more than distance**. Ordinal regression formalises this: instead of predicting a single scalar, the model predicts a set of **cumulative probabilities** — one per ordinal threshold.

With $K = 5$ classes (ratings 0–4), the model learns:

$$P(y \geq k \mid x) \quad \text{for } k = 1, 2, 3, 4$$

The expected rating is then recovered as:

$$\hat{y} = \sum_{k=1}^{K-1} P(y \geq k \mid x) \quad \in [0,\, K{-}1]$$

---

## CORAL — Consistent Rank Logits

> Cao, Mirjalili & Raschka (2020)

### Model

A **single** backbone score $s(x)$ is shared across all $K{-}1$ thresholds. Each threshold gets its own **bias** $b_k$:

$$P(y \geq k \mid x) = \sigma\!\bigl(s(x) + b_k\bigr)$$

Biases are initialised in **decreasing** order so the model starts rank-consistent:

$$P(y \geq 1) > P(y \geq 2) > \cdots > P(y \geq K{-}1)$$

### Loss

Mean of $K{-}1$ independent binary cross-entropies, trained on **all** samples:

$$\mathcal{L}_\text{CORAL} = \frac{1}{K-1} \sum_{k=1}^{K-1} \text{BCE}\!\Bigl(\sigma(s + b_k),\ \mathbf{1}[y \geq k]\Bigr)$$

### Training code

```python
coral_num_classes = 5    # K
_n_thresh = 4            # K - 1

# Initialise K-1 bias terms: [1.5, 0.5, -0.5, -1.5]
coral_bias = torch.nn.Parameter(
    torch.linspace(1.5, -1.5, _n_thresh, device=device)
)

# --- In the training loop ---
labels = enc.pop("labels")                              # float in [0, 1]
out    = model(**enc)
score  = out.logits.squeeze(-1)                         # s(x), shape (B,)

y_int     = (labels * (coral_num_classes - 1)).round().long()   # integer 0..4
thresholds = torch.arange(1, coral_num_classes, device=device)  # [1, 2, 3, 4]
targets    = (y_int.unsqueeze(1) >= thresholds).float()         # (B, K-1)
logits_k   = score.unsqueeze(1) + coral_bias.unsqueeze(0)       # (B, K-1)
loss       = F.binary_cross_entropy_with_logits(logits_k, targets)
```

### Inference reconstruction

```python
# coral_bias: (K-1,) loaded from coral_bias.pt
logits_k       = s.unsqueeze(1) + coral_bias.unsqueeze(0)  # (B, K-1)
marginal_probs = torch.sigmoid(logits_k)                   # P(y >= k)
pred           = marginal_probs.sum(dim=1) / (K - 1)       # E[y] in [0, 1]
```

> **No chain rule needed.** Each gate output is already the marginal $P(y \geq k)$ directly, because the same score $s$ drives all thresholds.

### Saved checkpoint file

```
best/coral_bias.pt   →   Tensor of shape (K-1,)
```

---

## CORN — Conditional Ordinal Regression Network

> Shah & Perez-Rosas (2021)

### Model

The joint ordering is decomposed into a chain of **conditional** binary classifiers. Gate $k$ asks: *"given you've reached level $k{-}1$, do you reach level $k$?"*

$$P(y \geq k \mid y \geq k{-}1,\, x) = \sigma\!\bigl(w_k \cdot s(x) + b_k\bigr)$$

Each gate has its own **slope** $w_k$ **and** bias $b_k$. Decision boundaries can be **non-uniformly spaced**, unlike CORAL.

The marginal $P(y \geq k)$ is recovered via the chain rule:

$$P(y \geq k \mid x) = \prod_{j=1}^{k} P(y \geq j \mid y \geq j{-}1,\, x)$$

### Loss

Gate $k$ is trained **only on samples where $y \geq k{-}1$** (the conditional subset):

$$\mathcal{L}_\text{CORN} = \frac{1}{K-1} \sum_{k=1}^{K-1} \text{BCE}\!\Bigl(\sigma(w_k s + b_k)\big|_{y \geq k-1},\ \mathbf{1}[y \geq k \mid y \geq k{-}1]\Bigr)$$

Gate 1 sees all samples. Gate 2 sees only $y \geq 1$. Gate 4 sees only $y \geq 3$.

### Training code

```python
corn_num_classes = 5
_n_thresh = 4

# Per-gate weights (slopes) init to 1, biases init decreasing
corn_weights = torch.nn.Parameter(torch.ones(_n_thresh, device=device))
corn_biases  = torch.nn.Parameter(
    torch.linspace(1.5, -1.5, _n_thresh, device=device)
)

# --- In the training loop ---
labels = enc.pop("labels") # pull ground-truth out of the batch dict
out    = model(**enc) # forward pass through the backbone (no labels key)
score  = out.logits.squeeze(-1)                              # s(x), (B,)
y_int  = (labels * (corn_num_classes - 1)).round().long()   # integer 0..4 ----The backbone (e.g. a cross-encoder) outputs one logit per example. `squeeze(-1)` removes the trailing size-1 dim to get shape `(B,)`. Labels are stored as floats in `[0, 1]`. This converts them back to integers `{0, 1, 2, 3, 4}` by multiplying by 4 and rounding.

corn_loss = torch.tensor(0.0, device=device)
n_active  = 0

for k in range(1, corn_num_classes):           # k = 1, 2, 3, 4
    # Gate k asks: "given that y≥k−1y≥k−1, is y≥ky≥k?
    mask = y_int >= (k - 1)                    # conditional subset
    if mask.sum() == 0:
        continue
        
    gate_logit = corn_weights[k-1] * score[mask] + corn_biases[k-1]
    target_k   = (y_int[mask] >= k).float()
    corn_loss += F.binary_cross_entropy_with_logits(gate_logit, target_k)
    n_active  += 1

if n_active > 0:
    corn_loss /= n_active
```

### Inference reconstruction (chain rule required)

```python
# corn_weights: (K-1,), corn_biases: (K-1,)  loaded from corn_params.pt
gate_logits = s.unsqueeze(1) * corn_weights + corn_biases  # (B, K-1)
cond_probs  = torch.sigmoid(gate_logits)   # P(y>=k | y>=k-1) per gate

# Chain rule: cumprod converts conditional probs → marginal probs
# P(y>=1) = cond[:,0]
# P(y>=2) = cond[:,0] * cond[:,1]
# P(y>=k) = prod_{j<=k} cond[:,j]
marginal_probs = torch.cumprod(cond_probs, dim=1)   # (B, K-1)
pred = marginal_probs.sum(dim=1) / (K - 1)          # E[y] in [0, 1]
```

> **Common mistake:** summing `cond_probs` directly (without `cumprod`) gives the mean of *conditional* probabilities, not the mean of *marginal* probabilities. These are different values, though they produce the same rank order when all $w_k > 0$.

### Saved checkpoint file

```
best/corn_params.pt  →  {"weights": Tensor (K-1,), "biases": Tensor (K-1,)}
```

---

## Side-by-side comparison

| Property | CORAL | CORN |
|---|---|---|
| Params per threshold | 1 bias $b_k$ | 1 slope $w_k$ + 1 bias $b_k$ |
| Training samples per gate | All $B$ | Only $\{x : y \geq k{-}1\}$ |
| Boundaries uniformly spaced? | Yes (same slope, different bias) | No — each gate has own slope |
| Inference formula | $\sigma(s + b_k)$ — direct marginal | $\prod_{j \leq k} \sigma(w_j s + b_j)$ — chain rule |
| Chain rule at inference? | No | Yes |
| Extra params vs regression | $K{-}1$ | $2(K{-}1)$ |
| Rank consistent by construction? | Always | Yes, when all $w_k > 0$ |

---

## Why raw score `s` works for ranking (both losses)

All ranking metrics (pairwise accuracy, NDCG, Spearman, AUC) depend only on **rank order**, not absolute values.

**CORAL:** $\text{rank}(s)$ = $\text{rank}(\hat{y})$ always, because $\sigma(s + b_k)$ is strictly monotone in $s$.

**CORN:** $\text{rank}(s)$ = $\text{rank}(\hat{y})$ when all $w_k > 0$, because:
- Each $\sigma(w_k s + b_k)$ is monotone ↑ in $s$
- `cumprod` of monotone-↑ functions is monotone ↑
- Sum of monotone-↑ functions is monotone ↑

So evaluating with raw $s$ gives **identical ranking metrics** to the full reconstruction. Reconstruction only matters for:
- **MSE / MAE** — puts predictions on $[0,1]$ scale, making it comparable across losses
- **Calibrated probabilities** — needed if you threshold on $P(y \geq k)$ at inference

---

## How eval_best.py handles this

```python
corn_params_path = best_dir / "corn_params.pt"
coral_bias_path  = best_dir / "coral_bias.pt"

if corn_params_path.exists():
    # CORN run: load per-gate params, apply chain rule at eval time
    _cp   = torch.load(corn_params_path, weights_only=True, map_location="cpu")
    corn_w = _cp["weights"].float()
    corn_b = _cp["biases"].float()

elif coral_bias_path.exists():
    # CORAL run: load shared bias vector, apply direct sigmoid
    coral_b = torch.load(coral_bias_path, weights_only=True, map_location="cpu").float()

# else: MSE / BCE / pairwise — use raw s (no reconstruction file)
```

Inside `_evaluate()`:
- **CORN path:** `cumprod(sigmoid(w_k * s + b_k))` → marginals → mean
- **CORAL path:** `sigmoid(s + b_k)` → marginals → mean
- **Raw path:** `s` directly (ranking metrics unaffected, MSE is on logit scale)

---

## ROC-AUC metrics computed (from metrics.py)

| Key | Cut | Business meaning |
|---|---|---|
| `auc_geq_1` | $y \geq 1$ vs $y = 0$ | Any relevance vs Irrelevant |
| `auc_geq_2` | $y \geq 2$ vs $y < 2$ | OK-or-better vs below |
| `auc_geq_3` | $y \geq 3$ vs $y < 3$ | Good-or-better vs below |
| `auc_geq_4` | $y = 4$ vs rest | Excellent vs Non-Excellent |
| `auc_ovr_k` | $y = k$ vs all others | One-vs-rest per class |
| `macro_auc_ovr` | Mean of `auc_ovr_k` | Single multiclass discriminability score |

---

## Empirical results (v4 parquet, 280,500 test rows)

| Run | pairwise_acc | spearman | ndcg@10 | auc_geq_1 |
|---|---|---|---|---|
| coral_enriched_v4_r1 | 0.8632 | 0.4728 | 0.9680 | 0.8101 |
| corn_enriched_v4_r1 | 0.8609 | 0.4712 | 0.9670 | 0.8124 |
| coral_enriched_r1 | 0.8610 | 0.4709 | 0.9680 | 0.8525 |
| corn_enriched_new_new_new_r1 | 0.8618 | 0.4735 | 0.9678 | 0.8297 |

**Key takeaway:** The two losses are a near-wash for ranking. CORAL is simpler and slightly better at top-of-list ordering (`ndcg@10`). CORN has a slight edge on binary AUC cuts (`auc_geq_1`). The bigger levers are **data quality** and **item text richness**, not the choice of loss.