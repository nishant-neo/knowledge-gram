#### KL Distillation — How it works and how we compare

##### Standard practice (Pattern A — precomputed offline teacher)

The most common setup in retrieval distillation (RocketQAv2, SPLADE, ColBERTv2):

$$L_{KL} = \sum_i P_T(i) \log \frac{P_T(i)}{P_S(i)}, \qquad P_{T/S}(i) = \text{softmax}\!\left(\frac{s_{T/S}(q, i)}{\tau}\right)$$

- **Teacher**: cross-encoder reranker (MonoT5, MiniLM-CE, DeBERTa, etc.) — scores precomputed offline
- **Softmax set**: $\{p^+, n_1, \dots, n_K\}$ — positive + K hard negatives for that query (typically K=7–15)
- **No cross-query signal** in the KL itself
- **Paired with in-batch InfoNCE** for cross-query repulsion
- Final loss: $L = L_{KL} + \lambda \cdot L_{InfoNCE}$, $\lambda \sim 1$
- When teacher temperature $T > 1$: apply **Hinton $T^2$ scaling** to preserve gradient magnitude

> [!note] This is our pattern
> Our DeBERTa CORAL teacher is too expensive (~40 min/eval) to score cross-query pairs online. We precompute in-slate teacher scores, then rely on separate InfoNCE (λ_ce=0.1) for cross-query repulsion. This is the standard Pattern A design.

##### Standard practice (Pattern B — online teacher, expanded candidate set)

BGE-M3, E5, some GTE variants:

- Softmax denominator expanded to include **in-batch negatives from other queries** (cross-GPU broadcast)
- Teacher scores in-batch pairs **online every step** — only feasible with a fast teacher (self-distillation or lightweight reranker)
- BGE-M3 specifically uses the model's own ensemble score ($s_{inter} = w_1 s_{dense} + w_2 s_{lex} + w_3 s_{mul}$) as the teacher — no external model needed
- Cross-query signal is baked into the KL; separate InfoNCE contribution is smaller/optional

##### Key implementation details (both patterns)

| Choice | Standard value |
|---|---|
| Teacher softmax temperature $T$ | 1.0 (2–4 for softer distributions) |
| Student softmax temperature $\tau$ | 0.02–0.05 |
| Loss form | `F.kl_div(log_softmax(s_student/τ), softmax(s_teacher/T))` |
| Hinton $T^2$ scaling | Applied when $T > 1$ |
| Hard-negative count | 7 (BGE-M3, DPR), up to 30 (some SPLADE variants) |
| Teacher score source | Precomputed parquet (Pattern A) or online per batch (Pattern B) |

##### Our setup vs standard

|                       | Standard (Pattern A) | Our setup                                      |
| --------------------- | -------------------- | ---------------------------------------------- |
| Teacher               | Cross-encoder        | ✓ DeBERTa CORAL                                |
| Teacher normalisation | `softmax(s/T)`       | ✗ Linear `s/Σs` (ListNet)                      |
| Hinton $T^2$ scaling  | Yes when T>1         | N/A (no softmax teacher)                       |
| Candidate set         | pos + 7–15 hard negs | 200 items from prepool (top_k=20, bottom_k=80) |
| Paired with InfoNCE   | ✓                    | ✓ λ_ce=0.1                                     |
| Hard-negative mining  | ANCE / iterative     | ✗ Retrieval-rank slice (harrier top-200)       |

##### BGE-M3 self-knowledge distillation (Eq. 5) — what it actually does

The KL loss for each retrieval method uses the **same candidate set as the InfoNCE loss**:

$$\mathcal{L}'_* \leftarrow -p(s_{inter}) \cdot \log p(s_*)$$

Where $p(\cdot)$ = softmax over $\{p^+, \text{hard-negs}, \text{in-batch-negs}\}$.

The positive $p^+$ is **inside** the softmax — both teacher and student assign probability mass to it. The student is trained to match the teacher's full distribution including the positive. In-batch negatives from other queries are included in the denominator via cross-GPU broadcast.

> [!important] Structural difference vs our ListNet
> BGE-M3's KL inherits the InfoNCE candidate set (positive + hard-negs + in-batch-negs from other queries). Our ListNet's softmax covers only the N items in one query's own slate. This is why BGE-M3 gets cross-query repulsion "for free" from its KL, and we need a separate InfoNCE anchor.

##### Two gaps from standard practice worth exploring

1. **Softmax teacher** instead of linear: standard is `softmax(s_T/T)`, not `s_T / Σs_T`. Our linear norm is unconventional but principled for [0,1] CORAL scores. Worth A/B with `tau_teacher ≈ 0.1`.
2. **ANCE-style hard-negative mining**: standard refreshes negatives by retrieving with the current student every N epochs. Our negatives are static harrier-rank slices. Already in [[#Open work]].
