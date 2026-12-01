---
title: "Understanding Semantic IDs: From Item Representation to Item Selection in Generative Recommendation"
authors: Junting Wang, Xinrui He, Yunzhe Li, Hari Sundaram
affiliation: University of Illinois Urbana-Champaign
venue: KDD '27, San Jose, CA, USA (arXiv:2607.24995v1 [cs.AI], 27 Jul 2026)
tags:
  - recommendation-systems
  - generative-recommendation
  - semantic-ids
  - quantization
  - item-tokenization
  - beam-search
  - paper-summary
---

# Understanding Semantic IDs: From Item Representation to Item Selection in Generative Recommendation

## TL;DR

This paper systematically dissects what Semantic IDs (SIDs) actually preserve and lose when converting items into discrete token sequences for generative recommendation, and shows that autoregressive beam search decoding treats every generated token as an irreversible **item-selection** decision — not just an identification label. Across 3 Amazon domains and 8 SID constructors, SIDs recover only ~32% of the encoder's true nearest neighbors, and exact SIDs are not determined by item semantics alone (38.4% of items get a different exact SID from a purely cosmetic reordering of the same content). Worse, by the final semantic token, TIGER retains only 29.9% of held-out targets that a separate ranker considered plausible. The authors propose **Item-Supported Decoding (ISD)** — a lightweight, training-free inference-time fix that lets an external item ranking "rescue" promising SID prefixes before beam search discards them, then reorders the final output. ISD improves NDCG@10 by up to **31.2%** with no retraining of the SID constructor or decoder.

---

## 1. The Core Problem: Three Roles, One Token Sequence

Current SID-based generative recommenders (TIGER, LIGER, etc.) overload a single token sequence with **three different jobs**:
1. **Shared prefixes** are meant to organize/cluster related items (so training signal is shared across similar items).
2. **The complete SID** must uniquely identify one specific item (the generation target).
3. **Each generated token, during autoregressive decoding, narrows the candidate set** — i.e., becomes an implicit item-selection/filtering decision, since beam search discards prefixes and everything beneath them.

The paper's central claim: these three roles conflict. A token that's needed to *uniquely identify* an item can also *prematurely remove* that item from consideration during beam search — even before the model has "seen" the item's full identity or a downstream ranker has scored it.

**Two guiding questions:**
- **Q1**: What changes when item representations are converted into SIDs?
- **Q2**: How do the resulting SIDs shape item selection during generation?

---

## 2. Part 1 — What SID Construction Preserves and Loses (Section 3)

**Three Amazon Reviews product categories** (from the Amazon Reviews dataset, Ni et al. 2019):

- **Baby** (baby products)
- **Office** (office supplies)
- **Scientific** (scientific/lab equipment)

Each domain is a separate item catalog with its own users/interactions (see dataset stats: Scientific = 5,334 items, Office = 27,965 items, Baby = 7,050 items). The paper runs every ex

### 2.1 Encoder-Space Control (sanity check)
Before testing SIDs, the authors verify the *continuous encoder* itself is stable under presentation changes.

**Matched-description protocol**: for each item, create an alternative description `x'_i` with the **same words/facts**, just reordered (e.g., title before vs. after the description). No content is added/removed/changed.

**Table 1 — Encoder stability (%):**

| Text encoder | Office Identity@1 | Office R10_Enc | Scientific Identity@1 | Scientific R10_Enc |
| ------------ | ----------------- | -------------- | --------------------- | ------------------ |
| Sentence-T5  | 99.51             | 91.81          | 99.51                 | 92.72              |
| BGE-base     | 99.46             | 91.55          | 99.46                 | 92.87              |
| Qwen3-0.6B   | 98.97             | 86.10          | 99.41                 | 89.96              |

- Mean cosine similarity between original and reordered embeddings ≈ **0.9939**.
- Reordered description retrieves the correct item first in **99.57%** of controlled cases (Office/Scientific), and retains 86–93% of original top-10 neighbors.
- **Conclusion**: the continuous encoder is robust — it recognizes the same item and mostly preserves its neighborhood, regardless of presentation order.

### 2.2 Exact SID Assignment Is NOT Determined by Meaning Alone

Given that encoders are stable, do SID **constructors** preserve this stability?

**Metric**: `ΔSID` = fraction of matched item pairs that receive a **different exact SID** after cosmetic reordering.

**Table 2 — Exact-code change (ΔSID↓) and top-10 neighborhood preservation (Enc–SID F10↑, SID–SID' R10_SID↑), using Sentence-T5:**

| SID constructor | Baby ΔSID | Baby F10 | Baby R10 | Office ΔSID | Office F10 | Office R10 | Scientific ΔSID | Scientific F10 | Scientific R10 |
|---|---|---|---|---|---|---|---|---|---|
| RQ-VAE | 54.5 | 19.9 | 71.1 | 53.9 | 13.8 | 63.2 | 45.7 | 32.8 | 80.4 |
| RQ-KMeans | 20.4 | 36.5 | 94.6 | 29.3 | 31.5 | 87.0 | 17.5 | 43.2 | 96.5 |
| RQ-KMeans (normalized) | 17.4 | 38.9 | 96.0 | 24.6 | 33.1 | 89.0 | 14.0 | 45.1 | 97.6 |
| RQ-KMeans (RQ-VAE latent) | 50.8 | 23.8 | 79.5 | 63.8 | 18.7 | 66.9 | 41.2 | 37.5 | 87.5 |
| DRQ | 35.4 | 33.9 | 85.2 | 42.3 | 27.9 | 76.4 | 29.5 | 44.3 | 90.8 |
| RQP-VAE | 73.5 | 36.6 | 79.0 | 58.0 | 32.1 | 73.2 | 67.0 | 45.0 | 84.2 |
| OPQ/PQ | 26.3 | 26.1 | 86.7 | 20.7 | 27.7 | 88.4 | 29.4 | 18.3 | 80.7 |
| Balanced assignment | 33.2 | 36.6 | 87.7 | 36.2 | 28.2 | 82.5 | 38.1 | 40.6 | 88.9 |

**Key findings:**
- Across all 8 constructors and 3 domains, **14.0–73.5% of items receive a different exact SID** despite identical underlying content — just because the *presentation order* changed.
- Yet the encoder itself retrieves the correct item 99.57% of the time under the same perturbation.
- **Implication**: recognizing "this is the same item" does NOT guarantee the SID constructor will assign it the same discrete code. The decoder therefore has to learn the constructor's arbitrary/idiosyncratic assignment choices on top of genuine item relationships.

### 2.3 Local-Structure Preservation

**Metrics**: `F^k` = fraction of an item's original top-k encoder neighbors recovered by its SID-reconstructed neighbors; `R^k_SID` = fraction of SID-neighbors that survive a field-order perturbation (encoder-only analog: `R^k_Enc`).

**Key findings:**
- Even **before** any perturbation test, SID reconstructions recover only **13.8–45.1%** of the encoder's true top-10 nearest neighbors (Table 2, F10 columns).
- Under the order-perturbation test, SID neighborhoods retain only **63.2–97.6%** of their members, vs. **91.8–92.7%** for the continuous-space (encoder-only) control.
- Missing exact neighbors are usually replaced by other *nearby* items (not random ones) — confirmed via trustworthiness/continuity metrics (0.950–0.994) and cosine regret (0.043–0.104).
- **Conclusion**: SIDs preserve *broad* organization (category-level clustering) but substantially **rewrite fine local structure**.

### 2.4 Coarse Organization vs. Fine Identification — Per-Token Analysis

Using 3-level SIDs, the authors measure at each token position:
- **Item separation (bits)**: how much that token narrows the candidate set (Shannon entropy of the next-token distribution).
- **Neighbor organization per bit**: whether encoder-space neighbors stay grouped together at that level, vs. a randomized baseline.

**Finding (Figure 3)**: The **first two tokens** reduce the item set *while keeping many encoder neighbors together* — i.e., they do meaningful semantic organization. The **final (third) token** continues to shrink the candidate set, but keeps almost no additional neighbors together beyond random chance — it exists mainly to **distinguish individual items within a group**, not to preserve semantic structure.

This sets up the central tension explored in Section 4: that final, highly-discriminative token is exactly the one autoregressive decoding uses to make irreversible pruning decisions.

---

## 3. Part 2 — How SID Prediction Selects Items During Generation (Section 4)

### 3.1 Formal Setup
- At decoding step with prefix `p`, `S_p` = set of items whose SID begins with `p`.
- Beam search keeps only `B` extended prefixes at each position; `R_ℓ` = union of `S_p` over all retained prefixes at position ℓ.
- **If the held-out target is not in `R_ℓ`, no later token or final ranking step can ever recover it** — the removal is permanent.

### 3.2 Are Highly-Ranked Targets Removed Early?

**Setup**: Train a separate sequential item scorer `g(h,i)` (independent of the SID system). Keep only cases where this scorer places the true held-out target in its **top-10**. Then track what fraction of these "should-be-recoverable" targets survive SID generation at each token position.

**Figure 4 result — targets remaining (%) after each semantic token, k=10:**

| Decoder | Office T1 | Office T2 | Office T3 (final) | Scientific T1 | Scientific T2 | Scientific T3 (final) |
|---|---|---|---|---|---|---|
| TIGER | — | — | **35.4%** | — | — | **24.4%** |
| TIGER + item scores (α=0.75) | — | — | 88.3% | — | — | 90.9% |
| LIGER | — | — | **69.1%** | — | — | **75.2%** |
| LIGER + item scores | — | — | 91.7% | — | — | 96.8% |

- **TIGER retains only 35.4% (Office) / 24.4% (Scientific)** of targets that a separate scorer ranked in its top-10, purely because SID beam search pruned their prefixes early.
- LIGER (which has a dense retrieval component) does noticeably better (69.1% / 75.2%) but still loses a large fraction.
- Adding a **diagnostic** full-information item-score intervention (scoring every item under every possible next token, before beam reduction) dramatically increases retention (88–97%) — proving the loss is avoidable, but this diagnostic is too expensive to use directly (it's O(all items × all candidate tokens) at every step).

### 3.3 Why This Happens
The SID constructor decides which items share a prefix. Beam search then ranks *prefixes as a whole*, not individual items. If two encoder-neighbors get assigned different Level-3 tokens, the decoder must correctly predict probability mass on **both** separate sequences rather than one shared prefix — and if the target's specific prefix scores low (even if the item itself would rank highly), it gets discarded before the model ever "sees" the complete SID.

---

## 4. The Proposed Fix: Item-Supported Decoding (ISD)

### 4.1 Core Idea
ISD is a **lightweight, training-free, inference-time intervention**. It takes an item ranking (from any external ranker) and uses it to:
1. **Before beam reduction**: give extra support to SID prefixes that contain highly-ranked items, so they're less likely to be discarded.
2. **After SID generation completes**: re-order the final generated item list using the same ranking.

No SID constructor, encoder, or decoder is retrained — ISD works entirely as a decoding-time wrapper.

### 4.2 Constructing the Ranked Item Set `Q(h)`
Given user history `h`, an item ranker assigns score `s(h,i)` to every unconsumed item. Sort and keep top `J` items as `Q(h)`. Two ranking sources studied:

**(a) Training-statistics-based ranking** (no learned model needed):
- `A_{j,i} = log(1 + T_{j,i})` — log-scaled first-order item transition counts (prevents a few dominant transitions from swamping the score).
- `C_{x,i} = W_{x,i} / sqrt(N_x * N_i)` — cosine-normalized co-consumption within a window (prevents two independently popular items from scoring high just because both are popular).
- Combined score: `s_stat(h,i) = 0.5·z_h(A_{j,i}) + 0.5·z_h(mean_x∈H_m(h) C_{x,i})` — blends last-item transition + recent-window co-consumption, both z-normalized per history.

**(b) Sequential-model-based ranking**: use any trained sequential recommender's scores directly — the paper tests **SASRec** (ID-based) and **UniSRec** (content-aware).

→ Three ISD variants: **ISD (statistics)**, **ISD (SASRec)**, **ISD (UniSRec)**.

### 4.3 Using the Ranking During Decoding

**Before filtering** — at each semantic position, combine the decoder's rank of a prefix with the rank of its best-supported item, via **Reciprocal Rank Fusion**:
- `r_item(p) = min rank over i ∈ Q(h) ∩ S_p` (best-ranked item consistent with prefix `p`; ∞ if none)
- `F(p) = 1/(κ + r_dec(p)) + 1[r_item(p)<∞]/(κ + r_item(p))`
- Retain the `B` prefixes with the highest fused score `F(p)` — same rule at every position.

**After SID completion** — re-rank the final generated items similarly:
- `F_item(i) = 1/(κ + r_SID(i)) + 1[r_Q(i)<∞]/(κ + r_Q(i))`

Reciprocal rank fusion lets ISD combine rankings from **any model with any score scale** without needing model-specific calibration.

### 4.4 Complexity
- Ordinary SID beam search: `O(T_dec + L·B·V)`
- ISD: `O(T_dec + L·B·V + J·L + B·log B)` — for fixed `J`, `L`, `B`, `V`, this is the **same asymptotic complexity** as ordinary decoding. `Q(h)` is a one-time preprocessing step per history, excluded from decoding cost.

---

## 5. Experiments

### 5.1 Setup
- **Datasets**: Amazon Reviews — Baby, Office, Scientific domains (leave-one-out chronological split: last interaction = test, second-to-last = validation, rest = train).
- **Dataset stats**: Scientific (5,334 items / 11,024 users / 54,958 train interactions), Office (27,965 / 101,478 / 597,310), Baby (7,050 / 19,445 / 121,902).
- **Backbones tested**: TIGER (RQ-VAE SIDs) and LIGER (adds dense retrieval alongside SID generation).
- **Baselines**: SASRec, BERT4Rec, UniSRec (sequential); SETRec (order-agnostic token set); ETEGRec (jointly trained tokenizer + generative model).
- **Metrics**: NDCG@10/20, Recall@10/20. Each held-out target ranked against all other eligible items; 3 seeds, validation-based checkpoint selection.
- **Fixed ISD settings**: J=50 (ranked item set size), B=50 (beam width / prefixes retained), κ=60 (RRF smoothing constant), 3 semantic positions.

### 5.2 Main Results (Table 3 — Recommendation Results)

| Method | Scientific N@10 | Office N@10 | Baby N@10 |
|---|---|---|---|
| SASRec | 0.0844 | 0.1008 | 0.0347 |
| BERT4Rec | 0.0679 | 0.0909 | 0.0185 |
| UniSRec | 0.0842 | 0.1046 | 0.0296 |
| SETRec | 0.0822 | 0.1032 | 0.0353 |
| ETEGRec | 0.0783 | 0.1024 | 0.0337 |
| Statistics ranker (alone) | 0.0824 | 0.1016 | 0.0299 |
| **TIGER** | 0.0802 | 0.0949 | 0.0295 |
| + ISD (statistics) | 0.0891 (**+11.0%**) | 0.1074 (**+13.1%**) | 0.0349 (**+18.2%**) |
| + ISD (SASRec) | 0.0875 (+9.1%) | 0.1026 (+8.1%) | 0.0365 (**+23.9%**) |
| + ISD (UniSRec) | 0.0885 (+10.3%) | 0.1048 (+10.4%) | 0.0387 (**+31.2%**) |
| **LIGER** | 0.0880 | 0.0983 | 0.0398 |
| + ISD (statistics) | 0.0927 (+5.3%) | 0.1081 (+10.1%) | 0.0403 (+1.1%) |
| + ISD (SASRec) | 0.0914 (+3.8%) | 0.1010 (+2.8%) | 0.0406 (+1.8%) |
| + ISD (UniSRec) | 0.0921 (+4.6%) | 0.1011 (+2.9%) | 0.0416 (+4.5%) |

**Key findings:**
- **ISD numerically improves NDCG@10 for both TIGER and LIGER, across all three domains and all three ranking sources** — the improvement isn't tied to one hand-designed ranking heuristic; SASRec/UniSRec rankings work too, with zero decoder retraining.
- **Largest gain: TIGER + ISD (UniSRec) on Baby → +31.2% NDCG@10**.
- LIGER's gains are smaller overall (1.1%–10.1%) since it already has a dense retrieval path that mitigates some of the same loss.
- For TIGER, training-statistics-based ISD improves NDCG@10 but can *hurt* Recall@20 on some domains; SASRec/UniSRec-based ISD improves **all four metrics on all three domains** — richer external rankings generalize better than hand-designed statistics.

### 5.3 Ablation: Filtering vs. Ordering (Table 5)

Separates ISD's two mechanisms — supporting prefixes *before* beam reduction ("filtering") vs. re-ranking the final output ("ordering").

| Backbone | ISD Stage | Office N@10 | Office R@10 | Scientific N@10 | Scientific R@10 |
|---|---|---|---|---|---|
| TIGER | No ISD | 0.0949 | 0.1194 | 0.0802 | 0.1166 |
| TIGER | Filtering only | 0.0950 | 0.1194 | 0.0802 | 0.1167 |
| TIGER | Ordering only | 0.1035 | 0.1294 | 0.0887 | 0.1250 |
| TIGER | Filtering + Ordering | **0.1074** | **0.1349** | 0.0891 | 0.1235 |
| LIGER | No ISD | 0.0983 | 0.1257 | 0.0880 | 0.1291 |
| LIGER | Filtering only | 0.1015 | 0.1323 | **0.0934** | **0.1374** |
| LIGER | Ordering only | 0.1026 | 0.1292 | 0.0910 | 0.1289 |
| LIGER | Filtering + Ordering | **0.1081** | **0.1357** | 0.0927 | 0.1266 |

**Key finding**: **TIGER gets most of its gain from ordering** (it has no separate dense item head to fall back on, so reordering the final beam-search output matters more). **LIGER benefits more from filtering** on some domains (Scientific), since it already has a dense retrieval path — combining both stages is usually strongest overall, but they are genuinely **distinct interventions**, not interchangeable.

### 5.4 Robustness to SID Reassignment (Table 4)

Tests: when the *same item* gets a different SID due to an equivalent description reordering, can ISD still keep the alternative path alive during generation?

| Method | Office T1 | Office T2 | Office T3 | Scientific T1 | Scientific T2 | Scientific T3 |
|---|---|---|---|---|---|---|
| TIGER | 18.1% | 0.04% | 0.00% | 18.0% | 0.05% | 0.00% |
| + ISD (statistics) | 31.2% | 13.8% | 13.5% | 33.2% | 14.4% | 13.5% |
| + ISD (SASRec) | 33.3% | 14.6% | 13.8% | 35.9% | 15.2% | 13.8% |
| + ISD (UniSRec) | 34.0% | 15.3% | 14.2% | 33.8% | 14.3% | 13.1% |
| LIGER | 17.8% | 0.04% | 0.00% | 16.0% | 0.10% | 0.00% |
| + ISD variants | 31–34% | 13.7–15.3% | 13.2–14.2% | 32.5–35.4% | 14.4–15.1% | 13.2–13.7% |

- **Without ISD, TIGER/LIGER preserve almost none (~0%) of the reassigned SID path by the third token** — a purely cosmetic description change destroys the model's ability to find the item.
- **With ISD, 13–14% of reassigned paths survive through the final token** — a large relative improvement, though still far from perfect.
- **Complete retrieval remains 0%** — ISD helps the decoder follow a *valid alternative semantic path*, but it cannot fix the frozen decoder's inability to generate the exact new collision-resolution suffix. **ISD improves robustness to semantic reassignment but does not solve exact identity remapping.**

---

## 6. Key Takeaways

1. **SIDs conflate three distinct roles** (organizational prefix, unique identifier, generation-time filter) into one token sequence, and this conflation is the root cause of avoidable recommendation loss.
2. **Exact SID assignment is fragile and not semantically grounded** — the same item, described with identical facts in a different order, gets a different SID up to 73.5% of the time depending on the constructor. The decoder therefore partly memorizes arbitrary constructor quirks, not just item meaning.
3. **SIDs preserve category-level/coarse structure but discard most fine-grained neighborhood information** — only ~32% average recovery of true top-10 nearest neighbors across constructors/domains.
4. **The final SID token is disproportionately important and disproportionately risky**: it does the least amount of "useful" semantic organization (per Figure 3) but is the token most responsible for irrecoverable pruning during beam search.
5. **A large fraction of good candidates are lost before ranking even begins** — TIGER loses ~65–76% of targets that an independent scorer considered top-10-worthy, purely due to SID-prefix beam pruning.
6. **You don't need to retrain anything to fix a meaningful chunk of this** — ISD is a pure inference-time, architecture-agnostic patch that works with any external item ranker (even simple co-occurrence statistics) and yields consistent, sometimes large (up to +31.2% NDCG@10) improvements.
7. **Filtering (protecting promising prefixes) and ordering (re-ranking final output) are complementary, not redundant** — which one helps more depends on whether the backbone already has an alternate retrieval path (e.g., LIGER's dense head).
8. **ISD is a mitigation, not a cure** — it cannot recover items whose SID path the decoder has literally never learned to generate (e.g., a totally new collision-resolution suffix after reassignment). The deeper fix requires rethinking SID construction/architecture (see related work: SETRec, LIGER, APAO).

---

## 7. Relation to Prior Work

| System / Method | Approach | How This Paper Differs / Relates |
|---|---|---|
| **TIGER** | RQ-VAE hierarchical SID quantization + pure autoregressive generation | Used as primary backbone under study; shown to lose the most targets during beam pruning |
| **LIGER** | SID generation + dense retrieval as a second path for missed items | Also studied as backbone; less lossy than TIGER, but still benefits from ISD |
| **SETRec** | Predicts an order-agnostic token *set* instead of an ordered SID, avoiding left-to-right filtering | Alternative architectural fix; ISD instead works within existing ordered-SID decoders without retraining |
| **ETEGRec** | Jointly trains item tokenizer and generative recommender end-to-end | Baseline comparison; doesn't address the beam-search filtering issue this paper targets |
| **RQ-VAE / RQ-KMeans / DRQ / RQP-VAE / OPQ/PQ / Balanced assignment** | Various SID/vector-quantization constructors | All 8 evaluated as part of the ΔSID/F10/R10 constructor comparison (Table 2) |
| **APAO** | Retrains the decoder with prefix-level objectives to address premature removal | Requires retraining; ISD is training-free by design |
| **SASRec, BERT4Rec, UniSRec** | Sequential recommenders (non-generative) | Used both as evaluation baselines AND as ranking sources feeding into ISD |
| **Reciprocal Rank Fusion (Cormack et al. 2009)** | Classical rank-combination technique | Core mechanism ISD uses to fuse decoder rank + item rank without score calibration |

**Core novelty vs. prior decoding-fix approaches**: unlike SETRec (architectural change to token ordering) or LIGER (adds a whole dense retrieval path) or APAO (retrains the decoder), **ISD is the only approach that requires zero retraining and zero architecture change** — it's a drop-in decoding-time wrapper compatible with any existing frozen SID system.

---

## 8. Relevance for AdTech / Recommendation Work

- **Directly actionable for any team running TIGER/LIGER-style generative retrieval in production**: ISD can be layered on top of an *already-deployed* SID model without any retraining cycle — a very low-risk way to test whether beam-search pruning is costing recall/NDCG.
- **The core diagnostic (Section 4.2 — "top-k target retention per token")** is a reusable evaluation technique any team could apply to their own generative retrieval system to check how much of their candidate loss happens *before* their ranking stage even sees the candidates — complementary to the UniSGR/TSGR papers' focus on making SIDs value-aware at construction time.
- **The "reorder same info, get a different SID" test (ΔSID)** is a good sanity check / regression test for any SID-based system — if your constructor is very sensitive to superficial input changes, your generation targets are noisier than they need to be, hurting sample efficiency.
- **Reciprocal Rank Fusion** for combining a generative decoder's confidence with an external ranker's score is a broadly reusable, calibration-free pattern applicable well beyond recommendation (e.g., ads retrieval + business-value ranking, as seen in TSGR/UniSGR).
- Useful counterpoint to TSGR/UniSGR (which bake value-awareness into SID *construction*): this paper shows that even after such improvements, **beam-search-time filtering itself can still discard good candidates**, suggesting ISD-style inference-time safeguards are a complementary, not competing, mitigation.

---

## References (Key)

- TIGER — Rajput et al., NeurIPS 2023 — "Recommender Systems with Generative Retrieval"
- LIGER — Yang et al., TMLR 2025 — "Unifying Generative and Dense Retrieval for Sequential Recommendation"
- SETRec — Lin et al., SIGIR 2025 — "Order-agnostic Identifier for LLM-based Generative Recommendation"
- ETEGRec — Liu et al., SIGIR 2025 — "Generative Recommender with End-to-End Learnable Item Tokenization"
- APAO — Yu et al. 2026 — "Adaptive Prefix-Aware Optimization for Generative Recommendation"
- RQ-VAE (residual quantization) — Lee et al., CVPR 2022
- Reciprocal Rank Fusion — Cormack, Clarke & Buettcher, SIGIR 2009
- SASRec — Kang & McAuley 2018; BERT4Rec — Sun et al., CIKM 2019; UniSRec — Hou et al., KDD 2022
- CheckList / behavioral testing methodology — Ribeiro et al., ACL 2020
- Dataset: Amazon Reviews (Ni et al., EMNLP-IJCNLP 2019)
- Code/artifacts: https://anonymous.4open.science/r/ISD-CF7C
- arXiv: https://arxiv.org/abs/2607.24995