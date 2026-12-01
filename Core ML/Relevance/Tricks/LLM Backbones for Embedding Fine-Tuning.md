

title: LLM Backbones for Embedding Fine-Tuning aliases: - LLM Embeddings - Reasoning Embeddings - Decoder Embeddings - LLM2Vec - DeepSeek Embeddings tags: - nlp - embeddings - research-paper related: - "[[E5 Text Embeddings Paper Summary]]" - "[[Sentence-BERT Paper Summary]]" - "[[Embedding & Retrieval — Practical Tips & Tricks]]"

## Table of Contents

- [[#Why LLM Backbones Beat Encoder-Only Models]]
    - [[#The Pre-training Task Gap]]
    - [[#The Anisotropy Problem]]
    - [[#Instruction Tuning Transfer]]
        
- [[#Why Reasoning RL Training Further Helps]]
    
    - [[#The Core Argument]]
        
    - [[#Geometric Effect on Representations]]
        
    - [[#Does Reasoning Transfer to General Semantic Similarity?]]
        
- [[#The Causal Attention Problem + LLM2Vec Fix]]
    
    - [[#Why Causal Attention is Suboptimal for Embeddings]]
        
    - [[#LLM2Vec Recipe (2024)]]
        
- [[#Candidate Model Tiers]]
    
    - [[#Tier 1 — Proven + Reasoning Trained]]
        
    - [[#Tier 2 — Strong Reasoning Untapped for Embeddings]]
        
    - [[#Tier 3 — Good Base LLMs Lighter Reasoning RL]]
        
- [[#Recommended Recipes]]
    
- [[#Size Sweet Spot Reference]]
    
- [[#Open Problems]]
    
- [[#See Also]]
    

---

## Why LLM Backbones Beat Encoder-Only Models

### The Pre-training Task Gap

BERT/RoBERTa — the backbone behind [[Sentence-BERT Paper Summary|SBERT]] and [[E5 Text Embeddings Paper Summary|E5]] — were pre-trained with **Masked Language Modeling (MLM)**:

$$\mathcal{L}_{\text{MLM}} = -\sum_{t \in \mathcal{M}} \log P(x_t \mid x_{\setminus \mathcal{M}})$$

Mask a subset $\mathcal{M}$ of tokens, predict them from surrounding context. What the model learns: local syntactic patterns, word co-occurrence statistics, short-range semantic coherence.

Modern LLMs go through a fundamentally richer multi-stage pipeline:

| Stage                    | Objective                                   | What It Teaches                                                    |
| ------------------------ | ------------------------------------------- | ------------------------------------------------------------------ |
| Autoregressive LM        | Next-token prediction (trillions of tokens) | Document-level coherence, world knowledge, long-range dependencies |
| Instruction tuning (SFT) | Follow natural language task descriptions   | Task comprehension, semantic role understanding                    |
| RLHF / DPO               | Human preference alignment                  | Semantic quality, relevance judgement                              |
| Reasoning RL (GRPO)      | Correct answers on hard reasoning problems  | Precise concept distinctions, compositional semantics              |

The core asymmetry:

```
MLM:  "what word fits here?"      → surface pattern learning
LLM:  "what does this text mean?" → holistic document-level semantics
```

### The Anisotropy Problem

Raw BERT representations are **anisotropic** — the embedding space is degenerate. Evidence from [[Sentence-BERT Paper Summary]]:

| Method                   | STS-B Test (Spearman)             |
| ------------------------ | --------------------------------- |
| GloVe avg pooling (2014) | 58.02                             |
| Raw BERT CLS             | **16.50** ← worse than 2014 GloVe |
| SBERT mean pooling       | 84.67                             |

BERT's token prediction objective trains representations to reconstruct tokens, not to be geometrically meaningful for semantic similarity. E5 and SBERT must **construct** a usable similarity space from scratch via contrastive loss.

LLM representations are more isotropic by default. Next-token prediction over diverse, long-form text distributes representations more uniformly. Contrastive fine-tuning on an LLM backbone **refines** an already meaningful space.

### Instruction Tuning Transfer

SFT teaches the model: "given task description $T$, do $X$." When Qwen3-Embedding receives:

```
Instruct: Retrieve passages that answer the following question
Query: What causes hyperinflation?
```

…it already understands the relationship between a question and a relevant passage — because SFT trained it to _answer_ such questions. Embedding fine-tuning teaches it to compress that understanding into a vector rather than generating tokens.

BERT has no such concept. It maps the token string to a hidden state based on token co-occurrence alone.

---

## Why Reasoning RL Training Further Helps

### The Core Argument

SFT provides a weak supervision signal: "does the next token look plausible?" Surface patterns are often sufficient to satisfy this objective.

Reasoning RL (GRPO, PPO on hard problems) applies a **sparse, outcome-based reward**: the final answer is either correct or incorrect. No partial credit for plausible-sounding wrong answers. To consistently produce correct answers across multi-step chains, the model must:

- Maintain precise semantic distinctions across many reasoning steps
    
- Distinguish subtly different concepts (necessary vs. sufficient, correlation vs. causation)
    
- Track entity relationships and state across long contexts
    

The reward propagates through the **entire forward pass** — including the hidden states that are pooled into an embedding vector. The representation space is directly reshaped by the need for semantic precision.

### Geometric Effect on Representations

```
SFT-only backbone:
  "bank (river)"    ●
  "bank (finance)"  ●       ← nearby; surface form dominates

Reasoning-trained backbone:
  "bank (river)"    ●
  "bank (finance)"            ●   ← well-separated; semantic function dominates
```

Reasoning RL forces the model to represent concepts by their _functional role_ in reasoning, not their _surface co-occurrence_ statistics.

> [!warning] Reasoning ≠ Thinking at Inference Reasoning RL training reshapes internal representations **during training**. At embedding inference time, thinking/CoT must be **DISABLED** (`thinking=False`). The benefit is purely from how representations were shaped — not from running chain-of-thought. Running `thinking=True` at inference adds ~40% latency with **zero** embedding quality gain: thinking tokens are generated output and never feed back into the encoder hidden states.

### Does Reasoning Transfer to General Semantic Similarity?

Reasoning training concentrates on math, code, and formal logic. The concern: does precision in those domains transfer to general retrieval?

Evidence leans **yes**: the semantic precision required for formal reasoning (tracking multi-hop entity relationships, distinguishing near-synonyms in logical proofs) is domain-general. Qwen3-Embedding (reasoning backbone) consistently outperforms GTE-Qwen2-7B (same architecture, non-reasoning Qwen2 backbone) across general MTEB benchmarks.

---

## The Causal Attention Problem + LLM2Vec Fix

### Why Causal Attention is Suboptimal for Embeddings

Default decoder LLMs use **causal attention**: each token at position $t$ attends only to positions $\leq t$.

$$A_{ij} = \begin{cases} \text{softmax}\left(\frac{Q_i K_j^T}{\sqrt{d_k}}\right) & \text{if } j \leq i 0 & \text{otherwise} \end{cases}$$

Only the final EOS token has attended to the full sequence — making it the only valid pooling target. The entire meaning of a passage must flow through a **single token**: a severe information bottleneck.

Bidirectional attention (BERT-style) allows full sequence visibility, making mean pooling over all tokens valid and significantly richer.

### LLM2Vec Recipe (2024)

Three steps to convert any causal LLM into a strong bidirectional embedding model:

**Step 1 — Enable Bidirectional Attention**

Remove the causal mask. Every token attends to every other token. Mean pooling becomes valid:

$$\mathbf{u} = \frac{\sum_{t=1}^{T} m_t \cdot \mathbf{h}_t}{\sum_{t=1}^{T} m_t}$$

where $m_t \in 0,1$ is the attention mask and $\mathbf{h}_t$ is the hidden state at position $t$.

**Step 2 — Masked Next-Token Prediction (MNTP)**

The model's attention patterns were optimised for causal attention; bidirectional attention is a distribution shift. A short MNTP fine-tuning step adapts the attention patterns. Analogous to MLM but for a decoder. _Not_ full pre-training — typically a few hundred steps.

**Step 3 — Contrastive Fine-Tuning**

Unsupervised SimCSE-style warmup, then supervised contrastive training with hard negatives:

$$\mathcal{L}_{\text{InfoNCE}} = -\frac{1}{n} \sum_{i=1}^{n} \log \frac{e^{s(q_i, p_i^+)/\tau}}{e^{s(q_i, p_i^+)/\tau} + \sum_{j} e^{s(q_i, p_j^-)/\tau}}$$

> [!success] The Most Promising Untested Recipe **DeepSeek-R1-Distill-Qwen-7B → LLM2Vec (bidirectional + MNTP) → contrastive FT**
> 
> R1-Distill has the strongest reasoning RL signal of any open 7B model — shaped by GRPO distillation from a 671B reasoning model. Applying LLM2Vec to this backbone has not been published. This is an open research opportunity that directly tests the "reasoning RL shapes representations" hypothesis.

---

## Candidate Model Tiers

### Tier 1 — Proven + Reasoning Trained

Safest bets. Direct blueprint exists via Qwen3-Embedding as a reference implementation.

|   |   |   |   |   |
|---|---|---|---|---|
|Model|Params|Reasoning Training|Embedding MTEB|Notes|
|**Qwen3-8B-Instruct**|8B|SFT + GRPO RL|~68+|SOTA reference via Qwen3-Embedding-8B|
|**Qwen3-4B-Instruct**|4B|SFT + GRPO RL|~65+|~90% of 8B quality at half cost|
|**Qwen3-32B-Instruct**|32B|SFT + GRPO RL|SOTA territory|For pushing quality ceiling; significant hardware|

### Tier 2 — Strong Reasoning, Untapped for Embeddings

> [!note] DeepSeek R1 Distillation R1-Distill models are trained via **knowledge distillation from DeepSeek-R1-671B** — the strongest open reasoning model. Their internal representations are shaped by GRPO RL on the hardest reasoning tasks, compressed into a 7–14B model. This is the "reasoning training shapes representations" hypothesis in its most concentrated available form. No serious embedding fine-tuning paper has been published on these backbones.

|   |   |   |   |
|---|---|---|---|
|Model|Params|Reasoning Training|Why Interesting|
|**DeepSeek-R1-Distill-Qwen-7B**|7B|Distilled from R1-671B (pure GRPO)|Strongest reasoning signal at 7B; shaped by 671B model; unexplored for embeddings|
|**DeepSeek-R1-Distill-Qwen-14B**|14B|Same|Better quality; practical on 2×A100|
|**DeepSeek-R1-Distill-Llama-8B**|8B|Same, LLaMA backbone|For LLaMA ecosystem preference|
|**Phi-4-reasoning**|14B|Microsoft RL reasoning FT|Strong per-parameter efficiency; under-explored for embeddings|

### Tier 3 — Good Base LLMs, Lighter Reasoning RL

|   |   |   |
|---|---|---|
|Model|Params|Notes|
|**Mistral-7B-Instruct**|7B|Proven by E5-mistral (66.6 MTEB); SFT-heavy, minimal reasoning RL|
|**LLaMA-3.1-8B-Instruct**|8B|LLM2Vec paper baseline; strong SFT|
|**Gemma-3-12B**|12B|Google; strong but lighter reasoning RL training|

Solid backbones but the reasoning-training advantage applies less here. Quality derives from LLM pre-training breadth, not representation precision from RL.

---

## Recommended Recipes

### Recipe 1 — Safe Production Path (Qwen3-8B)

```
Qwen3-8B-Instruct
  → LLM2Vec: enable bidirectional attention + MNTP (1–2 days, 4×A100-80GB)
  → Contrastive FT: InfoNCE, τ=0.01
      In-batch negatives N=32,768 via GradCache
  → Hard negative mining: 7 per query (BM25 + ANN)
  → KL-div distillation from cross-encoder teacher (optional, +2–3 MTEB)
  → MRL training: [256, 512, 1024, 4096] dims
  → LoRA r=16, α=32 if GPU-constrained
```

> [!tip] Reference Ceiling Compare your fine-tuned model against **Qwen3-Embedding-8B** (off-the-shelf, same backbone). Any gap reflects fine-tuning data and recipe differences — not backbone limitations. See [[Embedding & Retrieval — Practical Tips & Tricks#GradCache]] for memory-decoupled batching.

### Recipe 2 — Research Path (DeepSeek-R1-Distill-Qwen-7B)

```
DS-R1-Distill-Qwen-7B
  → LLM2Vec: bidirectional + MNTP
  → Same contrastive FT pipeline as Recipe 1
  → Ablation: compare head-to-head vs Qwen3-8B on MTEB
```

**The key research question this answers**: Does stronger reasoning RL training (R1 distillation from 671B) produce better embeddings than Qwen3-level reasoning training at equivalent parameter scale? A positive result directly validates the "reasoning shapes representations" hypothesis with an isolated variable.

### Recipe 3 — Efficiency Path (Qwen3-4B)

```
Qwen3-4B-Instruct
  → LLM2Vec
  → Contrastive FT with MRL [256, 512, 1024]
  → Single 24GB GPU with LoRA + gradient checkpointing
```

> [!tip] MRL for Production Train with MRL dims `[256, 512, 1024]` — at 1024d you recover ~97% of full-dim quality at 4× lower ANN storage cost. See [[Embedding & Retrieval — Practical Tips & Tricks#MRL 2-Stage Pipeline]].

---

## Size Sweet Spot Reference

|   |   |   |
|---|---|---|
|Range|Recommended Models|Use Case|
|**< 3B**|Qwen3-0.6B, Phi-4-mini|Edge / latency-sensitive / on-device inference|
|**3–8B**|Qwen3-4B, DS-R1-Distill-7B|Best quality/cost ratio for most production RAG|
|**8–15B**|Qwen3-8B, Phi-4-reasoning|SOTA territory; fits 1×A100-80GB with LoRA|
|**> 15B**|Qwen3-32B, DS-R1-Distill-32B|Research / offline batch indexing only|

The **7–8B range** is the community sweet spot: largest model fitting on a single A100-80GB for full fine-tuning, or a single 24GB GPU with LoRA + gradient checkpointing.

---

## Open Problems

> [!danger] Known Limitations
> 
> - **No clean ablation**: Reasoning RL contribution has not been isolated from general LLM quality improvements (better architecture, newer training recipes, more data). Correlation ≠ causation.
>     
> - **Domain transfer uncertainty**: Reasoning training concentrates on math/code/logic. Transfer to general STS and web retrieval is empirically promising but not theoretically guaranteed.
>     
> - **MNTP overhead**: Bidirectional attention adaptation adds training complexity and may partially degrade original generation quality — matters if the model is dual-use (embeddings + generation).
>     
> - **Inference cost**: LLMs are 10–100× more expensive at inference than BERT-based encoders. High-throughput production indexing at 330M-document scale (E5-scale) with an 8B model is costly. MRL truncation partially mitigates storage/search cost but not encoding latency.
>     
> - **Pooling strategy**: Last-token (EOS) pooling vs. mean pooling after bidirectional conversion is unsettled. LLM2Vec favors mean post-conversion; Qwen3-Embedding uses last-token. Both approaches appear in SOTA models without consensus.
>     

---

## See Also

- [[E5 Text Embeddings Paper Summary]] — contrastive pre-training on an encoder backbone; the "old" paradigm. CCPairs dataset, consistency-based filtering, InfoNCE loss, KL-div distillation.
    
- [[Sentence-BERT Paper Summary]] — original bi-encoder from BERT; the anisotropy problem (raw BERT CLS = 16.50 STS-B); why encoder-only models need contrastive fine-tuning to be useful.
    
- [[Embedding & Retrieval — Practical Tips & Tricks]] — production deployment: MRL 2-stage pipeline, FAISS index selection, hard negative mining, chunking strategies, per-model instruction prefixes, vector DB comparison.