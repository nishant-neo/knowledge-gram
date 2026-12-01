
date: 2026-06-17 
type: paper-summary 

>tags: - #embeddings #text-representation #NLP #transformer #gemma #google-deepmind #dense-retrieval #distillation #matryoshka 

status: reviewed 
arxiv: "2509.20354" 
version: v3 (Nov 1, 2025)

## Overview

**Paper**: EmbeddingGemma: Powerful and Lightweight Text Representations 
**Authors**: Henrique Schechter Vera, Sahil Dua (co-first authors, equal contributions) + large team 
**Organization**: Google DeepMind 
**Model Size**: **308M parameters**, 578 MB memory (bf16) 
**Backbone**: Gemma 3 300M decoder-only language model

> [!abstract] TL;DR EmbeddingGemma adapts the Gemma 3 decoder-only LLM into a **308M encoder-only** text embedding model via T5Gemma encoder-decoder initialization. It is trained with **3 distinct losses** (NCE contrastive, spread-out regularizer, embedding distillation from Gemini Embedding) plus MRL, model souping, and quantization-aware training. It achieves **#1 on MTEB Multilingual, English, and Code leaderboards** among sub-500M models, and is competitive with models nearly double its size.


## Problem Statement

Recent SOTA embedding models (NV-Embed, GritLM-7B, E5-Mistral) trend toward several **billion parameters** — too large for low-latency, high-throughput, and **on-device** applications.

**Goal**: Build a lightweight (<500M param) general-purpose embedding model that rivals large LLM-based embedders — without sacrificing expressiveness, multilingual coverage, or code understanding.

---

## Architecture

EmbeddingGemma is an **encoder-only transformer** adapted from a pretrained 300M decoder-only Gemma 3 model via the **T5Gemma recipe** (encoder-decoder intermediate step).

### Forward Pass (exact from paper)

Given input sequence **T** of _L_ tokens:

```
T_embed = M_n(T)          ∈ ℝ^(L × d_M)   # n-layer transformer, bidirectional attention
P_embed = P(T_embed)       ∈ ℝ^(d_M)       # mean pooling over sequence axis
E_U     = g(P_embed)       ∈ ℝ^(d_U)       # linear projection (upscale)
E       = f(E_U)           ∈ ℝ^d            # linear projection (target dim)
```

**Hyperparameters**: n=24 layers, d_M=768, d_U=3072, d=768

Embeddings for queries and passages:

```
q_i  = f(g(P(M_n(t_q ⊕ q_i))))
p±_i = f(g(P(M_n(t_p ⊕ p±_i))))
```

where `t_q` and `t_p` are task prompt strings prepended to query and passage respectively.

### Task Prompt Format (from paper)

| Input Type        | Format                                          |
| ----------------- | ----------------------------------------------- |
| Retrieval query   | `"task: search result \| query: {content}"`     |
| Retrieval passage | `"title: {title \| 'none'} \| text: {content}"` |

### Embedding Dimensions (via MRL)

Supports: **768, 512, 256, 128** dimensions (default: 768)

---

## The Three Losses

### Loss 1 — NCE Contrastive Loss ($ℒ_C$)

Noise-contrastive estimation with **in-batch negatives** and **hardness weighting**:

$$\mathcal{L}_C = \frac{1}{B} \sum_{i=1}^{B} \left[ -\log \frac{e^{\text{sim}(\mathbf{q}_i, \mathbf{p}_i^+)/\tau}}{w_i e^{\text{sim}(\mathbf{q}_i, \mathbf{p}_i^-)/\tau} + \sum_{j=1}^{B} \mathbb{1}_{\text{TN}}(i,j) e^{\text{sim}(\mathbf{q}_i, \mathbf{p}_j^+)/\tau}} \right]$$

- **$sim(x,y) = x⊤y / (‖x‖‖y‖)$** — cosine similarity
    
- **$𝟙_TN(i,j)$** — false negative mask: 0 if $q_i=q_j$ or $p+_i=p+_j$, else 1
    
- **Hardness weight**: $w_i = exp(α · sg(sim(q_i, p⁻_i)))$, with **α = 5.0** (hyperparameter)
    
- **sg(·)** = stop-gradient operator — weights based on current difficulty without backpropagating through them

> [!tip] Key Insight on Hardness Weighting The model is penalized more heavily for failing to distinguish query-hard_negative pairs that are already close in embedding space, forcing more discriminative representations.

~~~
What 𝟙_TN(i,j) Does

It's a simple **on/off switch** (0 or 1) that removes these false negatives from the loss:

Copy

```
𝟙_TN(i, j) = 0   if q_i == q_j   (same query appears twice in the batch)
              0   if p+_i == p+_j  (same positive document appears twice)
              1   otherwise        (safe to use as a negative)
```

When it's **0** → that pair is **excluded** from the denominator of the loss (as if it doesn't exist).  
When it's **1** → that pair is **included** as a normal negative.
~~~

---

### Loss 2 — Spread-out Regularizer ($ℒ_S$)

Based on the **Global Orthogonal Regularizer (GOR)** from Zhang et al. 2017:

$$\mathcal{L}_S = \frac{1}{B(B-1)} \sum_{\substack{i,j \in \mathcal{B} i \neq j}} (\mathbf{q}_i^\top \mathbf{q}_j)^2 + \frac{1}{B(B-1)} \sum_{\substack{i,j \in \mathcal{B} i \neq j}} (\mathbf{p}_i^{+\top} \mathbf{p}_j^+)^2$$

**Purpose**: Makes a random pair of embeddings statistically similar to two points uniformly sampled from the unit sphere (matching mean and second moment).

> [!note] Implementation Detail Only the **"second moment" term** of the original GOR definition is used — the authors found this is sufficient to push the "mean" term toward its target as well.

**Benefits**:

- Embeds are spread across embedding space → full utilization of capacity
    
- Robustness to **quantization** (especially embedding quantization)
    
- Efficient retrieval via **ANN algorithms** (e.g., FAISS, ScaNN)
    

---

### Loss 3 — Embedding Matching / Distillation Loss ($ℒ_D$)

Based on **EmbedDistill** (Kim et al. 2023) — geometric knowledge distillation for IR:

$$\mathcal{L}_D = \mathcal{L}_D^Q + \mathcal{L}_D^{P^+} + \mathcal{L}_D^{P^-}$$

**Difference from prior distillation work**: Previous approaches distill only the teacher's query-document _relevance scores_. EmbeddingGemma instead **directly aligns the embedding space** with the teacher (Gemini Embedding).

**Novel extension vs. Kim et al. 2023**: Applied to queries, positive passages, **AND hard negative passages** (uniform weighting). This teaches the student how the teacher discriminates between query and hard negatives — analogous to the role of hard negatives in NCE.

> [!tip] Why Hard Negatives in Distillation? "The model learns how the teacher discriminates between the queries and its corresponding hard negatives" — this is the key improvement over standard embedding distillation.

---

### Combined Objective

All three losses are used together. **$ℒ_C$** and **$ℒ_S$** are additionally wrapped with **MRL (Matryoshka Representation Learning, Kusupati et al. 2022)** — splitting each into _k_ separate losses applied to _k_ overlapping sub-dimensions of the embedding, equally weighted.

---

## Training Recipe

EmbeddingGemma sees approximately **2.1 trillion tokens** in total across all training stages.

### Stage 1 — Encoder-Decoder Pretraining (T5Gemma Recipe)

- Initialize encoder-decoder from **Gemma 3 decoder-only checkpoint**
    
- Pretrain further on Gemma 3 pretraining data with **UL2 objective** (Tay et al. 2023)
    
- Extract the **encoder** as EmbeddingGemma's backbone
    
- Provides bidirectional attention + encoder specialization in input understanding
    
- Inherits Gemma 3's 100+ language coverage
    

### Stage 2 — Pre-finetuning (~314B tokens)

- Large-scale **unsupervised** data; only (query, target) pairs — no hard negatives (data too noisy for quality hard negative mining)
    
- **Larger batch size** → gradient stability + more effective in-batch negatives
    
- Task types (evenly weighted): QA, sentence similarity, code retrieval, web search
    
- Languages: natural and programming
    
- Includes billions of **title + body text pairs** crawled from the web
    

### Stage 3 — Finetuning (~20B tokens)

- Smaller but **higher-quality, task-specific** datasets
    
- **Smaller batch size**, uses hard negatives
    
- Each batch from a single dataset (in-batch negatives more discriminative same-task)
    
- Three task groups: **task diversity**, **language diversity**, **coding capability**
    
- Datasets: subset of Gecko academic datasets + Gemini Embedding synthetic datasets
    
- **Mixture optimization via Bayesian optimization**: seed from grid-search result + 10 Dirichlet-sampled random mixtures → each mixture specializes in different domains
    

### Additional Techniques

**Model Souping** (Wortsman et al. 2022):

- Final model = **unweighted average** of parameters from all Bayesian-optimized finetuning runs
    
- Outperforms every individual ingredient checkpoint (Table 4: Souped 61.2 vs. best individual 60.4)
    
- Novel finding: souping works across **different training mixtures**, not just different hyperparameters
    

**Quantization-Aware Training** (Jacob et al. 2018):

- Applied during finetuning stage
    
- Three configs provided:
    
    - `int8*` — per-block quantization
        
    - `Mixed†` — per-channel (int4 for embedding/feedforward/projection, int8 for attention)
        
    - `int4*` — per-block quantization
        

---

## Ablation Studies

All ablations evaluated on MTEB(Multilingual, v2). Models finetuned on one mixture only (no souping unless noted).

### 3.1 Initialization Strategy (Table 2)

|   |   |   |   |   |
|---|---|---|---|---|
|Initialization|Mean (Task)|Mean (Type)|Retrieval|STS|
|**Encoder-Decoder**|**60.4**|**53.6**|**60.2**|**74.5**|
|Decoder-only|59.7|52.6|58.3|73.9|
|Random|45.2|39.2|35.5|62.1|

→ Encoder-decoder init outperforms decoder-only due to (i) bidirectional attention and (ii) encoder parameters specializing in input understanding.

### 3.2 Pooling Types (Table 3)

|   |   |   |   |   |
|---|---|---|---|---|
|Pooling|Mean (Task)|Mean (Type)|Retrieval|STS|
|**Mean**|**60.4**|**53.6**|**60.2**|**74.5**|
|Attention|60.2|53.1|61.7|74.1|
|First Token|59.9|52.9|58.6|73.8|
|Last Token|59.7|52.6|57.8|73.8|

> [!warning] Counterintuitive Finding **Mean pooling beats attention pooling** despite attention having learnable parameters (multi-head attention with 4 heads, query matrix Q ∈ ℝ^(1×d_M)). Simple non-parametric pooling is more effective for encoder embeddings.

### 3.3 Model Souping (Table 4)

|   |   |   |   |
|---|---|---|---|
|Model|Mean (Task)|Mean (Type)|Retrieval|
|**Souped**|**61.2**|**54.3**|**62.5**|
|Mix 1|60.4|53.4|61.0|
|Mix 2|60.4|53.6|60.2|
|Mix 3|60.1|53.3|58.2|

→ Soup outperforms all ingredients in every task type. Each mixture specializes in different domains — synergistic.

---

## Experimental Results

### Quantization Robustness (Table 1)

|   |   |   |   |
|---|---|---|---|
|Precision|MTEB Multi Mean(Task)|MTEB Eng Mean(Task)|MTEB Code|
|bf16 (full)|**61.15**|**69.67**|**68.76**|
|int8 (per-block)|60.93|69.49|68.70|
|Mixed (per-channel)|60.69|69.32|68.03|
|int4 (per-block)|60.62|69.31|67.99|

→ **Less than 0.8% degradation** even at int4. Lead over other models persists under quantization.

### Embedding Dimension Robustness (Table 6 / Table 9)

|   |   |   |
|---|---|---|
|Dimensions|MTEB Multi Mean(Task)|MTEB Eng Mean(Task)|
|768d|61.2|69.7|
|512d|60.7|69.2|
|256d|59.7|68.4|
|128d|58.2|66.7|

→ Even at **128d**, EmbeddingGemma achieves highest Task Mean and Task Type Mean among sub-500M models.

### Main Benchmark Comparison (Table 5 — Key Models)

|   |   |   |   |   |   |   |   |
|---|---|---|---|---|---|---|---|
|Model|Params|Memory|MTEB Multi Mean(Task)|MTEB Eng Mean(Task)|MTEB Code|XOR-Retrieve|XTREME-UP|
|**EmbeddingGemma**|**308M**|**578MB**|**61.15**|**69.67**|**68.14**|**84.14**|**47.72**|
|GTE-Multilingual-Base|305M|582MB|58.24|—|55.33|—|19.05|
|mE5-Large|560M|1068MB|63.22|65.53|60.55|—|18.68|
|BGE-M3|568M|2167MB|59.56|—|—|—|26.91|
|Jina Embeddings v3|572M|1092MB|58.37|—|58.03|—|8.54|
|Qwen3 Embedding 0.6B|595M|2272MB|64.34|70.70|74.57|—|6.64|
|Gemini Embedding|—|—|68.37|73.30|75.54|90.42|64.33|
|Cohere Multilingual v3|—|—|61.12|66.01|57.26|—|—|
|text-embedding-3-large|—|—|58.93|66.43|65.73|68.76|18.80|
|Gecko Embedding†|278M|—|53.47|66.38|—|41.24|7.61|

### MTEB Rankings (sub-500M)

- **#1** on MTEB(Multilingual, v2) — **8th overall** (17 places above 2nd best sub-500M model)
    
- **#1** on MTEB(English, v2) — 16th overall
    
- **#1** on MTEB(Code, v1) — 7th overall
    
- Ranks **#3, #2, #2** among ALL sub-1B models (multi, English, code)
    
- Outperforms commercial API models **Cohere Multilingual v3** and **text-embedding-3-large**
    

### Standout Results

- **XTREME-UP** (MRR@10, 20 underrepresented Indo-European languages): 47.72 — dramatically outperforms all other open models including 7B models (Linq-Embed-Mistral: 24.6, gte-Qwen2-7B: 17.4) and commercial APIs (text-embedding-3-large: 18.8). Only commercial voyage-3-large (39.2) comes close.
    
- **MTEB(Code) AppsRetrieval**: +37.6 over second-best model
    
- **MTEB(Code) CosQA**: +10.0 over second-best model
    

---

## Key Takeaways

> [!success] Strengths
> 
> - **T5Gemma encoder init > decoder-only init**: Bidirectional attention + encoder specialization give a materially better starting point for embeddings
>     
> - **3-loss combination is synergistic**: NCE (discrimination) + GOR spread-out (geometry) + embedding distillation (teacher alignment) each address distinct aspects
>     
> - **Mean pooling beats attention pooling**: A clean, counterintuitive finding — no learnable pooling needed
>     
> - **Model souping over mixture variation**: More effective than souping over hyperparameter runs; mixture diversity creates complementary experts
>     
> - **Extreme quantization robustness**: int4 loses <0.8% on MTEB — critical for on-device deployment
>     
> - **Remarkable low-resource language performance**: XTREME-UP results vastly exceed larger models
>     

> [!warning] Limitations & Open Questions
> 
> - Still outperformed by Gemini Embedding (the teacher) — knowledge distillation has a ceiling
>     
> - Qwen3 Embedding 0.6B beats EmbeddingGemma on aggregate MTEB multilingual (64.34 vs 61.15) despite being larger
>     
> - Default context window is 512 tokens for most tasks (up to 2048 for long-context tasks)
>     
> - No public ablation on the impact of individual losses in isolation
>     
> - Future work needed: multimodal embeddings (image, audio, video)
>     

---

## Connections & Applications

### Pipeline Position

```
Stage 1 (Retrieval)          Stage 2 (Reranking)
EmbeddingGemma    ──────►    [[jina-reranker-v3 Paper Summary]]
(bi-encoder)                 (listwise cross-attention)
Fast, offline-indexable      Slow, precise, re-orders top-k
```

### Practical Usage Notes

- **On-device / edge**: int4 quantization at 578MB base → ~72MB int4 — viable for mobile
    
- **RAG pipelines**: Use as the retrieval (first-stage) encoder; pair with a reranker for precision
    
- **Code search**: Exceptional performance on AppsRetrieval and CosQA — strong for code retrieval in Ads tech stacks
    
- **Low-resource languages**: Best-in-class for underrepresented languages at this parameter count
    

### Related Models & Papers

- [[Gemma 3]] — decoder-only backbone
    
- [[T5Gemma]] (Zhang et al. 2025a) — encoder-decoder adaptation recipe
    
- [[Gemini Embedding]] (Lee et al. 2025b) — distillation teacher
    
- [[Gecko]] (Lee et al. 2024) — prior model in same lineage
    
- [[EmbedDistill]] (Kim et al. 2023) — geometric distillation method used for ℒ_D
    
- [[MRL]] (Kusupati et al. 2022) — Matryoshka Representation Learning for dimension flexibility
    
- [[GOR]] (Zhang et al. 2017) — spread-out regularizer origin
    
- [[MTEB]] (Muennighoff et al. 2022) — primary evaluation benchmark
    
- [[jina-reranker-v3 Paper Summary]] — complementary reranking model
    

---

## Personal Notes

> [!note] My Thoughts _Add your own observations, questions, and connections here..._

- The 3-loss setup is worth replicating: NCE + GOR + distillation covers discrimination, geometry, and teacher alignment — a clean decomposition
    
- Test EmbeddingGemma-308M on internal Ads retrieval datasets vs. BGE-M3 and GTE
    
- Evaluate int4 quantized version for latency-constrained serving use cases
    
- The XTREME-UP result is striking — worth investigating for any multilingual retrieval task
    
- Explore pairing with [[jina-reranker-v3 Paper Summary]] as a full retrieve-then-rerank pipeline
    

---

## References

- 📄 [arXiv: 2509.20354](https://arxiv.org/abs/2509.20354)
    
- 🤗 [Model on HuggingFace / Google AI](https://ai.google.dev/gemma/docs/embeddinggemma)
    
- 📊 [MTEB Leaderboard](https://huggingface.co/spaces/mteb/leaderboard)
    
- 📄 [T5Gemma (Zhang et al. 2025)](https://arxiv.org/abs/2504.06225)
    
- 📄 [EmbedDistill / Geometric Distillation (Kim et al. 2023)](https://arxiv.org/abs/2301.12005)
    
- 📄 [MRL — Matryoshka Representation Learning (Kusupati et al. 2022)](https://proceedings.neurips.cc/paper_files/paper/2022/file/c32319f4868da7613d78af9993100e42-Paper-Conference.pdf)
    
- 📄 [GOR — Spread-out regularizer (Zhang et al. 2017)](http://arxiv.org/abs/1708.06320)