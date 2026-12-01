---

## aliases: - Embedding Tips - Retrieval Tips - RAG Tips - embedding-tips-tricks tags: - nlp - embeddings - retrieval - reranking - rag - faiss - fine-tuning created: 2026-06-17

# Embedding & Retrieval — Practical Tips & Tricks

> [!abstract] Scope A field-wide engineering reference spanning dense/sparse/multi-vector retrieval, reranking, indexing, chunking, fine-tuning, evaluation, and model-specific tricks. Covers BGE M3, Qwen3, EmbeddingGemma, jina-reranker-v3, E5, GTE, NV-Embed, Cohere, Voyage, and general RAG best practices.

**Related:** [[Qwen3 Embedding Paper Summary]] · [[BGE M3-Embedding Paper Summary]] · [[EmbeddingGemma Paper Summary]] · [[jina-reranker-v3 Paper Summary]]

---

## Table of Contents

- [[#1. Model Selection]]
    
- [[#2. Query & Document Instruction Prefixes]]
    
- [[#3. Normalization — Never Skip This]]
    
- [[#4. Matryoshka Representation Learning (MRL)]]
    
- [[#5. FAISS Index Selection]]
    
- [[#6. Chunking Strategy]]
    
- [[#7. Hybrid Retrieval]]
    
- [[#8. HyDE — Hypothetical Document Embeddings]]
    
- [[#9. Reranker Best Practices]]
    
- [[#10. BGE M3 — Model-Specific Tips]]
    
- [[#11. Qwen3 Embedding — Model-Specific Tips]]
    
- [[#12. Fine-Tuning Tips]]
    
- [[#13. Evaluation Best Practices]]
    
- [[#14. Common Pitfalls]]
    
- [[#15. Vector Database Selection]]
    
- [[#16. Inference Optimization]]
    

---

## 1. Model Selection

### Size vs. Stage

|   |   |   |
|---|---|---|
|Stage|Recommended Size|Why|
|First-stage dense retrieval (ANN)|0.3B – 0.6B|Millions of docs; latency-bound|
|Reranking top-100|0.6B – 8B|Small candidate set; quality-bound|
|Full precision re-scoring|4B – 8B|Only run on final shortlist|
|Domain fine-tuning target|≤ 1.5B|Training cost scales with params|

> [!warning] Multi-Vector Cost ColBERT-style multi-vector retrieval costs **10–100× more** to serve than single-vector. Only use it when precision at rank 1–3 is critical (legal, medical, support).

### Match Pooling to Model

|                         |                             |                     |
| ----------------------- | --------------------------- | ------------------- |
| Model Family            | Pooling                     | Similarity Metric   |
| BERT / RoBERTa (BGE M3) | CLS                         | Cosine (normalized) |
| Qwen3 Embedding         | Last EOS token              | Cosine              |
| EmbeddingGemma          | Mean                        | Cosine              |
| E5-mistral / GTE-Qwen   | Last EOS token              | Cosine              |
| NV-Embed-v2             | Last EOS + latent attention | Cosine              |
| nomic-embed             | Mean                        | Cosine              |
| jina-reranker-v3        | Special final token         | Dot product         |

> [!danger] Wrong pooling = silent quality regression Using the wrong pooling at inference silently costs **5–15 NDCG points**. Always check the model card.

---

## 2. Query & Document Instruction Prefixes

> [!warning] Most Commonly Missed in Production This is the **single most commonly missed** production issue. Missing or wrong prefixes can cost 3–8 MTEB points silently.

|   |   |   |
|---|---|---|
|Model|Query Prefix|Doc Prefix|
|BGE M3|_(none)_|_(none)_|
|E5-mistral, E5-large|`"query: "`|`"passage: "`|
|Qwen3 Embedding|Task instruction (see below)|_(none)_|
|GTE-Qwen2|Task instruction|_(none)_|
|NV-Embed-v2|`"Instruct: {task}\nQuery: "`|_(none)_|
|nomic-embed-text|`"search_query: "`|`"search_document: "`|
|Cohere Embed v3|`input_type="search_query"`|`input_type="search_document"`|

**Qwen3 instruction pattern:**

```python
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("Qwen/Qwen3-Embedding-8B")

# queries get the instruction prefix via prompt_name
queries = model.encode(texts, prompt_name="query")

# passages get no prefix — encode raw
passages = model.encode(docs)
```

> [!tip] Rule of Thumb Decoder-based models (Qwen, Mistral, LLaMA backbone) almost always need query instructions. Encoder-based (BERT/RoBERTa) usually don't.

---

## 3. Normalization — Never Skip This

Always L2-normalize before cosine similarity:

```python
import numpy as np
emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
# cosine_sim(a, b) ≡ dot(a/‖a‖, b/‖b‖)
```

If using **FAISS `IndexFlatIP`** (inner product index), normalized vectors convert it to exact cosine search. Skipping normalization → scores silently become meaningless.

> [!tip] Quick Sanity Check If any similarity score exceeds 1.0, you forgot to normalize.

---

## 4. Matryoshka Representation Learning (MRL)

> [!info] What is MRL? MRL embeds a hierarchy of representations in the **same** vector — the first $d'$ dimensions of a $D$-dim embedding form a valid $d'$-dim embedding, with only ~1–4% quality loss even at 512d vs 4096d.

```python
# Full dim for high-precision tasks
emb_full = model.encode(texts)[:, :4096]   # Qwen3-8B full

# Compressed for fast ANN first-stage retrieval
emb_fast = model.encode(texts)[:, :512]    # ~3× faster ANN
```

**Recommended 2-stage MRL pipeline:**

```
Stage 1: Index at 256d–512d → ANN → top-1000 candidates  [fast]
Stage 2: Re-score top-1000 with full 4096d exact cosine → top-100
Stage 3: Cross-encoder reranker → top-10 → LLM
```

This gives **3–5× speedup** with < 2% recall loss vs full-dim ANN.

**MRL-capable models:**

| Model                  | Available Dims                      |
| ---------------------- | ----------------------------------- |
| Qwen3 Embedding        | Any prefix up to 1024 / 2560 / 4096 |
| EmbeddingGemma         | 768 / 512 / 256 / 128               |
| Cohere Embed v3        | 1024 / 512 / 256 / 128              |
| Voyage 3               | 1024 / 512                          |
| text-embedding-3-large | 3072 / 1536 / 256                   |

---

## 5. FAISS Index Selection

| Use Case                        | Index Type        | Key Parameters            |
| ------------------------------- | ----------------- | ------------------------- |
| < 100K docs, exact recall       | `IndexFlatIP`     | None (brute force)        |
| < 1M docs, fast                 | `IndexHNSWFlat`   | M=32, ef_construction=200 |
| 1M – 100M docs                  | `IndexIVFFlat`    | nlist=√N, nprobe=32–128   |
| > 100M docs, memory-constrained | `IndexIVFPQ`      | nlist, M, nbits           |
| Binary embeddings               | `IndexBinaryFlat` | 32× memory reduction      |

**HNSW tuning:**

| Parameter         | Value | Effect                      |
| ----------------- | ----- | --------------------------- |
| `M`               | 16    | Fast build, lower recall    |
| `M`               | 32    | Balanced (default)          |
| `M`               | 64    | High recall, slow build     |
| `ef_construction` | 200   | Production-safe default     |
| `ef_search`       | 128   | Start here; tune vs latency |

**IVF tuning:**

- `nlist` ≈ $4$–$16 \times \sqrt{N}$ where $N$ = corpus size
    
- `nprobe / nlist` ≈ 0.01–0.10 for 95%+ recall
    
- Train index on representative sample ≥ 10× `nlist` vectors
    

---

## 6. Chunking Strategy

> [!info] Most Impactful Engineering Decision Chunking strategy often has more impact on retrieval quality than model choice. Get this right first.

### Fixed-Size (Baseline)

```python
chunk_size = 512   # tokens
overlap    = 64    # token overlap (~12%)
```

### Semantic Chunking

Split on sentence/paragraph/section boundaries. Better for QA, slower to build. Use `langchain.text_splitter.SpacyTextSplitter` or `semantic-chunker`.

### Hierarchical / Parent-Child

```
Index:     small chunks (128–256 tokens)  →  high-precision matching
Retrieve:  parent chunk (512–1024 tokens) →  rich LLM context window
```

Best for long-form documents, papers, legal text.

### Late Chunking (Jina AI, 2024)

- Encode the **full document** first → per-token embeddings
    
- Pool token embeddings into chunk representations **post-hoc**
    
- Preserves long-range context in each chunk
    
- Works with any model exposing token-level hidden states
    

### Domain Guide

|   |   |
|---|---|
|Domain|Recommended Chunk Size|
|Short Q&A / FAQ|128–256 tokens|
|General web text|256–512 tokens|
|Code (function-level)|512–1024 tokens|
|Legal / medical / papers|Hierarchical + 1024 parent|
|Long docs > 8K tokens|BGE M3 MCLS or Qwen3 32K context|

---

## 7. Hybrid Retrieval

> [!success] Almost Always Better BM25 + dense almost always beats either alone. Sparse lexical matching catches exact keyword/entity matches dense vectors miss.

**Linear combination** (requires calibration):

$$\text{score} = \alpha \cdot s_\text{dense} + \beta \cdot s_\text{sparse} + \gamma \cdot s_\text{colbert}$$

BGE M3 recommended weights:

- MIRACL (multilingual): $\alpha=0.35,\ \beta=0.50,\ \gamma=0.15$
    
- MLDR (long-doc): $\alpha=0.40,\ \beta=0.40,\ \gamma=0.20$
    

**RRF — Rank-Level Fusion** (no calibration needed):

```python
def rrf_merge(rankings: list[list[str]], k: int = 60) -> list[str]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking):
            scores[doc_id] = scores.get(doc_id, 0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)
```

$$\text{RRF}(d) = \sum_{r \in R} \frac{1}{k + \text{rank}_r(d)}, \quad k=60$$

> [!tip] When to Use Which
> 
> - **Linear combination**: when you have labeled data to tune $\alpha, \beta$
>     
> - **RRF**: when you don't — production default, always safe
>     

---

## 8. HyDE — Hypothetical Document Embeddings

For queries that look very different from relevant documents (short question vs long answer):

```python
# 1. Generate a hypothetical answer
hypothetical = llm.generate(f"Write a passage that answers: {query}")

# 2. Embed the hypothetical doc (not the raw query!)
query_emb = embed(hypothetical)

# 3. Search against the real document index
results = index.search(query_emb, top_k=100)
```

> [!info] Tradeoff +1 LLM call per query; typically **+5–15% nDCG** on difficult datasets (TREC-COVID, FIQA, BioASQ).

Works well for: medical Q&A, legal research, technical docs, code retrieval (generate hypothetical function → embed → search).

---

## 9. Reranker Best Practices

### 2-Stage Pipeline (Always)

```
Query
  → Stage 1: Dense/Hybrid ANN → top-100     [fast, high recall]
  → Stage 2: Cross-encoder reranker → top-10 [slow, high precision]
  → LLM / answer synthesis
```

> [!warning] Never rerank > 200 docs Cross-encoder cost is $O(N \times L_\text{doc})$. Cap at top-100 for production.

### Pointwise vs. Listwise


| Type      | Examples                                       | Pros                   | Cons                    |
| --------- | ---------------------------------------------- | ---------------------- | ----------------------- |
| Pointwise | Qwen3 Reranker, jina-reranker-v3, BGE Reranker | Parallelizable, fast   | No cross-doc comparison |
| Listwise  | RankGPT, PRP                                   | Sees all docs together | O(N) LLM calls, slow    |
| Pairwise  | DuoT5                                          | Good calibration       | O(N²) comparisons       |

### Qwen3 Reranker — Disable Thinking

```python
# Suppresses <think>\n\n</think> CoT block at inference
scores = reranker.compute_score(pairs, thinking=False)
# ~40% faster, < 1% quality drop
```

See [[Qwen3 Embedding Paper Summary#Reranking]] for the binary softmax formula:

$$\text{score}(q,d) = \frac{e^{P(\text{yes}|I,q,d)}}{e^{P(\text{yes}|I,q,d)} + e^{P(\text{no}|I,q,d)}} = \sigma(z_\text{yes} - z_\text{no})$$

### Score Calibration

```python
# Min-max normalize before fusing with other signals
scores_norm = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)
```

### When to Skip Reranking

- Sub-10ms end-to-end latency budget
    
- Corpus < 10K documents
    
- Stage 1 Recall@10 already > 97%
    

---

## 10. BGE M3 — Model-Specific Tips

> [!note] See [[BGE M3-Embedding Paper Summary]] for full architecture and training details.

### Installation

```bash
pip install FlagEmbedding
```

### Full Multi-Functional Usage

```python
from FlagEmbedding import BGEM3FlagModel

model = BGEM3FlagModel('BAAI/bge-m3', use_fp16=True)
out = model.encode(
    sentences,
    return_dense=True,       # single CLS vector
    return_sparse=True,      # per-token lexical weights (dict: token → weight)
    return_colbert_vecs=True # token-level multi-vector
)
```

### MCLS for Long Documents

Insert `[CLS]` every 256 tokens, average hidden states → **+3.8 nDCG@10 on MLDR** with no retraining.

```python
# FlagEmbedding handles MCLS internally at max_length=8192
model.encode(long_docs, max_length=8192)
```

### Sparse vs Dense on Long Documents

|   |   |   |
|---|---|---|
|Task|Dense $s_\text{den}$|Sparse $s_\text{lex}$|
|MLDR (long-doc)|52.5|**62.2**|
|MIRACL (multilingual)|**66.7**|59.0|

> [!tip] For docs > 2K tokens, prefer sparse or hybrid. CLS cannot compress 8K tokens reliably.

---

## 11. Qwen3 Embedding — Model-Specific Tips

> [!note] See [[Qwen3 Embedding Paper Summary]] for full training pipeline and loss details.

### sentence-transformers Integration

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("Qwen/Qwen3-Embedding-8B")

query_embs = model.encode(queries, prompt_name="query")   # instruction injected
doc_embs   = model.encode(passages)                       # no prefix for docs

# MRL truncation
query_embs_1k = query_embs[:, :1024]  # ~98% quality retention
```

### False Negative Masking Threshold

$$m_{ij} = 0 \quad \text{if} \quad s(q_i, d_j) > s(q_i, d^+_i) + 0.1 \quad \text{or} \quad d_j = d^+_i$$

### MRL Quality vs Dimension (8B, MTEB English)

|   |   |   |
|---|---|---|
|Dim|Score|Drop|
|4096|70.58|—|
|2048|~70.1|−0.7%|
|1024|~69.4|−1.7%|
|512|~68.0|−3.7%|

> [!tip] Use **1024d** for production. Reserve 4096d for final reranking stage only.

---

## 12. Fine-Tuning Tips

### Hard Negative Mining

| Negative Type             | Quality   | Cost   | Notes                                |
| ------------------------- | --------- | ------ | ------------------------------------ |
| Random in-batch           | Low       | Free   | Often too easy                       |
| BM25 negatives            | Medium    | Low    | Lexically tricky, semantically wrong |
| Dense retrieval negatives | High      | Medium | Mine with your own model             |
| Cross-encoder filtered    | Very high | High   | Confirmed non-relevant               |

**Recommended pipeline:**

```
1. BM25 mine → top-100 per query
2. Dense re-rank → keep rank 5–50 (exclude 1–4: likely false negatives)
3. Optional: cross-encoder to confirm non-relevance
```

### Hyperparameters

```yaml
learning_rate: 2e-5           # full fine-tune (1e-4 for LoRA)
warmup_ratio: 0.05
batch_size_effective: 1024    # use GradCache if memory-limited
temperature: 0.02             # InfoNCE τ
hard_negatives_per_query: 7
epochs: 3–5
```

### GradCache — Large Effective Batch on Single GPU

```python
from grad_cache import GradCache
# Effective batch of 32K on single GPU via mini-batch embedding + gradient caching
trainer = GradCache(
    models=[query_model, doc_model],
    chunk_sizes=[32, 32],
    loss_fn=contrastive_loss,
)
```

### LoRA Configuration

```python
from peft import LoraConfig, get_peft_model

config = LoraConfig(
    r=16,            # 64 for heavy domain adaptation
    lora_alpha=32,
    target_modules=["q_proj","k_proj","v_proj","o_proj",
                    "gate_proj","up_proj","down_proj"],
    lora_dropout=0.05,
    bias="none",
)
```

---

## 13. Evaluation Best Practices

### Benchmark Reference

| Benchmark    | Tasks   | Focus                              | Metric     |
| ------------ | ------- | ---------------------------------- | ---------- |
| MTEB English | 56      | General retrieval + classification | Avg        |
| MMTEB        | 131     | Multilingual, 250+ languages       | Avg        |
| BEIR         | 15      | Zero-shot generalization           | nDCG@10    |
| MIRACL       | 18 lang | Multilingual retrieval             | nDCG@10    |
| MKQA         | 25 lang | Cross-lingual QA                   | Recall@100 |
| MLDR         | 11 lang | Long-doc retrieval                 | nDCG@10    |
| FollowIR     | 3       | Instruction-following              | p-MRR      |
| CoIR         | 10      | Code retrieval                     | Avg        |

> [!warning] MTEB ≠ Your Domain MTEB English is saturated at the top. Always evaluate on **your domain data** before picking a model.

### Domain Eval Checklist

- Human-labeled eval set (≥ 200 query-doc pairs, graded relevance)
    
- nDCG@10 **and** Recall@100 (complementary signals)
    
- Test with vs. without query instruction prefix
    
- Test at multiple chunk sizes (256, 512, 1024 tokens)
    
- p95 latency under target QPS
    
- Score calibration histogram (should not be bimodal)
    

### Calibration Diagnostic

```python
import matplotlib.pyplot as plt
plt.hist(similarity_scores, bins=50)
# Healthy: roughly uniform / mild bell around 0.3–0.7
# Broken:  bimodal spike near 0 and 1 → wrong prefix or pooling
```

---

## 14. Common Pitfalls

| Pitfall                        | Symptom                     | Fix                            |
| ------------------------------ | --------------------------- | ------------------------------ |
| Wrong query instruction prefix | Low nDCG; BM25 wins         | Add correct prefix             |
| Skipping L2 normalization      | Scores > 1.0                | Normalize before similarity    |
| Wrong pooling                  | Uniformly poor quality      | Match training pooling         |
| No false negative filtering    | Loss plateaus early         | Similarity-threshold masking   |
| Too-small training batch       | Easy negatives; undertrains | GradCache for 1024+ batch      |
| Reranking > 200 docs           | Latency explosion           | Cap at top-100                 |
| Single CLS on long docs        | MLDR recall drops           | BGE M3 MCLS or sparse          |
| Full dim everywhere            | 4× memory/latency waste     | Truncate to 1024d for ANN      |
| No chunk overlap               | Lost context at boundaries  | 10–15% token overlap           |
| HNSW ef_search too low         | Recall < 90%                | ef_search ≥ 128                |
| Near-constant embeddings       | All scores ~1.0             | Check prefix bug / NaN weights |
| Uncalibrated reranker scores   | Score fusion fails          | Min-max normalize first        |

---

## 15. Vector Database Selection

|   |   |   |   |   |
|---|---|---|---|---|
|DB|Sparse|Multi-Vector|Filtering|Notes|
|Qdrant|✅ Native|✅ Named vectors|✅ Rich|Best for BGE M3 3-mode|
|Weaviate|✅ BM25|❌|✅|GraphQL; good for RAG|
|Pinecone|✅ Sparse-dense|❌|✅|Managed; easiest start|
|Milvus|✅|✅|✅|Self-hosted; high throughput|
|pgvector|❌|❌|✅|Postgres-native; zero extra ops|
|ChromaDB|❌|❌|Basic|Dev/prototype only|
|OpenSearch|✅ BM25|❌|✅|Hybrid built-in|

> [!tip] BGE M3 Recommendation **Qdrant** — supports dense + sparse + colbert as named vectors in one collection with payload filtering.

---

## 16. Inference Optimization

### Quantization

```python
# INT8 (~50% memory, ~1% quality drop)
model = AutoModel.from_pretrained(model_id, load_in_8bit=True)

# INT4 (~75% memory, ~3–5% quality drop)
model = AutoModel.from_pretrained(model_id, load_in_4bit=True)
```

### Mixed Precision

```python
# BF16 preferred for Qwen/LLaMA-family
model = model.to(torch.bfloat16)

# FP16 for BGE M3 (~50% memory vs FP32)
model = BGEM3FlagModel('BAAI/bge-m3', use_fp16=True)
```

### Corpus Embedding Cache

```python
# Pre-compute once, reload in seconds for static corpora
doc_embeddings = model.encode(docs, batch_size=256, show_progress_bar=True)
np.save("corpus_embeddings.npy", doc_embeddings)
```

### Dynamic Batching for Throughput

```python
# Group docs by length to minimize padding waste
# 64–256 docs/batch at inference
embeddings = model.encode(docs, batch_size=128, normalize_embeddings=True)
```

---

_Part of the NLP/Embedding Research Library. See also: [[Qwen3 Embedding Paper Summary]] · [[BGE M3-Embedding Paper Summary]] · [[EmbeddingGemma Paper Summary]] · [[jina-reranker-v3 Paper Summary]]_