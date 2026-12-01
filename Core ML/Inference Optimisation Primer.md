---
title: Inference Optimization Primer for Harrier Bi-Encoders
aliases:
  - Harrier inference optimization
  - Bi-encoder serving optimization
tags:
  - machine-learning
  - inference
  - retrieval
  - harrier
  - performance
status: living-document
updated: 2026-08-27
---
---
title: Model Inference Optimization Primer
aliases:
  - ML inference optimization
  - Model serving optimization
  - Harrier and teacher inference optimization
tags:
  - machine-learning
  - inference
  - performance
  - optimization
  - serving
status: living-document
updated: 2026-08-27
---

# Model Inference Optimization Primer

> [!abstract]
> This primer explains the optimization surface for large-scale model inference across embedding models, classifiers, cross-encoders, autoregressive language models, vision models, and multimodal systems. It covers measurement, batching, padding, precision, kernels, compilation, ONNX, TensorRT, quantization, distributed execution, serving, and quality validation. Repository-specific sections apply the general principles to the Harrier bi-encoder and DeBERTa/CORN cross-encoder teacher.

## Related notes

- [[../README|Student bi-encoder README]]
- [[student_biencoder_design|Student bi-encoder design]]
- [[losses_math|Losses and training math]]
- [[../../baselinemodel/docs/teacher_model_design|Cross-encoder teacher design]]
- Model config: `studentbiencoderads/config_harrier_600m_uber_slate64_mix_teacher_ce010_ddp_r1.yaml`
- Shared inference implementation: `xl_relevance_bienc_model/infer.py`
- Teacher scoring implementation: `eval/score_qips_teacher.py`
- Large-scale embedding and retrieval: `eval/generate_embeddings_and_retrieve.py`
- Full teacher-scored evaluation: `studentbiencoderads/final_eval.py`

## Start with the workload

"Make inference faster" can refer to different workloads with different optimal designs.

| Workload | Primary objective | Typical batch | Main constraints |
|---|---:|---:|---|
| Offline item-corpus encoding | Items/second and total job cost | Large | GPU utilization, padding, input pipeline, sharding |
| Periodic query backfill | Queries/second and completion time | Medium to large | Data freshness, repeatability, write throughput |
| Online query embedding | p50/p95/p99 latency | Small or dynamically batched | Queue delay, model residency, concurrency |
| Pairwise classification/reranking | Pairs/second or request latency | Medium | Joint sequence length, candidate count, score calibration |
| Autoregressive generation | Time to first token and tokens/second | Request-dependent | KV cache, prompt length, decode concurrency |
| Vision or multimodal inference | Samples/second and latency | Medium | Image resolution, preprocessing, modality balance |
| Exact retrieval evaluation | End-to-end elapsed time | Large | Corpus encoding, matrix multiplication, teacher scoring |
| Production ANN retrieval | Recall/latency/cost | Usually one query per request | Index design, network hops, filtering, tail latency |

The architecture determines what can be cached. A bi-encoder can precompute item embeddings; a cross-encoder must run on each input pair; an autoregressive model can reuse a per-request KV cache but cannot generally cache arbitrary future tokens; a vision-language model may cache one modality when it remains stable.

> [!important]
> Optimize the slowest end-to-end stage, not the most visible Python function. A 30% faster encoder changes little if GCS reads, tokenization, embedding writes, teacher scoring, or brute-force retrieval dominate the job.

## Identify the model archetype

| Archetype | Examples | Reusable state | Characteristic bottleneck |
|---|---|---|---|
| Embedding/bi-encoder | Harrier, sentence transformers | Corpus embeddings | Encoder forward plus vector search |
| Classifier/cross-encoder | DeBERTa/CORN teacher, rerankers | Usually model weights only | Joint pair encoding for every candidate |
| Encoder-decoder | T5-style generation/translation | Encoder states and decoder KV cache | Encoder pass plus autoregressive decode |
| Decoder-only generator | GPT/Llama/Gemma-style models | Prefix/KV cache | Memory-bound token-by-token decode |
| Vision encoder | ViT and image classifiers | Image embeddings when reusable | Resolution-dependent patch processing |
| Multimodal model | Vision-language retrieval/generation | Stable modality embeddings or caches | Preprocessing plus cross-modal fusion |

This classification prevents category errors. ANN tuning cannot speed up a cross-encoder forward pass. KV-cache quantization does not help an embedding model that performs a single full-sequence pass. Flash Attention may improve model compute but not slow image decoding or parquet I/O.

## Define the performance contract

Record these requirements before changing the runtime:

1. **Quality:** acceptable change in retrieval metrics and teacher metrics.
2. **Latency:** p50, p95, and p99 target for online inference.
3. **Throughput:** sustained queries/items per second at a stated concurrency.
4. **Cost:** GPU-seconds per million encoded texts or dollars per million requests.
5. **Memory:** maximum GPU and host memory.
6. **Compatibility:** target GPU families, CUDA version, and deployment runtime.
7. **Reproducibility:** whether bitwise identity or metric-level parity is required.
8. **Arrival pattern:** offline bulk, steady online traffic, or bursty requests.
9. **Output contract:** embeddings, class probabilities, ordinal scores, or generated tokens.

Useful efficiency measures are:

$$
\text{throughput} = \frac{N_{\text{texts}}}{t_{\text{wall}}}
$$

$$
\text{cost per million} = \frac{10^6 \cdot t_{\text{wall}} \cdot C_{\text{GPU/sec}}}{N_{\text{texts}}}
$$

$$
\text{padding efficiency} = \frac{\sum_i L_i}{B \cdot \max_i L_i}
$$

where $L_i$ is the token length for example $i$ and $B$ is batch size. Low padding efficiency means the GPU is processing many pad tokens.

For autoregressive models, also report:

$$
	ext{TTFT} = t_{\text{first token}} - t_{\text{request arrival}}
$$

$$
	ext{inter-token latency} = \frac{t_{\text{last token}} - t_{\text{first token}}}{N_{\text{generated}} - 1}
$$

## Establish a trustworthy baseline

Do not compare an optimized full-catalogue run with an unoptimized smoke test. Use the same:

- checkpoint and tokenizer files;
- query and item text construction;
- query and item prefixes;
- truncation and `max_seq_len`;
- pooling and L2 normalization;
- input row set and ordering;
- warmup policy;
- hardware and power mode;
- retrieval index and search parameters.

For non-retrieval models, replace the final item with the relevant decoder, postprocessor, threshold, calibration, beam-search, or sampling settings.

Measure stages independently:

| Stage | Measure |
|---|---|
| Read and preprocessing | rows/sec, bytes/sec, CPU utilization |
| Tokenization | texts/sec, tokens/sec, queue wait |
| Host-to-device copy | copy time, pinned-memory use |
| Model forward | batches/sec, tokens/sec, GPU utilization |
| Pooling and normalization | kernel time, output transfer time |
| Embedding serialization | rows/sec and output bytes |
| Index build/update | vectors/sec, build duration, peak RAM |
| Search | QPS, p50/p95/p99, recall@K |
| Autoregressive decode | TTFT, inter-token latency, output tokens/sec |
| Postprocessing | outputs/sec, CPU/GPU transfer time |

### Warmup and synchronization

GPU operations are asynchronous. Timings must synchronize around the measured region:

```python
torch.cuda.synchronize()
start = time.perf_counter()
embeddings = encoder.encode_items(texts)
torch.cuda.synchronize()
elapsed = time.perf_counter() - start
```

Run several warmup batches before recording results. Compilation, allocator setup, kernel loading, and cache population make the first batch atypical.

### Minimum benchmark matrix

Benchmark representative sequence-length buckets and batch sizes:

| Sequence cap | Suggested batches |
|---:|---|
| 32 | 64, 128, 256, 512, 1024 |
| 64 | 64, 128, 256, 512 |
| 128 | 32, 64, 128, 256 |
| 256 | 16, 32, 64, 128 |

Stop increasing batch size when throughput plateaus, latency violates the target, or memory headroom becomes unsafe. Maximum batch size is not necessarily the fastest batch size.

## Preserve the semantic contract

Every model has preprocessing, execution, and postprocessing semantics that must remain stable during a performance comparison. Common examples include tokenizer or image processor revision, normalization, padding, truncation, attention masks, special tokens, output activation, thresholds, decoding parameters, and calibration.

### Case study: Harrier bi-encoder

For this Harrier checkpoint, inference semantics include:

- `max_seq_len: 256`;
- `pooling_mode: last`;
- right padding for correct last-token pooling;
- the exact query instruction prefix;
- an empty item prefix;
- L2-normalized embeddings;
- dot product as cosine similarity.

For normalized query embedding $q$ and item embedding $d$:

$$
s(q,d) = q^\top d = \cos(q,d)
$$

An optimization that changes prefixes, padding direction, truncation, pooling, or normalization is not merely a faster runtime. It changes the retrieval model.

> [!warning]
> With last-token pooling, left padding plus an implementation that computes the last position as `attention_mask.sum() - 1` can select a pad-region position. Right padding is part of correctness in the current inferencer.

### Case study: DeBERTa/CORN teacher

The repository teacher is a cross-encoder. Its inference contract includes:

- joint tokenizer input `(query, item_text)` rather than independent embeddings;
- `max_seq_len: 256` for the production CORN configuration;
- the checkpoint's sequence-classification head plus optional CORN/CORAL parameters;
- cumulative ordinal marginal probabilities for CORN;
- ordinal weights `[0.0, 0.25, 0.25, 0.5]` for the default scalar teacher score;
- restoration of original pair order after length sorting.

For direct CORN gate logits $z_k$:

$$
P(y \ge k) = \prod_{j=1}^{k}\sigma(z_j)
$$

and the scalar teacher score is:

$$
s_{\text{teacher}} = \sum_k w_k P(y \ge k)
$$

Changing pair construction, head reconstruction, cumulative probability logic, or ordinal weights changes the teacher definition even if the backbone output is numerically close.

## High-return optimizations before model conversion

### Inference mode

Use both:

```python
model.eval()
with torch.inference_mode():
    outputs = model(**inputs)
```

`torch.inference_mode()` removes more autograd bookkeeping than `torch.no_grad()`. The current inferencer uses `torch.no_grad()`; moving to `inference_mode()` is a small, generally safe optimization after parity testing.

### Batch sizing

Larger batches amortize launch overhead and improve tensor-core occupancy. They also increase:

- queueing latency;
- peak activation memory;
- padding waste if lengths are mixed;
- impact of a single outlier sequence.

Tune batches per input class. Examples include items versus queries, short versus long pairs, prompt prefill versus token decode, and low versus high image resolution. Offline jobs are usually throughput-oriented; online traffic is latency- and queue-oriented.

### Length and shape bucketing

Self-attention compute grows approximately quadratically with sequence length:

$$
\text{attention work} \propto B \cdot L^2 \cdot H
$$

Grouping similar-length texts prevents one long record from forcing every record in a batch to use its padded length. The shared inferencer now length-buckets each input call and restores original output order.

Character count is a cheap proxy for token count. Token-count bucketing is more accurate but requires pre-tokenization or a fast length-only pass. For very large jobs, use coarse token buckets such as `<=32`, `<=64`, `<=128`, and `<=256` rather than globally sorting millions of records in memory.

The same principle applies beyond text: bucket images by resolution/aspect ratio, audio by duration, and multimodal requests by the shape of each modality. Compilers and TensorRT also benefit from a bounded set of shapes.

### Reduce input size only with evidence

If most product text fits within 128 tokens, lowering the item cap from 256 can substantially improve throughput. However, truncation changes the input and can remove brand, variant, compatibility, or long-tail attribute information.

Evaluate candidate caps by:

1. measuring the token-length distribution;
2. measuring the fraction truncated at each cap;
3. regenerating both query and item embeddings;
4. comparing retrieval and teacher metrics.

Never mix index embeddings produced with one preprocessing contract and query embeddings produced with another unless that asymmetry was explicitly validated.

For other model classes, analogous changes include reducing image resolution, audio duration, number of video frames, prompt length, retrieved context, reranking depth, beam width, or maximum generated tokens. Each can be a quality change.

### Input pipeline and preprocessing

GPU starvation often looks like a slow model. Improve the pipeline by:

- reading parquet in large contiguous batches;
- projecting only needed columns;
- avoiding Python row iteration;
- parallelizing tokenizer work;
- prefetching the next tokenized batch;
- using pinned host memory for CUDA copies;
- using non-blocking transfers where ownership is safe;
- overlapping CPU tokenization, H2D copy, and GPU forward passes;
- avoiding repeated text formatting and tokenizer initialization.

Pre-tokenizing a stable item corpus can be worthwhile, but creates a cache contract keyed by tokenizer revision, prefixes, truncation rules, and max length.

For vision/audio workloads, decode, resize, resample, and augmentation removal can dominate. Use optimized native libraries, batched transforms, prefetching, pinned memory, and a cache keyed by processor configuration.

### Keep outputs small

The serving graph should return only final pooled embeddings, not all token hidden states. For batch $B$, sequence length $L$, and hidden size $H$, returning every hidden state transfers $B \cdot L \cdot H$ values instead of $B \cdot H$.

Fuse or keep on-device:

1. last-token selection;
2. optional output cast;
3. L2 normalization.

Transfer only the final embeddings to CPU when serialization or a CPU index requires it.

For classifiers, return only required logits/probabilities. For generation, stream tokens or compact token IDs rather than hidden states and attention maps. For vision, avoid transferring full feature pyramids when only final detections or embeddings are consumed.

## Numerical precision

Precision affects speed, memory, and retrieval stability.

| Precision | Best fit | Benefits | Risks |
|---|---|---|---|
| FP32 | Compatibility baseline, older GPUs | Stable, simplest comparison | Highest memory and bandwidth cost |
| FP16 | GPUs with strong FP16 support | Fast, widely supported | Narrow exponent range; Harrier may overflow on V100/T4 |
| BF16 | A100/H100 and newer | FP32-like exponent range, tensor-core speed | Small numerical differences; hardware dependent |
| TF32 | FP32 matrix multiplications on Ampere+ | Faster FP32 matmul | Applies selectively; not equivalent to BF16 |
| FP8 | H100-class optimized deployment | High throughput and low bandwidth | Calibration/runtime complexity and greater parity risk |
| INT8 | Quantized deployment | Lower weight bandwidth and memory | Calibration and operator support; ranking may move |
| INT4 | Aggressive compression | Large memory reduction | Highest quality and compatibility risk |

### Case study: repository Harrier precision

The shared inferencer selects:

- BF16 on CUDA devices with compute capability 8.0 or newer;
- FP32 on older CUDA devices and CPU.

This deliberately avoids FP16 for Harrier on V100/T4 because large attention logits or gated activations can overflow and produce degenerate embeddings.

The training config's `model.torch_dtype: float32` does not force production inference to FP32. Training AMP precision and inference loading precision are separate decisions.

### Quality checks for lower precision

Use task-appropriate output parity. Classifiers need logit/probability and label parity; regressors need absolute/relative error; generators need output-quality and decoding-behavior checks; embedding models need vector and neighbor parity.

For an embedding model, a useful first check is:

For baseline embedding $e_i$ and candidate embedding $\hat e_i$, measure:

$$
\text{embedding cosine parity} = \frac{1}{N}\sum_i \frac{e_i^\top \hat e_i}{\lVert e_i \rVert_2\lVert \hat e_i \rVert_2}
$$

Also measure top-$K$ overlap:

$$
\text{overlap@K} = \frac{|R_K \cap \hat R_K|}{K}
$$

Embedding cosine parity alone is insufficient. Small vector movement can reorder tightly scored neighbors.

## Attention implementations

### Eager attention

- Broad compatibility.
- Useful as a correctness baseline.
- Materializes more intermediate work and typically has lower throughput.

### PyTorch SDPA

`scaled_dot_product_attention` dispatches to an available optimized backend. Depending on shape, dtype, mask, and hardware, it can use Flash Attention, memory-efficient attention, or a math fallback.

Advantages:

- built into modern PyTorch;
- no separate `flash-attn` package requirement;
- usually faster and more memory efficient than eager;
- a practical default for this repository.

### Flash Attention 2

Explicit `flash_attention_2` can provide strong speedups at useful sequence lengths and larger batches, but requires compatible CUDA, package builds, dtypes, architecture support, and masks. Installation and first-run compilation add operational complexity.

### Choosing an attention backend

| Situation | Starting choice |
|---|---|
| Reproducibility against old runs | `eager` |
| General A100/H100 inference | `sdpa` |
| Stable large deployment with validated package stack | benchmark `flash_attention_2` |
| Unsupported/custom operation | fall back to `sdpa` or `eager` |

Backend changes can produce small floating-point differences. Validate rankings rather than expecting bitwise identity.

For cross-encoders, validate class/ordinal scores and candidate order. For generators, validate logit differences, generated quality, stop behavior, and deterministic decoding under fixed seeds where determinism is supported.

## PyTorch compilation

`torch.compile` can fuse operations and reduce Python/kernel-launch overhead:

```python
model = torch.compile(model, mode="reduce-overhead")
```

Potential modes include `default`, `reduce-overhead`, and `max-autotune`. Actual behavior depends on the installed PyTorch version.

### When it helps

- long-running processes that amortize compilation;
- repeated batch and sequence shapes;
- GPU execution with many fusible pointwise operations;
- fixed sequence-length buckets.

### When it disappoints

- one-shot jobs dominated by compile time;
- highly dynamic shapes that trigger recompilation;
- unsupported model operations or graph breaks;
- CPU tokenization or I/O bottlenecks;
- a forward pass already dominated by highly optimized attention/GEMM kernels.

Use a small number of padded shape buckets to limit compilation variants. Track compile duration separately from steady-state throughput.

## ONNX export

ONNX is a portable graph format. **Exporting does not itself accelerate inference.** Speed comes from the target runtime and its graph/operator optimizations.

### What to export

Prefer a wrapper whose output is the smallest final tensor needed by the caller. For an embedding model:

```text
input_ids + attention_mask
    -> transformer
    -> last-token pooling
    -> L2 normalization
    -> embedding [batch, hidden]
```

Do not export all token hidden states unless another consumer requires them.

For a classifier or CORN teacher, export final logits or the complete calibrated score computation. Exporting only the backbone while reimplementing ordinal postprocessing elsewhere creates another semantic contract to version and test. Autoregressive models require a cache-aware graph with past/present key-value tensors and are usually better served by a generation-oriented runtime than by a naive one-shot ONNX export.

### Dynamic and static shapes

Fully dynamic axes simplify integration:

- dynamic batch;
- dynamic sequence length.

However, constrained shape profiles often optimize better. Text encoders could cover sequence buckets `32`, `64`, `128`, and `256`; image models could cover supported resolutions; generation engines need prompt, decode, and KV-cache profiles.

### ONNX Runtime execution providers

| Provider | Use case |
|---|---|
| CPUExecutionProvider | CPU baseline and portability |
| CUDAExecutionProvider | General NVIDIA GPU inference |
| TensorRTExecutionProvider | TensorRT-backed optimization through ORT |

### Expected benefits

- graph-level constant folding and fusion;
- lower Python overhead;
- mature deployment APIs;
- optional I/O binding to avoid unnecessary host copies;
- access to TensorRT integration.

### Export risks

- unsupported or custom Transformers operators;
- differences in attention-mask handling;
- opset incompatibility;
- dynamic-shape performance cliffs;
- changed numerical behavior;
- large external-data files for model weights.

Validate ONNX output first in FP32 on a small deterministic fixture, then test BF16/FP16 or quantization.

## TensorRT

TensorRT converts a supported graph into a hardware-specific inference engine. It can select optimized kernels, fuse operations, and tune tactics for declared shapes.

### Why it may outperform generic runtimes

- aggressive graph fusion;
- tensor-core kernel selection;
- shape-profile-specific tactics;
- reduced launch and memory overhead;
- FP16, BF16, FP8, and INT8 deployment paths where supported.

### Costs

- engine builds can be slow;
- engines are tied to hardware/runtime compatibility constraints;
- dynamic shapes require optimization profiles;
- unsupported operators can cause fallback or conversion failure;
- debugging and deployment are more complex than PyTorch.

TensorRT is most attractive when the workload is stable, high-volume, and valuable enough to justify an engine lifecycle. It is less attractive during rapid model iteration.

## Autoregressive generation optimization

Generation has two distinct phases:

1. **Prefill:** processes all prompt tokens, is highly parallel, and resembles encoder compute.
2. **Decode:** produces one token per sequence per step and is often limited by repeatedly reading model weights and KV cache.

Key techniques include:

- paged KV-cache management to reduce fragmentation;
- continuous batching that admits and retires requests between decode steps;
- prefix caching for repeated system prompts or shared prefixes;
- KV-cache quantization where quality and runtime support permit it;
- speculative decoding with a smaller draft model;
- tensor parallelism when model weights do not fit or latency demands it;
- pipeline parallelism for very large models, accepting pipeline bubbles;
- optimized serving engines such as vLLM, TensorRT-LLM, or equivalent;
- constrained decoding implementations that avoid CPU synchronization;
- limiting prompt/context and output lengths based on product requirements.

Measure prefill tokens/sec and decode tokens/sec separately. A change that improves long-prompt throughput may not improve single-token decode latency.

> [!note]
> KV caches, speculative decoding, and continuous token-level batching do not apply to the current Harrier embedding model or DeBERTa teacher because each performs one full forward pass without autoregressive decoding.

## Vision, audio, and multimodal optimization

Model compute may not be the bottleneck when media decoding and transforms run on CPU. Profile:

- image/video decode and resize;
- audio decode, resampling, and feature extraction;
- transfer of large modality tensors;
- variable image resolution, video frame count, or audio duration;
- cross-modal fusion and generation separately.

Useful techniques include hardware-accelerated decode, batched native transforms, mixed precision, channels-last memory format where kernels benefit, fixed resolution buckets, frame sampling, modality-specific caching, and asynchronous data pipelines. Reducing image resolution or frame count is analogous to reducing text sequence length and requires quality validation.

## Quantization

Quantization can reduce weight memory, memory bandwidth, and sometimes compute time. It is not automatically faster: dequantization, unsupported kernels, and small batches can erase theoretical gains.

### Weight-only quantization

Weights use INT8 or INT4 while activations remain floating point. This primarily reduces model size and weight bandwidth. It may help memory-bound decoding workloads more than compute-heavy encoder batches, so benchmark rather than assuming a gain.

### Dynamic quantization

Activation scales are determined at runtime. It is easier to apply but can add overhead and is commonly more useful on CPU.

### Static post-training quantization

Calibration data determines activation ranges. Use representative query and item text separately because their distributions and prefixes differ.

### Quantization-aware training

The model is trained or fine-tuned while simulating quantization. It can recover quality lost by post-training quantization but requires a new training cycle.

### Task-specific acceptance

Validate quantized candidates using:

- no NaN/Inf or collapsed vectors;
- embedding norm distribution;
- cosine parity;
- score-difference distribution;
- top-$K$ overlap;
- recall/nDCG or task metrics;
- `sum_teacher_score@128`, `@256`, and `@512`;
- slice metrics for short, long, rare, and brand-sensitive queries.

For classifiers and teachers, additionally check label agreement, calibration, per-class recall, ordinal marginal monotonicity, and score/rank correlation. For generators, evaluate perplexity or logit parity where useful, task quality, safety behavior, stop conditions, and output-length distribution.

## Structural model optimization

These approaches alter the model and generally require training or fine-tuning.

### Distillation

Train a smaller student to reproduce the 600M model's embeddings, similarities, rankings, or teacher labels. This is often the strongest path to a major latency reduction because it reduces every layer's work.

Possible objectives:

- embedding MSE or cosine loss;
- pairwise similarity distillation;
- listwise ranking distillation;
- teacher-aware classification/ranking losses;
- hidden-state matching where architectures permit it.

For this repository, the existing 270M Harrier is the natural baseline against which to compare a 600M teacher-distilled student. More generally, distillation can transfer behavior between classifiers, generators, vision models, or multimodal systems when a representative training objective and evaluation set exist.

### Pruning

- unstructured pruning creates sparse weights but needs sparse kernels to become faster;
- structured pruning removes heads, neurons, channels, or layers and is more likely to reduce wall time;
- pruning normally requires recovery fine-tuning and careful quality evaluation.

### Layer dropping and early exit

Reducing transformer depth directly reduces compute. Early-exit systems stop at a variable layer based on confidence, but confidence for embedding quality is hard to calibrate and produces operational complexity.

### Embedding-dimension reduction

Projecting embeddings from $D$ to $d<D$ reduces:

- output transfer and storage;
- index memory;
- dot-product search cost.

It can be learned during training or applied with PCA as an experiment. Renormalize projected embeddings and evaluate retrieval metrics. Dimension reduction does not substantially reduce transformer forward compute unless the backbone itself is changed, but it can greatly improve the retrieval stage.

## Multi-device and distributed inference

When a model fits on one device, prefer independent data-parallel replicas: they avoid communication and scale offline records or online requests. Use model parallelism when weights/activations do not fit, or when one request must span devices to meet latency.

### Data parallel inference

1. Load one model replica per device.
2. Partition offline records or route online requests.
3. Run each shard independently.
4. Write separate output parts or combine request responses.
5. Verify completeness, ordering, and duplicate handling.

This scales close to linearly until storage, tokenization, or orchestration becomes the bottleneck.

### Avoid unnecessary communication

DDP gradient synchronization is irrelevant for inference. Independent worker processes are simpler. Avoid all-gathering outputs unless the next stage truly requires them. Cross-encoder pairs and media samples shard as naturally as embeddings; autoregressive serving additionally needs cache-aware request scheduling.

### Model parallelism

Tensor/pipeline parallelism is appropriate only when the model cannot fit per GPU or single-request latency justifies cross-GPU communication. A 600M encoder should generally fit on one modern inference GPU, so replication is preferable.

### Case study: current repository support

`studentbiencoderads/final_eval.py --num-gpus N` shards queries across worker processes and shares a corpus-embedding cache. For full corpus production encoding, ensure `eval/generate_embeddings_and_retrieve.py` shards item encoding rather than having every worker reproduce the full corpus.

## Caching and reuse

Cache only artifacts whose complete semantic dependencies can be fingerprinted. Depending on the architecture, useful caches include tokenized inputs, media transforms, encoder states, embeddings, repeated prefixes, KV blocks, compiled graphs, TensorRT engines, and ANN indexes.

### Case study: embedding cache keys

Item embeddings should be content-addressed by all inputs that affect them:

- checkpoint weight digest;
- tokenizer revision;
- item text construction version;
- item prefix;
- max sequence length;
- padding/truncation policy;
- pooling mode;
- normalization;
- inference precision when exact reproducibility matters.

The final-eval cache keys checkpoint path and weight mtime. Production caches should prefer stable content digests because paths and mtimes can change without semantic changes, or remain unchanged despite an unsafe overwrite.

Use incremental updates when only part of the catalogue changes. Re-encode changed/new items and delete retired item IDs rather than rebuilding everything.

For the teacher, cache pair scores only when query text, item text, checkpoint, pair tokenization, max length, CORN/CORAL head, and ordinal weights all match. For generators, prefix caches must include model/tokenizer identity and all tokens affecting the prefix state.

## Specialized optimization: embedding storage

FP32 embeddings use:

$$
\text{bytes} = N \cdot D \cdot 4
$$

For $N=100$ million and $D=1024$, raw vectors alone require about 409.6 GB before index overhead. FP16 halves this, while product quantization can reduce it much further.

Storage decisions:

- FP32: safest baseline and widest tooling support;
- FP16/BF16: lower storage and transfer cost; confirm index support;
- scalar quantization: compact with simple reconstruction;
- product quantization: strong compression with recall tradeoffs;
- binary representations: very compact but usually a larger semantic change.

Separate the precision used to **compute** embeddings from the precision used to **store/search** them. A model can compute BF16, normalize in FP32, then store FP16 after parity testing.

## Specialized optimization: vector retrieval

Once embeddings exist, retrieval can dominate latency.

### Exact search

Exact dot product costs approximately $O(ND)$ per query. GPU matrix multiplication is efficient for evaluations and moderate corpora but scales linearly with catalogue size.

Optimize exact search with:

- large matrix-multiplication query batches;
- sharded item matrices;
- FP16/BF16 vectors where quality permits;
- top-$K$ selection without sorting all $N$ scores;
- merging shard-local top-$K$ results rather than gathering all scores.

### Approximate nearest neighbor search

Common index families:

| Index | Strength | Cost/tradeoff |
|---|---|---|
| HNSW | High recall and low latency | Large memory; slower builds |
| IVF-Flat | Controllable candidate probing | Requires trained coarse centroids |
| IVF-PQ | Strong memory reduction | More recall loss and tuning |
| DiskANN-style | Very large indexes with SSD use | More operational complexity |
| GPU Flat | Exact and simple | GPU memory and linear scaling |

Tune ANN using recall against an exact top-$K$ reference. Relevant controls include HNSW `efSearch`, IVF `nprobe`, number of centroids, PQ code size, and reranking depth.

### Two-stage retrieval

A practical system can:

1. retrieve a broad ANN candidate set;
2. recompute exact dot products using higher-precision embeddings;
3. optionally rerank a smaller set with a cross-encoder.

This separates cheap candidate generation from expensive precision.

## Online serving

### Keep the model resident

Load tokenizer, model, kernels, and memory pools once. Loading per request overwhelms any kernel optimization.

### Dynamic batching

Combine requests arriving within a short queue window. Tune:

- maximum batch size;
- maximum queue delay;
- per-length queue buckets;
- deadline-aware flushing.

Dynamic batching raises throughput but can increase tail latency. Measure queue time separately from model time.

Batching policy depends on the archetype. Embedding and classification requests can batch at the request level. Cross-encoder reranking may batch pairs across requests while retaining request boundaries. Generative serving benefits from continuous batching across decode steps. Vision workloads often need resolution buckets.

### Concurrency

Too little concurrency underutilizes the GPU; too much increases queueing and memory pressure. Optimize at the service level using realistic arrival patterns, not only a single synchronous client.

### Tokenization placement

CPU tokenization may bottleneck high-QPS serving. Options include:

- multiple tokenizer worker threads/processes;
- a compiled fast tokenizer;
- request-side tokenization only when clients are trusted and tokenizer versioning is enforceable;
- inference servers that integrate preprocessing.

### Serving runtimes

| Runtime | Good fit |
|---|---|
| Native PyTorch service | Fast iteration and maximum Python flexibility |
| TorchServe/Triton Python backend | Managed serving with moderate customization |
| Triton ONNX Runtime backend | Portable optimized graphs and dynamic batching |
| Triton TensorRT backend | Stable high-volume NVIDIA deployment |

Network serialization and embedding payload size matter. Return only required fields and avoid JSON arrays for large vectors when a binary protocol is available.

## Hardware-aware optimization

### H100

- BF16 is a safe starting point;
- benchmark FP8 only with proper calibration/parity checks;
- SDPA/Flash Attention and TensorRT are strong candidates;
- large batches may expose CPU tokenization or storage as the bottleneck.

### A100

- BF16 and tensor cores are strong defaults;
- SDPA or Flash Attention should be benchmarked;
- sufficient memory often permits high-throughput batches.

### V100/T4

- no native BF16;
- the repository uses FP32 for Harrier correctness;
- FP16 must pass model-specific overflow, finite-output, and quality checks;
- model distillation or ONNX/TensorRT may be more valuable than forcing unsafe precision.

### CPU

- ONNX Runtime, oneDNN, INT8, and thread/NUMA pinning may help;
- avoid thread oversubscription across model workers;
- benchmark end-to-end latency because tokenization and memory bandwidth dominate differently than on GPU.

## Quality and correctness validation

Every optimization candidate should pass all relevant layers.

### Layer 1: structural checks

- output shape is `[N, D]`;
- row order matches input order;
- all values are finite;
- normalized vector norms are close to 1;
- vectors do not collapse to one direction;
- duplicate inputs remain consistent.

Adapt these checks to the output type: valid class dimensions, monotonic ordinal marginals, legal detection boxes, valid token IDs, expected EOS behavior, or finite cache tensors.

### Layer 2: numerical parity

- mean/min embedding cosine similarity;
- maximum absolute difference;
- score correlation on fixed query-item pairs;
- score-difference percentiles;
- eager vs optimized output comparison by sequence-length bucket.

### Layer 3: retrieval parity

- top-$K$ overlap for $K=10, 50, 128, 256, 512$;
- exact recall of candidate ANN results;
- rank correlation;
- query-level regression analysis, not only aggregate averages.

For non-retrieval models, use label agreement, confusion matrices, calibration error, regression error, generation quality, detection mAP/IoU, transcription error, or the primary task metric.

### Layer 4: task quality

- existing retrieval metrics;
- `sum_teacher_score@128`, `@256`, and `@512`;
- `avg_teacher_score@K`;
- relevance slices and long-tail queries;
- business metrics where available.

### Layer 5: operational behavior

- cold-start and warm steady state;
- p50/p95/p99 latency;
- sustained throughput;
- peak memory and OOM recovery;
- multi-hour stability;
- deterministic cache keys and output completeness.

> [!tip]
> Use `eval/verify_student_teacher_sum.py` as an independent end-to-end check. It intentionally does not reuse `final_eval.py` embedding, retrieval, or metric code.

## Common optimization traps

1. **Export equals speed:** ONNX is a format; runtime, graph support, shapes, and kernels determine speed.
2. **Lower precision is always faster:** conversions and unsupported kernels can remove the gain.
3. **Maximum batch is optimal:** padding and latency can make a smaller batch faster or cheaper.
4. **High GPU memory use means high utilization:** allocated memory says little about compute occupancy.
5. **Embedding cosine parity guarantees retrieval parity:** near-tied neighbors can reorder.
6. **Quantization only affects scores slightly:** a small systematic bias can alter many top-$K$ boundaries.
7. **All GPUs should share one model:** independent replicas are usually simpler for a model that fits per GPU.
8. **Model forward is the bottleneck:** tokenizer, storage, and index search frequently dominate.
9. **Dynamic shapes are free:** compilers and TensorRT optimize a bounded set of shapes better.
10. **Training dtype determines inference dtype:** they are separate deployment choices.

## Optimization decision matrix

| Optimization | Expected upside | Quality risk | Engineering cost | Recommended stage |
|---|---:|---:|---:|---|
| `inference_mode()` | Low | Very low | Low | First |
| Batch tuning | Medium-high | Very low | Low | First |
| Length bucketing | Medium-high | Very low | Low-medium | First |
| SDPA | Medium | Low | Low | First |
| BF16 on A100/H100 | High | Low-medium | Low | First |
| Pipeline overlap/prefetch | Medium-high | Very low | Medium | Early |
| Multi-GPU data sharding | Near-linear job speedup | Very low | Medium | Early |
| Embedding caching/incremental updates | Very high for repeated jobs | Low | Medium | Early |
| `torch.compile` | Low-medium | Low | Medium | After baseline |
| ONNX Runtime CUDA | Medium | Low-medium | Medium-high | After PyTorch tuning |
| TensorRT | Medium-high | Low-medium | High | Stable production |
| FP8/INT8 | High potential | Medium-high | High | Quality-gated |
| Smaller distilled model | Very high | Medium | Very high | Strategic |
| ANN/PQ index tuning | Very high retrieval-stage gain | Medium | Medium-high | At catalogue scale |
| Continuous batching/KV management | Very high for generation | Low-medium | Medium-high | Generative serving |
| Media decode/transform acceleration | High for media workloads | Low | Medium | When preprocessing-bound |

## Reusable optimization rollout

### Phase A: establish the native-runtime ceiling

- [ ] Freeze representative benchmark inputs and task labels.
- [ ] Record eager FP32 and eager BF16 baselines where hardware supports BF16.
- [ ] Compare eager and SDPA.
- [ ] Sweep batch sizes independently for distinct input classes.
- [ ] Measure input-shape distribution and padding efficiency.
- [ ] Compare unbucketed and architecture-appropriate shape buckets.
- [ ] Profile tokenization, H2D, model, D2H, and writes separately.
- [ ] Use `torch.inference_mode()` after parity validation.
- [ ] Add prefetch/pinned-memory overlap if the GPU is not saturated.

### Phase B: scale execution and caching

- [ ] Replicate the model one process per GPU.
- [ ] Deterministically shard offline IDs or route online requests without duplication.
- [ ] Write independently verifiable outputs and manifests where applicable.
- [ ] Cache by checkpoint and preprocessing fingerprints.
- [ ] Support incremental updates for reusable artifacts.
- [ ] Verify output row counts, unique IDs, and missing shards.

### Phase C: compile and convert

- [ ] Benchmark `torch.compile` on fixed length buckets.
- [ ] Export an ONNX graph that includes required postprocessing and minimal outputs.
- [ ] Verify ONNX FP32 numerical parity.
- [ ] Benchmark ONNX Runtime CUDA BF16.
- [ ] Build TensorRT profiles for the chosen batch/length buckets.
- [ ] Compare steady-state throughput and end-to-end job time, including engine startup.

### Phase D: compression or model changes

- [ ] Test FP16 only on hardware/model combinations that pass finite-vector checks.
- [ ] Evaluate FP8 on H100 if the runtime has validated transformer support.
- [ ] Evaluate INT8 with representative query and item calibration sets.
- [ ] Test compressed output/storage formats independently of execution precision.
- [ ] Consider output-dimension reduction where downstream cost depends on it.
- [ ] Compare a smaller or distilled model if runtime changes cannot meet the target.

### Phase E: downstream system and serving

- [ ] Optimize the downstream search, postprocessing, or decoder stage.
- [ ] Use dynamic shape-aware batching for online inference.
- [ ] Load-test realistic concurrency and request-length distributions.
- [ ] Establish latency, throughput, quality, and cost regression gates.

## Suggested benchmark result table

Keep one row per complete runtime configuration:

| Variant | Hardware | Runtime | Precision | Kernel/backend | Compile | Batch | Shape bucket | Units/s | p95 ms | Peak GB | Output parity | Task metric | Cost/unit |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | H100 | PyTorch | FP32 | eager | no | 64 | seq=256 | | | | 1.0 | | |
| Candidate | H100 | PyTorch | BF16 | SDPA | no | 128 | seq=256 | | | | | | |
| Candidate | H100 | ORT | BF16 | fused | n/a | 128 | seq=256 | | | | | | |
| Candidate | H100 | TensorRT | BF16 | fused | engine | 128 | seq=256 | | | | | | |

Record software versions and immutable artifact identifiers with each run:

- checkpoint digest;
- CUDA and driver versions;
- GPU model;
- PyTorch/Transformers/ONNX Runtime/TensorRT versions;
- tokenizer digest;
- benchmark input fingerprint;
- runtime flags and environment variables.

## Repository-specific playbooks

### Harrier 600M bi-encoder

For the current Harrier 600M model on H100s, begin with:

1. BF16 model execution;
2. SDPA attention;
3. right-padded length buckets;
4. the largest throughput-efficient batch per bucket;
5. one independent model replica per GPU;
6. overlapped tokenization, transfer, and model execution;
7. cached, incrementally updated item embeddings;
8. an ANN index appropriate to catalogue size.

Only after measuring that stack should ONNX Runtime or TensorRT be adopted. ONNX/TensorRT can help, but they introduce shape, conversion, and deployment complexity. Quantization and structural compression should be treated as model-quality changes and gated using full retrieval and teacher-score evaluation.

The highest-value strategic option, if 600M still misses latency or cost targets, is usually a smaller distilled model rather than increasingly complex runtime engineering around the larger model.

### DeBERTa/CORN cross-encoder teacher

For large offline teacher-scoring jobs, begin with:

1. BF16 autocast on A100/H100 while keeping final ordinal math in FP32;
2. sorting or bucketing by combined query-plus-item token length;
3. sweeping `score_batch` to the throughput-efficient memory limit;
4. inference-only execution with the model resident;
5. independent pair shards across GPUs, with no DDP synchronization;
6. overlapping parquet reads, item-text lookup, tokenization, scoring, and writes;
7. caching scores only under a complete pair/model/scoring fingerprint;
8. validating CORN marginal probabilities, scalar scores, and candidate ranking.

Unlike the bi-encoder, the teacher cannot precompute independent query and item vectors. Each `(query, item)` pair must pass jointly through the cross-encoder. The largest system-level speedups therefore come from reducing the number of pairs, batching pairs efficiently, sharding them, and avoiding duplicate scoring. ONNX Runtime or TensorRT may improve each forward pass, but cannot remove the pairwise $O(QK)$ scoring requirement.

### Other model families

Use the same process but select only architecture-relevant techniques:

- generators: prefill/decode profiling, continuous batching, KV-cache management, prefix caching, speculative decoding, and generation-aware engines;
- vision/audio: accelerated decode and transforms, resolution/duration buckets, modality caching, and hardware-aware layouts;
- classifiers/regressors: dynamic batching, minimal logits/postprocessing outputs, calibration parity, and class/slice metrics;
- multimodal systems: profile and cache each modality independently before optimizing fusion or generation.

The general rule is to establish semantics and bottlenecks first, apply low-risk execution and pipeline changes next, then adopt conversion, quantization, or model changes only when measured results justify their added complexity.