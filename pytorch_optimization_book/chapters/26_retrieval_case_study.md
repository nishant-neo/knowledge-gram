---
title: "26 - An End-to-End Retrieval Optimization Case Study"
tags: [retrieval, case-study, inference, methodology]
---

# 26. An end-to-end retrieval optimization case study

[Contents](../README.md) | [Previous: vLLM](./36_vllm_serving.md) | [Capstones](./27_capstones_and_mastery.md)

## Scope and evidence

Imagine a search system has already found 100 possible matches for a request. Now it needs to score those 100 candidates, not compare every request with every item in the catalog. For this chapter, an **embedding** is a vector of numbers representing a request or an item, and the scoring step compares the vectors for the pairs we were asked to score.

We'll follow one batch from the list of requested pairs to the scores we write out. The first decision isn't which GPU kernel to use. It's which pairs we must score at all. Then we'll estimate the memory, establish a reference, and use the benchmark and profiler habits from [chapters 03](./03_measurement_and_experiments.md) and [04](./04_profiling_and_diagnosis.md) to decide where to look for gains.

It does **not** claim that a particular repository function has been profiled, that a proposed rewrite is applicable without inspection, or that any speedup below was measured. The numbers are explicitly hypothetical. The objective is to practice moving from an application contract to a defensible experiment.

## Start with the result contract

Suppose the application must score a fixed set of request-candidate rows and write results for evaluation. Put three rows on paper before choosing tensor shapes:

| Input row | Request | Candidate |
| --- | --- | --- |
| 0 | north | cedar |
| 1 | north | birch |
| 2 | south | cedar |

**Predict:** If results are keyed only by candidate, can the writer recover both cedar scores? **Check:** No. Cedar occurs on rows 0 and 2, and the requests can give it different scores. Carry the input row ID through batching and back into the final write.

Before optimization, define:

- Which input rows are eligible, and whether repeated candidates are meaningful.
- Whether the result requires every score or only top-k items.
- Which model/checkpoint revision produces each score.
- The normalization, masking, padding, and precision conventions.
- The output schema and how missing/failed model outputs are represented.
- How output rows map back to original request-candidate rows.

An item ID is not generally a unique row identifier. The same item can occur in many requests, and a request can contain repeated candidates. Preserve a stable input row identifier or another proven key rather than joining on an assumed-unique item ID.

For offline evaluation, preserving all candidate scores can be essential. Replacing full scoring with top-k retention changes the dataset if downstream metrics need the discarded scores.

## Decompose the pipeline

Draw a first version:

```mermaid
flowchart LR
    A[Read requests and candidates] --> B[Decode and collate histories]
    B --> C[Move model inputs]
    C --> D[Encode or score with model]
    D --> E[Candidate scoring and normalization]
    E --> F[Move results and join by stable keys]
    F --> G[Write evaluation artifact]
```

Measure startup separately: checkpoint downloads, model construction, initial table loading, compilation, and caches can dominate a short evaluation run.

Then annotate each arrow with volume and each stage with a timing boundary. A "GPU inference" measurement that includes remote checkpoint fetching is not comparable to one with a warm local cache.

### Hypothetical serial baseline

| Region | Time per batch |
| --- | --- |
| Decode/collate | 25 ms |
| Transfers | 15 ms |
| Encoder/model | 35 ms |
| Candidate scoring | 5 ms |
| Merge/write | 20 ms |
| Total under the serial assumption | 100 ms |

A 4x improvement to scoring saves 3.75 ms, giving approximately 1.039x total speedup. Halving model time saves 17.5 ms. Removing repeated transfer of immutable data could be another opportunity.

These are prioritization calculations, not a reason to ignore scoring forever. They assume the stages run serially. If transfers and model work overlap, some time can disappear from the transfer region without making the batch finish sooner. Use a trace to identify the **critical path**, the chain of work and waits that determines the finish time. After one stage improves, remeasure: the critical path and useful next intervention can change.

## Distinguish paired, per-request, and all-pairs scoring

**Cosine similarity** compares the directions of two vectors by taking their dot product after normalizing them. For paired matrices `u` and `v`, both `(R, D)`, a row-wise cosine gives `(R,)`: one score for each of the `R` requested rows, each with `D` features.

For queries `(Q, D)` and a catalog `(C, D)`, all-pairs dot products produce `(Q, C)`. **Predict:** How many entries does all-pairs produce for our two requests and two candidates? **Check:** Four, including `south`–`birch`, which nobody asked to score. It is a different computation and can be much larger. It is a matrix multiplication with reduction dimension `K = D`, which is often short in this workload, so [chapter 18](./18_triton_matmul_and_tuning.md) and [Lab 3](../labs/03_triton_matmul_and_benchmarking.md) apply rather than a row-reduction kernel.

For variable per-request candidate sets, a flattened representation can contain one row per actual request-candidate pair, plus offsets or request IDs. This avoids computing irrelevant cross-request pairs, but requires careful mapping and batching. It is the same packed-rows-plus-cumulative-offsets layout that variable-length attention kernels use ([chapter 22](./22_triton_fused_attention.md#variants-and-their-index-changes)), with the same obligation to prove that no row is read across a boundary.

Never "optimize" one problem by silently replacing it with another.

## A complete bounded-intermediate scoring reference

This standalone CPU example scores paired rows in chunks. It supports same-shaped FP32 matrices on one device, including zero rows; it is inference-only and preserves row order.

The full inputs remain resident. Chunking bounds the temporary scoring work, **not input-table memory or downstream join/write memory**.

With the three rows above and a chunk size of two, score rows 0–1 together and row 2 alone. Both chunks write back to the same offsets as their input slices; the second does not start writing again at 0. If you also need to bound input-table memory, load and encode rows in chunks upstream instead of slicing already-resident embeddings.

```python
import torch
import torch.nn.functional as F


@torch.inference_mode()
def chunked_cosine(
    users: torch.Tensor,
    items: torch.Tensor,
    chunk_size: int = 512,
) -> torch.Tensor:
    if users.ndim != 2 or items.shape != users.shape:
        raise ValueError("Expected same-shaped 2D matrices.")
    if users.device != items.device:
        raise ValueError("Inputs must share a device.")
    if users.dtype != torch.float32 or items.dtype != torch.float32:
        raise TypeError("This reference accepts float32 only.")
    if users.requires_grad or items.requires_grad:
        raise ValueError("This reference is inference-only.")
    if chunk_size < 1 or users.shape[1] < 1:
        raise ValueError("Require positive chunk size and feature width.")
    rows = users.shape[0]
    scores = torch.empty(rows, dtype=users.dtype, device=users.device)
    for start in range(0, rows, chunk_size):
        end = min(start + chunk_size, rows)
        scores[start:end] = F.cosine_similarity(
            users[start:end], items[start:end], dim=1, eps=1e-8
        )
    return scores


torch.manual_seed(19)
for rows in (0, 1, 17, 1003):
    users = torch.randn(rows, 33)
    items = torch.randn_like(users)
    if rows > 0:
        users[0] = 0
    expected = F.cosine_similarity(users, items, dim=1, eps=1e-8)
    for chunk_size in (1, 16, 512):
        actual = chunked_cosine(users, items, chunk_size)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
```

This is a correctness reference and a memory-control mechanism, not a claim that small chunks are faster. Tiny chunks increase Python/dispatch overhead. Sweep a useful range under the actual memory and latency constraints.

## Cache only what is invariant

An **invariant** is something that stays the same across the calls you want to share. For north and south, you might compute cedar's embedding once but still score it twice. That reuse works if cedar's embedding depends only on the candidate and a fixed model revision. It is unsafe if it depends on request context, changing weights, stochastic preprocessing, or mutable item features that are not included in the cache key.

A robust cache key may include model revision, feature/schema revision, normalization convention, dtype, and item identity. Cache invalidation is part of correctness.

For cosine scoring, separately normalizing both vectors with the same epsilon convention allows a dot-product formulation in real arithmetic:

$$
\cos_\epsilon(u,v)=
\left(\frac{u}{\max(\|u\|,\epsilon)}\right)
\cdot
\left(\frac{v}{\max(\|v\|,\epsilon)}\right).
$$

Floating-point operation order and stored precision can change results. Validate zero and tiny-norm vectors, score error, and ranking quality. Do not normalize the product of the norms with epsilon and assume it is the same definition.

The framework's [native cosine implementation](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/Distance.cpp) normalizes vectors before forming their dot product. Directly forming a large dot product and norm product can overflow even when the real-valued ratio is well behaved. A fused three-reduction implementation therefore needs a bounded value-domain contract or a more stable formulation, not just algebraic equivalence.

Request/history embeddings are not automatically cacheable by user ID alone: the history, timestamp, action features, and model revision can matter.

If the scorer is a decoder that reads a request's history followed by one candidate, every candidate of that request shares the history as a prefix. Reusing the history's key/value cache across those candidates is prefix caching, and [chapter 25](./25_llm_serving_systems.md#prefix-caching) states when it is valid: identical token ids, identical positions, and identical K/V producers (weights, adapters, KV dtype). Left-padding or reordering that shifts the history's positions silently breaks reuse.

## Account for catalog and score memory

Ten million embeddings of width 256 in FP16 contain 5.12 billion logical bytes, approximately 4.77 GiB, before IDs, indexing structures, alignment, allocator overhead, and workspaces.

Storing the catalog as INT8 with one FP32 scale per item needs about 2.42 GiB. Scoring a query against it is then the weight-only INT8 matmul of [chapter 21](./21_triton_advanced_patterns.md#low-precision-fp8-and-int8-inside-kernels), with items as output channels. Its worst-case quantization error per score is `max_d |c_d| / 254 * ||q||_1` for item `c` and query `q`, so two items whose score gap exceeds the sum of their bounds (plus accumulation rounding) cannot swap, the per-item form of [appendix A's ranking-stability bound](../appendices/a_glossary_and_math.md#a-ranking-stability-bound). The bound is pessimistic; still evaluate retrieval metrics.

Materializing scores for 1,000 queries against that catalog requires 10 billion scores. At FP32 that is 40 billion bytes, approximately 37.25 GiB, just for the score matrix.

Chunked catalog scoring can reduce peak score memory. If only top-k is required, merge each chunk's top-k into the running top-k. If all scores are required, stream them to a defined output representation instead of pretending top-k is equivalent.

Top-k ties and nearly equal scores deserve a policy. Small numerical changes can alter ranking when score margins are tiny. Report relevant retrieval metrics and boundary-item agreement, not only mean score error.

## A disciplined optimization ladder

Work on one rung at a time. If removing duplicate embedding work changes a row count, fix that before timing the next rung. If scoring still accounts for just 5 ms in a 100 ms serial path after a fresh profile, a faster kernel needs a stronger justification than if scoring grew into the dominant stage.

1. **Fix redundant work:** Repeated checkpoint loading, duplicate preprocessing, unnecessary all-pairs comparisons.
2. **Batch useful work:** Group compatible histories/candidate lengths, preserving masks and offsets.
3. **Improve placement:** Keep reusable immutable tables resident when memory allows; avoid repeated conversions and copies.
4. **Use a sound inference path:** Appropriate evaluation/gradient modes, dtypes, supported attention/library kernels. Prefer [SDPA or FlexAttention](./22_triton_fused_attention.md#prefer-sdpa-and-flexattention-before-a-custom-kernel) to a custom attention kernel for the history encoder.
5. **Compile a stable region:** Compare cold, warm, and new-shape behavior; avoid compiling file I/O and joins.
6. **Consider a fused reduction:** Only after profiling reveals that the scoring region is significant and existing paths leave a gap. Read the Triton code Inductor already generates for the region and profile that kernel against its byte model ([chapter 19](./19_triton_debugging_and_profiling.md#reading-inductor-generated-triton)) before writing your own. With few rows and very wide embeddings, split the reduction dimension deterministically ([Lab 2, exercise 4](../labs/02_triton_reductions_and_layernorm.md#exercise-4-deterministic-split-row-reduction-for-very-wide-rows); [split-K](./21_triton_advanced_patterns.md#split-k-matmul) for matmuls).
7. **Revalidate the artifact:** Row counts, keys, ordering, schema, finite-value policy, model revision, scores, and downstream metrics.

For teacher-forced candidate sequence scoring, sequence masks, target alignment, log-probability accumulation, and any length normalization are part of the mathematical contract. Padding/bucketing must not change which tokens contribute.

## Exercises

1. Why is caching an embedding by item ID alone potentially incorrect?
2. Is an output score error below `1e-4` enough to guarantee identical top-k?
3. The 5 ms scoring region becomes free in the hypothetical baseline. What is the greatest overall speedup?
4. What evidence should you collect before replacing paired cosine with a Triton kernel?
5. A catalog is stored as INT8 with one scale per item. A query has `||q||_1 = 20`, and two items each have largest absolute component 0.5. Ignoring accumulation rounding, what score gap guarantees that quantization cannot swap them?

### Solutions

1. The value can also depend on model revision, features, preprocessing, normalization, or request context.
2. No. If score gaps near the cutoff are smaller than the perturbation, ordering can change. Test the task-level ranking contract.
3. `100/95`, approximately 1.053x, under the stated serial/no-other-change assumptions.
4. A representative trace showing significant critical-path cost, shape/layout distributions, a precise numerical contract, a strong compiled/library baseline, and an experiment budget including kernel maintenance.
5. Each score's bound is `0.5 / 254 * 20 ≈ 0.0394`, so a gap above about `0.0787` guarantees the order. Smaller gaps may still keep their order; the bound only says which pairs need an empirical check.

## Summary

End-to-end retrieval optimization is primarily a problem of semantics, data movement, batching, caching, and measured priorities. A custom reduction is one possible final tool, not the starting assumption.

## Official reading

- [Cosine similarity definition](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.cosine_similarity.html)
- [Normalization API](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.normalize.html)
- [PyTorch profiler recipe](https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html)
- [Top-k API and tie caveat](https://docs.pytorch.org/docs/stable/generated/torch.topk.html)
