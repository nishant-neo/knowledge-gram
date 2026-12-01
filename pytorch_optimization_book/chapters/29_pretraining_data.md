---
title: "29 - Build a Pretraining Corpus"
tags: [llm, pretraining, data]
---

# 29 - Build a Pretraining Corpus

[Contents](../README.md) | [Previous](./28_decoder_pretraining.md) | [Next](./30_pretraining_compute_budget.md)

A loader that keeps the GPUs busy can still feed the wrong tokens. This chapter defines what gets into the training corpus and what each update sees. Use [chapter 10](./10_data_pipeline.md) for workers, prefetching, and I/O tuning after that contract is stable.

## From documents to a versioned corpus

| Stage | Decision and evidence to retain |
| --- | --- |
| Source inventory | Record snapshot, provenance, permission for the intended use, attribution or redistribution terms, language, and sensitivity. Quarantine sources until approvals and any required exclusion policies are resolved. |
| Extract and normalize | Decode consistently, remove boilerplate, preserve useful formatting such as code indentation, and record broken or rejected documents. Hash canonical content for exact duplicates; keep source IDs for audit and removal. |
| Filter and deduplicate | Start with inspectable language and quality filters. Cluster near-duplicates across source boundaries using a method such as MinHash over normalized shingles; sample both kept and rejected items by domain and language. |
| Split and decontaminate | Assign duplicate groups, not individual copies, to train/validation. Lock held-out sets before tuning. Compare against eligible benchmark references for exact and near matches before training and record thresholds and removals. Unknown benchmark exposure is not evidence of no contamination. |
| Tokenize and shard | Freeze tokenizer artifacts, special IDs, shard schema, and packing policy. Save shard hashes, token counts, and split and mixture revisions. Do not silently drop corrupt shards at runtime. |

Make the filtering and approval decisions before sharding: removing a source after tokenization is much easier if you can trace shard offsets back to document IDs. Raw retention and published artifacts can have different permissions; a reproducibility manifest does not have to publish the documents. Deduplication reduces repeated exposure and leakage but can preferentially remove templated or uncommon language data. Measure removals by source and inspect false positives. Do not tune the training corpus using blind final-test results.

## Choose and freeze a tokenizer

A published tokenizer is often the quickest baseline if its license and coverage fit. If training a BPE or unigram tokenizer, sample **only from eligible training documents**, balance the intended languages and domains, fix normalization and special-token handling, and record its input manifest. Compare candidate tokenizers by tokens per byte on a fixed stratified sample, byte or unknown-token fallback, code and whitespace handling, and encode/decode behavior relative to the configured normalization. A larger vocabulary can shorten sequences but increases the cost of the embedding and vocabulary head. Perplexity across different tokenizers is not a like-for-like comparison.

Before a long run, encode sample records including empty text, Unicode, code, and literal text resembling a special token. Verify deterministic token IDs and explicit handling of BOS, EOS, and padding. Do not confuse an EOS marker with an attention boundary.

## Pack without changing the objective by accident

Consider two documents `[BOS, A, EOS]` and `[BOS, B, EOS]` in one buffer. With a one-position shift, the EOS in the first document is paired with the BOS in the second.

| Policy | What the first token of the second document can see | What to score |
| --- | --- | --- |
| Continuous stream | It may see the previous document; separators mark the transition | State whether to score EOS-to-BOS and other transitions |
| Independent packed documents | It can see only positions in its own document at or before its position | Mask cross-document targets and padding; document whether position IDs reset |

For independent packing, use a segment-aware causal attention mask or an equivalent variable-length backend. Masking cross-document labels alone still allows later tokens to attend across documents. Test equivalence against running each document separately with the same positions and count all valid targets explicitly. Profile the backend actually selected; a dense mask can defeat the memory savings that justified packing.

## Define the mixture in tokens

If an update contains 100,000 scored tokens and the target mix is 60% prose, 25% code, and 15% math, the long-run targets are 60,000, 25,000, and 15,000 scored tokens per update on average. Sampling 60%, 25%, and 15% of *documents* does not produce that mix when document lengths differ. Report both the planned weights and realized scored-token fractions. With replacement, estimate repeated exposure for small sources. Without replacement, specify what happens when each source runs out; silently assigning the remainder to another source changes the experiment.

For a reproducible pilot, generate an immutable logical order of packed sequence IDs for a fixed recipe, or implement a versioned sampler with equivalent replay guarantees. For DP rank $r$ out of $D$, one simple mapping takes slots $r, r+D, r+2D,\ldots$ from a shared global batch. TP and pipeline ranks cooperating on the same sequences do **not** consume separate examples. Store the next *committed global batch* or sample position, not the prefetcher's cursor. If you change world size, explicitly map the remaining logical order onto the new mesh and verify any changes to global batch and RNG policy.

```text
Minimum manifest
  corpus revision, tokenizer hash, normalization/filter/packing revisions
  shard ID, URI, checksum, record count, input positions, scored targets
  split, source/mixture bucket, license reference and provenance record
  manifest revision and deterministic sampler/configuration identity
```

Shard large enough for sequential reads but small enough to validate, retry, and rebalance. Measure actual end-to-end loader stalls, storage bandwidth, and rank skew on the target cluster before changing compression or adding workers.

**Exercise:** If two ranks score 100 and 300 tokens at mean losses 2.0 and 4.0, what is the global mean? **Answer:** $(100 \cdot 2 + 300 \cdot 4)/400 = 3.5$, not 3.0. The same token weighting is required for gradients, not just for dashboard metrics.

## Further reading

- [Deduplicating Training Data Makes Language Models Better](https://arxiv.org/abs/2107.06499)
- [SentencePiece](https://arxiv.org/abs/1808.06226)
- [The FineWeb datasets](https://arxiv.org/abs/2406.17557), an example of documenting corpus ablations and filtering decisions.
