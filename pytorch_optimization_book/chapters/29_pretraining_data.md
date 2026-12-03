---
title: "29 - Build a Pretraining Corpus"
tags: [llm, pretraining, data]
---

# 29 - Build a Pretraining Corpus

[Contents](../README.md) | [Previous](./28_decoder_pretraining.md) | [Next](./30_pretraining_compute_budget.md)

Chapter 28 made the next batch from a seed. Real training starts with a **corpus**, a collection of documents selected for the run, but it should still be possible to answer “which examples come next?” Follow a document through selection, conversion to token IDs, and assembly into a batch. Only then tune workers, prefetching, and I/O with [chapter 10](./10_data_pipeline.md): a fast loader can deliver the wrong examples just as efficiently as the right ones.

## From documents to a versioned corpus

A **manifest** is the inventory that identifies the data and the decisions that produced it; a **shard** is one stored piece of the dataset. Keep document IDs through every stage so you can trace a sequence in a shard back to the source it came from. A **held-out** split is a group of documents reserved for evaluation, not training.

| Stage | Decision and evidence to retain |
| --- | --- |
| Source inventory | Record snapshot, provenance, permission for the intended use, attribution or redistribution terms, language, and sensitivity. Quarantine sources until approvals and any required exclusion policies are resolved. |
| Extract and normalize | Decode consistently, remove boilerplate, preserve useful formatting such as code indentation, and record broken or rejected documents. Hash canonical content for exact duplicates; keep source IDs for audit and removal. |
| Filter and deduplicate | Start with inspectable language and quality filters. Cluster near-duplicates across sources; one method is MinHash, a compact estimate of overlap between sets of short text spans (shingles). Sample both kept and rejected items by domain and language. |
| Split and decontaminate | Assign duplicate groups, not individual copies, to train/validation. Lock held-out sets before tuning. Compare against eligible benchmark references for exact and near matches before training and record thresholds and removals. Unknown benchmark exposure is not evidence of no contamination. |
| Tokenize and shard | Freeze tokenizer artifacts, special IDs, shard schema, and packing policy. Save shard hashes, token counts, and split and mixture revisions. Do not silently drop corrupt shards at runtime. |

Make the filtering and approval decisions before sharding: removing a source after tokenization is much easier if you can trace shard offsets back to document IDs. Raw retention and published artifacts can have different permissions; a reproducibility manifest does not have to publish the documents. Deduplication reduces repeated exposure and leakage but can preferentially remove templated or uncommon language data. Measure removals by source and inspect false positives. Do not tune the training corpus using blind final-test results.

**Predict:** You find a recipe on two sites; one copy has an extra footer. If you hold out only that copy, what might a high score tell you? **Check:** The model may already have seen almost the same recipe. Group the copies before splitting. Exact hashes help when content matches byte for byte after normalization, but a footer can defeat that check.

## Choose and freeze a tokenizer

A **tokenizer** maps text to the IDs read by the model. A published one is often the quickest baseline if its license and coverage fit. If training one, algorithms such as byte-pair encoding (BPE), which learns merges of frequent adjacent pieces, or unigram tokenization, which learns a probability for each piece, should see **only eligible training documents**. Balance the intended languages and domains, fix normalization and special-token handling, and record the input manifest. Compare tokens per byte on a fixed sample drawn across domains and languages; check byte or unknown-token fallback, code and whitespace handling, and encode/decode behavior relative to the configured normalization. A larger vocabulary can shorten sequences but increases the cost of the embedding and vocabulary head. Perplexity (defined in [chapter 32](./32_pretraining_stability_and_eval.md#measure-comparable-validation-loss)) across different tokenizers is not a like-for-like comparison: even the units being predicted can differ.

Before a long run, encode sample records including empty text, Unicode, code, and literal text resembling a special token. Verify deterministic token IDs and explicit handling of BOS, EOS, and padding. Do not confuse an EOS marker with an attention boundary.

## Pack without changing the objective by accident

**Packing** means filling one input buffer with tokens from multiple documents so fewer positions are wasted on padding. Consider `[BOS, A, EOS]` and `[BOS, B, EOS]` in one buffer. With a one-position shift, the EOS in the first document is paired with the BOS in the second. Before choosing a policy, predict how many targets you'd score if each document ran on its own.

```text
Targets by document:  BOS → A → EOS  |  BOS → B → EOS
Extra packed pair:            EOS    →  BOS
```

| Policy | What the first token of the second document can see | What to score |
| --- | --- | --- |
| Continuous stream | It may see the previous document; separators mark the transition | State whether to score EOS-to-BOS and other transitions |
| Independent packed documents | It can see only positions in its own document at or before its position | Mask cross-document targets and padding; document whether position IDs reset |

**Check:** You want four targets in the independent case, not five. Use a segment-aware causal attention mask (restrict visibility to the same document segment) or an equivalent variable-length backend. Masking the extra target alone still lets `B` attend to `A`. To test equivalence, compare both the target count and summed loss against separate runs with the same positions. Profile the backend actually selected; a dense mask can defeat the memory savings that justified packing.

## Define the mixture in tokens

If an update contains 100,000 scored tokens and the target mix is 60% prose, 25% code, and 15% math, the long-run targets are 60,000, 25,000, and 15,000 scored tokens per update on average. Sampling 60%, 25%, and 15% of *documents* does not produce that mix when document lengths differ. Report both the planned weights and realized scored-token fractions. With replacement, estimate repeated exposure for small sources. Without replacement, specify what happens when each source runs out; silently assigning the remainder to another source changes the experiment.

For a reproducible pilot, generate an immutable logical order of packed sequence IDs for a fixed recipe, or implement a versioned sampler (the component choosing sequence IDs) with equivalent replay guarantees. With two **data-parallel (DP)** replicas, send slots 0 and 2 of a four-slot batch to replica 0, and 1 and 3 to replica 1. More generally, replica $r$ out of $D$ takes slots $r, r+D, r+2D,\ldots$. Tensor-parallel (TP) and pipeline ranks split the model work for the same sequences; they do **not** consume extra examples. Store the next *committed global batch* or sample position, not the prefetcher's cursor. If you change the number of workers, explicitly map the remaining logical order onto the new layout and verify any changes to global batch and random-number generator (RNG) policy.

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
