# 7. Evaluation and data

**Class material:** [Lecture 12: Evaluation](https://cs336.stanford.edu/lectures/?trace=lecture_12), [Lecture 13: Data sources and datasets](https://cs336.stanford.edu/lectures/?trace=lecture_13), and [Lecture 14: Filtering, deduplication, mixing, and synthetic data](https://cs336.stanford.edu/lectures/?trace=lecture_14).

**Recording checkpoints:** [Benchmark contamination around 26:37](https://www.youtube.com/watch?v=JpAxdTWQJxM&t=1597s), [web crawl data around 5:36](https://www.youtube.com/watch?v=-qm0ln33G24&t=336s), and [deduplication at 22:58](https://www.youtube.com/watch?v=5sxHosTLPF8&t=1378s).

## Evaluation is a measurement protocol

Validation loss asks whether the model predicts unseen tokens well. A task benchmark asks whether it produces a correct answer under a particular prompt, generation procedure and scoring rule. Neither measure substitutes for the other. A model can assign better next-token probabilities yet still lose exact-match points because its output format changes. Conversely, a model can improve a benchmark while getting worse on broad held-out text.

Write the protocol before running it: dataset version and split, prompt and examples, decoding settings, stopping rule, answer extraction, and scoring. When comparing two models on the same examples, use paired analysis and inspect disagreements. A single percentage is incomplete without the number and composition of examples. For model-as-judge evaluations, check agreement with humans and test whether position or verbosity changes the judgment independently of correctness.

For sampled answers, distinguish success on one draw from the probability that **at least one** of $k$ draws is correct. If the single-draw success probability is $p$ and independent draws come from the same distribution for the same problem, success within $k$ draws is $1-(1-p)^k$. This formula applies per problem. Applying it to the mean success rate of a heterogeneous problem set does not in general give the mean pass@$k$.

### Turn generations into a reproducible metric

Suppose you generated $n$ completions for one problem and $c$ pass a fixed evaluator. A subset of $k$ distinct generations fails exactly when all $k$ are chosen from the $n-c$ failures. Its success probability is $1-\binom{n-c}{k}/\binom{n}{k}$, with the numerator taken as zero when there aren't enough failures. Compute per problem, then average the estimates to give equal weight to problems. Here is a dependency-free check for the finite-sample calculation:

```python
from math import comb, isclose

def pass_at_k(n, c, k):
    if not 0 <= c <= n or not 1 <= k <= n:
        raise ValueError("require 0 <= c <= n and 1 <= k <= n")
    failures = n - c
    missed = comb(failures, k) if failures >= k else 0
    return 1 - missed / comb(n, k)

assert isclose(pass_at_k(5, 2, 1), 0.4)
assert isclose(pass_at_k(5, 2, 2), 0.7)
assert pass_at_k(5, 2, 4) == 1
assert pass_at_k(5, 0, 2) == 0
```

Different evaluators reveal different capabilities. For multiple choice, scoring the log-likelihood of each fixed continuation measures something different from generating a free-form answer and parsing a letter. Continuation length and tokenization can affect summed log-probabilities; length normalization changes the decision rule and must be fixed in advance. For a generated answer, record unparseable completions separately from parsed incorrect ones. A model change that improves formatting but not conditional accuracy is still a change, but now you know what improved.

For a paired model comparison, suppose both are evaluated on 100 prompts: 65 correct for both, 15 correct only for the new model, 10 correct only for the old model, and 10 wrong for both. The five-point gain comes entirely from the 25 disagreements. Keep pairs together when resampling prompts for uncertainty estimates; treating the two 100-item results as independent discards that structure. If multiple questions come from the same source document, consider resampling the source clusters instead.

### Audit a gain for contamination

Imagine the new model improves from 60% to 70% on 100 benchmark items. A search of the new training corpus flags 20 items for a possible near match. The new model picks up nine net correct answers in the flagged group but just one on the remaining 80. The benchmark result is real under its scoring rule, but the split suggests that transfer to novel problems may be closer to a 1.25-point gain than a ten-point gain. This is diagnostic, not a causal estimate: the flagged subset might be easier, harder, or concentrated in one topic.

Inspect examples in both groups. Distinguish shared boilerplate from restated questions, answer keys, and worked solutions. Record which corpus stage you searched, the threshold, and the kinds of leakage that the detector misses. Confirm the result on an independent set held out by source or time. Searching only the final token shards can make it difficult to explain the origin of a match; preserving source IDs through extraction and filtering makes follow-up possible.

## A data pipeline changes what the model learns

Potential sources include scraped web text, code, books, educational or reference text, multilingual corpora and synthetic examples. Availability does not imply suitability or permission. Keep a source manifest with dates, provenance and applicable use constraints; know what the corpus contains before training on it.

```text
source snapshot -> text extraction -> quality and rights checks
                -> exact and near deduplication
                -> split and contamination checks -> tokenized shards
                -> sampler with recorded domain weights
```

In practice the ordering of filtering and deduplication can change what survives. Track counts and sampled examples at every stage, including what was discarded. Plain-text extraction removes markup, but a boilerplate filter can accidentally delete useful tables, code or low-resource-language text. Estimate false positives as well as how much junk is removed.

For web archives, separate capture from extraction. A capture contains what the crawler fetched, along with metadata; model-ready text depends on your rules for decoding, stripping markup, retaining structure, and discarding failed pages. Audit the same page before and after extraction. For example, a programming tutorial whose code blocks disappear can look like clean natural language while losing its useful content. Sampling only the surviving documents will never show you that kind of loss. Preserve enough provenance to reproduce or exclude a source, without exposing personal data from it.

**Deduplication:** Normalize consistently and use equality for exact copies. Near-duplicate systems can generate candidates using shingles (sets of short token sequences) and MinHash/LSH, then confirm candidates with a similarity threshold. This catches mirrored or lightly edited pages that exact matching misses. Deduplicate or group across split boundaries and test for benchmark overlap separately. Benchmark contamination can include paraphrases and solution pages; a negative exact-match check alone is not proof of cleanliness.

### Understand the near-duplicate threshold

For shingle sets $A$ and $B$, Jaccard similarity is $|A\cap B|/|A\cup B|$. Two ten-shingle documents sharing eight shingles have similarity $8/12$, not $8/10$. For independent idealized MinHash rows, one signature element agrees with probability equal to that similarity. If you use $b$ bands of $r$ rows and mark a pair as a candidate when any entire band matches, the candidate probability at similarity $s$ is approximately $1-(1-s^r)^b$. Increasing bands finds more borderline duplicates and admits more candidates to verify. This is a candidate-generation curve, not the final dedupe rule.

Choosing a representative matters. Near-duplicate similarity isn't transitive: A can match B and B match C while A doesn't match C. Removing an entire connected component except for one representative can therefore discard documents that differ substantially from the winner. Measure the false merge rate on examples from multiple sources and lengths. For a split, grouping the component may nevertheless be preferable to leaking neighbors across train and validation.

**Mixing:** Define weights in a meaningful unit. Suppose domain A has 80M tokens and domain B has 20M, but you sample 50M tokens from each for a 100M-token run. B receives 2.5 effective passes; A gets 0.625. The repeat rate and quality of each source matter, not just the global token count. Compare mix changes on domain slices as well as aggregate loss.

**Synthetic data:** Generation is a way to control the distribution or obtain feedback, not automatically a quality guarantee. Keep the generation and verification recipes, reject invalid outputs, audit mode collapse and duplication, and evaluate on an independently sourced set. Sampling from one generator can import that generator's blind spots.

### Compare data recipes at the same budget

An ablation should keep the tokenizer, train-token budget, model size, and evaluation sets fixed unless the change itself requires one of them to differ. For example, compare a baseline and a quality-filtered run for the same number of tokens. A filtered corpus of half the size may now be sampled twice as often; record repeats and, if possible, run a control that isolates repetition from filtering. Report held-out loss per domain, not only a weighted average that can hide regressions on small domains.

Save a manifest with extraction and filter versions, tokenizer version, shard boundaries, sampling weights, and exclusions. Track records and tokens at each step: losing 10% of records can lose more or less than 10% of tokens depending on document length. For benchmark contamination, log the version of the check and keep the held-out set frozen. A good audit can explain why a source disappeared and what must be rerun when a rule changes.

**Check:** After aggressive deduplication, validation loss rises. Did deduplication hurt? **Not necessarily.** If the old validation set was near training copies, its score was inflated. Re-evaluate both models on the same clean, frozen split and inspect the slices most affected by deduplication.
