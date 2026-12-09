---
title: "16 - Search: Query Understanding and Relevance"
tags: [interviews, search, query-understanding, spelling-correction, query-rewriting, autocomplete, relevance, human-evaluation, llm-as-judge, e-commerce-search]
---

# 16. Search: query understanding and relevance

[Contents](../README.md) | [Previous: Computational advertising](./15_computational_advertising.md) | [Next: Transformers and LLM internals](./17_transformers_and_llm_internals.md)

> *Users type three words and expect you to read their mind; the job is to read the logs instead.*

## Why this matters at Staff and Principal level

Retrieval and ranking chapters assume a query arrives clean. It never does. Real queries are short (two to three tokens on average in web and e-commerce search), misspelled, ambiguous, multilingual, full of brand names your tokenizer has never seen, and distributed with a brutally long tail: a large share of daily queries in a mature engine are queries that have rarely or never been seen before. Query understanding (QU) is the layer that turns that mess into something retrieval and ranking can act on, and relevance evaluation is the layer that tells you whether any of it worked. Together they decide whether a search product feels intelligent.

Senior candidates usually know the components: a spell checker, a query classifier, synonyms, NDCG. They plateau at integration and judgement. They cannot say when to auto-correct versus suggest, how to keep synonym expansion from destroying precision on the head, how relevance labels should be defined for a marketplace with substitutes, why an engagement-trained ranker drifts away from relevance, or how to trust an LLM judge. Staff candidates own those trade-offs with numbers and failure modes. Principal candidates design the *quality system*: the labeling program and its economics, the metric hierarchy that leadership watches, the multi-year move from hand-built QU pipelines to LLM-based understanding, and the governance that keeps relevance from being traded away for short-term engagement.

A good interviewer uses this chapter to test whether the candidate has lived with real query logs. Those who have will talk about the tail, about brand names, about "iphone case" not meaning "iphone", and about the day an expansion rule shipped "apple" to "fruit". Those who have not will talk about BERT.

## Level calibration

| Dimension | Senior | Staff | Principal |
|---|---|---|---|
| QU mechanisms | Knows spelling, NER, classifiers; implements one | Noisy-channel derivation, precision-guarded rewriting, segment-specific strategies, latency budgets | Chooses the QU architecture for the whole engine; LLM-era redesign with cost model |
| Relevance definition | Uses given labels | Writes guidelines, measures agreement, handles substitutes and complements | Owns relevance policy across products; arbitrates relevance versus engagement versus revenue |
| Evaluation | NDCG offline, CTR online | Metric suite by query segment, interleaving, LLM-judge validation | Builds the measurement program; labeling economics; quality dashboards for leadership |
| Tail handling | Knows tail exists | Head/torso/tail strategies with distinct systems | Investment allocation across segments as a portfolio decision |
| Influence | Ships features | Sets standards for QU launches and rollbacks | Shapes org structure (QU, ranking, evaluation teams) and its interfaces |

## Primer: what you must own

### The query understanding pipeline

```mermaid
flowchart LR
  A[Raw query] --> B[Normalize]
  B --> C[Spell correct]
  C --> D[Segment and tag entities]
  D --> E[Classify intent and category]
  E --> F[Rewrite and expand]
  F --> G[Structured query to retrieval]
  G --> H[Ranking uses QU features]
```

Every stage emits both a transformed query and **features with confidences**. The key architectural principle: downstream stages should be able to *see* upstream confidence, and any hard decision (auto-correct, category filter) must be reversible by the ranker or by fallback. Most QU incidents come from a hard decision made with high confidence on the wrong segment.

Latency: QU typically gets 10-30 ms of a 100-300 ms search budget. Head queries can be served from a precomputed QU cache (the head covers a large share of traffic with relatively few distinct queries), leaving the expensive models for the torso and tail.

### Normalization

Unicode normalization (NFKC), case folding, diacritic handling (locale-aware: removing accents is fine in English, harmful in some languages), whitespace and punctuation, unit normalization ("16 oz", "16oz", "1 lb"), number and size canonicalization, script transliteration, and tokenization consistent with the index. Lemmatization versus stemming: stemming increases recall at precision cost ("universal" and "university" collide under aggressive stemmers). The most common bug in this layer is **inconsistency between query-time and index-time normalization**.

### Spelling correction: the noisy channel

Given observed query $q$, find intended query $c$:

$$
\hat c = \arg\max_c P(c \mid q) = \arg\max_c P(q \mid c)\, P(c)
$$

- **Language model $P(c)$:** from query logs (better than generic text, because it captures what people search for), typically an n-gram or neural LM over queries, smoothed; for e-commerce, also weight by successful sessions so a popular-but-failing misspelling does not become the "correct" form.
- **Error model $P(q \mid c)$:** edit-based with learned substitution costs (Brill and Moore, 2000, generalized edits on substrings, e.g. "ph" to "f"), keyboard adjacency, phonetic similarity; best learned from **reformulation pairs** in logs (a user types $q$, gets poor results, immediately retypes $c$ and clicks).
- **Candidate generation:** all candidates within edit distance 2 via a deletion index (SymSpell-style: precompute deletions of dictionary terms, look up deletions of the query term) or BK-trees; multi-word candidates via beam search over token-level corrections with the LM scoring context ("aple watch" to "apple watch", not "ample watch").
- **Decision policy:** compare $\log P(c \mid q) - \log P(q \mid q)$ against thresholds: high margin and good results for $c$ means auto-correct (with "search instead for $q$"); medium margin means "did you mean"; low margin means leave alone. Also blend: retrieve for both and merge. Protect entities: brand names, model numbers, and new product names look like misspellings to a lexicon built from yesterday's logs ("Pixel" was once rare). Use an entity allowlist fed by the catalog.

Modern systems add a seq2seq or LLM corrector trained on reformulation pairs, but keep the noisy-channel framing for decisions and confidence.

### Segmentation, tagging, entity linking

- **Segmentation:** "new york times square hotels" into [new york] [times square] [hotels]; methods range from mutual information on query logs to supervised sequence labeling. In CJK languages, word segmentation is prerequisite to everything.
- **Query tagging (NER):** in e-commerce, the important entities are brand, product type, color, size, material, gender, model. Sequence taggers (BiLSTM-CRF historically, now transformer encoders) trained on labels derived from catalog matches plus human annotation. Distant supervision from the catalog is cheap and noisy: "apple" in "apple juice" is not the brand.
- **Entity linking:** map mentions to knowledge-base entities. Pipeline: candidate generation via an alias table with **commonness** priors $P(e \mid \text{mention})$ estimated from anchor text or clicks, then disambiguation using context (other query tokens, user locale), and a NIL option. Commonness alone is a strong baseline; context fixes the rest.

### Intent classification and query categorization

Broder (2002) separated web queries into navigational, informational, and transactional. Modern engines classify into vertical intents (shopping, local, news, images, video), freshness need, question-answering need, and sensitive categories (medical, adult, self-harm), each triggering different retrieval or presentation.

**E-commerce query categorization** maps a query to nodes in a product taxonomy (thousands of leaf categories). Labels come mainly from behavior: the distribution of categories of clicked and purchased items for that query, smoothed and thresholded; humans label the tail and audit. It is multi-label ("charger" spans many categories) and hierarchical (predict at multiple levels; back off to a parent when leaf confidence is low). Use it as a **boost or soft filter** with confidence-dependent strength, rarely as a hard filter; the classic failure is "iphone case" categorized as Phones because "iphone" dominates, filtering out cases entirely. Measure with precision/recall per level, and more importantly by the downstream effect on relevance of results.

### Query rewriting and expansion

Goal: close the vocabulary gap between queries and documents without drifting off intent.

- **Synonyms and rewrites mined from logs:** co-click (two queries clicking the same items), session reformulations, and translation-style models trained on query to clicked-title pairs. Context-sensitive: "cheap" to "inexpensive" is safe; "apple" to "fruit" is not; "tv" to "television" is safe but "tv stand" to "television stand" is redundant. Precision guard: accept a rewrite only if results overlap or offline relevance holds on labeled data.
- **Pseudo-relevance feedback:** Rocchio for vector space,

$$
\vec q' = \alpha\,\vec q + \frac{\beta}{|D_r|}\sum_{d \in D_r} \vec d - \frac{\gamma}{|D_n|}\sum_{d \in D_n} \vec d
$$

with top-$k$ results assumed relevant ($D_r$) in PRF; RM3 in the language modeling framework mixes the original query with a relevance model estimated from top documents. PRF helps recall on average but hurts when the top results are already off-topic (query drift); it is mostly used in lexical first-stage retrieval and less often in modern dense pipelines.

- **LLM rewriting:** generate reformulations, expansions, or a pseudo-document to embed (as in query2doc and HyDE-style approaches). Powerful for the tail and for natural-language queries; costs are latency (tens to hundreds of ms) and hallucinated constraints. Production pattern: run LLM rewriting **offline** for the head and torso (cache the result), online only for the tail with a small distilled model, and keep the original query in the retrieval mix so rewriting can only add candidates, not remove them. See [LLMs for search and recommendation](./19_llms_for_search_and_recommendation.md).

### Autocomplete and typeahead

Requirements: suggestions within ~50 ms per keystroke at very high QPS (several requests per search), relevant, fresh (trending queries within minutes), safe (no offensive completions), and personalized where useful.

- **Candidate generation:** a trie (or FST) over normalized historical queries with **top-k completions precomputed per node**, so lookup is $O(|\text{prefix}|)$ and returns cached top-k without traversing the subtree. Space trade-off: storing top-k per node multiplies memory, so store only for nodes above a frequency threshold, or store pointers. Add fuzzy prefix matching (edit distance 1 on the prefix) for typos, and infix matching for multi-word.
- **Ranking:** the baseline is most popular completion (MPC) with time decay. A learned ranker adds features: prefix-completion match quality, freshness/trending velocity, user history and session context, locale, and the probability that the completion leads to a successful search. Metrics: mean reciprocal rank of the eventually issued query, keystrokes saved, and downstream search success.
- **Safety and quality:** blocklists plus classifiers for offensive, defamatory, or dangerous completions; suppression of completions that lead to null results; manipulation detection (coordinated query injection to push completions).

### Relevance versus engagement

Relevance is whether a result satisfies the information need as judged by a careful human; engagement is what users click, buy, or dwell on. They correlate but diverge systematically: clickbait titles, attractive images, popular items, price-sorted bargains, and position bias all raise engagement without raising relevance, and engagement labels are biased by what was shown (see [Learning to rank](./10_learning_to_rank.md)). Mature engines use **relevance as a constraint or a strong component** (human-label-trained relevance model as a feature and a guardrail) and **engagement as the optimization target within relevant results**. A ranker trained purely on clicks will drift toward attractive irrelevance; the fix is a relevance floor and offline human-judged metrics in launch criteria.

### Human relevance labeling

**Scales:** graded relevance, typically 4-5 levels (e.g. Perfect, Excellent, Good, Fair, Bad for web; for e-commerce the ESCI scheme from Reddy et al., 2022, *Shopping Queries Dataset*: Exact, Substitute, Complement, Irrelevant). Guidelines must define edge cases with examples: wrong size, wrong color, a different but compatible model, accessories for the queried product, out-of-stock items, and locale.

**Process:** trained raters, qualification tests, gold questions mixed in for quality control, overlapping assignments to measure agreement, calibration sessions, and an adjudication path. Sampling: stratify queries by segment (head/torso/tail, category, locale) and results by position and source, with known sampling weights so metrics can be reweighted to traffic.

**Agreement.** Cohen's kappa for two raters:

$$
\kappa = \frac{p_o - p_e}{1 - p_e}
$$

with $p_o$ observed agreement and $p_e$ chance agreement from marginals. For ordinal scales use weighted kappa (quadratic weights penalize distant disagreements more). For many raters, missing data, and different measurement levels, **Krippendorff's alpha**: $\alpha = 1 - D_o/D_e$ (observed over expected disagreement). Rough conventions place 0.6-0.8 as substantial and above 0.8 as strong, but conventions vary and relevance tasks often achieve 0.4-0.7; low agreement usually means guideline ambiguity, not bad raters.

### LLM-as-judge for relevance

LLM judges can label at a fraction of human cost and latency; Thomas et al. (2023), *Large language models can accurately predict searcher preferences*, reported LLM labels comparable to or better than crowd labels against gold labels for a web search task when prompts were carefully engineered. Known biases: **position bias** in pairwise comparisons (prefers first or second), **verbosity bias** (longer documents judged more relevant), **self-preference** (favoring outputs from similar models, relevant when judging LLM-generated results), **leniency** (grade inflation), **prompt sensitivity**, and **knowledge gaps** (new products, local context, niche domains). Mitigations: swap orders and average; calibrate the LLM's grade distribution to human gold per segment; use rubric-structured prompts with explicit criteria; measure agreement with expert gold sets (kappa or alpha against experts, not against crowd); periodically re-validate; and never evaluate a system with a judge that shares its model or training data without flagging the conflict. The emerging consensus (debated) is that LLM judges are good enough for *relative* comparisons at scale and for triage, while human experts remain the calibration anchor.

### Semantic matching

Lexical matching fails on vocabulary mismatch; dense and learned sparse retrieval close the gap ([Lexical and learned sparse retrieval](./05_lexical_and_learned_sparse_retrieval.md), [Bi-encoders and contrastive learning](./06_bi_encoders_and_contrastive_learning.md), [Cross-encoders, late interaction and distillation](./08_cross_encoders_late_interaction_and_distillation.md)). The QU angle: semantic models are weakest exactly where QU is strongest — exact constraints (model numbers, sizes, negations, "without", price ranges). Best systems combine: QU extracts hard constraints and entities; semantic retrieval handles fuzzy intent; the ranker reconciles.

### Personalization in search

Personalization helps most on **ambiguous** queries ("jaguar", "python", "running shoes" with known size and brand preference) and least on specific navigational ones. Features: user's past category and brand affinities, size, price sensitivity, location, recent session queries. Risks: over-personalization on precise queries, privacy expectations (users are more sensitive about search personalization), and evaluation (human relevance labels do not see the user; use online metrics and personalized judgments where raters get user context). A good pattern: gate personalization strength by a query ambiguity score (e.g. entropy of click distribution across categories for the query).

### Null and low results recovery

Null rate is a first-class metric. Recovery ladder: spelling correction; relax constraints by dropping the least important terms (term importance from a learned model or IDF with QU tags; never drop the product type); semantic retrieval fallback; category-level fallback ("no exact matches, showing results in Headphones"); finally suggest related queries. Communicate honestly in UI: users tolerate "no exact match, here are close alternatives" far better than silently irrelevant results. Low-results (one to five results) queries often need the same treatment, since the few results may be poor.

### Head, torso, tail

Query frequency is Zipfian: a small number of head queries covers a large share of traffic; the tail has enormous numbers of unique queries each seen rarely. Strategy differs:

- **Head:** behavioral signals are rich; precompute QU, cache results, allow editorial curation and merchandising rules, monitor each top query individually. Mistakes are visible and costly.
- **Torso:** enough behavior for learned models but not memorization; this is where most ranking-model gains show up.
- **Tail:** little or no behavior; rely on semantic retrieval, QU generalization, LLM rewriting, and relaxation. Measured mainly by human or LLM-judged relevance since engagement is sparse.

Evaluate and report metrics **per segment**; traffic-weighted averages hide tail quality because the head dominates.

### E-commerce search specifics

Products have structured attributes (brand, size, color, material, price), many of which are missing or inconsistent in seller-provided data. Attribute extraction from titles and descriptions (sequence tagging or LLM extraction) fills the catalog. Query attributes extracted by QU are matched against item attributes: hard constraints (size, compatibility) versus soft preferences (color "blue" may accept navy). Facets: choose which facets to show per query (those with high information gain over the result set and high user engagement), order values sensibly, and keep counts accurate. Other specifics: inventory and availability, price and promotions, seller quality, variants (group size/color variants of the same product), and the business layer (sponsored products and merchandising rules) that must not override relevance floors.

### Federated and vertical search

When the engine has verticals (web, images, news, products, local, video), the system must decide **which verticals to show and where** (Arguello et al., 2009, *Sources of Evidence for Vertical Selection*). Signals: query intent classifiers, vertical-specific query logs, vertical result quality, and historical click-through on vertical blocks. Blending requires **comparable scores across verticals** — raw scores from different rankers are incomparable, so calibrate each vertical's score to a common utility (probability of satisfaction) and then solve a whole-page placement problem with constraints. Evaluate with whole-page metrics and interleaving designed for aggregated results; position bias differs by block type (images attract attention).

### Search quality metrics and dashboards

Offline: NDCG@k from graded labels,

$$
\mathrm{DCG}@k = \sum_{i=1}^{k} \frac{2^{g_i} - 1}{\log_2(i+1)}, \qquad \mathrm{NDCG}@k = \frac{\mathrm{DCG}@k}{\mathrm{IDCG}@k}
$$

plus precision of relevant (e.g. share of top-10 labeled Exact or Substitute), and defect rates (share of top-k labeled Irrelevant, which leadership understands better than NDCG).

Online: click-through and **successful session rate** (a click with long dwell or a purchase), **abandonment** (distinguish good abandonment, where the answer was on the page, from bad), **reformulation rate**, time to first meaningful click, null rate, conversion and revenue per search, and **interleaving** for sensitive ranker comparisons. See [Evaluation, metrics and the online-offline gap](./21_evaluation_metrics_and_the_online_offline_gap.md).

Dashboards: slice by segment (head/torso/tail, category, locale, device, new vs returning users), track human-judged relevance weekly on a fixed sample plus a fresh sample, and alert on top-query regressions individually. A metric is useful only if someone acts on its regressions; keep the leadership dashboard to a handful of metrics with clear owners.

## Question bank

Seventeen questions. Interviewers: push every QU answer toward a decision policy with confidence thresholds and a fallback; that is where real experience shows.

### Foundations

#### Q16.1 — Noisy-channel spelling correction
`Level: Foundations` · `Type: Math` · `Time: ~12 min`

**Ask:** Derive the noisy-channel model for query spelling correction. Where do the language model and error model come from in a search engine, and how do you decide between auto-correcting, suggesting, and doing nothing?

**Listen for:**

- Bayes decomposition $P(q\mid c)P(c)$
- Query-log language model and reformulation-mined error model
- Candidate generation that scales (deletion index, beam over tokens)
- Decision thresholds using margin and result quality; entity protection

<details markdown="1">
<summary>Model answer</summary>

We observe $q$ and want the intended $c$: $\hat c = \arg\max_c P(c\mid q) = \arg\max_c P(q\mid c)P(c)$ (dropping $P(q)$). $P(c)$ is a language model over queries trained on logs, which knows "nike air max" is far likelier than "nike air mix"; weight by successful sessions so common misspellings with poor outcomes are not treated as canonical. $P(q\mid c)$ models typing errors: weighted edit operations (substitution costs by keyboard adjacency, transpositions, phonetic confusions, substring edits like "ph" to "f"), learned from reformulation pairs: sessions where a user typed $q$, saw poor results, quickly retyped $c$, and engaged. These pairs are abundant and free.

Candidates: per token, all dictionary terms within edit distance 2 via a deletion index (precompute deletes of each dictionary term up to distance 2; look up the query term's deletes) — fast enough for per-query latency; then beam search over token combinations scored by the LM so context resolves ambiguity. Include the identity candidate $c = q$.

Decision: score margin $\Delta = \log P(q\mid \hat c)P(\hat c) - \log P(q\mid q)P(q)$. Also check retrieval: does $\hat c$ return many good results while $q$ returns few? Policy: large $\Delta$ and $q$ has poor results: auto-correct with "search instead for $q$"; moderate $\Delta$: show results for $q$ with "did you mean $\hat c$", or blend results of both; small $\Delta$: leave alone. Protect entities: catalog brand and model names, new product names, and user-specific vocabulary (a seller's name) must be in an allowlist, since a lexicon built from historical logs treats any new name as a misspelling. Monitor: rate of "search instead" clicks (a direct signal of wrong auto-corrections) per query segment.

</details>

**Follow-ups:**

- How do you handle a newly launched product name that looks like a misspelling? (Catalog-fed allowlist; fast LM updates from trending queries.)
- Multilingual queries? (Language identification per token; per-language models; transliteration.)

**Red flags:**

- Edit distance alone without a language model
- Always auto-correcting the top candidate

#### Q16.2 — Query tagging and entity linking
`Level: Foundations` · `Type: Design` · `Time: ~10 min`

**Ask:** For an e-commerce engine, how would you build a query tagger that extracts brand, product type, color and size, and link brands to catalog entities? Where does training data come from?

**Listen for:**

- Sequence labeling with BIO tags; transformer encoder
- Distant supervision from catalog dictionaries plus human labels; noise handling
- Entity linking: alias table, commonness prior, context disambiguation, NIL
- Evaluating by downstream effect, not just tag F1

<details markdown="1">
<summary>Model answer</summary>

Model: a small transformer encoder (latency 2-5 ms on CPU for short queries, or cached for head queries) with a token classification head using BIO tags per attribute type; a CRF layer optional.

Training data: (1) **distant supervision** — match query n-grams against catalog dictionaries (brand list, product types, color names, size patterns via regex), giving cheap but noisy labels ("apple" in "apple juice" tagged as brand; "orange" color vs fruit); (2) **behavioral disambiguation** — accept a dictionary match only if the query's clicked items share that attribute value (e.g. clicked items' brand is Apple); (3) **human labels** for a stratified sample, including the tail, used for validation and fine-tuning. Train on the large weak set, fine-tune on the clean set.

Entity linking: for spans tagged as brand, candidates from an alias table (including misspellings, abbreviations, "hp" to "Hewlett-Packard"), with commonness $P(e\mid m)$ estimated from clicks; disambiguate with context (product type in the query, user locale) via a ranker over candidates; NIL when no candidate is confident (new or unknown brand).

Evaluation: span-level F1 per attribute type and per segment, but the real metric is downstream: relevance of results when tags are used as boosts or filters, and error analysis of cases where a tag led to a hard filter that removed relevant items.

</details>

**Follow-ups:**

- When should a tagged attribute become a hard filter? (Only with high confidence and when the attribute is reliably populated in the catalog.)
- How do you handle "for iphone" (compatibility) versus "iphone" (product)? (Relation-aware tags: target-product vs compatible-with.)

**Red flags:**

- Treating dictionary matching as ground truth
- Ignoring catalog attribute sparsity

#### Q16.3 — Measuring rater agreement
`Level: Foundations` · `Type: Math` · `Time: ~10 min`

**Ask:** Two raters label 100 query-result pairs as relevant or irrelevant. Rater A says relevant on 60, rater B on 50, and they both say relevant on 40. Compute Cohen's kappa. Is it good? What would you do next, and when would you use Krippendorff's alpha instead?

**Listen for:**

- Correct computation: $p_o = 0.70$, $p_e = 0.50$, $\kappa = 0.40$
- Interpretation: moderate; not a rater-quality verdict by itself
- Diagnosing via confusion analysis and guideline fixes
- Alpha for many raters, missing data, ordinal scales; weighted kappa

<details markdown="1">
<summary>Model answer</summary>

Contingency: both relevant 40; A relevant only $60-40 = 20$; B relevant only $50 - 40 = 10$; both irrelevant $100 - 70 = 30$. Observed agreement $p_o = (40+30)/100 = 0.70$. Chance agreement from marginals: $p_e = 0.6\cdot0.5 + 0.4\cdot0.5 = 0.50$. Kappa:

$$
\kappa = \frac{0.70 - 0.50}{1 - 0.50} = 0.40
$$

Moderate. Note the asymmetry: A is more lenient (20 vs 10 disagreements in one direction), suggesting a systematic calibration difference rather than noise. Next steps: inspect the 30 disagreements, cluster them into themes (e.g. substitutes, accessories, partial attribute matches), fix guidelines with examples for each theme, recalibrate raters with a session, and re-measure on a fresh sample. If one rater disagrees with gold questions, retrain or remove.

Krippendorff's alpha: when there are more than two raters, items labeled by different subsets of raters (missing data), or when the scale is ordinal/interval and you want distance-weighted disagreement; $\alpha = 1 - D_o/D_e$ generalizes across these. For a 4-point ordinal scale with two raters, quadratic-weighted kappa is the usual choice. Also remember kappa depends on prevalence: with highly skewed labels (95% relevant), kappa can be low despite high raw agreement (the "kappa paradox"), so report raw agreement and class-wise agreement too.

</details>

**Follow-ups:**

- What agreement level do you need for an offline metric to be useful? (Depends on effect sizes; aggregate metrics over many items tolerate individual noise; measure metric-level reliability by split-half.)
- Should you discard low-agreement items? (No; they reveal guideline ambiguity; adjudicate or model label uncertainty.)

**Red flags:**

- Reporting 70% agreement as "good" without chance correction
- Blaming raters before guidelines

#### Q16.4 — Autocomplete under 50 ms
`Level: Foundations` · `Type: Coding` · `Time: ~15 min`

**Ask:** Implement the core data structure for query autocomplete that returns the top-k completions for a prefix in time proportional to the prefix length, and then tell me what a production system adds.

**Listen for:**

- Trie with top-k cached at each node; update on insert
- Complexity: lookup $O(|p| + k)$; memory trade-off
- Production: learned ranking, freshness, fuzzy match, safety, personalization
- Metrics: MRR of issued query, keystrokes saved, downstream success

<details markdown="1">
<summary>Model answer</summary>

```python
import heapq

class Node:
    __slots__ = ("children", "top")
    def __init__(self):
        self.children = {}
        self.top = []  # list of (score, query), sorted descending, length <= k

class Autocomplete:
    def __init__(self, k=10):
        self.root = Node()
        self.k = k

    def build(self, query_scores):
        # query_scores: dict query -> popularity score (e.g. decayed count)
        for q, s in query_scores.items():
            node = self.root
            path = [node]
            for ch in q:
                node = node.children.setdefault(ch, Node())
                path.append(node)
            for n in path:
                self._offer(n, s, q)

    def _offer(self, node, score, query):
        node.top.append((score, query))
        if len(node.top) > self.k:
            node.top = heapq.nlargest(self.k, node.top)
        else:
            node.top.sort(reverse=True)

    def complete(self, prefix):
        node = self.root
        for ch in prefix:
            node = node.children.get(ch)
            if node is None:
                return []
        return [q for _, q in node.top]

ac = Autocomplete(k=3)
ac.build({"iphone 15": 900, "iphone case": 700, "ipad": 500, "iphone charger": 400})
print(ac.complete("iph"))  # ['iphone 15', 'iphone case', 'iphone charger']
```

Lookup walks $|p|$ nodes and returns the cached list: $O(|p| + k)$. Memory: each query is stored in the top-k lists of up to $|q|$ ancestors, bounded by $k$ per node; production systems use compressed tries or FSTs and only cache top-k at nodes above a frequency threshold. Updates for trending queries are done by periodic rebuild plus a small real-time overlay trie merged at query time.

Production additions: (1) **ranking** beyond popularity — a learned model over the cached candidates (say top 50) with features for trending velocity, user history, session context, locale, and probability of a successful search; (2) **fuzzy prefix** (edit distance 1 on the prefix) and word-level infix matching; (3) **safety** filtering (blocklists, classifiers, legal removals) applied at build time and re-checked at serve time; (4) **suppressing** completions that lead to null or poor results; (5) **latency**: per keystroke at roughly 50 ms end to end including network, so the server path must be a few ms; client-side debouncing and caching. Metrics: MRR of the query eventually issued, keystrokes saved, autocomplete acceptance rate, and search success after accepting.

</details>

**Follow-ups:**

- How do you surface a breaking-news query within minutes? (Streaming counts with short-window velocity; overlay index.)
- How do you prevent manipulation? (Detect coordinated query bursts; require diverse users; human review for sensitive entities.)

**Red flags:**

- Traversing the whole subtree per keystroke
- No safety story

#### Q16.5 — Query distribution arithmetic
`Level: Foundations` · `Type: Estimation` · `Time: ~8 min`

**Ask:** A search engine serves 500M queries a day. Assume query frequency follows Zipf with exponent close to 1 over roughly 100M distinct queries a day. Estimate what fraction of traffic the top 10,000 queries cover, what a result cache keyed by normalized query would hit, and what this implies for where you spend modelling effort.

**Listen for:**

- Zipf with exponent 1: share of the top $k$ is about $H_k / H_N$, harmonic numbers grow like $\ln$
- Concrete number: top 10k cover on the order of half of traffic, not 90%
- A large share of daily distinct queries are seen once (singletons)
- Implications: precompute and human-curate the head, model the tail, cache hit rate bounded by freshness and personalization

<details markdown="1">
<summary>Model answer</summary>

Under Zipf with exponent $s=1$, the frequency of rank $r$ is proportional to $1/r$, so the share of the top $k$ among $N$ distinct queries is

$$
\frac{H_k}{H_N} \approx \frac{\ln k + \gamma}{\ln N + \gamma},
$$

with $\gamma \approx 0.577$. For $k = 10^4$ and $N = 10^8$: $\ln 10^4 \approx 9.21$, $\ln 10^8 \approx 18.42$, so the share is about $(9.21+0.58)/(18.42+0.58) \approx 9.79/19.0 \approx 0.52$. The top 10,000 queries cover roughly half the traffic. The top 1M cover about $(13.82+0.58)/19.0 \approx 0.76$. Real query logs have a slightly flatter or steeper head depending on product; web search is often quoted as having a large fraction of daily queries never seen before, which is consistent with a long tail of this shape.

**Singletons.** With $N$ distinct queries and 500M total, the expected count at rank $r$ is $500\text{M}/(r H_N) \approx 2.6\times 10^7 / r$. Counts drop below 1 around $r \approx 2.6\times 10^7$, so tens of millions of the distinct queries appear once. (The model is crude at the tail; the point is the order of magnitude.)

**Cache hit rate.** An infinite cache over a day hits every repeat: hit rate $= 1 - N/Q = 1 - 10^8/(5\times 10^8) = 80\%$ as an upper bound. Practical caches are lower because of (1) freshness: results for news-sensitive queries must expire in minutes, (2) personalization and locale: the cache key includes locale, device, and sometimes user features, fragmenting the head, (3) finite size and eviction. Realistic result-cache hit rates of 30-60% are common; caching intermediate artifacts (query understanding output, candidate sets) helps even when final results cannot be cached.

**Implications for investment.**

- **Head (top ~10k-100k):** half the traffic, few queries. Worth precomputing query understanding offline with expensive models (an LLM can annotate every head query nightly), human review, curated rewrites and editorial fixes. Errors here are visible and costly.
- **Torso:** the best return for learned models: enough signal for click-based learning, too many to curate.
- **Tail:** most distinct queries, little behavioural data. Needs models that generalize from content (semantic retrieval, LLM rewriting, entity linking) and robust fallbacks. Offline evaluation must sample by distinct query as well as by traffic, otherwise tail quality is invisible.

</details>

**Follow-ups:**

- How does the share change if the exponent is 0.8 instead of 1? (Flatter head; the top 10k cover less, the tail matters more.)
- Why sample evaluation sets both traffic-weighted and uniformly over distinct queries? (Traffic weighting hides tail failures that drive user dissatisfaction and churn.)

**Red flags:**

- Claims the top 1% of queries cover 90% of traffic without arithmetic
- Assumes a cache hit rate equal to the repeat rate, ignoring freshness and personalization

#### Q16.6 — Normalization traps across languages
`Level: Foundations` · `Type: Concept` · `Time: ~6 min`

**Ask:** Your search stack was built for English and now launches in Japanese, German, Turkish and Arabic markets. List the normalization and tokenization decisions that silently break, and how you would decide whether to fold or preserve each distinction.

**Listen for:**

- Unicode normalization (NFC versus NFKC), full-width and half-width forms
- Case folding traps: Turkish dotted and dotless i, German sharp s
- Diacritics: folding helps recall in some languages and destroys meaning in others
- No whitespace segmentation in Japanese and Chinese; compounding in German
- Arabic: script variants, optional diacritics, right-to-left mixed with Latin
- Decision rule: apply the same normalization at index and query time, and measure per locale

<details markdown="1">
<summary>Model answer</summary>

The golden rule is symmetry: whatever transformation is applied to queries must be applied to the indexed text, or matching breaks. The second rule is that every folding trades precision for recall, and the right trade differs by language.

**Unicode forms.** The same visible string can have different code points: precomposed versus combining accents, full-width Latin letters and digits common in Japanese input, ligatures. NFKC normalization folds compatibility forms (full-width "ＡＢＣ１２３" to "ABC123"), which is almost always desirable for search keys; keep the original for display.

**Case folding.** Lowercasing with a locale-insensitive function maps Turkish "I" to "i", but Turkish has dotted "İ/i" and dotless "I/ı" as distinct letters. Use locale-aware case folding for Turkish queries, or fold both to a common key and accept some ambiguity. German "ß" uppercases to "SS"; full Unicode case folding maps "ß" to "ss", so "Straße" and "Strasse" match, which users expect.

**Diacritics.** Folding accents helps when users omit them on mobile keyboards (Spanish "cancion" for "canción"). It hurts when the accent changes meaning: in Turkish "ş" versus "s" or Vietnamese tone marks, folding merges unrelated words. A common pattern is to index both the folded and the exact form and boost exact matches, so recall improves without losing the precise match.

**Segmentation.** Japanese and Chinese have no spaces; you need a morphological analyzer or character n-gram indexing. Dictionary-based analyzers give better precision but miss new words; bigram indexing gives robust recall but noisy matches. Most production systems combine both. Japanese also mixes four scripts: kana-to-kanji conversion means the same word may be typed in hiragana, katakana or kanji, so reading-based normalization (indexing the kana reading) improves recall.

**Compounds.** German "Kinderschuhe" should match "Schuhe für Kinder". Decompounding at index and query time, with a lexicon and frequency-based splitting, is standard; over-splitting creates false matches.

**Arabic.** Normalize alef variants and the ta marbuta, remove optional short-vowel diacritics and tatweel (elongation), and handle mixed-direction strings in rendering, not in the key. Root-based stemming improves recall but is aggressive; light stemming is the usual compromise.

**How to decide.** For each candidate folding, run an offline evaluation per locale: recall and precision on judged query sets, plus the fraction of queries whose result set changes. Launch with locale-specific configurations, not a global pipeline, and include native-speaker raters in the evaluation; machine-generated judgments are weaker for the exact distinctions at stake. Dense retrieval with multilingual encoders reduces but does not remove the need for this: exact-match signals for product codes, names and rare terms still come from the lexical path.

</details>

**Follow-ups:**

- A query contains a product code "ＳＫ-１２３" typed in full-width. Where does it fail without NFKC? (Exact-match lookup and lexical index both miss.)
- How do you handle transliteration, such as users typing Arabic or Hindi in Latin script? (Transliteration candidates as query rewrites, scored like spelling corrections.)

**Red flags:**

- "Lowercase and strip accents everywhere"
- Applies normalization only on the query side
- Unaware that CJK requires segmentation

### Depth

#### Q16.7 — E-commerce query categorization
`Level: Senior` · `Type: Design` · `Time: ~15 min`

**Ask:** Build the query-to-category classifier for a marketplace with a 5,000-leaf taxonomy. How do you get labels, model hierarchy and multi-label intent, and use the output without hurting relevance?

**Listen for:**

- Behavioral labels from click/purchase category distributions with smoothing and thresholds
- Hierarchical, multi-label modeling; back-off to parent
- Soft usage (boost, retrieval routing) with confidence; hard filter rarely
- Evaluation by downstream relevance and by known failure cases

<details markdown="1">
<summary>Model answer</summary>

Labels: for each query with enough traffic, compute the distribution of leaf categories over engaged items (purchases weighted more than clicks, dwell-filtered clicks), smoothed with a Dirichlet prior from parent categories; labels are categories above a share threshold (multi-label). Position bias inflates top-shown categories, so reweight by examination propensities or use only lower-position-corrected engagement. Tail queries get labels from human annotation and from the trained model itself (careful with self-training). Note the circularity: categories shown by the current classifier get more clicks, so periodically inject exploration or audit against human labels.

Model: transformer query encoder with a hierarchical output: predict level-1, level-2, and leaf with a loss summed across levels (or a single leaf softmax with consistency enforced by marginalizing to parents). Multi-label via sigmoid outputs or a softmax trained on the label distribution (KL to the empirical distribution, which preserves the spread for ambiguous queries like "charger"). Calibrate outputs.

Use: (1) **retrieval routing/boosting** — boost items in predicted categories proportionally to confidence; (2) **back-off** — if the leaf confidence is low, use the parent; (3) **hard filter** only for very high confidence on unambiguous queries and only when the catalog's category assignment is reliable; (4) as features to the ranker, which can learn to override. Failure cases to test explicitly: accessory queries ("iphone case", "lens for canon"), brand-only queries ("nike" spans shoes, apparel, equipment), and gift/occasion queries ("gifts for dad").

Evaluation: per-level precision/recall and calibration, but also an A/B with relevance judgments: share of top-10 Irrelevant before and after, plus null-rate changes.

</details>

**Follow-ups:**

- The catalog's item categories are themselves noisy. (Item-categorization model; consistency checks; avoid hard filters.)
- How do you handle taxonomy changes? (Mapping old to new nodes; relabeling; model heads versioned.)

**Red flags:**

- Hard filtering on the top-1 category
- Ignoring position bias in behavioral labels

#### Q16.8 — Safe query expansion
`Level: Senior` · `Type: Design` · `Time: ~15 min`

**Ask:** Recall is poor on torso and tail queries because of vocabulary mismatch. Compare synonym mining, pseudo-relevance feedback, and LLM rewriting as fixes, and design a system that improves recall without hurting head-query precision.

**Listen for:**

- Mechanisms and failure modes of each (context-free synonyms, query drift, hallucinated constraints)
- Rewrites additive to the original query, with weights; precision guards
- Segment-aware deployment; offline caching for LLM rewrites
- Evaluation with labeled relevance and recall proxies

<details markdown="1">
<summary>Model answer</summary>

**Synonym mining** from co-clicks and reformulations is cheap and precise when context-conditioned, but context-free synonyms cause classic disasters ("apple" to "fruit", "cheap" to "free"). Mitigate with context-dependent rewrite models (query-level rewrites rather than token synonyms) and a precision guard: a rewrite is accepted only if relevance on labeled data holds and result overlap with the original query is moderate.

**PRF** (Rocchio, RM3) expands with terms from top results; helps when top results are relevant and the gap is lexical; hurts by drift when top results are off-topic, which is exactly the hard tail case. Use it with a query-performance predictor (e.g. score coherence of top-k) gating when to apply.

**LLM rewriting** handles natural-language and descriptive tail queries ("shoes for standing all day on concrete") by producing keyword reformulations or attribute constraints. Risks: hallucinated constraints (adds a brand), latency and cost, and non-determinism. Mitigate with constrained prompts, a verifier that checks rewrites against the original (e.g. an entailment-style model or a cross-encoder relevance check on results), and caching.

Design: (1) keep the original query as the primary retrieval path; rewrites **add** candidates with lower weights, so precision on the head is preserved by the ranker; (2) route by segment: head uses curated rewrites (cached, human-reviewed for top queries); torso uses mined context rewrites; tail uses LLM rewrites computed offline for queries seen at least once (most tail queries recur at low rates), and a small distilled online model for never-seen queries within a 10-20 ms budget; (3) the ranker sees which path produced each candidate. Evaluate with recall against labeled relevant sets (pooled from all systems), NDCG on labeled samples per segment, null-rate, and online success rate. Track rewrite precision by sampling rewrites for human review weekly.

</details>

**Follow-ups:**

- How do you build a recall evaluation set? (Pooling from multiple systems plus human labels; estimate unjudged relevant with sampling.)
- What about dense retrieval making expansion unnecessary? (Dense helps semantics but misses exact constraints; expansion still helps lexical paths and ranking features.)

**Red flags:**

- Replacing the query with the rewrite
- No segment differentiation

#### Q16.9 — Trusting an LLM relevance judge
`Level: Senior` · `Type: Concept` · `Time: ~15 min`

**Ask:** The team wants to replace 80% of human relevance labeling with an LLM judge. What biases do you expect, how do you validate the judge, and what remains human?

**Listen for:**

- Specific biases: position, verbosity, leniency, self-preference, knowledge cutoff, prompt sensitivity
- Validation against expert gold by segment, agreement metrics, and metric-level fidelity (does it rank systems the same?)
- Ongoing monitoring and recalibration
- Human role: gold sets, guidelines, edge cases, adversarial audits

<details markdown="1">
<summary>Model answer</summary>

Expected biases: (1) **position bias** in pairwise prompts; (2) **verbosity/attractiveness bias**: long, polished product descriptions judged more relevant; (3) **leniency**: grades skew high, compressing the scale; (4) **self-preference** when results or summaries are LLM-generated by similar models; (5) **knowledge gaps**: new products, local businesses, niche technical items; (6) **prompt sensitivity**: small wording changes shift grade distributions; (7) **guideline drift**: the LLM applies its own notion of relevance instead of yours (e.g. treats substitutes as irrelevant).

Validation: build an expert gold set (several thousand pairs, stratified by segment, category, locale, with adjudicated labels). Measure (a) item-level agreement (weighted kappa or alpha vs experts, compared with crowd-vs-expert agreement as the bar), (b) confusion structure (where it errs: substitutes, accessories), (c) **system-level fidelity**: on past experiments, does the LLM-judged metric rank systems in the same order as human-judged metrics (Kendall's tau across many system pairs) and detect the same significant differences? (d) per-segment calibration of grade distributions. Mitigate with order swapping, rubric prompts encoding guidelines with examples, multiple samples, and per-segment calibration mapping LLM grades to human grade distributions.

Operating model: LLM labels for broad, frequent measurement and triage; humans for gold sets, guideline evolution, new categories and locales, high-stakes launch decisions, and periodic audits (a fixed fraction of LLM labels re-labeled by humans to detect drift). Never evaluate a system built on the same LLM without flagging the circularity. Track judge version like a model: changing the judge changes the metric, so re-baseline.

</details>

**Follow-ups:**

- The LLM agrees with experts more than crowd workers do. Do you drop crowd labels? (Possibly; keep experts as anchor; check segments where it fails.)
- How do you detect that the ranker is overfitting to the judge? (Divergence between judge metric and human audits; adversarial examples.)

**Red flags:**

- Validating only on overall accuracy
- Assuming the judge is unbiased because it is large

#### Q16.10 — Relevance versus engagement
`Level: Senior` · `Type: Concept` · `Time: ~12 min`

**Ask:** Your click-trained ranker improved CTR by 3% in an A/B test, but human-judged NDCG dropped. Product wants to ship. What do you think is happening and what do you recommend?

**Listen for:**

- Mechanisms: attractiveness, popularity, position and presentation bias, clickbait
- Short-term vs long-term (trust, reformulations, returns)
- Checks: successful sessions, reformulation rate, purchase/returns, segment analysis
- Decision framework: relevance floor as constraint

<details markdown="1">
<summary>Model answer</summary>

Clicks measure attractiveness given position and presentation; relevance measures need satisfaction. The ranker likely learned to promote attractive or popular items (bright images, low prices, bestsellers) that partially match the query — "running shoes" showing a popular casual sneaker. CTR rises; NDCG falls because raters label those items as partial or irrelevant.

Before deciding: (1) look at outcome metrics beyond clicks: successful sessions (long dwell or purchase), reformulation rate, pogo-sticking (quick back), add-to-cart and purchase, return rates for purchases; (2) segment: is the NDCG loss concentrated in specific categories or query types? (3) inspect labeled losses to check whether raters' guidelines penalize something users actually want (sometimes guidelines are outdated — e.g. substitutes judged irrelevant when users happily buy them), in which case fix the guidelines; (4) look for novelty effects in CTR.

Recommendation: do not ship on CTR alone. If outcome metrics are flat or worse and NDCG fell, it is attractive irrelevance. If purchases rose and the NDCG loss is in a guideline gray zone, revisit the guidelines with evidence. Structural fix: train with relevance as a constraint — a relevance model (from human labels or a distilled cross-encoder) provides a floor; items below it are demoted regardless of predicted CTR; or a multi-objective loss with relevance labels. Make human-judged relevance a launch guardrail. Long-term: users who see irrelevant results lose trust in search and reformulate or leave; this is slow and missing from a two-week A/B.

</details>

**Follow-ups:**

- How do you set the relevance floor threshold? (Trade-off curve from offline relevance versus online outcomes; per category.)
- Could human labels be wrong? (Yes; guidelines lag user behavior; that is a reason to revise, not to ignore.)

**Red flags:**

- Shipping because CTR is the north star
- Dismissing human labels as "not real users"

#### Q16.11 — Null and low results recovery
`Level: Senior` · `Type: Design` · `Time: ~12 min`

**Ask:** 8% of searches on your marketplace return zero results and another 6% return fewer than five. Design the recovery system and its evaluation.

**Listen for:**

- Root-cause taxonomy (misspellings, over-specific constraints, unsupported vocabulary, genuinely absent inventory)
- Recovery ladder with term importance, semantic fallback, category fallback
- Honest UI and user trust
- Metrics: null rate, recovered-session success, relevance of recovered results

<details markdown="1">
<summary>Model answer</summary>

Diagnose first: sample null queries and classify: misspellings; over-constrained queries (many attributes, exact model numbers); vocabulary mismatch (slang, other languages, descriptive phrasing); queries for items not carried (real demand signals for merchandising); garbage/bot queries. The mix determines priorities.

Recovery ladder (stop at the first stage that yields enough good results):

1. Spelling correction with higher aggressiveness for null queries (the cost of a wrong correction is lower when the alternative is nothing).
2. Constraint relaxation: drop least important terms using a term-importance model (trained from reformulation logs where users dropped terms, plus QU tags: never drop the product type; drop color before size; drop adjectives before nouns).
3. Semantic/dense retrieval fallback with a relevance threshold.
4. Category fallback: show popular items in the predicted category with a clear message.
5. Related-query suggestions.

UI: "No exact matches for X. Showing results for Y" — honest messaging preserves trust, and the original query's constraints should be shown as removed so users can re-add them.

Evaluation: null rate and low-results rate per segment; for recovered queries, human-judged relevance of the shown results (a recovered but irrelevant page is worse than an honest null with suggestions) and online success rate; the share of null queries for absent inventory sent to merchandising as demand signal. A/B test each ladder stage; track bot traffic separately because it inflates null rates.

</details>

**Follow-ups:**

- How do you learn term importance? (Reformulation logs, click-through on relaxed results, supervised labels.)
- Absent inventory: should you show substitutes? (Yes if labeled as such; ESCI-style substitute relevance.)

**Red flags:**

- Always falling back to popular items silently
- No root-cause analysis

#### Q16.12 — When to personalize search
`Level: Senior` · `Type: Design` · `Time: ~12 min`

**Ask:** Should search results be personalized? Design a personalization approach for e-commerce search and explain how you would evaluate it given that human raters do not know the user.

**Listen for:**

- Personalization value depends on query ambiguity; gating by ambiguity
- Features: affinities, size, price sensitivity, session context
- Evaluation: online A/B, interleaving, personalized judgments, guardrails for specific queries
- Privacy and user control

<details markdown="1">
<summary>Model answer</summary>

Personalize where the query underdetermines intent. Measure ambiguity per query: entropy of the category or brand distribution among engaged items, or variance of click distribution across user segments. "Shoes" is ambiguous (gender, size, style); "iphone 15 pro max 256gb" is not. Gate personalization strength by ambiguity: $s = s_{\text{rel}} + g(\text{ambiguity})\cdot s_{\text{pers}}$.

Features: user's brand/category affinities, size and fit history, price band, gender of past purchases (careful: gifting), location for local inventory, session context (previous queries refine intent), and recency of interests. Model: ranker with user-item cross features and target attention over user history (see [User modeling and embeddings](./13_user_modeling_and_embeddings.md)), trained on engagement with relevance floor.

Evaluation: standard human relevance labels are user-agnostic, so they serve as a **guardrail** (personalization should not reduce user-agnostic relevance on specific queries). Measure benefit online: A/B and interleaving on ambiguous query segments; personalized judgments where raters see a user profile summary (useful but expensive); per-segment analysis to ensure no harm on navigational queries. Watch for over-personalization (showing only one brand) and gifting cases.

Privacy: users find search personalization more sensitive; give controls (clear history), avoid sensitive inferences, comply with regional regulations.

</details>

**Follow-ups:**

- How would you detect gift purchases polluting profiles? (Out-of-pattern purchases, gift wrap, shipping address differs.)
- How much should session context outweigh long-term history? (Learned, with session strength features.)

**Red flags:**

- Uniform personalization for all queries
- Evaluating personalization only with user-agnostic labels

#### Q16.13 — The speller that ate a product launch
`Level: Senior` · `Type: Debugging` · `Time: ~12 min`

**Ask:** A consumer electronics brand launches a product with a new invented name. On launch day, queries for that name are auto-corrected to a common dictionary word, and searchers see irrelevant results. Social media notices before you do. Explain why the noisy-channel corrector did this, how you would detect it within minutes next time, and what permanent changes you make.

**Listen for:**

- Language-model prior is stale: the new token has near-zero probability, so the channel model favours a frequent neighbour
- Auto-correct versus suggest: confidence threshold was too permissive for a novel term
- Detection signals: high reformulation rate back to the original, clicks on "search instead for", sudden traffic on an unknown token
- Fixes: fresh vocabulary from catalog and news streams, document-side evidence, corrector backs off when the original query has good results

<details markdown="1">
<summary>Model answer</summary>

**Why it happened.** The noisy-channel corrector picks $\hat{c} = \arg\max_c P(q \mid c)\,P(c)$. For a new word $q$ that is one edit from a common word $c$, $P(q \mid c)$ is modest (one typo) while $P(c)$ is large and $P(q)$ as a candidate is close to zero because the language model has never seen it. The ratio $P(c)P(q \mid c) / (P(q)P(q \mid q))$ is huge, so the corrector is confident, and confidence above the auto-correct threshold triggers a silent rewrite. The model is doing exactly what it was trained to do on stale data.

Contributing factors usually include: the language model is rebuilt weekly from query logs, so a term trending since this morning is absent; the corrector ignores document-side evidence (the brand's own product pages were indexed hours ago and contain the term); and auto-correct is applied rather than a "did you mean" suggestion.

**Detecting within minutes.** These signals are cheap to compute in streaming:

- **Override rate**: share of auto-corrected impressions where the user clicks "search instead for the original". A spike on one correction pair is the clearest signal.
- **Reformulation back to the original**: users retype the uncorrected spelling, often in quotes.
- **Abandonment** on corrected queries versus baseline for that correction pair.
- **Novel-token surge**: a token with negligible historical frequency jumping into the top thousands of queries per hour.

An alert on per-correction-pair override rate, with a minimum volume, catches this class of incident and supports an automatic kill: disable that correction pair and fall back to suggestion mode.

**Permanent changes.**

1. **Fresh vocabulary.** Feed new terms from the catalog, entity knowledge base and news or trend streams into a fast-path lexicon updated in minutes. Terms in this lexicon are protected from auto-correction.
2. **Document evidence.** Before auto-correcting, check whether the original query retrieves results with strong lexical matches (title hits). If the uncorrected query has good results, downgrade to a suggestion or blend results from both readings.
3. **Asymmetric thresholds.** Auto-correct only when the original has near-zero results or the corrected form is overwhelmingly more likely and the original has no document support. Suggestions are cheap; silent rewrites are expensive when wrong.
4. **Online feedback into the prior.** Use the override signal to update the correction's confidence quickly: a learned per-pair penalty that decays without new evidence.
5. **Partner channel.** Large advertisers and merchants can register upcoming product names ahead of launch.

The general lesson: query understanding components trained on historical logs systematically fail on novelty, and novelty is concentrated in exactly the queries that matter commercially and reputationally.

</details>

**Follow-ups:**

- Would an LLM-based corrector have avoided this? (Only if its knowledge is fresh or it is given retrieved evidence; a static LLM has the same staleness problem.)
- How do you evaluate a corrector offline so this case is represented? (Held-out novel-term set built from past launches; measure false-correction rate separately from fix rate.)

**Red flags:**

- Proposes a bigger language model as the whole fix
- No distinction between auto-correct and suggestion
- No real-time detection signal

#### Q16.14 — Mining rewrites from reformulation sessions
`Level: Senior` · `Type: Coding` · `Time: ~15 min`

**Ask:** You have search session logs: per session, an ordered list of `(query, clicked)` events with timestamps. Write code that mines candidate rewrite pairs $q \to q'$ where users reformulated $q$ into $q'$ within 60 seconds after $q$ got no click and $q'$ got a click. Score pairs so that frequent-but-generic targets do not dominate. Then explain how you would turn candidates into a safe rewrite table.

**Listen for:**

- Correct pair extraction respecting order, time window and click conditions
- Scoring with conditional probability plus a lift or PMI-style correction, with minimum support
- Filtering: edit relations (spelling, synonyms, specialization) versus topic drift
- Offline judging and online A/B before production; per-pair kill switch

<details markdown="1">
<summary>Model answer</summary>

```python
from collections import Counter, defaultdict
from math import log
from typing import Dict, List, Tuple

Event = Tuple[str, bool, float]  # (normalized query, clicked, timestamp in seconds)


def mine_rewrites(
    sessions: List[List[Event]],
    window_s: float = 60.0,
    min_support: int = 5,
) -> Dict[Tuple[str, str], Tuple[int, float, float]]:
    pair_count: Counter = Counter()
    source_failed: Counter = Counter()
    target_success: Counter = Counter()
    total_success = 0

    for events in sessions:
        for i, (q, clicked, ts) in enumerate(events):
            if clicked:
                target_success[q] += 1
                total_success += 1
                continue
            source_failed[q] += 1
            if i + 1 < len(events):
                q2, clicked2, ts2 = events[i + 1]
                if q2 != q and clicked2 and ts2 - ts <= window_s:
                    pair_count[(q, q2)] += 1

    results = {}
    for (q, q2), n in pair_count.items():
        if n < min_support:
            continue
        p_target_given_src = n / source_failed[q]
        p_target = target_success[q2] / max(total_success, 1)
        pmi = log(p_target_given_src / p_target) if p_target > 0 else float("inf")
        results[(q, q2)] = (n, p_target_given_src, pmi)
    return results
```

Notes on the choices. Only the immediately next query is used: it keeps the signal tight and avoids pairing with unrelated later queries in long sessions. $P(q' \mid q \text{ failed})$ measures how consistently failed $q$ leads to $q'$; dividing by the base success rate of $q'$ gives a pointwise mutual information that penalizes generic targets ("shoes", "amazon") that follow many failed queries. In practice the score is shrunk towards zero for low counts (a Bayesian prior or a lower confidence bound on the conditional probability), because PMI is notoriously high-variance at small support.

**From candidates to a rewrite table.**

1. **Classify the relation.** Use edit distance and token overlap to tag pairs as spelling fixes, morphological variants, synonyms, specializations ($q'$ adds tokens) or generalizations ($q'$ drops tokens). Pairs with no lexical or semantic overlap are often topic changes and are discarded or routed to review. An embedding similarity threshold or a small classifier (or an LLM judge on a sample) handles synonyms.
2. **Decide the action per type.** Spelling fixes can become corrections; synonyms become expansions (OR-ed with the original at lower weight); specializations are suggestions, not rewrites, because they narrow intent; generalizations are only used for null-result recovery.
3. **Guard rails.** Do not rewrite brand or model names into other brands; do not rewrite queries that already perform well (click-through above a threshold). Measure the original query's success rate and require the rewrite to beat it.
4. **Evaluation.** Human or LLM-judged precision on a sample stratified by frequency, then an online test that tracks success rate and reformulation rate per rewritten query, with per-pair rollback.

**Biases to acknowledge.** Reformulations are triggered by bad results, so mined pairs reflect current ranking weaknesses; once you fix the ranking, the signal changes. Position and presentation affect clicks; a click on $q'$ does not guarantee satisfaction, so dwell time is a better success label if available.

</details>

**Follow-ups:**

- How would you scale this to billions of events? (Same logic as a map-reduce or Spark job: group by session, emit pairs, aggregate counts.)
- How do you prevent the rewrite table from creating loops ($a \to b \to a$)? (Canonicalize direction by success rate; reject cycles at build time.)

**Red flags:**

- Ranks candidates by raw co-occurrence count
- Promotes every mined pair to a hard rewrite
- Ignores the time window or click conditions

### Staff

#### Q16.15 — Head, torso, tail strategy
`Level: Staff` · `Type: Strategy` · `Time: ~15 min`

**Ask:** Your search relevance is excellent on the head and poor on the tail. Leadership asks why, given you have "one ranking model". Explain, and propose a segmented strategy with metrics.

**Listen for:**

- Zipf distribution; behavior-rich head vs behavior-sparse tail
- Model features dominated by behavioral signals in the head
- Distinct techniques per segment; measuring per segment
- Investment allocation rationale

<details markdown="1">
<summary>Model answer</summary>

One model does not mean uniform quality. Ranking models lean heavily on behavioral features (query-item CTR, purchases), which are dense for head queries and absent for tail queries, so the model effectively memorizes the head and falls back to weak content features on the tail. Training data is also dominated by head traffic; the loss barely sees the tail. Traffic-weighted metrics hide this because the head carries most of the weight.

Segmented strategy:

- **Head (top queries by volume):** precomputed QU, cached results, per-query monitoring, curated rewrites and merchandising with relevance floors. Goal: protect and avoid regressions.
- **Torso:** learned rewrites, behavioral features with smoothing (Bayesian shrinkage of query-item CTR toward category priors), generalization via query embeddings (neighboring queries' behavior transfers).
- **Tail:** semantic retrieval (dense and learned sparse), cross-encoder re-ranking distilled to fit latency, LLM rewriting (cached offline for recurring tail queries), attribute extraction and relaxation; training with segment-balanced sampling or loss reweighting so the tail matters in the loss; relevance features from content rather than behavior.

Metrics: NDCG and defect rate per segment from human/LLM labels with segment-stratified sampling; online success and reformulation rates per segment; and the share of revenue or sessions from the tail (often surprisingly large in aggregate even though each query is rare). Investment case: tail improvements produce many small wins invisible in head metrics; report per segment so leadership sees them.

</details>

**Follow-ups:**

- How do you define segment boundaries? (By cumulative traffic share or frequency thresholds; stable definitions over time.)
- How do you prevent tail-focused changes from regressing the head? (Segment guardrails; head-specific holdouts.)

**Red flags:**

- Proposing only "more data" or "bigger model"
- Reporting only traffic-weighted metrics

#### Q16.16 — Vertical selection and blending
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** Your engine has web results, product listings, local businesses, images and videos. Design how a results page decides which verticals to show and in what order.

**Listen for:**

- Vertical selection as classification using query, vertical-specific and historical evidence
- Score calibration across verticals to a common utility
- Whole-page optimization with constraints and position/attention models
- Evaluation: whole-page metrics, interleaving variants, human side-by-sides

<details markdown="1">
<summary>Model answer</summary>

Two decisions: **selection** (does this query want vertical $v$?) and **placement** (where on the page?). Selection uses evidence from: query intent classifiers; vertical-specific query logs (is this query common in the product search box?); the vertical's own result quality for this query (top scores, result count); and historical clicks on the vertical block for this query or similar queries. Train per-vertical classifiers predicting $P(\text{vertical satisfies} \mid q)$.

Placement: each vertical's results come from a separate ranker with incomparable scores. Calibrate every block's score to a common utility, e.g. predicted probability of satisfaction (click with dwell or interaction) at a reference position, using position-debiased engagement and human side-by-side judgments. Then solve a whole-page layout: choose a sequence of blocks and web results to maximize $\sum_{\text{slot}} \mathrm{attention}(\text{slot}, \text{block type}) \cdot U(\text{block})$ subject to constraints (maximum blocks, minimum web results, ads rules). Attention models differ by block type (image carousels attract more attention than text). Greedy or small exhaustive search over a limited set of templates suffices.

Evaluation: whole-page human evaluation (side-by-side pages), online metrics (page-level success, abandonment split into good/bad, time to success), and interleaving adapted to aggregated search (vertical-aware interleaving). Guard each vertical's satisfaction and the web results' relevance.

Organizational: vertical teams will lobby for placement; calibrated common utility plus a page-level owner prevents the page from becoming a negotiation.

</details>

**Follow-ups:**

- How do you handle a vertical with sparse click data (new vertical)? (Human-judged utility; exploration of placement.)
- Good abandonment from answer boxes? (Measure satisfaction without clicks via surveys or answer-interaction signals.)

**Red flags:**

- Comparing raw vertical ranker scores
- Fixed templates for all queries

#### Q16.17 — A search quality dashboard leadership will use
`Level: Staff` · `Type: Strategy` · `Time: ~12 min`

**Ask:** Design the search quality measurement system and dashboard for a marketplace search org of 80 engineers. What metrics, how sampled, and how do they drive decisions?

**Listen for:**

- Metric hierarchy: north star, quality metrics, diagnostics
- Human/LLM-judged relevance on fixed and fresh samples, segment-stratified with reweighting
- Online behavioral metrics with clear definitions
- Ownership, alerting, launch criteria tie-in

<details markdown="1">
<summary>Model answer</summary>

Hierarchy:

1. **North star:** successful search sessions per searching user (a session with a purchase or meaningful engagement attributable to search), plus search-attributed revenue.
2. **Quality metrics:** human-judged relevance — defect rate (share of top-10 Irrelevant) and NDCG@10 — on (a) a **fixed panel** of a few thousand queries re-judged regularly to track trends independent of traffic mix, and (b) a **fresh sample** drawn weekly from traffic, stratified by segment (head/torso/tail, top categories, locales), reweighted to traffic for overall numbers. Null rate, low-results rate, reformulation rate, time to first meaningful click.
3. **Diagnostics:** QU accuracy (spelling auto-correct override rate, categorization precision), latency percentiles, index freshness, out-of-stock in top results.

Sampling: judged results include positions 1-10 of production plus pooled results from experimental systems so new rankers can be judged on the same pool. LLM judges for volume, human experts for gold and audits.

Decisions: launch criteria require no significant regression in defect rate overall or in any major segment, plus online north-star improvement; dashboards alert when any top-1,000 query's defect rate spikes; a weekly quality review walks through the worst queries. Each metric has an owner. Keep the leadership view to about five numbers; everything else is drill-down.

</details>

**Follow-ups:**

- How do you keep the fixed panel from going stale? (Rotate a fraction yearly; keep a core for long-term trend.)
- How do you attribute revenue to search? (Session attribution rules; acknowledge they are conventions.)

**Red flags:**

- Dozens of metrics without hierarchy or owners
- Judged sample not stratified by segment

#### Q16.18 — Structured attributes and facets
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** In an apparel marketplace, queries like "black linen shirt men XL under 40" are common, but 40% of listings lack structured color or material, and sizes are inconsistent. How do you make search and facets work?

**Listen for:**

- Attribute extraction and normalization on the catalog side
- Query-side parsing into hard and soft constraints
- Matching with uncertainty (missing attributes are not mismatches)
- Facet selection by information gain and engagement

<details markdown="1">
<summary>Model answer</summary>

Catalog side: extract attributes from titles, descriptions and images (sequence tagger or LLM extraction with a constrained schema; image classifiers for color and pattern); normalize values to a canonical vocabulary (size charts mapping "XL", "extra large", "44" by brand and region); store attribute values with **confidence** and provenance (seller-provided vs extracted).

Query side: QU tags "black" (color), "linen" (material), "men" (gender), "XL" (size), "under 40" (price range), "shirt" (product type). Classify constraint strength: product type and price range are hard; size is hard when the item's size availability is known; color and material are strong-soft (navy vs black, linen blend).

Matching: score $= $ relevance $+ \sum_a w_a\cdot \mathrm{match}(a)$ where match is $+1$ for confirmed match, $-1$ for confirmed mismatch, and a confidence-weighted prior for missing values (missing is not mismatch — otherwise 40% of inventory vanishes). Hard constraints filter only on confirmed mismatches. Variants: group sizes/colors of the same product; show the variant matching the query.

Facets: choose facets per query by information gain over the result set (facets that split results into meaningful groups) and by historical facet engagement for that category; pre-select facets implied by the query (show "Color: Black" as applied and removable); counts must be consistent with the result set including uncertain matches (or label as approximate). Evaluate with human relevance on attribute-rich queries, facet usage, and successful sessions.

</details>

**Follow-ups:**

- Should implicit query attributes be applied as facet filters? (Yes, visibly and removable; hidden filters frustrate users.)
- How do you handle sellers stuffing attributes? (Consistency checks against extracted values; quality penalties.)

**Red flags:**

- Filtering out items with missing attributes
- No normalization of sizes

#### Q16.19 — Putting an LLM rewriter in the serving path
`Level: Staff` · `Type: Design` · `Time: ~18 min`

**Ask:** Offline, a large LLM that rewrites queries (expansions, spelling, intent-preserving paraphrases) improves judged NDCG by 3% on tail queries. The search path has a 150 ms p99 budget, of which query understanding gets 20 ms. Traffic peaks at 100k queries per second. Design how this capability reaches production, with numbers.

**Listen for:**

- Recognizes that a large LLM per query cannot fit 20 ms at 100k QPS; does the arithmetic
- Tiered strategy: offline precompute for head and torso, distilled small model online for the tail, async or fallback paths
- Cache design and expected hit rates from the query distribution
- Guardrails: rewrites as additional recall branches, not replacements; drift and hallucination checks
- Measurement: online gain concentrated where offline gain was

<details markdown="1">
<summary>Model answer</summary>

**The arithmetic first.** A 7B-parameter model generating a 15-token rewrite needs a prefill plus 15 decode steps. Even on a fast accelerator, decode at small batch is tens of milliseconds for 15 tokens, over the 20 ms budget at p99 before queueing. At 100k QPS, if one accelerator sustains, say, 200 rewrites per second with acceptable latency, you need 500 accelerators just for rewriting, plus headroom. The large model is a teacher, not a server.

**Tiered design.**

1. **Offline head and torso.** Daily, run the large LLM over the top several million queries (by frequency, plus any new queries seen at least a few times). Store rewrites in a key-value table keyed by normalized query and locale. From the Zipf arithmetic, the top few million distinct queries cover roughly 70-80% of traffic, so most queries get large-model rewrites at lookup cost, under 2 ms. Batch offline compute is cheap compared with online serving: a few million generations a day.
2. **Online tail with a distilled model.** Distil the teacher into a small seq2seq or decoder model (a few hundred million parameters or less), trained on teacher outputs for a sample of tail queries, with constrained decoding (short outputs, vocabulary restricted where possible). Target p99 under 15 ms with batching on GPUs or optimized CPU inference. Alternatively, generate embeddings rather than text and use them in dense retrieval, which is a single forward pass.
3. **Asynchronous fill.** Queries that miss the table are logged; the large model rewrites them near-line, so the second occurrence of a tail query gets the high-quality rewrite. This converts long-tail repeats into cache hits within minutes.
4. **Deadline fallback.** If the online model exceeds its deadline, proceed with the original query alone. Rewriting must never block retrieval.

**How rewrites are used.** Use rewrites as additional retrieval branches (a union of candidates from the original and the rewrite, with the original's matches weighted higher), never as a replacement for the original query. Ranking then decides. This bounds the damage from a bad rewrite to some extra candidates.

**Quality guards.** (a) Reject rewrites that change entities, brands, numbers or negations relative to the original, checked by a tagger. (b) A semantic similarity threshold between query and rewrite. (c) Per-rewrite monitoring of reformulation and abandonment in production, with automatic removal from the table. (d) Version the table; roll back atomically.

**Measurement.** Run an online test stratified by tier: head lookup, tail distilled, fallback. Expect gains concentrated in the tail; head queries are already well served and may show neutral results. Track latency p99 and the fallback rate as guardrails. Report cost per query; the business case depends on the tail improvement being worth the distilled model's serving cost.

**Refresh.** Regenerate the table when the teacher model, the catalog or the ranking changes materially; rewrites tuned to yesterday's retrieval can become harmful after a retrieval change.

</details>

**Follow-ups:**

- The offline gain was measured with the teacher; what gain do you expect online for the distilled tier? (Lower; measure the distillation gap offline first.)
- How would you handle freshness for trending queries not yet in the table? (Near-line fill within minutes; trend detector prioritizes them.)

**Red flags:**

- Calls a large hosted LLM synchronously per query
- Replaces the original query with the rewrite
- No fallback when the rewriter is slow

#### Q16.20 — Long natural-language queries with constraints
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** Since an assistant launched, a growing share of shopping queries look like "waterproof hiking boots for wide feet under 120, not leather, arriving before Friday". Average query length has doubled and success rate on queries over eight tokens is falling. Design query understanding and retrieval for these queries, and tell me how you decide which constraints are hard filters.

**Listen for:**

- Decompose into intent, product type, attributes, numeric ranges, negations, logistics constraints
- Hard versus soft constraints: precision of extraction, catalog coverage of the attribute, user cost of violation
- Negation is the classic failure of both lexical and dense retrieval
- Graceful relaxation when constraints yield few results, with transparency to the user
- Evaluation: constraint satisfaction rate per constraint type, not only NDCG

<details markdown="1">
<summary>Model answer</summary>

**Why the current stack fails.** BM25 treats "not leather" as a request for leather; dense retrievers embed the whole query and are known to be weak on negation and numeric constraints. Long queries also dilute term weights, so the product type ("boots") competes with modifiers.

**Parse into a structured intent.** Use a sequence tagger or a constrained LLM extractor (head queries precomputed, tail via a distilled model, as in the serving pattern for rewriters) to produce:

- product type: hiking boots
- attributes: waterproof, wide width
- negated attributes: material is not leather
- price: maximum 120
- delivery: by Friday

Each field carries an extraction confidence.

**Hard or soft.** Treat a constraint as a hard filter only when all three hold: (1) the extraction is high-confidence, (2) the catalog attribute is well populated and accurate for that category (if 40% of boots have a missing width attribute, filtering on width drops many valid items), (3) violating it is costly to the user (price ceilings and delivery dates usually are; "waterproof" may be loosely interpreted). Otherwise the constraint is a soft ranking feature: a match bonus, a mismatch penalty, and an unknown-value treatment between them.

Negations deserve special care: a hard exclusion when the attribute is structured (material field), plus a post-retrieval check on titles and descriptions, because dense retrieval will happily return "leather hiking boots".

**Retrieval.** Run a structured query against the catalog with hard filters, plus a semantic branch using the remaining free text (product type and soft attributes) to recover items with missing attributes. Merge, then rank with features for constraint satisfaction per constraint.

**Relaxation.** If hard filters return fewer than a threshold of results, relax in a pre-defined order from least to most important (often: soft attributes first, then delivery date, never the product type), and tell the user which constraint was relaxed ("No wide-fit options under 120 arrive by Friday; showing ones arriving Saturday"). Silent relaxation is the fastest way to lose trust with these users, because they wrote the constraints deliberately.

**Catalog side.** Many failures are attribute gaps, not query understanding. Use attribute extraction from titles, descriptions and images (LLM or vision model) to fill width, material and waterproofing at index time. This often moves the metric more than any query model.

**Evaluation.** Build a judged set of long queries with per-constraint labels. Report constraint satisfaction rate for each type (price, negation, attribute, delivery) on top results, plus overall relevance. Negation and numeric satisfaction should be tracked separately because they regress silently when someone swaps the retriever.

</details>

**Follow-ups:**

- How do you handle "under 120" when the user's currency or tax treatment is ambiguous? (Locale defaults; display the interpretation.)
- When would you just send the whole query to an LLM agent instead? (Low-volume, high-value queries where latency tolerance is higher; still needs structured retrieval underneath.)

**Red flags:**

- Relies on a dense retriever to respect negation
- Every extracted constraint becomes a hard filter
- Relaxes constraints silently

### Principal

#### Q16.21 — Building the relevance labeling program
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** You are asked to set up the relevance evaluation program for a company launching search in 12 new languages over two years, with a fixed budget. How do you design it, balancing human raters, LLM judges, cost, and trust?

**Listen for:**

- Guidelines as a product; localization beyond translation
- Tiered labeling: experts for gold, vendors/crowd for volume, LLM for scale, with calibration links
- Budget math and allocation by decision value
- Governance: versioning, audits, independence from teams being evaluated

<details markdown="1">
<summary>Model answer</summary>

Principles: labels exist to support decisions (launches, regressions, model training); spend where decisions are made.

Design:

1. **Guidelines as a product:** one core relevance definition with locale-specific annexes (local brands, units, cultural norms, legal constraints), owned by a small central team with linguist partners per language. Versioned; each metric records the guideline version.
2. **Tiered workforce:** per language, a small expert panel (a handful of trained, high-agreement raters) creating gold sets and adjudications; vendor raters for volume training data and evaluation; LLM judges calibrated per language against the expert gold. New languages start human-heavy (LLMs are weaker in low-resource languages) and shift to LLM-heavy as validation shows fidelity.
3. **Validation pipeline:** for each language, measure LLM vs expert agreement and system-level ranking fidelity on past experiment pairs; only then let LLM-judged metrics gate launches.
4. **Budget allocation:** rough math — if human labels cost on the order of tens of cents to a dollar per judgment and LLM labels a small fraction of a cent, a fixed budget buys perhaps millions of LLM judgments for the cost of tens of thousands of human ones. Allocate humans to (a) gold sets (a few thousand per language, refreshed), (b) launch-critical side-by-sides, (c) audits of a few percent of LLM labels. Allocate LLM labels to continuous monitoring and training data augmentation.
5. **Governance:** the evaluation team is independent from ranking teams; judge models are versioned and re-baselined; metrics come with confidence intervals; quarterly audits of agreement and drift; rater welfare and fair pay (also a quality issue: underpaid raters produce noisy labels).

Rollout: languages ordered by market priority; each launch requires the gold set, calibrated judges, and baseline metrics before the search product ships. Success: launch decisions in new languages made with the same confidence as in the primary language within a year of launch.

</details>

**Follow-ups:**

- An LLM judge disagrees with experts systematically in one language. (Keep humans; fine-tune or prompt-adapt; consider a different judge model.)
- How do you prevent teams from tuning to the judge? (Hidden evaluation sets; human audits; judge rotation.)

**Red flags:**

- Translating guidelines and calling it localization
- No validation before trusting LLM labels

#### Q16.22 — LLM-era query understanding roadmap
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Your engine has a decade-old QU stack: a spell checker, rule-based synonyms, a dozen classifiers, a tagger, hand-built relaxation. A VP asks whether to replace it with "one LLM that understands the query". Give your three-year plan.

**Listen for:**

- What LLMs improve (tail, natural language, structured extraction) and what they risk (latency, cost, hallucination, controllability)
- Offline-first strategy: cache for head/torso, distill small models for online
- Unified structured-output interface replacing many components gradually
- Evaluation, rollback, and organizational change

<details markdown="1">
<summary>Model answer</summary>

Position: replace the **interfaces**, not everything at once. The current stack's value is its controllability, latency, and debuggability on the head; its weakness is generalization to the tail and natural-language queries. LLMs invert this profile.

Year 1 — **unify the output contract and go offline-first.** Define a structured query representation (corrected text, segments, entities with IDs, attributes, category distribution, intent, rewrites, constraints with strengths, confidences). Use a large LLM offline to produce this representation for all queries seen in the last N months (covering the head, torso, and recurring tail, i.e. the vast majority of traffic), validated against the legacy stack and human labels; serve from a cache. Online legacy stack remains for unseen queries. Measure per segment.

Year 2 — **distill online.** Train a small seq2seq or encoder model (fits a 10-20 ms budget) on the large LLM's structured outputs plus human corrections, to handle never-seen queries; retire legacy components one by one when the distilled model beats them on component metrics and end-to-end relevance. Keep deterministic overrides (allowlists, legal blocks, curated head rewrites) as a policy layer above the model.

Year 3 — **joint optimization.** Feed QU representations into retrieval and ranking directly (constraint-aware retrieval), and explore generative retrieval or LLM re-ranking for complex queries where cost is justified (see [Generative retrieval](./09_generative_retrieval.md) and [LLMs for search and recommendation](./19_llms_for_search_and_recommendation.md)).

Cost model: offline batch inference over tens of millions of distinct queries is a manageable cost; online large-LLM calls on every query are not, at high QPS and latency budgets, except for a small fraction of complex queries.

Risks and controls: hallucinated constraints (verifiers, confidence thresholds), drift after LLM upgrades (re-run and diff the cache, version the representation), loss of debuggability (store rationales and component-level metrics). Org: merge QU component teams into a single query-representation team with a clear interface to retrieval and ranking; invest in evaluation first.

</details>

**Follow-ups:**

- What would make you stop and keep the legacy stack? (If distilled models cannot match head precision within latency; then keep hybrid.)
- How do you handle LLM vendor changes? (Own the distilled model; treat the large model as a replaceable teacher.)

**Red flags:**

- Online LLM call on every query without cost math
- Big-bang replacement

#### Q16.23 — Post-mortem on a silent relevance decline
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Over 18 months, quarterly human evaluations showed search defect rate rising from 6% to 11%, while every individual launch passed its A/B criteria on engagement. Lead the post-mortem: what went wrong structurally, and what do you change?

**Listen for:**

- Cumulative drift through engagement-only criteria and noisy guardrails
- Evaluation cadence too slow to attribute; lack of per-launch relevance checks
- Organizational incentives and metric ownership
- Concrete changes: relevance as launch gate, budgeted degradation, regular attribution analysis

<details markdown="1">
<summary>Model answer</summary>

Structural causes:

1. **Launch criteria rewarded engagement only.** Each launch had small engagement gains and unmeasured relevance cost; per-launch relevance was not checked, or checked with samples too small to detect a 0.3-point change.
2. **Evaluation too slow.** Quarterly judgments could not attribute the decline to launches; by the time the trend was visible, dozens of changes had shipped.
3. **Feedback loop.** Click-trained models learned from data generated by previous click-trained models, compounding attractiveness bias.
4. **Incentives.** Team goals were engagement metrics; nobody owned relevance as a target.
5. **Possible measurement drift.** Check that guidelines and rater pools stayed consistent; a portion of the rise could be measurement artifact (verify with re-judging old results under current guidelines).

Changes:

- **Per-launch relevance gate** using pooled LLM-judged plus human-audited evaluation with enough samples to detect agreed effect sizes (power analysis: defect-rate changes of 0.5 points need thousands of judged query-result pairs per arm).
- **Cumulative relevance budget:** track against a fixed baseline (long-term holdout or frozen reference ranker); once the budget is used, further launches must be relevance-neutral or improve it.
- **Weekly evaluation cadence** with LLM judges, monthly human audits, so trends attribute to launch windows.
- **Relevance constraint in models:** relevance floor feature or multi-objective training with human-labeled relevance.
- **Ownership:** a relevance owner with veto in launch reviews; team goals include relevance.
- **Retrospective attribution:** replay judged evaluation over archived model versions to identify the biggest contributors and roll back the worst offenders if their engagement gains are not durable.

Communicate the fix as protecting long-term trust; show the correlation between defect rate and long-term retention or repeat-search rates to justify it.

</details>

**Follow-ups:**

- How do you convince leadership that relevance matters if engagement rose? (Long-term holdout comparisons; reformulation and repeat-usage trends; competitive benchmarks.)
- How do you choose the size of the relevance budget? (Leadership decision informed by measured trade-off curves.)

**Red flags:**

- Blaming a single launch
- Proposing more quarterly reviews only

#### Q16.24 — When the searcher is an agent
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Within two years you expect a large share of queries to your search platform to come from AI agents acting for users (assistants, shopping agents, coding agents) rather than humans typing. What changes for query understanding, relevance and measurement, and what would you start building now?

**Listen for:**

- Agent queries differ: longer, more precise, often multiple parallel queries per task, little tolerance for ambiguity resolution by browsing
- No clicks, dwell or reformulation signals in the usual sense; feedback must be redesigned
- Interface becomes an API: structured results, attributes, provenance, freshness guarantees
- Relevance shifts from top-10 attractiveness to recall and factual precision over a candidate set the agent will read
- Abuse and economics: agent traffic volume, rate limits, pricing, ads model
- Concrete bets with leading indicators

<details markdown="1">
<summary>Model answer</summary>

**How agent traffic differs.**

- **Query form.** Agents issue explicit, well-formed queries, often decomposed into several sub-queries per user task, and they retry systematically. Spelling correction matters less; constraint handling and structured filters matter more.
- **Consumption.** An agent reads 20-50 results, not the first three. Position bias weakens; recall within a top-$k$ window and per-result factual accuracy matter more than snippet attractiveness.
- **Feedback.** There are no human clicks. The agent's downstream behaviour (which results it cited, whether the user accepted the final answer, whether the task completed) is the new signal, and it is only available if the agent shares it.
- **Volume and cost.** A single human task may fan out into dozens of queries. Query volume rises while revenue per query falls, especially for ad-supported search.

**What changes in query understanding.** Shift investment from noisy-input repair (spelling, short-query disambiguation) towards structured intent: accept structured parameters directly through the API (filters, entities, time ranges), expose the platform's understanding back (which entity did we link, which filters applied) so the agent can correct it, and support batched sub-queries efficiently. Disambiguation can be returned as facets ("did you mean the company or the fruit?") rather than guessed.

**What changes in relevance.** Rank for a reader that is thorough but gullible: factual accuracy, freshness, provenance and authority become first-class relevance features, because an agent will propagate a wrong fact confidently. Spam and adversarial content aimed at LLM readers (prompt injection hidden in pages, content farms targeting agent citations) becomes a core relevance problem.

**Measurement.** Build agent-task evaluation: a suite of realistic agent tasks with ground truth outcomes, run continuously against the search API, measuring task success, citation accuracy and cost in queries. Negotiate feedback protocols with major agent partners (outcome signals, cited results) with privacy controls. Keep human-search metrics separate; blending them hides both trends.

**Economics and policy.** Separate traffic classes: authenticated agent traffic through an API with quotas and pricing, versus human traffic. Decide the commercial model early: paid API, revenue share on transactions, or sponsored results labelled for agents. Unauthenticated scraping by agents is both a cost and a content-licensing issue.

**What I would start now.**

1. A structured search API with explicit intent parameters and returned interpretations, piloted with one internal agent.
2. An agent-task benchmark and a dashboard tracking the share of traffic from agents.
3. Ranking features for provenance, freshness and factual consistency, with a red-team programme for content targeting agents.
4. A traffic classification system (agent versus human) to keep metrics and models clean.

Leading indicators to review quarterly: agent share of queries, task success on the benchmark, and revenue per task (not per query).

</details>

**Follow-ups:**

- Should click models trained on humans be used to rank for agents? (Partially; they encode attractiveness and position effects that agents do not share. Train separate heads or reweight.)
- How do you detect agent traffic that does not identify itself? (Behavioural classifiers on query cadence, fan-out patterns and session structure.)

**Red flags:**

- Assumes agents are just faster humans and changes nothing
- Plans to keep measuring success with clicks
- Ignores content targeting LLM readers

#### Q16.25 — Launching search in forty new markets
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** The company will expand from 6 markets to 40 over three years, covering about 25 languages, many low-resource. Today each market has a hand-tuned query understanding stack (spellers, synonym lists, tokenizers, intent classifiers) maintained by small local teams. You own search quality. What is your three-year plan for query understanding and relevance, including team structure, and how do you know if it is working?

**Listen for:**

- Per-market stacks do not scale linearly; need a shared multilingual platform with locale-specific configuration
- Multilingual pretrained encoders and LLMs as the backbone; transfer from high-resource markets
- Cold start: no logs in new markets; bootstrap from catalog, translated data, LLM annotation, small native rater pools
- Labeling and evaluation infrastructure per language as the critical path
- Org: platform team plus thin locale pods; native-speaker quality ownership
- Metrics: per-market quality floor, time-to-quality for a new market, cost per market

<details markdown="1">
<summary>Model answer</summary>

**Diagnosis.** Six hand-tuned stacks already cost six teams. Forty would be unmaintainable, and new markets launch with no query logs, so the log-mined components (spellers, synonyms, click models) that power the current stacks will not exist at launch. The plan must make quality a function of shared models plus a small amount of locale data.

**Architecture: one platform, locale configuration.**

- **Language-specific layer, deliberately thin**: Unicode normalization, segmentation and decompounding, transliteration, locale rules for case and diacritics. These are configurations and pluggable analyzers, owned centrally with locale review.
- **Shared multilingual models**: a multilingual encoder for semantic retrieval and query classification, and a multilingual LLM used offline for annotation, rewrite generation and attribute extraction, distilled into serving models. Cross-lingual transfer means a query classifier trained mostly on high-resource markets works acceptably in new ones on day one, then improves with local data.
- **Log-driven components that start from priors**: spellers start from a character-level model trained on the catalog and public text, then adapt as logs arrive; rewrite tables start from LLM-generated candidates validated by raters.

**Data and evaluation: the critical path.** Every market needs a judged evaluation set before launch, otherwise you are flying blind. Build a labeling programme with native raters per language (a small core pool), calibrated LLM judges validated against those raters per language, and shared guidelines translated and localized. Budget it explicitly: for example, a launch set of a few thousand judged queries per market, refreshed quarterly. LLM judges are weaker in low-resource languages, so the human-agreement check is mandatory per locale.

**Launch playbook.** Standardize a market launch: configuration of analyzers, catalog-based bootstrap, evaluation set, quality gate (must meet a floor relative to the median existing market on the judged set), then a post-launch learning period where log-based components switch on as volume allows.

**Organization.**

- A central query understanding platform team owning models, infrastructure, the launch playbook and evaluation tooling.
- Locale quality pods (one or two people per language cluster, often linguists or analysts plus an engineer) owning the judged sets, locale configuration and escalation of failures. They do not maintain separate models.
- Existing local teams migrate their best ideas into the platform; their stacks are retired market by market, with parity gates. Expect resistance; frame it as moving them from maintenance to higher-leverage quality work.

**Measures of success.**

- Quality floor: every market's judged relevance within a set margin of the best markets, reported per market.
- Time-to-quality: weeks from launch to hitting the floor; should shrink with each wave.
- Marginal cost per market: people and compute; should be a fraction of today's per-market cost.
- Business outcomes: search conversion and null-result rate per market.

**Risks.** Over-centralization that ignores real linguistic differences (mitigated by locale veto on quality gates); multilingual models underperforming on scripts underrepresented in pretraining (budget for targeted fine-tuning data); regulatory differences in data use per market, which constrain log mining and must be designed in from the start.

</details>

**Follow-ups:**

- Which component would you still allow to be fully market-specific? (Tokenization and morphology, and curated head-query fixes; everything learned should be shared.)
- How would you sequence the 34 new markets? (By business value and by language-family overlap with existing markets to maximize transfer.)

**Red flags:**

- Proposes replicating the current per-market stacks
- Launches markets without judged evaluation sets
- Assumes LLM judges are equally reliable in every language

## Case study / design exercise

**Prompt.** A grocery and household delivery app (20M monthly users, 150k SKUs per city, catalogs differ by city and store) has search that users describe as "dumb". Design the query understanding and relevance program to fix it within a year.

**Constraints and numbers.**

- 30M searches per day; p99 search latency budget 200 ms, of which QU may use 25 ms.
- Queries: 35% contain misspellings or regional names ("capsicum" vs "bell pepper"), 20% are recipe- or need-based ("pasta dinner", "baby rash"), 10% return null results, often because the item is out of stock locally.
- Catalog: titles from suppliers, inconsistent units and pack sizes; no reliable product type field.
- No existing human relevance labels.

**Expected phases (30-45 min).**

1. Diagnose with query log analysis and a first labeled sample (5 min).
2. QU pipeline: normalization, spelling with regional synonyms, product-type tagging, category, need-based intent (10 min).
3. Catalog enrichment and matching with local inventory (7 min).
4. Null-result recovery and substitutes (5 min).
5. Relevance program: guidelines, labeling, LLM judges, metrics and dashboards (8 min).
6. Roadmap and staffing (5 min).

| Area | Meets bar (Staff) | Exceeds bar (Principal) |
|---|---|---|
| Diagnosis | Segments queries by failure type with numbers | Converts diagnosis into a prioritized roadmap tied to measurable segment metrics |
| QU | Spelling with log-based LM, synonyms, product-type tagger | Offline LLM-generated structured representations cached, distilled online model, regional vocabulary handled systematically |
| Catalog and inventory | Attribute extraction, unit normalization, local availability | Substitute graph with relevance grades, inventory-aware retrieval architecture |
| Relevance program | ESCI-like guidelines, agreement measured, NDCG and defect rate | LLM judges validated per segment, per-launch gates, cumulative relevance budget |
| Execution | Sensible phasing | Staffing, cost model, and governance that will survive the first year |

<details markdown="1">
<summary>Reference solution sketch</summary>

**Diagnosis.** Sample 2,000 queries stratified by frequency and outcome (null, reformulated, abandoned, purchased). Label failure types. Expect clusters: regional vocabulary, misspellings, need-based queries, out-of-stock nulls, wrong product type (searching "milk" shows milk chocolate).

**Guidelines and labels first.** Grocery-specific ESCI: Exact (right product, any brand unless brand specified), Substitute (would satisfy the need: different brand or size), Complement (pasta sauce for "pasta"), Irrelevant. Edge cases: "milk" vs flavored milk vs milk chocolate; pack sizes; dietary constraints (lactose-free requested). Two raters per item, measure weighted kappa, iterate guidelines until stable. Calibrate an LLM judge on the expert gold set and validate per segment.

**QU.** Normalization with unit canonicalization; spelling via noisy channel with query-log LM per region and error model from reformulations; regional synonym dictionary mined from co-purchase and reformulations ("capsicum" with "bell pepper", "coriander" with "cilantro"), context-conditioned. Product-type tagger trained on catalog-derived weak labels plus human corrections — product type is the single most important hard constraint in grocery. Need-based intent: an offline LLM maps recipe/need queries to product-type lists ("pasta dinner" to pasta, sauce, parmesan), cached for recurring queries and shown as a grouped result page.

**Catalog.** LLM extraction of product type, brand, size, unit, dietary attributes from supplier titles; normalization; confidence stored. Substitute graph: items sharing product type and similar attributes, with relevance grade from co-purchase and substitution acceptance data.

**Matching and inventory.** Retrieval restricted to the user's store availability via filter at retrieval time (per-store availability bitmap). Ranking uses product-type match as a hard constraint, attributes as soft, plus personalization by past purchases (strong in grocery: repeat purchases).

**Nulls.** Out-of-stock: show labeled substitutes ("X is unavailable; similar items"); misspelling: aggressive correction for nulls; relaxation ladder.

**Metrics.** Defect rate per segment (regional, misspelled, need-based, head), null rate, successful search sessions (add-to-cart), reformulation rate; weekly LLM-judged, monthly human audits; launch gates.

**Roadmap and team.** Q1: labels, dashboards, spelling and synonyms (quick wins on 35% of queries). Q2: product-type tagger and catalog enrichment. Q3: need-based queries and substitutes. Q4: distilled online QU model, personalization. Team: about 12 engineers plus an evaluation lead and a vendor rater pool.

</details>

## Rapid-fire round

1. Noisy-channel decomposition for spelling?
2. Best free source of training data for a spelling error model?
3. Cohen's kappa formula?
4. When prefer Krippendorff's alpha?
5. Rocchio's three terms?
6. Why keep the original query when rewriting?
7. Autocomplete lookup complexity with top-k cached per node?
8. ESCI labels?
9. Two biases of LLM judges in pairwise comparisons?
10. What is good abandonment?
11. Why do traffic-weighted metrics hide tail quality?
12. Missing attribute versus mismatched attribute: how to treat?
13. What signal tells you auto-correction is wrong?
14. How do you make vertical scores comparable?
15. NDCG gain function for graded labels?

<details markdown="1">
<summary>Answers</summary>

1. $\hat c = \arg\max_c P(q \mid c)\,P(c)$.
2. Reformulation pairs from query logs (user retypes a query after poor results).
3. $\kappa = (p_o - p_e)/(1 - p_e)$.
4. More than two raters, missing labels, or ordinal/interval scales needing distance-weighted disagreement.
5. Original query vector, centroid of relevant documents (positive), centroid of non-relevant documents (negative).
6. Rewrites can drift or hallucinate; additive rewrites let the ranker preserve precision.
7. $O(|p| + k)$.
8. Exact, Substitute, Complement, Irrelevant.
9. Position bias and verbosity bias (also leniency, self-preference).
10. The user's need was satisfied on the results page without a click (e.g. an answer box).
11. The head dominates traffic, so large tail changes barely move the average.
12. Missing is uncertain (use a confidence-weighted prior); only confirmed mismatches should filter or penalize hard.
13. High rate of "search instead for the original" clicks for that correction.
14. Calibrate each vertical's score to a common utility, such as probability of satisfaction at a reference position.
15. $2^{g} - 1$, discounted by $\log_2(i + 1)$.

</details>

## Preparation notes for candidates

- **Read real query logs** if you have access, or public datasets (the Shopping Queries Dataset with ESCI labels, MS MARCO queries). Classify a few hundred queries by failure mode by hand; it changes how you answer every question.
- **Always pair a QU component with a decision policy and a fallback.** "We classify the category" is incomplete; "we boost by confidence, filter only above 0.95 on unambiguous queries, and the ranker can override" is Staff-level.
- **Be fluent in evaluation mechanics:** kappa by hand, NDCG by hand, stratified sampling and reweighting, interleaving, and LLM-judge validation at the system level.
- **Segment everything** (head/torso/tail, category, locale). Interviewers listen for it.
- **Practice the relevance-versus-engagement argument** in both directions; strong candidates can say when the human guidelines are wrong.
- **Build:** a noisy-channel spell checker on a query log sample, a trie autocomplete with learned re-ranking, and an LLM-judge validation notebook against a small labeled set.
- **Traps:** hard filters on classifier output, rewriting that replaces the query, and reporting only traffic-weighted metrics.

## Further reading

- Manning, Raghavan, Schütze, 2008, *Introduction to Information Retrieval* (book) — query expansion, Rocchio, evaluation fundamentals.
- Brill and Moore, 2000, *An Improved Error Model for Noisy Channel Spelling Correction* — substring edit error models.
- Broder, 2002, *A Taxonomy of Web Search* — navigational, informational, transactional intents.
- Lavrenko and Croft, 2001, *Relevance-Based Language Models* — the relevance model behind RM3 expansion.
- Arguello, Diaz, Callan, Crespo, 2009, *Sources of Evidence for Vertical Selection* — vertical selection in aggregated search.
- Järvelin and Kekäläinen, 2002, *Cumulated Gain-Based Evaluation of IR Techniques* — DCG and NDCG.
- Krippendorff, *Content Analysis: An Introduction to Its Methodology* (book) — Krippendorff's alpha.
- Reddy et al., 2022, *Shopping Queries Dataset: A Large-Scale ESCI Benchmark for Improving Product Search* — e-commerce relevance labels.
- Thomas, Spielman, Craswell, Mitra, 2023, *Large Language Models Can Accurately Predict Searcher Preferences* — LLM relevance labeling in practice.
- Zheng et al., 2023, *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena* — catalog of LLM judge biases (position, verbosity, self-enhancement).
- Gao et al., 2022, *Precise Zero-Shot Dense Retrieval without Relevance Labels* — HyDE, generating hypothetical documents for retrieval.
- Wang, Yang, Wei, 2023, *Query2doc: Query Expansion with Large Language Models* — LLM-based expansion.
- Chapelle, Joachims, Radlinski, Yue, 2012, *Large-Scale Validation and Analysis of Interleaved Search Evaluation* — interleaving for online evaluation.

[Contents](../README.md) | [Previous: Computational advertising](./15_computational_advertising.md) | [Next: Transformers and LLM internals](./17_transformers_and_llm_internals.md)
