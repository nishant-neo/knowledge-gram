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

This primer covers how a search engine understands what a user typed and how it decides, measures and protects relevance. It follows a query on its journey: first through query understanding (cleaning, spelling, entities, intent, rewriting, autocomplete), then through the questions of what "relevant" means and how humans and LLMs judge it, and finally through the system-level concerns of semantic matching, personalization, empty results, traffic segments, e-commerce and vertical search, and metrics. Each section starts with the idea in one sentence, builds intuition with a small example, and only then introduces formulas, with every symbol defined where it appears.

### 1. The query understanding pipeline

**The idea in one sentence.** Query understanding (QU) is a chain of small steps that turns a messy typed string into a structured query plus a set of confidence-scored features that retrieval and ranking can use.

**Building intuition.** Imagine a user types "Aple  wach band 41mm". Before any document is fetched, the system has to lower-case it and fix the spacing, notice that "aple" probably means "apple" and "wach" means "watch", recognise that "apple" here is a brand and "41mm" is a size, decide that this is a shopping query in the watch-accessories category, and perhaps add "strap" as an alternative to "band". Each of those steps is a separate component, and each one can be wrong.

The diagram below shows the standard order of stages.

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

**Every stage emits two things.** Each stage outputs both a transformed query and **features with confidences**. For our example, the spelling stage might emit "apple watch band 41mm" with confidence 0.93, and the tagger might emit brand = Apple with confidence 0.88 and size = 41mm with confidence 0.97.

**The key architectural principle.** Downstream stages should be able to *see* upstream confidence, and any hard decision (for example auto-correcting the spelling, or filtering results to one category) must be reversible by the ranker or by a fallback. A hard decision is one that throws information away: if you replace the query or filter out a category, later stages can no longer recover the original intent. Most QU incidents come from a hard decision made with high confidence on the wrong segment. A typical example is a spelling corrector that confidently "fixes" a new brand name into a common word, after which no later stage can find the brand's products.

The diagram below contrasts a brittle pipeline with a robust one.

```mermaid
flowchart TD
  subgraph Brittle
    A1[Spell corrector rewrites query] --> B1[Original query discarded]
    B1 --> C1[Wrong rewrite cannot be undone]
  end
  subgraph Robust
    A2[Spell corrector proposes rewrite with confidence] --> B2[Retrieve for original and rewrite]
    B2 --> C2[Ranker sees confidence as a feature]
    C2 --> D2[Bad rewrite is outranked]
  end
```

**Latency budget.** QU typically gets 10-30 ms of a 100-300 ms total search budget. That is tight for anything model-heavy. The standard trick exploits the shape of query traffic. Query frequency is highly skewed, so the **head** (the most frequent queries) covers a large share of traffic with relatively few distinct queries. Those head queries can be served from a precomputed QU cache, leaving the expensive models for the **torso** (medium-frequency queries) and the **tail** (rare queries). Section 14 covers these segments in detail.

**A worked example of the budget.** Suppose the search budget is 200 ms and QU gets 20 ms. If a cache of the top one million queries covers 60% of traffic, then 60% of requests pay roughly 1 ms for a cache lookup. Only the remaining 40% run the full model stack. The average QU cost becomes about $0.6 \times 1 + 0.4 \times 20 = 8.6$ ms, and the expensive models only need to handle 40% of the query volume, which cuts their serving fleet by more than half.

**Why it matters in practice.** When debugging a bad search result, the first question is often "what did QU do to this query?" A system that logs every stage's output and confidence makes that question easy to answer; a system that only logs the final structured query does not.

### 2. Normalization

**The idea in one sentence.** Normalization rewrites the query into a canonical form so that strings that mean the same thing look the same, and it must do this exactly the way the index did.

**Building intuition.** Users type the same thing in many ways. "Café", "cafe", "CAFE" and "ｃａｆｅ" (full-width characters from a Japanese keyboard) should usually all match the same documents. "16 oz", "16oz" and "1 lb" describe the same quantity. If the query is not cleaned up, a document indexed under "16 oz" will be missed by a user who typed "16oz".

**The standard operations.** A normalization layer typically does the following:

- **Unicode normalization (NFKC).** Unicode allows the same visible character to be encoded in several ways. NFKC ("Normalization Form Compatibility Composition") maps them to one form, for example turning full-width "ｃａｆｅ" into "cafe".
- **Case folding.** Lower-casing, done in a Unicode-aware way.
- **Diacritic handling, which must be locale-aware.** Removing accents is fine in English ("café" to "cafe") but harmful in some languages, where an accent changes the word entirely.
- **Whitespace and punctuation.** Collapsing repeated spaces, handling hyphens and apostrophes consistently.
- **Unit normalization.** "16 oz", "16oz" and "1 lb" mapped to a canonical quantity.
- **Number and size canonicalization.** For example "XL" and "extra large", or "1,000" and "1000".
- **Script transliteration.** Mapping between scripts, for example a Hindi word typed in Latin letters.
- **Tokenization consistent with the index.** The query must be split into tokens the same way documents were.

**Lemmatization versus stemming.** Both reduce words to a base form so that "running" can match "run". **Stemming** chops suffixes by rule. **Lemmatization** uses a dictionary and grammar to find the true base word. Stemming increases recall at a cost in precision, because aggressive stemmers make unrelated words collide. The classic example is "universal" and "university", which some stemmers reduce to the same stem "univers", so a query for "universal remote" can match pages about universities.

**The most common bug.** The most common bug in this layer is **inconsistency between query-time and index-time normalization**. If the indexer strips accents but the query side does not, then "café" never matches anything. If the indexer splits "16oz" into "16" and "oz" but the query side keeps it whole, then unit queries fail. These bugs are silent: nothing crashes, a slice of queries simply gets worse results.

**Why it matters in practice.** Treat normalization as part of the index contract. Version it, test it with a fixed set of tricky strings, and roll query-side and index-side changes out together.

### 3. Spelling correction: the noisy channel

**The idea in one sentence.** Spelling correction asks "which intended query is most likely, given what the user typed?", and splits that into how common the intended query is and how likely the user was to mistype it this way.

**Building intuition.** Think of the keyboard as a noisy telephone line. The user meant to send a clean message $c$, but the channel (fast typing, unfamiliar words, phone keyboards) corrupted it into the observed $q$. To recover $c$, we weigh two things: how plausible $c$ is as a search query on its own, and how plausible it is that $c$ got corrupted into $q$.

**The formula.** Given observed query $q$, find the intended query $c$:

$$
\hat c = \arg\max_c P(c \mid q) = \arg\max_c P(q \mid c)\, P(c)
$$

Here $\hat c$ is the chosen correction, $P(c)$ is the **language model**: the prior probability that someone searches for $c$, and $P(q \mid c)$ is the **error model**: the probability that a user intending $c$ types $q$. The second equality is Bayes' rule, $P(c \mid q) = P(q \mid c) P(c) / P(q)$, with the denominator $P(q)$ dropped because it is the same for every candidate.

**A worked example.** The user types "aple". Consider three candidates, including leaving it alone:

| Candidate $c$ | $P(c)$ | $P(q \mid c)$ | Product |
| --- | --- | --- | --- |
| apple | $10^{-3}$ | 0.01 | $10^{-5}$ |
| ample | $10^{-5}$ | 0.02 | $2 \times 10^{-7}$ |
| aple (no change) | $10^{-7}$ | 0.95 | $9.5 \times 10^{-8}$ |

"ample" has a slightly higher error-model score (one deleted letter in a less common spot), but "apple" is searched one hundred times more often, so it wins by a factor of 50. The no-change option has a very high $P(q \mid q)$, because most typed queries are typed correctly, but "aple" is almost never a real query, so its prior is tiny. The margin between the best correction and leaving the query alone is $\log(10^{-5}) - \log(9.5 \times 10^{-8}) = \ln(105) \approx 4.7$ in natural log, a large margin.

**The language model $P(c)$.** It is built from query logs, which is better than generic text because it captures what people actually search for. It is typically an n-gram or neural language model over queries, smoothed so unseen queries do not get zero probability. For e-commerce, also weight by successful sessions, so a popular-but-failing misspelling does not become the "correct" form. If thousands of people type "iphone chager" and all of them then retype, raw frequency would make "chager" look legitimate; success weighting prevents that.

**The error model $P(q \mid c)$.** It is edit-based with learned substitution costs. Brill and Moore (2000) generalized edits to substrings, so "ph" to "f" is a single cheap edit rather than a deletion plus a substitution. Other signals are keyboard adjacency ("s" next to "a") and phonetic similarity. The error model is best learned from **reformulation pairs** in logs: a user types $q$, gets poor results, immediately retypes $c$ and clicks. Those pairs are free, plentiful, labelled examples of real typos.

**Candidate generation.** Scoring every dictionary word is too slow, so first generate a short list:

- **Single terms:** all candidates within edit distance 2 via a deletion index (SymSpell-style: precompute deletions of dictionary terms, then look up deletions of the query term; two strings within the edit distance share a common deletion) or via BK-trees, a tree structure that prunes the search using the triangle inequality of edit distance.
- **Multi-word queries:** beam search over token-level corrections, with the language model scoring the context. This is how "aple watch" becomes "apple watch" and not "ample watch": "apple watch" is a far more likely pair of words.

**The decision policy.** Finding the best candidate is half the job; deciding what to do with it is the other half. Compare $\log P(c \mid q) - \log P(q \mid q)$ against thresholds. Here $\log P(q \mid q)$ stands for the score of leaving the query unchanged.

The diagram below shows the decision tree.

```mermaid
flowchart TD
  A[Best candidate and margin over original] --> B[Compare margin]
  B -->|high and results for correction are good| C[Auto-correct, offer search instead for original]
  B -->|medium| D[Show did you mean suggestion]
  B -->|low| E[Leave query alone]
  A --> F[Entity allowlist check]
  F -->|query is a known brand or model| E
```

A further option is to **blend**: retrieve for both the original and the correction, and merge the results.

**Protect entities.** Brand names, model numbers and new product names look like misspellings to a lexicon built from yesterday's logs. "Pixel" was once a rare word. Use an **entity allowlist fed by the catalog**, so anything the catalog knows about is never "corrected" away.

**Modern systems.** Modern systems add a sequence-to-sequence (seq2seq) or LLM corrector trained on reformulation pairs, which handles context and odd errors well. They still keep the noisy-channel framing for the decision and its confidence, because a calibrated margin is what drives the auto-correct versus "did you mean" choice.

### 4. Segmentation, tagging and entity linking

**The idea in one sentence.** After spelling is fixed, the system splits the query into meaningful phrases, labels what each phrase is (brand, size, place), and links each phrase to a specific known entity.

**Building intuition.** Take "new york times square hotels". Read word by word, it is ambiguous: is it about the newspaper "New York Times"? Splitting it correctly, as [new york] [times square] [hotels], immediately tells the system that this is a hotel search in a particular part of New York.

**Segmentation.** Segmentation groups words into phrases. Methods range from **mutual information on query logs** (if "times" and "square" appear together far more often than chance, they form a phrase) to **supervised sequence labeling**, where a model labels each token as beginning or continuing a segment. In CJK languages (Chinese, Japanese, Korean), text has no spaces between words, so word segmentation is a prerequisite to everything else.

**Query tagging (named entity recognition, NER).** Tagging assigns a type to each segment. In e-commerce, the important entity types are brand, product type, color, size, material, gender and model. For "nike air max mens black size 10", a tagger should output brand = nike, model = air max, gender = mens, color = black, size = 10.

Taggers are sequence models: historically BiLSTM-CRF (a bidirectional recurrent network with a conditional random field on top to enforce consistent label sequences), and now transformer encoders. They are trained on labels derived from **catalog matches** plus human annotation. Catalog matching is a form of **distant supervision**: if a query word matches a brand name in the catalog, label it as a brand. Distant supervision is cheap but noisy: "apple" in "apple juice" is not the brand.

**Entity linking.** Tagging says "this is a brand"; linking says "this is *that* brand, entity number 4711 in our knowledge base". The pipeline has three steps.

1. **Candidate generation** via an **alias table**: a map from surface strings to entities. Each candidate gets a **commonness** prior $P(e \mid \text{mention})$, the fraction of times this mention refers to entity $e$, estimated from anchor text (the words people use when linking to the entity's page) or from clicks.
2. **Disambiguation** using context: the other query tokens and the user's locale.
3. A **NIL option**, meaning "this mention refers to nothing in our knowledge base", so the system does not force a wrong link.

**A worked example.** Suppose for the mention "jaguar" the alias table gives commonness: car brand 0.6, animal 0.3, a band 0.1. With no context, link to the car brand. For "jaguar xf price", the token "xf" (a car model) pushes strongly to the car brand. For "jaguar habitat rainforest", the context pushes to the animal despite its lower prior. Commonness alone is a strong baseline, often right most of the time; context fixes the rest.

### 5. Intent classification and query categorization

**The idea in one sentence.** Intent classification decides what *kind* of need a query expresses, and categorization decides *where in the product taxonomy* it belongs, so that retrieval and presentation can adapt.

**Building intuition.** "facebook" means "take me to a site". "how do vaccines work" means "teach me something". "buy running shoes" means "I want to complete a purchase". These need different result pages. Broder (2002) captured this with three classes of web queries: **navigational** (reach a specific site), **informational** (learn something) and **transactional** (do something, such as buy or download).

**Modern intents.** Modern engines classify into many more dimensions, each triggering different retrieval or presentation:

- **Vertical intents:** shopping, local, news, images, video.
- **Freshness need:** does the query want recent content ("election results")?
- **Question-answering need:** should a direct answer be shown?
- **Sensitive categories:** medical, adult, self-harm, which trigger safety policies.

**E-commerce query categorization.** This maps a query to nodes in a product taxonomy, often with thousands of leaf categories.

- **Labels come mainly from behavior.** For each query, take the distribution of categories of clicked and purchased items, smooth it, and threshold it. Humans label the tail and audit the results.
- **It is multi-label.** "charger" spans many categories (phone, laptop, camera, car).
- **It is hierarchical.** Predict at multiple levels (Electronics, then Phone accessories, then Phone cases), and **back off to a parent** when leaf confidence is low.

**A worked example.** For "iphone case", suppose purchases fall into Phone cases 70%, Phones 20% and Screen protectors 10%. A behavior-trained classifier would correctly put Phone cases first. A text-only classifier may instead see "iphone", which dominates its training data, and output Phones. If that prediction is used as a **hard filter**, every case disappears from the results. This is the classic failure.

**How to use it.** Use categorization as a **boost or soft filter** whose strength depends on confidence, and rarely as a hard filter. In practice, high leaf confidence gives a strong boost to the leaf category; low leaf confidence but high parent confidence backs off to boosting the parent; and low confidence everywhere sends no category signal, leaving the decision to the ranker.

**How to measure it.** Measure precision and recall per taxonomy level, and, more importantly, by the downstream effect on the relevance of results. A classifier with slightly higher accuracy can still hurt search if its mistakes land on high-traffic queries.

### 6. Query rewriting and expansion

**The idea in one sentence.** Rewriting and expansion add alternative words or whole alternative queries so that documents written in different vocabulary can still be found, without drifting away from what the user meant.

**Building intuition.** A user searches "cheap laptop bag". A great product is titled "inexpensive notebook sleeve". Lexical matching finds no overlap. This is the **vocabulary gap** between queries and documents. Rewriting closes it by adding "inexpensive" and "notebook" as alternatives. The danger is **drift**: if the system also adds "fruit" because "apple" sometimes co-occurs with it, the results stop matching the intent.

**Synonyms and rewrites mined from logs.** Three common sources:

- **Co-click:** two queries whose users click the same items are probably related.
- **Session reformulations:** a user who searches "tv stand" and then "television stand" in the same session is telling you they are interchangeable.
- **Translation-style models** trained on (query, clicked title) pairs, which learn to "translate" query words into document words.

Rewrites are **context-sensitive**:

| Rewrite | Verdict | Why |
| --- | --- | --- |
| "cheap" to "inexpensive" | Safe | Same meaning almost everywhere |
| "apple" to "fruit" | Unsafe | Breaks the brand meaning |
| "tv" to "television" | Safe | Same meaning |
| "tv stand" to "television stand" | Redundant | Adds cost, little recall |

**The precision guard.** Accept a rewrite only if the results overlap with the original query's results, or if offline relevance holds on labeled data.

**Pseudo-relevance feedback (PRF).** PRF assumes the top few results of the original query are relevant, learns from them which other words matter, and searches again. In the vector space model this is **Rocchio's formula**:

$$
\vec q' = \alpha\,\vec q + \frac{\beta}{|D_r|}\sum_{d \in D_r} \vec d - \frac{\gamma}{|D_n|}\sum_{d \in D_n} \vec d
$$

Here $\vec q$ is the original query vector (one weight per term), $\vec q'$ is the expanded query, $D_r$ is the set of documents treated as relevant and $D_n$ the set treated as non-relevant, $|D_r|$ and $|D_n|$ are their sizes, $\vec d$ is a document vector, and $\alpha$, $\beta$, $\gamma$ are weights controlling how much the original query, the relevant centroid and the non-relevant centroid count. In PRF, the top-$k$ results are assumed relevant and form $D_r$; there are usually no explicit negatives, so $\gamma$ is often 0.

**A worked example.** Use three terms in the order (laptop, notebook, bag). The query is "laptop", so $\vec q = (1, 0, 0)$. The top two results are $d_1 = (1, 1, 0)$ and $d_2 = (0, 1, 1)$. With $\alpha = 1$, $\beta = 0.75$, $\gamma = 0$:

- The relevant centroid is $\frac{1}{2}(d_1 + d_2) = (0.5, 1, 0.5)$.
- Scaled by $\beta$: $(0.375, 0.75, 0.375)$.
- The new query is $\vec q' = (1.375, 0.75, 0.375)$.

"notebook" now has a strong weight, which helps recall. But "bag" also crept in, only because $d_2$ happened to mention it. If the top results had been off-topic, the expansion would amplify the error. This is **query drift**.

**RM3.** In the language modeling framework, RM3 does the same job: it mixes the original query with a **relevance model** (a word distribution) estimated from the top documents.

**When PRF helps.** PRF helps recall on average but hurts when the top results are already off-topic. It is mostly used in lexical first-stage retrieval and less often in modern dense pipelines, where the embedding already captures much of the vocabulary gap.

**LLM rewriting.** A large language model can generate reformulations, expansions, or even a **pseudo-document** to embed instead of the query (as in query2doc and HyDE-style approaches: write a plausible answer, then search for documents similar to it). This is powerful for the tail and for natural-language queries such as "something to keep my coffee hot on my desk". The costs are latency (tens to hundreds of ms) and **hallucinated constraints**, where the LLM invents a brand, size or feature the user never asked for.

**The production pattern.** The diagram below shows how teams get the benefit without paying the latency or the hallucination risk on every query.

```mermaid
flowchart LR
  A[Incoming query] --> B[Head or torso]
  A --> C[Tail]
  B --> D[Offline LLM rewrite, cached]
  C --> E[Online small distilled model]
  D --> F[Retrieve with rewrites]
  E --> F
  A --> G[Retrieve with original query]
  F --> H[Union of candidates to ranker]
  G --> H
```

Run LLM rewriting **offline** for the head and torso and cache the results; run it online only for the tail, with a small distilled model; and keep the original query in the retrieval mix so that rewriting can only *add* candidates, never remove them. See [LLMs for search and recommendation](./19_llms_for_search_and_recommendation.md).

### 7. Autocomplete and typeahead

**The idea in one sentence.** Autocomplete predicts the full query from a prefix on every keystroke, so it must be extremely fast, fresh and safe, and its ranking decides which queries users end up issuing.

**Building intuition.** Every keystroke is a request. If a typical search involves five keystroke requests and the engine serves 10,000 searches per second, autocomplete faces roughly 50,000 requests per second, each needing an answer within about 50 ms or the suggestions appear after the user has already typed past them.

**Requirements.** Suggestions must arrive within ~50 ms per keystroke at very high QPS (queries per second; several requests per search), and must be relevant, fresh (trending queries surface within minutes), safe (no offensive completions), and personalized where useful.

**Candidate generation.** The core data structure is a **trie** (a prefix tree, where each node is a prefix and its children extend it by one character) or an **FST** (finite-state transducer, a compressed relative of the trie) built over normalized historical queries. The key trick is to store **top-k completions precomputed per node**. Lookup then walks down the prefix in $O(|\text{prefix}|)$ steps, where $|\text{prefix}|$ is the number of characters typed, and returns the cached top-k list without traversing the subtree below.

**The space trade-off.** Storing top-k at every node multiplies memory. As a rough illustration, 10 million nodes, each holding 10 completions as 8-byte pointers, need about $10^7 \times 10 \times 8 = 800$ MB. Storing lists only at the 1 million nodes above a frequency threshold cuts that to 80 MB; rarer prefixes compute their list on the fly. Storing pointers instead of full strings is the other standard saving.

**Robustness.** Add **fuzzy prefix matching** (edit distance 1 on the prefix) so "iphoen" still suggests iPhone queries, and **infix matching** for multi-word queries, so typing "case" can surface "iphone case".

**Ranking.** The baseline is **most popular completion (MPC)**: show the completions most frequently issued, with time decay so recent popularity counts more. A learned ranker adds features:

- prefix-completion match quality,
- freshness and trending velocity (how fast a query's frequency is growing),
- user history and session context,
- locale,
- the probability that the completion leads to a successful search.

**Metrics.** Mean reciprocal rank (MRR) of the eventually issued query (if the query the user finally ran was suggested at position 2, that keystroke scores $1/2$), keystrokes saved, and downstream search success.

**Safety and quality.** Autocomplete *puts words in the user's mouth*, so its mistakes are especially damaging. Use blocklists plus classifiers for offensive, defamatory or dangerous completions; suppress completions that lead to null results; and run manipulation detection against coordinated query injection, where groups issue a query repeatedly to push it into completions.

### 8. Relevance versus engagement

**The idea in one sentence.** Relevance is whether a result truly satisfies the need; engagement is what users click or buy; they are related but not the same, and optimizing only engagement drifts toward attractive irrelevance.

**Building intuition.** For the query "laptop charger for dell xps", a cheap phone charger with a dramatic photo and a "70% off" badge may get many clicks. It is not relevant: it does not fit the laptop. A careful human judge would mark it Irrelevant; a click log would mark it a success.

**Definitions.** **Relevance** is whether a result satisfies the information need as judged by a careful human. **Engagement** is what users click, buy or dwell on. They correlate but diverge systematically. Clickbait titles, attractive images, popular items, price-sorted bargains and position bias all raise engagement without raising relevance. **Position bias** means items shown higher get more clicks simply because they are seen first. Engagement labels are also biased by what was shown: you can only click what the system displayed (see [Learning to rank](./10_learning_to_rank.md)).

**How mature engines combine them.** They use **relevance as a constraint or a strong component**: a relevance model trained on human labels serves both as a ranking feature and as a guardrail. They use **engagement as the optimization target within relevant results**.

The diagram below shows the cause-and-effect chain of click-only training and the fix.

```mermaid
flowchart TD
  A[Ranker trained only on clicks] --> B[Attractive but irrelevant items rise]
  B --> C[They get more exposure and more clicks]
  C --> A
  D[Relevance model from human labels] --> E[Relevance floor removes irrelevant items]
  E --> F[Engagement optimized among relevant items]
  G[Human-judged metrics in launch criteria] --> F
```

A ranker trained purely on clicks will drift toward attractive irrelevance, and the feedback loop makes it worse over time. The fix is a **relevance floor** plus **offline human-judged metrics in launch criteria**, so no launch can trade relevance away for clicks unnoticed.

### 9. Human relevance labeling

**The idea in one sentence.** Human relevance labels are the ground truth for search quality, and they are only trustworthy if the scale, the guidelines, the rater process and the sampling are all designed carefully.

**Building intuition.** Show the query "iphone 15 case" and the result "iphone 14 case" to two raters. One says "Bad, wrong model"; the other says "Fair, it is close". Neither is careless: the guideline simply never said what to do with a different but similar model. Most labeling quality problems look like this.

**Scales.** Relevance is usually graded, typically on 4-5 levels. For web search a common scale is Perfect, Excellent, Good, Fair, Bad. For e-commerce, the **ESCI** scheme from Reddy et al. (2022), *Shopping Queries Dataset*, uses four classes:

| Label | Meaning | Example for "iphone 15 case" |
| --- | --- | --- |
| Exact | Matches all requirements | An iPhone 15 case |
| Substitute | Not exact but could serve instead | A universal phone pouch |
| Complement | Goes with the product, not the product | An iPhone 15 screen protector |
| Irrelevant | Does not fit | A laptop sleeve |

**Guidelines must define edge cases with examples.** Common edge cases: wrong size, wrong color, a different but compatible model, accessories for the queried product, out-of-stock items, and locale.

**Process.** A reliable labeling operation has:

- trained raters and qualification tests before they start;
- **gold questions** (items with known answers) mixed in for quality control;
- overlapping assignments, so several raters see the same item and agreement can be measured;
- calibration sessions where raters discuss disagreements;
- an adjudication path for hard cases.

**Sampling.** Stratify queries by segment (head/torso/tail, category, locale) and results by position and source, with **known sampling weights**, so metrics can be reweighted back to real traffic. Without known weights, an oversampled tail would make overall quality look worse than users experience it.

**Agreement: Cohen's kappa.** Raw agreement overstates quality, because raters agree sometimes by pure chance. Cohen's kappa for two raters corrects for this:

$$
\kappa = \frac{p_o - p_e}{1 - p_e}
$$

Here $p_o$ is the observed agreement (fraction of items where the two raters gave the same label) and $p_e$ is the chance agreement expected from each rater's marginal label frequencies. $\kappa = 1$ is perfect agreement, $\kappa = 0$ is no better than chance.

**A worked example.** Two raters label 100 items as relevant or not. Both say relevant on 40 items, both say irrelevant on 30, rater A says relevant and B irrelevant on 20, and the reverse on 10.

- Observed agreement: $p_o = (40 + 30)/100 = 0.70$.
- Rater A says relevant 60% of the time, rater B 50%.
- Chance agreement: $p_e = 0.6 \times 0.5 + 0.4 \times 0.5 = 0.30 + 0.20 = 0.50$.
- Kappa: $\kappa = (0.70 - 0.50)/(1 - 0.50) = 0.40$.

Seventy percent raw agreement sounds good, but kappa reveals that only 40% of the possible above-chance agreement was achieved.

**Ordinal scales and many raters.** For ordinal scales, use **weighted kappa**: quadratic weights penalize distant disagreements (Perfect versus Bad) more than adjacent ones (Good versus Fair). For many raters, missing data and different measurement levels, use **Krippendorff's alpha**:

$$
\alpha = 1 - \frac{D_o}{D_e}
$$

Here $D_o$ is the observed disagreement and $D_e$ is the disagreement expected by chance.

**Interpreting the numbers.** Rough conventions place 0.6-0.8 as substantial and above 0.8 as strong, but conventions vary, and relevance tasks often achieve only 0.4-0.7. Low agreement usually means **guideline ambiguity, not bad raters**: fix the guideline before replacing people.

### 10. LLM-as-judge for relevance

**The idea in one sentence.** Large language models can grade relevance far more cheaply and quickly than humans, but they have systematic biases that must be measured and corrected against human experts.

**Building intuition.** A human labeling program might produce tens of thousands of judgments a week at considerable cost. An LLM judge can produce millions overnight. That changes what you can afford to measure: every experiment, every segment, every day. The question is whether those labels can be trusted.

**Evidence.** LLM judges can label at a fraction of human cost and latency. Thomas et al. (2023), *Large language models can accurately predict searcher preferences*, reported LLM labels comparable to or better than crowd labels, measured against gold labels, for a web search task, when prompts were carefully engineered.

**Known biases.**

| Bias | What happens |
| --- | --- |
| Position bias | In pairwise comparisons, prefers the first or the second option regardless of content |
| Verbosity bias | Judges longer documents as more relevant |
| Self-preference | Favors outputs from similar models; matters when judging LLM-generated results |
| Leniency | Grade inflation: too many high grades |
| Prompt sensitivity | Small wording changes shift grades |
| Knowledge gaps | New products, local context, niche domains |

**A worked example of swapping order.** A judge compares results A and B. Shown in order A then B, it prefers A 70% of the time. Shown in order B then A, it prefers A only 35% of the time (it prefers the first item, now B, 65% of the time). Averaging the two orders gives $(0.70 + 0.35)/2 = 0.525$: almost a tie. Without swapping, you would have reported a strong preference for A that was mostly position bias.

**Mitigations.**

- Swap orders and average.
- Calibrate the LLM's grade distribution to human gold labels per segment, which counters leniency.
- Use rubric-structured prompts with explicit criteria.
- Measure agreement with **expert** gold sets (kappa or alpha against experts, not against crowd raters).
- Periodically re-validate, because models and content change.
- Never evaluate a system with a judge that shares its model or training data without flagging the conflict.

**The current view.** The emerging consensus, still debated, is that LLM judges are good enough for *relative* comparisons at scale and for triage, while human experts remain the calibration anchor.

### 11. Semantic matching

**The idea in one sentence.** Semantic (embedding-based) retrieval fixes vocabulary mismatch but is weak on exact constraints, so the best systems let QU handle the hard constraints and semantic models handle the fuzzy intent.

**Building intuition.** Lexical matching fails on vocabulary mismatch: "sofa" will not match "couch". Dense retrieval and learned sparse retrieval close that gap; see [Lexical and learned sparse retrieval](./05_lexical_and_learned_sparse_retrieval.md), [Bi-encoders and contrastive learning](./06_bi_encoders_and_contrastive_learning.md) and [Cross-encoders, late interaction and distillation](./08_cross_encoders_late_interaction_and_distillation.md).

Now try "samsung tv 55 inch without stand under 500 dollars". An embedding model knows this is about Samsung televisions, but its vector for "55 inch" sits very close to "65 inch", it barely registers "without", and it has no notion of a price range. It may happily return a 65-inch TV with a stand for 700 dollars.

**The QU angle.** Semantic models are weakest exactly where QU is strongest: exact constraints such as model numbers, sizes, negations ("without"), and price ranges.

| Need | Semantic retrieval | QU and structured matching |
| --- | --- | --- |
| Synonyms, paraphrase | Strong | Weak |
| Vague natural-language intent | Strong | Weak |
| Model numbers, sizes | Weak | Strong |
| Negation, "without" | Weak | Strong |
| Price ranges | Weak | Strong |

**The combination.** The best systems combine them.

QU extracts hard constraints and entities; semantic retrieval handles fuzzy intent; the ranker reconciles the two.

### 12. Personalization in search

**The idea in one sentence.** Personalization uses what you know about the user to resolve ambiguity, so its strength should depend on how ambiguous the query is.

**Building intuition.** "jaguar" from a user who browses car reviews should show cars; from a user who reads about wildlife it should show the animal. "python" splits between the language and the snake. "running shoes" from a user whose past purchases are size 10 and a particular brand can lean toward those. But "iphone 15 pro max 256gb" means the same thing for everyone; personalizing it can only hurt.

Personalization helps most on **ambiguous** queries and least on specific navigational ones.

**Features.** The user's past category and brand affinities, size, price sensitivity, location, and recent session queries.

**Risks.**

- **Over-personalization** on precise queries, where the user's history overrides what they explicitly asked for.
- **Privacy expectations.** Users are more sensitive about search personalization than about, say, a recommended-for-you feed, because queries can be very personal.
- **Evaluation.** Human relevance labels do not see the user, so a personalized improvement looks like noise to raters. Use online metrics, and personalized judgments where raters are given user context.

**Gating by ambiguity.** A good pattern is to gate personalization strength by a **query ambiguity score**, for example the entropy of the query's click distribution across categories:

$$
H(q) = -\sum_{k} p_k \log_2 p_k
$$

Here $p_k$ is the share of the query's clicks that land in category $k$, and $H(q)$ is measured in bits. Higher entropy means clicks are spread across categories, so the query is more ambiguous.

**A worked example.** For "jaguar", suppose clicks split cars 0.5, animals 0.3, sports team 0.2:

$$
H = -(0.5 \log_2 0.5 + 0.3 \log_2 0.3 + 0.2 \log_2 0.2) \approx 0.500 + 0.521 + 0.464 = 1.49 \text{ bits}
$$

For "iphone 15 case", with clicks 0.95 phone accessories and 0.05 phones:

$$
H = -(0.95 \log_2 0.95 + 0.05 \log_2 0.05) \approx 0.070 + 0.216 = 0.29 \text{ bits}
$$

So "jaguar" should get strong personalization and "iphone 15 case" very little.

### 13. Null and low results recovery

**The idea in one sentence.** When a query returns nothing or almost nothing, the system should walk down a recovery ladder of increasingly loose strategies and tell the user honestly what it did.

**Building intuition.** A user searches "sony wireless noise cancelling headphones red xm3". The catalog has no red XM3. A blank page loses the user. Showing random headphones without explanation loses their trust. Showing "No exact match for red; here are Sony XM3 headphones in other colors" keeps both.

**Null rate is a first-class metric.** The null rate (share of queries with zero results) should sit on the main dashboard.

**The recovery ladder.** The diagram below shows the steps in order; each runs only if the previous one still leaves too few results.

```mermaid
flowchart TD
  A[Null or low results] --> B[Spelling correction]
  B --> C[Relax constraints: drop least important terms]
  C --> D[Semantic retrieval fallback]
  D --> E[Category-level fallback]
  E --> F[Suggest related queries]
```

1. **Spelling correction.**
2. **Relax constraints** by dropping the least important terms. Term importance comes from a learned model, or from IDF (inverse document frequency, how rare a term is) combined with QU tags. **Never drop the product type**: dropping "headphones" from the example would be absurd, while dropping "red" is reasonable.
3. **Semantic retrieval fallback.**
4. **Category-level fallback**, for example "no exact matches, showing results in Headphones".
5. Finally, **suggest related queries**.

**Communicate honestly in the UI.** Users tolerate "no exact match, here are close alternatives" far better than silently irrelevant results.

**Low results too.** Queries with low results (one to five) often need the same treatment, since the few results may be poor.

### 14. Head, torso and tail

**The idea in one sentence.** Query frequency is extremely skewed, so the frequent, medium and rare queries need different strategies and must be measured separately.

**Building intuition.** Query frequency is **Zipfian**: the $r$-th most common query has frequency roughly proportional to $1/r$. A small number of **head** queries covers a large share of traffic, while the **tail** has an enormous number of unique queries, each seen rarely. As an illustration, the top 10,000 queries might cover 30% of traffic, while 40% of traffic comes from queries seen only a handful of times a month, many seen once ever.

**Strategy by segment.**

| Segment | Behavioral data | Strategy | How it is measured |
| --- | --- | --- | --- |
| Head | Rich | Precompute QU, cache results, allow editorial curation and merchandising rules, monitor each top query individually | Engagement plus per-query monitoring |
| Torso | Enough for learned models, not for memorization | Learned ranking models; most ranking-model gains show up here | Online and offline metrics |
| Tail | Little or none | Semantic retrieval, QU generalization, LLM rewriting, relaxation | Mainly human or LLM-judged relevance, since engagement is sparse |

In the head, mistakes are visible and costly: a broken result for a top query is seen by millions and screenshotted.

**Report per segment.** Evaluate and report metrics **per segment**. Traffic-weighted averages hide tail quality because the head dominates. For example, if the head is 50% of traffic with NDCG 0.90 and the tail is 20% with NDCG 0.60, a 0.10 drop in tail NDCG moves the traffic-weighted average by only 0.02, which is easy to dismiss as noise.

### 15. E-commerce search specifics

**The idea in one sentence.** Product search matches structured query attributes against structured but messy item attributes, under business constraints that must never override relevance floors.

**Building intuition.** A query for "blue cotton shirt men size L" carries four attributes. The catalog listing might have color "navy", material missing, gender in the title only, and size as one of several variants. Good e-commerce search is largely about making those two structures meet.

**Attributes.** Products have structured attributes (brand, size, color, material, price), many of which are missing or inconsistent in seller-provided data. **Attribute extraction** from titles and descriptions, using sequence tagging or LLM extraction, fills the catalog.

**Matching.** Query attributes extracted by QU are matched against item attributes. Some are **hard constraints** (size, compatibility: a size M shirt is wrong for a size L query; a charger for the wrong phone is useless). Others are **soft preferences** (color "blue" may accept navy).

**Facets.** Facets are the filters on the side of the results page (brand, price band, size). Choose which facets to show per query: those with high **information gain** over the result set (they split the results into useful groups) and high user engagement. Order the values sensibly and keep the counts accurate.

**Other specifics.**

- Inventory and availability.
- Price and promotions.
- Seller quality.
- **Variants:** group size and color variants of the same product into one result.
- **The business layer:** sponsored products and merchandising rules, which must not override relevance floors.

### 16. Federated and vertical search

**The idea in one sentence.** When an engine has several verticals, it must decide which ones to show and where, which requires putting scores from different rankers on a common scale.

**Building intuition.** For the query "eiffel tower", a web engine might show web results, an image block, a map, and a news item. For "eiffel tower height" it should show a direct answer and web results, and images matter less. Each vertical has its own ranker producing its own scores.

**Vertical selection.** The system must decide **which verticals to show and where** (Arguello et al., 2009, *Sources of Evidence for Vertical Selection*). Signals include query intent classifiers, vertical-specific query logs (is this query common in the image search box?), vertical result quality, and historical click-through on vertical blocks.

**Comparable scores.** Blending requires **comparable scores across verticals**. Raw scores from different rankers are incomparable: a web BM25-plus-model score of 12.3 and an image model score of 0.8 cannot be ordered meaningfully. The fix is to calibrate each vertical's score to a common utility, such as the probability of satisfaction. After calibration the web block might be 0.40 and the image block 0.55, and now the image block can rightly be placed higher. Then solve a **whole-page placement problem** with constraints (for example, at most one image block, news only near the top if fresh).

The diagram below shows the architecture.

```mermaid
flowchart LR
  A[Query] --> B[Vertical selection]
  B --> C[Web ranker]
  B --> D[Images ranker]
  B --> E[News ranker]
  C --> F[Calibrate to probability of satisfaction]
  D --> F
  E --> F
  F --> G[Whole-page placement with constraints]
```

**Evaluation.** Evaluate with whole-page metrics and with interleaving designed for aggregated results. Remember that position bias differs by block type: images attract attention, so an image block at position 3 can draw more eyes than a text result at position 1.

### 17. Search quality metrics and dashboards

**The idea in one sentence.** Search quality is tracked with offline metrics from human labels, online metrics from user behavior, and segmented dashboards that someone actually acts on.

**Building intuition.** Offline metrics answer "did we rank relevant things high?" using labeled data, before launch. Online metrics answer "did users succeed?" from live traffic. Neither is enough alone: offline labels miss personalization and context, and online metrics are noisy and confounded by engagement bias. See [Evaluation, metrics and the online-offline gap](./21_evaluation_metrics_and_the_online_offline_gap.md).

**Offline: NDCG.** Normalized discounted cumulative gain at cutoff $k$ is computed from graded labels:

$$
\mathrm{DCG}@k = \sum_{i=1}^{k} \frac{2^{g_i} - 1}{\log_2(i+1)}, \qquad \mathrm{NDCG}@k = \frac{\mathrm{DCG}@k}{\mathrm{IDCG}@k}
$$

Here $g_i$ is the relevance grade of the result at position $i$, the numerator $2^{g_i} - 1$ gives high grades much more credit than low ones, the denominator $\log_2(i+1)$ discounts lower positions, and $\mathrm{IDCG}@k$ is the DCG of the ideal ordering of the same results, so NDCG lies between 0 and 1.

**A worked example.** The top three results have grades $(2, 3, 0)$.

- DCG@3 $= \frac{2^2 - 1}{\log_2 2} + \frac{2^3 - 1}{\log_2 3} + 0 = \frac{3}{1} + \frac{7}{1.585} = 3 + 4.42 = 7.42$.
- The ideal order is $(3, 2, 0)$: IDCG@3 $= \frac{7}{1} + \frac{3}{1.585} = 7 + 1.89 = 8.89$.
- NDCG@3 $= 7.42 / 8.89 \approx 0.83$.

Swapping the first two results would give the perfect score of 1.

**Other offline metrics.**

- **Precision of relevant**, for example the share of the top 10 labeled Exact or Substitute.
- **Defect rates**: the share of top-k labeled Irrelevant. Leadership understands "3% of top results are irrelevant" far better than "NDCG went from 0.81 to 0.83".

**Online metrics.**

| Metric | What it captures |
| --- | --- |
| Click-through rate | Whether users click anything |
| Successful session rate | A click with long dwell, or a purchase |
| Abandonment | No click; distinguish good abandonment, where the answer was on the page, from bad |
| Reformulation rate | User had to retype, a sign of failure |
| Time to first meaningful click | Effort to find something useful |
| Null rate | Queries with no results |
| Conversion and revenue per search | Business outcome |
| Interleaving | Sensitive ranker comparisons by mixing two rankers' results in one list |

**Dashboards.** Slice by segment: head/torso/tail, category, locale, device, and new versus returning users. Track human-judged relevance weekly on a **fixed sample** (so week-over-week changes reflect the system, not the sample) plus a **fresh sample** (so new queries and products are covered). Alert on regressions of top queries individually.

**The organizational point.** A metric is useful only if someone acts on its regressions. Keep the leadership dashboard to a handful of metrics with clear owners.

### Key takeaways

- QU is a pipeline where every stage emits a transformed query *and* confidence-scored features; hard decisions must stay reversible by the ranker or a fallback, because most QU incidents are confident mistakes on the wrong segment.
- Keep query-time and index-time normalization identical; that mismatch is the most common silent bug.
- Spelling correction is a noisy channel, $P(q \mid c) P(c)$, learned from query logs and reformulation pairs; the margin over the original drives auto-correct, "did you mean" or no action, and a catalog-fed entity allowlist protects brands and new products.
- Categorization and rewriting should boost or add candidates, rarely filter or replace; keep the original query in the retrieval mix, and run expensive LLM rewriting offline for head and torso.
- Relevance (human-judged) is a constraint and guardrail; engagement is the target within relevant results. Click-only rankers drift toward attractive irrelevance.
- Human labels need clear guidelines, gold questions, agreement measures (kappa, Krippendorff's alpha) and known sampling weights; LLM judges scale labeling but must be debiased and calibrated against expert gold.
- Semantic retrieval handles fuzzy intent while QU handles exact constraints; personalization should be gated by query ambiguity; null results need an honest recovery ladder.
- Report everything per segment (head, torso, tail, category, locale): traffic-weighted averages hide the tail, and a metric matters only if an owner acts on it.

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
