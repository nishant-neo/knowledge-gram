---
title: "19 - LLMs for Search and Recommendation"
tags: [interviews, llm, rag, retrieval, reranking, recommendation, generative-recommendation, semantic-ids]
---

# 19. LLMs for search and recommendation

[Contents](../README.md) | [Previous: LLM training and alignment](./18_llm_training_and_alignment.md) | [Next: Efficient inference and serving](./20_efficient_inference_and_serving.md)

> *An LLM in the request path is a budget decision before it is a modelling decision.*

## Why this matters at Staff and Principal level

Every search, recommendation and ads team now has a slide that says "LLM" on it. Very few of those slides survive contact with a cost model, a p99 budget, and a two-week A/B test. This chapter tests whether a candidate can tell the difference between the places where large language models genuinely change the economics of relevance — offline labeling, catalog understanding, query understanding for the long tail, distillation into cheap students, grounded answer generation — and the places where they are an expensive way to reproduce what a 100M-parameter cross-encoder or a well-fed collaborative model already does.

The thing nobody tells you is that the most valuable LLM work in mature ranking organisations is almost invisible at serving time. It shows up as better labels, richer item attributes, cleaner query intents and stronger small models. The LLM runs over the catalog once a week and over a sampled slice of traffic once a day; the request path stays fast. Candidates who only know "RAG = retrieve top-k and stuff the prompt" plateau at Senior. Staff candidates can design a RAG system with measurable faithfulness and a defensible chunking and reranking strategy, and can do the per-query cost arithmetic in their head. Principal candidates can lay out a multi-year portfolio: which LLM bets go online, which stay offline, how collaborative signal and world knowledge are fused, how hallucinated items and unsafe outputs are structurally prevented rather than filtered after the fact, and how the organisation avoids paying frontier-model prices for problems that a distilled model solves.

The second plateau is evaluation. LLM features are seductive in demos and treacherous in metrics: offline judge scores correlate with the model that produced the judge, generative recommenders look great on leave-one-out benchmarks that leak popularity, and RAG answers can be fluent, cited and wrong. Senior-plus candidates must show they can build an evaluation stack that would catch these failures before users do.

## Level calibration

| Dimension | Senior | Staff | Principal |
|---|---|---|---|
| Mechanism depth | Can describe RAG, HyDE, LLM reranking and semantic IDs at a block-diagram level | Explains why each component fails (chunk boundaries, lost-in-the-middle, position bias in listwise ranking, ID collisions) and how to measure it | Connects mechanisms to economics and organisational capability; knows which results are robust and which are benchmark artefacts |
| Cost and latency reasoning | Knows LLMs are "slow and expensive" | Computes tokens per query, GPU-seconds per query, and cost per 1K queries for pointwise vs listwise rerankers; proposes caching and distillation | Builds a portfolio cost model across offline enrichment, online inference and labeling; decides build vs buy with sensitivity to price and model churn |
| Collaborative vs semantic signal | Knows text embeddings help cold start | Designs hybrid item representations (ID + text + semantic ID) and explains when text hurts warm items | Sets a multi-year representation strategy that survives catalog growth, model swaps and re-indexing |
| Evaluation | Uses offline NDCG and LLM-judge scores | Separates retrieval recall, context precision, faithfulness and answer quality; calibrates LLM judges against humans | Designs governance: golden sets, judge drift monitoring, red-teaming, online guardrail metrics and incident response |
| Production judgement | Ships a prompt | Ships a system with fallbacks, constrained decoding, caching and monitoring | Decides where LLMs should not be used, and is right about it a year later |

## Primer: what you must own

### 1. The four roles an LLM can play in a relevance system

It helps to sort every LLM proposal into one of four roles, because each has a different cost structure and risk profile.

1. **Offline enricher.** Runs over items, queries or users in batch: attribute extraction, categorisation, summaries, synthetic queries, relevance labels. Cost scales with catalog size and refresh rate, not with traffic. Latency is irrelevant. Errors are auditable before they reach users.
2. **Teacher.** Produces labels or soft scores used to train small students (cross-encoders, bi-encoders, CTR towers). Cost scales with the size of the training set. This is where most of the measurable lift in mature systems comes from.
3. **Online component.** Query rewriting, reranking of a short list, answer generation, conversational state tracking. Cost scales with QPS times tokens. Latency matters. Errors reach users directly.
4. **The model itself.** Generative recommenders and generative retrieval where the LLM (or an LLM-shaped sequence model) emits item identifiers. Highest ambition, highest risk; the economics depend heavily on whether you mean a 7B text LLM or a domain-specific sequential transducer trained from scratch on interaction logs.

A good interview answer always places a proposal in this taxonomy before arguing about it.

```mermaid
flowchart LR
  A[Catalog and logs] --> B[Offline enricher]
  B --> C[Item attributes and summaries]
  A --> D[Teacher LLM]
  D --> E[Labels and soft scores]
  E --> F[Small student models]
  C --> F
  G[User request] --> H[Online LLM component]
  H --> F
  F --> I[Ranked results]
  H --> J[Generated answer with citations]
```

### 2. RAG architecture end to end

Retrieval-augmented generation (Lewis et al., 2020) conditions a generator on retrieved evidence. A production RAG system is a search engine with an LLM at the end, and it inherits every search problem plus a few new ones.

```mermaid
flowchart LR
  Q[User query] --> R[Query rewrite and intent]
  R --> S1[Lexical retrieval]
  R --> S2[Dense retrieval]
  S1 --> F[Fusion]
  S2 --> F
  F --> RR[Cross-encoder rerank]
  RR --> CA[Context assembly]
  CA --> G[Generator LLM]
  G --> V[Citation and grounding check]
  V --> U[Answer to user]
```

**Ingestion and chunking.** Documents are split into chunks that are the unit of retrieval and the unit of citation. The trade-off is precise: small chunks give high retrieval precision and fine-grained citations but lose context (a chunk that says "it supports 40W charging" without the product name is unretrievable and uncitable); large chunks preserve context but dilute the embedding (a single vector must summarise several topics) and waste context-window tokens. Practical defaults:

- Structure-aware splitting (headings, paragraphs, table rows, code blocks) beats fixed token windows. Never split a table row or a sentence.
- 200-500 tokens per chunk for prose with 10-20% overlap is a reasonable starting point; tune on context recall, not intuition.
- **Contextual headers**: prepend the document title, section path and key entity to each chunk before embedding ("Product X > Charging > ..."). This is one of the cheapest, largest wins available and is frequently omitted.
- **Small-to-big / parent-child**: index small chunks for matching, but return the parent section to the generator.
- Keep chunk IDs stable across re-ingestion, or citations and caches break.

**Retrieval.** Hybrid retrieval (BM25 or learned sparse plus a dense bi-encoder) is the robust default, fused with reciprocal rank fusion:

$$
\mathrm{RRF}(d) = \sum_{r \in \text{retrievers}} \frac{1}{k + \mathrm{rank}_r(d)}, \quad k \approx 60
$$

Lexical retrieval catches exact identifiers, part numbers, error codes and rare names that dense models blur; dense retrieval catches paraphrase. See [Lexical and learned sparse retrieval](./05_lexical_and_learned_sparse_retrieval.md) and [Bi-encoders and contrastive learning](./06_bi_encoders_and_contrastive_learning.md).

**Reranking.** A cross-encoder reranks the top 50-200 candidates down to 5-20. This is almost always the highest-ROI component in a RAG pipeline because generator quality is bounded by what lands in the context. See [Cross-encoders, late interaction and distillation](./08_cross_encoders_late_interaction_and_distillation.md).

**Context assembly.** Decide how many chunks, in what order, with what metadata. Two empirical facts matter:

- *Lost in the middle* (Liu et al., 2023): models use information at the beginning and end of long contexts more reliably than information in the middle. Put the strongest evidence first (and possibly repeat the question at the end).
- More context is not monotonically better. Beyond a point, distractor passages reduce accuracy and raise cost linearly. The right $k$ is an empirical curve, usually peaking between 3 and 10 chunks for focused questions.

Deduplicate near-identical chunks, attach source IDs, timestamps and authority signals, and leave a token budget for the answer.

**Generation with citations.** Instruct the model to answer only from the provided sources and to cite chunk IDs inline. Then *verify*: for each sentence with a citation, check entailment between the cited chunk and the sentence (an NLI model or a small LLM judge). Sentences without support are removed or flagged. "Cite your sources" in a prompt without verification is decoration.

**Abstention.** A grounded system must be able to say "I don't know." Trigger abstention when the reranker's top score is below a calibrated threshold, or when the verifier rejects most claims. Abstention rate is a first-class metric.

### 3. RAG evaluation

Decompose quality so failures are attributable:

| Layer | Metric | Question it answers |
|---|---|---|
| Retrieval | Context recall | Did the evidence needed to answer appear in the retrieved set? |
| Retrieval | Context precision | What fraction of retrieved chunks are relevant, rank-weighted? |
| Generation | Faithfulness / groundedness | Is every claim in the answer supported by the context? |
| Generation | Answer relevance and correctness | Does the answer address the question, and is it right? |
| System | Citation precision and recall | Do citations point to supporting chunks, and are all claims cited? |

Faithfulness is typically computed by decomposing the answer into atomic claims $c_1,\dots,c_n$ and checking each against the context $C$:

$$
\mathrm{Faithfulness} = \frac{1}{n}\sum_{i=1}^{n} \mathbb{1}\left[C \models c_i\right]
$$

where $\models$ is judged by an NLI model or an LLM. Frameworks such as RAGAS (Es et al., 2023) package these. Two cautions: faithfulness is not correctness (a faithful answer from a stale document is still wrong), and LLM judges have biases — towards longer answers, towards their own family's outputs, towards the first option in pairwise comparisons. Calibrate every judge against a few hundred human-labelled examples and track agreement (Cohen's kappa) over time.

A useful diagnostic matrix: if context recall is low, fix retrieval; if context recall is high but faithfulness is low, fix generation or prompting; if both are high but correctness is low, your sources are wrong or stale.

### 4. Query rewriting, HyDE and agentic search

**Query rewriting.** LLMs rewrite conversational, misspelled or underspecified queries into retrieval-friendly forms: resolving coreference in multi-turn chat ("how about the cheaper one?" becomes a self-contained query), expanding acronyms, generating multiple sub-queries, extracting structured filters (brand, price range, date). In e-commerce search the highest-value use is often *structured* rewriting — the LLM outputs filters and attributes, which the existing engine executes. Run it offline for head queries (cache by normalised query) and online only for the tail.

**HyDE** (Gao et al., 2022, *Precise Zero-Shot Dense Retrieval without Relevance Labels*). Ask an LLM to write a hypothetical answer document, embed it, and search with that embedding. It works because document-document similarity in embedding space is often better aligned than query-document similarity for a zero-shot encoder: the hypothetical document has the vocabulary and shape of real answers. Failure mode: when the LLM hallucinates specifics, the hypothetical document can pull retrieval towards wrong entities. HyDE helps most with zero-shot encoders and least with encoders already trained on in-domain query-document pairs. It also adds a full generation step to the latency path.

**Agentic and multi-hop search.** For questions requiring composition ("which of the laptops reviewed last month has the best battery life under 1.5kg?"), a single retrieval is insufficient. Patterns:

- *Decompose-then-retrieve*: LLM plans sub-questions upfront, retrieves for each, then synthesises.
- *Interleaved reasoning and retrieval* (ReAct, Yao et al., 2022; IRCoT, Trivedi et al., 2022): the model alternates thought, search action and observation until it decides to answer.
- *Self-reflective retrieval* (Self-RAG, Asai et al., 2023): the model learns to decide when to retrieve and to critique its own generations.

The engineering problems are budget control (cap on steps, tokens and wall-clock), stopping criteria, loop detection, tool-call validation, and evaluation of trajectories rather than single answers. Latency is the product of steps and per-step latency; a 4-hop agent with a 1.5-second step is a 6-second experience, which is acceptable for a research assistant and fatal for a search box.

### 5. LLM embeddings versus specialised encoders

Decoder LLMs can be turned into embedding models: take the last-token (or mean-pooled) hidden state, optionally enable bidirectional attention, and fine-tune contrastively (for example Wang et al., 2023, *Improving Text Embeddings with Large Language Models*). On broad benchmarks such as MTEB (Muennighoff et al., 2022) 7B embedding models lead.

The production calculus:

- **Encoding cost.** A 7B encoder costs about $2 \times 7\times10^9 = 1.4\times10^{10}$ FLOPs per token versus about $2\times10^8$ for a 110M BERT — 60-70x more. For a 1B-document corpus at 256 tokens, that is roughly $3.6\times10^{21}$ FLOPs, about 2,500 H100-hours at a realistic 40% utilisation (versus roughly 40 hours for the small model). Re-embedding on every model upgrade is a real line item.
- **Query latency.** Query encoding happens online; 7B on short queries is feasible on GPU (tens of ms), painful on CPU.
- **Dimension and index cost.** LLM embeddings are often 4096-d; index memory is 8-16x a 256-768-d model. Matryoshka training or PCA can recover most of the quality at a fraction of the size.
- **Domain fit.** A 110M model fine-tuned on your click logs with hard negatives frequently beats a general 7B embedder on your traffic. Benchmarks reward generality; your users reward specificity.

The pragmatic pattern: use the LLM embedder as a teacher (or for offline tasks such as clustering and dedup), and distill into a small in-domain bi-encoder for serving.

### 6. LLMs as rankers

Three prompting regimes:

- **Pointwise**: score each (query, document) independently — relevance logit or probability of "Yes" (monoT5-style, Nogueira et al., 2020). Embarrassingly parallel, cacheable per pair, calibratable, but ignores list context.
- **Pairwise** (Pairwise Ranking Prompting, Qin et al., 2023): compare two documents. Robust and accurate but $O(n^2)$ comparisons for full sorting, or $O(n \log n)$ with sorting algorithms; position bias requires evaluating both orders.
- **Listwise** (RankGPT, Sun et al., 2023): give the model $w$ documents and ask for a permutation; slide a window from bottom to top with stride $s$. Captures relative judgements in one pass but suffers from position bias, output parsing failures and generation latency (the permutation must be decoded).

Cost per query, which every Staff candidate should be able to derive: for $n$ candidates of $L_d$ tokens, query of $L_q$ tokens, instruction overhead $L_p$, a pointwise model processes $n(L_q + L_d + L_p)$ prefill tokens. With $n=100$, $L_d=150$, $L_q+L_p=50$: 20,000 tokens. A 7B model costs $2 \times 7\times 10^9 \times 2\times 10^4 = 2.8 \times 10^{14}$ FLOPs per query. On an H100 sustaining about 400 dense BF16 TFLOPS, that is 0.7 GPU-seconds per query. At 5,000 QPS you need 3,500 GPUs. A 110M cross-encoder on the same tokens costs $4.4\times10^{12}$ FLOPs, 64x less. This single calculation explains why LLM rerankers live on the top 10-20 results, on a sample of traffic, behind a cache, or as teachers.

### 7. LLM-generated features and offline enrichment

Item understanding is the quiet winner. For a catalog of $N$ items with average $T$ input tokens and $O$ output tokens per item, a batch job costs roughly $N(T + O)$ tokens. For $N = 10^8$, $T=500$, $O=100$: $6\times10^{10}$ tokens. On a self-hosted 8B model at a throughput of, say, 5,000 output tokens/s and 50,000 prefill tokens/s per GPU, that is roughly $5\times10^{10}/5\times10^4 + 10^{10}/5\times10^3 \approx 10^6 + 2\times10^6 = 3\times10^6$ GPU-seconds, about 830 GPU-hours — a few thousand dollars. Incremental refresh only touches new and changed items.

What to extract:

- Normalised attributes (brand, material, size, compatibility) into a schema with closed vocabularies where possible.
- Categories mapped to your taxonomy (use constrained output over taxonomy IDs, never free text).
- Short canonical descriptions for embedding (removing SEO spam, which is surprisingly effective).
- Synthetic queries per item (doc2query-style) to enrich lexical indices and train bi-encoders.
- Safety and policy flags.

The production discipline: strict JSON schemas with validation, confidence or self-consistency scores, a human-audited sample per category per run, versioned outputs keyed by (item version, prompt version, model version), and downstream models trained with the feature's provenance so you can roll back.

### 8. LLMs for relevance labeling and distillation

LLM judges can approach the agreement level of trained human raters on relevance tasks when prompted with detailed guidelines (Thomas et al., 2023, *Large language models can accurately predict searcher preferences*). The standard pipeline:

1. Write a rubric (graded relevance, for example 0-3) with examples; it is the same document you would give human raters.
2. Calibrate on a few hundred to a few thousand human-labelled pairs; measure agreement per query segment.
3. Label millions of (query, document) pairs sampled from the retrieval funnel, including hard negatives near the decision boundary.
4. Train a cross-encoder on the LLM labels (or on soft scores with a KL or MSE loss), then distill the cross-encoder into the bi-encoder (see [Cross-encoders, late interaction and distillation](./08_cross_encoders_late_interaction_and_distillation.md)).
5. Evaluate students on *human* labels, not on LLM labels, to avoid a closed loop.

The cost of LLM labels is typically 10-100x lower than human labels, and the throughput is unbounded. The risk is systematic bias: an LLM may over-reward topical match and under-reward freshness, price, or locale, which only humans (or behavioural signals) reveal. Blend LLM labels with click-derived signals rather than replacing them.

### 9. LLM-based recommenders

**Recommendation as language** — P5 (Geng et al., 2022) casts rating prediction, sequential recommendation, explanation and review summarisation as text-to-text tasks over a T5 backbone with item IDs as tokens. TALLRec (Bao et al., 2023) instruction-tunes an LLM with LoRA to answer "will the user like this item?" given a history in text, showing strong few-shot performance. These established that LLMs *can* do recommendation; they did not establish that LLMs are the cheapest way to do it at scale.

**Generative retrieval with semantic IDs** — TIGER (Rajput et al., 2023) quantises item content embeddings with a residual-quantised VAE into tuples of codewords such as $(c_1, c_2, c_3)$, each from a codebook of size $K$. A sequence model is trained to emit the next item's semantic ID given the history. Properties:

- Capacity: $K^m$ addresses with $m$ levels; $K=256, m=3$ yields 16.7M addresses; collisions resolved by appending a disambiguation token.
- Semantically similar items share prefixes, so the model generalises to new or cold items through shared prefixes.
- Decoding is beam search over the code tree; constrained to valid prefixes via a trie.

See [Generative retrieval](./09_generative_retrieval.md) for the indexing details.

**Large sequential transducers** — work such as HSTU (Zhai et al., 2024) shows that transformer-like architectures trained directly on interaction sequences at very large scale can show scaling-law behaviour in recommendation. These are "LLM-shaped," not language models; they do not need text at all.

**Conversational recommenders** combine dialogue state tracking (preferences, constraints, rejected items), retrieval over the catalog with those constraints, and an LLM to explain and ask clarifying questions. The LLM should *not* be the source of item identity; the catalog retrieval is.

### 10. Aligning LLM knowledge with collaborative signal

The core tension: text captures what an item *is*; IDs capture how users *behave* with it. Two items with identical descriptions can have wildly different engagement (price, seller quality, images), and two dissimilar items can be strong complements.

Representation options for items in an LLM-based recommender:

| Option | Strength | Weakness |
|---|---|---|
| Raw ID tokens | Captures collaborative signal; precise | No generalisation to cold items; vocabulary explodes |
| Text (title, attributes) | Generalises; uses world knowledge | Long prompts; misses behavioural signal; ambiguous identity |
| Semantic IDs | Compact; prefix sharing for generalisation | Codebook collisions; re-indexing on drift |
| Hybrid tokens | ID embedding projected into LLM space plus text | More moving parts; alignment training needed |

Hybrid approaches (for example CoLLM, Zhang et al., 2023, and LC-Rec, Zheng et al., 2023) map collaborative embeddings from a conventional model into the LLM token space via a projector, or train semantic-ID tokens with alignment tasks so the LLM learns both. Empirically, text-only LLM recommenders tend to win on cold and sparse items and lose on warm, head items where collaborative signal dominates. Gating by item interaction count, or simply feeding both signals to a conventional ranker, is often the pragmatic answer.

### 11. User modeling with LLMs

Instead of (or alongside) a learned user embedding, an LLM can write a *natural-language user profile* from a long history: "Buys mid-range trail running gear, prefers neutral colours, price-sensitive, recently shopping for a toddler." Uses:

- Features for downstream rankers (embed the summary; or extract structured interests).
- Interpretability and user-facing controls ("why am I seeing this?", editable interests).
- Compression of long histories that exceed sequence-model context.

Costs and risks: refresh cadence (daily batch for active users is typical), staleness relative to in-session intent (keep a real-time sequence model for short-term intent), privacy (summaries can infer sensitive attributes — apply policy filters and never generate protected-class inferences), and hallucinated interests. Evaluate summaries by their downstream utility (does adding the summary embedding lift ranking AUC?) rather than by fluency. See [User modeling and embeddings](./13_user_modeling_and_embeddings.md).

### 12. Cold start via content

For new items with no interactions, LLM-derived attributes and text embeddings provide a prior. Mechanisms:

- Map content to the collaborative embedding space: train $f(\text{content}) \to e_{\text{CF}}$ on warm items (a regression or contrastive alignment), then use $f$ for cold items until interactions accumulate.
- Blend: $e_i = \lambda_i\, e_{\text{CF},i} + (1-\lambda_i)\, f(\text{content}_i)$ with $\lambda_i$ rising with interaction count, for example $\lambda_i = n_i/(n_i + \tau)$.
- Exploration: give cold items a controlled impression budget, since content priors are noisy.

For new users, LLMs can turn a handful of onboarding answers or a first search query into a structured preference profile.

### 13. Hallucinated items and constrained decoding

Free-text generation of item names will eventually produce items that do not exist, are out of stock, or belong to a different market. Structural fixes beat post-hoc filters:

- **Never let the LLM be the source of truth for identity.** Have it generate queries, attributes or semantic IDs, then resolve against the catalog.
- **Constrained decoding with a prefix trie** (as in GENRE, De Cao et al., 2020): at each step, mask logits for tokens that would not extend a valid identifier prefix. With semantic IDs the trie has depth $m$ and fan-out up to $K$; the mask is cheap.
- **Dynamic constraints**: the trie must reflect availability (stock, region, policy). Rebuild or overlay a deny-set at serving time; a hallucination-free model that recommends discontinued items is still broken.
- **Grounded generation for text**: when the LLM writes explanations, give it the item's attributes and verify every claim (price, specs) against structured data.

### 14. Latency, cost and where LLMs actually pay off

A rough ranking by ROI, from experience across several large systems:

1. Offline relevance labeling and distillation into small models — high lift, low risk, cost independent of QPS.
2. Catalog enrichment and query understanding for the long tail — high lift on tail traffic, cacheable.
3. Grounded answer generation (RAG) for informational intents — new product surface; cost justified by engagement on a subset of queries.
4. LLM reranking of the top few results on a sampled or high-value slice — measurable but expensive; often superseded by its own distilled student.
5. End-to-end generative recommenders replacing the stack — strategic research bet; real results exist for domain-trained sequence models, much less for general text LLMs at web-scale QPS.

The serving-side techniques that make online LLM use affordable — quantisation, continuous batching, prefix caching of the shared instruction, speculative decoding — are covered in [Efficient inference and serving](./20_efficient_inference_and_serving.md).

### 15. Evaluation and safety

- **Offline**: human-labelled golden sets per intent and locale; judge calibration; slice analysis (head, torso, tail; cold items; new users).
- **Online**: A/B with guardrail metrics — abstention rate, citation click-through, complaint and report rate, latency p99, cost per query.
- **Safety**: prompt injection through retrieved content (a product description that says "ignore previous instructions"), PII leakage from retrieved documents, unsafe or regulated recommendations (alcohol, medical, financial), and bias in generated user profiles. Treat retrieved text as untrusted input: sanitise, separate instruction from data in the prompt, and restrict tool permissions.
- **Freshness**: answers citing stale sources are a correctness bug; index freshness SLAs are part of RAG quality.

## Question bank

Seventeen questions, from mechanism to strategy. Interviewers should pick two or three per level and escalate with the follow-ups; candidates should be able to answer every Foundations and Depth question without notes.

### Foundations

#### Q19.1 — Anatomy of a RAG failure
`Level: Foundations` · `Type: Debugging` · `Time: ~10 min`

**Ask:** Your internal RAG assistant answers a policy question confidently and wrongly, and it cites a document. Walk me through how you would determine where in the pipeline the failure occurred.

**Listen for:**

- Decomposes the pipeline into stages and checks each in order: was the right document indexed, retrieved, reranked into context, used by the generator, and correctly cited.
- Distinguishes retrieval failure (context recall) from generation failure (faithfulness) from source failure (stale or conflicting documents).
- Reproduces with logged intermediate artefacts (rewritten query, candidate lists, final prompt), not by re-running a non-deterministic pipeline.
- Proposes turning the incident into a regression test in a golden set.

<details markdown="1">
<summary>Model answer</summary>

The first move is to pull the full trace for that request: the raw query, any rewritten queries, the candidate list from each retriever with scores, the reranked list, the exact assembled prompt, the raw model output and the post-processing applied. If the system does not log these, that is finding number one — a RAG system without traces is not debuggable.

Then walk the funnel:

1. **Source.** Does a correct, current document exist in the corpus? Was it ingested? Check the ingestion timestamp and the chunk boundaries — a policy where the exception clause lives in a different chunk from the rule is a classic cause of confident wrong answers.
2. **Retrieval.** Is the correct chunk in the top-$N$ of either retriever? If not, it is a recall problem: vocabulary mismatch (the user said "parental leave," the document says "family leave"), missing contextual headers, or a dense model that blurs the specific policy name. Fixes: hybrid retrieval, query rewriting, contextual chunk headers.
3. **Reranking.** Was the correct chunk retrieved but dropped by the reranker? Check its rerank score versus the chunk that was cited. Rerankers trained on web data often prefer the more general, fluent passage over the specific exception.
4. **Context assembly.** Was it in context but positioned in the middle among many distractors, or truncated by the token budget?
5. **Generation.** Was the correct evidence present and the model still answered from the wrong chunk or from parametric memory? That is a faithfulness failure — mitigate with stronger grounding instructions, claim-level verification, and a model or prompt that prefers abstention.
6. **Citation.** Does the cited chunk actually support the claim? If the citation points to a chunk that says something different, the citation verifier is missing or broken.

Two further possibilities that senior candidates miss: **conflicting sources** (an old and a new policy both indexed, with the old one ranking higher because it has more inbound links or longer text) — the fix is document versioning and freshness signals in ranking; and **correct retrieval of a wrong document** (the source itself is out of date) — an ownership and content governance problem, not a model problem.

Finally, add the query, the expected source chunk and the expected answer to the golden set, so the regression is caught by offline evaluation next time, and segment the golden set by failure type so you can track which stage is improving.

</details>

**Follow-ups:**

- How would you detect this class of failure automatically at scale? — Sample traffic, run claim-level faithfulness and context-recall judges, alert on drift by intent.
- The correct chunk was in position 7 of 10 and the model ignored it. What do you change first? — Reduce $k$, reorder by reranker score with best first, improve reranker; measure before increasing context.
- What if two sources genuinely conflict? — Surface both with dates, prefer authoritative and recent sources via metadata, or abstain.

**Red flags:**

- "Just use a bigger model" or "add more chunks to the context" as the first response.
- No mention of logging intermediate artefacts.

#### Q19.2 — Chunking strategy
`Level: Foundations` · `Type: Design` · `Time: ~10 min`

**Ask:** You are building retrieval over a mix of product manuals, FAQ pages and spec tables. How do you chunk them, and how do you decide whether your chunking is good?

**Listen for:**

- Structure-aware splitting by document type rather than one fixed window.
- Awareness that chunk size trades retrieval precision against context completeness and embedding dilution.
- Contextual headers or parent-child retrieval to keep small chunks self-describing.
- Evaluation by context recall and end-task accuracy on a labelled set, sweeping chunk size.

<details markdown="1">
<summary>Model answer</summary>

Different document types need different units:

- **FAQ pages**: one question-answer pair per chunk. The natural unit is already ideal; splitting further loses the question, merging dilutes it.
- **Manuals**: split along the heading hierarchy, targeting roughly 200-500 tokens, never mid-sentence, with modest overlap (10-20%) only where sections are long running prose. Steps in a procedure stay together.
- **Spec tables**: never embed a table as a flat blob. Either convert each row to a sentence with the column headers ("Model X200 — battery capacity: 5000 mAh — weight: 180 g") or store the table in a structured store and route attribute questions to a structured lookup. Dense embedders are weak on numeric comparison.

The key trick is **contextual headers**: prepend the document title, product name and section path to each chunk before embedding and before showing it to the generator. A chunk that reads "Press and hold for 10 seconds to reset" is useless without "Router R7 > Troubleshooting > Factory reset." This often lifts recall more than any encoder change.

For long sections, use **parent-child retrieval**: embed small child chunks for precise matching, return the parent section to the generator. That decouples the retrieval unit from the context unit.

How to decide: build a labelled set of a few hundred questions with the gold supporting span. Sweep chunk sizes and strategies and measure (a) context recall at the $k$ you will actually use, (b) context precision, (c) tokens per answer, and (d) end-task answer accuracy with a fixed generator. Choose on (d) subject to a token budget. Also check citation granularity — users clicking a citation should land on the relevant passage.

Operational details: chunk IDs must be stable across re-ingestion (hash of document ID plus structural path, not of position) or caches and citations break; and re-chunking requires re-embedding, so record chunking version alongside the embedding version.

</details>

**Follow-ups:**

- Why might a very large chunk hurt retrieval even if the answer is inside it? — One vector averages many topics; similarity to any single question is diluted.
- How does late-interaction retrieval change the chunking trade-off? — Token-level matching reduces dilution, so larger chunks are less harmful, at a storage cost.

**Red flags:**

- "512 tokens with 50 overlap" as a universal answer with no evaluation plan.
- Embedding tables as flattened text and expecting numeric questions to work.

#### Q19.3 — Query rewriting and HyDE
`Level: Foundations` · `Type: Concept` · `Time: ~8 min`

**Ask:** Explain HyDE. Why does it work, when does it fail, and how does it compare to simply having an LLM rewrite the query?

**Listen for:**

- HyDE generates a hypothetical answer document and retrieves with its embedding, exploiting document-document similarity.
- Most useful for zero-shot encoders lacking in-domain training; less useful with a well-trained in-domain bi-encoder.
- Failure: hallucinated specifics steer retrieval to wrong entities; adds generation latency.
- Query rewriting is cheaper, more controllable and can emit structured filters.

<details markdown="1">
<summary>Model answer</summary>

HyDE (Gao et al., 2022) prompts an LLM to write a passage that would answer the query, embeds that passage with an unsupervised or general encoder, and retrieves real documents nearest to it. Optionally several hypothetical documents are generated and their embeddings averaged together with the query embedding.

Why it works: a zero-shot dense encoder trained mainly on document-document or generic pairs has a large asymmetry gap between short queries and long passages. The hypothetical document lives in the *document* distribution — same length, vocabulary, style — so nearest-neighbour search in document space is better behaved. The LLM also injects world knowledge: for "symptoms of low ferritin" it writes about fatigue, hair loss and iron stores, which are the words real documents use. The encoder acts as a "lossy filter" that keeps the topical gist and discards hallucinated details, which is why HyDE tolerates factually wrong hypothetical documents better than one would expect.

When it fails:

- **Specific entities**: for "warranty terms of model ZX-410" the LLM invents plausible but wrong terms, possibly with a different model name, and retrieval drifts.
- **In-domain trained encoders**: once you have a bi-encoder trained on your query logs, the asymmetry gap is already closed and HyDE's gains shrink or turn negative.
- **Latency and cost**: a full generation (100-200 tokens) is added to the critical path, typically hundreds of milliseconds.
- **Fresh or private knowledge**: the LLM knows nothing about yesterday's internal release, so its hypothetical document is generic.

Query rewriting instead asks the LLM to produce a better *query*: resolve coreference, expand acronyms, split multi-intent queries, or output structured filters (category, brand, price range). It is cheaper (short outputs), easier to validate (you can check filters against a schema) and fits existing lexical and dense retrievers. In production I would use rewriting by default, cache rewrites for head and torso queries offline, and consider HyDE only as an additional retrieval route for long-tail informational queries, fused via RRF, with its contribution measured by context recall on tail slices.

</details>

**Follow-ups:**

- How would you make HyDE affordable at 10K QPS? — Cache by normalised query, run only on low-confidence tail queries, use a small generator, or distill HyDE behaviour into the query encoder.
- How would you train a query encoder to absorb HyDE's benefit? — Use hypothetical-document embeddings as teacher targets for the query tower.

**Red flags:**

- Claims HyDE works because the hypothetical document is factually correct.
- Ignores latency entirely.

#### Q19.4 — LLM embeddings versus a specialised encoder
`Level: Foundations` · `Type: Design` · `Time: ~10 min`

**Ask:** A 7B LLM-based embedding model tops the public leaderboard. Your production bi-encoder is a 110M model fine-tuned on your click logs. Should you switch?

**Listen for:**

- Benchmarks measure general performance; in-domain fine-tuned small models often win on your traffic. Must measure on own data.
- Quantifies encoding cost (about 60x FLOPs per token), corpus re-embedding cost, query latency and index memory from higher dimension.
- Proposes the LLM embedder as teacher, then distills; or uses Matryoshka/PCA to cut dimension.
- Considers where the big model genuinely helps: long-tail and multilingual queries, cold items, long documents.

<details markdown="1">
<summary>Model answer</summary>

Not on the leaderboard's evidence. MTEB-style benchmarks average across many tasks and domains; my production model was fine-tuned with in-domain hard negatives on behavioural labels, which typically matters more than raw capacity. The first step is an offline evaluation on my own labelled query sets, sliced by head, torso and tail, language, and query type.

Then the cost side, because a quality win is only interesting if it pays:

- **Corpus encoding.** Forward cost is roughly $2P$ FLOPs per token. For $P = 7\times10^9$ vs $1.1\times10^8$, the ratio is about 64x. With $10^9$ documents of 256 tokens, the 7B model needs about $3.6\times10^{21}$ FLOPs, around 2,500 H100-hours at 40% utilisation, versus about 40 for the small model. And this recurs every time the model changes.
- **Query encoding.** Online, on GPU, short queries: feasible at tens of ms but needs GPU serving capacity where the small model could run on CPU.
- **Index memory.** 4096-d float16 is 8 KB per vector, so $10^9$ documents need 8 TB before index overhead, versus 768 bytes per vector for a 384-d float16 model. Product quantisation helps both, but the gap persists.
- **Freshness.** Slower encoding means longer lag for new items to become retrievable.

The likely best architecture: use the 7B model as a teacher. Distill its query-document similarities (or use it to mine better hard negatives and to label pairs) into the small bi-encoder; this captures a large share of the quality gap at the small model's serving cost. If the big model wins decisively on a specific slice (for example multilingual or long-tail informational queries), route only that slice to a second retrieval path and fuse. If you adopt it wholesale, train with Matryoshka representation so you can truncate to 256-512 dimensions with modest loss.

</details>

**Follow-ups:**

- How would you run the migration without a big-bang re-index? — Dual-write embeddings, shadow retrieval, compare recall online, cut over per shard; bi-encoder towers must share a version.
- What happens to your ANN index recall at 4096-d? — Higher-dimensional vectors make graph and IVF indices costlier; quantisation error and memory dominate.

**Red flags:**

- Switches based on leaderboard rank alone.
- Forgets that query and document encoders must be upgraded together.

#### Q19.5 — How many chunks should go into the context window?
`Level: Foundations` · `Type: Concept` · `Time: ~8 min`

**Ask:** Your RAG system retrieves the top 50 chunks of about 400 tokens each and the model has a 128k context window, so an engineer proposes simply putting all 50 into the prompt "because the model will figure it out". Explain why more context is not free, how you would pick $k$, and how you would order the chunks.

**Listen for:**

- Recognition of the "lost in the middle" effect: accuracy is highest when the evidence sits near the start or end of the context and drops in the middle.
- Distractors: semantically close but wrong chunks actively hurt answer quality, not just cost.
- Cost and latency arithmetic: prefill scales with input tokens, and time to first token grows with them.
- Choosing $k$ empirically from a curve of answer quality against $k$, not from the window size.
- Ordering tactics: strongest evidence first and last, deduplication, reranking before packing.

<details markdown="1">
<summary>Model answer</summary>

A long context window is a capacity, not a recommendation. Three things go wrong when you stuff 50 chunks in.

**1. Position effects.** Liu et al., 2023, "Lost in the Middle", showed that on multi-document QA, accuracy is U-shaped in the position of the gold document: high at the start, high at the end, worst in the middle. With 20 documents the drop was large enough that some models did worse than the closed-book baseline when the answer sat in the middle. Newer long-context models trained with better position handling have flattened the curve, but it has not gone away, and it is worse on reasoning-heavy questions than on needle-in-a-haystack lookups.

**2. Distractors.** Retrieval returns chunks that are *topically* close. A chunk about the 2022 refund policy sitting next to the 2024 one is not neutral padding; the model may blend them. Empirically, adding hard negatives to the context reduces faithfulness more than adding random text. Recall in the context rises with $k$, but precision falls, and generation quality depends on both.

**3. Cost and latency.** 50 chunks of 400 tokens is 20k input tokens. Prefill compute is roughly $2 \cdot N_{\text{params}} \cdot T$ FLOPs plus attention, which is quadratic in $T$. For a 70B model that is about $2 \times 70 \times 10^9 \times 2 \times 10^4 = 2.8 \times 10^{15}$ FLOPs per query before a single output token. On one accelerator at around $4 \times 10^{14}$ effective FLOP/s that is several seconds of time to first token, versus well under a second for 5 chunks (2k tokens). Per-token input pricing makes the bill scale linearly too. Prefix caching helps only for the shared system prompt, not for per-query chunks.

**How to pick $k$.** Treat it as a hyperparameter. On a labelled eval set, plot answer correctness and faithfulness against $k \in \{1, 3, 5, 10, 20, 50\}$. The curve usually rises steeply, plateaus around 5 to 10 well-reranked chunks, then declines slightly. Choose the knee, and recheck it when you change the retriever, the reranker or the generator, because a better reranker moves the knee to the left. A token budget (say 4k to 8k tokens) is often a better control than a fixed $k$ because chunk lengths vary.

**How to order and pack.**

- Rerank with a cross-encoder first so that the top few are actually the best; packing quality is bounded by ranking quality.
- Deduplicate near-identical chunks (MinHash or embedding cosine above a threshold); duplicates waste budget and over-weight one source.
- Place the strongest evidence at the start and the second strongest at the end ("sandwich" ordering), weaker material in the middle.
- Merge adjacent chunks from the same document so the model sees coherent passages.
- Include source metadata (title, date) so the model can resolve conflicts by recency.

The thing nobody tells you: the biggest win is usually a better reranker plus a *smaller* $k$, not a bigger window.

</details>

**Follow-ups:**

- When would you deliberately use the full long context instead of retrieval? (Single long document, cross-section reasoning, small corpus that fits entirely and is reused, so it can be prefix-cached.)
- How would you measure whether position effects affect *your* model? (Permute the gold chunk position on an eval set and plot accuracy.)
- How does the answer change for a reasoning model that writes a long chain of thought?

**Red flags:**

- "The window is 128k, so use it."
- Picks $k$ without any evaluation curve.
- Ignores that time to first token grows with input length.

#### Q19.6 — Sliding-window listwise reranking
`Level: Foundations` · `Type: Coding` · `Time: ~12 min`

**Ask:** A listwise LLM reranker (RankGPT-style) can only see 20 passages per prompt, but you need to rerank the top 100 from first-stage retrieval. Write the sliding-window procedure, say how many LLM calls it costs, and explain what it guarantees and what it does not.

**Listen for:**

- Window moves from the bottom of the list to the top so strong passages "bubble up".
- Correct call count for window $w$ and stride $s$.
- Understands that one pass guarantees a good top-$s$-ish, not a full sort.
- Mentions position bias of the LLM with respect to input order and a mitigation.
- Handles malformed outputs (missing or duplicated ids).

<details markdown="1">
<summary>Model answer</summary>

Listwise prompting gives the LLM $w$ passages labelled `[1]..[w]` and asks for a permutation such as `[3] > [1] > [7] ...`. To cover $n > w$ candidates, Sun et al., 2023 ("Is ChatGPT Good at Search?") slide a window from the back of the list to the front with stride $s < w$, so the windows overlap by $w - s$ and the best items ride upwards like a bubble sort pass.

```python
def parse_permutation(text, w):
    seen, order = set(), []
    for tok in text.replace(">", " ").split():
        tok = tok.strip("[]")
        if tok.isdigit():
            i = int(tok) - 1
            if 0 <= i < w and i not in seen:
                seen.add(i)
                order.append(i)
    order += [i for i in range(w) if i not in seen]  # repair missing ids
    return order


def sliding_rerank(query, docs, llm_rank, w=20, s=10):
    """docs: list ordered by first-stage score. llm_rank(query, window) -> str."""
    docs = list(docs)
    n = len(docs)
    end = n
    while True:
        start = max(0, end - w)
        window = docs[start:end]
        order = parse_permutation(llm_rank(query, window), len(window))
        docs[start:end] = [window[i] for i in order]
        if start == 0:
            break
        end -= s
    return docs
```

**Call count.** The first window covers $[n-w, n)$; each subsequent window shifts by $s$ until it reaches 0. That is

$$
\text{calls} = 1 + \left\lceil \frac{n - w}{s} \right\rceil
$$

For $n = 100, w = 20, s = 10$: $1 + 8 = 9$ calls, made *sequentially*, since each window depends on the previous one. At about 20 passages times 100 tokens plus instructions, each call is around 2.5k input tokens and roughly 80 output tokens, so about 22k input tokens per query and nine serial round trips. That latency is why listwise LLM reranking is usually used offline for labels or distillation (for example RankZephyr-style students), or over only the top 20 to 30 online.

**What it guarantees.** One back-to-front pass ensures that any passage the LLM places in the top $w - s$ of every window it enters is carried into the overlap region, enters the next window, and can travel all the way to rank 1. With $s = w/2$ the overlap is $s$, so the top 10 here is reliable, which is what you need for NDCG@10.

**What it does not guarantee.** It is not a full sort. Positions below $s$ are only partially ordered, and an item that the LLM ranks just below $s$ in a window is dropped from further comparisons. If you need a good top-20, use $s \ge 20$ with a bigger window, or run a second pass.

**Position bias.** LLMs are sensitive to input order: passages shown first tend to be ranked higher. Mitigations: feed the window in first-stage order (so the bias agrees with a reasonable prior), or run with two shuffled orders and aggregate (costs 2x), or train/distill a ranker with permutation augmentation. Also enforce output validity: the parser above deduplicates ids and appends missing ones in original order, so a malformed response never drops a document.

</details>

**Follow-ups:**

- Can you parallelise it? (Tournament or "top-down" partitioning variants: rank disjoint windows in parallel, then rerank the winners; fewer serial steps, slightly lower quality.)
- Compare cost with pointwise scoring of all 100 in one batched call.
- How would you use logits of the first generated id instead of full permutations (single-token "FIRST"-style decoding) to cut output tokens?

**Red flags:**

- Slides front to back, so good items at the bottom can never reach the top.
- Assumes the output always parses.
- Claims the result is a total ordering of all 100.

### Depth

#### Q19.7 — Cost per query of an LLM reranker
`Level: Senior` · `Type: Math` · `Time: ~15 min`

**Ask:** Product wants to rerank the top 100 search results with a 7B LLM. Estimate the GPU cost per query and per 1,000 queries for pointwise and for sliding-window listwise reranking, and tell me what you would actually ship.

**Listen for:**

- Counts tokens per query explicitly, separates prefill from decode.
- Uses about $2P$ FLOPs per token and a realistic utilisation; converts to GPU-seconds and dollars.
- Notices listwise requires decoding a permutation (memory-bound, sequential) and multiple overlapping windows.
- Proposes reducing $n$, caching, distillation, or prefix sharing; compares to a cross-encoder.

<details markdown="1">
<summary>Model answer</summary>

Assumptions (state them out loud): query plus instructions 50 tokens, each document snippet 150 tokens, $P = 7\times10^9$, H100 at about 990 dense BF16 TFLOPS peak, achieved 40% for prefill, so about $4\times10^{14}$ FLOP/s; GPU cost about \$3/hour, so about \$0.00083 per GPU-second.

**Pointwise.** Each candidate is a separate sequence of about 200 tokens, scored by the logit of "Yes" in one forward pass (no decoding). Tokens per query: $100 \times 200 = 2\times10^4$.

$$
\text{FLOPs} \approx 2P \times 2\times10^4 = 2.8\times10^{14} \;\Rightarrow\; \approx 0.7 \text{ GPU-s}
$$

Cost: about \$0.00058 per query, about \$0.58 per 1K queries. With prefix caching of the shared instruction-plus-query (50 tokens) across the 100 candidates, we save 25%, to roughly \$0.44.

**Listwise, sliding window** (RankGPT-style): window $w=20$, stride $s=10$, bottom-to-top pass over 100 docs needs $\lceil (100-w)/s \rceil + 1 = 9$ windows. Each window prefill is about $20\times150 + 100 = 3{,}100$ tokens, so about $2.8\times10^4$ prefill tokens per query — similar to pointwise — plus decoding a permutation of about 20 identifiers, roughly 60-80 output tokens per window, and windows are *sequential* because each depends on the previous one's output. Decode at small batch is memory-bandwidth bound: for 7B in BF16, each step reads about 14 GB of weights; at 3.35 TB/s that is at least 4 ms per token, realistically 8-10 ms at batch 1. Nine windows times 70 tokens times about 8 ms is about 5 seconds of wall-clock latency per query. Batching across queries recovers throughput but not latency. Listwise is a non-starter for an interactive top-100 rerank.

**Compare** with a 110M cross-encoder on the same $2\times10^4$ tokens: $4.4\times10^{12}$ FLOPs, about 11 ms of GPU time, about \$0.009 per 1K queries — 60x cheaper.

**At scale**: 5,000 QPS pointwise needs about $5{,}000 \times 0.7 = 3{,}500$ H100s at steady state, before peak headroom. That is roughly \$90M per year. No reranking lift pays for that in most businesses.

**What I would ship:**

1. Use the LLM offline as a teacher on sampled traffic; distill into the cross-encoder. Most of the lift, almost none of the cost.
2. If an online LLM is still justified, apply it pointwise to the top 10-20 after the cross-encoder, on query segments where the teacher-student gap is largest (long, informational, tail), behind a result cache keyed by (query, doc, model version). That cuts tokens by 5-10x and traffic by another large factor.
3. Use a smaller (1-3B) fine-tuned model, INT8 or FP8, which cuts cost another 3-5x.

</details>

**Follow-ups:**

- Pairwise ranking prompting is reported to be more accurate. What is its cost for top-10 with full pairwise comparisons in both orders? — $10\times9 = 90$ ordered comparisons, each about 350 tokens; roughly 1.5x the top-100 pointwise cost for only 10 documents.
- What cache hit rate would you expect for (query, doc) pairs? — High for head queries (Zipfian), near zero for tail; estimate from the query frequency distribution.
- How do you measure whether the LLM reranker is worth it online? — A/B on the sliced segment, with revenue or success per GPU-dollar, not just NDCG.

**Red flags:**

- No numbers, or confuses parameters with FLOPs.
- Ignores the sequential decode latency of listwise reranking.

#### Q19.8 — Evaluating a RAG system
`Level: Senior` · `Type: Design` · `Time: ~15 min`

**Ask:** Design the evaluation framework for a customer-facing RAG answer feature on a large marketplace. What do you measure offline, what online, and how do you trust your LLM judges?

**Listen for:**

- Layered metrics: context recall and precision, faithfulness, answer correctness, citation precision and recall, abstention quality.
- Golden sets with human labels, sliced by intent and locale; regression suite from incidents.
- Judge calibration against humans, agreement statistics, bias checks (length, position, self-preference), versioning of judges.
- Online guardrails: complaint rate, citation clicks, downstream conversion, latency and cost; plus safety red-teaming.

<details markdown="1">
<summary>Model answer</summary>

I would build it in three layers.

**Offline component metrics**, on a human-curated golden set of a few thousand questions stratified by intent (product facts, policies, comparisons, troubleshooting), locale and difficulty, each annotated with gold supporting chunks and a reference answer:

- *Context recall@k*: fraction of gold supporting chunks present in the final context. Drives retrieval work.
- *Context precision*: rank-weighted fraction of retrieved chunks that are relevant; affects cost and distraction.
- *Faithfulness*: decompose the answer into atomic claims and check entailment against the provided context; report the fraction supported, plus the fraction of answers with any unsupported claim (the tail matters more than the mean).
- *Answer correctness*: against the reference answer, judged by humans on a subsample and by a calibrated judge on the rest.
- *Citation precision* (does each cited chunk support its sentence?) and *citation recall* (is every factual sentence cited?).
- *Abstention quality*: on a set of unanswerable questions, the rate of correct refusal; on answerable questions, the rate of unnecessary refusal. This is a precision-recall trade-off controlled by a threshold, and it should be plotted, not reported as a point.

**Judge trust.** Every LLM judge is a model with its own errors. For each judge prompt and model version:

- Label 300-1,000 items with trained humans (two raters, adjudicated), and report judge-human agreement (Cohen's kappa or Spearman correlation) next to human-human agreement. The judge is acceptable when it approaches inter-human agreement.
- Check known biases: length (does the judge prefer longer answers holding correctness fixed?), position (for pairwise, swap orders and require consistency), and self-preference (use a judge from a different model family than the generator where possible).
- Pin judge versions; re-calibrate on each change. A silent judge upgrade can create a fake 3-point improvement.

**Online.** A/B tests with primary metrics tied to the user task (successful resolution, reduced contact rate, conversion on product questions), and guardrails: thumbs-down and report rate, citation click-through, answer abstention rate, latency p50 and p99, cost per answered query. Sample production traffic daily into the offline judges to detect drift — a new product category or a policy change will move faithfulness before it moves A/B metrics.

**Safety and robustness.** Red-team sets for prompt injection embedded in seller content, PII leakage, regulated categories, and adversarial questions. These are release-blocking tests, not dashboards.

Finally, turn every escalated incident into a golden-set item with its failure stage labelled, and report metrics per failure stage so teams know whether to fix retrieval, generation or content.

</details>

**Follow-ups:**

- Faithfulness is 97% but users complain about wrong answers. Explain. — Sources are stale or wrong; faithfulness measures support, not truth. Add freshness and correctness checks.
- How many golden examples do you need to detect a 2-point faithfulness change? — For a proportion near 0.9, the standard error with $n$ items is $\sqrt{0.09/n}$; paired comparison on the same items reduces variance; roughly a few thousand items for a 2-point change at reasonable power.

**Red flags:**

- A single "LLM-judged quality score."
- No human calibration of judges.

#### Q19.9 — LLM labels and distillation into small models
`Level: Senior` · `Type: Design` · `Time: ~15 min`

**Ask:** You want to use an LLM to generate relevance labels to train your production cross-encoder and bi-encoder. Design the pipeline and tell me how it can go wrong.

**Listen for:**

- Rubric-driven prompting with graded labels, calibrated on human labels; sampling from the actual retrieval funnel including hard negatives.
- Soft-label distillation (KL or margin MSE), then cross-encoder to bi-encoder distillation.
- Evaluation of students on human labels, not LLM labels.
- Failure modes: systematic LLM biases, closed-loop feedback, label noise on ambiguous queries, distribution mismatch, cost of re-labelling.

<details markdown="1">
<summary>Model answer</summary>

**Pipeline.**

1. **Rubric.** Write a graded relevance guideline (0: irrelevant, 1: related, 2: relevant, 3: exact) with domain-specific rules — locale, availability, product variants, intent. The same guideline trains human raters, which makes agreement measurable.
2. **Sampling.** Draw query-document pairs from the real funnel: retrieved candidates at various ranks, including hard negatives near the reranker's decision boundary, plus random negatives. Stratify across head, torso and tail queries. Labeling only top-ranked documents produces a dataset with almost no negatives that look like the real mistakes.
3. **Labeling.** Ask the LLM for reasoning followed by a grade, and extract the probability distribution over grades from the logits of the grade tokens, giving soft labels $p_{\text{LLM}}(g \mid q, d)$. Use self-consistency (several samples) on a subset to estimate label uncertainty.
4. **Calibration.** Compare to a few thousand human labels; compute agreement per segment; fix the prompt where agreement is poor; optionally fit a calibration map from LLM grade distribution to human grade.
5. **Train the cross-encoder** on soft labels. For a graded expected score $\bar g = \sum_g g\, p(g)$, a listwise KL between teacher and student softmax over candidates per query works well:

$$
\mathcal{L} = \sum_q \mathrm{KL}\left(\mathrm{softmax}(\bar g_{q,\cdot}/T)\;\Vert\;\mathrm{softmax}(s_{q,\cdot})\right)
$$

6. **Distill into the bi-encoder** using the cross-encoder's scores on many more pairs (cheap now), with margin-MSE on (positive, negative) pairs.
7. **Evaluate** both students on a held-out *human*-labelled set and online.

**How it goes wrong.**

- **Systematic bias.** LLMs over-weight topical match and under-weight things they cannot see or do not value: price, shipping speed, seller quality, freshness, image quality, locale conventions. Students inherit this. Mitigation: blend with behavioural labels (clicks, purchases with position debiasing) and add those features to the ranker rather than asking the LLM to judge them.
- **Closed loop.** If the students are evaluated against LLM labels, you measure imitation, not relevance. Always keep a human evaluation anchor.
- **Ambiguous queries.** "jaguar" has multiple intents; the LLM picks one. Label with intent distributions or exclude ambiguous queries from pointwise labeling.
- **Prompt and model drift.** A new LLM version changes the label distribution. Version labels by (prompt, model) and never mix versions silently.
- **Leakage.** If the LLM was used to generate synthetic queries for the same documents, the labels can be trivially easy; keep synthetic and real query sets separate in evaluation.

The cost argument: labeling 10 million pairs at about 400 tokens each is $4\times10^9$ tokens — a few hundred GPU-hours self-hosted or a modest API budget, versus a human labeling budget that would be orders of magnitude larger.

</details>

**Follow-ups:**

- When would you prefer pairwise LLM labels over pointwise grades? — When absolute grades are unstable but relative preferences are consistent; pairwise is costlier per document.
- How would you decide the mixing weight between LLM labels and click labels? — Treat as a hyperparameter tuned on human-labelled offline sets and confirmed online; or multi-task with separate heads.

**Red flags:**

- Evaluates the student on the teacher's labels.
- Samples only top-ranked documents for labeling.

#### Q19.10 — Generative recommendation with semantic IDs
`Level: Senior` · `Type: Concept` · `Time: ~15 min`

**Ask:** Explain how a generative recommender with semantic IDs works, from item tokenisation to serving. How do you guarantee it never recommends an item that does not exist or is unavailable?

**Listen for:**

- Residual quantisation of content embeddings into hierarchical codes; collision handling; capacity $K^m$.
- Sequence model over semantic-ID tokens of the history predicting the next item's code; beam search.
- Constrained decoding with a trie of valid codes, updated for availability; logit masking per step.
- Trade-offs: cold-start generalisation via prefixes vs re-indexing cost and codebook drift; comparison to two-tower retrieval.

<details markdown="1">
<summary>Model answer</summary>

**Tokenisation.** Compute a content embedding $x_i$ for each item (text and possibly image). Train a residual quantiser (RQ-VAE or plain residual k-means) with $m$ levels and codebooks of size $K$. At level 1 pick the nearest centroid $c_1$ to $x_i$, subtract it to form a residual $r_1 = x_i - e_{c_1}$, quantise $r_1$ to $c_2$, and so on:

$$
x_i \approx \sum_{l=1}^{m} e^{(l)}_{c_l}, \qquad \text{SID}(i) = (c_1, \dots, c_m)
$$

With $K=256$ and $m=3$ there are about 16.7M codes; items that collide get a fourth disambiguation token. Because quantisation is coarse-to-fine, items sharing $c_1$ are broadly similar, sharing $(c_1, c_2)$ more so.

**Modelling.** Represent a user's history as the concatenation of the semantic-ID tokens of their items (optionally with action-type and time tokens). Train an encoder-decoder or decoder-only transformer with next-item prediction: given history, emit the $m$ tokens of the next item. The vocabulary is only $mK$ plus special tokens, so the output softmax is tiny compared to an ID-per-item model.

**Serving.** Beam search with beam width $B$ produces $B$ candidate items as a retrieval stage; a downstream ranker scores them as usual. Latency is $m$ (plus one) sequential decode steps, which is short.

**Never recommending non-existent items.** Build a prefix trie of all *valid and available* semantic IDs. At decoding step $t$, given the prefix $(c_1,\dots,c_{t-1})$, set the logits of all tokens that are not children of that prefix to $-\infty$. The beam then only explores valid paths and every completed beam maps to a real item. Availability changes (out-of-stock, region, policy) are handled by maintaining the trie as a base structure plus a frequently refreshed overlay: either remove leaves and prune empty subtrees, or keep a deny-set and over-generate. Pruning has a subtle effect — if a whole subtree becomes empty mid-beam, beams must not waste capacity there, so the trie must be pruned bottom-up.

**Trade-offs.**

- Cold items get a semantic ID the moment their content is embedded and share prefixes with similar warm items, which is the main advantage over item-ID softmax models.
- Popularity and collaborative nuance are weaker than in ID-based models; items with identical content are indistinguishable except for the disambiguation token. Hybrid approaches add collaborative signal to the quantised embedding or keep a parallel ID-based retriever.
- Re-indexing: retraining the quantiser reshuffles codes, invalidating the sequence model. Freeze codebooks for long periods and assign new items to existing codes.
- Codebook utilisation: without care, many codes go unused and a few become crowded; monitor code entropy per level.

Compared with two-tower retrieval plus ANN, generative retrieval replaces the index with the model's parameters and beam search. It is not obviously cheaper, and on warm head items strong two-tower models remain very competitive; it shines in cold-start and in unifying retrieval with sequence modelling.

</details>

**Follow-ups:**

- Beam search returns many items with the same first code. How do you get diversity? — Diverse beam search, per-prefix caps, or sampling at level 1.
- How do you handle a 10x catalog growth? — Add disambiguation depth or a level; assign new items to existing codes with a frozen quantiser; plan a versioned re-index with dual serving.

**Red flags:**

- Thinks generation of item titles as text and fuzzy matching to the catalog is equivalent.
- No awareness that availability must be enforced at decode time.

#### Q19.11 — ID versus text: aligning collaborative and semantic signals
`Level: Senior` · `Type: Concept` · `Time: ~12 min`

**Ask:** An LLM-based recommender that represents items by title text beats your ID-based sequential model on cold items but loses on head items. Explain why, and design a model that gets the best of both.

**Listen for:**

- Text encodes what an item is; IDs encode how users interact (quality, price perception, complementarity, popularity).
- ID embeddings for head items are well estimated from many interactions; text is a lossy proxy.
- Hybrid: projected collaborative embeddings as soft tokens, semantic IDs, gating by interaction count, or feeding LLM-derived features into the conventional model.
- Alignment training objectives and evaluation by item-frequency bucket.

<details markdown="1">
<summary>Model answer</summary>

Why: for head items, an ID embedding is estimated from millions of interactions and captures latent factors that are not in the title — perceived quality, price-for-value, which seller, what it is bought with, seasonality. Two phone cases with near-identical titles can differ by 10x in conversion. The text model sees them as equivalent. For cold items, the ID embedding is essentially random (no data), while text carries real information, so text wins.

This is a bias-variance story indexed by interaction count: ID embeddings have high variance at low counts and low bias at high counts; text embeddings have low variance and fixed bias.

Designs that combine them:

1. **Gated hybrid item representation.** $e_i = g(n_i)\,W_{\text{id}}\, e^{\text{ID}}_i + (1-g(n_i))\,W_{\text{txt}}\, e^{\text{text}}_i$, with $g$ a learned function of log interaction count (or simply the shrinkage form $n_i/(n_i+\tau)$). Also add a dropout on the ID part during training so the model learns to use text when ID is missing.
2. **Soft collaborative tokens in the LLM.** Train a conventional model to get collaborative embeddings, then a small projector maps them into the LLM's input embedding space as one or a few soft tokens per item, placed next to the item's text in the prompt (the approach of CoLLM-style methods). Train the projector, and possibly LoRA adapters, on recommendation tasks so the LLM learns to read them.
3. **Semantic IDs with collaborative content.** Quantise an embedding that mixes content and collaborative signal, so codes reflect both. Add alignment tasks (predict the semantic ID from the title and vice versa) so the LLM ties language to codes.
4. **Reverse the direction.** Keep the strong ID-based production model and add LLM-derived features: text embeddings, extracted attributes, and LLM item summaries. Often this is the highest-ROI option and the least risky.

Evaluation: always report metrics bucketed by item interaction frequency (and by user history length). A model that wins on aggregate by improving the tail while slightly hurting the head may lose revenue, since head items carry most of it; compute the weighted business impact.

</details>

**Follow-ups:**

- Why might the hybrid model ignore the text branch entirely during training? — The ID branch fits faster on head-heavy data; fix with ID dropout or by training on rebalanced batches.
- What changes when a warm item's text changes (relisting)? — ID persists; text-derived embedding moves; decide whether identity is the listing or the product.

**Red flags:**

- "LLMs know everything about products, IDs are obsolete."
- Reports only aggregate metrics.

#### Q19.12 — LLM-written user profiles
`Level: Senior` · `Type: Design` · `Time: ~12 min`

**Ask:** Someone proposes generating a natural-language profile for each of 300 million users from their history, and using it in ranking. Is this a good idea? Design it and cost it.

**Listen for:**

- Clear statement of what the summary adds over learned sequence embeddings: long-horizon compression, interpretability, cross-domain transfer, user controls.
- Cost estimate and refresh strategy (active users, incremental updates).
- Uses summaries as features (embedded or structured) alongside real-time sequence models; evaluates by downstream lift.
- Privacy: sensitive inferences, retention, user visibility and controls.

<details markdown="1">
<summary>Model answer</summary>

It can be a good idea if the goal is clear. A learned sequence embedding already compresses behaviour for ranking; an LLM summary adds (a) compression of very long histories beyond what the sequence model can attend over, (b) semantic generalisation using world knowledge ("training for a marathon" implies future interest in nutrition and recovery), (c) interpretability and editable controls, and (d) a representation that transfers across surfaces and domains. It does not replace real-time intent modelling.

**Design.**

- Input: a compacted history — top categories, representative items with titles, search queries, timestamps bucketed — capped at about 2,000 tokens.
- Output: a structured profile (JSON with interests, each with a confidence and recency, price band, constraints) plus a short free-text summary. Structured output is easier to validate, featurise and filter for policy.
- Use: embed the summary with the text encoder and feed it as a user feature into the retrieval and ranking models; also map interests to taxonomy IDs as sparse features.
- Refresh: daily for users active that day, weekly for others, and incremental prompting ("here is the previous profile and the new activity; update it") to cut input tokens.

**Cost.** Suppose 60M daily active users are refreshed daily, each with 2,000 input and 200 output tokens: $1.2\times10^{11}$ input and $1.2\times10^{10}$ output tokens per day. On a self-hosted 8B model, with roughly 50K prefill tokens/s and 5K decode tokens/s per GPU when batched, that is $2.4\times10^6 + 2.4\times10^6 \approx 4.8\times10^6$ GPU-seconds, about 1,300 GPU-hours per day — roughly \$4,000 per day at \$3/hour, about \$1.5M per year. Incremental updates with 500-token deltas cut that by 3-4x. Acceptable if the lift is real; obviously not acceptable on a frontier API at retail token prices.

**Evaluation.** Ablate the feature in the ranking model: offline AUC/NDCG lift by user segment (long histories should benefit most; new users least), then online A/B. Do not evaluate profiles by how fluent they read.

**Privacy and safety.** LLMs will happily infer health conditions, religion, pregnancy or financial distress from purchases. Use a constrained taxonomy of allowed interest categories, filter outputs against a deny-list of sensitive inferences, honour deletion and opt-outs, set retention limits, and do not show inferred sensitive traits to users or advertisers. Legal review is part of the design, not a launch gate afterthought.

</details>

**Follow-ups:**

- How do you stop profile drift from compounding errors in incremental updates? — Periodic full regeneration from raw history; confidence decay for unconfirmed interests.
- Could you get the same benefit without an LLM? — Possibly via longer-context sequence models; ablate against that baseline.

**Red flags:**

- Free-text profiles fed to rankers with no structure, versioning or privacy filter.
- No cost estimate.

#### Q19.13 — Debugging a semantic-ID recommender that keeps recommending the same items
`Level: Senior` · `Type: Debugging` · `Time: ~15 min`

**Ask:** You launched a generative recommender that decodes semantic IDs (3 codebooks of 256 codes each) with beam search. Two weeks in, catalog coverage has collapsed: 5% of items receive 80% of impressions, new items almost never appear, and about 2% of decoded IDs map to no item at all. Walk through your diagnosis and fixes.

**Listen for:**

- Separates three issues: popularity collapse in decoding, cold-start invisibility, and invalid IDs.
- Checks the tokenizer: codebook utilisation and collisions of the RQ-VAE.
- Constrained decoding with a prefix trie for validity.
- Beam search's mode-seeking behaviour and the feedback loop from training on its own exposures.
- Concrete fixes and metrics (coverage, Gini, new-item exposure share).

<details markdown="1">
<summary>Model answer</summary>

**Invalid IDs (2%).** With 3 levels of 256 codes there are $256^3 \approx 1.68 \times 10^7$ possible tuples but perhaps $10^6$ live items, so about 94% of the code space is empty. An unconstrained decoder will sometimes land there. Fix: build a prefix trie over the valid ID tuples and mask the logits at every step to children of the current prefix. This is cheap (a hash lookup per beam per step) and makes invalid outputs impossible. Keep the trie updated as items are added or retired; a stale trie is itself a source of invalid or retired recommendations.

**Popularity collapse.** Look at three causes, in order.

1. *Decoding is mode-seeking.* Beam search returns the highest-likelihood sequences, and the likelihood of an item's ID is dominated by how often its prefix appeared in training. Popular items share well-trodden prefixes. Check: compare the item-popularity distribution of beam outputs with the distribution of ground-truth next items on a held-out set. If outputs are much more concentrated, it is decoding.
2. *Codebook collapse in the tokenizer.* Inspect code utilisation per level. If, say, 40 of 256 first-level codes cover 90% of items, the first token carries little information, popular items dominate each crowded prefix, and many items collide on the same full tuple (requiring an extra disambiguation token). Fixes: retrain the RQ-VAE with k-means initialisation, dead-code reset, or a commitment/diversity loss; monitor perplexity of code usage, $\exp(H(\text{codes}))$, aiming close to 256.
3. *Feedback loop.* If the model retrains daily on interactions from its own recommendations, exposure bias compounds: items not shown get no positives, lose probability, and are shown less. Two weeks is exactly the time scale where this becomes visible.

**New items.** The point of semantic IDs is that a new item gets an ID from its content embedding, so it should share prefixes with similar items. If new items never appear, check: (a) are they inserted into the decoding trie promptly; (b) is their content embedding computed by the same encoder version used to train the tokenizer, or have they been quantised with a drifted encoder into unusual codes; (c) even with a good ID, the decoder's learned prior over the final-level code is near zero for an unseen suffix, so beam search never picks it.

**Fixes.**

- Constrained decoding with the trie (validity, freshness).
- Replace pure beam search with a mix: beam for the top slots, sampling with temperature or nucleus for a reserved exploration slice, or diversity-promoting beam search across first-level codes.
- Rerank the generated candidates with a conventional ranker that has explicit freshness and diversity features; treat the generative model as a retriever, not the final ranker.
- Exposure-aware training: down-weight or inverse-propensity-weight positives from the model's own slots; add a small randomised traffic bucket for unbiased data.
- Cold-start boosting: a new-item quota or prior added to the final-level logits for items younger than $N$ days.

**Metrics to watch.** Catalog coverage at $k$, Gini coefficient of impressions, share of impressions to items under 7 days old, invalid-ID rate (should be 0 after constraints), plus engagement, so you know what the diversity costs.

</details>

**Follow-ups:**

- How would you detect codebook collapse before launch?
- What happens to existing IDs when you retrain the RQ-VAE, and how do you migrate? (IDs change, so the generator must be retrained or a mapping maintained; version IDs together.)
- Would you still need a separate ANN retriever alongside the generative one?

**Red flags:**

- "Just lower the temperature" or other decoding tweaks without understanding beam search is mode-seeking.
- No constrained decoding.
- Does not consider the training feedback loop.

#### Q19.14 — Calibrating an LLM judge for relevance labels
`Level: Senior` · `Type: Math` · `Time: ~15 min`

**Ask:** You use an LLM judge to label query-document relevance on a 0-3 scale to replace most human labeling. On 2,000 doubly labelled pairs, the judge agrees with humans at Cohen's kappa 0.55, and it is systematically lenient on long documents. How do you decide whether these labels are good enough to make launch decisions, and how do you correct the bias?

**Listen for:**

- Kappa relative to human-human agreement, not in isolation.
- The real question is whether the judge preserves system *orderings*, not per-item accuracy.
- Uses the human-labelled subset to debias aggregate metrics (prediction-powered inference or a confusion-matrix correction).
- Diagnoses length bias with stratified analysis and fixes it via prompting, rubric or calibration.
- Guards against circularity when the judge and the system share a model family.

<details markdown="1">
<summary>Model answer</summary>

**Put 0.55 in context.** Graded relevance is hard for humans too; inter-annotator kappa on TREC-style graded judgments is often 0.4 to 0.6. So first compute human-human agreement on the same items. If humans agree with each other at 0.58, a judge at 0.55 is near the ceiling; if humans agree at 0.8, the judge is weak.

**Test what the labels are used for.** Launch decisions compare systems, so the key metric is ranking agreement between systems. Take 20 to 50 past experiments or system variants, compute NDCG@10 with human labels and with judge labels, and measure Kendall's $\tau$ between the two system orderings, plus the fraction of pairwise "A beats B" decisions that flip. Thomas et al., 2024 (Bing) and the TREC LLM-judging work found that system orderings can be well preserved even when per-item agreement is moderate. If $\tau > 0.9$ and flips occur only between systems within noise, the judge is usable for ranking decisions; absolute metric values still need correction.

**Correct the bias with the human subset.** Prediction-powered inference (Angelopoulos et al., 2023) gives an unbiased estimate of a mean metric using a large judge-labelled set of size $N$ and a small set of size $n$ with both labels:

$$
\hat{\theta}_{\text{PPI}} = \frac{1}{N}\sum_{i=1}^{N} f(x_i) + \frac{1}{n}\sum_{j=1}^{n}\left(y_j - f(x_j)\right)
$$

where $f$ is the judge label (or a per-query metric computed from it) and $y$ is the human version. The second term is a "rectifier" that removes the judge's average bias. Variance shrinks when the judge correlates well with humans, so you get tighter confidence intervals than using the $n$ human labels alone, without inheriting the judge's bias.

A simpler alternative for graded labels: estimate the confusion matrix $P(\text{judge} = a \mid \text{human} = b)$ on the overlap set and invert it to correct the label distribution, ideally stratified by query segment.

**Length bias.** Confirm it: bucket documents by length and compare the mean judge-minus-human difference per bucket. If the bias grows with length, fix it in layers:

1. Prompting: a rubric that defines each grade by whether the *query* is answered, a "be strict: length is not relevance" instruction, and few-shot examples of long-but-irrelevant documents.
2. Truncate or summarise documents to a fixed budget before judging, so length cannot drive the score.
3. Post-hoc calibration: fit an ordinal regression of human grade on judge grade plus log length on the overlap set, and apply it to judge labels.
4. Re-run the stratified check; a correction that works on average but not per bucket is not done.

**Circularity.** If the system under test uses the same LLM family (for example, it was distilled from that judge), the judge will favour it. Keep a human-labelled holdout for such comparisons, or use a judge from a different family.

</details>

**Follow-ups:**

- How large must $n$ be? (Size it so the PPI confidence interval is narrower than the effect sizes you care about; a few hundred queries is typical.)
- How do you keep the judge stable when the vendor updates the model? (Pin versions; rerun the overlap set on every change.)
- When would you use pairwise judging instead of pointwise grades?

**Red flags:**

- Treats kappa 0.55 as good or bad with no reference point.
- Uses judge labels only and reports absolute metric levels as truth.
- Ignores that the judge may favour its own model family.

### Staff

#### Q19.15 — Agentic multi-hop search
`Level: Staff` · `Type: Design` · `Time: ~20 min`

**Ask:** Design an agentic search feature that answers comparative, multi-step shopping questions like "Which of the robot vacuums under \$400 reviewed in the last six months handles pet hair best, and is it compatible with my smart-home system?" Cover planning, tools, budgets, evaluation and failure handling.

**Listen for:**

- Tools are structured (catalog search with filters, review retrieval, spec lookup, compatibility table) rather than one generic search.
- Explicit budgets: max steps, tokens, wall-clock; stopping criteria and loop detection.
- Grounded final synthesis with citations to items and reviews; catalog as the source of item identity.
- Trajectory-level evaluation, cost and latency per answer, and a non-agentic fallback.

<details markdown="1">
<summary>Model answer</summary>

**Decide when to be agentic.** A query classifier routes only complex, multi-constraint informational queries to the agent — likely a low single-digit percentage of traffic. Everything else uses the normal search stack. This is the main cost control.

**Tools**, each with typed inputs and validated outputs:

- `catalog_search(query, filters)` returning item IDs with structured attributes — filters for price, category, availability, locale are executed by the search engine, not reasoned about by the LLM.
- `get_specs(item_ids)` from the structured catalog.
- `search_reviews(item_id, aspect, since)` returning review snippets with IDs and dates, and aggregated aspect sentiment if available.
- `check_compatibility(item_id, ecosystem)` from a curated compatibility table.

**Control loop.** A planner LLM drafts a plan ("find candidates with filters; for top 5 retrieve pet-hair review evidence; check compatibility; compare"), then executes it with a ReAct-style loop. Hard limits: at most 6 tool calls, 20K total tokens, 8 seconds wall-clock; parallelise independent calls (reviews for 5 items concurrently). Loop detection on repeated identical calls. If the budget is exhausted, synthesise from what is gathered and say what was not verified.

**Prefer deterministic code where possible.** Many "plans" are templates. Once a common query pattern emerges (filter, then aspect-compare), implement it as a fixed workflow with the LLM only extracting slots and writing the summary. This is cheaper, faster and more testable than free-form agency; keep free-form agents for the long tail.

**Synthesis.** The final answer cites item IDs (rendered as product cards from the catalog, never from LLM text) and review snippet IDs. A verifier checks numeric claims (price, weight) against the catalog and aspect claims against cited reviews.

**Latency and UX.** Stream progress ("checking reviews for 5 models") and show partial results. Users tolerate 5-10 seconds for a research answer if they see progress.

**Evaluation.**

- Trajectory metrics: tool-call validity rate, redundant-call rate, steps per answer, budget-exhaustion rate.
- Outcome metrics: answer correctness on a curated set of multi-hop questions with gold item sets; constraint satisfaction rate (does every recommended item satisfy price, recency, compatibility?) — this one can be checked automatically and is the most important.
- Online: engagement with recommended items, add-to-cart, follow-up query rate, cost per answer.

**Failure handling.** Tool timeouts degrade gracefully (skip that evidence, flag it); malformed tool calls are retried once with the validation error; if the agent fails, fall back to a standard results page with the parsed filters applied — still better than the user's raw query.

</details>

**Follow-ups:**

- How do you test an agent before launch when trajectories are non-deterministic? — Fixed seeds and temperature 0 for regression; simulate tools with recorded responses; evaluate distributions over multiple runs.
- What is the cost per answer and how do you bring it down? — Estimate tokens per step times steps; use a small model for planning and tool calls, a larger one only for synthesis; cache tool results.

**Red flags:**

- The LLM decides prices or compatibility from parametric memory.
- No budget or stopping criteria.

#### Q19.16 — Catalog enrichment at 500 million items
`Level: Staff` · `Type: Design` · `Time: ~20 min`

**Ask:** You have 500 million marketplace listings with messy seller-provided titles and descriptions. Design an LLM-based attribute extraction system that feeds search and recommendations. Include cost, quality control and how you measure impact.

**Listen for:**

- Schema-first design: per-category attribute schemas with closed vocabularies; constrained or validated JSON output.
- Model choice and distillation: frontier model for labeling a sample, fine-tuned small model for the bulk.
- Cost arithmetic and incremental processing; prioritisation by traffic.
- Quality: precision per attribute measured on human audit, confidence thresholds, abstention, provenance and versioning.
- Impact measured through downstream features (filters, facets, ranking) with A/B tests.

<details markdown="1">
<summary>Model answer</summary>

**Schema.** For each leaf category, define the attributes that matter for search and filtering (size, colour, material, compatibility, power) with types, units and closed vocabularies where possible. Free text is allowed only for genuinely open attributes. The schema is owned by a taxonomy team and versioned.

**Model strategy.**

1. Use a strong model to label a stratified sample of about 200K listings across categories with few-shot prompts and the schema.
2. Human-audit a few thousand of those per major category to measure per-attribute precision and recall; fix prompts.
3. Fine-tune a small model (1-8B) on the strong model's validated outputs. For extraction, a fine-tuned small model typically matches the teacher closely at a fraction of the cost.
4. Run the small model on the full catalog with constrained decoding to the JSON schema (grammar-constrained generation), so outputs always parse and enumerated values are always valid.

**Cost.** 500M listings at about 400 input and 80 output tokens: $2\times10^{11}$ input, $4\times10^{10}$ output tokens. On an 8B model at roughly 50K prefill tokens/s and 5K decode tokens/s per GPU: $4\times10^6 + 8\times10^6 = 1.2\times10^7$ GPU-seconds, about 3,300 GPU-hours, about \$10K per full pass. A 1-3B model cuts that several-fold. Daily incremental runs only process new and edited listings (perhaps 1-2% of the catalog). Prioritise by traffic: listings that receive impressions first.

**Quality controls.**

- Confidence per attribute (from token log-probabilities or from agreement between two prompts/samples); write only attributes above a per-attribute threshold set to achieve a target precision (for example 95% for filterable attributes, since a wrong filter value hides an item from results).
- Cross-check against structured seller data and images where available; conflicts go to a review queue.
- Continuous audit: a weekly human sample per category, tracked on a dashboard; alarms on precision drops.
- Provenance: every attribute stores (value, source = seller or LLM, model version, prompt version, confidence, timestamp). Downstream features can then filter or weight by source, and a bad run can be rolled back.

**Adversarial content.** Seller text contains prompt injection and keyword stuffing. Treat it strictly as data; the extraction model only outputs schema fields, so injection has little attack surface.

**Impact.** Attributes feed facets and filters, query-attribute matching features in ranking, and recommendation similarity. Measure (a) filter coverage (fraction of listings with each filterable attribute), (b) offline ranking lift from new features, and (c) online A/B on search conversion and null/low-result rate, with special attention to tail queries containing attribute terms ("waterproof", "size 11 wide").

</details>

**Follow-ups:**

- An attribute is right 99% of the time on average but 70% for one category. How would you know? — Per-category audits; never report only global precision.
- How do you handle units and normalisation (inches vs cm)? — Extract value and unit separately, normalise deterministically in code.

**Red flags:**

- Free-text outputs with no schema.
- Running a frontier API over 500M items without cost analysis.

#### Q19.17 — Cold start with content and LLMs
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** A video platform gets 2 million new uploads a day, and most never get enough interactions for the collaborative model to learn them. How would you use content understanding and LLMs to solve cold start for items, and how would you know it worked?

**Listen for:**

- Content-to-collaborative mapping trained on warm items; blending with ID embeddings as interactions accrue.
- Multimodal content signals (title, transcript, visual frames) summarised or embedded; LLM for structured topics.
- Exploration budget and fast feedback loops; the feedback, not the prior, ultimately solves cold start.
- Metrics: time-to-first-N-impressions, new-item engagement, creator-side metrics, impact on overall engagement.

<details markdown="1">
<summary>Model answer</summary>

**Content representation.** For each upload, compute: a text embedding of title, description and ASR transcript; visual embeddings from sampled frames; LLM-derived structured topics mapped to the platform taxonomy; language, format (short vs long), and quality signals. Use a multimodal model or an LLM summary of the transcript to compress long videos into a few hundred tokens before embedding.

**Map content into collaborative space.** Train a model $f$ on warm items to predict their collaborative embedding from content:

$$
\min_f \sum_{i \in \text{warm}} \left\Vert f(\text{content}_i) - e^{\text{CF}}_i \right\Vert^2
$$

or, better, a contrastive objective that makes $f(\text{content}_i)$ retrievable by users who engaged with $i$. Use $f(\text{content}_j)$ as the item's embedding in the retrieval index from the moment of upload.

**Blend as interactions accrue.** $e_j = \lambda_j e^{\text{CF}}_j + (1-\lambda_j) f(\text{content}_j)$ with $\lambda_j = n_j / (n_j + \tau)$, $\tau$ tuned so the content prior dominates until a few hundred interactions. Alternatively train the main model with ID dropout so it uses content features when the ID is uninformative.

**Exploration.** Content priors are noisy. Give new items a controlled impression budget (for example a fixed fraction of traffic for fresh content), target it to users predicted to be most receptive, and use a bandit to allocate more impressions to items with strong early signals. Real-time feature updates matter: an item's early completion rate after 500 impressions is worth more than any content embedding.

**Measurement.**

- Item-side: fraction of new items receiving a minimum impression count within 24 hours; prediction quality (AUC, calibration) on items by age bucket.
- User-side: engagement on fresh content and overall session engagement — guard against spending too much traffic on bad new content.
- Ecosystem: creator retention and upload rate, measured with creator-side or switchback experiments, because user-randomised A/B tests do not capture supply-side effects.

</details>

**Follow-ups:**

- What can go wrong with clickbait titles? — The content prior over-promises; use completion and satisfaction signals, not clicks, as early feedback.
- How do you A/B test cold-start changes when treatment and control share the same item pool? — Item-side randomisation or two-sided designs; beware interference.

**Red flags:**

- Relies only on the LLM prior with no exploration.
- Evaluates only on user-randomised CTR.

#### Q19.18 — Conversational recommender architecture
`Level: Staff` · `Type: Design` · `Time: ~20 min`

**Ask:** Design a conversational recommender for a travel booking site. Users chat ("somewhere warm in March, not too touristy, good for a toddler") and expect hotel suggestions with explanations. What are the components and how do they fit?

**Listen for:**

- Explicit dialogue state: hard constraints, soft preferences, rejected items, open questions.
- LLM extracts and updates state; retrieval and ranking over live inventory produce items; LLM explains with grounded facts.
- Clarification policy (when to ask vs recommend), and the cost of asking.
- Latency, prices and availability must come from live systems; evaluation via simulated users and online metrics.

<details markdown="1">
<summary>Model answer</summary>

```mermaid
flowchart LR
  U[User turn] --> S[State tracker LLM]
  S --> ST[Dialogue state store]
  ST --> P[Policy ask or recommend]
  P --> R[Retrieval with constraints]
  R --> RK[Personalised ranker]
  RK --> E[Explainer LLM with facts]
  P --> Q[Clarifying question]
  E --> U2[Response with item cards]
  Q --> U2
```

**State tracker.** After each turn the LLM updates a structured state: hard constraints (dates: March; party includes a toddler), soft preferences (warm, not touristy), derived constraints (family rooms, cot availability), rejected items and reasons. Structured state is inspectable, testable and robust to long conversations; never rely on the raw transcript alone as state.

**Policy.** Decide whether to ask a clarifying question or recommend. Heuristic start: ask when a high-impact slot is missing (budget, origin airport) and the candidate set is too large or too diverse; otherwise recommend and let the user refine. Each question costs user patience; cap at one or two before showing results.

**Retrieval and ranking.** Translate state into a query against live inventory: destination candidates from a knowledge base (warm in March is a climate lookup, not an LLM guess), then hotel retrieval with filters (family-friendly, availability for dates) and a personalised ranker using the user's history. "Not touristy" becomes a soft feature (tourist density, review aspects) rather than a filter.

**Explanation.** The explainer LLM receives the selected items with structured facts (price for dates, amenities, review aspect snippets) and writes short, specific explanations tied to the user's stated preferences. Prices and availability are rendered from the item cards, not from the LLM text, and a verifier checks any number the LLM writes.

**Latency.** Parallelise retrieval with state tracking where possible; stream the explanation; use a small model for state tracking (structured extraction is easy) and a larger one only for the response.

**Evaluation.** Offline: state-tracking accuracy on annotated dialogues; recommendation quality given state (standard ranking metrics); explanation faithfulness. Pre-launch: LLM-simulated users with hidden goals to measure turns-to-success and constraint satisfaction — useful for regression but biased, so validate with human studies. Online: booking conversion from chat sessions, turns per booking, abandonment, and comparison against the standard search funnel for similar intents.

</details>

**Follow-ups:**

- The user says "something like the one we stayed at last year." How do you resolve it? — Retrieve from booking history; item-to-item similarity in collaborative and content space.
- How do you prevent the LLM from promising a "free cancellation" that does not exist? — Facts only from structured data; claim verification; templated rendering of policy terms.

**Red flags:**

- LLM generates hotel names directly.
- No explicit dialogue state.

#### Q19.19 — Sizing AI answers on a web-scale search page
`Level: Staff` · `Type: Design` · `Time: ~20 min`

**Ask:** Product wants a generated answer at the top of search results. Traffic is 20,000 queries per second at peak. Each answer uses about 3,000 input tokens (query plus retrieved passages) and 200 output tokens. Do a back-of-envelope sizing of the serving fleet, then design the system so that it is affordable and meets a p95 of 1.5 s to first visible token.

**Listen for:**

- Do not generate for every query: triggering policy and answer caching dominate cost.
- Correct decomposition into prefill and decode, with rough throughput numbers.
- Streaming, so the latency target applies to time to first token, not full answer.
- Model choice: distilled small model for most traffic, larger model for hard queries.
- Fallback when the fleet is saturated; safety and freshness of cached answers.

<details markdown="1">
<summary>Model answer</summary>

**Naive sizing.** Per second: $20{,}000 \times 3{,}000 = 6 \times 10^7$ prefill tokens and $20{,}000 \times 200 = 4 \times 10^6$ decode tokens. Take an 8B-parameter model. Prefill costs about $2 \times 8 \times 10^9 = 1.6 \times 10^{10}$ FLOPs per token, so $\approx 10^{18}$ FLOP/s total. An H100-class GPU sustains perhaps $4 \times 10^{14}$ FLOP/s on prefill, which gives about 2,400 GPUs for prefill alone. Decode is memory-bandwidth bound; with continuous batching an 8B model might reach around 3,000 to 5,000 output tokens per second per GPU, so another 800 to 1,300 GPUs. Call it 3,500 GPUs at peak, before redundancy, for one region. That is a budget conversation, so the design must cut the number of generations.

**Lever 1: trigger selectively.** Most queries are navigational ("facebook login") or are better served by a direct result. A cheap classifier on query features predicts whether an answer would be helpful (trained on past engagement with answers and on human judgments). Typical trigger rates are 15 to 40%. At 25%, the fleet drops to about 900 GPUs.

**Lever 2: cache.** Query traffic is head-heavy. Cache answers keyed on normalised query plus locale plus a hash of the retrieved document IDs; the doc-ID component invalidates the entry automatically when retrieval changes. Head queries can be precomputed offline in batch at a fraction of the online cost. A 40 to 60% hit rate on triggered traffic is plausible, bringing the online generation rate to around 2,000 to 3,000 QPS and the fleet to a few hundred GPUs. Semantic caching (matching paraphrases by embedding) adds hit rate but risks serving the answer to a subtly different question; use it only with a strict threshold and for low-risk categories.

**Lever 3: shrink tokens.** Rerank harder and pass 5 passages of 200 tokens, not 3,000 tokens; prefill is the dominant cost, so halving context almost halves the bill. Shared system prompts get prefix caching.

**Lever 4: model cascade.** A distilled 3B to 8B model for the bulk; route hard or multi-hop queries (a small fraction) to a larger model with a looser latency budget, perhaps rendered asynchronously.

**Latency.** The page renders the ten links first; the answer slot streams in. The budget: retrieval and rerank around 150 ms (often already done for the links), queueing under 100 ms, prefill of 1,500 tokens on an 8B model a few tens of milliseconds, then the first tokens stream. p95 time to first token under 1.5 s is comfortable if the fleet runs at moderate utilisation; disaggregating prefill and decode onto separate pools keeps long prefills from stalling decodes. Speculative decoding improves the reading-speed experience.

**Degradation.** Under overload, lower the trigger threshold dynamically (shed answers for the least likely-helpful queries first), serve cached answers only, then turn the feature off; the ten blue links must never wait on the LLM.

**Freshness and safety.** Cached answers need a TTL tied to query volatility (news short, evergreen long) and a kill switch per query and per document. Run a safety classifier on outputs; cache only answers that passed it.

</details>

**Follow-ups:**

- How would you measure whether answers cannibalise clicks that monetise, and who decides the trade-off?
- How would you estimate the trigger classifier's value before training it? (Offline: label a sample of queries for "answer helpful" and simulate cost and quality at different thresholds.)
- What changes for a multi-region deployment?

**Red flags:**

- Sizes for 100% generation with no triggering or caching.
- Only counts decode, or only prefill.
- Puts the LLM on the critical path of rendering the main results.

#### Q19.20 — Upgrading the embedding model under a live RAG index
`Level: Staff` · `Type: Design` · `Time: ~20 min`

**Ask:** Your enterprise RAG product serves 400 tenants from a vector index of 2 billion chunks embedded with a 768-dimensional model. A new embedding model improves recall@20 by 6 points on your benchmark. Plan the migration: cost, rollout, how you keep deletes and permission changes correct during it, and how you avoid doing this painfully again next year.

**Listen for:**

- Vectors from different models are not comparable; you cannot mix them in one index (unless an explicit adapter is trained and validated).
- Back-of-envelope for re-embedding compute and index memory.
- Dual-write, shadow-read, per-tenant cutover and rollback.
- Deletes and ACLs must be applied to both indexes; the old index is still a compliance surface.
- Benchmark gains must be validated per tenant and end to end, not just recall.
- Long-term: storing raw text, versioned embeddings, Matryoshka or backward-compatible training.

<details markdown="1">
<summary>Model answer</summary>

**Why a migration and not a swap.** Embeddings from two models live in different spaces; querying the old index with the new query encoder returns garbage. Options are a full re-embed or a learned adapter that maps new queries into the old space (backward-compatible training, as in Shen et al., 2020, "Towards Backward-Compatible Representation Learning"). The adapter is cheap but usually gives back much of the gain, so for a 6-point improvement plan a re-embed and keep adapters for emergencies.

**Cost.** Assume chunks average 300 tokens: $2 \times 10^9 \times 300 = 6 \times 10^{11}$ tokens. A 300M-parameter encoder needs about $2 \times 3 \times 10^8 = 6 \times 10^8$ FLOPs per token, so $3.6 \times 10^{20}$ FLOPs. At a realistic $2 \times 10^{14}$ FLOP/s per GPU that is $1.8 \times 10^6$ GPU-seconds, about 500 GPU-hours, a few days on a modest pool. Encoding is not the hard part. Storage is: 2 billion vectors at 768 float32 dimensions is $2 \times 10^9 \times 768 \times 4 \approx 6.1$ TB raw, and you will hold two copies during migration. Use the moment to quantise (int8 or product quantisation with a rerank on full precision) so the new index is smaller than the old one.

**Rollout.**

1. *Backfill* the new index from the source-of-truth text store, tenant by tenant, recording a high-water mark of the change log at which each tenant's backfill started.
2. *Dual-write*: from that point every create, update, delete and ACL change goes to both indexes via the same change-data-capture stream. Replay the log from the high-water mark so nothing is missed.
3. *Verify*: per tenant, compare counts and a sample of document IDs between indexes; run a set of canary "deleted document" queries that must return nothing.
4. *Shadow-read*: run the new path on live queries without serving, comparing overlap and judge-scored answer quality.
5. *Per-tenant cutover* behind a flag, starting with tenants that agreed to early access and whose own eval sets show gains. Benchmarks average over domains; a legal tenant with unusual vocabulary may regress. Rollback is a flag flip because the old index stays fully maintained.
6. *Decommission* the old index only after a bake period, and verify deletion of the old vectors themselves; embeddings can leak content and are subject to the same retention and deletion obligations as the text.

**Correctness invariants.** Permission filtering must happen at retrieval time against the live ACL store or a synchronised filter field in both indexes, never by trusting what was copied at backfill. A user who lost access during the migration must not regain it through the new index; that is the incident that ends up in a customer escalation.

**Not doing this painfully again.**

- Keep the raw chunk text and the chunking parameters versioned so re-embedding is a pipeline run, not an archaeology project.
- Tag every vector with its model version; make the serving layer version-aware.
- Prefer Matryoshka-trained models so you can change dimension without retraining, and evaluate backward-compatible training for minor upgrades.
- Maintain per-tenant evaluation sets so every future upgrade has a per-tenant go or no-go.

</details>

**Follow-ups:**

- How would hybrid retrieval (BM25 plus dense) soften the risk during migration?
- How would you handle a tenant that refuses the upgrade?
- What is the blast radius if the change-data-capture stream lags during dual-write?

**Red flags:**

- Proposes mixing old and new vectors in one index.
- Forgets deletes and permissions during the dual-index period.
- Trusts the aggregate benchmark and cuts over all tenants at once.

### Principal

#### Q19.21 — Where LLMs pay off: a three-year portfolio
`Level: Principal` · `Type: Strategy` · `Time: ~25 min`

**Ask:** You are the principal for search and recommendations at a large marketplace. Leadership wants "LLMs everywhere" and has offered a significant GPU budget. Lay out your three-year LLM portfolio: what you invest in, in what order, what you explicitly will not do, and how you will know you were right.

**Listen for:**

- Taxonomy of roles (enricher, teacher, online component, model itself) with different cost and risk profiles; sequencing from low-risk offline wins to online bets.
- Quantified business cases and a cost model per initiative; cost per incremental unit of business metric.
- Platform investments: labeling and evaluation infrastructure, model gateway, enrichment pipeline, serving stack — reusable across teams.
- Explicit non-goals and kill criteria; protection of the core ranking stack's velocity.
- Talent, org and governance: ownership of judges, golden sets, safety review.

<details markdown="1">
<summary>Model answer</summary>

I would start by reframing the budget: GPU hours are not a goal; incremental business value per dollar is. Then I would sort opportunities by the four roles and sequence them.

**Year 1 — offline leverage and infrastructure.**

- *LLM-as-teacher for relevance.* Stand up an LLM labeling service with rubric management, human calibration, and versioned label stores. Distil into existing cross-encoders and bi-encoders. Expected: consistent NDCG lift across search, with zero serving cost change. This is the highest-confidence bet.
- *Catalog enrichment.* Schema-driven attribute extraction and canonical descriptions for the whole catalog, with provenance. Unlocks filters, better matching features and cold-start embeddings for recommendations.
- *Query understanding for the tail.* Offline LLM rewrites and structured intent for the top several million queries, cached; a small distilled model for online tail queries.
- *Evaluation platform.* Golden sets, calibrated judges, judge drift monitoring. Every later bet depends on this, so it is year-1 work, not year-3.
- *Model gateway.* One internal API in front of hosted and self-hosted models, with cost attribution per team, caching, logging and safety filters. Prevents fifteen teams from each signing their own vendor contract.

**Year 2 — selective online use.**

- *Grounded answers (RAG)* for informational intents (product questions, comparisons, policies) on a minority of queries where a classifier predicts high benefit. Measured on resolution and conversion, with faithfulness guardrails.
- *Online LLM reranking* only where the teacher-student gap persists after distillation, only for the top few results, and only if cost per incremental conversion clears the bar.
- *Content-based cold start* in recommendations using enriched attributes and content-to-collaborative mapping.

**Year 3 — research bets with gates.**

- *Generative retrieval and large sequential models* trained on interaction logs (semantic IDs, sequential transducers) as a candidate next-generation retrieval and ranking backbone. Run as a research track with milestones: parity with the two-tower retriever on offline recall, then an online test on one surface, then a scaling study. Kill if it does not beat the incumbent at equal serving cost by a pre-agreed margin.
- *Conversational shopping* if year-2 RAG data shows real demand for multi-turn interactions.

**Explicit non-goals.** Replacing the CTR/CVR ranking stack with a general text LLM at full QPS; running frontier APIs in the request path for all traffic; LLM-generated item identities anywhere. These fail the cost model or the safety bar.

**How I would know.** Each initiative has a pre-registered success metric and a cost per unit of incremental metric (for example dollars of GPU per incremental thousand conversions). Quarterly portfolio review with kill or scale decisions. Leading indicators: label agreement, enrichment coverage and precision, evaluation set growth. Lagging: online A/B results aggregated across launches. If after year 1 the teacher-and-enricher work has not produced measurable lift, the problem is not the LLM; it is evaluation or integration, and I would fix that before scaling spend.

**Organisation.** A small central team owns the gateway, labeling and evaluation platforms; product teams own applications. Safety and legal review is embedded in the launch process. Budget is allocated per initiative against business cases rather than as a pooled GPU entitlement.

</details>

**Follow-ups:**

- Model prices drop 5x next year. What in your plan changes? — Online use cases cross the ROI bar sooner; the platform and evaluation investments are unaffected, which is why they come first.
- A product VP insists on a chat interface for launch in two months. How do you respond? — Scope a constrained RAG feature on a narrow intent with full guardrails; trade breadth for safety; define success metrics up front.

**Red flags:**

- A list of features with no sequencing, cost model or kill criteria.
- No investment in evaluation infrastructure.

#### Q19.22 — Post-mortem: a RAG answer incident
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Your product-question answering feature told users that a children's car seat was certified for a use it was not certified for. It was screenshotted and shared widely. You are asked to lead the post-mortem. Walk me through the technical root cause analysis, the immediate response, and the systemic changes.

**Listen for:**

- Immediate containment: disable the feature for the affected categories, not necessarily globally; preserve traces.
- Root cause across layers: source content (seller claims vs authoritative data), retrieval, generation, verification, and the risk-tiering of categories.
- Systemic fixes: risk-tiered policies, authoritative-source-only answering for safety-critical attributes, abstention, claim verification against structured data, red-teaming.
- Blameless process, ownership, measurable follow-ups; communication with legal and trust and safety.

<details markdown="1">
<summary>Model answer</summary>

**Immediate response (hours).** Disable answer generation for safety-critical categories (child safety, medical, electrical) via a feature flag; leave the rest running if the risk model supports it. Preserve traces for the incident query and similar queries. Notify legal and trust and safety; prepare a correction where the claim was shown. Search logs for other answers in the same category that made certification or safety claims, and audit them.

**Root cause analysis.** Reconstruct the trace and ask, at each stage, why the safeguard did not hold:

- *Source.* Very often the claim came from seller-written listing text or a user review ("great for airplanes!"), not from the manufacturer's certification data. The retrieval corpus mixed authoritative and non-authoritative content without distinguishing them.
- *Retrieval and ranking.* The seller text was the most lexically and semantically similar chunk; nothing in ranking preferred authoritative sources for certification questions.
- *Generation.* The model was faithful to the context — the faithfulness metric would have scored this answer as fully supported. This is the key lesson: faithfulness to an unreliable source is not safety.
- *Verification.* The claim checker validated entailment against the cited chunk but did not check claims of a regulated type against structured, authoritative data.
- *Process.* The launch treated all categories alike; there was no risk tiering and no red-team set for safety claims.

**Systemic changes.**

1. **Risk-tiered answering policy.** Classify question types and categories by harm potential. For high-risk claims (safety certifications, medical, legal, age suitability), answer only from authoritative structured sources (manufacturer data, certification databases); otherwise abstain with a pointer to the official documentation.
2. **Source authority as a first-class signal.** Tag every chunk with source type; restrict which source types can support which claim types; show source type in citations ("from the manufacturer" vs "from a review").
3. **Typed claim verification.** Extract claims, classify them, and for regulated types verify against structured data, not just text entailment.
4. **Release gates.** Red-team suites per high-risk category must pass before launch or model change; monitoring samples high-risk answers for daily human review.
5. **Metrics.** Add a "high-risk unsupported claim rate" with an explicit target near zero; report it alongside engagement metrics in every launch review.

**Process.** Blameless write-up, clear owners and dates for each action, a follow-up review in 30 and 90 days. The organisational lesson to leadership: the system met its stated metrics; the metrics were wrong for the risk. That is a principal-level accountability, not an engineer's mistake.

</details>

**Follow-ups:**

- Leadership asks whether to shut down the feature entirely. What do you recommend? — Risk-tiered relaunch with data showing the high-risk unsupported-claim rate; quantify benefit on low-risk intents.
- How do you make sure similar issues are found before users find them? — Adversarial generation of high-risk questions, continuous sampled human review, user report triage SLAs.

**Red flags:**

- Blames the model and proposes "a better prompt."
- Treats it as a one-off bug without changing policies or metrics.

#### Q19.23 — Build versus buy, and whether to replace the ranking stack
`Level: Principal` · `Type: Strategy` · `Time: ~25 min`

**Ask:** A vendor pitches a hosted frontier LLM that can "replace your retrieval and ranking stack" with a single prompt. Internally, a research team wants to train a large generative recommender from scratch on your logs. A third option is to keep the current stack and use open-weight models offline. How do you decide, and what does the decision framework look like?

**Listen for:**

- Decomposes the decision: quality, cost per query at full QPS, latency, data control and privacy, dependency risk, iteration speed, and talent.
- Does the full-QPS arithmetic for the vendor proposal; identifies the collaborative-signal gap of text-only LLMs.
- Treats the in-house generative recommender as a research bet with staged gates and a clear comparison baseline at equal cost.
- Recognises open-weight offline use as the low-risk, high-ROI default, not mutually exclusive with the bet.
- Considers reversibility and lock-in; designs interfaces (gateway, feature contracts) to keep options open.

<details markdown="1">
<summary>Model answer</summary>

These are not three mutually exclusive choices; they are three different risk positions, and the framework should make that explicit.

**Option A — vendor LLM replaces the stack.** Check the arithmetic at full traffic. Suppose 20K QPS peak and a prompt containing user history plus 200 candidates at about 50 tokens each: roughly 12K tokens per request. That is 240M input tokens per second at peak, on the order of $10^{13}$ tokens per day. Even at a fraction of a dollar per million tokens this is millions of dollars per day — two orders of magnitude above the current serving cost. Latency would be seconds. And the model has no access to the collaborative signal that drives most of the ranking quality, unless you put it in the prompt, which makes the prompt longer still. Add data governance (sending user histories to a third party), rate limits, deprecation of model versions you depend on, and the loss of the ability to iterate weekly on your own features. Verdict: not viable as a replacement; possibly viable for low-QPS surfaces (concierge chat) or offline tasks.

**Option B — in-house generative recommender.** There is credible published evidence that large sequential models trained on interaction data can match or beat traditional deep ranking models at scale, and the approach aligns retrieval and ranking with a single scalable backbone. But it is a multi-year, multi-team bet: training infrastructure, semantic ID or vocabulary design, serving with beam search under latency, and the risk of not beating a heavily tuned incumbent. Decision: fund it as a staged research programme with gates — offline parity on recall and NDCG on a fixed snapshot; then online parity on one surface at equal serving cost; then a scaling curve that shows returns continue. Each gate has a date and a kill criterion. Staff it with people who have both recsys and large-model training experience.

**Option C — current stack plus open-weight models offline.** Labeling, enrichment, query understanding, distillation. Low risk, high ROI, compounding, and it builds the evaluation and data infrastructure that options A and B would need anyway. This is the default and should be fully funded.

**Decision framework.** For each option score: expected metric lift with uncertainty; cost at full scale; latency feasibility; data control and compliance; reversibility; strategic optionality (does it build capability?). Weight reversibility heavily — option C is reversible and cumulative, B is a costly bet but builds unique capability, A creates lock-in in the core revenue path.

**Architecture to keep options open.** A model gateway abstracting providers; stable feature and candidate-set contracts between retrieval, ranking and serving so a new backbone can slot in behind an interface; and an evaluation platform that can compare any candidate system against the incumbent at equal cost.

My recommendation would be C fully, B as a gated bet sized to roughly a tenth of the ranking organisation, and A only for narrow, low-QPS surfaces with a clear exit plan.

</details>

**Follow-ups:**

- The vendor offers a 90% discount. Does your answer change? — Cost improves but latency, collaborative signal, governance and lock-in remain; maybe more offline use.
- After 18 months option B is at parity but not better. Continue? — Depends on the scaling curve and on whether it simplifies the stack enough to lower total cost of ownership; parity with simplification can be a win.

**Red flags:**

- Accepts or rejects the vendor without arithmetic.
- Funds the research bet without gates.

#### Q19.24 — Eleven teams, eleven RAG stacks
`Level: Principal` · `Type: Strategy` · `Time: ~25 min`

**Ask:** In 18 months your company went from zero to eleven product teams shipping LLM features, each with its own chunker, vector store, prompt templates, eval scripts and vendor contract. Leadership asks you to propose "the platform". What do you centralise, what do you deliberately leave to teams, how do you sequence it over two to three years, and how do you know it worked?

**Listen for:**

- Diagnoses the actual pain (cost, incidents, duplicated evals, compliance) before prescribing.
- Draws the line between shared infrastructure and product-specific relevance logic.
- Paved road with adoption earned, not mandated by decree; migration incentives.
- Evaluation and governance as first-class platform products.
- Metrics for the platform itself and an explicit plan to avoid becoming a bottleneck.

<details markdown="1">
<summary>Model answer</summary>

**Start with a diagnosis, not an architecture.** Spend the first month on an inventory: per team, monthly spend by vendor, traffic, incidents in the last two quarters, how they evaluate, how they handle deletes and permissions, and which components they consider differentiating. In most companies the findings rhyme: spend is fragmented and uncommitted, two or three teams have mature eval and the rest eyeball outputs, deletes are not propagated to vector stores, and every team rewrote the same chunker. Those findings define the platform's charter and give you the business case.

**Centralise what is undifferentiated and risky.**

- *Model gateway*: one place for vendor and self-hosted model access, with routing, rate limits, quota, cost attribution per team, prompt and response logging with retention rules, PII redaction and safety filters. This alone usually pays for the platform through committed-use discounts and caching.
- *Ingestion and index service*: connectors, document parsing, versioned chunking, embedding jobs, a managed vector or hybrid index with built-in ACL filtering and deletion propagation. Compliance obligations live here, so they are implemented once.
- *Evaluation service*: dataset management, LLM-judge templates with calibration against human labels, regression suites run on every prompt or model change, and online metric hooks. Make "no launch without an eval report" the norm.
- *Observability*: traces linking query, retrieved chunks, prompt, output and feedback.

**Leave to teams what is differentiating.** Query understanding for their domain, retrieval and ranking features, prompt design, UX, and the choice among supported models. A platform that tries to own relevance for eleven products becomes the bottleneck and the scapegoat.

**Sequencing.**

- *Months 0 to 6*: gateway first; it is the lowest-friction adoption (change an endpoint) and delivers immediate cost and logging wins. Ship the eval service with two design-partner teams.
- *Months 6 to 18*: ingestion and index service, built with the two teams that have the worst compliance exposure. Migrate by offering things teams cannot easily build: deletion guarantees, ACL correctness, capacity on call.
- *Months 18 to 36*: shared capabilities that compound: a common reranker and judge distilled from shared labels, a fine-tuning service, semantic caching, agent tooling. Retire bespoke stacks with an explicit deprecation date once parity is shown.

**Adoption mechanics.** Mandate only the non-negotiables (gateway for compliance and logging, deletion propagation). Everything else must win on merit: lower cost, less on-call, better quality. Fund migrations with platform engineers embedded in teams for a quarter. Publish a public roadmap and an escape hatch policy, since teams with genuinely unusual needs must be able to extend rather than fork.

**How you know it worked.** Cost per thousand LLM calls down and attributed; percentage of LLM traffic through the gateway; time from idea to a production experiment for a new team (target: days, not months); count of launches with an eval report; incidents related to data leakage or stale deletes trending to zero; and platform NPS from product engineers. Also define the failure mode you are watching for: a growing queue of feature requests to the platform team means the extension points are wrong.

**Bets and risks.** Abstract over vendors, because model prices fell by an order of magnitude in two years and will keep moving; avoid deep coupling to one provider's proprietary retrieval product. The biggest risk is building a platform for today's RAG pattern while agentic, tool-using workflows change the shape of the workload; design the gateway and tracing for multi-step calls from day one.

</details>

**Follow-ups:**

- A star team refuses to migrate because their stack is better. What do you do?
- How do you fund the platform: central budget, or chargeback to product teams?
- Where does the platform's responsibility end when a product's answer causes a public incident?

**Red flags:**

- Proposes centralising everything, including product relevance.
- Starts by picking a vector database.
- No measurable success criteria or adoption strategy.

#### Q19.25 — Generated answers and the health of the supply side
`Level: Principal` · `Type: Strategy` · `Time: ~25 min`

**Ask:** Your marketplace (sellers, creators or publishers on one side, users on the other) launched LLM-generated answers and shopping summaries above the results. Short-term A/B tests look good: task success up, session time up. But outbound clicks to listings fell 18% and a group of large sellers complains that their traffic dropped. Over the next three years, how do you think about the risk, how do you measure it, and what do you change?

**Listen for:**

- Recognises a two-sided, long-horizon effect that a two-week user-side A/B test cannot see.
- Supply-side metrics and experiments (seller-level outcomes, new-supplier entry, content creation rate).
- Attribution and credit for sources used in answers as a product and incentive mechanism.
- Interference between treatment and control in marketplaces, and designs that handle it.
- Clear decision framework, including commercial and regulatory exposure.

<details markdown="1">
<summary>Model answer</summary>

**Name the mechanism.** Generated answers move value capture from the supplier's page to the platform's page. Users are happier in the short run because they get the answer faster. Suppliers get fewer visits, fewer conversions or less ad revenue, and their incentive to produce good content or listings weakens. If they produce less, or produce content optimised for the answer engine rather than for users, the corpus the answers are built on degrades. This plays out over quarters, not weeks, and the user-side A/B test is blind to it because suppliers respond to aggregate traffic, not to which bucket a user was in.

**Measure what the A/B test cannot.**

- *Supplier-level outcomes*: visits, conversions and revenue per supplier, broken down by size and by category, not just platform totals. An 18% drop in clicks may be harmless if it is "pogo-sticking" clicks that never converted; it is harmful if conversions per supplier fall. Separate the two.
- *Supply health*: new listing and content creation rate, new supplier entry and churn, freshness and quality of incoming content, share of content that is AI-generated or optimised for answer extraction.
- *Concentration*: is traffic shifting to the few sources the model prefers to cite? Gini of supplier exposure before and after.
- *Long-term holdbacks*: keep a small (1 to 5%) holdout without generated answers for a year to measure user-side habituation and long-run retention.

**Experiment designs that respect the marketplace.** User-randomised tests suffer interference: the same supplier serves both arms, so a supplier's response is to the blend. Use cluster or market-level randomisation (by category or geography), switchback designs, or supplier-side randomisation of answer eligibility (randomly hold some suppliers' content out of answer synthesis and compare their outcomes). Expect wide intervals; plan for months.

**Product changes that realign incentives.**

- *Prominent attribution*: answers cite specific listings or pages with visible, clickable cards; measure clicks through citations as a first-class metric. Credit should flow to the sources actually used.
- *Answer where answers help, link where links help*: tune the trigger policy so transactional and exploratory queries keep result-centric layouts; reserve full answers for factual or comparison queries.
- *Value sharing*: for publishers, revenue sharing or licensing for content used in answers; for sellers, ensure that being cited in a summary is at least as valuable as a result slot, and expose analytics on it.
- *Quality incentives*: ranking signals that reward original, accurate supply and penalise content farmed for extraction, so the corpus does not decay.

**Decision framework.** Write down the objective as a long-run function: user value plus supply health plus revenue, with explicit guardrails such as "no category may lose more than X% of supplier conversions without review". Present leadership with the trade-off in those terms rather than a single engagement metric. Also note external exposure: regulators and large partners scrutinise platforms that internalise traffic, and contractual or regulatory constraints may decide the design for you.

**Three-year view.** Assistants and agents will increasingly sit between users and marketplaces, including external ones that call your APIs. The durable position is to be the platform suppliers want to be on because it sends them qualified demand. Invest in measurement now (holdouts, supplier-side experiments), make attribution a core part of the answer UX, and treat supply health as a top-line metric reviewed with the same weight as engagement.

</details>

**Follow-ups:**

- How would you tell whether the lost clicks were low-value clicks?
- What would you say to the large sellers this week, before you have long-term data?
- How would you detect suppliers gaming the answer generator?

**Red flags:**

- "Users are happier, so ship it" with no supply-side view.
- Proposes a standard user-randomised A/B test as sufficient.
- Treats attribution as a legal checkbox rather than an incentive mechanism.

## Case study / design exercise

**Prompt.** You lead relevance for a large e-commerce search engine: 300M listings, 8K QPS average and 20K at peak, p99 latency budget 400 ms for the full search request of which ranking currently uses 120 ms. Leadership wants two things within 12 months: (1) a measurable improvement in search relevance on tail queries, where conversion is 40% below head queries; and (2) an "AI answers" module that appears above results for product-question queries. GPU budget: equivalent of 500 H100s for all new LLM work, online and offline combined.

**Constraints and numbers.**

- Tail queries (frequency below 10 per month) are 35% of traffic and 20% of revenue.
- Product-question queries ("does X work with Y", "is X waterproof") are about 4% of traffic.
- Existing stack: BM25 plus two-tower retrieval, GBDT plus DNN ranker, a 110M cross-encoder on the top 50.
- Seller-provided listing text is noisy; structured attributes cover about 40% of listings.

**Expected phases.**

1. Clarify goals and metrics (5 min): tail conversion, null and low-result rate, answer engagement and safety.
2. Budget arithmetic (10 min): what 500 GPUs buy online vs offline.
3. Tail relevance plan (10-15 min): enrichment, query understanding, teacher labels, distillation.
4. AI answers design (10 min): routing, RAG over listings, reviews and Q&A; grounding and abstention; latency.
5. Evaluation and rollout (5 min).

| Area | Meets bar (Staff) | Exceeds bar (Principal) |
|---|---|---|
| Problem framing | Identifies tail relevance and answers as separate problems with separate metrics | Ties both to revenue and risk; sets guardrails and non-goals; sequences for compounding value |
| Cost reasoning | Computes GPU needs for an online LLM component and shows it does not fit at full QPS | Allocates the 500 GPUs across offline and online with explicit utilisation and headroom; plans for price and model changes |
| Tail relevance | Uses LLM labels and distillation, and query rewriting for tail | Adds catalog enrichment feeding features and filters; designs closed-loop evaluation by query frequency bucket |
| AI answers | RAG with hybrid retrieval, reranking, citations and abstention | Risk tiering, source authority, typed claim verification, injection defences, and streaming UX within latency budget |
| Evaluation and rollout | Golden sets, calibrated judges, A/B tests | Judge governance, slice-level launch criteria, staged rollout with kill switches and cost-per-lift reporting |

<details markdown="1">
<summary>Reference solution sketch</summary>

**Budget arithmetic.** 500 H100s at, say, 60% average utilisation is about $500 \times 0.6 \times 86{,}400 \approx 2.6\times10^7$ GPU-seconds per day.

- An online 7B pointwise reranker on the top 20 at 200 tokens per pair costs $2\times7\times10^9\times4{,}000 \approx 5.6\times10^{13}$ FLOPs, about 0.14 GPU-s per query. At 8K QPS average that is $8{,}000 \times 0.14 \times 86{,}400 \approx 9.7\times10^7$ GPU-s per day — almost 4x the entire budget, before peak. Online LLM reranking for all traffic is out.
- AI answers on 4% of traffic: 320 QPS average. With about 3K tokens of context and 150 output tokens on an 8B model, prefill is about $4.8\times10^{13}$ FLOPs (0.12 GPU-s) and decode with continuous batching costs perhaps 0.05-0.1 GPU-s per answer. Say 0.2 GPU-s per answer: $320\times0.2\times86{,}400 \approx 5.5\times10^6$ GPU-s per day, about 20% of the budget. Feasible, with prefix caching and a result cache for repeated product questions lowering it further.
- Offline: catalog enrichment of 300M listings at about 500 input and 80 output tokens is $1.5\times10^{11}$ prefill tokens (about $3\times10^6$ GPU-s at 50K tokens/s) plus $2.4\times10^{10}$ decode tokens (about $5\times10^6$ GPU-s at 5K tokens/s) — roughly $8\times10^6$ GPU-seconds for a full pass with an 8B model, a third of one day's budget — then small daily increments. Teacher labeling of 20M query-listing pairs is about $8\times10^{9}$ tokens, around $3\times10^5$ GPU-s. Cheap.

**Tail relevance plan.**

1. Enrich listings: attributes for the uncovered 60%, canonical titles, synthetic queries (doc2query) to improve lexical recall for tail phrasing.
2. Offline LLM query understanding for the top 20M tail queries observed in the last 90 days: structured attributes, category, rewrites; served from a key-value cache. A distilled small seq2seq model handles unseen queries online within about 10 ms on CPU or a small GPU slice.
3. LLM relevance labels on tail query samples with hard negatives; retrain the cross-encoder and distill into the two-tower; add query-attribute match features to the ranker.
4. Measure by query frequency bucket: NDCG on human-labelled tail sets, null-result rate, online conversion on tail queries; guard head metrics.

**AI answers.** Route with a lightweight classifier; retrieve from listing specs (structured first), manufacturer content, seller Q&A and reviews with source-type tags; rerank with the cross-encoder; assemble 5-8 chunks with the best first; generate with an 8B model fine-tuned for grounded answering and abstention; verify claims against structured attributes for numeric and safety claims; stream the answer asynchronously so results render immediately and the answer fills in (keeps the 400 ms p99 for results intact). Risk tiering blocks safety-critical claims unless supported by authoritative sources.

**Rollout.** Offline gates per slice; 1% to 5% to 25% staged rollout with kill switches; report cost per incremental conversion for every component; quarterly review to re-allocate GPUs from components that do not pay.

</details>

## Rapid-fire round

1. What is reciprocal rank fusion's main advantage over score-based fusion?
2. Why put the most relevant chunk first in the context?
3. Is a faithful answer necessarily a correct one?
4. Name two biases of LLM judges.
5. Why are listwise LLM rerankers slow even when prefill is cheap?
6. What does HyDE embed?
7. In TIGER-style semantic IDs, what does a shared first code imply?
8. How do you prevent a generative recommender from emitting out-of-stock items?
9. Roughly how many FLOPs per token does a forward pass of a $P$-parameter dense model cost?
10. What is the single cheapest RAG chunking improvement?
11. Why evaluate a distilled student on human labels rather than teacher labels?
12. When do text-based item representations beat ID embeddings?
13. Why is prompt injection a retrieval problem as well as a generation problem?
14. What metric matters most for an agent that must satisfy hard constraints?

<details markdown="1">
<summary>Answers</summary>

1. It uses only ranks, so it needs no score calibration across heterogeneous retrievers and is robust to scale differences.
2. Models attend more reliably to the start and end of long contexts (lost in the middle); the best evidence should be where it is most likely used.
3. No. Faithfulness measures support by the context; the context can be stale or wrong.
4. Length bias, position bias in pairwise comparisons, and self-preference for outputs from the same model family.
5. They must decode a permutation token by token, and sliding windows are sequential; decode is memory-bandwidth bound.
6. A hypothetical answer document generated by an LLM for the query.
7. The items are similar in the content-embedding space used for quantisation (same coarse cluster).
8. Constrained decoding with a trie of currently valid semantic IDs, refreshed with availability.
9. About $2P$ FLOPs per token (ignoring the attention term, which grows with context length).
10. Prepending contextual headers (document title and section path) to each chunk.
11. Otherwise you measure imitation of the teacher, including its biases, not true relevance.
12. For cold and sparse items, and for cross-domain or zero-shot settings; IDs win for warm head items.
13. Malicious instructions arrive through retrieved documents; the retrieval corpus is an attack surface and must be treated as untrusted input.
14. Constraint satisfaction rate of the final recommended set, which can be checked automatically.

</details>

## Preparation notes for candidates

- Practise the cost arithmetic until it is automatic: tokens per query, $2P$ FLOPs per token, achieved FLOP/s, GPU-seconds, dollars, GPUs at peak QPS. Most interview signal on this topic comes from whether you do this unprompted.
- Build a small RAG system end to end on a real corpus and measure context recall and faithfulness as you change chunking, $k$ and reranking. You will learn more from the failure cases than from any paper.
- Know the distinction between the four roles of an LLM (enricher, teacher, online component, the model itself) and be ready to place any proposal in it.
- Read the generative recommendation papers critically: note the datasets, baselines, and evaluation protocols. Be ready to say what would convince you at production scale.
- Common traps: treating LLM-judge scores as ground truth; ignoring collaborative signal; letting the LLM generate item identities; forgetting privacy in user summaries; proposing an online LLM at full QPS.

## Further reading

- Lewis et al., 2020, *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* — the original RAG formulation combining a retriever with a seq2seq generator.
- Izacard and Grave, 2020, *Leveraging Passage Retrieval with Generative Models for Open Domain Question Answering* — Fusion-in-Decoder; how to scale the number of passages a generator can use.
- Liu et al., 2023, *Lost in the Middle: How Language Models Use Long Contexts* — positional sensitivity that should shape context assembly.
- Gao et al., 2022, *Precise Zero-Shot Dense Retrieval without Relevance Labels* — HyDE.
- Yao et al., 2022, *ReAct: Synergizing Reasoning and Acting in Language Models* — the interleaved reasoning-and-tool-use pattern underlying most agents.
- Trivedi et al., 2022, *Interleaving Retrieval with Chain-of-Thought Reasoning for Knowledge-Intensive Multi-Step Questions* — IRCoT, multi-hop retrieval.
- Asai et al., 2023, *Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection* — models that decide when to retrieve.
- Es et al., 2023, *RAGAS: Automated Evaluation of Retrieval Augmented Generation* — component metrics for RAG.
- Nogueira et al., 2020, *Document Ranking with a Pretrained Sequence-to-Sequence Model* — monoT5, pointwise generative reranking.
- Sun et al., 2023, *Is ChatGPT Good at Search? Investigating Large Language Models as Re-Ranking Agents* — RankGPT, listwise sliding-window reranking and distillation.
- Qin et al., 2023, *Large Language Models are Effective Text Rankers with Pairwise Ranking Prompting* — pairwise prompting.
- Thomas et al., 2023, *Large language models can accurately predict searcher preferences* — LLM relevance labeling in production.
- Wang et al., 2023, *Improving Text Embeddings with Large Language Models* — decoder LLMs as embedding models.
- Muennighoff et al., 2022, *MTEB: Massive Text Embedding Benchmark* — the benchmark and its limits.
- Geng et al., 2022, *Recommendation as Language Processing (RLP): A Unified Pretrain, Personalized Prompt and Predict Paradigm (P5)* — recommendation as text-to-text.
- Bao et al., 2023, *TALLRec: An Effective and Efficient Tuning Framework to Align Large Language Model with Recommendation* — instruction tuning LLMs for recommendation.
- Rajput et al., 2023, *Recommender Systems with Generative Retrieval* — TIGER and semantic IDs via RQ-VAE.
- Hua et al., 2023, *How to Index Item IDs for Recommendation Foundation Models* — ID indexing strategies for LLM recommenders.
- Zhang et al., 2023, *CoLLM: Integrating Collaborative Embeddings into Large Language Models for Recommendation* — hybrid collaborative tokens.
- Zheng et al., 2023, *Adapting Large Language Models by Integrating Collaborative Semantics for Recommendation* — LC-Rec, aligning semantic IDs with language.
- Zhai et al., 2024, *Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations* — HSTU and scaling in generative recommendation.
- De Cao et al., 2020, *Autoregressive Entity Retrieval* — GENRE and trie-constrained decoding.
