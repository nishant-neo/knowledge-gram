---
title: "05 - Lexical and Learned Sparse Retrieval"
tags: [interviews, retrieval, search, bm25, inverted-index, splade, sparse-retrieval]
---

# 05. Lexical and learned sparse retrieval

[Contents](../README.md) | [Previous: Retrieval system architecture](./04_retrieval_system_architecture.md) | [Next: Bi-encoders and contrastive learning](./06_bi_encoders_and_contrastive_learning.md)

> *The baseline you stopped respecting is the one that will beat you on the queries that matter.*

## Why this matters at Staff and Principal level

BM25 is older than most of the engineers who dismiss it, and it remains embarrassingly hard to beat out of domain. In every serious search system I have worked on, the lexical path is still in production, still carries the head of identifier, name and rare-entity traffic, and is still the safety net when a dense model misbehaves on a new domain. Learned sparse retrieval (SPLADE and relatives) has made the inverted index a first-class neural retrieval substrate rather than a legacy component.

This chapter tests whether a candidate understands *why* term weighting works (saturation, length normalisation, IDF as information), how inverted indexes achieve sublinear top-$k$ (dynamic pruning), and when sparse beats dense. Staff candidates should derive BM25's shape from first principles, explain WAND upper bounds, reason about posting-list lengths and query latency, and know the efficiency pathologies of learned sparse models. Principal candidates should be able to argue for the right mix of sparse, dense and hybrid over a multi-year horizon, including infrastructure, multilingual coverage and cost.

Where senior candidates plateau: they recite the BM25 formula without being able to explain what $k_1$ and $b$ do to the curve, they think inverted indexes are "just hash maps", and they assume dense retrieval has made lexical obsolete. They rarely know that a learned sparse model can be slower than BM25 by an order of magnitude because of expansion terms with long posting lists, or how FLOPS regularisation fixes that.

## Level calibration

| Dimension | Senior | Staff | Principal |
|---|---|---|---|
| Mechanism depth | States TF-IDF and BM25 formulas; knows inverted index | Derives saturation and length normalisation; explains WAND, BMW, MaxScore; SPLADE training and FLOPS | Connects scoring theory, index efficiency and model design into one cost-quality frontier |
| Trade-off reasoning | Sparse for keywords, dense for semantics | Quantifies when each wins; designs hybrid with measured gains | Sets portfolio strategy across languages, domains and infrastructure |
| Production judgement | Tunes $k_1$, $b$ | Field weighting, analyzers, index updates, latency with long posting lists | Plans migration of a large lexical stack to learned sparse with risk controls |
| Evaluation | Uses MRR or nDCG | Separates in-domain and out-of-domain; slices by query type | Defines evaluation programmes that catch regressions on rare but critical query classes |

## Primer: what you must own

This primer covers lexical retrieval, the "match the words" family of search that still powers most production search engines, and its modern descendant, learned sparse retrieval. It starts with the data structure underneath everything (the inverted index), moves through the classic scoring functions (TF-IDF, BM25, query likelihood), then explains how engines avoid scoring millions of documents (dynamic pruning). The second half covers how neural models fix lexical search's biggest weakness, vocabulary mismatch, through document expansion and learned sparse models such as SPLADE, and ends with when sparse beats dense and the unglamorous analyzer details that cause real bugs. Each section starts with the idea in one sentence, builds intuition with a small example, and only then introduces formulas.

### 1. The inverted index: structure and compression

**The idea in one sentence.** An inverted index is a lookup table from each word to the list of documents that contain it, so that a query only touches the documents that share at least one of its words.

**Building intuition.** Think of the index at the back of a textbook. You do not read every page to find "eigenvalue"; you look the word up and get a list of page numbers. A search engine does the same thing at scale. Suppose we have three tiny documents:

- Doc 1: "solar panel cost"
- Doc 2: "solar eclipse solar"
- Doc 3: "panel discussion"

The inverted index flips this "document to words" view into a "word to documents" view:

| Term | Posting list (doc id, term frequency) |
| --- | --- |
| solar | (1, 1), (2, 2) |
| panel | (1, 1), (3, 1) |
| eclipse | (2, 1) |
| cost | (1, 1) |
| discussion | (3, 1) |

For the query "solar panel", the engine reads only two short lists and never looks at any document that contains neither word.

Formally, an inverted index maps each term $t$ to a **posting list**: the sorted list of document ids containing $t$, with term frequency $\text{tf}(t,d)$ and optionally positions. Here $\text{tf}(t,d)$ is how many times term $t$ occurs in document $d$, and positions record *where* it occurs, which is needed for phrase queries such as "solar panel" as an exact phrase.

Supporting structures sit alongside the posting lists:

- A **term dictionary** that finds a term's posting list quickly, implemented as an FST (finite state transducer, a compact automaton that shares prefixes and suffixes of terms, used by Lucene) or a hash table.
- **Document lengths** $|d|$, the number of tokens in each document.
- **Collection statistics**: the number of documents $N$, the document frequency $\text{df}(t)$ (how many documents contain $t$), and the average document length $\text{avgdl}$.

The diagram below shows how a query flows through these structures.

```mermaid
flowchart LR
    Q[Query terms] --> D[Term dictionary: FST or hash]
    D --> P[Posting lists per term]
    P --> B[Compressed blocks with skip data]
    B --> S[Scoring with tf, df, doc length]
    S --> H[Top-k heap]
    H --> R[Ranked results]
```

**Compression.** Posting lists are huge, so they are compressed. Because doc ids are sorted, the engine stores the *gaps* between consecutive ids (d-gaps) instead of the ids themselves. The list 1000, 1003, 1010, 1011 becomes 1000, 3, 7, 1: small numbers that need few bits. These gaps are then packed with integer codecs such as variable-byte, PForDelta, SIMD-BP128 or Elias-Fano. Typical sizes are a few bits per posting.

A back-of-the-envelope calculation shows why this matters. A 1B-document web index with ~300 terms per document has $10^9 \times 300 = 3 \times 10^{11}$ postings. At ~4 bits per posting that is $1.2 \times 10^{12}$ bits, or ~150 GB of postings before positions. Without gap compression (say 32 bits per id), it would be eight times larger.

**Skip pointers and blocks.** Posting lists are split into blocks (e.g., 128 postings) with a per-block max doc id. When the engine needs to jump to doc 5,000,000, it reads block headers and skips whole blocks without decompressing them. This makes intersection (finding documents that contain several terms) fast. **Block-Max** indexes also store the maximum score contribution per block, which Section 8 uses to skip even more work.

**Zipf's law.** Term frequencies are Zipfian: the frequency of the $r$-th most common term is roughly proportional to $1/r$. In practice this means a few stop-word-like terms ("the", "of", "and") have posting lists covering most documents, while most terms are rare. Query cost is dominated by the longest posting lists the query touches. The query "the eclipse" costs almost entirely the "the" list, not the "eclipse" list.

**Why it matters in practice.** Every efficiency argument in lexical and learned sparse retrieval comes back to posting list lengths. Anything that makes a query touch more long lists (common terms, many expansion terms) makes it slower.

### 2. The inverted index in production: segments and traversal order

**The idea in one sentence.** Production indexes are built from immutable pieces that are merged in the background, and queries walk the posting lists either one document at a time or one term at a time.

**Building intuition.** Imagine a library that never edits a printed catalogue. When new books arrive, it prints a small supplementary catalogue. When a book is withdrawn, it adds a sticker saying "withdrawn" rather than reprinting. Every so often, it combines several small catalogues into one big one. Searching means checking every current catalogue and ignoring stickered entries. That is how Lucene and its derivatives (Elasticsearch, OpenSearch, Solr) work.

**Segments and merges.** Production engines (Lucene and derivatives) write immutable **segments** and merge them in the background, in a pattern similar to an LSM tree (log-structured merge tree, the design behind many write-heavy databases). Deletes are tombstones in a live-docs bitmap: a bit per document saying whether it is still alive. Updates are delete plus add: the old version is marked dead and a new version goes into a fresh segment.

This design explains two production facts:

- **Near-real-time indexing is cheap.** A new document only needs a small new segment, not a rewrite of the big index.
- **Segment merges cause latency spikes.** Merging reads and writes large amounts of data, competing with queries for CPU, disk and cache.

The diagram below shows the lifecycle.

```mermaid
flowchart LR
    A[New and updated docs] --> B[Small in-memory buffer]
    B -->|flush| C[New immutable segment]
    D[Delete or update] --> E[Tombstone in live-docs bitmap]
    C --> F[Background merge]
    E --> F
    F --> G[Larger segment, dead docs dropped]
    G --> H[Queries search all live segments]
```

**Document-at-a-time versus term-at-a-time.** Given the posting lists for a query, there are two ways to compute scores.

- **Document-at-a-time (DAAT)** iterates all the query's posting lists in parallel by doc id, like a merge step in merge sort. It fully scores one document at a time and keeps a top-$k$ heap of the best scores so far. It is the basis of modern dynamic pruning (Section 8), because at any moment the engine knows the score a new document must beat.
- **Term-at-a-time (TAAT)** processes one term's whole posting list, adding its contribution into a per-document accumulator, then moves on to the next term. It is simple but memory-hungry, because it must keep a partial score for every document touched by any term.

A small example: query "solar panel" over the index in Section 1. DAAT opens cursors on both lists. Both cursors start at doc 1, so doc 1 gets both contributions and is scored completely. Then the "solar" cursor moves to doc 2 and the "panel" cursor to doc 3; the smaller id, doc 2, is scored next (only "solar" matches), then doc 3. TAAT instead adds "solar" contributions to accumulators for docs 1 and 2, then adds "panel" contributions to docs 1 and 3, and only at the end knows any final score.

| Property | DAAT | TAAT |
| --- | --- | --- |
| Unit of work | One document, all terms | One term, all documents |
| Memory | Top-$k$ heap plus one cursor per term | Accumulator per candidate document |
| Knows final scores early | Yes, enables pruning | No, only after the last term |
| Used for | Modern engines with dynamic pruning | Simple implementations, some impact-ordered indexes |

### 3. TF-IDF and the information view of IDF

**The idea in one sentence.** TF-IDF scores a document higher when it uses the query's words often (term frequency) and when those words are rare in the collection (inverse document frequency).

**Building intuition.** Suppose you search a collection of $N = 1{,}000{,}000$ documents for "the eclipse". A document containing "the" tells you almost nothing, because nearly every document contains it. A document containing "eclipse" is far more telling, because only a few do. TF-IDF turns that intuition into a number.

Classic vector-space TF-IDF scores a document by summing, over the query terms, how often each term occurs in the document times how rare it is:

$$
s(q,d) = \sum_{t \in q} \text{tf}(t,d) \cdot \text{idf}(t), \qquad \text{idf}(t) = \log \frac{N}{\text{df}(t)}
$$

Here $q$ is the query, $d$ the document, $\text{tf}(t,d)$ the count of term $t$ in $d$, $N$ the number of documents, and $\text{df}(t)$ the number of documents containing $t$.

Using natural logs:

| Term | $\text{df}(t)$ | $\text{idf}(t) = \ln(N / \text{df})$ |
| --- | --- | --- |
| eclipse | 1,000 | $\ln 1000 = 6.91$ |
| the | 500,000 | $\ln 2 = 0.69$ |

One occurrence of "eclipse" is worth ten times one occurrence of "the".

In practice TF-IDF is usually used with **sublinear tf**, replacing $\text{tf}$ with $1 + \log \text{tf}$ so that ten occurrences are not worth ten times one occurrence, and with **cosine normalisation**, dividing the document's TF-IDF vector by its length so long documents are not favoured just for having more words. Both of these ideas reappear, in sharper form, in BM25.

**The information view of IDF.** IDF has a clean interpretation. The probability that a random document contains $t$ is

$$
P(t \in d) = \frac{\text{df}(t)}{N}
$$

and IDF is its negative log, $\text{idf}(t) = -\log P(t \in d)$. In information theory, $-\log P$ is the **self-information** or **surprisal** of an event: how surprised you should be to see it. Seeing "the" in a document has probability 0.5, surprisal 0.69 nats. Seeing "eclipse" has probability 0.001, surprisal 6.91 nats. So matching a rare term is more evidence of relevance than matching a common one, and IDF measures exactly how much more. [Chapter 2](./02_linear_algebra_optimization_and_information_theory.md) covers self-information and entropy in more depth.

### 4. BM25, part 1: where the IDF and the saturation come from

**The idea in one sentence.** BM25 is TF-IDF rebuilt from probability theory: its IDF comes from comparing relevant and non-relevant documents, and its term-frequency curve flattens out because a few mentions already prove a document is about a topic.

**Building intuition.** Picture two documents about solar energy. One mentions "solar" 5 times, the other 50 times. Is the second really ten times more relevant? Almost certainly not. After a handful of mentions, you are already convinced the document is about solar energy; further mentions add little. Raw TF-IDF ignores this and rewards the 50-mention document ten times as much. BM25 fixes that, and it does so with a principled argument rather than an ad hoc tweak.

**The probabilistic starting point.** BM25 comes from the probabilistic relevance framework (Robertson and Sparck Jones; Robertson and Zaragoza). The **Probability Ranking Principle** says: rank documents by $P(R=1 \mid d, q)$, the probability that document $d$ is relevant ($R = 1$) to query $q$. Equivalently, rank by the log-odds $\log \frac{P(R=1 \mid d,q)}{P(R=0 \mid d,q)}$, because log-odds is an increasing function of probability and so gives the same order.

Under the **Binary Independence Model**, each document is represented only by which query terms it contains, and terms are assumed independent given relevance. The log-odds then splits into a sum over query terms, and each term's contribution is a log-likelihood ratio: how much more likely the term's presence is in relevant documents than in non-relevant ones. With no relevance information (no labelled examples), estimating those probabilities from collection counts reduces each term's weight to the **Robertson-Sparck Jones IDF**:

$$
\text{idf}(t) = \log \frac{N - \text{df}(t) + 0.5}{\text{df}(t) + 0.5}
$$

Here $N$ is the number of documents, $\text{df}(t)$ the number containing $t$, and the 0.5 terms are smoothing that avoids division by zero and tames extremes.

**Worked example.** With $N = 1000$:

| $\text{df}(t)$ | RSJ IDF | Lucene IDF |
| --- | --- | --- |
| 10 | $\ln(990.5 / 10.5) = \ln 94.33 = 4.55$ | $\ln(1 + 94.33) = 4.56$ |
| 100 | $\ln(900.5 / 100.5) = \ln 8.96 = 2.19$ | $\ln(9.96) = 2.30$ |
| 600 | $\ln(400.5 / 600.5) = \ln 0.667 = -0.41$ | $\ln(1.667) = 0.51$ |

This can go negative for terms in more than half the documents, as the last row shows: a matching term would *lower* the score. Lucene uses

$$
\text{idf}(t) = \log\left(1 + \frac{N - \text{df}(t) + 0.5}{\text{df}(t) + 0.5}\right)
$$

to keep it positive. For rare terms the two versions are almost identical.

**Saturation from the 2-Poisson model.** Now the term-frequency part. Harter's **eliteness** model says a term's occurrences in a document come from a mixture of two Poisson distributions: one for documents that are "about" the term (elite), with a high average count, and one for documents that mention it incidentally, with a low average count. Seeing a term's frequency, you can ask: how likely is this document to be elite for the term? The log-odds of eliteness given tf is an increasing, concave function of tf that saturates to an asymptote: after a few occurrences, more occurrences add little evidence.

The exact form is intractable (it needs the unknown Poisson parameters), so Robertson approximated it with a simple saturating function with the same shape:

$$
w(\text{tf}) = \frac{\text{tf} \, (k_1 + 1)}{\text{tf} + k_1}
$$

Here $\text{tf}$ is the term frequency in the document and $k_1 \ge 0$ is a tuning parameter.

Its properties:

- $w(0) = 0$: no occurrences, no contribution.
- $w(1) = 1$: one occurrence gives weight exactly 1, so IDF alone sets the scale.
- $w \to k_1 + 1$ as $\text{tf} \to \infty$: the weight has a ceiling.
- $k_1$ controls how fast saturation happens. $k_1 = 0$ makes it binary (presence only); large $k_1$ approaches linear tf.

Typical $k_1 \in [0.9, 2.0]$. With $k_1 = 1.2$:

| tf | Computation | $w(\text{tf})$ |
| --- | --- | --- |
| 1 | $2.2 / 2.2$ | 1.000 |
| 2 | $4.4 / 3.2$ | 1.375 |
| 5 | $11 / 6.2$ | 1.774 |
| 10 | $22 / 11.2$ | 1.964 |
| $\infty$ | cap | 2.2 |

So going from tf 1 to 2 raises weight from 1 to 1.375, tf 10 gives 1.96, and the cap is 2.2. The 50-mention document from the opening example scores barely more than a 5-mention one.

### 5. BM25, part 2: length normalisation and the full formula

**The idea in one sentence.** BM25 makes long documents earn their term frequencies by raising the saturation threshold in proportion to document length, then sums IDF times saturated tf over the query terms.

**Building intuition.** A 5,000-word report that mentions "solar" four times and a 100-word product blurb that mentions it four times are not equally focused on solar. Longer documents have higher tf for two reasons:

- **Verbosity**: the same topic, described with more words. Here tf should be discounted.
- **Scope**: more topics covered. Here a higher tf partly reflects genuine content.

BM25 handles this by replacing tf with a length-normalised pseudo-frequency, which is equivalent to scaling $k_1$ by a length factor:

$$
K = k_1 \left(1 - b + b \frac{|d|}{\text{avgdl}}\right)
$$

Here $|d|$ is the document's length in tokens, $\text{avgdl}$ the average document length in the collection, and $b \in [0,1]$ interpolates between no normalisation ($b = 0$, $K = k_1$ for every document) and full proportional normalisation ($b = 1$, $K$ grows in direct proportion to length). Typical $b = 0.75$.

**Worked example.** With $k_1 = 1.2$, $b = 0.75$ and $\text{tf} = 2$:

| Document length | $K$ | Weight $\frac{2 \times 2.2}{2 + K}$ |
| --- | --- | --- |
| Half average | $1.2 \times (0.25 + 0.375) = 0.75$ | $4.4 / 2.75 = 1.60$ |
| Average | $1.2 \times 1 = 1.2$ | $4.4 / 3.2 = 1.375$ |
| Twice average | $1.2 \times (0.25 + 1.5) = 2.1$ | $4.4 / 4.1 = 1.07$ |

A document twice the average length with $b = 0.75$ has $K = 1.75 k_1$, so it needs more occurrences to reach the same weight. The ceiling $k_1 + 1$ stays the same; long documents just approach it more slowly.

**Putting it together.**

$$
\text{BM25}(q,d) = \sum_{t \in q} \text{idf}(t) \cdot \frac{\text{tf}(t,d)\,(k_1 + 1)}{\text{tf}(t,d) + k_1\left(1 - b + b\,\frac{|d|}{\text{avgdl}}\right)}
$$

Every symbol has appeared above: $\text{idf}(t)$ is the (RSJ or Lucene) IDF, $\text{tf}(t,d)$ the term count, $k_1$ the saturation speed, $b$ the length-normalisation strength, $|d|$ and $\text{avgdl}$ the document and average lengths. (The original has a query-term-frequency factor with $k_3$, usually dropped for short queries, where each term appears once.)

The diagram below shows how the pieces combine for each query term.

```mermaid
flowchart LR
    A[df and N] --> B[IDF: rarity weight]
    C[Doc length and avgdl] --> D[Length factor K]
    E[Raw tf] --> F[Saturated tf]
    D --> F
    B --> G[Multiply]
    F --> G
    G --> H[Sum over query terms]
    H --> I[BM25 score]
```

**Full worked example.** Collection of $N = 1000$ documents, $k_1 = 1.2$, $b = 0.75$, Lucene IDF. Query "solar panel", with $\text{df}(\text{solar}) = 10$ (IDF 4.56) and $\text{df}(\text{panel}) = 100$ (IDF 2.30).

- **Doc A**, average length, "solar" once and "panel" three times. Solar: $4.56 \times 1 = 4.56$. Panel: $w(3) = 6.6 / 4.2 = 1.571$, so $2.30 \times 1.571 = 3.61$. Total **8.17**.
- **Doc B**, twice the average length, "panel" six times, no "solar". $K = 2.1$, $w(6) = 13.2 / 8.1 = 1.630$, so total $2.30 \times 1.630 =$ **3.75**.

Doc A wins clearly. The single rare-term match outweighs six common-term matches in a long document. That is BM25 working as intended: rarity matters most, repetition saturates, and length is discounted.

### 6. BM25F, tuning and a reference implementation

**The idea in one sentence.** When documents have several fields, combine the weighted term counts from all fields first and saturate once, rather than saturating each field and adding.

**Building intuition.** A web page has a title, a body and anchor text (the text of links pointing to it). The word "eclipse" appearing once in the title and once in the body is good evidence, but not three times better than appearing in the title alone. If you compute BM25 separately per field and add the scores, every field gets its own fresh saturation curve, so a term that appears once in every field collects the steep "first occurrence" gain several times over.

**BM25F** handles multiple fields (title, body, anchor) correctly: combine field-weighted term frequencies *before* saturation,

$$
\tilde{\text{tf}}(t,d) = \sum_f \frac{w_f \cdot \text{tf}_f(t,d)}{B_f}
$$

with per-field length normalisation $B_f$, then apply saturation once. Here $f$ ranges over fields, $w_f$ is the importance weight of field $f$, $\text{tf}_f(t,d)$ the count of $t$ in that field, and $B_f = 1 - b_f + b_f \frac{|d_f|}{\text{avgdl}_f}$ the field's own length factor with its own $b_f$. The pseudo-frequency $\tilde{\text{tf}}$ then goes through $\frac{\tilde{\text{tf}}(k_1+1)}{\tilde{\text{tf}} + k_1}$ and is multiplied by IDF.

**Worked example.** "eclipse" appears once in the title (weight 3) and once in the body (weight 1); take $B_f = 1$ and $k_1 = 1.2$ for simplicity.

- **BM25F:** $\tilde{\text{tf}} = 3 + 1 = 4$, saturated weight $4 \times 2.2 / 5.2 = 1.69$.
- **Sum of per-field BM25 with field weights:** each field has $w(1) = 1$, so $3 \times 1 + 1 \times 1 = 4.0$.

The per-field sum is more than twice as large and keeps growing with every extra field. Summing per-field BM25 scores instead saturates each field separately and overcounts a term that appears once in every field.

**Tuning.** $k_1$ and $b$ are corpus-dependent.

| Corpus type | Preferred $b$ | Preferred $k_1$ | Why |
| --- | --- | --- | --- |
| Short uniform documents: product titles, tweets | Small | Smaller | Length carries little verbosity signal |
| Long heterogeneous documents: web pages, reports | Near 0.75 | Typical range | Length varies a lot and is mostly verbosity |

Tune on a labelled dev set by grid search; the gains are usually modest but real (1 to 3 points nDCG).

**A reference implementation.** The code below builds postings with term frequencies, precomputes Lucene-style IDF, and scores with BM25.

```python
import math
from collections import Counter, defaultdict

class BM25:
    def __init__(self, docs, k1=1.2, b=0.75):
        self.k1, self.b = k1, b
        self.docs = [d.split() for d in docs]
        self.N = len(self.docs)
        self.lens = [len(d) for d in self.docs]
        self.avgdl = sum(self.lens) / self.N
        self.postings = defaultdict(list)  # term -> [(doc_id, tf)]
        for i, d in enumerate(self.docs):
            for t, tf in Counter(d).items():
                self.postings[t].append((i, tf))
        self.idf = {
            t: math.log(1 + (self.N - len(p) + 0.5) / (len(p) + 0.5))
            for t, p in self.postings.items()
        }

    def search(self, query, k=10):
        scores = defaultdict(float)
        for t in set(query.split()):
            if t not in self.postings:
                continue
            idf = self.idf[t]
            for doc_id, tf in self.postings[t]:
                norm = self.k1 * (1 - self.b + self.b * self.lens[doc_id] / self.avgdl)
                scores[doc_id] += idf * tf * (self.k1 + 1) / (tf + norm)
        return sorted(scores.items(), key=lambda x: -x[1])[:k]
```

This is term-at-a-time with a dense accumulator (the `scores` dictionary holds a partial score for every touched document); production engines use DAAT with dynamic pruning (Section 8). Note also that `split()` is a stand-in for a real analyzer (Section 13).

### 7. Query likelihood language models

**The idea in one sentence.** Instead of asking "how well does this document match the query?", query likelihood asks "if this document were a little machine that generates text, how likely is it to produce this query?"

**Building intuition.** Treat each document as a bag of words you draw from at random. A document about solar panels has a high chance of producing "solar" and "panel" and a low chance of producing "eclipse". Rank documents by the probability that their bag produces the query. There is one snag: if a document never contains "eclipse", its probability of producing "eclipse" is zero, and one zero wipes out the whole product. So we **smooth** each document's word distribution by blending in the collection-wide distribution. That smoothing step, it turns out, is where IDF comes from.

Formally, rank by $P(q \mid \theta_d)$, the probability that the document's language model $\theta_d$ generates the query. With a unigram model (words drawn independently), $P(q \mid \theta_d) = \prod_{t \in q} P(t \mid \theta_d)$, and smoothing is necessary, otherwise any missing term gives zero.

**Dirichlet smoothing** adds $\mu$ "pseudo-words" distributed like the collection:

$$
P(t \mid \theta_d) = \frac{\text{tf}(t,d) + \mu P(t \mid C)}{|d| + \mu}
$$

$$
\log P(q \mid \theta_d) = \sum_{t \in q} \log \frac{\text{tf}(t,d) + \mu P(t \mid C)}{|d| + \mu}
$$

Here $\text{tf}(t,d)$ is the count of $t$ in $d$, $|d|$ the document length, $P(t \mid C)$ the term's frequency in the whole collection $C$ (its count divided by total tokens), and $\mu$ the smoothing strength. Typical $\mu$ is 1,000 to 2,500 for news-length documents.

**Where IDF, saturation and length normalisation hide.** Rewriting the sum over only matching terms (Zhai and Lafferty) splits each term's value into a "matched" part and a "baseline" part. Step by step: for a matched term,

$$
\log \frac{\text{tf} + \mu p_t}{|d| + \mu} = \log\left(1 + \frac{\text{tf}}{\mu p_t}\right) + \log \frac{\mu p_t}{|d| + \mu}
$$

where $p_t = P(t \mid C)$. An unmatched term contributes only the second piece. Summing over all query terms gives

$$
\log P(q \mid \theta_d) = \sum_{t \in q,\ \text{tf}(t,d) > 0} \log\left(1 + \frac{\text{tf}(t,d)}{\mu\, p_t}\right) + |q| \log \frac{\mu}{|d| + \mu} + \sum_{t \in q} \log p_t
$$

Here $|q|$ is the number of query terms. The last sum is the same for every document and can be dropped for ranking. What remains reveals:

- An **IDF-like effect**: $1/p_t$ inside the log, so rare terms (small $p_t$) contribute much more.
- **tf saturation**: through the log, which grows ever more slowly in tf.
- **Length normalisation**: through the $|d| + \mu$ denominator, which penalises long documents.

Smoothing *is* IDF.

**Worked example.** $\mu = 2000$, a 100-word document, and a term matched 3 times. Compare a common term ($p_t = 0.001$) with a rare one ($p_t = 0.00001$):

| Term | Matched part $\log(1 + \text{tf}/(\mu p_t))$ |
| --- | --- |
| Common, $\mu p_t = 2$ | $\ln(1 + 1.5) = \ln 2.5 = 0.92$ |
| Rare, $\mu p_t = 0.02$ | $\ln(1 + 150) = \ln 151 = 5.02$ |

The same three matches are worth more than five times as much for the rare term, without any explicit IDF in the formula.

**Jelinek-Mercer smoothing** is the alternative: it interpolates linearly, $P(t \mid \theta_d) = (1 - \lambda)\frac{\text{tf}(t,d)}{|d|} + \lambda P(t \mid C)$, with a fixed $\lambda$ rather than a length-dependent amount of smoothing.

**Why it matters in practice.** Query likelihood is roughly on par with BM25 in quality. Its lasting importance is conceptual: it is the ancestor of generative retrieval (see [Chapter 9](./09_generative_retrieval.md)) and of using LLM likelihoods for ranking, where "how likely is the model to produce this query given this document?" is computed with a large language model instead of a unigram bag.

### 8. Dynamic pruning: MaxScore, WAND, Block-Max WAND

**The idea in one sentence.** If you know the most a term could possibly add to any document's score, you can skip every document that provably cannot make the top-$k$, without scoring it.

**Building intuition.** Exhaustive DAAT scores every document matching any query term, which for a query containing a common term is millions of documents. But we only want the best 10. Imagine a hiring panel that has already shortlisted 10 candidates, the weakest scoring 8 out of 20. A new applicant whose best possible total, given which tests they passed, is 6 can be rejected without grading anything. Dynamic pruning skips documents that provably cannot enter the top-$k$.

All three methods below rely on two quantities:

- Per-term score **upper bounds** $U_t = \max_d s_t(d)$, precomputed at index time. Here $s_t(d)$ is term $t$'s contribution to document $d$'s score (for BM25, IDF times saturated tf), and $U_t$ is its largest value over all documents.
- The current top-$k$ heap **threshold** $\theta$: the $k$-th best score found so far. Any document whose upper bound is not above $\theta$ can be skipped.

As the scan proceeds and better documents fill the heap, $\theta$ rises and pruning becomes more aggressive.

**Running example.** Query "the solar eclipse" with upper bounds $U_{\text{the}} = 1$, $U_{\text{solar}} = 5$, $U_{\text{eclipse}} = 6$, and current threshold $\theta = 8$.

**MaxScore** (Turtle and Flood, 1995). Sort query terms by $U_t$ ascending. Split them into *non-essential* terms (a prefix whose bounds sum to less than $\theta$) and *essential* terms. A document matching only non-essential terms cannot beat $\theta$, so iterate only over essential terms' posting lists and probe non-essential lists (with skipping) for candidates. As $\theta$ rises, more terms become non-essential.

In the example, the sorted bounds are 1, 5, 6. The prefix "the" plus "solar" sums to $1 + 5 = 6 < 8$, so both are non-essential. Only "eclipse" is essential. The engine walks just the short "eclipse" list and, for each eclipse document, looks up "the" and "solar" contributions by skipping. The huge "the" list is never scanned.

**WAND** (Broder et al., 2003). WAND stands for "weak AND". Keep posting list cursors sorted by current doc id. Accumulate $U_t$ in cursor order until the sum exceeds $\theta$; the cursor at that point is the **pivot**, and its doc id is the smallest doc that could possibly beat the threshold. All cursors before the pivot skip forward to the pivot doc id (using skip pointers). If they all land on the pivot, fully score it; otherwise re-sort and repeat. WAND skips huge stretches of common-term postings.

In the example, suppose the cursors are at "the" on doc 10, "solar" on doc 50, "eclipse" on doc 200. Accumulating in doc-id order: $1$, then $1 + 5 = 6$, then $6 + 6 = 12 > 8$. The pivot is "eclipse" at doc 200. No document before 200 can beat 8, because before doc 200 at most "the" and "solar" can match, worth at most 6. So the "the" and "solar" cursors jump straight to doc 200, skipping everything in between.

The diagram below shows one iteration of the WAND loop.

```mermaid
flowchart TD
    A[Sort cursors by current doc id] --> B[Add upper bounds in order until sum exceeds threshold]
    B --> C[Pivot doc found]
    C --> D[Earlier cursors skip to pivot doc]
    D --> E[Check: all cursors on pivot doc]
    E -->|yes| F[Fully score doc, update top-k heap and threshold]
    E -->|no| A
    F --> A
```

**Block-Max WAND** (Ding and Suel, 2011). Global $U_t$ is loose: one outlier document sets it, and most blocks of the list score far lower. BMW stores per-block maxima. After finding a WAND pivot, check the sum of *block* maxima for the current blocks; if below $\theta$, skip to the end of the shallowest block (the one that ends first) without decompressing.

In the example, at doc 200 suppose the current blocks have maxima "the" 0.5, "solar" 1.0, "eclipse" 4.0. The sum is $5.5 < 8$, so no document in this stretch can qualify, and the engine jumps past the block boundary without decoding a single posting. Typical speedups over WAND are 2 to 5x on web collections. Variants: VBMW (variable-sized blocks, cut where scores change), and MaxScore with block-max information, which recent studies find competitive or better for long queries.

| Method | Bound used | Key move | Strength |
| --- | --- | --- | --- |
| MaxScore | Global $U_t$ | Ignore lists of non-essential terms | Simple, strong for long queries, especially with block-max data |
| WAND | Global $U_t$ | Pivot, then skip lagging cursors | Skips long common-term lists |
| Block-Max WAND | Per-block maxima | Skip whole blocks without decompressing | 2 to 5x over WAND on web collections |

**Notes that matter in production.**

- Pruning is **safe** (exact top-$k$) if bounds are true upper bounds. Unsafe variants multiply $\theta$ by $F > 1$ to prune aggressively for a recall cost.
- Pruning efficiency depends on $k$: top-10 is fast; top-1,000 for a reranker is much slower because $\theta$ stays low (the 1,000th best score is small, so few documents can be ruled out). This matters because retrieval for reranking needs deep $k$.
- Long queries (many terms, as with learned expansions or doc2query-like query expansions) degrade pruning, because many bounds add up to a large total and few terms become non-essential. This is exactly the SPLADE efficiency problem (Section 11).
- Index ordering (doc id reassignment by URL or clustering) improves compression and block-max tightness substantially: similar documents get nearby ids, so gaps are smaller and each block's maximum better reflects its contents.

### 9. Vocabulary mismatch and document expansion

**The idea in one sentence.** Lexical retrieval fails when the query and the document use different words for the same thing, and the cheapest fix is to add the missing words to documents before indexing.

**Building intuition.** A user types "cheap flights". The perfect page says "low-cost airfare". BM25 gives it a score of zero: not a single word overlaps. This is **vocabulary mismatch**, and it is the main weakness of lexical retrieval.

**Classical fixes.**

- **Stemming**: reduce words to a common root ("flights" to "flight").
- **Synonyms**: hand-curated or mined lists ("cheap" to "low-cost").
- **Query expansion via pseudo-relevance feedback (PRF)**. RM3 is the standard method: run the query, take the top documents, assume they are relevant, estimate a relevance model (a word distribution) from them, and add the top expansion terms to the query before searching again. PRF adds latency (two-pass) and can drift: if the first-pass top documents are off-topic, the expansion pulls the query further off-topic.

**Document expansion with doc2query** (Nogueira et al., 2019). Flip the problem around: instead of guessing what a query *should* have said at search time, predict at index time what queries a document might answer. Train a seq2seq model (doc2query; docTTTTTquery with T5) on (passage, query) pairs to generate queries a document might answer. Then append generated queries (e.g., 40 samples) to the document text before indexing.

For example, a passage about "low-cost airfare to Lisbon" might generate "cheap flights to lisbon", "how to find budget flights portugal" and "cheapest time to fly to lisbon". Now "cheap" and "flights" are in the index for that passage.

The diagram below shows the pipeline.

```mermaid
flowchart LR
    A[Original passage] --> B[doc2query T5 model]
    B --> C[About 40 sampled queries]
    C --> D[Optional relevance filter]
    A --> E[Passage plus kept queries]
    D --> E
    E --> F[Standard BM25 inverted index]
    G[User query] --> F
    F --> H[Results]
```

**Two effects.** The appended queries do two things:

- **New terms (vocabulary expansion)**: words like "cheap" that were never in the passage.
- **Reweighting of important existing terms (term-frequency boosting)**: if "lisbon" shows up in most of the 40 generated queries, its tf rises, telling BM25 that the passage is really about Lisbon.

**Cost profile.** All cost is at index time; query latency is unchanged except for longer documents (slightly longer posting lists). No neural model runs at query time.

**How much it helps.** On MS MARCO passage, docTTTTTquery raised BM25 MRR@10 from about 0.18 to about 0.28, a gain of roughly 55 percent relative. **Doc2query--** (Gospodinov et al., 2023) filters hallucinated expansions (generated queries the passage does not actually answer) with a relevance model, improving quality and shrinking the index.

### 10. Learned sparse retrieval: DeepCT, uniCOIL and SPLADE

**The idea in one sentence.** Learned sparse models use a neural network to decide how much each vocabulary word matters for a query or document, including words that are not literally present, while still storing the result in an ordinary inverted index.

**Building intuition.** BM25 decides a word's importance with fixed rules: count it, saturate, multiply by rarity. But a human reader knows that in "The film was shot in Lisbon, though the story is set in Paris", the word "Paris" matters more for the plot than "Lisbon", despite equal counts. A transformer reading the whole passage can learn such judgements. Learned sparse retrieval keeps the fast inverted-index machinery and replaces the hand-written weights with learned ones.

Learned sparse models produce a weight per vocabulary term for queries and documents, stored in an inverted index (the weight replaces tf in the posting). The score is a sparse dot product:

$$
s(q,d) = \sum_{t \in V} w_q(t)\, w_d(t)
$$

Here $V$ is the vocabulary (for BERT-based models, about 30,000 word pieces), and $w_q(t)$ and $w_d(t)$ are the query's and document's weights for term $t$. Most weights are zero, so the sum only runs over terms both sides activate.

**Small example.** Query weights {solar: 1.2, energy: 0.8, power: 0.3}; document weights {solar: 2.0, energy: 1.0, panel: 1.5}. Only "solar" and "energy" overlap, so $s = 1.2 \times 2.0 + 0.8 \times 1.0 = 3.2$. Note that the document might never have contained the word "energy"; the model may have added it.

**DeepCT** (Dai and Callan, 2019): BERT predicts a term importance for each document term, regressed to query-term recall (the fraction of a passage's relevant queries that contain the term), replacing tf. No expansion: it can only reweight words already in the document.

**uniCOIL** (Lin and Ma, 2021): derived from COIL (contextualised exact match with token vectors, where each matching token pair is scored by comparing their contextual vectors), collapsed to a single scalar weight per token. It is combined with doc2query-T5 expansion to get new terms. Queries are weighted by the same encoder or left as bag of words. Fast, effective, simple.

**SPLADE** (Formal et al., 2021; SPLADE v2 and later) does reweighting and expansion in one model. It uses the masked language model (MLM) head, the part of BERT pre-trained to predict missing words, to project each input token's contextual embedding onto the vocabulary. This gives logits $w_{ij}$ for input position $i$ and vocabulary term $j$: a score for "how strongly does position $i$ suggest vocabulary word $j$?". The term weight is

$$
w_j = \max_{i} \log\left(1 + \text{ReLU}(w_{ij})\right)
$$

Here $\text{ReLU}(x) = \max(x, 0)$ and the max runs over all input positions $i$. (SPLADE v1 used sum; v2 max pooling.)

**Worked example.** Suppose for vocabulary term "energy" the three input positions give logits $2.0$, $-1.0$ and $0.5$. After $\log(1 + \text{ReLU}(\cdot))$: $\ln 3 = 1.10$, $\ln 1 = 0$ and $\ln 1.5 = 0.41$. Max pooling gives $w_{\text{energy}} = 1.10$ (sum pooling, as in v1, would give 1.51). For a term like "giraffe" whose logits are negative at every position, every ReLU output is 0, so the weight is exactly 0 and the term is absent from the sparse vector.

Each piece of the formula has a job:

- The **log saturation** is reminiscent of BM25's tf saturation: very large logits add diminishing weight.
- **ReLU gives exact zeros**, hence sparsity, which is what makes an inverted index possible.
- **Expansion comes for free**: vocabulary terms that never appear in the text get positive weight if the MLM head predicts them.

The diagram below shows the SPLADE encoder.

```mermaid
flowchart LR
    A[Input text tokens] --> B[BERT encoder]
    B --> C[Contextual embedding per position]
    C --> D[MLM head: logits over vocabulary]
    D --> E[ReLU then log 1 plus x]
    E --> F[Max pool over positions]
    F --> G[Sparse vocabulary-sized vector]
    G --> H[Inverted index or sparse query]
```

**Training.** SPLADE is trained with a contrastive loss with in-batch and hard negatives, distillation from a cross-encoder (margin-MSE or KL divergence), plus sparsity regularisation (next section). Contrastive learning and distillation are covered in [Chapter 6](./06_bi_encoders_and_contrastive_learning.md) and [Chapter 8](./08_cross_encoders_late_interaction_and_distillation.md).

| Model | Reweights existing terms | Adds new terms | Source of new terms |
| --- | --- | --- | --- |
| DeepCT | Yes | No | None |
| uniCOIL | Yes | Yes | doc2query-T5, as a separate step |
| SPLADE | Yes | Yes | The MLM head, inside the same model |

### 11. Keeping learned sparse fast: the FLOPS regulariser and efficiency fixes

**The idea in one sentence.** The FLOPS regulariser makes a learned sparse model cheap to search by penalising terms that are active in many documents, because those are the long posting lists that slow queries down.

**Building intuition.** A learned sparse model left to itself happily adds "the", "is" and other generic words to almost every document, with small positive weights. Each such addition barely helps quality but lengthens a posting list that many queries touch. What we want to discourage is not weight in general, but weight concentrated on a few terms that fire everywhere.

**Deriving the cost.** The cost of a sparse dot product is the number of multiplications, which is the number of (query term, document term) collisions: pairs where both sides have the same term non-zero. If $\bar a_j$ is the mean activation (or probability of non-zero) of term $j$ across documents, the expected number of multiplications is about

$$
\sum_j \bar a_j^{(q)}\, \bar a_j^{(d)}
$$

where the superscripts $(q)$ and $(d)$ denote the query and document sides. For the same encoder on both sides, this is $\sum_j \bar a_j^2$.

**FLOPS regularisation** (Paria et al., 2020) penalises exactly this quantity, estimated on a batch: the squared mean absolute weight per term.

$$
\mathcal{L}_{\text{FLOPS}} = \sum_{j \in V} \left( \frac{1}{B} \sum_{i=1}^{B} |w_j^{(i)}| \right)^2
$$

Here $B$ is the batch size, $w_j^{(i)}$ the weight of vocabulary term $j$ for the $i$-th example in the batch, and the inner average is that term's mean absolute activation.

**Worked example: why FLOPS beats L1.** A batch of 4 documents, total weight mass 4 in both configurations:

| Configuration | L1 penalty | FLOPS penalty |
| --- | --- | --- |
| One term ("the") with weight 1 in all 4 docs | 4 | $(4/4)^2 = 1$ |
| Four different terms, each weight 1 in one doc | 4 | $4 \times (1/4)^2 = 0.25$ |

L1 sees no difference. FLOPS penalises the first configuration four times as much, and the first really is more expensive: one posting list that every query using "the" must scan in full. Compared with L1 (which pushes every weight down uniformly), FLOPS specifically penalises terms that are active across many documents, i.e., long posting lists, which is exactly what hurts latency. It encourages a *balanced* index.

**Practical knobs.** Separate $\lambda_q$ and $\lambda_d$ (the regulariser strengths for queries and documents) allow sparser queries (latency) than documents. Schedules ramp $\lambda$ up quadratically over early training, so the model first learns to rank and then learns to be sparse.

**Efficiency pathologies.** Without care, SPLADE documents have 100 to 300 non-zero terms and queries 20 to 50 expansion terms, many of them frequent (stop-word-like expansions). Query latency with standard WAND can be 10x or more BM25's: many query terms means many cursors, large upper-bound sums and little pruning (Section 8).

The diagram below traces this cause-and-effect chain and the remedies.

```mermaid
flowchart TD
    A[Weak sparsity regularisation] --> B[Many expansion terms per query]
    A --> C[Frequent terms in most docs]
    B --> D[Many cursors, high bound sums]
    C --> E[Long posting lists]
    D --> F[WAND prunes little]
    E --> F
    F --> G[Latency 10x BM25 or more]
    H[Remedies: FLOPS, inference-free queries, pruning, quantisation] --> A
```

**Remedies.**

- **Stronger query regularisation**: a larger $\lambda_q$ for short, sparse queries.
- **Inference-free query encoders**: the query side is just tokenised bag of words with learned IDF-like weights, as in SPLADE-doc variants. No transformer runs at query time.
- **Pruning low-weight terms** from documents and queries.
- **Static index pruning**: removing low-impact postings from the index offline.
- **Term-impact quantisation** (e.g., 8-bit impacts): storing weights as small integers.
- **Specialised query processing**: for example, guided traversal with BM25 (use BM25 to steer the pruning, SPLADE to score) and impact-ordered approaches.

Efficient SPLADE variants reach latency comparable to BM25 with large quality gains.

### 12. When sparse beats dense, and vice versa

**The idea in one sentence.** Sparse retrieval wins when exact words matter and dense retrieval wins when meaning matters, and because they fail on different queries, combining them beats either alone.

**Building intuition.** Two queries arrive at a laptop retailer. The first is "XPS 9530 i7-13700H". A dense model has never seen this exact string; it maps it to a blurry neighbourhood of "Dell laptops" and may return the wrong model. BM25 matches the code exactly. The second is "a light laptop for travelling students". No product page uses those words, but a dense model knows "light" relates to "1.2 kg" and "ultraportable". Each retriever is strong where the other is weak.

**Sparse (BM25 or learned sparse) tends to win on:**

- **Rare entities and identifiers**: product codes, error messages, names, chemical formulas. A dense model maps unseen strings to blurry neighbourhoods; exact match nails them.
- **Out-of-domain and zero-shot**: on BEIR, BM25 beat many early dense retrievers on average across domains (Thakur et al., 2021); learned sparse models generalise better than dense models of comparable size.
- **Long queries with many exact constraints**, and **verbatim** needs (legal, code search).
- **Interpretability and debuggability**: you can see why a document matched; you can add a synonym and fix a bug in minutes.
- **Updates**: adding a document requires no model call for BM25 and one forward pass for learned sparse; no ANN graph rebuild (see [Chapter 7](./07_ann_search_and_vector_indexing.md)).

**Dense wins on** paraphrase and semantic similarity, cross-lingual retrieval, multimodal retrieval, personalisation (user towers) and short, vague queries.

| Query need | Better first choice | Reason |
| --- | --- | --- |
| Product code, error string, name | Sparse | Exact match on rare tokens |
| New domain, no training data | Sparse, especially learned sparse | Generalises better zero-shot |
| Legal or code verbatim search | Sparse | Exact constraints |
| Paraphrase, vague intent | Dense | Semantic similarity |
| Cross-lingual or multimodal | Dense | Shared embedding space |
| Personalised results | Dense | User towers |

The flow below is a starting point for choosing a retriever, not a rule.

```mermaid
flowchart TD
    A[Query traffic] --> B[Check: are exact tokens critical]
    B -->|yes| C[Sparse first]
    B -->|no| D[Check: semantic or cross-lingual need]
    D -->|yes| E[Dense first]
    D -->|mixed| F[Hybrid: both retrievers]
    C --> F
    E --> F
    F --> G[Fusion or rerank]
```

In practice most mature systems end at the "hybrid" box anyway.

**Hybrid** combinations are consistently better than either alone because errors are weakly correlated: the queries that BM25 gets wrong are mostly not the ones a dense model gets wrong. The fusion choices (RRF, convex combination, learned fusion, union then rerank) are covered in [Retrieval system architecture](./04_retrieval_system_architecture.md). For hybrid at the index level, some engines support sparse and dense scoring in one pass (score $= \alpha \cdot \text{dense} + \text{sparse}$ with joint pruning), avoiding two retrievals. Here $\alpha$ is a weight that balances the two score scales.

### 13. Analyzers and the unglamorous parts

**The idea in one sentence.** The analyzer, the pipeline that turns raw text into index terms, must do exactly the same thing at index time and query time, and when it does not, specific queries silently fail.

**Building intuition.** A product is indexed as "Café Crème Latte". The index-time analyzer lowercases and strips accents, storing "cafe", "creme", "latte". A later change to the query-time analyzer stops stripping accents. Now the query "café" produces the term "café", which is not in the index, and every accented query returns nothing. Overall metrics barely move because accented queries are 1 percent of traffic, yet for French users the search is broken.

The analyzer has many steps, each of which is a design decision:

- **Tokenisation**: splitting text into tokens. Is "e-mail" one token or two? What about "C++" or "U.S.A."?
- **Normalisation**: case folding (lowercasing), Unicode NFKC (a normal form that unifies visually equivalent characters, such as full-width and regular digits), and diacritics (accent) removal.
- **Stemming vs lemmatisation**: stemming chops suffixes by rule ("running" to "run", but also "university" to "univers"); lemmatisation maps to the dictionary form using vocabulary and grammar ("better" to "good"). Stemming is cheaper and cruder.
- **Compound splitting** (German): "Donaudampfschifffahrt" should match "Dampfschiff".
- **CJK segmentation**: Chinese, Japanese and Korean text has no spaces, so words must be segmented by a dictionary or model, or indexed as character n-grams.
- **Synonyms (index-time vs query-time)**: index-time synonyms make queries fast but require reindexing to change; query-time synonyms are flexible but lengthen queries.
- **Stop words**: most modern systems keep them and rely on IDF plus pruning, which keeps queries like "the who" or "to be or not to be" working.
- **Field boosts**: how much title, body and other fields count (see BM25F in Section 6).

The diagram below shows a typical analyzer chain, which must be identical on both paths.

```mermaid
flowchart LR
    A[Raw text] --> B[Tokeniser]
    B --> C[Unicode NFKC and case folding]
    C --> D[Diacritics removal]
    D --> E[Compound splitting or CJK segmentation]
    E --> F[Stemming or lemmatisation]
    F --> G[Synonyms and stop word policy]
    G --> H[Index terms or query terms]
```

**The thing nobody tells you.** Half of lexical quality bugs are analyzer mismatches between index time and query time, and they are invisible in aggregate metrics because they hit specific query classes. The defence is to slice evaluation by query class (accented, numeric, compound, CJK, codes) and to test the analyzer on both paths with the same inputs.

### Key takeaways

- The inverted index maps terms to compressed, block-structured posting lists; query cost is dominated by the longest lists a query touches, and Zipf's law guarantees a few very long ones. Segments plus background merges make indexing cheap but cause latency spikes.
- IDF is the surprisal $-\log P(t \in d)$ of a term: rare matches are stronger evidence. BM25 derives its RSJ IDF from the Probability Ranking Principle and its saturating tf from the 2-Poisson eliteness model; Lucene's $\log(1 + \cdot)$ keeps IDF positive.
- In BM25, $k_1$ sets how fast tf saturates (cap $k_1 + 1$) and $b$ sets length normalisation (typical $k_1 = 1.2$, $b = 0.75$). BM25F combines fields before saturating. Tuning gives 1 to 3 points nDCG.
- Query likelihood with Dirichlet smoothing recovers IDF, saturation and length normalisation from smoothing alone, and is the ancestor of generative and LLM-likelihood ranking.
- MaxScore, WAND and Block-Max WAND use score upper bounds and the top-$k$ threshold to skip documents safely; they degrade with deep $k$ and long queries.
- Document expansion (docTTTTTquery: MRR@10 0.18 to 0.28 on MS MARCO) and learned sparse models (DeepCT, uniCOIL, SPLADE) fix vocabulary mismatch while keeping the inverted index.
- SPLADE's $\max_i \log(1 + \text{ReLU}(w_{ij}))$ gives saturating, exactly sparse, expanded weights; the FLOPS regulariser targets long posting lists, and inference-free queries, pruning and quantisation bring latency close to BM25.
- Sparse wins on identifiers, zero-shot domains, verbatim needs, debuggability and updates; dense wins on paraphrase, cross-lingual, multimodal and personalisation; hybrid beats both. Many lexical bugs are index-versus-query analyzer mismatches hidden in aggregate metrics.

## Question bank

These questions move from scoring mechanics to index efficiency to strategy; strong candidates will connect scoring formulas to latency.

### Foundations

#### Q05.1 — Explain BM25's parameters
`Level: Foundations` · `Type: Math` · `Time: ~10 min`

**Ask:** Write down BM25 and explain what $k_1$ and $b$ do. Sketch the term-weight curve as a function of term frequency for different $k_1$.

**Listen for:**

- Correct formula with IDF, saturation and length normalisation
- Limits: $k_1 = 0$ binary, $k_1 \to \infty$ linear tf; asymptote $k_1 + 1$
- $b = 0$ no length normalisation, $b = 1$ full; typical 0.75
- Why saturation is desirable (eliteness, spam resistance)
- Corpus-dependent tuning

<details markdown="1">
<summary>Model answer</summary>

$\text{BM25}(q,d) = \sum_{t \in q} \text{idf}(t) \cdot \frac{\text{tf}(k_1+1)}{\text{tf} + k_1(1 - b + b|d|/\text{avgdl})}$.

For an average-length document, the term weight is $\text{tf}(k_1+1)/(\text{tf}+k_1)$: zero at tf 0, exactly 1 at tf 1, concave, approaching $k_1+1$. Small $k_1$ saturates fast (tf 2 already near the cap), so presence matters most; large $k_1$ keeps rewarding repetitions. At $k_1 = 0$, the weight is 1 for any tf above zero (binary independence model). As $k_1 \to \infty$, weight becomes proportional to tf (normalised), like raw TF-IDF.

$b$ scales the effective $k_1$ by relative document length. With $b = 0$ length is ignored. With $b = 1$, the pseudo-tf is effectively $\text{tf} \cdot \text{avgdl}/|d|$, full proportional normalisation. $b = 0.75$ is a robust default: longer documents are penalised but not fully, reflecting that length is part verbosity (should be normalised) and part scope (more topics, legitimately more matches).

Saturation is justified by the 2-Poisson eliteness model: after a few occurrences, we are confident the document is about the term; further occurrences add little. It also limits keyword-stuffing.

Tuning: short, uniform documents (titles) prefer small $b$ (0.3 to 0.5); long variable documents near 0.75. $k_1$ typically 0.9 to 1.5. Grid search on labelled data.

</details>

**Follow-ups:**

- Why does Lucene add 1 inside the IDF log? (Robertson-Sparck Jones IDF goes negative for terms in over half the documents.)
- How would you handle title and body fields? (BM25F: combine weighted tfs before saturation.)

**Red flags:**

- Cannot explain the asymptote or what $b=0$ means.
- Says BM25 is linear in tf.

#### Q05.2 — Inverted index internals
`Level: Foundations` · `Type: Concept` · `Time: ~8 min`

**Ask:** How is an inverted index laid out on disk and in memory, and what determines query latency?

**Listen for:**

- Term dictionary, posting lists with doc ids, tf, positions
- Gap encoding and compression; skip pointers or blocks
- Latency dominated by longest posting lists touched and by $k$
- Segments, merges, deletes as tombstones
- DAAT with top-$k$ heap

<details markdown="1">
<summary>Model answer</summary>

Layout: a term dictionary (FST or sorted array with prefix compression) maps each term to offsets of its posting list. Posting lists store sorted doc ids encoded as gaps, compressed in blocks of 128 (PForDelta or SIMD bit-packing), with term frequencies in a parallel stream and positions in a separate file (only touched for phrase queries). Each block carries a skip entry (last doc id, offset) and in block-max indexes the max score in that block. Document lengths and field norms are stored per document. Deletes live in a bitmap.

Engines like Lucene write immutable segments; new documents go into a small in-memory buffer flushed to a new segment; background merging combines segments. A query runs on every segment and merges results.

Latency drivers: (1) total length of posting lists the query touches, which is dominated by common terms because of Zipf; (2) how effectively pruning skips them, which depends on $k$ and on the score distribution; (3) decompression speed; (4) phrase and proximity queries needing positions; (5) segment count and merges; (6) page cache misses if the index does not fit in memory.

</details>

**Follow-ups:**

- Why does doc id reordering improve compression and speed? (Smaller gaps, tighter block maxima.)

**Red flags:**

- Thinks the index stores per-document term lists only.

#### Q05.3 — IDF as information
`Level: Foundations` · `Type: Math` · `Time: ~6 min`

**Ask:** Give two different justifications for IDF, one information-theoretic and one probabilistic-relevance.

**Listen for:**

- Surprisal $-\log(\text{df}/N)$
- Robertson-Sparck Jones derivation from the binary independence model with no relevance information
- The $0.5$ smoothing terms
- Language-model smoothing producing IDF-like effect

<details markdown="1">
<summary>Model answer</summary>

Information view: the probability a random document contains $t$ is $\text{df}/N$. Observing that a document contains $t$ carries $-\log(\text{df}/N) = \log(N/\text{df})$ bits (or nats) of information. A match on a rare term is more surprising under the null of a random document, so it is more evidence of relevance.

Probabilistic relevance view: under the Binary Independence Model, a term's weight is the log odds ratio $\log \frac{p_t (1-u_t)}{u_t (1-p_t)}$, where $p_t = P(t \in d \mid R)$ and $u_t = P(t \in d \mid \bar R)$. With no relevance information, assume $p_t = 0.5$ and estimate $u_t \approx \text{df}/N$ (most documents are non-relevant). This gives $\log \frac{N - \text{df}}{\text{df}}$, and adding 0.5 to counts for smoothing gives the RSJ IDF $\log\frac{N-\text{df}+0.5}{\text{df}+0.5}$.

A third view: in Dirichlet-smoothed query likelihood, the score of a matching term contains $\log(1 + \text{tf}/(\mu P(t \mid C)))$, so dividing by collection probability plays the role of IDF.

</details>

**Follow-ups:**

- What happens to RSJ IDF for a term in 70% of documents? (Negative; clamp or use the Lucene variant.)

**Red flags:**

- "IDF is a heuristic with no justification."

#### Q05.4 — When IDF goes negative
`Level: Foundations` · `Type: Math` · `Time: ~6 min`

**Ask:** The Robertson-Sparck Jones IDF is $\log \frac{N - n_t + 0.5}{n_t + 0.5}$. Compute it for a term in 60% of a 1,000,000-document corpus. What goes wrong at query time, and how do Lucene and other engines fix it?

**Listen for:**

- Correct sign: negative once $n_t > N/2$
- Concrete failure: a document matching *more* query terms can score *lower*
- Lucene's fix $\log(1 + \frac{N - n_t + 0.5}{n_t + 0.5})$, always positive
- Alternatives: flooring at zero or a small epsilon, or stopwording
- Awareness that the fix also breaks the probabilistic interpretation slightly, and nobody minds

<details markdown="1">
<summary>Model answer</summary>

With $N = 10^6$ and $n_t = 6 \times 10^5$:

$$
\text{idf}_{\text{RSJ}} = \log \frac{10^6 - 6\times 10^5 + 0.5}{6 \times 10^5 + 0.5} = \log \frac{400000.5}{600000.5} \approx \log 0.667 \approx -0.405
$$

The RSJ weight comes from the log odds that a term appears in a relevant versus non-relevant document, under the assumption that, with no relevance information, almost every document is non-relevant. Once a term appears in more than half the corpus, its presence is weak evidence *against* relevance under that model. The formula is internally consistent. It is a bad ranking signal.

What breaks in practice: BM25 sums per-term contributions. For the query "the best running shoes", a document that contains "the" gets a negative contribution, so it ranks *below* an otherwise identical document without "the". Users see results that drop when they match more of the query. It also breaks dynamic pruning. WAND and MaxScore assume non-negative per-term upper bounds, so a negative contribution makes the threshold logic unsafe unless you special-case it.

Fixes in the wild:

1. **Lucene (since its BM25Similarity became the default)** uses $\log\left(1 + \frac{N - n_t + 0.5}{n_t + 0.5}\right)$. The argument is always above 1, so the IDF is always positive. For rare terms it is essentially the same as RSJ. For a term in every document it approaches $\log(1 + 0.5/(N+0.5)) \approx 0$. Very common terms contribute almost nothing but never subtract.
2. **Floor at epsilon**: $\max(\epsilon, \text{idf})$. Rank-BM25 style libraries do this, with $\epsilon$ set relative to the mean IDF.
3. **Stopwords**: remove the term before it reaches scoring. This works, but it costs you phrase queries like "to be or not to be" and entity names like "The Who".

For the 60% term, Lucene gives $\log(1 + 0.667) \approx 0.51$. That is small, but positive.

The thing nobody tells you: this matters more in small or narrow corpora than on the web. In a 5,000-product catalogue of running shoes, "shoe" is in 90% of documents. The RSJ IDF for your most important category word is negative, and a naive implementation silently demotes every product with "shoe" in the title. Treat that as a guaranteed find when you audit a homegrown BM25.

</details>

**Follow-ups:**

- Does the IDF variant change the ranking for single-term queries? (No. A monotone transform of one shared weight leaves the order set by the tf and length component.)
- Why do BM25 scores from two engines with "the same" BM25 differ? (IDF variant, $\text{avgdl}$ computation, length encoding precision, per-shard statistics.)

**Red flags:**

- Claims IDF can never be negative.
- Fixes the problem only by "removing stopwords", with no awareness of domain-specific common terms.

#### Q05.5 — Sizing an inverted index on a napkin
`Level: Foundations` · `Type: Estimation` · `Time: ~8 min`

**Ask:** You index 100 million web-ish documents averaging 500 tokens, with about 250 distinct terms per document. Estimate the size of the postings for doc ids plus term frequencies, then with positions added. How much does compression buy you, and what does that mean for phrase queries?

**Listen for:**

- Postings count = documents × distinct terms per document, not total tokens
- Raw cost versus delta-gap plus variable-byte or bit-packed cost
- Positions scale with *total tokens*, and dominate the index
- Phrase queries need positions; the cost is both disk and per-query decode
- Mention of alternatives: bigram or shingle indexes, positions only on short fields

<details markdown="1">
<summary>Model answer</summary>

**Postings (doc id + tf).** Number of postings = $10^8 \times 250 = 2.5 \times 10^{10}$. Raw storage is a 4-byte doc id and a 4-byte tf, so 8 bytes per posting, or about 200 GB.

With compression: store doc ids as gaps between consecutive ids in a posting list. For a term with document frequency $n_t$, the average gap is $N/n_t$, which needs about $\log_2(N/n_t)$ bits. Postings are dominated by frequent terms with small gaps. Modern codecs (PForDelta, SIMD-BP128, Elias-Fano) land around 4 to 8 bits per doc id on web collections. Term frequencies are mostly 1 or 2 and cost about 2 to 3 bits. Call it 1 byte per posting, which gives about **25 GB**. That is an 8x saving.

**Positions.** Each token occurrence needs a position, so the count is $10^8 \times 500 = 5 \times 10^{10}$ positions. Within a document, positions are delta-coded too. Gaps between occurrences of the same term are larger than doc-id gaps relative to their range, so assume about 1 to 1.5 bytes each. That gives **50 to 75 GB**, two to three times the doc-id-plus-tf index. The rule of thumb holds: a positional index is 2 to 4x the size of a non-positional one.

**Why this matters for queries.**

- A plain bag-of-words query reads doc ids and tfs only.
- A phrase query such as "new york times" must intersect the three posting lists *and* decode the position lists of every candidate, then check adjacency. With common terms that is millions of position decodes. Phrase queries are often 5 to 20x slower than the same terms as a bag of words.
- Proximity scoring (rewarding terms near each other) has the same cost profile.

**Mitigations.**

- **Shingles or bigram indexes**: index frequent word pairs as single terms ("new_york"). Phrase lookups become posting lookups. Index size grows, but only for the pairs you pick.
- **Positions on short fields only**: keep positions for title and anchor text, drop them for body. Most phrase value is in short fields.
- **Two-stage**: retrieve by bag of words with WAND, then verify phrases only on the top few thousand candidates.

**Sanity check for the interviewer:** a candidate who multiplies 100M by 500 tokens to get the *postings* count has confused postings with occurrences. That is a 2x error here and far larger on long documents. That same distinction is exactly why positions dominate.

Memory planning follows from this. A 25 GB doc-id index fits in RAM across a handful of shards. A 75 GB positional index usually means positions live on SSD and are paged in on demand. That is a latency cliff for phrase-heavy traffic.

</details>

**Follow-ups:**

- How does document id reordering (by URL or by clustering) change these numbers? (Smaller gaps, often 10 to 30% smaller postings, plus tighter block-max bounds.)
- Where does the term dictionary fit? (Tens of millions of terms; an FST or front-coded sorted array, typically a few GB, kept in memory.)

**Red flags:**

- No notion of gap encoding; assumes 4 bytes per doc id after compression.
- Thinks phrase queries are free because "the index already has the words".

### Depth

#### Q05.6 — How WAND works
`Level: Senior` · `Type: Concept` · `Time: ~12 min`

**Ask:** Explain WAND dynamic pruning step by step, then explain what Block-Max WAND adds and why it is faster. When does pruning stop helping?

**Listen for:**

- Per-term upper bounds and the heap threshold
- Pivot selection over cursors sorted by doc id
- Skipping via skip pointers; full evaluation only at pivot
- Block-max bounds are tighter; skip without decompression
- Pruning degrades with large $k$, many query terms, flat score distributions

<details markdown="1">
<summary>Model answer</summary>

Setup: each query term $t$ has a posting cursor and a precomputed upper bound $U_t$ (max BM25 contribution over its list). Maintain a top-$k$ min-heap; $\theta$ is the $k$-th best score (0 until the heap fills).

Loop:

1. Sort cursors by current doc id.
2. Walk cursors in that order, accumulating $U_t$. The first cursor at which the accumulated sum exceeds $\theta$ is the pivot; let $p$ be its doc id. No document with id less than $p$ can beat $\theta$, because it can only match the terms before the pivot, whose bounds sum to at most $\theta$.
3. If the first cursor already points at $p$ (all cursors up to the pivot are at $p$), fully score document $p$, push to heap if it beats $\theta$, advance those cursors.
4. Otherwise advance one of the preceding cursors to $p$ using skips (next-greater-or-equal), and repeat.

Common terms have low $U_t$ (low IDF) so they rarely form a pivot alone; their lists are skipped in large jumps.

Block-Max WAND: global $U_t$ is loose because a single short document with high tf sets it. BMW stores a max per block (e.g., 64 or 128 postings). After choosing a pivot, it sums the block maxima of the blocks containing $p$ for the involved terms; if that sum is below $\theta$, the pivot cannot qualify and cursors can jump to the end of the smallest current block, without decompressing it. This shallow check is cheap and avoids most full evaluations. Speedups of 2 to 5x over WAND are typical.

When pruning stops helping:

- Large $k$ (1,000 for reranking): $\theta$ is low, little is pruned.
- Many query terms with similar bounds (long or expanded queries, SPLADE queries).
- Flat score distributions where bounds are close to actual scores everywhere.
- In these cases MaxScore variants, impact-ordered indexes with score-at-a-time traversal (anytime ranking), or unsafe pruning ($\theta \times F$) help.

</details>

**Follow-ups:**

- Is WAND exact? (Yes if bounds are valid upper bounds; unsafe variants trade exactness.)
- How do you compute bounds for learned sparse weights? (Max impact per term or per block, stored at index time; quantised impacts.)

**Red flags:**

- Confuses WAND with Boolean AND.
- Thinks pruning changes ranking quality when safe.

#### Q05.7 — Deriving the saturation function
`Level: Senior` · `Type: Math` · `Time: ~12 min`

**Ask:** Where does the $\text{tf}/(\text{tf} + k)$ shape in BM25 come from? Walk me through the 2-Poisson eliteness argument and show why a saturating function is the right approximation.

**Listen for:**

- Elite vs non-elite documents, two Poisson rates
- Log odds of eliteness given tf is increasing and concave with asymptote
- BM25 function chosen to mimic the shape with one parameter
- Connection to length normalisation via rates scaling with length

<details markdown="1">
<summary>Model answer</summary>

Harter's model: for a term $t$, each document is either elite (about the concept, rate $\lambda$) or non-elite (incidental mentions, rate $\mu$, with $\lambda > \mu$). Term frequency is Poisson with the corresponding rate. Let $\pi$ be the prior of eliteness. Relevance is correlated with eliteness.

The weight of observing tf for a term, in the probabilistic relevance framework, is

$$
w(\text{tf}) = \log \frac{P(\text{tf} \mid R)\, P(0 \mid \bar R)}{P(\text{tf} \mid \bar R)\, P(0 \mid R)},
$$

where each $P(\text{tf} \mid \cdot)$ is a mixture $p \frac{e^{-\lambda}\lambda^{\text{tf}}}{\text{tf}!} + (1-p)\frac{e^{-\mu}\mu^{\text{tf}}}{\text{tf}!}$ with $p$ the eliteness probability conditioned on relevance or non-relevance. Analysing this function: $w(0) = 0$; as tf grows, the $\lambda^{\text{tf}}$ term dominates the $\mu^{\text{tf}}$ term in both numerator and denominator mixtures, so the ratio converges to a constant: the log odds that the document is elite. The function is monotone increasing and approaches an asymptote; it is concave in the regime that matters.

The model has too many parameters to estimate per term without relevance data, so Robertson and Walker chose a one-parameter function with the same qualitative properties: zero at 0, increasing, concave, asymptote. $\frac{\text{tf}(k_1+1)}{\text{tf}+k_1}$ does exactly that (the $k_1+1$ factor normalises weight at tf 1 to 1), and multiplying by the IDF (the presence weight from the binary model) gives the asymptotic weight for an elite document.

Length normalisation: the Poisson rates scale with document length. A longer document has proportionally larger expected tf even when non-elite. Dividing tf by relative length (or scaling $k_1$ up) corrects that; the $b$ parameter allows partial correction because length is part scope and part verbosity.

</details>

**Follow-ups:**

- Why not just use $\log(1+\text{tf})$? (Also concave but unbounded; works in practice, as in SPLADE's log saturation.)

**Red flags:**

- No notion of eliteness or asymptote.

#### Q05.8 — SPLADE and the FLOPS regulariser
`Level: Senior` · `Type: Concept` · `Time: ~12 min`

**Ask:** Explain how SPLADE produces sparse representations, why L1 regularisation is not the right sparsity penalty, and what FLOPS does instead.

**Listen for:**

- MLM head logits over vocabulary per token, log saturation, ReLU, max pooling
- Expansion and reweighting in one model
- Cost is proportional to posting-list collisions, not just number of non-zeros
- FLOPS penalises squared mean activation per term, encouraging balanced postings
- Separate query and document regularisation strengths

<details markdown="1">
<summary>Model answer</summary>

SPLADE runs a BERT-style encoder; for each input position $i$ it applies the MLM head to get logits $w_{ij}$ over the vocabulary $V$ (about 30k WordPiece terms). Term weight $w_j = \max_i \log(1 + \text{ReLU}(w_{ij}))$. ReLU zeroes most entries, log saturates large ones, max over positions aggregates. The output is a $|V|$-dimensional sparse vector with both terms from the text (reweighted) and new terms (expansion). Query and document are encoded the same way (or the query side is simplified), and the score is the dot product, served by an inverted index with impacts.

Why not L1: the cost of retrieval is not the number of non-zeros per document per se; it is the number of postings traversed, i.e., for each query term, the length of its posting list. L1 pushes all weights toward zero uniformly, so it can leave a few terms active in nearly every document (long lists), which is the worst case for latency.

FLOPS: the expected number of floating point operations for a query-document dot product is $\sum_j P(w_j^{(q)} \ne 0) P(w_j^{(d)} \ne 0)$. Using mean absolute weight over a batch as a smooth proxy, $\mathcal{L}_{\text{FLOPS}} = \sum_j \bar a_j^2$ with $\bar a_j = \frac{1}{B}\sum_i |w_j^{(i)}|$. Squaring the mean penalises terms active across many documents much more than terms active in few, pushing toward a balanced distribution of posting lengths: for a fixed total activation, $\sum_j \bar a_j^2$ is minimised when activation is spread evenly. Using $\lambda_q > \lambda_d$ makes queries very sparse (fewer lists traversed) while documents stay rich.

Practical numbers: with appropriate $\lambda$, SPLADE documents have on the order of 100 to 200 non-zero terms and queries 10 to 30. Quality on MS MARCO (MRR@10 around 0.36 to 0.38 with distillation and hard negatives) far exceeds BM25 (~0.185), and out-of-domain BEIR averages are competitive with or better than strong dense retrievers.

</details>

**Follow-ups:**

- How would you make SPLADE query encoding cheap enough for CPU serving? (Inference-free query side, or a small query encoder; prune query terms.)
- What happens to WAND with SPLADE queries? (Many terms with comparable bounds; weaker pruning.)

**Red flags:**

- Thinks SPLADE weights are only on input tokens.
- Cannot explain why the penalty is squared mean.

#### Q05.9 — doc2query vs query-side expansion
`Level: Senior` · `Type: Design` · `Time: ~10 min`

**Ask:** You want to fix vocabulary mismatch in a lexical system. Compare query expansion (pseudo-relevance feedback, synonyms, LLM rewriting) with document expansion (doc2query). Which would you choose for a 500M document corpus with 20k QPS?

**Listen for:**

- Cost location: query time vs index time
- PRF latency (two passes) and drift
- doc2query hallucination and index growth; filtering
- LLM query rewriting latency and caching for head queries
- Evaluation per query class

<details markdown="1">
<summary>Model answer</summary>

Query expansion: synonyms are cheap but static and context-free ("apple" fruit vs company). PRF (RM3) requires a first retrieval pass, extracting terms from top documents and a second pass, doubling latency and risking topic drift when the first pass is poor. LLM rewriting is powerful but adds tens to hundreds of milliseconds per query unless cached; feasible for head queries offline, expensive for the tail.

Document expansion: generate likely queries per document offline (doc2query-T5, about 20 to 80 samples per passage), append to the indexed text. Zero query-time cost, benefits every query including the tail. Costs: one-time generation over 500M documents (at, say, 2,000 documents per second per GPU for short passages with sampling, that is ~70 GPU-hours per sample batch; realistic totals of hundreds to a few thousand GPU-hours, fine), index growth (expansions can double posting volume), re-generation when documents change, and hallucinated expansions introducing false matches. Doc2query-- filters expansions by a relevance score, cutting index size and improving quality.

Choice: for 500M documents at 20k QPS, document expansion is the clear base layer because it moves cost offline and scales with corpus changes rather than with traffic. Add cached LLM rewriting for head and torso queries where vocabulary mismatch is concentrated (rewrites computed offline and refreshed daily), and avoid PRF on the hot path. Evaluate on query slices: navigational queries should not regress; descriptive and question queries should gain.

If budget allows, learned sparse (SPLADE-doc with expansion) subsumes doc2query with better term weights.

</details>

**Follow-ups:**

- How do you keep expansion fresh as documents change? (Re-expand on change events; prioritise by traffic.)

**Red flags:**

- Proposes running an LLM per query at 20k QPS without caching or cost analysis.

#### Q05.10 — When sparse beats dense
`Level: Senior` · `Type: Concept` · `Time: ~10 min`

**Ask:** A team wants to replace BM25 with a fine-tuned dense retriever for a developer documentation search engine. What will go wrong, and how would you prove it before launch?

**Listen for:**

- Identifiers, error strings, API names, version numbers: exact match
- Out-of-domain generalisation; new APIs after training
- Tokenisation of code-like strings
- Slice-based evaluation and failure analysis
- Hybrid as the likely answer

<details markdown="1">
<summary>Model answer</summary>

Developer docs are full of exact strings: function names (`torch.nn.functional.scaled_dot_product_attention`), error messages, config keys, version numbers. Dense models compress text into a few hundred dimensions trained to capture semantic similarity; they map `getUserById` and `getUserByName` close together, and an unseen identifier added after training (new API) has no learned meaning. Expect regressions on navigational and error-message queries, which are often the highest-value queries (users stuck on an error). Dense also struggles with negation and with specific numbers ("v2.3 deprecation").

Where dense wins: "how do I make my training run faster" style conceptual questions that do not share vocabulary with the answer.

How to prove it: build a query set stratified by class (identifier lookups, error messages, conceptual questions, how-to), from logs plus labelled judgements. Compare BM25, dense, and hybrid per slice, not just in aggregate; aggregate nDCG will hide that identifier queries regressed 30% while conceptual queries improved 15%. Examine the exact-match success rate (does the doc containing the exact identifier appear in top-3?). Also test freshness: index new docs that mention identifiers absent from training data.

Expected outcome: hybrid (BM25 or SPLADE plus dense, fused or unioned before a cross-encoder) dominates both. Launch hybrid with a guardrail on identifier-query success.

</details>

**Follow-ups:**

- How would you make dense handle identifiers better? (Character or subword-aware tokenisation, training with identifier hard negatives; still keep lexical.)

**Red flags:**

- Evaluates only aggregate metrics.
- "Dense is strictly better because it is neural."

#### Q05.11 — Implement DAAT top-k with WAND
`Level: Senior` · `Type: Coding` · `Time: ~20 min`

**Ask:** Implement WAND top-$k$ retrieval over in-memory posting lists with precomputed per-term score contributions and upper bounds.

**Listen for:**

- Correct pivot logic and cursor advancement
- Heap threshold maintenance
- Handles exhaustion of lists
- Explains complexity and what a production version adds (skips, blocks, compression)

<details markdown="1">
<summary>Model answer</summary>

```python
import heapq
from bisect import bisect_left

class Cursor:
    def __init__(self, postings, ub):
        # postings: sorted list of (doc_id, score_contribution)
        self.docs = [d for d, _ in postings]
        self.scores = [s for _, s in postings]
        self.i = 0
        self.ub = ub

    def doc(self):
        return self.docs[self.i] if self.i < len(self.docs) else float("inf")

    def score(self):
        return self.scores[self.i]

    def next(self):
        self.i += 1

    def next_geq(self, target):
        # skip to first posting with doc_id >= target (binary search stands in for skip pointers)
        self.i = bisect_left(self.docs, target, lo=self.i)


def wand_topk(term_postings, k):
    cursors = [Cursor(p, max(s for _, s in p)) for p in term_postings if p]
    heap = []  # min-heap of (score, doc_id)
    theta = 0.0
    while True:
        cursors.sort(key=lambda c: c.doc())
        acc, pivot = 0.0, None
        for idx, c in enumerate(cursors):
            if c.doc() == float("inf"):
                break
            acc += c.ub
            if acc > theta:
                pivot = idx
                break
        if pivot is None:
            break
        pdoc = cursors[pivot].doc()
        if cursors[0].doc() == pdoc:
            score = 0.0
            for c in cursors:
                if c.doc() == pdoc:
                    score += c.score()
                    c.next()
            if len(heap) < k:
                heapq.heappush(heap, (score, pdoc))
            elif score > heap[0][0]:
                heapq.heapreplace(heap, (score, pdoc))
            if len(heap) == k:
                theta = heap[0][0]
        else:
            # advance a cursor preceding the pivot (here, the one with most postings left)
            cands = [c for c in cursors[:pivot] if c.doc() < pdoc]
            max(cands, key=lambda c: len(c.docs) - c.i).next_geq(pdoc)
    return sorted(heap, reverse=True)
```

Correctness argument: when the pivot is chosen, all documents with ids below `pdoc` can only match terms before the pivot, whose bound sum is at most $\theta$, so they cannot enter the heap (strictly greater required). Fully scoring the pivot sums contributions of all cursors positioned on it; cursors after the pivot with the same doc id are included because the loop checks all cursors.

Production additions: compressed blocks with skip lists instead of `bisect`, block-max shallow checks (BMW), a better choice of which cursor to advance, per-term upper bounds stored in the dictionary, and early termination budgets.

</details>

**Follow-ups:**

- How would you add Block-Max? (Per-block maxima; check sum of block maxima at pivot before full evaluation.)

**Red flags:**

- Scores every document in the union.
- Pivot logic that can skip qualifying documents.

#### Q05.12 — Same query, different ranking on every refresh
`Level: Senior` · `Type: Debugging` · `Time: ~10 min`

**Ask:** A sharded BM25 search cluster (20 shards, documents routed by tenant id) returns a different top 10 for the same query depending on which replica answers. Rankings also drift after every bulk update, though no document in the top 10 changed. A new tenant with a niche vocabulary complains that its documents rank strangely low. Diagnose.

**Listen for:**

- Statistics are per shard (or per segment), not global
- Routing by tenant creates heavily skewed per-shard term distributions
- Deleted documents still count in $n_t$ and $N$ until segments merge, so replicas that merged at different times differ
- Fixes: distributed frequency collection (a DFS-style pre-query), global statistics snapshots, or random routing
- Testing: replay the query with explain output on two replicas and compare idf and avgdl

<details markdown="1">
<summary>Model answer</summary>

Three mechanisms combine here, all about where BM25 gets its corpus statistics.

**1. Per-shard IDF.** Each shard computes $N$, $n_t$ and $\text{avgdl}$ from its own documents. With random routing and large shards, these statistics are close to the global ones and nobody notices. With routing by tenant they are not. Suppose the niche tenant's documents all live on shard 7. On shard 7 its domain terms (say "tokamak") appear in 30% of documents, giving a low IDF. On other shards those terms barely occur, giving a high IDF. A query hitting all shards merges scores computed on different scales. Shard 7's genuinely relevant documents get the low IDF and lose to stray matches elsewhere that got the high IDF. That is the niche tenant's complaint.

**2. Deleted documents and merges.** In Lucene-style engines an update is a delete plus an insert. Deleted documents stay in their segment, marked deleted, until a merge rewrites it. Index statistics typically still count them. So after a bulk update, $N$ and $n_t$ are inflated by ghost documents. Primary and replica shards merge segments independently, so at any moment they hold different numbers of ghosts and compute slightly different IDFs. Small IDF differences reorder near-tied documents. That explains "different top 10 depending on which replica" and "drift after updates without content changes".

**3. avgdl drift.** The same deleted-document effect shifts $\text{avgdl}$, which moves length normalisation for every document.

**Diagnosis.** Run the same query with explain or debug scoring against two replicas. Compare the idf and avgdl components for each term. If they differ while tf is identical, it is statistics. Check deleted-document ratios per shard and segment counts per replica.

**Fixes, in order of cost:**

- **Distributed frequency pass (DFS).** Before scoring, the coordinator gathers $n_t$ and $N$ from all shards and sends global values back. This costs an extra round trip per query. It is worth it for low-QPS or high-stakes queries and on small indexes, where skew is worst.
- **Global statistics snapshot.** Compute corpus statistics offline every few hours and ship them to all shards as a fixed table. Ranking becomes deterministic and stable across replicas. The cost is slight staleness for brand-new terms.
- **Routing choice.** If tenants never search each other's data, per-tenant statistics are arguably *right*. The bug is mixing scores across tenants. Either filter to one tenant (then per-shard statistics equal per-tenant ones), or use global statistics for cross-tenant search.
- **Merge policy.** Expunge deletes more aggressively, or schedule forced merges after bulk loads, to cut ghost documents.
- **Determinism for tie-breaks.** Add a stable secondary sort (doc id) so that near-ties do not flip between replicas.

A production note: users perceive non-determinism as a bug even when both rankings are equally good. Replica-consistent ranking is a product requirement, not a nicety, especially for paginated results. Page 2 from another replica can show items already seen on page 1.

</details>

**Follow-ups:**

- Does this affect learned sparse retrieval like SPLADE? (Much less. Weights come from the model, not corpus statistics. That is an underrated operational advantage.)
- How do you write a regression test for it? (A golden-query set run against every replica, asserting identical top-k.)

**Red flags:**

- Blames the "ANN index" or random seeds in a lexical engine.
- Proposes increasing replica count without understanding statistics.

#### Q05.13 — Why you must not sum per-field BM25
`Level: Senior` · `Type: Coding` · `Time: ~15 min`

**Ask:** Documents have a title and a body. A junior engineer scores each field with BM25 and adds the scores with weights. Explain why this is wrong in principle, show the BM25F alternative, and write the scoring function.

**Listen for:**

- Summing saturated per-field scores lets a term saturate *once per field*, over-rewarding a term that appears in several fields
- BM25F: normalise tf per field, weight, sum into a pseudo-tf, *then* saturate once
- Per-field $b_f$, field weights $w_f$, one $k_1$
- IDF computed once per term at document level, not per field
- Mention that learned rankers often make this moot, but first-stage retrieval still needs it

<details markdown="1">
<summary>Model answer</summary>

**The problem.** BM25's saturation $\frac{\text{tf}(k_1+1)}{\text{tf}+K}$ encodes the idea that after a few occurrences we are confident the document is about the term. If you compute that per field and sum, a term appearing once in the title and once in the body gets two near-full contributions. A term appearing twice in the body gets one contribution on the flat part of the curve. The eliteness argument says evidence for "is this document about $t$" should be pooled *before* saturating. Per-field summing also lets a long-body document with many weak matches beat a document with a strong title match, because each field's contribution is capped separately, so the caps add up.

There is a second bug: per-field IDF. "Review" might be rare in titles and common in bodies, and per-field IDF gives it wildly different weights across fields. It is still one term with one level of informativeness for the document.

**BM25F** (Robertson, Zaragoza and Taylor, 2004). For each field $f$, length-normalise the field tf:

$$
\tilde{\text{tf}}_f(t,d) = \frac{\text{tf}_f(t,d)}{1 - b_f + b_f \cdot \frac{\ell_f(d)}{\overline{\ell_f}}}
$$

Combine with field weights into one pseudo-frequency, then saturate once:

$$
\tilde{\text{tf}}(t,d) = \sum_f w_f \, \tilde{\text{tf}}_f(t,d), \qquad
s(q,d) = \sum_{t \in q} \text{idf}(t) \, \frac{\tilde{\text{tf}}(t,d)}{k_1 + \tilde{\text{tf}}(t,d)}
$$

(The $(k_1+1)$ numerator factor is a constant per term and is often dropped.) IDF uses document-level $n_t$, meaning documents containing $t$ in any field.

```python
import math
from collections import Counter

def bm25f(query_terms, doc_fields, stats, w, b, k1=1.2):
    """
    doc_fields: {field: list_of_tokens}
    stats: {"N": int, "df": {term: int}, "avglen": {field: float}}
    w, b: {field: float}
    """
    tfs = {f: Counter(toks) for f, toks in doc_fields.items()}
    score = 0.0
    for t in set(query_terms):
        pseudo_tf = 0.0
        for f, toks in doc_fields.items():
            tf = tfs[f][t]
            if tf == 0:
                continue
            norm = 1 - b[f] + b[f] * len(toks) / stats["avglen"][f]
            pseudo_tf += w[f] * tf / norm
        if pseudo_tf == 0:
            continue
        n_t = stats["df"].get(t, 0)
        idf = math.log(1 + (stats["N"] - n_t + 0.5) / (n_t + 0.5))
        score += idf * pseudo_tf / (k1 + pseudo_tf)
    return score
```

**Typical settings.** Title weight 2 to 5x body. $b_{\text{title}}$ low (0.2 to 0.5), since titles are uniformly short. $b_{\text{body}}$ around 0.75.

**Where it ends up in practice.** Lucene-family engines expose this as "combined fields" style queries, distinct from the "best field" or "most fields" modes that do the summing. In a learning-to-rank stack you will still compute per-field BM25 as separate *features*. That is fine, since a model learns how to combine them. The BM25F argument is about the *first-stage score* that WAND prunes on. A mis-combined first stage drops documents that the ranker never gets to see.

Pruning caveat: BM25F upper bounds must be computed on the combined pseudo-tf. Per-field bounds summed give loose bounds and slow WAND.

</details>

**Follow-ups:**

- How do you tune $w_f$ and $b_f$? (Coordinate ascent on NDCG over a labelled set; Bayesian optimisation if there are many fields.)
- Is anchor text a field? (Yes, and usually the strongest one on the web. Its "length" is the aggregated anchor text, which needs care.)

**Red flags:**

- Argues per-field summing is fine because "weights fix it".
- Computes IDF per field without noticing the issue.

### Staff

#### Q05.14 — Making learned sparse fast in production
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** Your SPLADE model improves nDCG@10 by 6 points over BM25, but p99 latency is 8x higher on the same engine. Make it shippable.

**Listen for:**

- Diagnose: query length (terms), posting lengths of expanded terms, impact distribution
- Model-side fixes: stronger FLOPS on queries, inference-free or lightweight query encoder, term pruning, vocabulary filtering of stop-like expansions
- Index-side fixes: impact quantisation, static pruning, doc id reordering, block-max
- Query processing: hybrid BM25-guided traversal, approximate pruning with measured recall loss
- Encoder serving cost on queries

<details markdown="1">
<summary>Model answer</summary>

Diagnose first. Distribution of non-zero query terms (SPLADE queries often have 30 to 60); posting length per expanded term (expansions to frequent terms like "the", "is", punctuation-like wordpieces are catastrophic); document non-zeros (index size); where time goes (query encoding on CPU vs index traversal).

Model fixes:

1. **Regularisation.** Increase $\lambda_q$ for FLOPS; retrain with distillation to recover quality. Often halves query terms with small quality loss.
2. **Query encoder.** Replace the BERT query encoder with an inference-free one (bag of query tokens with learned per-term weights), as in SPLADE-doc variants; removes encoder latency and reduces query terms to the actual query tokens while documents carry the expansion.
3. **Top-$m$ query term pruning.** Keep only the $m$ highest-weight query terms (e.g., 10 to 15); measure recall.
4. **Stop-expansion filtering.** Disallow expansions to a list of very frequent wordpieces at the document side.

Index fixes:

5. **Impact quantisation** to 8 bits; block-max metadata on impacts.
6. **Static pruning**: drop document postings with low impact (keep top fraction per document or per term).
7. **Document reordering** for tighter block maxima.

Query processing:

8. **Guided traversal**: use BM25 scores (cheap, well-behaved bounds) to drive pruning and add SPLADE impacts for scoring, or two-stage: BM25 or pruned-SPLADE candidates then full SPLADE rescoring.
9. **Unsafe pruning** with threshold factor $F$ tuned against recall@1000.

Target: within 1.5 to 2x BM25 latency with most of the quality gain. Validate with recall@1000 against the exact SPLADE ranking (the reranker needs depth) and end-to-end nDCG after reranking.

</details>

**Follow-ups:**

- Which loss in quality is acceptable? (Measured end to end after the cross-encoder, not at retrieval.)

**Red flags:**

- "Just add more machines" without analysing posting lengths.

#### Q05.15 — Tuning BM25 for a product catalogue
`Level: Staff` · `Type: Debugging` · `Time: ~10 min`

**Ask:** In a marketplace, sellers stuff titles with repeated keywords and long attribute lists. BM25 rewards them. Diagnose using the formula and fix it.

**Listen for:**

- Saturation limits repetition but not breadth stuffing
- Length normalisation interacts with stuffing; $b$ choice
- BM25F with field caps; dedupe repeated tokens
- Non-lexical signals and ranker features; spam classifier
- Evaluate on stuffed vs clean listings

<details markdown="1">
<summary>Model answer</summary>

Two stuffing patterns:

- **Repetition** ("phone case phone case iPhone case"). BM25's saturation caps the benefit at $k_1+1$ times IDF per term; with large $k_1$ the cap is high. Lower $k_1$ (e.g., 0.5 to 0.9 for titles) so tf 1 gets most of the credit. Better: deduplicate tokens in titles at index time (binary tf for the title field).
- **Breadth** (listing every compatible model and every synonym). This matches many queries; each match is a single occurrence, so saturation does nothing. Length normalisation helps: a title three times the average length with $b = 0.75$ has $K = 2.5 k_1$, reducing each match's weight. For titles, *raise* $b$ (or cap allowed title length) to penalise long titles more, the opposite of the usual "short documents prefer small $b$" heuristic, because here length is a spam signal.

Structural fixes: BM25F with separate fields (title, attributes, description) with tuned weights and per-field length normalisation, so attributes cannot inflate title matches; caps on per-field length; a listing-quality or spam classifier as a ranker feature and as a retrieval demotion; behavioural features (CTR, conversion with shrinkage) in the ranker so stuffed listings that do not convert sink.

Evaluate: labelled set enriched with stuffed listings; measure precision@10 on head queries and the rank of stuffed vs clean items. Note the adversarial dynamic: sellers adapt, so monitor continuously.

</details>

**Follow-ups:**

- Would SPLADE be more or less vulnerable? (Learned weights reduce repetition effect but expansions may be gamed differently; still need quality signals.)

**Red flags:**

- Suggests only manual rules without understanding the formula's levers.

#### Q05.16 — Multilingual lexical retrieval
`Level: Staff` · `Type: Design` · `Time: ~12 min`

**Ask:** You are launching search in 25 languages including Japanese, Thai, German and Arabic. What breaks in a lexical stack, and how do learned sparse and dense models change the picture?

**Listen for:**

- Tokenisation and segmentation (CJK, Thai without spaces), compounding, morphology, normalisation
- Per-language analyzers vs subword tokenisation
- Low-resource languages: BM25 robust, dense may lack training data
- Multilingual SPLADE vocabulary issues; cross-lingual queries need dense
- Evaluation per language

<details markdown="1">
<summary>Model answer</summary>

Lexical breakage points: segmentation (Japanese, Chinese, Thai lack spaces; need dictionary or model-based segmenters, or character n-grams), compounding (German "Donaudampfschiffahrt" needs decompounding), rich morphology (Arabic, Finnish, Turkish need lemmatisation or stemming; light stemmers matter), script normalisation (Arabic diacritics and letter variants, full-width vs half-width in Japanese, Unicode NFKC), and transliteration (users typing Latin script for Hindi). Each needs an analyzer per language with consistent index- and query-time processing. Language identification of queries (short, ambiguous) must route to the right analyzer, or index with multiple analyzers in parallel fields.

Learned sparse: SPLADE vocabularies are tied to the encoder's tokenizer. Multilingual tokenizers (e.g., XLM-R's 250k SentencePiece) give a large vocabulary; expansions may cross languages; posting balance varies by language. Efficient multilingual learned sparse is less mature; quality varies by language and training data.

Dense: multilingual encoders handle cross-lingual retrieval (query in English, document in German), and do not need language-specific analyzers, but quality on low-resource languages depends on pretraining and fine-tuning data, and identifiers remain a problem.

Plan: per-language BM25 with good analyzers as the base (cheap, robust), multilingual dense for semantic and cross-lingual needs, hybrid fusion, and a multilingual cross-encoder reranker. Evaluate per language with native-speaker judgements; never report only an average across languages since high-traffic languages dominate.

</details>

**Follow-ups:**

- Character n-grams vs a segmenter for Japanese? (n-grams robust, larger index, worse precision; combine.)

**Red flags:**

- Assumes whitespace tokenisation works everywhere.

#### Q05.17 — Capacity plan for a billion-document lexical tier
`Level: Staff` · `Type: Estimation` · `Time: ~15 min`

**Ask:** Plan the serving fleet for first-stage BM25 retrieval over 1 billion documents at 30,000 peak QPS, top-1,000 to a reranker, p99 under 50 ms for this stage. Then tell me what changes if we swap BM25 for a SPLADE-style learned sparse model.

**Listen for:**

- Index size from postings, then shard count from a per-shard memory and latency budget
- Per-shard work scales with documents scored, which depends heavily on $k$ and pruning
- Tail latency at fan-out: p99 of the max over shards, not the mean
- Replicas for QPS, sharding for latency; distinct levers
- SPLADE: more postings per document, longer queries, weaker pruning, so 2 to 10x the compute

<details markdown="1">
<summary>Model answer</summary>

**Index size.** Assume around 300 distinct terms per document and about 1 byte per compressed posting (doc id plus tf). That gives $10^9 \times 300 \times 1\,\text{B} = 300$ GB. Add a dictionary, skip data, block-max metadata and stored document lengths, roughly 20%, for about 360 GB. Positions are excluded; we verify phrases in a later stage.

**Shard size from latency.** The per-shard cost of one query is the number of postings decoded and documents scored. With Block-Max WAND and $k = 1000$, the threshold stays low for longer than with $k = 10$, so pruning is less effective. A reasonable empirical anchor: a single core handles a few tens of millions of documents per shard at around 10 to 20 ms for typical 3 to 4 term queries at $k = 1000$. Pick **25M documents per shard**, giving **40 shards** of about 9 GB each. Each fits comfortably in RAM with room for the page cache.

**Tail latency at fan-out.** The coordinator waits for all 40 shards. If each shard's p99 is 20 ms, then the probability that all 40 respond within their p99 is $0.99^{40} \approx 0.67$. So a third of queries see at least one shard at or beyond its p99. The query-level p99 is governed by roughly the per-shard p99.975. Budget per-shard p99.9 at about 30 ms to hit 50 ms end to end after merge and network overhead. Mitigations: hedged requests (send to a second replica after the p95 time), partial results with a shard timeout, and keeping shards small.

**Replicas from throughput.** With per-shard service time around 10 ms mean, one core sustains about 100 QPS per shard at full utilisation. Plan for 50% utilisation to protect the tail, so 50 QPS per core per shard. 30,000 QPS needs 600 cores per shard *group*, the same for each of the 40 shards. With 32-core machines each holding one shard replica, that is about 19 replicas per shard, or 760 machines. Round up for N+2 redundancy per zone across 3 zones: roughly **850 to 900 machines**. Alternatively, pack 2 to 3 shards per machine if memory allows. Total core count is the invariant; packing is a bin-packing and failure-domain decision.

Sanity check on cost drivers: 40 shards × 30,000 QPS = 1.2M shard-queries per second. Everything above follows from service time per shard-query. A 2x pruning win halves the fleet.

**Swapping in SPLADE.**

- **Index:** documents expand to around 100 to 300 *non-zero* terms after FLOPS regularisation, but these include expansion terms that hit long posting lists. Postings grow 1.5 to 3x, and impact scores need quantised weights (8 bits) instead of tf.
- **Queries:** query expansion produces 20 to 50 weighted terms instead of 3 to 4. WAND pivoting degrades with many terms. Score upper bounds are looser because the learned weights are not tied to document length.
- **Net:** without mitigation, 3 to 10x more compute per query. Mitigations: query-side pruning to the top 10 to 20 terms, a lighter query encoder (or inference-free query side), stronger FLOPS regularisation, and clustered or block-max-aware index layouts tuned for learned weights (Seismic-style approximate methods). Plus a GPU or CPU fleet for the query encoder. These typically bring it to 1.5 to 3x BM25 cost.
- **Decision:** you justify the extra fleet with the recall gain at $k = 1000$ *measured after reranking*. Often the reranker recovers most of BM25's ranking errors. What it cannot recover is recall, so measure recall@1000 on the head and tail slices.

</details>

**Follow-ups:**

- Would you shard by document or by term? (By document. Term partitioning has terrible load imbalance and multi-term query cost.)
- How does reducing $k$ from 1,000 to 200 change the fleet? (Pruning tightens; often 2 to 3x faster. Check the reranker's recall curve first.)

**Red flags:**

- Sizes shards by memory alone and ignores latency.
- Uses mean latency and ignores fan-out tail amplification.

#### Q05.18 — Freshness versus tail latency in near-real-time indexing
`Level: Staff` · `Type: Debugging` · `Time: ~15 min`

**Ask:** A marketplace search team cut the index refresh interval from 30 seconds to 1 second so that new listings appear immediately. Since then p99 latency has tripled in bursts, CPU on data nodes is up 40%, and relevance on price-sorted queries got slightly worse. Explain the mechanism and propose an architecture that gets freshness without the regression.

**Listen for:**

- Segment-based indexes: each refresh creates a new small segment
- More segments means more per-query overhead and more merging
- Merges compete with queries for CPU and IO, and evict the page cache
- Updates are delete plus reinsert; churn on prices creates ghost documents
- Architecture: separate the fast-changing attributes from the text index; a small real-time tier plus a large stable tier

<details markdown="1">
<summary>Model answer</summary>

**Mechanism.** Lucene-family engines write immutable segments. A refresh makes the in-memory buffer searchable by flushing it as a new segment. At a 1-second refresh on a busy index you create around 3,600 tiny segments per hour per shard. Three things follow.

1. **Per-query cost grows with segment count.** A query runs its posting-list iteration, WAND state, and top-$k$ collection once per segment, then merges results. Hundreds of segments mean hundreds of small dictionary lookups and cursor setups. Fixed per-segment overhead dominates for short queries.
2. **Merging becomes continuous.** The merge policy combines small segments into bigger ones. Merges are CPU- and IO-heavy, rewrite data, and push hot postings out of the page cache. The p99 bursts line up with merge activity. Check by overlaying merge-thread time on the latency graph; this is almost always the smoking gun.
3. **Price churn creates ghosts.** Sellers reprice constantly. Each price change reindexes the whole document: a delete plus an add. Deleted documents still sit in segments until merged and are still visited during iteration, then filtered by the live-docs bitmap. The deleted fraction on hot shards can reach 30 to 50%, which wastes work and inflates $N$ and $n_t$. That skews IDF and is a plausible source of the small relevance shift. Price-sorted queries also suffer because sorting walks doc values across many segments with many deleted entries.

**Short-term fixes.**

- Refresh at 5 to 10 seconds; 1 second is rarely needed for *text*.
- Tune the merge policy: cap merge threads, raise the floor segment size, and schedule heavy merges off-peak.
- Use partial updates for price only if the engine supports in-place doc-value updates. Otherwise see below.

**Architecture that separates concerns.**

```mermaid
flowchart LR
  Q[Query] --> T[Text retrieval - stable tier]
  Q --> R[Real-time tier - last 10 min of new listings]
  T --> M[Merge candidates]
  R --> M
  M --> A[Attribute join - price stock from KV store]
  A --> F[Filter and rank]
```

- **Split volatile attributes out of the inverted index.** Price, stock and promotion flags live in a fast key-value or columnar store keyed by doc id and are joined at ranking time. Price changes then never touch the text index. This one change usually removes most of the churn.
- **Two tiers for new documents.** A small real-time index, minutes of data with aggressive refresh, is cheap because it is tiny. The large main index refreshes slowly and merges calmly. Query both and merge. Periodically roll the real-time tier into the main one.
- **Price filters and sorts** for "under 50" style queries can use the attribute store with a bitmap filter rather than an indexed range field, or you keep a coarse price bucket in the index (which changes rarely) and refine against the store.

**What to say about relevance.** Check whether the relevance dip comes from statistics drift (ghost documents) or from rank features that read stale attributes during the reindex window. Re-run the offline evaluation set against a force-merged snapshot. If relevance recovers, it was statistics.

The trade-off to name explicitly: the join architecture adds a network hop and a consistency question. The text index and the attribute store can disagree for a few seconds. For a marketplace, showing a listing with a slightly stale snippet but a correct price is the right failure mode. The reverse, a correct snippet with a wrong price, causes complaints and sometimes legal exposure.

</details>

**Follow-ups:**

- How would you test the fix before rollout? (Replay production query and update logs together against a staging cluster. Read-only replay misses the merge interaction entirely.)
- When is 1-second freshness really needed? (Breaking news, auctions, inventory going to zero. Handle the last one with the attribute store, not the index.)

**Red flags:**

- Proposes "add more nodes" without identifying segments and merges.
- Unaware that updates are delete plus add in segment-based indexes.

### Principal

#### Q05.19 — Migrating a legacy lexical engine
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Your company has a decade-old lexical search engine with thousands of hand-tuned rules, synonyms and boosts, serving 100k QPS. Leadership wants "neural search". Lay out the multi-year strategy.

**Listen for:**

- Inventory and measure what rules do; many encode business logic not relevance
- Incremental path: add learned components behind existing interfaces (reranker first, then hybrid retrieval, then learned sparse)
- Evaluation infrastructure as prerequisite
- Build vs buy for the engine; open-source vs managed
- Risk management, rollback, team skills

<details markdown="1">
<summary>Model answer</summary>

Principle: replace the parts where learning has the most leverage first, behind stable interfaces, with evaluation infrastructure built before any model.

Phase 0 (quarter 1 to 2): **evaluation and observability.** Human-labelled judgement sets stratified by query class and business vertical; offline replay of logged queries; online A/B platform integration; interleaving for sensitive comparisons. Inventory rules: classify into relevance hacks (synonyms, boosts), business logic (promotions, legal, merchandising), and bug workarounds. Measure each rule's traffic and impact via holdouts. Many rules will be dead or harmful.

Phase 1 (2 to 3 quarters): **neural reranker** on top of the existing candidate set (cross-encoder or a GBDT with neural features). Highest return per risk: retrieval untouched, easy rollback, measurable lift. Learn to serve transformer models at 100k QPS (distillation, GPU serving).

Phase 2 (year 1 to 2): **hybrid retrieval.** Add a dense retriever as an additional source with quotas; fuse. Retire relevance-hack rules that the models now subsume, verified by holdouts. Keep business rules as explicit, owned, auditable policies in a separate layer.

Phase 3 (year 2+): **learned sparse** replacing or augmenting BM25 inside the inverted index (SPLADE with efficient query encoders), or document expansion as a cheaper intermediate step. Evaluate whether to move to a modern engine (open-source search engines with vector support vs managed services vs in-house) based on scale, filtering, freshness and cost; the decision is driven by total cost of ownership and the team's ability to operate it.

Risks: losing tribal knowledge encoded in rules (mitigate with inventory and holdouts), regressions on rare but critical query classes (slice guardrails), serving cost (budget explicitly), team skill gaps (hire and pair). Success metrics: search success rate, reformulation rate, revenue per search, and engineering velocity (time to fix a relevance bug).

</details>

**Follow-ups:**

- A VP wants to skip to "LLM answers". How do you respond? (Retrieval quality is the bottleneck for any RAG experience; same roadmap feeds it.)

**Red flags:**

- Big-bang replacement.
- Ignores business rules embedded in the legacy system.

#### Q05.20 — The portfolio decision: sparse, dense, or both
`Level: Principal` · `Type: Strategy` · `Time: ~15 min`

**Ask:** Given limited infrastructure budget, should your organisation standardise on learned sparse, on dense vector retrieval, or maintain both, across web search, enterprise search and recommendations? Defend your position.

**Listen for:**

- Different products have different needs (exact match, personalisation, cross-lingual)
- Infrastructure cost of maintaining two index types vs quality gains of hybrid
- Learned sparse reuses inverted-index infra; dense needs ANN infra; recommendations are naturally dense
- Engines supporting both reduce operational cost
- Decision framed with measured gains and total cost, and revisited

<details markdown="1">
<summary>Model answer</summary>

Position: maintain both, but as one platform, and choose the default per product.

- **Recommendations** are naturally dense: user-item affinity is not lexical, personalisation requires user towers, and items may be non-textual. Sparse adds little except for text-heavy item features.
- **Web and product search** benefit from hybrid: lexical handles identifiers, rare entities and freshness; dense handles semantics. Published and internal evidence consistently show hybrid beats either by a few points, and gains concentrate on high-value tails.
- **Enterprise search** is out-of-domain by nature (each customer's corpus differs, no training labels); learned sparse and BM25 generalise better zero-shot, and interpretability plus access control on postings matter. Sparse first, dense optional.

Cost argument: the expensive thing is not two scoring functions; it is two serving stacks, two update pipelines and two on-call rotations. So invest in a platform that supports inverted and vector indexes with common sharding, replication, filtering, real-time updates and observability (many modern engines do; the build vs buy decision depends on scale). Then the marginal cost of hybrid is mostly compute and memory, which can be justified per product by measured lift.

Revisit: the frontier moves (multi-vector, generative retrieval, LLM rerankers). Keep the retrieval interface abstract (candidates plus scores plus provenance) so new sources plug in.

</details>

**Follow-ups:**

- What evidence would make you drop sparse entirely for search? (Dense matching sparse on identifier and OOD slices, measured; unlikely soon.)

**Red flags:**

- Dogmatic "dense wins" or "BM25 is enough" without product distinctions.

#### Q05.21 — Post-mortem: the quarter rare entities disappeared
`Level: Principal` · `Type: Strategy` · `Time: ~15 min`

**Ask:** A search team replaced BM25 with a hybrid in which the dense retriever received 80% of the candidate quota, after a strong aggregate A/B result. Three months later, support tickets showed that searches for specific product model numbers, new brand names and people's names were failing, and a key enterprise customer escalated. Write the post-mortem and the systemic fixes.

**Listen for:**

- Aggregate metrics dominated by head and descriptive queries hid tail regressions
- Static quotas starving the lexical source on identifier-like queries
- New entities after the dense model's training cutoff; no freshness of semantics
- Missing slice guardrails and regression suites in launch criteria
- Fixes in architecture (query-type routing, guaranteed exact-match path) and in process (slice-based launch review, owner for tail quality)

<details markdown="1">
<summary>Model answer</summary>

Root cause: a launch decision made on an aggregate metric whose weight sat on query classes where dense helps, with no guardrails for classes where dense is known to fail. Nothing in the process forced anyone to look at the tail.

Mechanism: identifier, brand and name queries are a small share of traffic but high-value. The dense model maps unseen strings ("XR-7720B", a brand launched last month) to fuzzy neighbourhoods; lexical would have matched them exactly, but with only 20% of the quota, and RRF or a fixed quota diluting the lexical list, the exact match often fell out of the candidate set before the reranker. New entities compound over time: every week, more entities postdate the dense model's training data, which is why the problem grew over three months rather than appearing at launch.

Contributing factors: the A/B ran for two weeks on aggregate success metrics; no slice analysis by query class; no regression suite of known-item queries; quotas static rather than query-dependent; customer-facing enterprise tenants with different query mixes were not analysed separately.

Fixes:

1. **Guaranteed exact path.** Identifier and quoted-string detection routes to a lexical or identifier index whose top results are always included in the candidate set, independent of fusion.
2. **Query-dependent allocation.** A query classifier, then learned fusion or per-class quotas, tuned on recall-against-reranker per class.
3. **Freshness of semantics.** Periodic dense retraining including new entities; lexical remains the safety net in between.
4. **Launch criteria.** Slice guardrails (known-item success rate, rare-entity recall, per-tenant metrics for enterprise) that block launches regardless of aggregate gains; a standing regression suite seeded from support tickets.
5. **Ownership.** Someone owns tail quality and has veto in launch review.

Lesson: hybrid retrieval is a portfolio, and portfolio decisions made on averages will eventually fail on the tails, which is where the most expensive customers live.

</details>

**Follow-ups:**

- How would you detect such regressions automatically? (Monitor null-result and reformulation rates by query class; alert on class-level drift.)

**Red flags:**

- Proposes "retrain the dense model more often" as the only fix.

#### Q05.22 — Build, buy, or consolidate the retrieval engine
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** The company runs three retrieval stacks: a heavily customised open-source lexical engine for product search, a managed vector database bought last year for RAG, and an in-house C++ engine for ads matching. A VP wants to consolidate onto one "hybrid" platform within 18 months. Make the recommendation and lay out the plan.

**Listen for:**

- Starting from workload characteristics, not vendor features
- Separating the *engine* decision from the *platform* decision (APIs, schemas, evaluation, feature serving)
- Honest costs: migration risk, relevance parity, team skills, lock-in
- A staged plan with an exit criterion at each step
- Willingness to recommend partial consolidation

<details markdown="1">
<summary>Model answer</summary>

**Start with the workloads, because they are not the same problem.**

| Workload | Dominant need | Latency | Update pattern |
|---|---|---|---|
| Product search | Lexical precision, facets, filters, BM25F, sort | 50 to 150 ms | High attribute churn |
| RAG retrieval | Semantic recall, chunk metadata, ACL filters | 100 to 500 ms tolerated | Bulk re-embeds |
| Ads matching | Boolean targeting, budgets, very high QPS | under 10 ms | Constant campaign edits |

Ads matching is a Boolean-expression retrieval problem (match the *query and user* against targeting predicates) with strict latency and pacing integration. General-purpose engines do this poorly. The in-house C++ engine probably exists for a reason. Consolidating it onto a general hybrid platform is the highest-risk, lowest-reward move. My first recommendation is to **exclude ads matching from the engine consolidation** and include it only in the shared platform layer.

**Separate engine from platform.** Most of the cost of three stacks is not three engines. It is three of everything around them: analyzers and tokenisation, embedding pipelines, schema management, evaluation harnesses, query logging, A/B plumbing, and on-call. A consolidated **retrieval platform** standardises:

- one query and document schema and one analyzer library, so lexical behaviour is consistent across surfaces;
- one embedding service with versioning (see [Bi-encoders and contrastive learning](./06_bi_encoders_and_contrastive_learning.md));
- one offline evaluation harness with golden sets per surface;
- one candidate API ("give me top-$k$ with scores and provenance") that hides the engine.

This captures perhaps 60 to 70% of the duplicated-effort savings at a fraction of the risk.

**Then the engine decision for product search plus RAG.** Hybrid lexical-plus-dense in one engine is now mature in several open-source and commercial options. The evaluation criteria:

1. **Relevance parity**: can it express BM25F, custom analyzers, function scores, and learned sparse fields at parity with today's tuned stack? Measure on golden sets, not feature checklists.
2. **Filtered ANN** with high-cardinality ACL filters (RAG) and attribute filters (product). This is where many vector databases degrade; test with production filter selectivity.
3. **Operational model**: update throughput under churn, rebalancing, multi-tenancy, observability.
4. **Lock-in**: managed services save headcount but own your roadmap and pricing. Keep the candidate API as the abstraction so you can swap.
5. **Total cost** over three years, including people. A managed service that saves three engineers often beats a cheaper self-hosted cluster.

**Plan, 18 months, with gates.**

- **Quarter 1:** platform layer first (schema, analyzer library, evaluation harness, candidate API) wrapped around all three existing engines. No engine changes. Gate: every surface is reachable through the API with no metric loss.
- **Quarters 2 to 3:** bake-off for the product-plus-RAG engine on shadow traffic, with relevance, latency, and cost reports. Gate: parity on golden sets and within 10% on cost.
- **Quarters 4 to 5:** migrate RAG first (lower relevance stakes, younger stack), then product search tail traffic, then head. Interleaving tests for relevance at each step.
- **Quarter 6:** decommission. Decide on ads based on a fresh look, not momentum.

**What I would tell the VP.** "One platform, probably two engines" is the honest answer. The savings come from the platform; the risk comes from the engine migration. Insisting on one engine for ads matching risks revenue to save the cost of a small team.

</details>

**Follow-ups:**

- What would change your mind on ads? (If the general engine meets the latency target with Boolean targeting on a realistic replay, and the in-house team is shrinking anyway.)
- How do you prevent the platform layer becoming a lowest-common-denominator API? (Escape hatches for engine-specific features, with ownership and a deprecation path.)

**Red flags:**

- Picks a vendor in the first two minutes.
- No relevance parity plan; treats migration as an infrastructure task.

#### Q05.23 — When the main caller of your search engine is an LLM
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Over the last year, traffic from LLM agents and RAG pipelines to your lexical search API has grown from 5% to 45% of queries and is still growing. Agents issue long, keyword-dense or natural-language queries, many per task, and read top-20 results rather than clicking. What does this do to your lexical retrieval stack, its metrics, and your three-year roadmap?

**Listen for:**

- Query distribution shift: longer queries, more terms, paraphrase fan-out
- Pruning efficiency collapses with long queries; cost per query rises
- Click-based relevance labels disappear for that traffic; need new feedback signals
- Opportunity: agents can be taught to write good lexical queries; lexical becomes *more* valuable for exact grounding
- A roadmap with separate SLOs and pricing for machine traffic

<details markdown="1">
<summary>Model answer</summary>

**What changes mechanically.**

- **Query length.** Human product or web queries average 2 to 4 terms. Agent queries are often 8 to 30 terms, or whole sentences. With BM25 plus WAND, cost grows faster than linearly in query length: more posting lists, looser pivots, and common terms that a human would never type. Expect 3 to 10x CPU per query.
- **Fan-out.** An agent solving one task issues 5 to 20 reformulations. Peak QPS is no longer tied to human sessions; it can spike with one customer's batch job.
- **Deep reading.** Agents consume top-20 or top-50 results. Ranking quality *below* position 10 now matters, and so does the snippet or chunk boundary.
- **No clicks.** The main source of implicit relevance labels disappears for half the traffic. Your learning-to-rank and BM25 tuning are trained on human behaviour that no longer represents the workload.

**Why lexical gets more valuable, not less.** LLMs are good at semantic reformulation and bad at precision on identifiers, SKUs, error codes, names, and numbers. Dense retrieval is weakest on exactly those. An agent that can issue a precise lexical query ("error E1023 firmware 4.2.1") and get exact matches is the grounding mechanism. Expect lexical and learned sparse to be the precision anchor of agentic retrieval, with dense handling the paraphrase cases.

**Roadmap, three horizons.**

*Next two quarters: protect the system.*

- Classify traffic as human or machine at the API (keys, user agents, query shape). Give separate SLOs, quotas, and cost attribution. Machine traffic should not degrade human p99.
- Query-side controls for long queries: term budget (keep the top-$n$ by IDF), automatic stopword-style pruning of low-IDF terms, and unsafe WAND with a mild threshold factor for machine traffic, where top-k exactness matters less than throughput.
- Cache aggressively; agent reformulations are highly repetitive across tasks.

*Year one: new feedback and new interfaces.*

- Build a labelling signal for machine traffic: whether the agent cited or used a retrieved document in its final answer, LLM-as-judge relevance on sampled results calibrated against human labels, and task-level success where available. Treat these as noisy labels, with known biases toward verbose documents.
- Offer a **structured query interface**: fields, filters, must-match terms, phrase operators. Publish it as a tool schema. Agents follow schemas well, and a structured query is much cheaper to execute than a 30-word bag of words.
- Return retrieval *provenance* (which terms matched, which fields) so agents can reformulate intelligently.

*Years two to three: the bets.*

- Learned sparse models trained on agent queries, with inference-free or very light query encoders, to handle verbose queries efficiently.
- Chunk-level indexing as a first-class concept rather than a RAG-team workaround.
- A pricing or internal chargeback model for machine retrieval. Retrieval cost per task becomes a product metric for agent teams.

**Org implications.** The search team's customer is now partly other engineering teams' agents. That needs API product management, versioning discipline, and evaluation suites that include agent workloads. Without that, every relevance change is a silent breaking change for downstream agents. Tie this to the broader agent architecture in [LLM agents, tool use and reasoning](./29_llm_agents_tool_use_and_reasoning.md).

The thing nobody tells you: the first bad outage from agent traffic is usually not a quality problem. It is a cost and capacity incident, when one internal team's agent loop multiplies query volume overnight. Quotas first, sophistication later.

</details>

**Follow-ups:**

- Would you let agents call the engine directly, or only through a retrieval service? (Through a service. It is where quotas, caching, logging, and query rewriting live.)
- How do you evaluate a ranking change when half the traffic never clicks? (Separate offline suites per traffic class; LLM-judge calibrated on human labels; task-success A/B tests for agent traffic.)

**Red flags:**

- "Just switch everything to dense retrieval, agents speak natural language."
- Keeps optimising click metrics while half the traffic produces none.

## Case study / design exercise

**Prompt.** Design first-stage retrieval for a legal research product: 80M documents (case law, statutes, filings), average 5,000 tokens, queries range from citations ("410 U.S. 113") to Boolean expert queries to natural-language questions. Lawyers demand that exact citations and quoted phrases always work, and that results be explainable. Query p99 budget for retrieval: 150 ms. Budget for a reranker: 200 candidates.

**Constraints to provide on request.** 2,000 peak QPS; documents updated daily (new filings); 15 jurisdictions; labelled judgements for 3,000 queries; GPU budget for indexing is generous, for query time limited.

**Expected phases.**

1. Query taxonomy and requirements (5 min).
2. Index design: fields, analyzers, passage segmentation, citation normalisation (10 min).
3. Scoring: BM25F, phrase/proximity, learned sparse or doc expansion, dense passage retrieval (10 min).
4. Fusion and depth, explainability (5 to 10 min).
5. Evaluation and rollout (5 to 10 min).

| Area | Meets bar (Staff) | Exceeds bar (Principal) |
|---|---|---|
| Query handling | Separates citation, Boolean and natural-language paths | Query classifier with guaranteed exact paths and graceful fallbacks |
| Index design | Passage segmentation, fields, citation normalisation | Positional indexes, doc expansion offline, update pipeline and cost estimate |
| Scoring and fusion | BM25F plus dense hybrid | Learned sparse with efficiency analysis; learned fusion; explainability by design |
| Evaluation | Labelled set and nDCG | Slice guardrails (citation success near 100%), expert review loop, interleaving |

<details markdown="1">
<summary>Reference solution sketch</summary>

**Query taxonomy.** Citations (regex plus normaliser to canonical citation ids, direct lookup in a citation index: exact, sub-millisecond), quoted phrases (positional phrase queries), Boolean expert syntax (parsed to a query tree executed on the inverted index, no fusion), and natural-language questions (hybrid).

**Index.** Segment documents into passages of ~200 to 300 tokens with overlap, keeping document id and section metadata; long documents defeat both BM25 length normalisation and dense encoders. Fields: title or caption, headnotes, body passages, citations. Legal-aware analyzer (keep section symbols, normalise citations, light stemming). Positions stored for phrase queries. Document expansion with doc2query-style generation of legal questions per passage (offline GPU), filtered for relevance.

**Scoring for natural-language queries.** BM25F over fields at passage level plus proximity features; learned sparse (SPLADE-doc with inference-free query side to keep query time CPU-only) as an upgrade; dense passage retriever fine-tuned on judged queries plus synthetic queries, for semantic matches. Aggregate passage scores to documents with max-passage (or top-3 sum).

**Fusion.** Union of top-150 lexical and top-150 dense documents, dedupe to ~200 for the cross-encoder. Explainability: show matched terms and passages (lexical gives this for free; for dense, show the top passage).

**Freshness.** Daily new filings go into a new segment and the dense delta index; tombstones for withdrawn documents.

**Evaluation.** Citation and quoted-phrase success rates as hard guardrails (target 100% on a regression suite); nDCG@10 on judged natural-language queries by jurisdiction; interleaving online with expert users; qualitative review with domain experts.

</details>

## Rapid-fire round

1. BM25 weight at tf 1 for an average-length document, ignoring IDF?
2. BM25 asymptote as tf grows?
3. What does $b = 0$ mean?
4. Why does RSJ IDF go negative?
5. What does WAND need precomputed per term?
6. Why is top-1000 retrieval slower than top-10 with WAND?
7. What does Block-Max add?
8. SPLADE pooling over positions in v2?
9. What does FLOPS penalise?
10. Where does doc2query spend compute?
11. Name one query class where BM25 reliably beats dense.
12. What is BM25F's key difference from summing per-field BM25?
13. What does Dirichlet $\mu$ control?

<details markdown="1">
<summary>Answers</summary>

1. 1 (by construction of the $(k_1+1)$ factor).
2. $(k_1 + 1)$ times IDF.
3. No document length normalisation.
4. When a term appears in more than half the documents, $N - \text{df} < \text{df}$.
5. A score upper bound (max contribution) for the term's posting list.
6. The heap threshold stays low, so fewer documents can be pruned.
7. Per-block score maxima for tighter bounds and skipping without decompression.
8. Max pooling of $\log(1 + \text{ReLU}(\cdot))$.
9. The squared mean activation per vocabulary term, approximating expected posting-list collisions.
10. At indexing time (offline generation), not query time.
11. Exact identifiers, codes, error messages, rare names.
12. It combines weighted term frequencies across fields before saturation.
13. Strength of smoothing toward the collection model; effectively length normalisation and IDF-like weighting.

</details>

## Preparation notes for candidates

- Be able to write BM25 from memory and draw its curve for different $k_1$; derive the IDF from the binary independence model.
- Implement a small inverted index with BM25 and WAND; it takes an afternoon and permanently fixes your understanding of pruning.
- Run Pyserini or a similar toolkit on MS MARCO and BEIR: BM25, doc2query-T5, SPLADE, and a dense retriever; look at per-dataset results to see where each wins.
- Know the efficiency story of learned sparse, not just its quality.
- Traps: claiming dense makes lexical obsolete; ignoring analyzers; describing inverted indexes without compression or skipping.

## Further reading

- Robertson and Zaragoza, 2009, *The Probabilistic Relevance Framework: BM25 and Beyond* — the authoritative derivation of BM25 and BM25F.
- Manning, Raghavan and Schutze, 2008, *Introduction to Information Retrieval* — inverted indexes, compression, scoring fundamentals.
- Zhai and Lafferty, 2001, *A Study of Smoothing Methods for Language Models Applied to Ad Hoc Information Retrieval* — query likelihood and the smoothing-IDF connection.
- Broder et al., 2003, *Efficient Query Evaluation using a Two-Level Retrieval Process* — WAND.
- Ding and Suel, 2011, *Faster Top-k Document Retrieval Using Block-Max Indexes* — Block-Max WAND.
- Turtle and Flood, 1995, *Query Evaluation: Strategies and Optimizations* — MaxScore.
- Nogueira et al., 2019, *Document Expansion by Query Prediction* — doc2query; and Nogueira and Lin, 2019, docTTTTTquery.
- Formal et al., 2021, *SPLADE: Sparse Lexical and Expansion Model for First Stage Ranking* — and SPLADE v2 for distillation and max pooling.
- Paria et al., 2020, *Minimizing FLOPs to Learn Efficient Sparse Representations* — the FLOPS regulariser.
- Lin and Ma, 2021, *A Few Brief Notes on DeepImpact, COIL, and a Conceptual Framework for Information Retrieval Techniques* — uniCOIL and the dense-sparse taxonomy.
- Thakur et al., 2021, *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models* — where BM25 still wins.
- Dai and Callan, 2019, *Context-Aware Sentence/Passage Term Importance Estimation for First Stage Retrieval* — DeepCT.
