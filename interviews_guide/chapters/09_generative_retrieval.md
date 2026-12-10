---
title: "09 - Generative Retrieval"
tags: [interviews, retrieval, generative-retrieval, semantic-ids, rq-vae, recommendation, generative-recommenders]
---

# 09. Generative retrieval

[Contents](../README.md) | [Previous: Cross-encoders](./08_cross_encoders_late_interaction_and_distillation.md) | [Next: Learning to rank](./10_learning_to_rank.md)

> *An index you can only update by retraining is a memory, not an index; design for the day it forgets.*

## Why this matters at Staff and Principal level

Generative retrieval replaces "embed and search" with "decode the identifier": a sequence model reads the query (or a user's history) and emits the identifier of the relevant document or item, token by token, constrained to identifiers that exist. In search it began as a research curiosity, the differentiable search index. In recommendation it has become one of the most consequential architectural shifts of the decade: semantic IDs, TIGER-style next-item generation, and generative recommenders that collapse retrieval and ranking into one large sequence model. Teams like the one this guide hires for are actively deciding how much of their stack to bet on it.

Senior candidates can describe DSI and say "semantic IDs via RQ-VAE". They plateau when asked the questions that decide production viability: what happens when 5% of the catalogue is new every day, why beam search is not top-$k$ retrieval, what codebook collapse does to recall, why collisions are inevitable by a birthday argument, and how you would evaluate a system whose failure modes (invalid IDs, popularity collapse, forgetting) do not exist in dense retrieval.

Staff candidates reason about the mechanics: the identifier is the inductive bias; the trie is the index; the model weights are the corpus. Principal candidates reason about the bet: where generative retrieval genuinely wins (cold-start generalisation through shared prefixes, end-to-end optimisation, scaling laws in recommendation), where it structurally loses (freshness, exact top-$k$, very large dynamic corpora), and how to stage an organisation's migration so that the research bet does not become a production liability. The thing nobody tells you is that most of the wins attributed to "generative retrieval" in recommendation come from *semantic IDs as a representation* and from *scaling sequence models on user histories*; you can often harvest those without replacing your retrieval stack.

## Level calibration

| Dimension | Senior | Staff | Principal |
|---|---|---|---|
| Mechanism depth | Explains DSI and semantic IDs at a high level | Derives RQ-VAE losses, constrained beam search, collision and utilisation statistics | Explains which properties of the ID scheme drive which downstream behaviours and designs the ID scheme as a product |
| Trade-off reasoning | "Generative is end-to-end, dense is scalable" | Quantifies beam vs top-$k$ recall, memory vs parameters, freshness costs | Chooses between hybrid, generative-only and dense-only stacks with a staged migration and kill criteria |
| Freshness and scale | Knows new items are a problem | Proposes continual training, replay, ID assignment for new items, versioning | Designs the corpus-update operating model: ID stability guarantees, re-indexing cadence, cost |
| Evaluation | Recall@k | Invalid-ID rate, new-item recall, coverage, popularity bias, per-level accuracy | Long-term ecosystem metrics and counterfactual tests for catalogue health |
| Influence | Prototypes a model | Owns semantic ID integration in rankers and retrievers | Treats semantic IDs as an org-wide platform with governance |

## Primer: what you must own

This primer covers generative retrieval: the idea of replacing a vector index with a model that directly *writes out* the identifier of the right document or item. It starts with the paradigm and its first systems (DSI and NCI), then spends several sections on the identifier itself, because the way you name documents is the single biggest design choice. After that it covers decoding (constrained beam search), the flagship recommendation system (TIGER), the hard operational problems (scale and freshness), a direct comparison with dense retrieval, the quieter use of semantic IDs as ranking features, large generative recommenders, evaluation and failure modes. Each section opens with the idea in one sentence, builds intuition with a small example, and only then shows the formulas.

### 1. The paradigm: retrieval as decoding

**The idea in one sentence.** Instead of embedding queries and documents and searching an external index, generative retrieval trains one sequence-to-sequence model to output the identifier of a relevant document, token by token.

**Building intuition.** Think of a librarian. A dense retriever is a librarian who turns your question into coordinates, then walks to the shelf whose coordinates are closest. A generative retriever is a librarian who has memorised the catalogue and simply *says* the call number: "section 3, shelf 7, book 42". There is no separate map of the library to consult; the knowledge lives in the librarian's head.

To make this concrete, suppose every document has a two-token identifier, such as `3-7`. Given a query, the model first predicts the first token. Say it gives token 3 a probability of 0.6. Then, *conditioned on having said 3*, it predicts the second token and gives 7 a probability of 0.5. The probability of the full identifier `3-7` is the product, $0.6 \times 0.5 = 0.3$. Retrieval means finding the identifiers with the highest such products.

**The formula.** Dense retrieval learns two encoders, $f(q)$ for queries and $g(d)$ for documents, and searches $\arg\max_d f(q)^\top g(d)$ with an external index (see [Chapter 7](./07_ann_search_and_vector_indexing.md) for how that index works). Generative retrieval instead learns a conditional distribution over document identifiers (docids):

$$
P_\theta(z \mid q) = \prod_{l=1}^{L} P_\theta(z_l \mid z_{<l}, q),
$$

Here $q$ is the query, $\theta$ are the model's parameters, $z = (z_1, \dots, z_L)$ is the docid written as a sequence of $L$ tokens, $z_l$ is the token at position $l$, and $z_{<l}$ means all tokens before position $l$. Each factor is one step of the decoder, exactly like a language model predicting the next word.

**What replaces the index.** Retrieval is decoding: beam search over identifiers, constrained to the set of valid identifiers (Section 7 explains beam search). Two consequences follow:

- **The corpus lives in the parameters.** The model must have memorised which identifier corresponds to which content.
- **The "index" is the prefix trie of valid identifiers.** A trie is a tree in which each path from the root spells out a valid identifier. It stops the model from inventing identifiers that do not exist.

The diagram below shows the full flow, from a query (or, in recommendation, a user's history) to a list of items.

```mermaid
flowchart LR
  Q[Query or user history] --> E[Encoder]
  E --> D[Autoregressive decoder]
  T[Prefix trie of valid IDs] --> D
  D --> B[Constrained beam search]
  B --> R[Top B identifiers mapped to items]
```

**A common confusion.** "Generative" here does not mean the model writes a new document or an answer. It writes an *address*. The output is a pointer into an existing corpus, so this is still retrieval, not retrieval-augmented generation.

### 2. DSI and NCI: the first systems and what they taught us

**The idea in one sentence.** The first generative retrievers showed that a model can memorise a corpus by learning document-to-ID mappings, but it only learns to *retrieve* when it also sees query-like inputs for every document.

**Building intuition.** Imagine teaching a student a library of 100,000 books. You can show them each book and say its call number (memorisation). You can also ask them real questions and tell them which book answers each one (retrieval practice). If you only have real questions for 10,000 of the books, the student has practised answering questions for just 10% of the library. For the other 90,000 books, they know "this text has call number 3-7-1-42", but they have never learned that a *question* about that text should lead to that number. Reading a page and hearing a question are very different inputs. That gap is exactly what DSI exposed and NCI fixed.

**DSI** (Tay et al., 2022, *Transformer Memory as a Differentiable Search Index*). A T5 model (an encoder-decoder transformer) is trained on two tasks at once:

- **Indexing**: input document text (or a prefix of it), output its docid. This is how the model "memorises" the corpus.
- **Retrieval**: input a query, output the docid of a relevant document. This requires labelled (query, doc) pairs, which are available only for a subset of documents.

Two things mattered. First, training multi-task with an appropriate ratio of indexing to retrieval examples. Second, model size: bigger models memorised better. Results on Natural Questions subsets (10K to 320K documents) were competitive with dual encoders (two-tower dense retrievers) at those scales.

**NCI** (Wang et al., 2022, *A Neural Corpus Indexer for Document Retrieval*) improved on DSI with three changes:

1. **Query generation.** A docT5query-style model writes synthetic queries for every document, so that every document has retrieval-task examples. This turned out to be the dominant factor.
2. **A prefix-aware weight-adaptive decoder.** The output projection (the final layer that scores tokens) depends on the position and the prefix. The reason: token "3" at level 1 means something different from "3" at level 2, so it should not share one output vector.
3. **Consistency regularisation**, which encourages stable predictions across slightly perturbed inputs.

The diagram below shows how these training signals combine into one model.

```mermaid
flowchart LR
  D[Document text] -->|indexing task| M[Seq2seq model]
  L[Labelled queries for some docs] -->|retrieval task| M
  G[Synthetic queries for every doc] -->|retrieval task, NCI| M
  M --> O[Outputs docid tokens]
```

**The lesson that survived.** Generative retrieval needs query-like training examples for *every* document. The indexing task alone does not teach the model to map queries to ids. This point comes back at scale (Section 9), where synthetic queries became the most important ingredient.

**Why it matters in practice.** If someone proposes generative retrieval for a corpus where most documents have no queries, the first question is: how good is your query generator on those documents? Weak synthetic queries for the long tail mean weak retrieval for the long tail (see Section 15).

### 3. Docid design: the identifier is the inductive bias

**The idea in one sentence.** How you name documents decides what the model can generalise, because documents that share identifier prefixes share learned decoding paths.

**Building intuition.** Compare two ways of numbering houses. In one city, house numbers are random: number 48213 may sit next to 7. In another city, addresses are hierarchical: country, city, street, house. A courier in the second city who has never visited a particular house can still get to the right street, because the first parts of the address carry meaning. Generative retrieval works the same way. An inductive bias is an assumption built into a model that helps it generalise; here, the identifier scheme *is* that assumption.

**The main schemes.** The table compares the options.

| Scheme | How assigned | Strengths | Weaknesses |
|---|---|---|---|
| Atomic | One new output token per document | Exact, no collisions, simple | Output softmax of size $N$; no sharing between documents; new docs need new parameters |
| Naive string | Arbitrary number tokenised as digits | No extra vocabulary | Arbitrary prefixes carry no meaning; model must memorise random structure |
| Semantic hierarchical | Recursive k-means on document embeddings | Similar docs share prefixes; generalisation through structure | Clustering is fixed by an external embedding; imbalance; updates |
| Learned codes (RQ-VAE) | Residual quantisation of content embeddings | Compact, coarse-to-fine, trainable, controllable vocabulary size | Codebook collapse, collisions, ID drift on retrain |
| Lexical / title IDs | Titles, URLs or n-grams as identifiers | Human-readable, leverages LM pretraining | Ambiguous, non-unique, long |

Here $N$ is the number of documents. An atomic scheme needs a softmax (output layer) with one entry per document, so its size grows with the corpus.

**Hierarchical k-means (DSI semantic IDs).** The recipe has three steps:

1. Embed every document with a pretrained encoder.
2. Cluster into $k$ groups (DSI used $k=10$). Recursively cluster any group larger than $c$ documents (DSI used $c=100$).
3. A leaf with at most $c$ documents assigns each document an index.

The docid is the path of cluster indices plus the leaf index.

**A worked example.** Take $N = 100{,}000$ documents and assume clusters are perfectly balanced. Level 1 splits them into 10 clusters of about 10,000. Each is larger than 100, so level 2 splits each into 10 clusters of about 1,000. Level 3 gives clusters of about 100, which is at most $c$, so recursion stops. Each document then gets a leaf index from 0 to 99. A docid looks like `3-7-1-42`: cluster 3, sub-cluster 7, sub-sub-cluster 1, position 42. In practice clusters are uneven, so some paths are deeper than others.

The diagram shows this recursive split.

```mermaid
flowchart TD
  A[All 100000 docs] --> B[Cluster 3: about 10000 docs]
  A --> B2[Other 9 clusters]
  B --> C[Sub-cluster 7: about 1000 docs]
  B --> C2[Other 9 sub-clusters]
  C --> E[Sub-sub-cluster 1: about 100 docs]
  E --> F[Leaf index 42: docid 3-7-1-42]
```

**Why it matters.** Similar documents share prefixes, so the decoder's early steps are a coarse topical routing decision ("this is about sports"), and later steps make finer distinctions. A model that has learned to route sports queries to prefix 3 can route a new sports query there even if it has never seen the exact target document.

**A common confusion.** Semantic IDs are not free generalisation. The clustering is fixed by an *external* embedding model. If that embedding groups documents badly for your queries, the decoder inherits the mistake and cannot fix it.


### 4. Semantic IDs via RQ-VAE: learned, coarse-to-fine codes

**The idea in one sentence.** Instead of clustering once with a fixed embedding, train a small autoencoder whose bottleneck is a stack of codebooks, so each item gets a short tuple of codes that goes from coarse to fine.

**Building intuition.** Think of describing a colour to a friend over the phone in three passes. First you say "blue" (the biggest, most informative choice). Then you correct the remaining difference: "a bit towards green". Then you correct what is still left: "slightly darker". Each pass describes the *residual*, the part the earlier passes missed. Residual quantisation (RQ) does exactly this with vectors, and a VAE-style autoencoder (an encoder that compresses and a decoder that reconstructs) learns the space in which those passes work well. This is the modern default for semantic IDs in recommendation.

**A small worked example.** Use 2-dimensional vectors and two levels with two codewords each.

- Latent: $z = (0.9, 0.4)$.
- Level 1 codebook: $e^1_0 = (1, 0)$, $e^1_1 = (0, 1)$. Squared distances: to $e^1_0$ it is $0.01 + 0.16 = 0.17$; to $e^1_1$ it is $0.81 + 0.36 = 1.17$. So $c_1 = 0$, and the residual is $r_1 = (0.9, 0.4) - (1, 0) = (-0.1, 0.4)$.
- Level 2 codebook: $e^2_0 = (0, 0.5)$, $e^2_1 = (-0.5, 0)$. Squared distances: to $e^2_0$ it is $0.01 + 0.01 = 0.02$; to $e^2_1$ it is $0.16 + 0.16 = 0.32$. So $c_2 = 0$, and $r_2 = (-0.1, -0.1)$.
- Reconstruction: $\hat z = (1, 0) + (0, 0.5) = (1, 0.5)$, with squared error $0.02$.

The semantic ID is $(0, 0)$. The first code did most of the work; the second refined it.

**The formulas.** Given a content embedding $x$ (for example, from a text encoder applied to item metadata), an encoder produces a latent $z = E(x)$. Residual quantisation uses $L$ codebooks $\{e^l_k\}_{k=1}^{K}$:

$$
r_0 = z, \qquad c_l = \arg\min_k \lVert r_{l-1} - e^{l}_k \rVert^2, \qquad r_l = r_{l-1} - e^{l}_{c_l}, \qquad \hat z = \sum_{l=1}^{L} e^{l}_{c_l}.
$$

Here $r_{l}$ is the residual left after level $l$, $e^l_k$ is the $k$-th codeword of the level-$l$ codebook, $K$ is the codebook size, $c_l$ is the index of the nearest codeword at level $l$, and $\hat z$ is the quantised latent, the sum of the chosen codewords.

The decoder reconstructs $\hat x = D(\hat z)$. The training loss uses a stop-gradient operator $\operatorname{sg}$ (treat its argument as a constant during backpropagation) and the straight-through estimator for the encoder (copy the gradient from $\hat z$ to $z$, because $\arg\min$ has no gradient):

$$
\mathcal{L} = \lVert x - \hat x \rVert^2 + \sum_{l=1}^{L} \Big( \lVert \operatorname{sg}[r_{l-1}] - e^{l}_{c_l} \rVert^2 + \beta \lVert r_{l-1} - \operatorname{sg}[e^{l}_{c_l}] \rVert^2 \Big).
$$

Here $x$ is the input embedding, $\hat x$ the reconstruction, and $\beta$ a weight on the commitment term. Read the three parts one at a time:

1. **Reconstruction term** $\lVert x - \hat x \rVert^2$ trains the encoder and decoder.
2. **Codebook term** moves each chosen codeword toward the residuals assigned to it (the residual is frozen, so only the codeword moves).
3. **Commitment term** ($\beta \approx 0.25$) pulls the encoder output toward its codeword (the codeword is frozen), which keeps the encoder from drifting away from the codebook.

The semantic ID is $(c_1, \dots, c_L)$. It is coarse-to-fine by construction: $c_1$ captures the cluster along the largest variance direction, and later levels refine it.

The diagram shows the data flow through an RQ-VAE.

```mermaid
flowchart LR
  A[Item metadata] --> B[Text encoder: embedding x]
  B --> C[Encoder E: latent z]
  C --> D[Level 1 codebook: pick c1]
  D -->|residual r1| E[Level 2 codebook: pick c2]
  E -->|residual r2| F[Level 3 codebook: pick c3]
  F --> G[Sum of codewords: z hat]
  G --> H[Decoder D: reconstruct x]
  D --> I[Semantic ID c1, c2, c3]
  E --> I
  F --> I
```

**Capacity.** $L$ levels of $K$ codes give $K^L$ cells. TIGER used $L = 3$ and $K = 256$, which gives $256^3 \approx 16.7$ million cells.

**Trade-offs versus the other schemes.** RQ-VAE codes are compact, coarse-to-fine, trainable and let you control vocabulary size. The costs are codebook collapse, collisions and ID drift on retrain (retraining can reassign IDs to existing items). The next two sections cover the first two problems.

### 5. Collisions: unavoidable by arithmetic

**The idea in one sentence.** When many items share a limited number of code cells, some items will receive the same semantic ID, and simple counting shows this happens far sooner than intuition suggests.

**Building intuition.** This is the birthday paradox. With 23 people and 365 possible birthdays, there are $\binom{23}{2} = 253$ pairs of people, and each pair shares a birthday with probability $1/365$. The expected number of shared-birthday pairs is $253 / 365 \approx 0.69$, even though 23 is much smaller than 365. Semantic IDs behave the same way: what matters is the number of *pairs*, which grows with the square of the item count.

**The formula.** With $N$ items and $M = K^L$ cells, even a perfectly uniform assignment yields an expected number of colliding pairs

$$
\mathbb{E}[\text{pairs}] = \binom{N}{2}\frac{1}{M} \approx \frac{N^2}{2M}.
$$

Here $\binom{N}{2} = N(N-1)/2$ is the number of item pairs and $1/M$ is the chance that a given pair lands in the same cell under uniform assignment.

**A worked example.** For $N = 10^6$ and $M = 256^3 \approx 1.68 \times 10^7$:

$$
\frac{N^2}{2M} = \frac{10^{12}}{3.36 \times 10^{7}} \approx 3 \times 10^4 .
$$

So about 30,000 colliding pairs, even though there are almost 17 times more cells than items.

**Why reality is worse.** Real assignments are far from uniform: popular regions of content space are dense, so collisions are much more frequent. And some collisions are correct: genuine near-duplicates (the same product in two colours) *should* land in the same cell. You cannot "train away" collisions; you must resolve them.

**Fixes.** The table compares the three standard options.

| Fix | How it works | Cost |
|---|---|---|
| Disambiguation token | Append an extra level $c_{L+1}$ that enumerates items within a cell; TIGER appends a fourth token | Simple, but the last token is effectively an atomic ID within the cell and carries no semantics |
| More levels or larger codebooks | Increase $M = K^L$ | Lengthens decoding and sparsifies the training signal per code |
| Collision-aware training | Penalise, or re-assign to the second-nearest code at the last level, when a cell is over capacity: balanced assignment | More complex training; slightly worse reconstruction for moved items |

The diagram shows how the disambiguation token resolves a collision.

```mermaid
flowchart LR
  A[Red shirt] --> C[Cell 12-200-7]
  B[Blue shirt] --> C
  C --> D[Collision]
  D --> E[Red shirt: 12-200-7-0]
  D --> F[Blue shirt: 12-200-7-1]
```

### 6. Codebook collapse and utilisation

**The idea in one sentence.** Codebook collapse means many codewords are never selected ("dead codes"), so the effective capacity is only a fraction of $K$, and this quietly damages collisions and decoding.

**Building intuition.** Imagine a library with 256 shelves where librarians put 90% of the books on 10 shelves. The library nominally has 256 shelves, but finding a book on a crowded shelf is hard, and the empty shelves are wasted. In RQ-VAE, only codewords that get selected receive gradient, so selected ones improve and get selected more often. This is a rich-get-richer dynamic.

**Causes.** There are three usual causes:

- Poor initialisation: random codewords that start far from the data are never nearest to anything.
- The encoder output collapsing into a low-dimensional region, so only a few codewords are close to it.
- The rich-get-richer dynamic: only selected codes receive gradient.

**How to measure it.** Compute the perplexity of code usage at each level:

$$
\text{perplexity}_l = \exp\Big(-\sum_k p_{l,k} \log p_{l,k}\Big), \quad p_{l,k} = \text{fraction of items with } c_l = k.
$$

Here $p_{l,k}$ is the share of items whose level-$l$ code is $k$. Perplexity is the exponential of the entropy and reads as "the effective number of codes in use". The ideal is $K$; in collapse, it can be a small fraction of $K$.

**A worked example.** Take $K = 4$.

- Uniform use, $p = (0.25, 0.25, 0.25, 0.25)$: entropy is $\ln 4$, so perplexity is $4$. Full utilisation.
- Skewed use, $p = (0.7, 0.1, 0.1, 0.1)$: entropy is $0.7 \times 0.357 + 3 \times 0.1 \times 2.303 \approx 0.94$, so perplexity is $e^{0.94} \approx 2.56$. All four codes are "used", but effectively only about 2.6 are.
- Half dead, $p = (0.5, 0.5, 0, 0)$: perplexity is $2$.

The middle case shows why the fraction of codes used is not enough on its own. Also track the maximum cell occupancy.

**Fixes.**

- Initialise codebooks with k-means on the first batch of residuals (TIGER does this).
- Reset dead codes to random current residuals.
- Use EMA (exponential moving average) codebook updates instead of gradient updates.
- Use lower-dimensional, L2-normalised latents (cosine codebooks).
- Use balanced or Sinkhorn-style assignment at the last level (Sinkhorn iterations rescale an assignment matrix so each code receives roughly equal mass).

The diagram shows the cause-and-effect chain from collapse to retrieval quality.

```mermaid
flowchart LR
  A[Bad init or encoder collapse] --> B[Few codes selected]
  B --> C[Only those codes get gradient]
  C --> B
  B --> D[Low perplexity, crowded cells]
  D --> E[More collisions]
  D --> F[Uninformative first decoding step]
  F --> G[Weaker beam search]
```

**Why it matters in practice.** Utilisation affects not just capacity but collisions and, downstream, beam-search behaviour. A level-1 code that holds 40% of items makes the first decoding step nearly uninformative: the model's first "routing" decision barely narrows the search.

### 7. Constrained beam search over a prefix trie

**The idea in one sentence.** To make the decoder emit only identifiers that actually exist, store all valid identifiers in a trie and mask every token that would leave the trie, then keep the best $B$ partial identifiers at each step.

**Building intuition.** A trie (prefix tree) is like a phone menu: "press 1 for sales, 2 for support"; after pressing 1 you only hear the sales sub-options. At each decoding step, for each beam, only children of the current prefix are allowed; all other logits are masked to $-\infty$, so their probability becomes zero. Beam search then keeps the $B$ most probable partial paths (the "beams") and extends them.

The diagram shows one decoding step.

```mermaid
flowchart LR
  A[Current beams: B prefixes] --> B[Decoder logits for next token]
  B --> C[Trie lookup: allowed children per prefix]
  C --> D[Mask disallowed tokens]
  D --> E[Score all extensions]
  E --> F[Keep top B prefixes]
  F -->|not finished| A
  F -->|length L reached| G[Return up to B docids]
```

**Two facts every Staff candidate must articulate.**

1. **Beam search is not exact top-$k$.** With beam width $B$, a document is returned only if *every prefix* of its identifier is in the top $B$ partial hypotheses at that step. Log-probabilities of prefixes are upper bounds on those of completions (each extra token adds a non-positive log-probability), so a document whose first token is unlikely but whose completion is confident can be pruned early. This is the *prefix bottleneck*. Dense ANN has an analogous approximation (IVF probes, see [Chapter 7](./07_ann_search_and_vector_indexing.md)), but its errors are independent of the identifier structure.
2. **Recall is capped by $B$.** You cannot retrieve more than $B$ items. Getting 1,000 candidates means beam width 1,000, which costs about $B \times L$ decoder steps of compute per query (batched, but with KV-cache memory $\propto B$). For retrieval-stage candidate counts this is expensive compared with a single ANN lookup.

**A worked example of the prefix bottleneck.** Two-token identifiers, beam width $B = 2$. First-token probabilities: $a = 0.5$, $b = 0.3$, $c = 0.2$. Prefix $a$ has four children $a1, \dots, a4$, each with conditional probability $0.25$, so each full document scores $0.5 \times 0.25 = 0.125$; prefix $b$ is split similarly. Prefix $c$ has a single child $c1$ with conditional probability $1.0$, so $P(c1) = 0.2$, the most probable full document. But after step 1 the beam keeps only $a$ and $b$; $c$ is pruned, and $c1$ can never be returned. A confident completion behind an unlikely first token is lost.

**Cost example.** With $B = 1{,}000$ and $L = 4$ tokens, a query needs about $4{,}000$ beam-token decoder evaluations, and the KV cache must hold 1,000 parallel hypotheses. An ANN index returns 1,000 neighbours in one lookup.

**Implementation.** Use a dict-based trie or a compressed sparse structure on device. In Hugging Face, pass `prefix_allowed_tokens_fn` to `generate`. On GPU at scale, represent each level's allowed transitions as sparse matrices and gather masks, because Python tries do not batch.

```python
def allowed(batch_id, prefix_ids):
    node = trie
    for tok in prefix_ids.tolist()[1:]:  # skip decoder start token
        node = node[tok]
    return list(node.keys())

out = model.generate(input_ids, num_beams=B, num_return_sequences=B,
                     max_new_tokens=L, prefix_allowed_tokens_fn=allowed)
```

### 8. TIGER: generative retrieval for recommendation

**The idea in one sentence.** TIGER treats next-item recommendation as "translate the user's history of semantic IDs into the semantic ID of the next item".

**Building intuition.** Think of a user's history as a sentence written in a special language where each item is a four-syllable word. A sequence-to-sequence transformer reads the sentence so far and writes the next word one syllable at a time. Because similar items share their first syllables, the model learns patterns like "people who watched these thrillers next pick something starting with syllable 17".

**The recipe.** TIGER (Rajput et al., 2023, *Recommender Systems with Generative Retrieval*) has four steps:

1. Embed each item's content (title, brand, category, price text) with a frozen sentence encoder.
2. Train an RQ-VAE: 3 levels of 256 codes; append a collision token, so each item is a 4-token semantic ID.
3. Represent a user's history as the concatenation of the semantic IDs of their past items.
4. Train an encoder-decoder transformer to generate the next item's semantic ID. Retrieve with beam search.

The diagram shows the TIGER pipeline.

```mermaid
flowchart LR
  A[Item content text] --> B[Frozen sentence encoder]
  B --> C[RQ-VAE: 3 levels of 256 codes]
  C --> D[Add collision token: 4-token ID]
  E[User history of items] --> F[Concatenate their semantic IDs]
  D --> F
  F --> G[Encoder-decoder transformer]
  G --> H[Constrained beam search]
  H --> I[Next item semantic IDs]
```

**A worked example.** A user watched items with IDs `17-4-201-0`, `17-4-88-1` and `17-9-3-0`. The encoder input is those 12 tokens in order. The decoder might output `17` (thrillers), then `4` (a sub-genre the user favours), then `150`, then `0`. Constrained beam search ensures `17-4-150-0` is a real item.

**Why it is interesting.**

- **Parameter sharing.** The vocabulary is $L \cdot K$ tokens, not $N$ item embeddings. With $L = 3$, $K = 256$ that is 768 code tokens (plus the collision tokens), whether the catalogue has 100,000 or 10 million items. Memory is independent of catalogue size.
- **Cold start through prefixes.** A new item's semantic ID is computed from its content with the frozen RQ-VAE. Its prefix is shared with similar seen items, so the model can assign it probability through learned prefix patterns, even though the full ID was never a training target. TIGER reports the ability to surface new items given a mixing parameter, a capability atomic-ID models fundamentally lack.
- **Diversity knob.** Sampling temperature at early levels controls topical diversity: a higher temperature on $c_1$ spreads results across topics.

**Its weaknesses.**

- The model can produce semantically valid but non-existent IDs unless constrained.
- The last (collision) token is non-semantic.
- The content-only ID ignores collaborative signal, so two items that are bought together but described differently share no prefix. Later work mixes collaborative embeddings into the quantiser input.

For how sequential recommenders fit into a full stack, see [Chapter 14](./14_recommender_systems_end_to_end.md) and [Chapter 13](./13_user_modeling_and_embeddings.md).

### 9. Scaling to millions and billions

**The idea in one sentence.** Generative retrieval works well on corpora of hundreds of thousands of documents, but as the corpus grows the model must memorise more, see more training data per document and run bigger beams, and the evidence that it keeps up is weak.

**Building intuition.** A student can memorise the call numbers of every book in a school library. Ask the same student to memorise the Library of Congress and two problems appear: there is not enough "brain" for every number, and there is not enough time to study each book. Generative retrieval stores the corpus in model parameters, so it hits both limits.

**What breaks as the corpus grows.**

- **Memorisation capacity.** Atomic and random IDs need parameters proportional to $N$. Semantic IDs help, but the model still has to learn which specific leaf each document occupies.
- **Training data per document.** Synthetic queries for every document become mandatory. Pradeep et al. (2023, *How Does Generative Retrieval Scale to Millions of Passages?*) found that synthetic query generation was the most important ingredient at scale, and that on the full MS MARCO passage corpus (about 8.8M) generative retrieval lagged strong dense retrievers, with naive increases in model size not reliably closing the gap in their experiments.
- **Beam cost.** Retrieving hundreds of candidates needs large beams (Section 7).
- **Training throughput.** Every document must be seen many times (the indexing task) and the corpus must be re-seen to avoid forgetting.

**A worked example of training cost.** Suppose each document needs 10 synthetic queries and each training pair must be seen 5 times. For 100,000 documents that is $100{,}000 \times 10 \times 5 = 5 \times 10^6$ examples. For 8.8M passages it is $4.4 \times 10^8$ examples, 88 times more, before any replay to prevent forgetting. Dense retrieval, by contrast, only needs to encode each passage once.

**Recommendation is different.** In recommendation the target distribution is dominated by a head of popular items, and the model is trained on billions of interactions, not documents. Generative recommenders at industrial scale have reported good results, but often with retrieval targets restricted to a curated or recent pool, or used alongside conventional retrieval.

**The practical position.** At billions of items (ads, UGC, user-generated content), I treat pure generative retrieval as unproven. The practical design is hybrid: generative retrieval as one candidate source among several, with dense and lexical sources covering freshness and the long tail. See [Chapter 4](./04_retrieval_system_architecture.md) for multi-source candidate generation.

The diagram shows that hybrid design.

```mermaid
flowchart LR
  Q[Query or user context] --> G[Generative source: stable head]
  Q --> D[Dense ANN source: tail and fresh items]
  Q --> L[Lexical source: exact matches]
  G --> M[Blender and dedup]
  D --> M
  L --> M
  M --> R[Ranker]
```

### 10. Freshness: the structural weakness

**The idea in one sentence.** Dense retrieval adds a document by encoding it and inserting a vector, in seconds; generative retrieval must teach the model the new identifier, which takes training and risks damaging what it already knows.

**Building intuition.** A dense index is a filing cabinet: to add a file, you drop it in. A generative retriever is a librarian who has memorised where everything is: to add a book, the librarian must study it, and studying a lot of new books can make them forget old ones.

**Four problems, in order of appearance.**

1. **New docs, existing ID scheme.** With semantic IDs, assign the new document an ID via the frozen quantiser. The model may route to the right prefix but has never been trained to emit the final tokens. Continual fine-tuning on new documents (with synthetic queries) is needed.
2. **Catastrophic forgetting.** Fine-tuning on new documents degrades retrieval of old ones. DSI++ (Mehta et al., 2023, *DSI++: Updating Transformer Memory with New Documents*) quantified this and proposed sharpness-aware minimisation (training toward flat minima that are less disturbed by later updates) plus generative memory (replaying pseudo-queries for old documents) to reduce forgetting. Replay costs grow with the corpus.
3. **ID drift.** Retraining the RQ-VAE on a new catalogue changes every item's ID. All downstream consumers (the generative model, rankers using semantic ID features, logs) are invalidated. Semantic IDs need **versioning** with explicit migrations, or a frozen quantiser with periodic, planned re-keying.
4. **Deletions.** Remove from the trie immediately. The model still assigns probability mass to deleted IDs, which wastes beam slots until retraining.

**A worked example of the freshness gap.** Suppose the generative model is retrained weekly and a marketplace adds 2% of its catalogue per day. Just before retraining, about $7 \times 2\% = 14\%$ of items are newer than the model and may be unreachable or poorly ranked through the generative path. A dense index that updates within seconds has essentially no such gap.

**The operational answer.** At most companies, the generative source covers the stable part of the catalogue; a dense or lexical source covers items newer than the last generative training cycle; a blender merges them.

The diagram shows the update lifecycle and where each problem bites.

```mermaid
flowchart TD
  A[New item arrives] --> B[Frozen quantiser assigns ID]
  B --> C[Insert into trie]
  B --> D[Dense index insert: serves now]
  C --> E[Wait for next fine-tune cycle]
  E --> F[Fine-tune with synthetic queries]
  F --> G[Replay old pseudo-queries]
  G --> H[Generative path can emit new ID]
  I[Quantiser retrain] --> J[All IDs change: versioned migration]
```

### 11. Generative vs dense retrieval

**The idea in one sentence.** Dense retrieval keeps the corpus in an external index and scores with one dot product; generative retrieval keeps the corpus inside the model and scores with full decoding, and each choice wins on different axes.

**Building intuition.** Dense retrieval is a fast phone book lookup: you compute your query vector and find the nearest entries. Generative retrieval is asking an expert who has read everything: the answer can reflect a deep reading of your question, but the expert is slow to update and only gives you a short list.

**The comparison.**

| Aspect | Dense retrieval | Generative retrieval |
|---|---|---|
| Corpus storage | External index, $O(N D)$ | Model parameters plus trie |
| Adding items | Encode and insert | Retrain or fine-tune |
| Retrieval | ANN top-$k$, sub-linear | Beam search, cost $\propto B L$ |
| Interaction | Single dot product | Full cross-attention between query and ID prefix |
| Cold start | Content encoder handles new items | Via semantic prefixes, partial |
| Maturity at scale | Very high | Moderate in recommendation, low in web search |

Here $N$ is the number of documents, $D$ the embedding dimension, $B$ the beam width and $L$ the identifier length.

**A worked example of storage.** For $N = 10^7$ documents with $D = 128$ in 16-bit floats, a dense index stores $10^7 \times 128 \times 2 = 2.56 \times 10^9$ bytes, about 2.6 GB (before ANN overhead or compression; see [Chapter 7](./07_ann_search_and_vector_indexing.md)). A generative retriever stores no per-document vectors, only model weights and a trie. The catch is that those weights must actually *memorise* the corpus, which is the scaling problem from Section 9.

**What generative retrieval genuinely offers.**

- Deep query-to-candidate interaction during decoding: the decoder conditions every ID token on the full query, closer to a cross-encoder (see [Chapter 8](./08_cross_encoders_late_interaction_and_distillation.md)) than to a bi-encoder (see [Chapter 6](./06_bi_encoders_and_contrastive_learning.md)).
- End-to-end training without a separate index.
- A single model that can also be optimised for downstream objectives (diversity, preference alignment).

**What it lacks.** Cheap updates, exact top-$k$ semantics, and a track record at web scale.

The decision tree below summarises when to reach for each.

```mermaid
flowchart TD
  A[Choose a retrieval source] --> B[Corpus changes fast]
  B -->|yes| C[Dense or lexical]
  B -->|no| D[Need many candidates per query]
  D -->|hundreds or more| C
  D -->|tens| E[Deep query-item interaction pays off]
  E -->|yes| F[Generative source, alongside dense]
  E -->|no| C
```

### 12. Semantic IDs as features in rankers

**The idea in one sentence.** Semantic IDs have a quieter, often more valuable use: as **item ID features in rankers and retrievers that use embedding tables**, where shared prefixes let new and tail items borrow learned embeddings from similar items.

**Building intuition.** Random hashed item IDs memorise well but share nothing between items, so cold and tail items get noisy embeddings: a brand-new item's embedding row is essentially random until it collects interactions. Semantic IDs give structured sharing: items with common prefixes share embedding rows for those prefixes. It is like a new employee inheriting a department's reputation before building their own.

**A worked example.** Take $K = 256$ and an item with semantic ID $(17, 4, 201)$. The model looks up four embeddings: one for $c_1 = 17$, one for the prefix $(17, 4)$, one for $(17, 4, 201)$ and one for the full ID. A new item $(17, 4, 150)$ arrives. Its rows for $17$ and $(17, 4)$ are already well trained by thousands of similar items; only its two finest rows are fresh. So half of its representation is informative from day one. Table sizes also grow with depth: 256 rows for $c_1$, $256^2 = 65{,}536$ for $(c_1, c_2)$, and about 16.7M possible triples, which are usually hashed into a smaller table.

**The evidence.** Singh et al. (2023, *Better Generalization with Semantic IDs: A Case Study in Ranking for Recommendations*) studied this in a production video recommender. Replacing video ID features with semantic-ID-derived features (prefix n-grams of the codes, or a learned subword tokenisation over code sequences, similar to how text tokenisers merge frequent character pairs) maintained memorisation for head items while improving generalisation for new and tail items.

The diagram shows how the prefix features feed a ranker.

```mermaid
flowchart LR
  A[Semantic ID 17-4-201] --> B[Embed c1]
  A --> C[Embed c1, c2]
  A --> D[Embed c1, c2, c3]
  A --> E[Embed full ID]
  F[Hashed raw item ID] --> G[Embed raw ID]
  B --> H[Sum or concatenate]
  C --> H
  D --> H
  E --> H
  G --> H
  H --> I[Ranker towers]
```

**Practical recipe.**

- Feature set: embeddings for $c_1$, $(c_1,c_2)$, $(c_1,c_2,c_3)$, and the full ID, summed or concatenated. Coarser prefixes generalise; finer ones memorise.
- Keep a hashed raw item ID feature for the head if memorisation matters; let the model learn the blend.
- Version the quantiser with the ranker; a re-keyed semantic ID silently scrambles every learned embedding.

**A common confusion.** Using semantic IDs as features does not require generative retrieval at all. It is a drop-in change to an existing ranker (see [Chapter 11](./11_ctr_prediction.md)), which is why it is often the first place semantic IDs pay off in production.

### 13. LLM-based and large generative recommenders

**The idea in one sentence.** A newer line of work treats the whole recommendation problem, not just retrieval, as sequence generation over a user's event history, using large transformers that show scaling behaviour classic recommenders did not.

**Building intuition.** A classic deep learning recommendation model (DLRM) is given hundreds of hand-built features ("clicks in last 7 days", "category affinity") and predicts a score. A generative recommender instead reads the raw diary of what the user did, event by event, and predicts what comes next, the way a language model predicts the next word.

**HSTU / Generative Recommenders** (Zhai et al., 2024, *Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations*). It reformulates both retrieval and ranking as sequential transduction over a user's chronological stream of (item, action) events. Key points:

- Heterogeneous features are folded into the sequence rather than being hand-built as hundreds of dense features: the model reads raw engagement history.
- The HSTU block replaces softmax attention with pointwise (SiLU-gated) aggregated attention and adds relative position and time biases. Removing the softmax normalisation preserves the *intensity* of engagement (how many relevant past events there were), which matters for recommendation.
- For ranking, candidates are interleaved into the sequence and scored with target-aware attention; an inference algorithm (M-FALCON) amortises the shared user-history computation across many candidates with micro-batching and KV caching.
- The paper reports scaling-law-like quality improvements with compute, which classic DLRMs did not show, and large online gains. Treat specific numbers as the authors' reported results.

**A worked example: why drop softmax.** User A has 2 past events relevant to a candidate; user B has 20. Suppose each relevant event gets the same raw attention score and irrelevant ones score near zero. Softmax normalises weights to sum to 1, so both users end up with an average of relevant-event values: their outputs look almost the same. Pointwise attention sums un-normalised weights, so user B's signal is about 10 times stronger. That difference, "a little interested" versus "very interested", is exactly what a recommender needs.

**A worked example: why M-FALCON helps.** Scoring $m = 500$ candidates against a history of $n = 1{,}000$ events naively means encoding the history 500 times, about $500{,}000$ history-token encodings. Encoding the history once, caching its keys and values, and letting micro-batches of candidates attend to the cache costs roughly $1{,}000 + 500 = 1{,}500$ token encodings (each candidate still attends over the history).

**End-to-end generative recommenders (OneRec-style).** Kuaishou's OneRec line (Deng et al., 2025, *OneRec: Unifying Retrieve and Rank with Generative Recommender and Iterative Preference Alignment*, and later technical reports) generates a session's list of items as semantic IDs with an encoder-decoder (with mixture-of-experts layers), then aligns the generator with a reward model via preference optimisation (DPO-style, direct preference optimisation; see [Chapter 18](./18_llm_training_and_alignment.md)). The ambition is to replace the retrieve-prefilter-rank-rerank cascade with one model. Reported results include online deployment on a share of traffic.

The diagram contrasts the classic cascade with the OneRec-style ambition.

```mermaid
flowchart LR
  subgraph Cascade
    A1[Retrieve] --> A2[Prefilter] --> A3[Rank] --> A4[Rerank]
  end
  subgraph OneRec
    B1[User history] --> B2[Encoder-decoder with MoE] --> B3[Session of semantic IDs]
    B4[Reward model] -->|preference alignment| B2
  end
```

**Open questions a Principal should raise.**

- How is freshness handled at the item level?
- How are business constraints (ads, policy, diversity quotas) enforced inside generation?
- How is reward-model hacking detected?
- What is the inference cost per request compared with the cascade?

**LLM-as-recommender.** Prompting or fine-tuning a general LLM to emit item titles or semantic IDs (adding ID tokens to the LLM vocabulary). Useful for conversational and explanation surfaces, and for cold domains; not cost-competitive for high-QPS feed retrieval today. See [LLMs for search and recommendation](./19_llms_for_search_and_recommendation.md).

### 14. Evaluation

**The idea in one sentence.** Beyond Recall@$k$ and NDCG@$k$ (computed over the beam), a generative retriever needs health metrics for its identifiers, its decoding and its updates, because its failure modes differ from dense retrieval.

**Building intuition.** Recall tells you *whether* the system failed; the extra metrics tell you *where*. Because decoding is a chain of token decisions, the most useful question is often "at which level did it go wrong?".

**A worked example of per-level accuracy.** Suppose the first token is correct 70% of the time, the second is correct 90% of the time given a correct first token, and the third 95% given correct earlier tokens. End-to-end exact-hit accuracy is $0.70 \times 0.90 \times 0.95 \approx 0.60$. Fixing the last level perfectly would raise it only to $0.70 \times 0.90 = 0.63$; fixing the first level perfectly would raise it to $0.90 \times 0.95 \approx 0.86$. This is why most failures are early-level routing errors, and why per-level accuracy points you at the right fix.

**The metric checklist.**

| Metric | What it tells you |
|---|---|
| Invalid ID rate without constraints | A health metric for the model's memorisation |
| Duplicate rate within the beam | Wasted beam slots |
| Per-level accuracy | Is the first token right? Most failures are early-level routing errors |
| New-item recall | Recall restricted to targets added after the last training cutoff; stratify by age |
| Coverage and popularity bias | Fraction of catalogue ever retrieved, Gini of exposure; generative models trained on interactions tend to collapse toward head items |
| Forgetting curve | Recall on old items after each continual-learning update |
| Codebook health | Perplexity per level, collision rate, max cell size; monitored on every quantiser retrain |
| Latency and cost | As a function of beam width |

The diagram maps each metric to the stage of the system it monitors.

```mermaid
flowchart LR
  A[Quantiser] -->|perplexity, collisions, max cell| M[Monitoring]
  B[Model memory] -->|invalid ID rate, forgetting curve| M
  C[Decoding] -->|per-level accuracy, duplicates, latency| M
  D[Outputs] -->|recall, NDCG, coverage, Gini, new-item recall| M
```

For general offline metric definitions and the online-offline gap, see [Chapter 21](./21_evaluation_metrics_and_the_online_offline_gap.md).

### 15. When it fails

**The idea in one sentence.** Generative retrieval is a poor fit wherever the corpus moves fast, documents lack training signal, exact matching dominates, or per-request filtering is required.

**Building intuition.** Every case below breaks one of the assumptions the method depends on: a stable corpus that the model can memorise, enough queries per document to learn from, and a single shared trie that is the same for every request.

**The failure list.**

- **Large, fast-changing corpora** (news, UGC, marketplaces with high churn). Breaks the stable-corpus assumption (Section 10).
- **Long-tail documents with few or no queries**, where synthetic queries are low quality. Breaks the training-signal assumption (Section 9).
- **Exact-match and entity lookups** (SKUs, error codes), where lexical retrieval is near-perfect and generative IDs add noise. See [Chapter 5](./05_lexical_and_learned_sparse_retrieval.md).
- **Hard filters** (in-stock, geography, price range) that must be applied before top-$k$. Possible via trie pruning per request, but expensive to maintain dynamically.
- **Multi-tenant or permissioned corpora**: per-user access control does not map cleanly onto a shared trie.

**A worked example of the filter problem.** A query asks for in-stock items under USD 50, and only 5% of the catalogue qualifies. With a beam of 100 over the unfiltered trie, you expect only about 5 survivors after post-filtering. To keep 100 results you need either a beam near 2,000 (20 times the decoding cost) or a per-request pruned trie, which must be rebuilt as stock changes.

### Key takeaways

- Generative retrieval replaces "encode and search an index" with "decode the identifier"; the identifier scheme is the model's inductive bias, so docid design matters as much as the model.
- RQ-VAE semantic IDs are coarse-to-fine codes with $K^L$ cells (TIGER: $256^3 \approx 16.7$M); collisions are unavoidable by arithmetic ($\approx N^2 / 2M$ pairs even when uniform) and need a disambiguation token or balanced assignment.
- Watch codebook health: per-level perplexity, dead codes, max cell size. Collapse silently hurts collisions and makes early decoding steps uninformative.
- Constrained beam search is not exact top-$k$: the prefix bottleneck prunes confident completions behind unlikely prefixes, and recall is capped at beam width $B$ at a cost of about $B \times L$ decoder steps.
- Freshness is the structural weakness: new IDs need fine-tuning, fine-tuning causes forgetting, and quantiser retrains cause ID drift that demands versioning.
- At large scale, treat pure generative retrieval as unproven; deploy it as one candidate source in a hybrid with dense and lexical retrieval.
- Semantic IDs as prefix features in rankers are often the highest-value, lowest-risk use: head items keep memorisation, tail and new items gain generalisation.
- Large generative recommenders (HSTU, OneRec) show promising scaling, but a Principal should probe freshness, constraint enforcement, reward hacking and per-request cost.

## Question bank

Use Foundations to check vocabulary and mechanics, Depth for derivations and implementation, Staff for production design and debugging, Principal for the bet itself.

### Foundations

#### Q09.1 — What generative retrieval is and how DSI is trained
`Level: Foundations` · `Type: Concept` · `Time: ~8 min`

**Ask:** Explain generative retrieval as introduced by DSI. What are the two training tasks, and why is the second one not optional?

**Listen for:**

- Model emits docid tokens; the corpus is in the parameters.
- Indexing task (doc to id) and retrieval task (query to id), multi-task.
- Indexing alone does not teach query-to-id mapping; synthetic queries cover unlabelled documents.
- Mention of constrained decoding over valid ids.

<details markdown="1">
<summary>Model answer</summary>

Generative retrieval trains a sequence-to-sequence model to output the identifier of a relevant document given a query, $P(z \mid q) = \prod_l P(z_l \mid z_{<l}, q)$. There is no external vector index; retrieval is beam search over identifiers constrained by a trie of valid IDs.

DSI trains two tasks jointly. Indexing: input document text (often the first $n$ tokens), target its docid. Retrieval: input a query, target the docid of a relevant document. Indexing teaches the model an association between document content and identifier; retrieval teaches it to map query-like inputs to identifiers.

The retrieval task is not optional because queries and documents are distributionally different: short, underspecified, different vocabulary. A model that memorised doc-to-id mappings cannot reliably generalise to query-to-id. Labelled queries only cover a fraction of the corpus, so later work (NCI and others) generated synthetic queries for every document (docT5query-style) and found this to be the most important ingredient, especially at scale.

</details>

**Follow-ups:**

- What fraction of indexing vs retrieval examples would you start with? *(Tune; DSI found the ratio mattered; with synthetic queries, retrieval-style examples dominate.)*
- How does this differ from a cross-encoder? *(The cross-encoder scores a given pair; the generative model enumerates candidates itself.)*

**Red flags:**

- Thinks generative retrieval means "an LLM writes the answer".

#### Q09.2 — Comparing docid schemes
`Level: Foundations` · `Type: Concept` · `Time: ~10 min`

**Ask:** Compare atomic IDs, naive string IDs and semantic IDs. For a corpus of 2 million products, which would you choose and why?

**Listen for:**

- Atomic: output layer of size $N$, no sharing, no cold start.
- Naive string: arbitrary structure the model must memorise.
- Semantic: shared prefixes encode similarity, smaller vocabulary, cold-start leverage; collisions and drift.
- A justified choice with caveats.

<details markdown="1">
<summary>Model answer</summary>

Atomic IDs add one output token per document. Decoding is a single softmax over $N$ classes, which is just a large classifier: exact and collision-free, but it needs $N \times H$ output parameters (2M times 768 is 1.5B parameters in the output layer alone), shares nothing across documents and cannot represent a new document without adding parameters.

Naive string IDs reuse digit tokens. Vocabulary is tiny, but the structure is arbitrary: products 123456 and 123457 have nothing in common, so the decoder must memorise a random tree. It tends to underperform both alternatives.

Semantic IDs (hierarchical k-means or RQ-VAE over content embeddings) give a coarse-to-fine code where shared prefixes mean shared semantics. Vocabulary is $L \cdot K$ (e.g., 3 levels of 256 plus a disambiguator), training signal is shared across similar items, and new items get IDs from their content. Costs: collisions need a disambiguation token, quantiser quality bounds retrieval quality, and IDs change if the quantiser is retrained.

For 2M products I would choose RQ-VAE semantic IDs, 3 levels of 256 plus a collision level, with content embeddings that include collaborative signal if available. Catalogue churn and cold start in e-commerce make sharing essential. I would keep a dense retriever alongside for new and long-tail products.

</details>

**Follow-ups:**

- What does the last (disambiguation) token mean semantically? *(Nothing; it is an atomic index within the cell.)*

**Red flags:**

- No awareness of output-layer size for atomic IDs.

#### Q09.3 — RQ-VAE semantic IDs
`Level: Foundations` · `Type: Math` · `Time: ~10 min`

**Ask:** Write down residual quantisation and the RQ-VAE training loss. Explain each term and the role of the stop-gradients.

**Listen for:**

- Residual recursion; sum of codewords reconstructs latent.
- Reconstruction, codebook and commitment terms; $\beta$.
- Straight-through estimator for encoder gradients.
- Coarse-to-fine property.

<details markdown="1">
<summary>Model answer</summary>

Encoder $z = E(x)$. For levels $l = 1..L$ with codebooks $\{e^l_k\}$:

$$
c_l = \arg\min_k \lVert r_{l-1} - e^l_k \rVert, \quad r_l = r_{l-1} - e^l_{c_l}, \quad r_0 = z, \quad \hat z = \sum_l e^l_{c_l}.
$$

Loss:

$$
\mathcal{L} = \underbrace{\lVert x - D(\hat z) \rVert^2}_{\text{reconstruction}} + \sum_l \underbrace{\lVert \operatorname{sg}[r_{l-1}] - e^l_{c_l} \rVert^2}_{\text{codebook}} + \beta \underbrace{\lVert r_{l-1} - \operatorname{sg}[e^l_{c_l}] \rVert^2}_{\text{commitment}}.
$$

The argmin is non-differentiable. The straight-through estimator passes the decoder's gradient with respect to $\hat z$ directly to $z$ (implemented as $\hat z = z + \operatorname{sg}[\hat z - z]$), training the encoder. The codebook term moves only codewords (stop-gradient on residuals) toward the residuals assigned to them, like an online k-means step. The commitment term moves only the encoder output toward its assigned codeword, preventing the encoder from growing its outputs arbitrarily and oscillating between codes. $\beta$ around 0.25 is typical.

Coarse-to-fine: level 1 quantises the full vector and captures the largest structure; each subsequent level quantises what is left. Hence prefixes are semantically meaningful clusters.

</details>

**Follow-ups:**

- Why not just run k-means recursively on embeddings? *(You can; RQ-VAE learns a latent space better suited to quantisation and controls the vocabulary size per level uniformly.)*

**Red flags:**

- Cannot explain what straight-through means.

#### Q09.4 — Implement constrained beam search
`Level: Foundations` · `Type: Coding` · `Time: ~15 min`

**Ask:** Implement constrained beam search over a prefix trie of valid semantic IDs, given a function that returns next-token log-probabilities for a batch of prefixes.

**Listen for:**

- Trie construction; masking invalid tokens to $-\infty$.
- Correct accumulation of log-probabilities and top-$B$ selection across beams.
- Handling of fewer valid continuations than beams.
- Awareness that Python tries do not scale to GPU batch decoding.

<details markdown="1">
<summary>Model answer</summary>

```python
import torch


def build_trie(ids):
    trie = {}
    for seq in ids:
        node = trie
        for tok in seq:
            node = node.setdefault(tok, {})
    return trie


def constrained_beam_search(step_fn, trie, length, beam, vocab):
    """
    step_fn(prefixes: list[tuple[int]]) -> Tensor [len(prefixes), vocab] of log-probs
    Returns list of (id_tuple, logprob), best first.
    """
    beams = [((), 0.0, trie)]
    for _ in range(length):
        prefixes = [p for p, _, _ in beams]
        logp = step_fn(prefixes)
        candidates = []
        for i, (prefix, score, node) in enumerate(beams):
            allowed = list(node.keys())
            if not allowed:
                continue
            mask = torch.full((vocab,), float("-inf"))
            mask[allowed] = 0.0
            scores = logp[i] + mask
            k = min(beam, len(allowed))
            top = torch.topk(scores, k)
            for lp, tok in zip(top.values.tolist(), top.indices.tolist()):
                candidates.append((prefix + (tok,), score + lp, node[tok]))
        candidates.sort(key=lambda c: c[1], reverse=True)
        beams = candidates[:beam]
    return [(p, s) for p, s, _ in beams]


if __name__ == "__main__":
    torch.manual_seed(0)
    V, L = 8, 3
    valid = [(1, 2, 3), (1, 2, 4), (1, 5, 0), (6, 0, 7), (6, 1, 1)]
    trie = build_trie(valid)

    def step_fn(prefixes):
        return torch.log_softmax(torch.randn(len(prefixes), V), dim=-1)

    print(constrained_beam_search(step_fn, trie, L, beam=3, vocab=V))
```

Notes: masking before renormalisation vs after is a choice; the code adds the model's unconstrained log-probabilities, so scores remain comparable to the model's true sequence probability restricted to valid paths. Renormalising over allowed tokens at each step changes the ranking and over-rewards prefixes with few children, which is a subtle bias worth discussing. At production scale, represent each level's valid transitions as a sparse tensor (or a dense mask for small $K$) and gather masks on device for all beams at once, with the model's KV cache reordered by beam index.

</details>

**Follow-ups:**

- How would you add a per-request filter (only in-stock items)? *(Per-request trie pruning, or a bitmap of valid leaves with precomputed per-node counts; expensive if the filter is highly selective.)*
- Why can the true top-1 item be missed? *(Prefix pruning at earlier levels.)*

**Red flags:**

- Selecting top-$B$ per beam and never merging across beams.
- Forgetting that some prefixes have fewer than $B$ children.

#### Q09.5 — Why decode a token sequence instead of one softmax over items?
`Level: Foundations` · `Type: Concept` · `Time: ~6 min`

**Ask:** A colleague says: "Generative retrieval is just a classifier over items. Why not put a single softmax over all 10M item IDs instead of decoding 4 semantic-ID tokens?" Compare the two in terms of parameters, compute, generalisation and cold start.

**Listen for:**

- The chain-rule factorisation $p(\text{item} \mid q) = \prod_l p(c_l \mid c_{<l}, q)$ and what it buys.
- Parameter counts: an output matrix of $n \times d$ versus $L$ small vocabularies of size $K$.
- Parameter sharing through prefixes, so that a rare item borrows signal from its semantic neighbours.
- The cost side: sequential decoding steps and beam search instead of one matmul plus top-k.
- Cold start: a flat softmax has no row for a new item, while a semantic ID can be computed from content.

<details markdown="1">
<summary>Model answer</summary>

**Flat softmax.** A single output layer over $n = 10^7$ items with hidden size $d = 768$ needs $n \cdot d \approx 7.7 \times 10^9$ parameters in the output matrix alone, which is about 15 GB in bf16. Each training step needs a softmax over $10^7$ logits, which forces sampled softmax or in-batch negatives with their usual corrections. Calling it a "classifier" just means a dense retriever with a free embedding per item: the item tower is a lookup table. Each item row learns only from its own interactions, so the long tail gets almost no signal. The atomic-ID baseline in DSI behaves like this, and it degrades sharply as the corpus grows.

**Factorised decoding.** Semantic IDs replace the item with a sequence $(c_1, \dots, c_L)$, $c_l \in \{1, \dots, K\}$, and the model learns

$$
p(\text{item} \mid q) = \prod_{l=1}^{L} p(c_l \mid c_{<l}, q).
$$

With $K = 256$ and $L = 4$ the output vocabulary is about $1{,}024$ tokens, or $256$ if the levels share a codebook with level embeddings. The output layer shrinks by roughly four orders of magnitude.

**What the factorisation buys:**

1. **Sharing.** Every item under prefix $(17, 203)$ trains $p(c_1 = 17)$ and $p(c_2 = 203 \mid 17)$. A tail item inherits most of its probability mass from its popular semantic neighbours. That is the inductive bias, and it is why ID design matters so much (see the primer).
2. **Cold start.** A new item gets a semantic ID by passing its content embedding through the frozen quantizer. If its prefix exists, the decoder can already reach it. A flat softmax has no row for it until retraining.
3. **Memory.** Most of the model budget goes to the encoder and decoder rather than to an item table that grows with the catalogue.

**What it costs:**

1. **Sequential compute.** Retrieval needs $L$ decoder steps with beam width $B$, so roughly $L \cdot B$ decoder token evaluations. That is more latency than one matmul plus top-k from an ANN index.
2. **Beam approximations.** Beam search can prune the true best item at an early level, because a good item can sit behind a weak prefix. A flat softmax gives exact top-k.
3. **Memorisation pressure.** The last level, and especially a disambiguation token, has no semantics, so the model has to memorise it.
4. **Tokenizer coupling.** The model is tied to one quantizer version. Re-quantizing invalidates the decoder.

**Verdict.** The factorisation is a learned hierarchical softmax whose tree comes from content. It wins when the catalogue is large, the tail matters and content is informative. A flat item table, or a dense dual encoder, wins when exact top-k and simple freshness matter more. See [Bi-encoders and contrastive learning](./06_bi_encoders_and_contrastive_learning.md) for the dense alternative.

</details>

**Follow-ups:**

- How is this related to hierarchical softmax in word2vec, and how does it differ?
- What happens to tail recall if the codes come from random clustering instead of content?
- Can you get exact top-k from the factorised model? At what cost?

**Red flags:**

- Thinks semantic IDs are just compression and misses the parameter-sharing argument.
- Ignores the cost of sequential decoding.
- Claims cold start is "solved" without mentioning prefix coverage and tokenizer versioning.

#### Q09.6 — A fair offline comparison against BM25 and dense retrieval
`Level: Foundations` · `Type: Concept` · `Time: ~6 min`

**Ask:** A paper-style table shows your generative retriever beating BM25 and a dual encoder on Recall@10. List the ways that comparison could be unfair, and describe the evaluation you would trust.

**Listen for:**

- Corpus size: generative retrieval results on 100K documents do not transfer to 10M.
- Seen and unseen splits: documents, and queries close to training queries, that the model memorised during indexing.
- Recall@k from a beam must use beam width $\ge k$, and the report must state the beam width.
- Matched budgets for latency, parameters and index memory.
- Invalid or duplicate IDs, and how they are counted.

<details markdown="1">
<summary>Model answer</summary>

Generative retrieval inflates more easily than any other retrieval family, because the "index" is the training run itself. Here are the usual problems and the fix for each.

**1. Corpus scale.** Many published wins are on NQ320K or MS MARCO subsets with about 100K documents. Every scaling study I know of, including Pradeep et al. (2023), "How Does Generative Retrieval Scale to Millions of Passages?", shows the gap closing or reversing as the corpus grows toward millions. *Fix:* evaluate at production corpus size, or at least report a scaling curve.

**2. Memorisation leakage.** In DSI-style training the model sees every document's text, or synthetic queries generated from it, during indexing. Test queries that paraphrase those synthetic queries mostly test recall of training data. *Fix:* report results separately on (a) test queries for documents that were indexed and (b) documents added after training, for which the model only saw the quantizer output. Also check near-duplicates between test queries and generated training queries, for example with n-gram overlap or embedding similarity above a threshold.

**3. Beam width versus $k$.** Recall@100 from a beam of 10 is impossible, and Recall@10 from a beam of 100 costs ten times the compute of the headline setting. *Fix:* state $B$ for every number and plot recall against $B$.

**4. Unmatched budgets.** A 3B-parameter decoder against a 110M dual encoder with HNSW is not a comparison. *Fix:* compare at matched p99 latency and accelerator cost per 1K queries, and report index or model memory. Dense retrieval at matched cost usually also gets a bigger encoder.

**5. Invalid and duplicate outputs.** Without a constrained trie, some beams decode IDs that do not exist. With collisions, one ID maps to several documents. *Fix:* use constrained decoding, report the invalid-ID rate anyway, and define how collided buckets are expanded. Expanding a bucket of 20 documents into the top-10 silently changes $k$.

**6. Metric choice.** Recall@1 and MRR@10 favour generative retrieval's sharp distributions. Recall@100 or @1000 is what matters for a first-stage retriever that feeds a ranker. *Fix:* report the recall depth the downstream ranker actually consumes.

**7. Baseline tuning.** BM25 with default parameters and no document expansion, or a dual encoder without hard negatives, are straw men. *Fix:* use tuned BM25, plus doc2query if the generative model also gets synthetic queries, and a dual encoder trained on the same data.

**The evaluation I trust:** production-scale corpus; separate splits for seen documents, unseen documents and time-shifted queries; Recall@{10, 100, 1000} at matched latency and cost; invalid-ID rate; and per-popularity-bucket recall to expose head bias. See [Evaluation metrics and the online-offline gap](./21_evaluation_metrics_and_the_online_offline_gap.md).

</details>

**Follow-ups:**

- How would you build the "documents added after training" split without leaking?
- Why can generative retrieval look better on MRR yet worse on Recall@1000?
- What does a fair hybrid baseline look like?

**Red flags:**

- Accepts small-corpus results as evidence for production.
- Does not separate memorised documents from new ones.
- Reports recall without beam width or compute.

### Depth

#### Q09.7 — Codebook collapse
`Level: Senior` · `Type: Debugging` · `Time: ~12 min`

**Ask:** Your RQ-VAE has 256 codes per level, but level-1 perplexity is 31 and 40% of items share three level-1 codes. What is happening, how does it hurt retrieval, and how do you fix it?

**Listen for:**

- Dead codes and rich-get-richer dynamics; poor init; encoder collapse.
- Perplexity as the measure; ideal 256.
- Downstream: early decoding step uninformative; collisions up; beam wasted.
- Fixes: k-means init, dead-code reset, EMA codebooks, normalised low-dim latents, balanced assignment; input embedding quality.

<details markdown="1">
<summary>Model answer</summary>

Perplexity 31 means the level-1 code distribution has the entropy of a uniform distribution over 31 codes: most of the 256 are dead or rarely used. Causes: codewords randomly initialised far from the encoder's output distribution, so a few lucky codes win assignments, receive all codebook gradient, and move further into the data while the rest never move; and the encoder output occupying a narrow cone (common with anisotropic sentence embeddings) so that one region dominates.

Consequences: level 1 is supposed to be the coarse routing decision. With three codes covering 40% of items, the first decoding step barely discriminates, so all discrimination moves to later levels, which have fewer training examples per code. Collisions rise because the effective number of cells is lower. Beam slots are wasted on the giant clusters, and new items in those clusters are hard to distinguish.

Fixes:

1. Initialise each level's codebook with k-means on a large batch of residuals.
2. Reset dead codes periodically to randomly sampled current residuals (or to residuals of the worst-reconstructed items).
3. Use EMA updates for codewords, which are more stable than gradient updates.
4. Normalise latents (cosine distance) and reduce latent dimensionality; whiten or centre input embeddings to fix anisotropy.
5. At the last level, use balanced assignment (capacity constraints) to bound cell size.
6. Check the input: if content embeddings for products are dominated by boilerplate text, the quantiser faithfully clusters boilerplate.

Verify by level-wise perplexity, max cell size and collision rate after each change, and then by retrieval recall, since perfect utilisation is not the goal; good retrieval is.

</details>

**Follow-ups:**

- Is uniform utilisation always desirable? *(No; natural clusters are uneven; enforce soft balance, not uniformity.)*

**Red flags:**

- Proposes increasing $K$ as the fix.

#### Q09.8 — Collision arithmetic and handling
`Level: Senior` · `Type: Math` · `Time: ~10 min`

**Ask:** You have 5 million items and semantic IDs with 3 levels of 256 codes. Estimate collisions under uniform assignment, explain why reality is worse, and give two handling strategies with their trade-offs.

**Listen for:**

- $M = 256^3 \approx 1.68 \times 10^7$; expected colliding pairs $\approx N^2/(2M)$.
- Load factor $N/M \approx 0.3$; many cells with multiple items.
- Non-uniformity and genuine near-duplicates.
- Disambiguation token vs more levels vs balanced assignment.

<details markdown="1">
<summary>Model answer</summary>

$M = 2^{24} \approx 1.68 \times 10^7$ cells. Expected colliding pairs under uniform assignment:

$$
\frac{N^2}{2M} = \frac{(5\times 10^6)^2}{2 \times 1.68 \times 10^7} \approx 7.5 \times 10^5.
$$

Load factor $\lambda = N/M \approx 0.3$. Under a Poisson approximation the fraction of items sharing their cell with at least one other item is $1 - e^{-\lambda} \approx 26\%$. Reality is worse: semantic quantisers deliberately put similar items together, popular regions of content space are dense, and true near-duplicates (variants, reposts) map to the same cell. Expect max cell sizes in the hundreds.

Strategies:

1. **Disambiguation token**: append a 4th token enumerating items within the cell (0..max occupancy). Zero information loss, simple. But the last token is arbitrary, so the model must memorise it; for large cells this is an atomic classification problem, and new items' last tokens are pure guesses.
2. **More levels or bigger codebooks**: 4 levels of 256 reduce collisions drastically but lengthen decoding and spread training data thinner per code.
3. **Balanced last-level assignment**: when a cell exceeds capacity, assign to the next-best code. Preserves semantics approximately while bounding occupancy.
4. **Accept collisions** and treat the cell as a candidate set; return all items in it to the ranker. Fine when cells are small and downstream ranking is strong; this is what many production systems do for retrieval.

</details>

**Follow-ups:**

- For near-duplicate variants, is a collision bad? *(Often good: retrieve the group, let the ranker pick the variant.)*

**Red flags:**

- Claims collisions are rare because $K^L \gg N$.

#### Q09.9 — Beam search is not top-k
`Level: Senior` · `Type: Concept` · `Time: ~10 min`

**Ask:** A colleague says "generative retrieval with beam 100 is equivalent to dense retrieval top-100 with a better scorer". Correct them precisely.

**Listen for:**

- Prefix bottleneck: an item is retrieved only if all its prefixes survive.
- Monotone decrease of log-probability with length; early pruning.
- Cost scaling with $B$; candidate cap.
- Comparison with ANN approximations.

<details markdown="1">
<summary>Model answer</summary>

Beam search with width $B$ keeps, at each level $l$, the $B$ highest-scoring prefixes $z_{\le l}$ by $\log P(z_{\le l} \mid q)$. An item with ID $z$ is returned only if for every $l$, $z_{\le l}$ ranked in the top $B$ among all expanded prefixes at that level. Since $\log P(z_{\le l}) \ge \log P(z)$ for any extension, the prefix score is an upper bound, but the ordering of prefixes need not match the ordering of completions: a prefix leading to one very confident item can lose to a prefix with diffuse mass spread over many mediocre items. The true top-1 item can be pruned at level 1. So beam search is a heuristic approximation to $\arg\max$, and its errors are structured by the ID hierarchy.

Dense top-100 via exact or high-recall ANN computes the score of each candidate fully, so errors (from ANN) are independent of the item's position in any hierarchy.

Other differences: beam 100 means 100 decoder sequences of length $L$ per query, with KV-cache memory and compute scaling with $B$; you cannot cheaply get 1,000 candidates. Scores are sequence log-probabilities, which conflate "how relevant" with "how probable as the next interaction", favouring popular items. And the model scorer is better only if the model memorised the corpus well.

The upside is real: during decoding, each ID token is conditioned on the full query via cross-attention, a more expressive interaction than a single dot product. A fair statement is "approximate search under a more expressive but harder-to-train scorer".

</details>

**Follow-ups:**

- How can you mitigate prefix pruning? *(Larger beams at early levels, diverse beam search, or using generative retrieval to pick top clusters and dense scoring within them.)*

**Red flags:**

- Accepts the equivalence.

#### Q09.10 — TIGER and cold start
`Level: Senior` · `Type: Concept` · `Time: ~12 min`

**Ask:** Explain how TIGER builds its inputs and targets, and how, mechanically, it can recommend an item that was added after training.

**Listen for:**

- Content embeddings, RQ-VAE, 3 plus 1 tokens; history as concatenated semantic IDs.
- New item gets an ID from content via frozen quantiser.
- Model generalises through shared prefixes; final disambiguation token is a guess.
- Need to include new IDs in the trie; trade-off parameter for mixing new items.

<details markdown="1">
<summary>Model answer</summary>

Each item's text features are embedded with a frozen sentence encoder. An RQ-VAE maps the embedding to 3 codes from 256-way codebooks; a fourth token disambiguates collisions. A user's history of $n$ items becomes a sequence of $4n$ tokens. An encoder-decoder transformer is trained to generate the next item's 4 tokens. Retrieval is beam search constrained to valid IDs.

New item after training: compute its embedding and pass it through the frozen RQ-VAE, giving an ID whose first three tokens are semantically placed near similar items. Insert into the trie. When the model decodes for a user who likes that region, the learned transition probabilities for the prefix tokens assign mass to the new item's prefix, because those tokens and prefix patterns were seen with other items. The final tokens were never trained as a target for this item, so the model's probability for exactly this item is a guess based on similar prefixes.

In practice TIGER's authors handled this by allowing a controlled share of new items in the beam (a mixing parameter), since the model's raw probabilities favour trained items. The capability is real but partial: it gets new items into the right neighbourhood. Contrast with ID-embedding recommenders where a new item has a random embedding and no mechanism at all.

</details>

**Follow-ups:**

- What breaks if two items are always co-purchased but described differently? *(Content-only IDs separate them; inject collaborative signal into the quantiser input.)*

**Red flags:**

- Thinks new items require retraining the RQ-VAE.

#### Q09.11 — What breaks at millions of documents
`Level: Senior` · `Type: Concept` · `Time: ~12 min`

**Ask:** DSI-style results look strong at 100K documents. List what changes when you go to 10 million documents in web-style search, and what evidence we have about it.

**Listen for:**

- Memorisation capacity vs parameters; output space.
- Training examples per document; synthetic queries.
- Beam size and latency; candidate count.
- Published scaling studies showing a gap to dense retrieval at full MS MARCO scale; hedged.
- Training cost and forgetting.

<details markdown="1">
<summary>Model answer</summary>

1. **Capacity**: the model must store a mapping from content to 10M IDs in its weights. Semantic IDs reduce what must be memorised to the leaf choice within clusters, but the burden grows roughly linearly with $N$.
2. **Supervision**: real queries cover a small fraction of documents. Every document needs synthetic queries, often several; at 10M docs that is tens of millions of generated queries, whose quality determines recall. Studies at MS MARCO scale found synthetic queries to be the most important factor.
3. **Evidence**: Pradeep et al. (2023) scaled generative retrieval to the 8.8M MS MARCO passages and found it lagged strong dense retrievers at full scale, with model size increases not reliably closing the gap in their setup. I would treat generative retrieval for large web-style corpora as not yet competitive without strong in-house evidence.
4. **Retrieval mechanics**: first-stage candidate sets of hundreds to thousands need large beams; latency and memory scale with $B$.
5. **Training and updates**: each retrain must revisit the whole corpus; continual updates cause forgetting.
6. **Long tail**: documents with no real queries and generic content are retrieved poorly; dense and lexical retrieval are more robust there.

</details>

**Follow-ups:**

- Why might recommendation be friendlier to generative retrieval than web search? *(Interaction data is dense on a head of items; the target distribution is concentrated; sequence modelling of behaviour scales well.)*

**Red flags:**

- Claims "just use a bigger model" without evidence.

#### Q09.12 — Debugging: recall collapses after a routine codebook refresh
`Level: Senior` · `Type: Debugging` · `Time: ~12 min`

**Ask:** Your TIGER-style recommender refreshes its RQ-VAE codebook weekly. After the latest refresh, online candidate recall (the share of eventually-clicked items that appeared in the candidate set) fell from 38% to 21%. The invalid-ID rate is still 0%, latency is unchanged, and the model's offline loss on the new training data looks normal. Walk me through the diagnosis.

**Listen for:**

- A suspicion of version skew between quantizer, trie, ID-to-item map and decoder checkpoint.
- An explanation of why constrained decoding hides the bug: every output is valid, just wrong.
- Concrete checks: version hashes, a round-trip test, code agreement between old and new codebooks for the same items.
- The root problem that RQ-VAE codes are not stable across retrains, even with the same data.
- Fixes: atomic versioned bundles, code alignment or warm-starting, and canary metrics.

<details markdown="1">
<summary>Model answer</summary>

**First hypothesis: artefact skew.** A generative retriever has four artefacts that must agree: the quantizer (codebooks), the semantic-ID-to-item map, the prefix trie used for constrained decoding, and the decoder checkpoint. They are usually built by different jobs. If the trie and ID map were rebuilt from the new codebook while serving still runs a decoder trained on old codes, every decoded sequence is valid but points at a different item. Constrained decoding turns the error into something that looks like plausible garbage. The invalid-ID rate stays at 0% exactly *because* the trie matches the map. This explains every symptom: unchanged latency, a normal offline loss (the new model trains fine; it just is not what is serving) and lower recall.

**Checks, cheapest first:**

1. **Version hashes.** Log the codebook hash, trie hash, map hash and checkpoint lineage at serving time. Any mismatch settles the question.
2. **Round-trip test.** For a sample of popular items, take the item, quantize it with the serving quantizer, look it up in the serving map, and confirm you get the same item. Then prompt the serving decoder with a user who just interacted with item $i$ and check whether $i$'s neighbourhood comes back.
3. **Code agreement.** For items present in both weeks, measure the fraction with an unchanged first token, then first two tokens. After an independent RQ-VAE retrain, this is often only 5-30% at level 1, because cluster indices are arbitrary permutations, and even the partitions shift.
4. **Per-cohort recall.** If recall dropped uniformly across item age and popularity, suspect skew. If it dropped only for new items, suspect the quantizer.

**Second hypothesis: correct deployment, unstable codes.** Even if everything was retrained together, a decoder warm-started from last week's checkpoint now sees remapped targets. It has to unlearn the old prefix semantics, and a short fine-tune may not finish that. The offline loss on new data can look reasonable while ranking quality on held-out users lags.

**Fixes:**

- **Ship one immutable bundle** (codebook, map, trie, checkpoint) under a single version ID, with readiness checks that refuse a mixed bundle.
- **Stabilise codes.** Initialise the new codebooks from the old ones and freeze the upper levels. Alternatively, solve a Hungarian matching between old and new centroids at each level so that indices keep their meaning, or only re-quantize new and drifted items.
- **Retrain or fully fine-tune** the decoder whenever the codes change materially, and gate the rollout on code agreement above a threshold.
- **Canary metrics:** the round-trip test, candidate recall on a fixed replay set, and the overlap between the candidate sets of the old and new systems for the same requests. A sudden drop in overlap is an early alarm.

**The thing nobody tells you:** in dense retrieval, a mismatched index degrades gracefully. In generative retrieval the ID space *is* the model's vocabulary, so a mismatch is a silent vocabulary swap.

</details>

**Follow-ups:**

- How would you design the codebook refresh so that 95% of items keep their first two tokens?
- What would a mismatch look like if the constrained trie were disabled?
- How do you handle requests that are in flight across a bundle switch?

**Red flags:**

- Starts by retuning the model or beam width before checking artefact versions.
- Assumes a 0% invalid-ID rate means the IDs are correct.
- Does not know that independently trained codebooks have arbitrary index permutations.

#### Q09.13 — Content-only versus collaborative-aware semantic IDs
`Level: Senior` · `Type: Coding` · `Time: ~15 min`

**Ask:** Your semantic IDs come from an RQ-VAE over text embeddings of item titles. Two items with near-identical titles but very different audiences, such as a children's and an adult edition of the same book, share a 3-token prefix. Explain why this hurts a generative recommender, then write the extra loss term you would add to the tokenizer to inject collaborative signal.

**Listen for:**

- Content embeddings encode "what the item is". Recommendation needs "who engages with it together".
- When the prefix tree groups items that users treat differently, the decoder must separate them at the last, non-semantic level, which is pure memorisation.
- Recent work on learnable or collaborative tokenisation, for example LETTER (Wang et al., 2024) and LC-Rec (Zheng et al., 2024).
- A concrete loss: contrastive alignment between the quantized representation and a collaborative-filtering embedding, plus a code-usage term.
- The trade-off: more collaborative signal means less cold-start generalisation from content.

<details markdown="1">
<summary>Model answer</summary>

**Why it hurts.** The decoder's inductive bias is "items sharing a prefix are interchangeable up to the last tokens". If the prefix tree comes only from content, co-engagement structure is invisible to it. The children's and adult editions share $(c_1, c_2, c_3)$, so the model spends probability mass on the wrong one for each user and has to separate them using the 4th token, which carries no meaning. At scale this shows up as low precision inside a prefix and a model that relies heavily on memorising the last level.

**Fix: make the quantized representation predictive of collaborative structure.** Let $z_i$ be the item's content embedding, $\hat{z}_i$ its quantized reconstruction (the sum of selected codewords), and $e_i$ a frozen collaborative embedding, for example from a two-tower or matrix factorisation model trained on interactions. Add an InfoNCE term that aligns $\hat{z}_i$, projected, with $e_i$ against in-batch negatives:

$$
\mathcal{L}_{\text{cf}} = -\frac{1}{B}\sum_{i=1}^{B} \log \frac{\exp(\langle W\hat{z}_i, e_i\rangle / \tau)}{\sum_{j=1}^{B} \exp(\langle W\hat{z}_i, e_j\rangle / \tau)} .
$$

The total tokenizer loss is $\mathcal{L}_{\text{recon}} + \beta\,\mathcal{L}_{\text{commit}} + \lambda\,\mathcal{L}_{\text{cf}} + \gamma\,\mathcal{L}_{\text{usage}}$. The usage term keeps the extra pressure from collapsing codes.

```python
import torch
import torch.nn.functional as F

def cf_alignment_loss(z_hat, cf_emb, proj, tau=0.07):
    """z_hat: [B, d] quantized item reps (straight-through); cf_emb: [B, d_cf] frozen."""
    a = F.normalize(proj(z_hat), dim=-1)
    b = F.normalize(cf_emb.detach(), dim=-1)
    logits = a @ b.t() / tau
    target = torch.arange(a.size(0), device=a.device)
    return F.cross_entropy(logits, target)

def usage_entropy_penalty(code_probs):
    """code_probs: [B, K] soft assignment to one level's codebook.
    Returns negative entropy of mean usage; minimising it spreads usage."""
    p = code_probs.mean(dim=0).clamp_min(1e-9)
    return (p * p.log()).sum()
```

Because codeword selection is non-differentiable, $\hat{z}_i$ uses the straight-through estimator as in standard VQ training. The usage penalty needs soft assignments, for example a softmax over negative distances to the codewords at that level.

**Choosing $\lambda$.** Sweep it and track three things: (1) recommendation recall of the downstream decoder, (2) within-prefix co-engagement purity, and (3) recall on cold items that have no collaborative embedding. Cold items are quantized from content alone at inference, since $e_i$ does not exist for them. A large $\lambda$ trains a quantizer whose content-to-code mapping is tuned to warm items, so cold-item placement can get worse. LETTER-style results report gains from moderate collaborative regularisation, and the right $\lambda$ is dataset-dependent.

**Alternatives:** quantize a concatenation of content and CF embeddings, which is simpler but gives cold items a missing input. Or use content for levels 1-2 and collaborative clustering for level 3, which keeps coarse semantics stable for cold start and puts behavioural detail lower in the tree.

</details>

**Follow-ups:**

- Why detach the CF embedding? What happens if you do not?
- How would you evaluate whether the new IDs actually improved "prefix purity"?
- Would you apply the CF loss at every level or only the deeper ones?

**Red flags:**

- Proposes replacing content with CF entirely, ignoring cold start.
- Cannot explain the straight-through gradient path through quantization.
- No guard against codebook collapse when adding the new loss.

### Staff

#### Q09.14 — Designing for 5% daily catalogue churn
`Level: Staff` · `Type: Design` · `Time: ~20 min`

**Ask:** A marketplace with 20M listings adds and removes about 5% of listings per day. Leadership likes generative retrieval results from a pilot. Design the system so that freshness does not regress.

**Listen for:**

- Hybrid: generative for stable catalogue; dense/lexical for fresh items; blending.
- Frozen quantiser for ID assignment; trie updates in near real time; deletion handling.
- Continual training cadence with replay; forgetting measurement.
- Quantiser versioning and re-keying plan.
- Freshness SLOs and monitoring.

<details markdown="1">
<summary>Model answer</summary>

Numbers: 5% of 20M is 1M new listings per day, about 12 per second. Many listings live days to weeks, so at any moment a large share of the catalogue is younger than any feasible full retraining cycle.

Architecture:

1. **ID assignment**: a frozen RQ-VAE assigns semantic IDs to new listings at ingest, within seconds. Collisions handled by a disambiguation token allocated by a central ID service (monotonic within cell).
2. **Trie service**: a mutable trie (or sharded per level-1 code) with inserts and deletes applied in near real time. Deleted IDs are removed immediately; the model's wasted probability mass is tolerated until retraining.
3. **Candidate sources**: the generative retriever produces, say, 200 candidates; a dense retriever (content tower, real-time indexing) produces 200, restricted or boosted to listings younger than the last generative training cutoff; lexical retrieval covers exact matches. A blender or the first-stage ranker merges.
4. **Continual training**: daily fine-tune on the last day's interactions and synthetic queries for new listings, with replay of a sample of older examples (generative memory) to limit forgetting. Weekly larger refresh. Measure forgetting on a fixed old-item eval set after every update; block the push if recall drops beyond a threshold.
5. **Quantiser versioning**: retrain the RQ-VAE only quarterly or when codebook health degrades (utilisation falls or max cell size grows). A re-key is a migration: new IDs for all items, retrain the generative model, re-derive any ranker semantic ID features, dual-run both versions, then cut over.
6. **SLOs and monitoring**: new-item exposure share vs baseline, recall on listings younger than 24 hours, time from listing creation to first impression, invalid-ID rate, and forgetting curves.

The pilot's wins were probably measured on a static snapshot; I would rerun it as a time-split evaluation (train until day $t$, evaluate on day $t+1..t+7$, including new listings) before committing.

</details>

**Follow-ups:**

- Could you avoid the dense fallback? *(Only if new-item recall via prefixes plus daily fine-tunes meets the SLO; measure, do not assume.)*
- How large should replay be? *(Proportional to forgetting observed; start with a sample matching the new data volume.)*

**Red flags:**

- Retraining nightly from scratch as the only answer, with no cost estimate.
- Ignoring deletions or ID versioning.

#### Q09.15 — Semantic IDs as ranker features
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** Our CTR ranker uses a hashed item-ID embedding table with 500M rows. Propose how to use semantic IDs in this ranker, how you'd evaluate it, and what risks you'd watch.

**Listen for:**

- Prefix n-gram embeddings; hierarchy gives generalisation, fine levels memorise.
- Keep or drop raw ID; memory savings; collision behaviour.
- Evaluation by item age and popularity slices; cold-start metrics.
- Versioning; quantiser input choice (content vs collaborative).

<details markdown="1">
<summary>Model answer</summary>

Design: compute semantic IDs $(c_1, c_2, c_3, c_4)$ for all items from content (plus collaborative embedding if available). Add embedding features for the prefixes $c_1$, $(c_1,c_2)$, $(c_1,c_2,c_3)$, and the full ID, each hashed into its own table, summed (or concatenated then projected) into the item representation. Table sizes: level-1 prefixes 256 rows, level-2 65K, level-3 16.7M at most (much fewer in use), full ID about $N$. Optionally keep the raw hashed ID table for head items, or shrink it.

Why it helps: the coarse prefixes give a new or rare item a meaningful embedding from day one, learned from all items in its cluster; fine levels and the raw ID memorise item-specific effects for items with plenty of data. Hash collisions in the raw ID table hit random unrelated items, whereas semantic collisions share by design.

Evaluation: offline AUC and normalised cross-entropy overall and sliced by item age (first day, first week, older) and impressions bucket. Expect flat on head, gains on new and tail. Online A/B with metrics on new-item engagement and catalogue coverage, plus overall engagement. Also measure model size and training throughput.

Risks:

- **Quantiser drift**: re-keying silently scrambles learned prefix embeddings; version IDs with the model.
- **Content-only IDs** may group items with different engagement (same text, different quality); the raw ID or quality features must carry that.
- **Over-generalisation**: a bad item inherits its cluster's good embedding; offset by fast item-level learning.
- **Leakage**: if the quantiser input includes engagement statistics computed over the eval period.

</details>

**Follow-ups:**

- Would you use a learned tokenisation over code sequences? *(Adaptive subword tokenisation over SIDs was explored at scale; frequent prefixes get dedicated tokens; worth testing.)*

**Red flags:**

- Replaces the raw ID without measuring head-item memorisation loss.

#### Q09.16 — HSTU-style generative recommenders vs DLRM
`Level: Staff` · `Type: Concept` · `Time: ~15 min`

**Ask:** What is actually different about HSTU-style generative recommenders compared with a classic DLRM ranker with hundreds of engineered features? What would you need to believe to migrate?

**Listen for:**

- Sequential transduction over raw action stream; features folded into sequence.
- Pointwise aggregated attention without softmax; relative time bias.
- Ranking via target-aware candidate interleaving; inference amortisation across candidates.
- Scaling with compute; cost profile shift from embedding tables to dense compute.
- Migration beliefs: scaling continues for us, serving budget, feature pipeline simplification.

<details markdown="1">
<summary>Model answer</summary>

A DLRM consumes a fixed feature vector: sparse IDs into embedding tables, hundreds of hand-built counters and cross features, and pooled history features. Most capacity is in embedding tables; dense compute is modest. Feature engineering is where much of the iteration happens.

HSTU-style generative recommenders treat the user's chronological stream of (item, action, time) events as a sequence and train a large sequential transducer:

- **Input**: raw events rather than aggregated counters. Many hand-built features become redundant because the model can compute them from the sequence.
- **Architecture**: HSTU replaces softmax attention with a pointwise SiLU-gated aggregation and adds relative positional and temporal biases. Dropping the softmax preserves the magnitude of evidence (how many relevant past events), which normalised attention erases.
- **Tasks**: retrieval as next-item prediction; ranking by inserting candidate items into the sequence with target-aware attention and predicting action probabilities.
- **Inference**: user-history encoding is shared across candidates; the published system amortises it across micro-batches of candidates with caching so the cost of ranking thousands of candidates is tractable.
- **Scaling**: quality improved predictably with training compute, which embedding-heavy DLRMs did not exhibit.

To migrate I would need to believe: (1) we have long, dense user histories (otherwise the sequence model has little to work with); (2) our scaling curve on our data, measured on small pilots, continues to bend favourably; (3) the serving cost (dense GPU compute per request, far higher than DLRM) fits within the value of the gains; (4) we can retain the business features that are not in the sequence (inventory, pricing, policy) via side inputs; (5) the team can operate large-sequence training (long sequences, efficient attention kernels, KV caching at serving). A realistic path is to introduce it as a retrieval source and as a ranking feature or teacher first, then consider replacing the ranker.

</details>

**Follow-ups:**

- Why might softmax attention be a bad inductive bias here? *(It normalises away counts; a user with 50 sports views and one with 2 look similar if those are the only relevant events.)*

**Red flags:**

- "It's just a transformer on user history" without the structural differences.

#### Q09.17 — Popularity collapse in a generative retriever
`Level: Staff` · `Type: Debugging` · `Time: ~15 min`

**Ask:** After launching a generative retriever in recommendations, engagement is flat but catalogue coverage dropped 35% and creators complain. Diagnose and fix.

**Listen for:**

- Likelihood training on interactions favours popular sequences; beam search amplifies mode-seeking.
- Prefix-level popularity: large clusters dominate early levels.
- Measurement: exposure Gini, coverage by level-1 code, per-level entropy of beams.
- Fixes: popularity-corrected training, temperature/diverse beam at early levels, per-cluster quotas, hybrid sources, objective alignment.

<details markdown="1">
<summary>Model answer</summary>

Mechanism: the model is trained by maximum likelihood on logged interactions, which are dominated by popular items (themselves amplified by the previous recommender). Beam search is mode-seeking: it returns the highest-probability sequences, so it concentrates on the head even more than sampling would. Hierarchical IDs make it worse: if level-1 codes for popular clusters have high probability, all $B$ beams can be spent inside two or three clusters.

Diagnose: compare exposure distributions (Gini, coverage) between control and treatment; break down beam outputs by level-1 code and measure entropy of level-1 codes across beams per request; check whether long-tail items are reachable at all (recall on tail-item targets offline).

Fixes:

1. **Decoding**: diverse beam search or per-level-1 quotas (at most $m$ beams per first token); temperature at early levels; sample-then-rank instead of pure beam.
2. **Training**: correct for exposure bias with inverse-propensity weighting of targets or logQ-style popularity correction; downsample head interactions.
3. **System**: keep other candidate sources (dense, exploration, new-creator boosts) in the mix with quotas.
4. **Objective**: if leadership cares about creator ecosystem health, it must be an explicit metric and constraint, not a hope.

Engagement flat plus coverage down is a long-term risk: the training data of the next model gets narrower, a feedback loop. A long-term holdout is the right tool to show the ecosystem cost.

</details>

**Follow-ups:**

- How would you know if coverage loss hurts long-term engagement? *(Long-running holdouts, creator retention, new-item success rates.)*

**Red flags:**

- Only proposing "add a diversity reranker".

#### Q09.18 — Back-of-envelope: GPU fleet for generative retrieval at 50K QPS
`Level: Staff` · `Type: Estimation` · `Time: ~15 min`

**Ask:** Product wants to replace the two-tower plus ANN candidate generator with a 1B-parameter decoder-only generative retriever. Inputs: a user history of 500 tokens, semantic IDs of length $L = 4$, beam width $B = 128$, peak traffic of 50K QPS, and a retrieval p99 budget of 40 ms. Estimate the GPU fleet, compare it with the incumbent, and tell me which levers you would pull.

**Listen for:**

- Splitting the cost into prefill (history) and decode ($L$ sequential steps over $B$ beams).
- FLOPs approximated as $2 \times \text{params} \times \text{tokens}$, with a realistic utilisation assumption.
- KV-cache memory and the point that beams share the prefix cache.
- Latency as sequential steps, not just throughput.
- Levers: caching or incremental prefill, shorter history, smaller beams, distillation, hybrid traffic split.

<details markdown="1">
<summary>Model answer</summary>

**Compute per request.**

- Prefill: $2 \times 10^9 \times 500 = 10^{12}$ FLOPs.
- Decode: $L \times B = 4 \times 128 = 512$ token evaluations, so $2 \times 10^9 \times 512 \approx 10^{12}$ FLOPs.
- Total: about $2 \times 10^{12}$ FLOPs, ignoring attention, which is small at these lengths.

**Fleet for throughput.** At 50K QPS we need $10^{17}$ FLOP/s. An H100 is about $10^{15}$ dense bf16 FLOP/s at peak. Assume 35-40% utilisation, about $4 \times 10^{14}$ effective, because decode steps are memory-bound unless heavily batched. That gives

$$
\frac{10^{17}}{4 \times 10^{14}} \approx 250 \text{ GPUs},
$$

plus about 1.5-2× for headroom, regional redundancy and imperfect batching: **roughly 400-500 H100s**. Stating your utilisation assumption explicitly matters more than the exact number.

**Memory.** Weights are 2 GB in bf16, so they fit easily. KV cache per token is $2 \times n_{\text{layers}} \times n_{\text{kv heads}} \times d_{\text{head}} \times 2$ bytes. For 24 layers and 8 KV heads of dimension 128 (grouped-query attention), that is about 98 KB per token, or about 49 MB for a 500-token history. The 128 beams *share* the prefix cache and each adds only 4 tokens, so beam KV is negligible if the serving stack supports prefix sharing. Without sharing, it is 128× worse and does not fit. With about 30 ms in flight, 50K QPS means about 1,500 concurrent requests, or about 75 GB of KV across the fleet. That is fine.

**Latency.** Prefill of 500 tokens on one GPU takes a few ms. Each of the 4 decode steps is a batched forward pass of about 3-6 ms under load. Add constrained-trie masking and top-$B$ selection per step. 20-35 ms is feasible but leaves little room inside 40 ms, and p99 under batching queues is the real risk.

**Incumbent.** A 100M-parameter user tower over the same history costs about $10^{11}$ FLOPs, roughly 20× cheaper, and HNSW search runs on CPU in a few ms. The generative system must justify about an order of magnitude more serving cost with candidate quality. A typical bar is a measurable top-line metric gain after the ranker, not just better recall.

**Levers, by impact:**

1. **Cache prefill.** User history changes slowly. Precompute or incrementally extend the KV cache per user session (append new events), which cuts prefill by most of the history. Even simpler, precompute candidates offline for users who are not active in real time.
2. **Reduce beams.** Recall usually saturates well before $B = 128$ at the depth the ranker needs. Measure recall against $B$. Halving $B$ halves decode cost.
3. **Shorter history or compression:** summarise older history into a few learned tokens.
4. **Distil** into a 300M model, or speculative-decode the levels with a small model.
5. **Hybrid split.** Run generative retrieval as one candidate source with a quota instead of replacing ANN, and serve it only where it adds unique candidates.
6. **Quantize** weights to FP8 or INT8 for about 1.5-2× throughput.

See [Efficient inference and serving](./20_efficient_inference_and_serving.md) for the serving mechanics.

</details>

**Follow-ups:**

- How does the estimate change if the history is 4,000 tokens?
- Which part becomes memory-bandwidth-bound, and how do you batch it?
- What metric gain would justify 400 GPUs at your company?

**Red flags:**

- Ignores prefill or ignores the sequential nature of decoding.
- Assumes 100% utilisation.
- Does not compare with the incumbent's cost.

#### Q09.19 — Designing a hybrid generative plus dense candidate source
`Level: Staff` · `Type: Design` · `Time: ~20 min`

**Ask:** Offline, your generative retriever and your two-tower ANN retriever have similar Recall@500, but their candidate sets overlap by only 35%. Design the production system that uses both. Cover merging, quotas, ranker interaction, failure isolation and how you would decide the split.

**Listen for:**

- Low overlap with similar recall means complementary errors, which is the case where hybrid pays.
- Scores are not comparable: beam log-probabilities versus inner products. Merge by quota, rank fusion or a learned merge.
- Marginal (incremental) recall as the metric for each source, not standalone recall.
- The ranker sees a candidate distribution shift, plus source features and logging for attribution.
- Independent timeouts, graceful degradation, and a budget for the extra latency and cost.

<details markdown="1">
<summary>Model answer</summary>

**Why hybrid.** Similar recall with 35% overlap means each system finds many relevant items the other misses. Usually generative retrieval is stronger on semantic neighbourhoods of recent history and on sequential patterns. Dense retrieval is stronger on fresh items (immediate indexing) and on long-tail items with good content embeddings. Measure that directly: the union's recall versus each source alone, sliced by item age and popularity.

**Architecture.**

```mermaid
flowchart LR
  R[Request] --> G[Generative retriever]
  R --> D[Two tower ANN]
  G --> M[Merge and dedup]
  D --> M
  M --> P[Pre-ranker]
  P --> K[Ranker]
```

- **Parallel fan-out** with independent deadlines, for example 35 ms for generative and 15 ms for ANN. If the generative call times out, serve ANN-only with its quota raised. That is a degraded but safe mode. Never let the expensive source take down the cheap one.
- **Merge.** Beam log-probability and dot product live on different scales and have different calibration. Options in increasing sophistication: (1) **fixed quotas**, say 300 from ANN and 200 from generative, dedup and backfill; (2) **reciprocal rank fusion**, $\sum_s 1/(k + \text{rank}_s)$, which needs no calibration; (3) a **lightweight learned merger**, effectively the pre-ranker, which takes both sources' scores and ranks as features. Start with quotas, because they are debuggable and give clean attribution.
- **Dedup by item ID** after mapping semantic IDs, including expanded collision buckets, back to item IDs. Record *all* sources that produced each item.

**Ranker interaction.** The ranker was trained on the old candidate distribution. Generative candidates can be "surprising" items with sparse features. Add `source` and `source_rank` as features, retrain on logged data from the hybrid, and watch for the ranker systematically demoting the new source. That pattern means the ranker is biased toward familiar candidates, not that the candidates are bad. A small exploration slot that guarantees a few generative-only items reach the user helps break the loop. See [Recommender systems end to end](./14_recommender_systems_end_to_end.md).

**Deciding the split.**

- Offline: marginal recall of each source at the quota, that is, recall of the union minus recall of the other source.
- Online: A/B test quota variants (0, 100, 200, 300 generative slots). The real metric is the downstream engagement or revenue curve against cost, because extra recall the ranker never surfaces is worthless.
- Attribution: the share of final impressions and of clicks that came *only* from generative. If it is under about 5% after ranker retraining, the source is not paying for its GPUs.

**Operational concerns:**

- Feature logging for candidates from both sources, so that ranker training data is not missing generative-only items.
- Per-source dashboards: latency, timeout rate, unique-candidate rate, invalid-ID rate.
- Versioning: the generative bundle (codebook, trie, checkpoint) and the ANN index refresh on different schedules. Freshness differs by source, so new items flow through ANN first.

</details>

**Follow-ups:**

- When would you merge with a learned model instead of quotas, and how do you avoid it learning a source prior?
- How do you attribute a conversion to a source when both produced the item?
- What changes if the generative source is ten times more expensive per request?

**Red flags:**

- Merges beam log-probabilities and cosine scores directly.
- Judges the generative source by standalone rather than marginal recall.
- No timeout or fallback design.

### Principal

#### Q09.20 — Should we replace the cascade with an end-to-end generative recommender?
`Level: Principal` · `Type: Strategy` · `Time: ~25 min`

**Ask:** A competitor publicly claims an end-to-end generative recommender replaced their retrieval and ranking cascade. Your CEO asks whether we should do the same for our main feed within 18 months. What is your recommendation and plan?

**Listen for:**

- Decomposing the claim: semantic IDs, scaling sequence models, preference alignment, cascade removal.
- Harvesting value incrementally vs big-bang rewrite.
- Constraints the cascade handles today: freshness, business rules, ads, policy, explainability, debugging.
- Cost model for serving; staffing; risk.
- Gated milestones with kill criteria.

<details markdown="1">
<summary>Model answer</summary>

Recommendation: not a big-bang replacement in 18 months, but a staged programme that harvests most of the value early and earns the right to consolidate.

Decompose the claimed gains:

1. **Semantic IDs** as representation: improves cold start and generalisation. Can be adopted in our existing rankers and retrievers within two quarters.
2. **Scaling sequence models** on raw user histories: likely the largest source of gains. Can be adopted as a new retrieval source and as a ranking model (or teacher) without removing the cascade.
3. **Preference alignment** (reward model plus DPO-style tuning) of a generator: valuable for list-level objectives; depends on a good reward model, which we can build from our ranker.
4. **Cascade removal**: the actual "end-to-end" claim. Operational simplicity and joint optimisation are real benefits, but this is where risk concentrates.

What the cascade does today that an end-to-end generator must replicate: real-time freshness for new content, hard business and policy filters, ads insertion and auction, diversity and fairness constraints, per-stage debugging and attribution, and graceful degradation. Each must have a design before any traffic moves.

Plan:

- **Q1 to Q2**: semantic ID platform; ship SID features in the ranker; measure cold-start gains. Build the sequence-model training stack and a scaling study on our data at three model sizes.
- **Q3 to Q4**: generative retriever as an additional source with quotas; sequence model as a ranking feature or teacher. Gate: significant online lift at acceptable serving cost per 1,000 requests.
- **Year 2 H1**: end-to-end generator on a small traffic slice for a sub-surface with low business-rule complexity, with the cascade as fallback and the reward model as an explicit artefact. Gate: parity or better on engagement and on ecosystem metrics (coverage, creator health), freshness SLO met, policy violations not increased.
- **Kill criteria**: scaling curve flattens on our data; serving cost per unit of lift exceeds the cascade's marginal cost; freshness SLO cannot be met.

Staffing: a dedicated team of perhaps 8 to 12 across modelling, infra, and serving, plus shared platform work; budget GPUs for scaling studies upfront.

What I would tell the CEO: the competitor's announcement tells us the direction is real; it does not tell us their baseline, their cost, or their constraints. We can capture most of the value in a year without betting the feed.

</details>

**Follow-ups:**

- What would change your mind toward a faster replacement? *(Our own scaling study showing large, steep gains and an inference cost path that fits.)*
- How do ads fit into an end-to-end generator? *(Separate slots with auction, or generation with constrained slots; strong case for keeping ads as a separate system initially.)*

**Red flags:**

- Yes or no without decomposition.
- No treatment of freshness, policy or ads.

#### Q09.21 — Semantic IDs as an organisation-wide platform
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Three teams have built incompatible semantic ID schemes for the same catalogue. Propose a strategy for semantic IDs as a shared platform: what to standardise, how to version, and how to govern.

**Listen for:**

- One canonical quantiser per item space with versioning; optional team-specific extensions.
- Stability guarantees and migration process for re-keying.
- Inputs to the quantiser as a governed decision (content vs collaborative, refresh).
- Health metrics and ownership; consumer contracts.

<details markdown="1">
<summary>Model answer</summary>

What to standardise: a canonical semantic ID per item space (products, videos, creators), produced by a platform-owned quantiser, available in real time at ingest and in batch for history. Standardise the schema (levels, codebook size, disambiguation policy) and the serving API (item to ID, ID to items, prefix to items, trie snapshots).

What not to standardise: how teams use IDs. Teams may derive features, add private finer levels, or train their own generative models on top.

Versioning: IDs are immutable within a version. A version is retired only after all registered consumers migrate. Re-keying happens on a published cadence (say twice a year) or on health triggers. Both versions run in parallel during migration; a mapping table helps consumers warm-start embeddings (map new prefixes to old prefixes by overlap to initialise new tables).

Inputs: the quantiser's input embedding is a governed choice. Content-only IDs are stable and cold-start friendly; collaborative signals improve downstream quality but drift faster. A reasonable compromise: content plus slowly refreshed collaborative embeddings, with the mix fixed per version.

Governance: a platform team owns the quantiser, health dashboards (utilisation, collision rate, max cell size, drift between versions), and the consumer registry. Changes are proposed through a design review with consumer sign-off. Success metrics: number of consumers, cold-start lift attributable, incidents from ID changes (target zero), and time-to-migrate.

Migration of the three schemes: benchmark each on all three teams' tasks; pick the best or merge; give teams one release cycle of dual support.

</details>

**Follow-ups:**

- One team needs daily re-keying for a fast-changing surface. *(Give them a private finer level or a separate item space; do not churn the shared IDs.)*

**Red flags:**

- Single global scheme with no versioning story.

#### Q09.22 — Post-mortem: generative retrieval in search
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** A team launched generative retrieval as the primary retriever for help-centre search (about 400K articles). Six months later: tail-query satisfaction dropped, newly published articles take two weeks to become findable, and the team spends most of its time on retraining. Run the post-mortem and propose the path forward.

**Listen for:**

- Root causes: freshness architecture, forgetting, synthetic query quality, over-reliance on offline static evals.
- Decision-process failures: no time-split evaluation, no hybrid fallback, no operational cost estimate.
- Path forward: hybrid retrieval, demote generative to a source or reranker, invest in dense plus lexical baseline.
- Lessons codified as launch criteria.

<details markdown="1">
<summary>Model answer</summary>

Root causes:

1. **Freshness**: new articles need retraining to be retrievable. Two weeks is the retraining cycle. In help centres, new articles answer new problems (product launches, outages), exactly the queries users care about most.
2. **Forgetting and tail regression**: each retraining focused on recent data degraded old articles; tail queries hit old, rarely queried articles with few synthetic queries.
3. **Exact-match failures**: help queries often include error codes, product names, setting names; lexical retrieval excels there, generative IDs do not.
4. **Evaluation**: the launch was justified on a static snapshot benchmark, without time-split evaluation or new-article recall.
5. **Operations**: no one estimated the cost of continuous retraining; the team's capacity went to keeping the index alive.

Decision-process failures: the launch replaced the retriever instead of adding a source; there were no freshness SLOs or kill criteria; the corpus (400K, changing, exact-match-heavy) was a poor fit, which a pre-mortem would have flagged.

Path forward:

- Immediately: add BM25 plus a dense retriever with real-time indexing as primary sources; keep the generative retriever as one source, weighted by an online-learned blender. This fixes freshness within days.
- Next quarter: decide whether the generative source still adds value on held-out time-split evals; if not, retire it.
- Codify: launch criteria for any retriever include time-split evaluation, new-document recall within the freshness SLO, exact-match query slices, and an operational cost estimate.

Framed for leadership: the research bet was reasonable; launching it as the sole retriever without guardrails was the error.

</details>

**Follow-ups:**

- Would generative retrieval ever fit help-centre search? *(Perhaps as a query-to-topic router, or with an LLM generating article titles constrained to the catalogue for conversational support.)*

**Red flags:**

- Blames the model architecture alone.

#### Q09.23 — Native semantic IDs in the assistant LLM, or retrieval as a tool?
`Level: Principal` · `Type: Strategy` · `Time: ~25 min`

**Ask:** The company is building a conversational shopping assistant on a fine-tuned LLM. One camp wants to teach the LLM semantic-ID tokens so it can "speak items" natively and recommend them by generation. The other camp wants the LLM to call the existing search and recommendation stack as a tool. You own the decision for the next three years. What do you decide, and how do you structure the bet?

**Listen for:**

- A clear account of what each option is good at: native IDs give tight coupling of language and item understanding, while tools give freshness, control, catalog correctness and reuse of existing investment.
- Catalog dynamics: churn, price and stock changes, and the cost of re-teaching the LLM's vocabulary.
- Governance concerns: hallucinated or stale items, ads and sponsored placement, policy filters and auditability.
- A staged, reversible bet rather than a binary choice, with explicit kill criteria.
- Org implications: who owns the item vocabulary, and coupling LLM release cadence to catalog cadence.

<details markdown="1">
<summary>Model answer</summary>

**My default: tool-first, with native semantic IDs as a funded, gated second track.** Here is the reasoning.

**What native semantic IDs buy.** Recent work (LC-Rec-style alignment and industrial generative recommenders that put semantic IDs into LLM vocabularies) shows that an LLM trained on item tokens can reason jointly over dialogue and items. It can follow "something like the last one but more formal" without a lossy text query in between, and it does retrieval and conversation in one forward pass. For browse-heavy, taste-driven categories such as fashion, media and home, that coupling is a real quality lever.

**What it costs at our scale:**

1. **Freshness.** Our catalogue turns over several percent a day. Every new item needs a valid ID that the LLM has *seen in training* to be generated reliably. Prefix generalisation helps, but tail and new items lag. The release cadence of a multi-billion-parameter model is weeks, while the catalogue moves in minutes.
2. **Correctness.** Price, stock, eligibility, regional availability and policy filters live in the serving stack. A natively generated item still has to be validated, so you need the tool path anyway.
3. **Control surfaces.** Ads, sponsored placements, business rules, fairness constraints and legal takedowns are implemented in retrieval and ranking. Re-implementing them inside a generative vocabulary is slow and hard to audit.
4. **Coupling.** The LLM team, which ships on model cadence, and the catalogue team, which ships on data cadence, become one release train. Every codebook refresh becomes an LLM retrain.

**What the tool path buys:** immediate access to the entire live catalogue, reuse of years of ranking investment, clean policy enforcement, and an LLM that can be swapped independently. Its weakness is the language-to-query bottleneck. The LLM must compress intent into a query string or structured filter, and fine taste signals get lost.

**The structured bet:**

- **Year 1:** Ship tool-calling with a *rich* interface: structured filters plus a dense "intent embedding" emitted by the LLM, rather than a text query only. Log dialogues, tool calls and outcomes. This is the training data for everything that follows.
- **Year 1-2, parallel track:** Train a native semantic-ID variant on the logged data, *but* use it only to propose candidates that are then validated and re-ranked by the stack. Generated IDs become one more candidate source (see the hybrid design question). Measure unique-candidate contribution and conversational success.
- **Gate to expand:** the native track must show (a) a meaningful lift on taste-driven sessions at matched cost, (b) cold-item recall within a set tolerance of the tool path, and (c) a codebook refresh process that does not require a full LLM retrain, for example frozen upper levels with adapter updates.
- **Kill criteria:** if the measured lift is not there by month 18, or if freshness lag cannot be held under a few days, fold the learnings into a better intent-embedding interface and stop.

**Org design.** Treat the item vocabulary (codebooks, maps, versioning) as a platform owned by the retrieval org with a stability contract, not as a detail inside the LLM team's training code. That ownership question decides more than the modelling choice does. See [LLMs for search and recommendation](./19_llms_for_search_and_recommendation.md) and [Staff and principal leadership](./24_staff_and_principal_leadership.md).

</details>

**Follow-ups:**

- How would you serve sponsored items in the native-ID design without destroying trust?
- What logging in year 1 makes the year-2 native model possible?
- Under what catalogue characteristics would you flip the default to native IDs?

**Red flags:**

- Picks native IDs for elegance without addressing freshness and policy enforcement.
- Picks tools only and dismisses the language-to-query bottleneck.
- No staged plan, no gate, no kill criteria.

#### Q09.24 — Proving the long-term value of a retriever swap under feedback loops
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Your team ran a 2-week A/B test showing a +0.6% engagement lift from adding a generative retriever. Leadership wants to commit 400 GPUs and a team of 15 for two years. You suspect the test understates some effects and overstates others. How do you measure the real long-term value, and how do you present the decision?

**Listen for:**

- Feedback loops: the retriever, and the ranker downstream, are trained on data the system itself produced, so the treatment arm's data pollutes or benefits the shared models.
- Novelty effects versus slow-burn effects such as catalogue coverage, creator or seller ecosystem health, and long-term retention.
- Experiment designs: data-isolated arms, long-running holdouts, and switchback or cluster designs where interference matters.
- Translating a metric lift into money against fully loaded cost, with uncertainty ranges.
- Decision framing: staged funding, leading indicators and explicit reversal criteria.

<details markdown="1">
<summary>Model answer</summary>

**Why the 2-week number is unreliable in both directions:**

- **Overstated: novelty.** New candidates are surprising, and surprise drives short-term clicks that fade. Plot the lift by day of exposure per user. If it decays, extrapolate the asymptote, not the mean.
- **Understated: shared-model leakage.** If both arms' logs feed the *same* ranker and the same generative model retrain, the control arm benefits from treatment-generated data (more diverse candidates and exposures), and the treatment arm's model is trained partly on control-shaped data. This "data spillover" typically shrinks the measured gap.
- **Understated: ecosystem effects.** Generative retrieval often raises catalogue coverage and tail exposure. Seller or creator acquisition, supply-side retention and long-term user retention move on a horizon of months.
- **Overstated or hidden: cost and risk.** The lift is gross. Serving cost, on-call load and the freshness lag for new items are not in the metric.

**Measurement plan:**

1. **Data-isolated arms.** Train each arm's ranker and retriever only on that arm's logged traffic for a sufficiently large slice (for example 10% versus 10%). It is expensive, but it is the only clean read on the closed-loop effect. See [Causal inference beyond A/B tests](./30_causal_inference_beyond_ab_tests.md).
2. **Long-running holdout.** Keep 1-2% of users on the old stack for 6+ months, and measure retention, sessions per week and diversity of consumption.
3. **Supply-side metrics.** Distinct items receiving impressions, the Gini coefficient of exposure, and new-item time-to-first-engagement. If there is marketplace interference (sellers serve both arms), use seller-level clustering or switchback designs.
4. **Leading indicators that predict the long-term effect.** Use historical experiments to calibrate surrogates, for example diversity of consumption in week 2 against retention in month 3, so future iterations do not need 6-month waits.

**Economics.** Convert the asymptotic lift into revenue with a confidence interval. Fully load the cost: about 400 GPUs at internal rates, 15 engineers, the incremental on-call load and the opportunity cost of what those 15 people would otherwise build. Present a range: "at the pessimistic end of the interval this is roughly break-even, and at the central estimate it returns about 3× cost". Plus the strategic option value, which is a shared semantic-ID platform that other surfaces and the assistant can reuse.

**Decision framing for leadership:**

- **Stage the funding.** Phase 1 (2 quarters, 100 GPUs, 6 people): data-isolated arms, the long-term holdout, and the cost levers (prefill caching, beam reduction). Phase 2 only if the asymptotic lift is at least a threshold set in advance *and* cost per 1K requests falls below a target.
- **Name the reversal criteria up front:** lift below X after isolation, cost above Y, or a freshness SLA miss.
- **Name the option value separately** so that it does not get double-counted inside the engagement lift.

The meta-point: at Principal level the deliverable is not the number. It is a measurement design whose number leadership can trust, and a funding structure that lets the organisation be wrong cheaply. See [Evaluation metrics and the online-offline gap](./21_evaluation_metrics_and_the_online_offline_gap.md).

</details>

**Follow-ups:**

- How large must the data-isolated arms be for the retriever to train properly on their traffic alone?
- Which surrogate metric would you trust for 6-month retention, and how would you validate it?
- How do you keep the long-term holdout from being "contaminated" by other launches?

**Red flags:**

- Takes the 2-week lift at face value or extrapolates it linearly.
- Ignores shared-model feedback between arms.
- Asks for the full budget with no stage gates or reversal criteria.

## Case study / design exercise

**Prompt.** A short-video platform: 50M active videos, 3M uploaded per day, 300M daily users. The current stack: two-tower retrieval (several sources), a DLRM ranker, a re-ranking layer for diversity and policy. Leadership wants to evaluate generative retrieval and generative recommenders. You have 45 minutes to propose an evaluation and adoption plan.

Constraints: retrieval stage budget 40 ms p99; new uploads must be eligible for recommendation within 10 minutes; cold-start creator programmes are a company priority; GPU budget for serving can grow at most 30% next year.

**Expected phases.**

1. Clarify objectives (engagement, creator health, freshness), current pain points (cold start, ranking ceiling), and data (sequence lengths, content embeddings).
2. Semantic IDs: design quantiser, inputs, versioning; quick win in the ranker.
3. Generative retrieval as an additional source: ID assignment for uploads, trie updates, beam budget, quotas, freshness architecture.
4. Sequence-model scaling study: sizes, metrics, compute.
5. Serving cost and latency arithmetic.
6. Evaluation: offline time-split, online A/B, long-term holdouts, ecosystem metrics.
7. Decision gates and risks.

| Area | Meets bar (Staff) | Exceeds bar (Principal) |
|---|---|---|
| Semantic IDs | Correct RQ-VAE design, collision and utilisation handling | Platform with versioning and consumer contracts |
| Freshness | Frozen quantiser, near-real-time trie, dense fallback for new uploads | Freshness SLOs tied to creator programme, quantified exposure of new uploads |
| Serving | Beam cost estimate, latency budget | Cost per 1,000 requests vs incremental value; capacity plan within 30% growth |
| Evaluation | Time-split offline, A/B with new-item and coverage metrics | Long-term holdouts, feedback-loop analysis, ecosystem health |
| Strategy | Adds generative source with quotas | Staged path to consolidation with kill criteria and staffing |

<details markdown="1">
<summary>Reference solution sketch</summary>

**Semantic IDs.** Input: concatenation of a multimodal content embedding (frames, audio transcript, title) and a slowly refreshed collaborative embedding where available (zeros plus a flag for new uploads). RQ-VAE: 3 levels of 512 codes (capacity about $1.3 \times 10^8$ cells for 50M videos, load factor about 0.4) plus a disambiguation token from a central allocator. k-means initialisation and dead-code resets; monitor perplexity per level. Version twice yearly.

**Quick win (Q1).** Add SID prefix features to the DLRM ranker; expect gains on new uploads. Gate on new-video engagement and overall neutrality.

**Generative source (Q2 to Q3).** Encoder-decoder or decoder-only model over the user's last 200 interactions as SID tokens, generating next SIDs. Beam 128 per request, constrained trie; 4 tokens per ID means 512 decoding steps in total across beams (batched as 4 sequential steps of 128 beams). With a 100M to 300M parameter decoder and KV caching, an estimate of a few ms per request on a modern GPU at good batch utilisation; validate. Trie updates from the upload pipeline within a minute. Daily fine-tune with replay; new uploads covered by the dense content-tower source with a freshness boost until the next fine-tune. Quotas: generative source contributes up to 30% of candidates.

**Scaling study (parallel).** Train sequence models at 3 sizes on the same data; plot offline metrics vs compute; decide whether HSTU-style ranking is worth a pilot.

**Evaluation.** Offline time-split: train until day $t$, evaluate day $t+1$, report recall separately for videos uploaded after $t$. Online: A/B with engagement, new-upload impressions within 1 hour, creator retention; long-term 5% holdout for ecosystem metrics.

**Gates.** Proceed to ranking replacement pilots only if the scaling study shows continued gains and the serving cost fits the 30% envelope. Kill the generative source if it does not add incremental recall beyond existing sources after two iterations.

</details>

## Rapid-fire round

1. What does the commitment loss do in an RQ-VAE?
2. TIGER's codebook configuration?
3. Expected colliding pairs for $N$ items in $M$ cells under uniform assignment?
4. What is the prefix bottleneck?
5. Why did NCI use a prefix-aware decoder?
6. Which ingredient matters most when scaling generative retrieval to millions of passages?
7. How does a new item get a semantic ID?
8. What does DSI++ address?
9. Why might HSTU drop softmax normalisation in attention?
10. Metric for codebook utilisation?
11. What happens to downstream embeddings if the quantiser is retrained?
12. Maximum number of candidates from beam width $B$?
13. One reason generative retrieval struggles with SKU or error-code queries?

<details markdown="1">
<summary>Answers</summary>

1. Pulls the encoder output toward its assigned codeword so it commits to the codebook and does not drift.
2. Three levels of 256 codes plus a fourth disambiguation token for collisions.
3. About $N^2 / (2M)$.
4. An item is retrieved only if every prefix of its ID survives the beam at each level; good items with unlikely prefixes are pruned.
5. The same token means different things at different positions and under different prefixes; the decoder weights should depend on them.
6. Synthetic query generation for every document.
7. Encode its content with the frozen encoder and quantise with the frozen RQ-VAE; allocate a disambiguation token if needed.
8. Continual indexing of new documents while limiting forgetting of old ones.
9. Normalisation erases the intensity of evidence (number of relevant events), which matters for recommendation.
10. Per-level perplexity of code usage, compared with the codebook size.
11. IDs change, so learned prefix embeddings are invalid; requires versioned migration.
12. $B$.
13. Exact identifiers are arbitrary strings with no semantic neighbourhood; lexical matching is near perfect and the generative model adds noise.

</details>

## Preparation notes for candidates

- Be able to write the RQ-VAE loss with stop-gradients, the collision estimate, and the beam-search pruning argument on a whiteboard.
- Implement constrained beam search once; then reason about how to do it batched on GPU.
- Build a toy: quantise item embeddings from a public dataset with RQ-VAE, check perplexity and collisions, train a small next-SID model, compare recall against a two-tower baseline, and evaluate on a time split with new items.
- Separate the three ideas that often get blurred: semantic IDs as representation, generative retrieval as a retrieval mechanism, and large sequence models as recommenders. Interviewers will test whether you can harvest one without the others.
- Common traps: claiming beam search equals top-$k$; ignoring freshness; claiming generative retrieval beats dense retrieval "at scale" without evidence; forgetting ID versioning.
- Read the generative recommender papers critically: note what baseline, what traffic share, what serving cost; that is how a Principal reads an industry claim.

## Further reading

- Tay et al., 2022, *Transformer Memory as a Differentiable Search Index* — DSI; the founding paper, with docid design experiments.
- Wang et al., 2022, *A Neural Corpus Indexer for Document Retrieval* — query generation and prefix-aware decoding.
- Pradeep et al., 2023, *How Does Generative Retrieval Scale to Millions of Passages?* — sober scaling evidence.
- Mehta et al., 2023, *DSI++: Updating Transformer Memory with New Documents* — continual indexing and forgetting.
- Rajput et al., 2023, *Recommender Systems with Generative Retrieval* — TIGER; semantic IDs for next-item generation.
- Lee et al., 2022, *Autoregressive Image Generation using Residual Quantization* — RQ-VAE, the quantiser behind most semantic ID work.
- van den Oord et al., 2017, *Neural Discrete Representation Learning* — VQ-VAE, the codebook and commitment losses.
- Singh et al., 2023, *Better Generalization with Semantic IDs: A Case Study in Ranking for Recommendations* — semantic IDs as ranker features in production.
- Zhai et al., 2024, *Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations* — HSTU and generative recommenders.
- Deng et al., 2025, *OneRec: Unifying Retrieve and Rank with Generative Recommender and Iterative Preference Alignment* — end-to-end generative recommendation with preference alignment.
- De Cao et al., 2021, *Autoregressive Entity Retrieval* — GENRE; constrained decoding of entity names over a trie, an early and clean instance of the idea.
