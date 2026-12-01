

**_Encode each token separately using BERT, and perform late interaction between query and document tokens at retrieval time._**

## Steps:

### Step 1: Token-level encoding

- Query and document are passed **independently** through BERT
- Instead of pooling, you keep **embeddings for every token**

![](https://cdn-images-1.medium.com/max/1600/1*8qnZdATD2SFlYw6PXfBxdw.png)

Each token embedding is typically **128-dim** (compressed from BERT’s 768)

Text → BERT → token embeddings (768)  
            ↓  
        Linear projection (learned)  
            ↓  
        L2 normalization  
            ↓  
        Stored / indexed embeddings (128)

Important details regarding the dimensionality reduction

- The projection is **shared** for queries and documents
- No non-linearity (just a linear layer)
- Followed by **L2 normalization**

### Step 2: Late interaction (MaxSim)

For a query token q_i​:

![](https://cdn-images-1.medium.com/max/1600/1*kR-ORfyj2a0iUwDzzRiK-g.png)

Then the final similarity score:

![](https://cdn-images-1.medium.com/max/1600/1*mod7-h1HYjjvWlOCIbKDpQ.png)

Interpretation:

- Each query token finds **its best matching document token**
- All query tokens must be satisfied
- Similar to soft exact matching, but semantic

## Training objective

ColBERT is trained with **contrastive learning**:

![](https://cdn-images-1.medium.com/max/1600/1*BMzspRNPKEgsidhEt2o8pQ.png)

- Positive passage d+
- Hard negatives d−
- Encourages query tokens to match relevant document tokens

## Usage

We **precompute document token embeddings**, so at query time we only compute:

- Query token embeddings
- Fast dot products + max ops

## Why ColBERT works so well

ColBERT does **many small comparisons** instead of one big one.

So even if:

- Each token embedding is lower-dimensional
- We take **max over many tokens**

And, Compared to DPR

- DPR collapses the whole document into **one vector**
- ColBERT keeps **fine-grained evidence**

Example:

> _Query:_ “Apple M1 neural engine performance”

DPR may blur:

- Apple 
- M1
- Neural Engine

ColBERT matches each term to **specific document tokens**

#### Memory & speed impact (numbers)

Example:

- Avg document tokens indexed: ~180
- Embedding dim: 128
- Float16 storage

Memory per doc:

180×128×2 bytes≈46KB

Without projection (768): 6 times higher

#### One subtle but powerful point

Because the projection is linear:

![](https://cdn-images-1.medium.com/max/1600/1*rc6Ok6jFffhcg-w4a-d13w.png)

So effectively:

- The model learns a **metric** over token space
- W⊤W defines similarity geometry