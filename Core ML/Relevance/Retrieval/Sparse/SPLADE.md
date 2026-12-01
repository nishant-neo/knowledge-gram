**_Use a masked language model to predict a sparse bag-of-words representation that includes semantic expansions._**

So SPLADE:

- Keeps vocabulary space (≈30k dims)
- Learns which terms to activate
- Produces sparse vectors where most entries are zero and non-zero entries correspond to Exact terms and Semantic expansions
- Uses **MLM head** (same as BERT pretraining)
- No pooling into one dense vector
- Output is still **bag-of-words-like**

## Architecture 

SPLADE is a **bi-encoder**:

Query → BERT → sparse vector w_q  
Document → BERT → sparse vector w_d

- Encoded **independently**
- No query–document interaction
- Documents can be **precomputed and indexed**

Scoring (**overlap in activated vocabulary terms**)

![](https://confluence.walmart.com/download/attachments/3439838516/Screenshot%202026-04-01%20at%2010.07.51%E2%80%AFAM.png?version=1&modificationDate=1775018447347&api=v2)

### How SPLADE builds the sparse vector

Step 1: For each input token i, MLM gives (scalar value at token, dictionary level):

![](https://cdn-images-1.medium.com/max/1600/1*-L55Tl8x5E18kkOWWPTNug.png)

Step 2: Aggregate across tokens (scalar value at dictionary level)

- If any token strongly suggests tt, it gets activated
- Multiple weak signals accumulate
- Negative signals are ignored

![](https://cdn-images-1.medium.com/max/1600/1*nYqMYdjl0uUv8glQTUltyg.png)

Step 3: Sparsity kicks in 

Most wt​ become zero due to regularization.

![](https://cdn-images-1.medium.com/max/1600/1*Ohp1GQYWsgJWfILCIPKwVg.png)

Example **Query**: _“car repair”_

SPLADE may activate: _car, automobile, mechanic, vehicle, garage_

### Loss

#### Ranking loss

![](https://confluence.walmart.com/download/attachments/3439838516/Screenshot%202026-04-01%20at%2010.13.01%E2%80%AFAM.png?version=1&modificationDate=1775018695940&api=v2)

---

#### Sparsity loss (L1)

![](https://confluence.walmart.com/download/attachments/3439838516/Screenshot%202026-04-01%20at%2010.13.08%E2%80%AFAM.png?version=1&modificationDate=1775018718157&api=v2)

- Penalizes number of active terms

---

#### FLOPS loss (important)

![](https://confluence.walmart.com/download/attachments/3439838516/Screenshot%202026-04-01%20at%2010.13.13%E2%80%AFAM.png?version=1&modificationDate=1775018742073&api=v2)

- Penalizes **globally frequent terms (like learned IDF)**
- Controls posting list size

---

#### Final loss

![](https://confluence.walmart.com/download/attachments/3439838516/Screenshot%202026-04-01%20at%2010.13.18%E2%80%AFAM.png?version=1&modificationDate=1775018772857&api=v2)

### Training pipeline

(q, d+, d-)  
↓  
Encode separately → w_q, w_d  
↓  
Compute scores (dot product)  
↓  
Apply contrastive loss + sparsity + efficiency regularization  
  

## Further

### SPLADE++ 

1. Hard negative mining 

Instead of weak negatives, SPLADE++ uses BM25 top-k negatives, Dense retriever negatives and Iteratively mined hard negatives

2. Cross-encoder distillation

Uses a cross-encoder teacher:

![](https://confluence.walmart.com/download/attachments/3439838516/Screenshot%202026-04-01%20at%2010.24.21%E2%80%AFAM.png?version=1&modificationDate=1775019284443&api=v2)

3. FLOPS becomes central

FLOPS regularization dominates

![](https://confluence.walmart.com/download/attachments/3439838516/Screenshot%202026-04-01%20at%2010.24.32%E2%80%AFAM.png?version=1&modificationDate=1775019344600&api=v2)

4. Query vs document asymmetry

- Documents → strong sparsity penalty
- Queries → weak sparsity penalty

#### Training pipeline (SPLADE++)

q, d+, d- (hard negatives)  
 ↓  
encode → w_q, w_d  
 ↓  
score = dot(w_q, w_d)  
 ↓  
loss = contrastive + distillation + FLOPS + L1  
  

### SPLADEv3

It is about making SPLADE practical at scale, i.e. Keep SPLADE++ behavior, but fix training inefficiencies and instability

1. Efficient FLOPS (critical change)

FLOPS requires global corpus statistics

![](https://confluence.walmart.com/download/attachments/3439838516/Screenshot%202026-04-01%20at%2010.28.12%E2%80%AFAM.png?version=1&modificationDate=1775019503473&api=v2)

  

Instead we get approximate FLOPS using batch-level statistics

2. Better negative sampling at scale

Uses large numbers of negatives (~100/query) which is a mix of hard negatives and in-batch negatives

3. Training Stabilisation

Start with low sparsity pressure and Gradually increase λ

4. Improved distillation

Better integration with ranking loss and More consistent training signal

#### Training pipeline (SPLADEv3)

q, d+, many d-  
 ↓  
encode → w_q, w_d  
 ↓  
score = dot(w_q, w_d)  
 ↓  
loss =  
 contrastive  
 + distillation  
 + L1  
 + batch-FLOPS (approx)