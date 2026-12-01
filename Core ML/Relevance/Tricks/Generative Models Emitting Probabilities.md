### Reranking Models

Also causal decoder-only Qwen3; no structural changes to backbone.

|Model|Size|Layers|Seq Length|Instruction-Aware|
|---|---|---|---|---|
|Qwen3-Reranker-0.6B|0.6B|28|32K|✅|
|Qwen3-Reranker-4B|4B|36|32K|✅|
|Qwen3-Reranker-8B|8B|36|32K|✅|

**Pointwise binary classification.** Full prompt template:

```
<|im_start|>system
Judge whether the Document meets the requirements based on the Query and the
Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>
<|im_start|>user
<Instruct>: {Instruction}
<Query>: {Query}
<Document>: {Document}<|im_end|>
<|im_start|>assistant
<think>\n\n</think>\n\n
```

The `<think>\n\n</think>` block is **pre-filled and closed** — block is pre-filled to suppress chain-of-thought reasoning at inference time while retaining the model's reasoning-pretrained weights or saying another way the model is forced past the reasoning phase with zero tokens generated there.

#### What happens at the output position:

At the final position of the prompt (after `</think>\n\n`), the LM head produces a logit distribution over the **entire vocabulary** (~100K+ tokens). But we only care about two specific tokens:

```
Vocabulary logits:
  token "yes"  → logit_yes  (e.g. 3.2)
  token "no"   → logit_no   (e.g. 1.1)
  token "the"  → logit       ← ignored
  token "a"    → logit       ← ignored
  ... ~100K other tokens     ← all ignored
```

##### The scoring formula:

$$\text{score}(q, d) = \frac{e^{P(\text{yes},|,I,q,d)}}{e^{P(\text{yes},|,I,q,d)} + e^{P(\text{no},|,I,q,d)}}$$

This is a **binary softmax** — we renormalize only over {yes, no}, discarding everything else

| Step | What happens                                                                                             |
| ---- | -------------------------------------------------------------------------------------------------------- |
| 1    | Forward pass: full prompt → LM head outputs logits over vocabulary                                       |
| 2    | Extract **only** the logit for token `"yes"` → call it $z_{\text{yes}}$                                  |
| 3    | Extract **only** the logit for token `"no"` → call it $z_{\text{no}}$                                    |
| 4    | Apply binary softmax: $\text{score} = \frac{e^{z_{\text{yes}}}}{e^{z_{\text{yes}}} + e^{z_{\text{no}}}}$ |

##### Concrete example:

```
z_yes = 3.2  →  e^3.2 = 24.5
z_no  = 1.1  →  e^1.1 =  3.0
score = 24.5 / (24.5 + 3.0) = 24.5 / 27.5 ≈ 0.89
```

Score of **0.89** → model is 89% confident this document is relevant to the query.

##### Why Binary Softmax Instead of Just $P(\text{yes})$?

You might wonder — why not just use the raw probability of "yes" from the full vocabulary distribution? Because the full softmax probability of a single token is contaminated by the model's prior preference for common words. Renormalizing to just {yes, no} gives a **calibrated relevance probability** that's independent of vocabulary biases.

It's mathematically equivalent to:


$$\text{score} = \sigma(z_{\text{yes}} - z_{\text{no}}) = \frac{1}{1 + e^{-(z_{\text{yes}} - z_{\text{no}})}}$$

i.e., a **sigmoid on the logit difference** — so only the _relative_ preference between yes/no matters.