---

tags:

- reranking

- relevance

- ordinal-labels

- training

- qwen

- cross-encoder

aliases:

- ordinal reranking

- generative reranker graded labels

created: 2026-06-26

project: horizontal/generative/baselinemodel

---

  

# Generative Rerankers and Ordinal Relevance Labels

> [!INFO] Context

> Standard generative rerankers (Qwen3-Reranker, RankLLaMA, etc.) score via `P("yes" | query, document)` — a binary signal. Converting graded relevance labels (0–4) to binary loses information. This note documents the practical options for preserving ordinal signal.

---

## The Problem

Our training data has 5-level graded labels:

| `rating_score` | name | label |

|---:|---|---:|

| 0 | Embarrassing | 0.00 |

| 1 | Bad | 0.25 |

| 2 | Okay | 0.50 |

| 3 | Good | 0.75 |

| 4 | Excellent | 1.00 |

  

Binarizing at threshold=3 collapses Good and Excellent into one class and

discards gradient signal from the intermediate levels. For cross-encoders

this was solved by **CORAL ordinal regression**. For generative rerankers,

different strategies are needed.

  

---

  

## Option 1 — `AutoModelForSequenceClassification` + CORAL

`AutoModelForSequenceClassification` is a HuggingFace wrapper that takes any pretrained transformer and bolts a linear classification head onto it. It's the standard way to fine-tune a pretrained backbone for a regression/classification task.

Concretely for a **cross-encoder** (encoder-only, e.g. DeBERTa, BERT):
~~~
[CLS] query [SEP] document [SEP]
        ↓  bidirectional attention (all tokens see all tokens)
  [CLS] hidden state h ∈ ℝ^d
        ↓  Linear(d → num_labels)
      score
~~~
For a **decoder-only** model (Qwen, LLaMA):
~~~
query document <eos>
        ↓  causal attention (each token sees only previous tokens)
  last token hidden state h ∈ ℝ^d
        ↓  Linear(d → num_labels)
      score
~~~
Both cases produce a scalar score that you can then plug into any loss — MSE, BCE, or CORAL. The backbone weights are already pretrained; only the final linear layer is randomly initialised.

**Why it worked for DeBERTa but not Qwen:**

|                          | DeBERTa                                                 | Qwen3-Reranker                             |
| ------------------------ | ------------------------------------------------------- | ------------------------------------------ |
| **Pretraining objective**    | masked language modelling                               | next-token prediction                      |
| **Attention**                | bidirectional — `[CLS]` sees full context               | causal — last token sees left context only |
| **Relevance pretraining**    | TREC-DL 22 ranking (cross-encoder head already trained) | "yes/no" token generation                  |
| **Classification head init** | close to correct (ranking head already exists)          | random, no head pretraining                |
|                          |                                                         |                                            |

For DeBERTa, `AutoModelForSequenceClassification` essentially _reuses_ a head that was already trained for relevance ranking. For Qwen, it discards the thing the model was actually trained for (generating "yes") and replaces it with a randomly initialised head on a representation (last token) that was optimised for prediction, not summarisation.

Load the generative model as a cross-encoder backbone: AutoModelForSequenceClassification(num_labels=1)` takes the **last token's** hidden state and attaches a linear head. Apply CORAL ordinal loss on top.

  
> [!NOTE] Why last token, not CLS?

> Decoder-only models use **causal (unidirectional) attention**. A `[CLS]` token
> prepended at position 0 can only attend to itself — it has seen nothing of the
> sequence. The **last token** is the natural CLS analog: it has attended to every
> preceding token and aggregates the full context. All HF `AutoModelForSequenceClassification`
> implementations for decoder-only models (Qwen, LLaMA, Mistral) use the last
> non-padding token's hidden state for exactly this reason.

```yaml
model:
name: "Qwen/Qwen3-Reranker-4B"
torch_dtype: "bf16"
training:
loss: coral
coral_num_classes: 5
gradient_checkpointing: true # required at 4B+, seq=512
```

> [!SUCCESS] Pros

> - Full ordinal supervision via CORAL
> - Zero code changes to the existing pipeline
> - `ettin-reranker-1b-v1` uses this exact approach successfully

> [!FAILURE] Cons

> - Discards the model's generative "yes/no" pretraining advantage
> - The last-token representation is optimised for **next-token prediction**, not relevance estimation — the pretraining objective points in the wrong direction for this task
> - Cross-encoder transfer is weaker than for models pretrained as cross-encoders (ettin, DeBERTa), as confirmed by the `xl_relevance_croenc` experiment


> [!TIP] When to use

> Only when the model has explicit cross-encoder pretraining (e.g. ettin series). **Avoid for pure generative rerankers** (Qwen3-Reranker-4B) — prior `xl_relevance_croenc` experiments showed this paradigm underperforms vs dedicated cross-encoders on this task.

---

## Option 2 — Soft-label BCE on the "yes" Logit

Keep the generative "yes/no" architecture; supervise with

`p_target = label / 4 ∈ {0, 0.25, 0.5, 0.75, 1.0}` instead of binary {0, 1}.

$$\mathcal{L} = \text{BCE}\!\left(\sigma(\text{logit}_{\text{yes}}),\ \frac{\text{rating}}{4}\right)$$

Minimal code change — swap the binary target for `label / 4` in the loss computation. Preserves the generative pretraining path entirely.

> [!SUCCESS] Pros

> - Single forward pass at inference
> - Preserves "yes/no" pretraining
> - Ordinal gradient flows from all five label levels

> [!FAILURE] Cons

> - Equivalent to calibrated regression on the yes logit — does **not** fix the label=0 inversion problem that CORAL was designed for
> - Near-zero gradient on 0.5% label=0 rows; rare class gets drowned out by the 79% label=1.0 majority

> [!TIP] When to use

> Quick adaptation of a generative reranker with minimal architectural risk. A reasonable starting point before committing to a heavier approach.

---

## Option 3 — Discrete Rating Tokens

Map `{0, 1, 2, 3, 4}` to generation tokens and fine-tune the model to generate the rating digit. At inference, compute the expected value over the five token probabilities:

$$s(q, d) = \sum_{k=0}^{4} k \cdot P(\text{token} = k \mid q, d)$$

Alternatively, use the CORAL decomposition — score = $P(\text{rating} \geq 1)$ from the vocabulary logit of "1" conditioned on the graded-rating prompt.

> [!SUCCESS] Pros

> - Architecturally cleanest ordinal approach
> - Fully preserves gradient signal across all levels
> - Maps naturally to the model's generative mechanism

> [!FAILURE] Cons

> - Requires a new prompt format the model wasn't pretrained on
> - Needs more fine-tuning data to calibrate the new output format
> - Increases prompt engineering complexity


---

## Option 4 — Pairwise Preference Training *(most common in practice)*

Convert ordinal labels into pairwise preferences: if item A has label 3 and item B has label 1 for the same query, create a training pair `(query, A, B)` with "A is preferred". Fine-tune with DPO or a pairwise BCE loss:

$$\mathcal{L} = -\log \sigma(s_A - s_B)$$

where $s_A$ and $s_B$ are the "yes" logits for each item.

A label-4 item naturally generates more preference pairs (is preferred over labels 0, 1, 2, 3) than a label-3 item — the ordinal structure is encoded in pair frequency, not in scalar targets.

> [!SUCCESS] Pros

> - Widely used in practice; well-understood training dynamics
> - Preserves the generative "yes/no" pretraining path
> - Ordinal information is implicit in which items appear as "preferred"
> - Works well with DPO-family losses


> [!FAILURE] Cons

> - Information loss: label-4 vs label-3 generates only one pair; the margin between them is not captured
> - label-4 vs label-0 generates the same "A preferred" signal as label-4 vs label-3
> - Training is ~2× slower (two items per example); inference unchanged

  

---

  

## Option 5 — Score Distillation from a Trained Cross-Encoder ⭐ *(recommended)*

Use the DeBERTa Stage 2 CORAL model as a **teacher**. Train Qwen's "yes" logit to match the teacher's score via a regression or KL-divergence loss:

$$\mathcal{L} = \text{MSE}\!\left(\sigma(\text{logit}_{\text{yes}}),\ s_{\text{CORAL}}(q, d)\right)$$

or listwise via KL between softmax distributions over items per query.

> [!SUCCESS] Pros

> - Full ordinal signal from the teacher (CORAL's calibrated per-threshold probabilities, not raw labels)
> - Qwen's generative pretraining path fully preserved
> - No label conversion at all — the teacher already handles the label=0 inversion problem
> - Increasingly standard on MTEB leaderboards; many SOTA generative rerankers are distilled from a smaller but well-supervised cross-encoder

> [!FAILURE] Cons

> - Two-stage pipeline: train teacher first, then distill
> - Student quality is bounded by teacher quality

> [!TIP] When to use

> After the ettin-1b experiment confirms the cross-encoder quality ceiling. If ettin-1b Stage 2 plateaus (e.g. `pairwise_acc ≈ 0.92`), distilling into Qwen-4B is a well-motivated next step — you get the LLM backbone's capacity with the teacher's ordinal supervision.

  

---

## Comparison Summary

| approach                             | preserves generative pretraining | ordinal signal          | label=0 fix    | inference cost | code complexity          |
| ------------------------------------ | -------------------------------- | ----------------------- | -------------- | -------------- | ------------------------ |
| Classification head + CORAL          | ✗                                | full                    | ✓              | 1 pass         | none (existing pipeline) |
| Soft-label BCE (`label/4`)           | ✓                                | partial                 | ✗              | 1 pass         | minimal                  |
| Discrete rating tokens               | ✓                                | full                    | ✓              | 1 pass         | medium                   |
| Pairwise preference (DPO)            | ✓                                | implicit                | ✗ (pairs only) | 1 pass         | medium                   |
| **Score distillation** (recommended) | **✓**                            | **full (from teacher)** | **✓**          | **1 pass**     | **medium**               |
  

---

## Recommended Sequence for This Project

> [!EXAMPLE] Step 1 — Now

> Run **ettin-reranker-1b-v1** two-stage CORAL (`config_ettin1b_human_r1.yaml` → `config_ettin1b_machine_r2.yaml`). Same pipeline, cross-encoder pretrained backbone, CORAL applies cleanly.

> [!EXAMPLE] Step 2 — If ettin-1b plateaus and Qwen-4B is worth trying

> Use **score distillation** (Option 5). The ettin-1b Stage 2 model is the teacher; Qwen learns to match its scores. Avoids architectural mismatch and gets better ordinal signal than any binary approach.

> [!WARNING] Skip

> Classification head + CORAL for Qwen — the prior `xl_relevance_croenc` experiment already showed this underperforms dedicated cross-encoders on this task.

  

---

  

*Last updated: 2026-06-26*
# Adapting Qwen3-Reranker-4B (binary) for CORAL Ordinal Regression

## Background mismatch

Qwen3-Reranker-4B was pre-trained as a **binary** reranker: given a prompt ending in
`<|im_start|>assistant\n`, the model scores relevance by comparing the logits of the
`yes` vs `no` tokens at the last position. That works zero-shot with `AutoModelForCausalLM`.

Our task is **5-class ordinal** (rating ∈ {0,1,2,3,4}). The adaptation has two parts:
swap the scoring head, then patch three tokenizer/pooling issues specific to decoder-only
models in this role.

In practice, there are three common approaches used with generative rerankers on graded relevance:

**1. Pairwise preference training (most common)**  
Convert ordinal labels into preference pairs: if item A has label 3 and item B has label 1, create a (query, A, B) "A is preferred" training signal. Fine-tune with DPO or a pairwise BCE loss. Handles all label pairs implicitly — a label-4 item generates more signal than a label-3 item would. Preserves ordinal structure without requiring a score output.

**2. Discrete rating tokens**  
Map {0,1,2,3,4} → generation tokens ("0","1","2","3","4"). Fine-tune the model to generate the rating digit. Inference score = expected value:  

s=∑k=04k⋅P(token=k∣q,d)s=k=0∑4​k⋅P(token=k∣q,d)

  
This is architecturally clean and fully preserves ordinal signal. The main cost: the model's "yes/no" pretraining advantage shifts to a new format that needs more data to calibrate.

**3. Distillation from a trained cross-encoder (most elegant for your case)**  
Use your DeBERTa Stage 2 CORAL model as a teacher. Train Qwen's "yes" logit to match the teacher's score via a regression or ranking loss. You get:

- Full ordinal signal from the teacher
- Qwen's generative pretraining preserved
- No label conversion needed at all

This is increasingly standard on MTEB leaderboards — many SOTA generative rerankers are distilled from a smaller but well-supervised cross-encoder rather than fine-tuned directly on raw labels.

---

**For your specific situation**, option 3 is the natural path: you already have a strong DeBERTa CORAL teacher. Before investing in Qwen fine-tuning, though, the question is whether the generative Qwen path can beat ettin-1b, given the prior `xl_relevance_croenc` result suggested generative backbones underperformed there. The ettin-1b experiment will tell you whether the gap is backbone capacity (in which case Qwen-4B distilled might add something) or task-specific (in which case the cross-encoder paradigm just fits this data better).

---

## Step 1 — Replace the scoring mechanism

Instead of `AutoModelForCausalLM` (yes/no logits), load as `AutoModelForSequenceClassification`
with one output unit:

```python
from transformers import AutoModelForSequenceClassification

model = AutoModelForSequenceClassification.from_pretrained(
    "Qwen/Qwen3-Reranker-4B",
    num_labels=1,           # single scalar; CORAL adds thresholds on top
    torch_dtype=torch.bfloat16,
)
```

This attaches a randomly-initialised linear head (`model.score`: hidden_size → 1) on top of
the transformer. The output is a raw scalar per sequence — the **shared backbone score** that
CORAL will use.

---

## Step 2 — Add K−1 learnable threshold biases

CORAL ordinal regression needs K−1 thresholds (4 for 5 classes). These are a separate
`nn.Parameter`, not part of the HF model:

```python
K = 5
coral_bias = torch.nn.Parameter(
    torch.linspace((K-2)/2, -((K-2)/2), K-1)   # [1.5, 0.5, -0.5, -1.5]
)

# Add to optimizer with no weight decay (bias-like)
optimizer = AdamW([
    {"params": model.parameters(), "weight_decay": 0.01},
    {"params": [coral_bias],        "weight_decay": 0.0},
])
```

Initialise in **decreasing order** so P(y≥1) > P(y≥2) > … holds at step 0
(rank-consistent from the start).

### Forward pass + loss

```python
score      = model(**enc).logits.squeeze(-1)          # (B,)  backbone scalar

# labels are rating/4 ∈ {0, .25, .5, .75, 1.0}
y_int      = (labels * (K-1)).round().long()          # {0,1,2,3,4}
thresholds = torch.arange(1, K, device=device)        # {1,2,3,4}
targets    = (y_int.unsqueeze(1) >= thresholds).float()   # (B, K-1) cumulative binary targets

logits_k   = score.unsqueeze(1) + coral_bias.unsqueeze(0)  # (B, K-1)
loss       = F.binary_cross_entropy_with_logits(logits_k, targets)
```

At inference, `score` alone is the ranking signal — rank-consistent by construction.

---

## Step 3 — Fix three tokenizer/pooling issues (decoder-only gotchas)

Decoder-only models have three defaults that make SeqClass pooling return a **constant
score** for all inputs. All three must be fixed.

### 3a. Padding token

Do **not** set `pad_token = eos_token`. Qwen3-ChatML uses `<|im_end|>` (the eos token)
as turn separator. `Qwen3ForSequenceClassification` locates the last real token via
`argmax(eq(input_ids, pad_token_id))` — with `pad == eos` it always hits the first
`<|im_end|>` in the input (end of the system prompt), the same position for every
input → constant score.

```python
# Dedicated token that never appears in chat content
if tok.pad_token is None:
    tok.add_special_tokens({"pad_token": "<|seq_pad|>"})
model.config.pad_token_id = tok.pad_token_id
```

### 3b. Padding side

Decoder models default to `padding_side="left"` for generation. SeqClass pooling requires
right-padding: with left-padding `argmax` returns 0 → pools from position 0 → constant
score.

```python
tok.padding_side = "right"
```

### 3c. Pooling formula fallback patch

`Qwen3ForSequenceClassification`'s built-in forward falls back to the **last token**
(position −1) when no pad token appears in the sequence (e.g. all sequences fill
`max_seq_len`). That last token is always `\n` from the chat template — same for all
inputs → constant score.

Override `model.forward` to use `attention_mask.sum(-1) − 1` instead:

```python
_inner = model.model
_score = model.score

def _forward_patched(input_ids=None, attention_mask=None, **kwargs):
    kwargs.pop("past_key_values", None)
    out      = _inner(input_ids=input_ids, attention_mask=attention_mask,
                      use_cache=False, **kwargs)
    hidden   = out.last_hidden_state                                     # (B, T, H)
    seq_lens = (attention_mask.sum(dim=1) - 1).clamp(min=0).long()      # last real token
    pooled   = hidden[torch.arange(len(seq_lens)), seq_lens]             # (B, H)
    from types import SimpleNamespace
    return SimpleNamespace(logits=_score(pooled), loss=None)

model.forward = _forward_patched
```

---

## Step 4 — Fix input formatting (`apply_chat_template` bug)

`apply_chat_template` in **transformers 5.9.0** with this tokenizer produces identical
74-token sequences for every input regardless of query/document. Use direct string
construction instead:

```python
# Training / fine-tuned eval
text = (
    f"<|im_start|>system\n{instruction}<|im_end|>\n"
    f"<|im_start|>user\n<Query>: {query}\n<Document>: {item}<|im_end|>\n"
    f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
)

# Zero-shot CLM eval (no <think> block — score yes/no at assistant\n)
text = (
    f"<|im_start|>system\n{instruction}<|im_end|>\n"
    f"<|im_start|>user\n<Query>: {query}\n<Document>: {item}<|im_end|>\n"
    f"<|im_start|>assistant\n"
)
```

The `<think>\n\n</think>\n\n` suffix is added for SeqClass because the model expects
its output representations to follow a (possibly empty) thinking block. Without it, the
last real token is always the `\n` after `assistant\n` — same for all inputs.

### Sanity check before any run

```python
t1 = collator._format("iphone case", "Apple iPhone 15 Case")
t2 = collator._format("running shoes men", "Nike Air Max 2024")
ids = tokenizer([t1, t2], return_tensors="pt", padding=True).input_ids
assert not (ids[0] == ids[1]).all(), "identical sequences — apply_chat_template bug active"
```

---

## Summary table: encoder-only vs Qwen3 SeqClass

| concern         | encoder-only (bge, DeBERTa)              | Qwen3-Reranker-4B                         |
|-----------------|------------------------------------------|-------------------------------------------|
| load class      | `AutoModelForSequenceClassification`     | same, but patch `forward`                 |
| pad token       | already set                              | must add `<\|seq_pad\|>`                  |
| padding side    | right (default)                          | must force right                          |
| input format    | `tokenizer(query, item)`                 | direct ChatML string                      |
| pooling         | `[CLS]` token                            | last real token via `attn_mask.sum−1`     |
| CORAL head      | `score + coral_bias`                     | same                                      |
| checkpoint extra| none                                     | `coral_bias.pt` saved separately          |

---

## Checkpoint layout

```
<run_name>/
  best/
    config.json, model.safetensors, tokenizer.json, ...
    coral_bias.pt        ← K-1 floats, saved separately from HF model
  last/
    ... (same) + optimizer.pt, scheduler.pt, train_state.json
```

`coral_bias.pt` is not part of the HF `state_dict` — it must be saved and loaded
explicitly. Forgetting it produces a model that ranks correctly (score ordering intact)
but with wrong ordinal probabilities.

---

## Three-alarm checklist before training

| check                        | assertion                                              |
|------------------------------|--------------------------------------------------------|
| Sequences are distinct       | `assert not (ids[0] == ids[1]).all()`                  |
| pad_id ≠ eos/im_end          | `assert tok.pad_token == "<\|seq_pad\|>"`              |
| padding side is right        | `assert tok.padding_side == "right"`                   |
| coral_bias loaded on resume  | look for `reloaded coral_bias: [...]` in log           |