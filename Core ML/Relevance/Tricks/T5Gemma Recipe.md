## T5Gemma Recipe — from the EmbeddingGemma paper

**T5Gemma** is a method from a separate paper — _"Encoder-Decoder Gemma: Improving the Quality-Efficiency Trade-off via Adaptation"_ (Zhang et al., 2025a, arXiv:2504.06225) — that EmbeddingGemma directly builds on.

### What it does

It takes a **Gemma 3 decoder-only** model and converts it into an **encoder-decoder model** (analogous to T5's architecture), specifically so the encoder side gains **bidirectional attention** — which decoders don't have by default.

### How it works (as described in the EmbeddingGemma paper)

1. **Initialize** the encoder-decoder model from the **Gemma 3 decoder-only checkpoint** (rather than training from scratch)
2. **Continue pretraining** on the Gemma 3 pretraining data using the **UL2 objective** (Tay et al., 2023)
    - UL2 is a unified pretraining objective that mixes multiple denoising tasks (prefix LM, causal LM, span corruption) — it was designed to produce models that generalize across encoder, decoder, and encoder-decoder tasks
3. **Extract the encoder** from this trained encoder-decoder model and use it as EmbeddingGemma's backbone

### Why EmbeddingGemma uses it

The paper explicitly justifies this choice in the ablation studies (Table 2):

> _"Encoder-decoder initialization outperforms decoder-only initialization across various task types. This suggests the encoder-decoder is able to produce more expressive representations, thanks to (i) the use of **bidirectional attention** and (ii) encoder parameters being able to **specialize in input understanding**."_

Concretely:

- **Encoder-Decoder init** → Mean(Task) = **60.4**, Mean(Type) = **53.6**
- **Decoder-only init** → Mean(Task) = 59.7, Mean(Type) = 52.6
- **Random init** → Mean(Task) = 45.2, Mean(Type) = 39.2

### In one sentence

> T5Gemma is the recipe that bridges Gemma 3's generative decoder power with the bidirectional attention needed for high-quality embeddings — it's the initialization trick that gives EmbeddingGemma a head start over simply taking the raw decoder-only weights.


## How the T5Gemma Recipe Works — In Detail

### The Problem It Solves

Gemma 3 is a **decoder-only** model. It uses **causal (unidirectional) attention** — every token can only attend to tokens before it:

```
Token 1 → Token 2 → Token 3 → Token 4
                               ↑
                   can only see 1, 2, 3 — not what comes after
```

This is great for generation, but poor for embeddings. A good embedding model needs **bidirectional context** — every token should be informed by both what comes before _and_ after it (like BERT/T5's encoder). T5Gemma is the bridge that achieves this without throwing away Gemma's pre-trained knowledge.

---

### Step 1 — Architecture Conversion: Decoder → Encoder-Decoder

The first transformation is architectural. A decoder-only model becomes a **T5-style encoder-decoder** with two distinct components:

```
BEFORE (Gemma 3 decoder-only):
┌───────────────────────────────────┐
│  Causal Self-Attention (masked)   │  ← every token only sees past tokens
│  28 transformer layers            │
└───────────────────────────────────┘
AFTER (T5Gemma encoder-decoder):
┌──────────────────────────────────┐     ┌───────────────────────────────────┐
│  ENCODER                         │     │  DECODER                          │
│  Bidirectional Self-Attention    │ ──► │  Causal Self-Attention            │
│  (mask removed → full attention) │     │  + Cross-Attention to Encoder     │
└──────────────────────────────────┘     └───────────────────────────────────┘
```

**The key change in the encoder**: the **causal attention mask is removed**. Every token now attends to every other token in both directions — this is what makes representations bidirectional and richer.

**Weight initialization**: Both the encoder and decoder are initialized from the **same Gemma 3 checkpoint**. The pre-trained weights (and all their world knowledge from 100+ languages) are preserved — only the attention masking pattern changes for the encoder side.

> [!tip] Both the encoder and decoder are initialized from the **same Gemma 3 checkpoint**

---

### Step 2 — Continued Pretraining with the UL2 Objective

After the architectural conversion, the model is continued pretrained on Gemma 3's original pretraining data using the **UL2 (Unifying Language Learning Paradigms)** objective.

UL2 mixes three types of **denoising tasks**, each with a special mode token prepended:

#### Denoiser R — Regular Span Corruption `[R]`

- Like T5/BERT's masked language modeling
- Short spans of tokens are masked in the input, the decoder must predict them
- Trains the encoder to understand local context from both sides


```
Input:  "The [MASK] fox jumps over the [MASK] dog"
Target: "quick"  "lazy"
```

#### Denoiser S — Sequential / Prefix LM `[S]`

- A prefix is given to the encoder, the decoder generates the continuation causally
- Bridges encoder-decoder training toward generation capability


```
Encoder input:  "The quick brown fox"
Decoder target: "jumps over the lazy dog"
```

#### Denoiser X — eXtreme Span Corruption `[X]`

- Very long spans masked (up to 50% of the sequence)
- Forces the encoder to reason over long-range dependencies and recover missing chunks

```
Input:  "The [MASK — very long span —] dog"
Target: "quick brown fox jumps over the lazy"
```

These three modes are mixed during training. The **encoder specializes in representation** (answering: _what does this input mean holistically?_) while the **decoder specializes in generation** (answering: _given this context, what comes next?_).

---

### Step 3 — Extract the Encoder → EmbeddingGemma's Backbone

Once T5Gemma training is done, EmbeddingGemma takes **only the encoder half**:

```
T5Gemma
├── Encoder ──► ✅ USED as EmbeddingGemma backbone
└── Decoder ──► ❌ Discarded
```

This encoder now has:

- **Bidirectional attention** across all 24 layers
- **Gemma 3's world knowledge** (100+ languages, reasoning, factual knowledge)
- **Representation-specialized weights** from UL2 span denoising

EmbeddingGemma then adds **mean pooling** + **two linear projection layers** (768 → 3072 → 768) on top, and fine-tunes with the 3-loss training recipe (NCE + GOR spread-out + distillation from Gemini Embedding).

---

### Why Not Just Use the Decoder-Only Weights Directly?

The EmbeddingGemma ablation (Table 2) answers this precisely:

|Init|Mean(Task)|Why|
|---|---|---|
|**Encoder-Decoder (T5Gemma)**|**60.4**|Bidirectional attention + encoder specialization|
|Decoder-only (raw Gemma 3)|59.7|Causal attention — early tokens can't see later context|
|Random|45.2|No pre-trained knowledge at all|

The gain is **+0.7 points**, and the paper says it's specifically from:

1. **Bidirectional attention** — the encoder sees the full sequence simultaneously, not just left-to-right
2. **Encoder specialization** — the UL2 training teaches the encoder to focus on understanding/encoding rather than generation

It's a small but reliable gain, and across specific tasks (like Retrieval: +1.9 pts, Bitext Mining: +0.3 pts) the difference is meaningful.

### Summary Diagram

Copy

```
Gemma 3 (decoder-only, causal attention)
         │
         │  ① Remove causal mask from encoder
         │  ② Add cross-attention to decoder  
         │  ③ Initialize both halves from Gemma 3 weights
         ▼
T5Gemma (encoder-decoder)
         │
         │  ④ Continue pretrain on Gemma 3 data
         │     with UL2 objective (R + S + X denoisers)
         ▼
T5Gemma (trained encoder-decoder)
         │
         │  ⑤ Discard decoder — keep encoder only
         ▼
EmbeddingGemma backbone
(bidirectional, knowledge-rich, representation-specialized)
         │
         │  ⑥ Add mean pooling + two linear projections
         │  ⑦ Fine-tune with NCE + GOR + Distillation losses
         ▼
EmbeddingGemma (final embedding model)
```

> [!note] Since the actual T5Gemma paper (arXiv:2504.06225) is behind the proxy, steps ①–⑤ are synthesized from the EmbeddingGemma paper's description + general knowledge of UL2 and encoder-decoder adaptation. If you can share the T5Gemma PDF, I can fill in any remaining specifics!