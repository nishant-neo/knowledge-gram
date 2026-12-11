#paper #llm/context-compression #icae #lora

> [!abstract] TL;DR
> **ICAE** trains a small add-on encoder (the LLM itself plus a [[LoRA]] adapter plus *k* learnable "memory tokens") to squeeze a ~512-token context into **k = 128 "memory slots"**. These are continuous vectors that the **unchanged, frozen** LLM can read in place of the original text. It is pretrained with **autoencoding + text continuation** on the Pile, then instruction-tuned on a new GPT-4-generated dataset (**PwC**). The result is about **4× compression**, about **1% extra parameters**, and **2.2–3.6× end-to-end speedup**. Memory slots beat a GPT-4-written 128-token summary, but the compression is **lossy**: ICAE still loses to the uncompressed context 45% of the time on Llama-2-7b-chat.

## Paper at a glance


| Field            | Value                                                                                       |
| ---------------- | ------------------------------------------------------------------------------------------- |
| Title            | In-Context Autoencoder for Context Compression in a Large Language Model                    |
| Authors          | Tao Ge, Jing Hu, Lei Wang, Xun Wang, Si-Qing Chen, Furu Wei                                 |
| Org              | Microsoft                                                                                   |
| Venue            | ICLR 2024                                                                                   |
| arXiv            | 2307.06945v4 (8 May 2024)                                                                   |
| Code             | github.com/getao/icae                                                                       |
| Base models      | Llama-7b, Llama-2-7b(-chat), Llama-2-13b(-chat)                                             |
| Core idea        | Learned *soft* compression of context into a few embeddings that a frozen LLM can read      |
| Headline numbers | 4× compression · ~1% extra params · 99%+ BLEU reconstruction at 512→128 · up to 3.6× faster |


## 1. Problem and motivation

- **Long context is expensive.** Self-attention cost grows with sequence length. The KV cache and GPU memory also grow linearly.
- **Earlier fixes change the architecture.** Examples are sparse attention, Longformer, recurrent memory, and LongNet. They reduce cost but often lose quality on long inputs ("Lost in the Middle", Liu et al. 2023).
- **ICAE's angle is context *compression*, not new architecture.** The same text can be written at different lengths:


| Representation    | Length for the example in Fig. 2 |
| ----------------- | -------------------------------- |
| Characters        | 2,572                            |
| (Sub-)word tokens | 512                              |
| ICAE memory slots | 128                              |


> [!question] Central question
> Is there a representation **more compact than tokens** that the LLM can condition on and still answer prompts just as well?

## 2. Key concepts (for first-time readers)

> [!info] Autoencoder
> A model with an **encoder** that squeezes input into a small "code" and a **decoder** that rebuilds the input from that code. If reconstruction works, the code has kept the information. ICAE applies this idea *inside* an LLM's context window.

> [!info] Memory tokens vs. memory slots
>
> - **Memory tokens** $m_1,\dots,m_k$ are *k* special learnable embeddings ($e_m$) **appended after the context** at the encoder input.
> - **Memory slots** $\tilde m_1,\dots,\tilde m_k$ are the encoder's **output hidden states at those positions**. Because of causal attention, each memory token can attend to the whole context, so its output acts as a summary vector.
> - Memory slots are **continuous vectors**, not words. They go straight into the decoder's input embedding positions, much like a [[Soft Prompts|soft prompt]].

> [!info] LoRA (Low-Rank Adaptation)
> This fine-tunes a big model by adding small low-rank matrices $\Delta W = BA$ to selected weights and training only those. Here it is applied to the **query and value projections** with **rank 128**.

> [!info] Compression ratio
> Original context length ÷ number of memory slots. 512 tokens → 128 slots = **4×**. 512 → 64 = **8×**.

> [!info] Teacher forcing
> During training, the decoder sees the *true* previous tokens at each step (not its own predictions) and learns to predict the next one.

> [!info] Metrics used
>
> - **BLEU-4**: n-gram overlap between reconstruction and original (1.0 = identical).
> - **EM (paper-specific)**: the **fraction of the text reconstructed perfectly from the start** before the first error. If the first 256 of 512 tokens are perfect, EM = 0.5. This is *not* the usual all-or-nothing exact match.
> - **PPL (perplexity)**: how "surprised" the model is by the true continuation. Lower is better.
> - **Win / lose / tie**: GPT-4 acts as a judge comparing two systems' answers.

## 3. Method

### 3.1 Architecture

```mermaid
flowchart LR
  C["Context c = w1..wL"] --> ENC
  MT["k memory tokens (learnable e_m)"] --> ENC
  ENC["ENCODER: target LLM + LoRA on Q,V"] --> MS["k memory slots"]
  MS --> DEC
  TAG["[AE] token / prompt p1..pm"] --> DEC
  DEC["DECODER: frozen target LLM"] --> OUT["Reconstruction / continuation / response"]
```

- **Encoder** = the target LLM + a LoRA adapter + an embedding table for *k* memory tokens. It is very lightweight.
- **Decoder** = **the untouched target LLM**. This is the key design choice: memory slots must be readable by the original model, so the decoder is never fine-tuned.
- Encoding: input `[w1 … wL, m1 … mk]`. Keep only the outputs at the *k* memory positions.
- Default settings: **k = 128**, **LoRA rank r = 128**, **max 512 tokens** (excluding memory slots) for both encoder and decoder.

> [!note] Sanity check on "~1% extra parameters" (derived)
> For Llama-7b (hidden 4096, 32 layers), LoRA r = 128 on Q and V gives 2 × (4096·128 + 128·4096) × 32 ≈ **67.1M**. The memory-token embeddings add 128 × 4096 ≈ **0.5M**. Total ≈ 67.6M / ~6.7B ≈ **1.0%**, which matches the paper's claim.

### 3.2 Pretraining objectives (self-supervised, on the Pile)

**(a) Autoencoding (AE).** Rebuild the original context from the memory slots. A special `[AE]` token tells the decoder this is the task.

$$
\mathcal{L}_{AE} = \max_{\Theta_{LoRA},\, e_m} P\big(c \mid m_1,\dots,m_k;\ \Theta_{LLM}, \Theta_{LoRA}, e_m\big)
$$

**(b) Text continuation (LM).** Predict what comes *after* the context, using only the memory slots. This stops the encoder from just memorising surface form and helps it generalise.

$$
\mathcal{L}_{LM} = \max_{\Theta_{LoRA},\, e_m} P\big(o \mid m_1,\dots,m_k;\ \Theta_{LLM}, \Theta_{LoRA}, e_m\big), \quad o = (w_{L+1},\dots,w_{L+N})
$$

**(c) Combined pretraining loss** (footnote 3):

$$
\mathcal{L}_{pretrain} = \lambda\,\mathcal{L}_{AE} + (1-\lambda)\,\mathcal{L}_{LM}, \qquad \lambda \in [0.4,\ 0.6] \text{ works best}
$$

> [!tip] Reading the equations
> Only the **LoRA weights** and the **memory-token embeddings **$e_m$** are optimised. **$\Theta_{LLM}$ stays frozen in both roles. The paper writes these as "max P"; in practice this means minimising negative log-likelihood.

### 3.3 Instruction fine-tuning (PwC dataset)

- Pretraining teaches the slots to *represent* the text. Real use, though, means *answering prompts about* the text.
- **PwC (Prompt-with-Context)** is new to this paper:
  - 20k texts sampled from the Pile.
  - GPT-4 writes **15 prompts per text**: 10 specific (half instructions, half questions) and 5 general (rephrase, summarise, title, keywords, continue), each with an answer.
  - **240k train / 18k test** (context, prompt, response) triples.
  - Test contexts are mostly **>500 tokens** (range about 400–800, Fig. 10).

$$
\mathcal{L}_{FT} = \max_{\Theta_{LoRA},\, e_m} P\big(r_1\dots r_n \mid \tilde m_1\dots\tilde m_k,\ p_1\dots p_m;\ \Theta_{LLM}\big)
$$

### 3.4 What is trained vs. frozen


| Component                     | Pretraining | Fine-tuning | Inference                     |
| ----------------------------- | ----------- | ----------- | ----------------------------- |
| Target LLM weights            | ❄️ frozen   | ❄️ frozen   | shared by encoder and decoder |
| LoRA adapter (encoder only)   | 🔥 trained  | 🔥 trained  | active only while encoding    |
| Memory-token embeddings $e_m$ | 🔥 trained  | 🔥 trained  | appended to the context       |
| `[AE]` token                  | used        | —           | —                             |


### 3.5 Training setup (Appendix A, B)


| Hyperparameter     | Value                                                  |
| ------------------ | ------------------------------------------------------ |
| Optimizer          | AdamW                                                  |
| LR                 | 1e-4 (pretrain), 5e-5 (fine-tune)                      |
| Batch size         | 256                                                    |
| Warmup             | 300 steps                                              |
| Updates            | 200k (pretrain), 30k (fine-tune)                       |
| Grad clip          | 2.0                                                    |
| Precision          | bf16                                                   |
| Hardware (train)   | 8 × A100 80GB                                          |
| Hardware (latency) | 1 × A100 80GB, AMD EPYC 7413, PyTorch 2.0.1, CUDA 11.7 |


> [!note] Derived scale (my arithmetic, not stated in the paper)
>
> - Pretraining: 256 × 200k = **51.2M sequences**. If each is ~512 tokens, that is about **26B context tokens**.
> - Fine-tuning: 256 × 30k = **7.7M samples** over 240k examples ≈ **32 epochs** of PwC, assuming the same batch size. That is a lot of passes over a GPT-4-generated dataset.

## 4. Results

### 4.1 Autoencoding quality (pretrained, Llama-7b, k = 128), Fig. 4


| Context length | Reconstruction                                                                  |
| -------------- | ------------------------------------------------------------------------------- |
| ≤ 300 tokens   | Almost perfect: ~100% BLEU and EM                                               |
| ~400+ tokens   | BLEU and EM start to drop, as the 128 slots run out of capacity                 |
| ~500 tokens    | Median BLEU **> 0.98**, median EM **≈ 0.6** (the first ~300 tokens are perfect) |
| Overall        | Cross-entropy loss **< 0.05**                                                   |


**Effect of memory size k** (Fig. 5): at 500 tokens, BLEU stays **> 0.95 at k = 128** but falls to roughly **0.65 at k = 64** and **0.43 at k = 32** (read from the plot). The authors conclude that **going beyond 4× losslessly is hard**.

### 4.2 Text continuation (Table 1)


| Context → slots | Ratio | PPL (original) | PPL (128 slots) | Δ     |
| --------------- | ----- | -------------- | --------------- | ----- |
| 128 → 128       | 1×    | 9.99           | 10.15           | +0.16 |
| 256 → 128       | 2×    | 9.45           | 9.77            | +0.32 |
| 512 → 128       | 4×    | 9.01           | 9.50            | +0.49 |


The perplexity penalty grows with the compression ratio. Even at 1× there is a small loss (+0.16).

### 4.3 "Human-like" memorisation (Tables 2 and 3)

- **Table 2 (qualitative):** reconstruction errors look like *paraphrases*, not random noise. For example, "large pretrained language model" became "large pretrained model", and "The results prove" became "The experimental evidence proves". The authors read this as the model storing *meaning*, not exact characters.
- **Table 3:** 512 tokens → 128 slots, by content type:


| Content type                              | Loss | BLEU |
| ----------------------------------------- | ---- | ---- |
| Normal text                               | 0.01 | 99.3 |
| Patterned random text (each token_id + 1) | 1.63 | 3.5  |
| Completely random text                    | 4.55 | 0.2  |


> [!quote] Authors' interpretation
> Like humans, an LLM memorises familiar, meaningful content easily and struggles with random strings. "The stronger the LLM, the fewer it needs to memorize."

### 4.4 Fine-tuned ICAE vs. original context (Table 4, PwC test, GPT-4 as judge)


| System 1 (memory slots)        | System 2 (original ~512 tokens) | Win  | Lose | Tie  | Win+Tie  |
| ------------------------------ | ------------------------------- | ---- | ---- | ---- | -------- |
| Llama-7b ICAE, k = 128         | Alpaca                          | 56.7 | 26.9 | 16.4 | **73.1** |
|                                | StableLM-7b                     | 74.1 | 18.8 | 7.2  | **81.3** |
|                                | GPT-4 (gold)                    | 3.4  | 69.4 | 27.2 | 30.6     |
| Llama-2-7b-chat ICAE, k = 64   | Llama-2-7b-chat                 | 13.6 | 51.6 | 34.8 | 48.4     |
|                                | GPT-4                           | 1.9  | 44.7 | 53.4 | 55.3     |
| Llama-2-7b-chat ICAE, k = 128  | Llama-2-7b-chat                 | 19.6 | 45.4 | 35.0 | 54.6     |
|                                | GPT-4                           | 2.8  | 25.8 | 71.4 | **74.2** |
| Llama-2-7b-chat ICAE, k = 256  | Llama-2-7b-chat                 | 22.0 | 22.2 | 55.8 | 77.8     |
|                                | GPT-4                           | 3.8  | 20.5 | 75.7 | 79.5     |
| Llama-2-13b-chat ICAE, k = 256 | Llama-2-13b-chat                | 21.9 | 20.8 | 57.3 | 79.2     |
|                                | GPT-4                           | 4.0  | 19.2 | 76.8 | **80.8** |


**Takeaways**

- At the same backbone, **compression is lossy**. At k = 128, ICAE loses to its own uncompressed Llama-2-7b-chat **45.4%** of the time. At k = 256 (~2×), win and lose are about even.
- **Stronger base model gives better compression** (Llama-1 → Llama-2 → 13B).
- The decoder for Llama-7b is the **base (non-instruction-tuned)** model. All instruction-following ability comes through the memory slots produced by the LoRA encoder.

### 4.5 Ablations (Table 5, Llama-2-7b-chat)


| Comparison                                | Win  | Lose | Tie  | Win/Lose |
| ----------------------------------------- | ---- | ---- | ---- | -------- |
| k=128 (PT) vs k=64 (PT)                   | 57.6 | 19.5 | 22.9 | 3.0      |
| k=64 (PT) vs k=32 (PT)                    | 44.7 | 21.8 | 33.5 | 2.1      |
| **k=64 (PT) vs k=128 (no PT)**            | 33.1 | 28.0 | 38.9 | 1.2      |
| **k=128 (PT) vs k=128 (no PT)**           | 60.4 | 9.5  | 30.1 | **6.4**  |
| k=128 (PT) vs k=128 (AE only)             | 36.4 | 28.5 | 35.1 | 1.3      |
| k=128 (PT) vs k=128 (LM only)             | 35.1 | 24.9 | 40.0 | 1.4      |
| **k=128 (PT) vs GPT-4 128-token summary** | 34.1 | 17.6 | 48.3 | **1.9**  |


> [!success] What the ablations show
>
> 1. **Pretraining matters most.** It gives a 6.4× win/lose ratio at the same k. A pretrained **8×** ICAE (k = 64) slightly beats a non-pretrained **4×** one (k = 128).
> 2. **AE + LM together beats either alone.**
> 3. **Memory slots beat natural-language summaries** of the same length (~2× win/lose). Soft vectors are denser than words.
> 4. Pretraining **reduces hallucination**. In Table 9, the non-pretrained ICAE says "3 years" instead of "30 years" and calls a VP "the CEO".

### 4.6 Scalability (Table 6, pretrained, 512 → 128)


| Target LLM  | AE BLEU (%) | AE Loss | PPL (orig) | PPL (slots) | Δ         |
| ----------- | ----------- | ------- | ---------- | ----------- | --------- |
| Llama-7b    | 99.1        | 0.017   | 9.01       | 9.50        | +0.49     |
| Llama-2-7b  | 99.5        | 0.009   | 8.81       | 9.18        | +0.37     |
| Llama-2-13b | 99.8        | 0.004   | 8.15       | 8.45        | **+0.30** |


A stronger LLM gives a smaller compression penalty, which supports the hypothesis that "bigger models compress better".

### 4.7 Latency (Table 7, Llama-7b, 4× compression, generate 128 tokens)


| Batch × Length | Method     | Compress (cacheable) | Decode | Total | Speedup  | Decode-only speedup if cached (derived) |
| -------------- | ---------- | -------------------- | ------ | ----- | -------- | --------------------------------------- |
| 8 × 2048       | LLM        | —                    | 24.0   | 24.0  | —        | —                                       |
|                | LLM + ICAE | 3.4                  | 3.9    | 7.3   | **3.3×** | 24.0 / 3.9 ≈ **6.2×**                   |
| 8 × 512        | LLM        | —                    | 9.3    | 9.3   | —        | —                                       |
|                | LLM + ICAE | 0.6                  | 3.7    | 4.3   | **2.2×** | 9.3 / 3.7 ≈ **2.5×**                    |
| 32 × 512       | LLM        | —                    | 24.3   | 24.3  | —        | —                                       |
|                | LLM + ICAE | 2.6                  | 4.2    | 6.8   | **3.6×** | 24.3 / 4.2 ≈ **5.8×**                   |


*The paper does not state time units (likely seconds).*

- Speedup is largest in **compute-heavy** settings (long inputs, big batches).
- **Caching:** for frequently reused texts such as textbooks, legal codes, or reports, slots can be precomputed once, leaving only decode time.

### 4.8 Multiple spans of memory slots (Fig. 6) and GPU memory

- **Method:** split a long context into N chunks, compress each chunk on its own, then **concatenate** the slot spans.
- This **did not work out of the box**. It needed a small number of multi-span samples in training, similar to OpenAI's "fill-in-the-middle" trick.
- **Fig. 6 (right):** at equal *input length*, memory slots reach lower PPL than raw tokens because each slot span covers 4× more text.
- **GPU memory claim:** 2048 memory slots ≈ 4096 tokens in quality, saving about **20GB**. Llama-7b fp16 needs ~24GB at 2048 tokens and ~44GB at 4096, without FlashAttention.

## 5. Positioning vs. related work


| Method                                      | What it compresses                                   | Needs LLM fine-tuning?                       | Key limitation (per authors)                       |
| ------------------------------------------- | ---------------------------------------------------- | -------------------------------------------- | -------------------------------------------------- |
| Wingate et al. 2022 (soft-prompt KL)        | Prompts                                              | Per-prompt optimisation                      | Backprop for every new prompt is expensive         |
| [[Gist Tokens]] (Mu et al. 2023)            | Short task instructions                              | Yes, the whole LLM                           | Short prompts only; gist tokens need the tuned LLM |
| [[AutoCompressors]] (Chevalier et al. 2023) | Long text, recursively, into summary vectors         | Yes                                          | Complex recursive training                         |
| NUGGET (Qin & Van Durme 2023)               | Text into compact embeddings                         | Encoder-decoder models                       | Not decoder-only                                   |
| LLMLingua (Jiang et al. 2023)               | Prompts into shorter *natural language*              | No                                           | Token-dropping, not learned soft vectors           |
| **ICAE**                                    | Long contexts (≤512 per span) into soft memory slots | **No, decoder frozen; LoRA on encoder only** | Lossy beyond 4×; tested only up to 13B             |


## 6. Critical notes and inconsistencies

> [!warning] Evaluation fairness
>
> - **Unequal baselines in Table 4.** Llama-7b ICAE is fine-tuned on **PwC (in-distribution)**. Alpaca and StableLM are not. Beating them partly reflects training-data match, not just compression quality.
> - **The judge may favour its own style.** PwC answers are GPT-4-generated, ICAE learns to imitate them, and GPT-4 is the judge. Footnote 7 argues that GPT-4's length bias *hurts* ICAE (short answers). Self-preference could push the other way, and this isn't discussed.
> - **A missing reference row.** The paper never reports **uncompressed Llama-2-7b-chat vs. GPT-4**. Without it, the "74.2% win+tie vs GPT-4" number is hard to interpret. Oddly, ICAE (k = 128) loses to GPT-4 *less* often (25.8%) than it loses to its own uncompressed base model (45.4%).
> - **No head-to-head with GIST, AutoCompressors, or LLMLingua** on the same benchmark. The related-work comparison is qualitative only.

> [!warning] Numbers that don't quite line up
>
> - **"Over 7× speedup with caching" isn't supported by Table 7.** Decode-only speedups computed from the table are about **6.2×, 2.5×, and 5.8×**. None exceeds 7×.
> - **Fig. 6 vs. the text.** The figure goes only up to 2048 on the x-axis. Read approximately, *1024 slots (= 4096 tokens compressed)* ≈ *2048 raw tokens*, so the effective gain at equal quality looks closer to **~2× than 4×**. The "2048 slots ≈ 4096 tokens" claim is not directly plotted.
> - **4096-token contexts on Llama-7b.** Llama-1's native window is 2048, so the 44GB / 4096-token baseline (footnote 5) and which model Fig. 6 uses are unclear.
> - **PwC count.** 20k texts × 15 prompts = 300k, but the paper reports 240k + 18k = **258k**. About 42k samples are unaccounted for (likely filtering, not stated).
> - **Max length vs. test data.** Training max is **512 tokens**, yet most PwC test contexts are **>500, up to ~800** (Fig. 10). How longer contexts are handled (truncation? multi-span?) isn't specified.
> - **8 × 2048 latency row.** With a 512-token encoder limit, 2048-token inputs must be chunked, but the paper doesn't describe this.
> - **Minor:** the text says "first ~300 *words*" for EM 0.6, but 0.6 × 512 ≈ 307 *tokens*. The text cites "the 4th row of Table 5" for the AE/LM ablation, which is actually rows 5–6. Appendix C says "Table 10" for what is Figure 10. Table 3 (BLEU 99.3, loss 0.01) and Table 6 (BLEU 99.1, loss 0.017) report slightly different numbers for apparently the same Llama-7b 512→128 setting.

> [!caution] The "human-like memory" claim is suggestive, not proven
>
> - The evidence is **one qualitative example** (Table 2) plus a random-text test (Table 3).
> - Random text failing does **not** need a cognitive explanation. 128 slots × 4096 floats is far more *raw* capacity than 512 tokens. The failure shows that the learned encoder **relies on language priors**, which is what you'd expect from any learned compressor trained on natural text.
> - The working-memory and brain-training analogies (Ericsson, Maguire, Baddeley) are interpretive framing.

> [!caution] Practical limits
>
> - Slots are **model-specific**. They work only with the exact target LLM they were trained for.
> - Compression needs a **forward pass of the full LLM + LoRA**, so it pays off mainly when slots are **cached and reused** or inputs are long and batched.
> - Tested only on **Llama-family models ≤ 13B** and a **512-token span**.

## 7. Open questions worth exploring

- [ ] Does the compression ratio really improve with scale (70B+)? The authors predict yes but haven't tested it.
- [ ] How do memory slots interact with [[Retrieval-Augmented Generation|RAG]]? Could you pre-compress the document store and retrieve slots instead of text?
- [ ] Can slots be **quantised or discretised** (as the authors propose for multimodal use) for cheaper storage?
- [ ] How well do slots handle **exact-match facts** (IDs, numbers, SKUs)? Table 9 suggests pretraining helps, but there is no targeted benchmark.
- [ ] Multi-span: does quality degrade with many concatenated spans (e.g., 32 × 128)?

## 8. Possible relevance to AdTech work (my suggestions, not from the paper)

- **Precompute slots for long ad or item content** (product descriptions, landing pages) that LLM-based relevance or retrieval models read again and again. This matches the paper's "cacheable compression" case.
- **Compress long user histories** before feeding them to an LLM ranker. This complements sequence-model approaches like [[HSTU]].
- **Sponsored-search SLMs** ([[HARNESS-LM]]): ICAE-style slots could cut prompt length and latency, but they tie you to one frozen backbone.
- **Contrast with [[FORGE]] semantic IDs**: SIDs are *discrete* compressed item identities for generation. ICAE slots are *continuous* compressed contexts for conditioning.

## 9. Glossary


| Term              | Meaning                                                              |
| ----------------- | -------------------------------------------------------------------- |
| ICAE              | In-Context Autoencoder: LoRA encoder + frozen LLM decoder            |
| Memory tokens     | Learnable embeddings appended to the context at the encoder input    |
| Memory slots      | Encoder outputs at memory-token positions; the compressed context    |
| `[AE]`            | Special token telling the decoder to reconstruct the input           |
| PwC               | Prompt-with-Context dataset (240k train / 18k test), GPT-4-generated |
| Compression ratio | Context tokens ÷ memory slots                                        |
| EM (here)         | Fraction of correctly reconstructed prefix                           |
| LoRA              | Low-rank adapter fine-tuning; here on Q and V, rank 128              |
| Soft prompt       | Continuous vectors fed as input embeddings rather than word tokens   |
| Multi-span        | Compress chunks separately, then concatenate slot spans              |


## 10. Related notes

- [[HARNESS-LM]], three-phase SLM training for sponsored search
- [[HSTU]], Generative Recommenders / "Actions Speak Louder than Words"
- [[IDRec vs MoRec]], "Where to Go Next for Recommender Systems?"
- [[FORGE]], semantic identifiers for generative retrieval
- [[Gist Tokens]] · [[AutoCompressors]] · [[LoRA]] · [[Soft Prompts]] · [[KV Cache]]

## Obsidian properties (paste at the top of your note if you want front matter)

```yaml

title: "In-Context Autoencoder for Context Compression in a Large Language Model"
aliases: [ICAE]
authors: [Tao Ge, Jing Hu, Lei Wang, Xun Wang, Si-Qing Chen, Furu Wei]
year: 2024
venue: ICLR 2024
arxiv: "2307.06945"
code: https://github.com/getao/icae
tags: [paper, llm/context-compression, icae, lora]
status: read

```

