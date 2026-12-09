---
title: "18 - LLM Training and Alignment"
tags: [interviews, llm, pretraining, distributed-training, peft, lora, rlhf, dpo, grpo, embeddings, evaluation]
---

# 18. LLM training and alignment

[Contents](../README.md) | [Previous: Transformers and LLM internals](./17_transformers_and_llm_internals.md) | [Next: LLMs for search and recommendation](./19_llms_for_search_and_recommendation.md)

> *The loss curve tells you what the model learned; the data tells you what it was taught; only evaluation tells you which one you shipped.*

## Why this matters at Staff and Principal level

A retrieval and ranking team does not need to train frontier models, but it lives downstream of every decision in the LLM training stack. Our embedding models are increasingly LLMs adapted with contrastive objectives. Our relevance labels increasingly come from an LLM judge we fine-tuned and aligned. Our query rewriters, attribute extractors and conversational surfaces are SFT'd and preference-tuned models whose failure modes (reward hacking, length bias, sycophancy, contamination-inflated offline wins) show up as ranking regressions months later. A Staff engineer must be able to say what each training stage contributes, what it costs in GPU memory and dollars, and what it can break.

What this chapter tests is ownership of the full pipeline with numbers: from data deduplication to parallelism memory math, from LoRA's rank argument to the DPO derivation, from GRPO's advantage estimate to the contamination audit that decides whether an offline gain is real. The derivations are not hazing; they are how you know which knob to turn when a run misbehaves. A candidate who can derive DPO from the KL-regularised objective knows immediately why $\beta$ controls drift from the reference and why DPO can over-optimise on preference pairs with near-identical responses.

Senior candidates typically plateau at "we fine-tuned with LoRA and it worked." Staff candidates explain why it worked, what rank and which modules, what it forgot, and how they would know. Principal candidates decide what the organisation should own: which post-training capabilities are strategic, where synthetic data is safe, how evaluation is governed so the company does not fool itself.

The thing nobody tells you: in post-training, the dataset is the model. Teams spend weeks tuning PPO hyperparameters to recover a fraction of what a day of data cleaning would have bought. Every strong post-training team I have seen spends most of its time on data and evaluation, and the algorithm is chosen for operational simplicity.

## Level calibration

| Dimension | Senior | Staff | Principal |
|---|---|---|---|
| Mechanism depth | Uses SFT, LoRA and DPO through libraries | Derives DPO, LoRA parametrisation, Bradley-Terry; explains PPO's KL penalty and GRPO's advantage | Knows where the theory breaks (off-policy preference data, reward over-optimisation) and designs around it |
| Systems and cost | Launches a multi-GPU job | Computes memory per GPU under ZeRO, TP and PP; picks a parallelism layout and justifies it | Sizes clusters and roadmaps; trades training versus serving spend across the org |
| Data judgement | Cleans a dataset | Designs dedup, quality filtering, mixture and synthetic-data pipelines with ablations | Sets data strategy and governance: provenance, licences, contamination control, synthetic-data limits |
| Evaluation | Reports benchmark scores | Builds contamination-aware eval suites and calibrated LLM judges tied to product metrics | Owns the org's definition of "better", resists Goodhart at every level |
| Influence | Ships a fine-tuned model | Runs a post-training workstream across teams | Decides build versus buy for post-training platforms and research bets |

## Primer: what you must own

### The pipeline at a glance

```mermaid
flowchart LR
    D[raw web code books] --> F[extract filter dedup]
    F --> M[mixture and curriculum]
    M --> PT[pretraining]
    PT --> CPT[long context and domain continued pretraining]
    CPT --> SFT[supervised fine-tuning]
    SFT --> PO[preference optimisation DPO or RLHF]
    PO --> RL[RL with verifiable rewards]
    RL --> E[evaluation and red teaming]
    SFT --> EMB[contrastive adaptation to embedder]
```

Each stage has a different objective, a different data regime and a different failure mode. Pretraining learns knowledge and skills from trillions of tokens with next-token prediction. Continued pretraining shifts the distribution (domain, length). SFT teaches format and instruction following from tens of thousands to millions of demonstrations. Preference optimisation shifts the policy toward what humans or judges prefer. RL with verifiable rewards improves reasoning where correctness can be checked. Contrastive adaptation turns a generator into an embedder.

### Pretraining data

The quality of a pretrained model is dominated by data. A modern web pipeline:

1. **Extraction**: HTML to text (main-content extraction beats naive tag stripping by a wide margin in downstream ablations).
2. **Language identification**: fastText-style classifiers with per-language thresholds.
3. **Heuristic filters**: document length, mean word length, symbol-to-word ratio, fraction of lines ending in punctuation, repeated n-gram fractions (Gopher-style rules), boilerplate and "lorem ipsum" patterns.
4. **Deduplication**: URL dedup, exact dedup (hashing, or suffix-array exact-substring removal; Lee et al., 2022, *Deduplicating Training Data Makes Language Models Better*), and near-dedup with MinHash LSH.
5. **Quality classification**: a classifier trained to separate reference-quality text (curated sources, or LLM-annotated "educational value" as in FineWeb-Edu, Penedo et al., 2024; or DCLM's fastText classifier, Li et al., 2024) from random web. Keep the top fraction.
6. **Safety and privacy**: toxicity filters, PII scrubbing.
7. **Decontamination**: remove documents overlapping evaluation sets (n-gram overlap).
8. **Mixture**: proportions of web, code, math, books, papers, multilingual; tuned via small-scale ablations, regression over proxy runs, or methods like DoReMi (Xie et al., 2023) that optimise domain weights with a small proxy model.
9. **Annealing**: in the final phase, upweight the highest-quality and task-relevant sources while the learning rate decays; cheap and strikingly effective.

#### MinHash LSH in one derivation

For shingle sets $A$, $B$ and a random permutation (hash) $h$, $\Pr[\min h(A) = \min h(B)] = J(A, B)$, the Jaccard similarity. Use $n = b \cdot r$ hashes split into $b$ bands of $r$ rows; two documents become candidates if any band matches entirely:

$$
\Pr[\text{candidate}] = 1 - \left(1 - s^{r}\right)^{b}
$$

an S-curve in $s = J$ with threshold near $(1/b)^{1/r}$. With $b = 14$, $r = 8$ (112 hashes), the threshold is about $0.72$: pairs at Jaccard $0.8$ become candidates with probability about $0.92$, pairs at $0.5$ with about $0.05$. Choose $b$ and $r$ by the precision-recall you want, then verify candidates exactly or cluster them.

Production note: aggressive dedup across the whole corpus can *hurt* if it removes high-quality, frequently quoted text and leaves low-quality unique pages; some pipelines dedup within crawl snapshots rather than globally for that reason. Ablate.

### Training stability

Large runs fail in a few recognisable ways:

- **Loss spikes**: sudden jumps, sometimes recovering, sometimes diverging. Causes include bad data batches, attention logit growth (entropy collapse), output-logit drift, and Adam updates that become huge when the second-moment estimate for rarely-updated parameters (rare-token embeddings) is tiny and then a large gradient arrives.
- **Mitigations**: gradient clipping (global norm 1.0); $\beta_2 = 0.95$ instead of $0.999$ so the second moment adapts faster; QK-norm; **z-loss** on the output softmax, $\mathcal{L}_z = 10^{-4} \cdot \log^2 Z$ where $Z = \sum_i e^{z_i}$, which keeps the log-partition near zero (used in PaLM); fp32 softmax and norms; weight decay; warmup; lower LR. Operational: on a spike, rewind to a checkpoint a few hundred steps earlier and skip the offending data window (PaLM did this). Keep checkpoints frequent.
- **Precision**: bf16 has fp32's exponent range so loss scaling is unnecessary; fp8 training needs per-tensor or per-block scaling and careful handling of outliers.

**$\mu$P** (Yang et al., 2022, *Tensor Programs V*): a parametrisation (initialisation scales, per-layer learning rates, output multiplier, attention $1/d$ scaling) under which optimal hyperparameters are approximately invariant to width. Tune LR and init on a 40M-parameter proxy, transfer to the big model. The alternative, used by many labs, is fitting empirical scaling rules for LR and batch size across small runs. Both beat guessing.

**Learning-rate schedules.** Cosine decay to about 10% of peak requires knowing the total steps in advance; stop early and you are mid-schedule with a suboptimal model. **Warmup-stable-decay (WSD)** holds LR constant after warmup and decays sharply over the final 10% to 20% (Hu et al., 2024, MiniCPM; Hägele et al., 2024). It matches cosine at the end, lets you branch decayed checkpoints from the stable phase for scaling studies at many durations from one run, and makes continued training natural: resume from a pre-decay checkpoint.

### Parallelism and memory

**Memory per parameter, mixed-precision Adam:**

| Item | Bytes per parameter |
|---|---|
| bf16 weights | 2 |
| bf16 gradients | 2 |
| fp32 master weights | 4 |
| Adam first moment, fp32 | 4 |
| Adam second moment, fp32 | 4 |
| Total | 16 |

A 70B model needs $1.12$ TB for these states before a single activation. Activations per layer per sequence (Korthikanti et al., 2022, *Reducing Activation Recomputation in Large Transformer Models*) are about $sbh(34 + 5as/h)$ bytes in 16-bit for sequence length $s$, micro-batch $b$, hidden $h$, heads $a$; FlashAttention removes the $5as/h$ term (no stored attention matrix). For $h = 8192$, $s = 4096$, $b = 1$: $34 \cdot 4096 \cdot 8192 \approx 1.1$ GB per layer, about 90 GB over 80 layers. Hence activation checkpointing (store layer inputs, recompute inside) and sequence parallelism.

Parallelism dimensions:

- **Data parallel (DP)**: replicate the model, split the batch, all-reduce gradients. Memory unchanged.
- **ZeRO / FSDP** (Rajbhandari et al., 2020): shard states across $N_d$ data-parallel ranks. Stage 1 shards optimizer states: $4 + 12/N_d$ bytes per parameter. Stage 2 adds gradients: $2 + 14/N_d$. Stage 3 (FSDP full shard) adds parameters: $16/N_d$, at the cost of all-gathering each layer's weights before use in forward and backward, about 1.5x the communication of plain DP.
- **Tensor parallel (TP)** (Megatron-LM): split matrices within a layer. MLP: first matrix column-parallel, second row-parallel, so one all-reduce in forward and one in backward per MLP; same for attention (split by heads). Bandwidth-hungry; keep within an NVLink domain (TP $\le 8$).
- **Sequence parallel (SP)**: in Megatron's sense, shard LayerNorm and dropout activations along the sequence in regions where TP would replicate them, converting all-reduces into reduce-scatter plus all-gather with no extra communication. Distinct from **context parallelism**, which shards attention itself across the sequence (ring attention) for long contexts.
- **Pipeline parallel (PP)**: split layers into $p$ stages; feed $m$ micro-batches. The bubble fraction for GPipe or 1F1B schedules is

$$
\text{bubble} = \frac{p - 1}{m + p - 1}
$$

so $p = 8$ needs $m \ge 32$ or so to keep the bubble under 20%. Interleaved schedules with $v$ virtual stages per device cut the bubble by about $v$ at the cost of more communication.

- **Expert parallel (EP)**: MoE experts sharded across devices with all-to-all dispatch and combine.

A typical 70B dense layout on 1,024 H100s: TP 8 within a node, PP 4 to 8 across nodes, DP (with ZeRO-1) across the rest, activation checkpointing selectively, global batch about 4M tokens. Rule of thumb: TP where bandwidth is highest, PP across nodes, DP outermost; prefer FSDP alone up to the point where per-layer all-gathers stop overlapping with compute.

### Supervised fine-tuning and instruction tuning

SFT minimises next-token loss on (prompt, response) pairs, with the loss masked to response tokens. Instruction tuning is SFT across many tasks phrased as instructions (FLAN-style collections, or curated chat data). Key facts:

- **Quality over quantity**: a few thousand to tens of thousands of high-quality examples can produce a capable chat model from a strong base (the LIMA result, Zhou et al., 2023), because SFT mostly teaches format and style, not knowledge.
- **Packing** many short examples into a sequence improves throughput; use attention masking across example boundaries or accept minor contamination.
- **Chat templates** are part of the model contract. Mismatched templates at inference are a top cause of "the fine-tune got worse" reports.
- **Forgetting** is real: SFT on a narrow task erodes general capability. Mix in general instruction data and evaluate on a broad suite.

### Parameter-efficient fine-tuning

**LoRA** (Hu et al., 2021): freeze $W_0 \in \mathbb{R}^{d \times k}$ and learn a low-rank update

$$
W = W_0 + \frac{\alpha}{r} B A, \qquad B \in \mathbb{R}^{d \times r},\; A \in \mathbb{R}^{r \times k},\; r \ll \min(d, k)
$$

$A$ is initialised randomly and $B = 0$ so training starts exactly at the pretrained model. Trainable parameters per matrix: $r(d + k)$ instead of $dk$. The motivating evidence is that fine-tuning updates have low intrinsic dimension (Aghajanyan et al., 2020). The $\alpha / r$ scaling keeps the update magnitude roughly constant as you change $r$ (rsLoRA argues $\alpha/\sqrt{r}$ is the right scaling for stability at high rank). At inference, merge $W_0 + \frac{\alpha}{r} BA$ for zero added latency, or keep adapters separate to serve many tasks over one base.

Practical defaults: apply to all linear layers (attention and MLP), not just $W_Q, W_V$; $r$ of 8 to 64; LR about 10x higher than full fine-tuning (1e-4 to 2e-4). LoRA learns less and forgets less than full fine-tuning (Biderman et al., 2024): fine for style and narrow tasks, weaker for injecting large amounts of new knowledge.

**QLoRA** (Dettmers et al., 2023): quantise the frozen base to 4-bit NormalFloat (NF4, quantiles of a normal distribution, information-theoretically suited to normally distributed weights), keep LoRA adapters in bf16, and backpropagate through the dequantised weights. Double quantisation quantises the per-block scale constants themselves (from about 0.5 to about 0.13 bits per parameter of overhead). Paged optimizers absorb memory spikes. A 65B model fine-tunes on a single 48 GB GPU.

### Reward modelling and RLHF

**Bradley-Terry** reward model: given prompt $x$ and responses $y_w \succ y_l$,

$$
P(y_w \succ y_l \mid x) = \sigma\!\left(r_\phi(x, y_w) - r_\phi(x, y_l)\right), \qquad \mathcal{L}_{\text{RM}} = -\mathbb{E}\left[\log \sigma\!\left(r_\phi(x, y_w) - r_\phi(x, y_l)\right)\right]
$$

The reward model is usually the SFT model with a scalar head. Rewards are identified only up to a per-prompt constant; normalise.

**RLHF objective** (Ouyang et al., 2022, InstructGPT):

$$
\max_{\pi_\theta} \; \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x)}\left[r_\phi(x, y)\right] - \beta\, \mathbb{D}_{\mathrm{KL}}\!\left[\pi_\theta(\cdot \mid x) \,\Vert\, \pi_{\text{ref}}(\cdot \mid x)\right]
$$

optimised with PPO. In practice the KL is applied per token as a reward shaping term $-\beta \log \frac{\pi_\theta(y_t \mid \cdot)}{\pi_{\text{ref}}(y_t \mid \cdot)}$ with the RM score added at the final token; a value network (critic) estimates returns for GAE advantages; the PPO clipped surrogate $\min(\rho_t A_t, \mathrm{clip}(\rho_t, 1-\epsilon, 1+\epsilon) A_t)$ limits each update. Four models in memory (policy, reference, reward, value), generation in the loop, and many sensitive hyperparameters: this is why simpler alternatives took over for many uses.

### DPO and friends

**DPO** (Rafailov et al., 2023). The KL-regularised objective above has a closed-form optimum for each $x$:

$$
\pi^*(y \mid x) = \frac{1}{Z(x)}\, \pi_{\text{ref}}(y \mid x) \exp\!\left(\frac{r(x, y)}{\beta}\right)
$$

Invert for the reward: $r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$. Substitute into Bradley-Terry; $Z(x)$ cancels in the difference. Parametrise $\pi^*$ by $\pi_\theta$ and maximise the likelihood of preferences:

$$
\mathcal{L}_{\text{DPO}} = -\mathbb{E}\left[\log \sigma\!\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)\right]
$$

No reward model, no sampling, two forward passes (policy and frozen reference) per pair. Caveats: it is offline (preferences collected from other policies), so it can push probability mass to unseen responses; with near-deterministic preferences the implicit reward margins can grow unboundedly, overfitting; likelihoods of *both* chosen and rejected often decrease during training. Online or iterative DPO (re-sampling pairs from the current policy and re-labelling with a judge) closes much of the gap to PPO.

Variants:

- **IPO** (Azar et al., 2023): replaces the log-sigmoid with a squared loss pulling the log-ratio margin toward $1/(2\tau)$, which regularises toward the reference even with deterministic preferences.
- **KTO** (Ethayarajh et al., 2024): uses unpaired binary feedback (good or bad) with a prospect-theory value function relative to a reference point; useful when you have thumbs-up/down logs rather than pairs, which is exactly what product logs look like.
- **ORPO** (Hong et al., 2024): adds an odds-ratio penalty to the SFT loss, removing the reference model and the separate SFT stage.
- **SimPO** (Meng et al., 2024): reference-free, uses length-normalised average log-probability as the implicit reward plus a target margin; reduces length exploitation.

### RL with verifiable rewards and GRPO

When correctness is checkable (math answers, unit tests, schema validity, exact retrieval of a known item), skip the learned reward model and use the checker: **RLVR**. **GRPO** (Shao et al., 2024, DeepSeekMath) removes PPO's critic: for each prompt sample a group of $G$ responses, score them, and use the group-normalised reward as every token's advantage:

$$
\hat{A}_i = \frac{r_i - \mathrm{mean}(r_1, \dots, r_G)}{\mathrm{std}(r_1, \dots, r_G)}
$$

The loss is PPO's clipped surrogate with $\hat{A}_i$, plus a KL penalty to the reference estimated per token as $\frac{\pi_{\text{ref}}}{\pi_\theta} - \log \frac{\pi_{\text{ref}}}{\pi_\theta} - 1$ (an unbiased, non-negative estimator). DeepSeek-R1 (2025) showed large-scale GRPO with rule-based rewards elicits long chain-of-thought reasoning, even from a base model (R1-Zero).

Known issues: groups where all responses get the same reward give zero advantage and waste compute (filter or resample, as in DAPO); per-response length normalisation and std normalisation introduce biases toward longer incorrect responses and toward too-easy or too-hard prompts (analysed in Liu et al., 2025, *Understanding R1-Zero-Like Training*, which proposes Dr. GRPO); entropy collapse reduces exploration; and verifiers can be gamed (format hacks, partial-credit exploits).

### Reward hacking and process versus outcome rewards

Any learned reward is a proxy. Gao et al. (2023, *Scaling Laws for Reward Model Overoptimization*) showed the gold reward first rises then falls as the policy moves away from its initialisation (measured by KL), with larger reward models delaying the peak. Familiar hacks: length (longer answers win with human and LLM raters), sycophancy, hedging, formatting tricks, and in RLVR, exploiting checker weaknesses.

**Outcome reward models** score the final answer. **Process reward models** score each reasoning step; Lightman et al. (2023, *Let's Verify Step by Step*) found PRMs trained on step-level human labels selected correct solutions more reliably than ORMs in best-of-N on MATH. Process labels are expensive; automatic labels via Monte Carlo rollouts from each step (Math-Shepherd style) are cheaper but noisy. At RL scale PRMs are themselves hackable, and several recent large reasoning recipes chose outcome rewards with verifiers instead.

### Synthetic data and self-distillation

Synthetic data now feeds every stage: instruction generation (Self-Instruct), rewriting web text into higher-quality forms, rejection-sampled reasoning traces (STaR-style: keep only traces that reach the right answer), teacher-to-student distillation, and synthetic query-document pairs for embedding training. Risks: **model collapse** when models train recursively on their own outputs without fresh data (Shumailov et al., 2024): tails of the distribution vanish first; accumulating synthetic data alongside real data rather than replacing it largely avoids collapse. Also: homogenised style, inherited teacher errors and biases, licence terms of the teacher model, and evaluation contamination when the teacher saw the benchmark.

### Evaluation

- **Contamination**: benchmark items leak into pretraining via the web. Detection: n-gram overlap (13-gram was used in GPT-3's analysis), perplexity or Min-K% probability membership tests, canary strings, and comparison on freshly written or perturbed variants. Paraphrased contamination evades n-gram checks, so held-out, privately authored, time-split evals are the real defence.
- **Benchmarks** saturate and get gamed. For a product team, the evaluation that matters is task-specific and tied to online metrics.
- **LLM-as-judge** (Zheng et al., 2023): scalable, correlates reasonably with humans on many tasks, but has position bias, verbosity bias and self-preference. Mitigate by swapping order and averaging, rubric-based scoring, reference answers, calibrating against a human-labelled set with agreement metrics (Cohen's $\kappa$), and periodic re-audits. LLM relevance judges for search can approach human-assessor agreement when carefully prompted and calibrated (Thomas et al., 2023, Bing relevance labelling).

### Embedding models from LLMs

The modern recipe:

1. **Backbone**: an encoder (E5, GTE, BGE families) or a decoder LLM (E5-Mistral, NV-Embed, GTE-Qwen).
2. **Weakly supervised contrastive pretraining** on hundreds of millions of naturally occurring pairs (title-body, question-answer, query-click) with InfoNCE and large in-batch negatives (E5: Wang et al., 2022; GTE: Li et al., 2023).
3. **Supervised fine-tuning** with labelled pairs and mined hard negatives, filtered by a cross-encoder to remove false negatives.
4. **Instructions** on the query side so one model serves many tasks (Instructor, Su et al., 2023; E5-Mistral's task-description prefixes).
5. For decoders: last-token pooling, or bidirectional conversion (LLM2Vec: enable bidirectional attention, train with masked next-token prediction, then unsupervised SimCSE-style contrastive learning).
6. **Synthetic data**: E5-Mistral (Wang et al., 2024, *Improving Text Embeddings with Large Language Models*) generated diverse synthetic retrieval tasks with a proprietary LLM across many languages and fine-tuned Mistral-7B with LoRA for under a thousand steps, reaching state of the art at the time.
7. **Matryoshka** losses (Kusupati et al., 2022) so prefixes of the embedding are usable at smaller dimensions.

The InfoNCE loss and negative mining are covered in depth in [Bi-encoders and contrastive learning](./06_bi_encoders_and_contrastive_learning.md).

### Continued pretraining for a domain

Domain-adaptive pretraining (Gururangan et al., 2020, *Don't Stop Pretraining*) still pays: continue next-token training on domain text (catalogue, reviews, support logs, queries) before SFT. Recipe: re-warm the learning rate to a fraction of the original peak and re-decay; mix in 5% to 25% general "replay" data to limit forgetting (Ibrahim et al., 2024, *Simple and Scalable Strategies to Continually Pre-train Large Language Models*); consider tokenizer extension only when fertility on domain text is bad, and initialise new embeddings as the mean of their sub-token embeddings; measure domain perplexity *and* a general regression suite. Expect gains concentrated in domain terminology, entities and style; expect losses in general reasoning if replay is too low.

## Question bank

Seventeen questions. Foundations questions are warm-ups any Staff candidate should finish quickly; the Depth and Staff questions are where levelling happens; the Principal questions have no single right answer and are scored on judgement and structure.

### Foundations

#### Q18.1 — Memory math for training
`Level: Foundations` · `Type: Math` · `Time: ~10 min`

**Ask:** Where does "16 bytes per parameter" come from for mixed-precision Adam? How much memory per GPU does a 70B model need under ZeRO stages 1, 2 and 3 on 64 GPUs, and what have you forgotten?

**Listen for:**

- Breakdown 2 + 2 + 4 + 4 + 4 with reasons for the fp32 master copy.
- Correct per-stage formulas.
- Activations as the forgotten term, with an estimate and mitigation.
- Communication cost of stage 3.
- Mentions temporary buffers and fragmentation.

<details markdown="1">
<summary>Model answer</summary>

Mixed-precision training keeps bf16 weights (2 bytes) for the forward and backward, bf16 gradients (2), and an fp32 master copy of the weights (4) because bf16's 8-bit mantissa cannot accumulate small updates: an update of $10^{-5}$ relative to a weight of $1$ rounds away. Adam keeps two fp32 moments (4 + 4). Total 16 bytes per parameter. (With fp32 gradients accumulated across micro-batches it can be 18.)

70B model: $70 \times 10^9 \times 16 = 1.12$ TB total.

- **ZeRO-1** (shard optimizer states, the 12 bytes of master plus moments): $2 + 2 + 12/64 = 4.19$ bytes per param, about 293 GB per GPU. Does not fit on 80 GB.
- **ZeRO-2** (also shard gradients): $2 + 14/64 = 2.22$ bytes, about 155 GB. Still does not fit.
- **ZeRO-3 / FSDP** (also shard parameters): $16/64 = 0.25$ bytes, $17.5$ GB per GPU. Fits, with room for activations.

Forgotten: activations. Per layer per sequence about $34\, s\, h$ bytes with FlashAttention (micro-batch 1): at $s = 4096$, $h = 8192$, about 1.1 GB per layer, 90 GB for 80 layers. With full activation checkpointing you keep only layer inputs ($2sh$ bytes = 64 MB per layer, about 5 GB total) and recompute, paying about 33% more compute. Also forgotten: all-gather buffers for the current and prefetched layer under ZeRO-3 (a 70B layer is about 0.86B params, 1.7 GB in bf16 per buffer), communication buckets, the CUDA context, and allocator fragmentation; budget 10 to 15 GB.

Communication: ZeRO-3 all-gathers parameters in forward and again in backward, and reduce-scatters gradients: about 1.5x the traffic of plain DP's all-reduce. Across nodes on 400 Gb/s per GPU it can still overlap with compute for a 70B model at reasonable micro-batch sizes, but at very large scale people combine FSDP within a group with TP and PP to reduce the gather size.

</details>

**Follow-ups:**

- With 8-bit Adam states, what changes? Expected: moments drop to 1 byte each, total about 10 bytes per param.
- Why can't you just keep everything in bf16? Expected: update underflow; some recipes use stochastic rounding or Kahan summation to make it work.

**Red flags:**

- Counts only weights.
- Thinks ZeRO reduces activation memory.

#### Q18.2 — LoRA from first principles
`Level: Foundations` · `Type: Math` · `Time: ~12 min`

**Ask:** Derive LoRA's parametrisation, explain the initialisation and the $\alpha/r$ factor, count trainable parameters for rank 16 on all linear layers of a 70B Llama-style model, and tell me how QLoRA changes the memory picture.

**Listen for:**

- $W_0 + \frac{\alpha}{r} BA$ with $B = 0$ initialisation and why.
- $r(d+k)$ parameters per matrix, arithmetic for the full model.
- Low intrinsic dimension argument; what LoRA is bad at.
- QLoRA: NF4, double quantisation, paged optimizers, compute in bf16.
- Merge for inference versus multi-adapter serving.

<details markdown="1">
<summary>Model answer</summary>

Fine-tuning learns $\Delta W$ for each weight $W_0 \in \mathbb{R}^{d \times k}$. Hypothesis: $\Delta W$ has low rank. Parametrise $\Delta W = \frac{\alpha}{r} BA$ with $B \in \mathbb{R}^{d \times r}$, $A \in \mathbb{R}^{r \times k}$. Forward: $h = W_0 x + \frac{\alpha}{r} B(Ax)$, so compute adds $r(d + k)$ multiply-adds per token per matrix.

Initialisation: $A \sim \mathcal{N}(0, \sigma^2)$ (or Kaiming), $B = 0$. Then $\Delta W = 0$ at step 0, so the model starts exactly at the pretrained function, and gradients reach $B$ immediately ($\partial \mathcal{L}/\partial B = \frac{\alpha}{r} g (Ax)^\top \ne 0$). Initialising both to zero would leave both gradients zero forever.

$\alpha/r$: with Adam, update size per parameter is roughly LR-scale regardless of gradient magnitude, so increasing $r$ would increase $\lVert \Delta W \rVert$; dividing by $r$ approximately decouples the effective learning rate from rank so you can sweep $r$ without retuning LR. rsLoRA shows that for large $r$, $\alpha/\sqrt{r}$ keeps learning stable and lets high ranks actually help.

Parameter count, rank 16, 70B shape ($d = 8192$, KV width $1024$, $d_{ff} = 28672$, 80 layers):

- $W_Q$, $W_O$: $16 \times (8192 + 8192) = 262\text{K}$ each.
- $W_K$, $W_V$: $16 \times (8192 + 1024) = 147\text{K}$ each.
- Gate, up, down: $16 \times (8192 + 28672) = 590\text{K}$ each.

Per layer about $2.59$M; times 80 about $207$M trainable parameters, 0.3% of the model. Optimizer states for those: $207\text{M} \times 16 \approx 3.3$ GB. Frozen base in bf16: 141 GB, so a node of 2 to 4 GPUs with activations.

QLoRA: store the frozen base in 4-bit NF4 with block size 64 and one scale per block: $70\text{B} \times 0.5$ bytes $= 35$ GB plus scale overhead; double quantisation shrinks the scale overhead from about 0.5 to about 0.13 bits per parameter. Forward and backward dequantise blocks to bf16 on the fly for matmuls; gradients flow through the frozen dequantised weights into the adapters. Paged optimizers move optimizer state to CPU memory under spikes. A 70B model then fine-tunes on a single 80 GB GPU with modest sequence lengths. Cost: dequantisation overhead slows each step, and quantisation error slightly shifts the base, though the paper found NF4 QLoRA matched 16-bit LoRA on their benchmarks.

When LoRA is the wrong tool: injecting large volumes of new knowledge (continued pretraining scale), or tasks where full fine-tuning's higher-rank updates matter (Biderman et al., 2024 found LoRA lags full fine-tuning on code and math continued pretraining but forgets less). For our use cases (query rewriting, relevance labelling, embedding adaptation), LoRA is usually adequate and makes multi-tenant serving easy: one base, many adapters, batched with per-request adapter selection.

</details>

**Follow-ups:**

- Should you merge adapters before serving? Expected: merge for single-task latency; keep separate for multi-tenant serving with batched LoRA kernels.
- Which modules matter most? Expected: MLP plus attention beats attention-only at equal parameter budget in most reports.

**Red flags:**

- Initialises both matrices randomly.
- Thinks LoRA reduces activation memory substantially.

#### Q18.3 — Bradley-Terry reward models
`Level: Foundations` · `Type: Math` · `Time: ~10 min`

**Ask:** Write the reward-model loss for pairwise preferences, explain what Bradley-Terry assumes, and tell me how you would know your reward model is good enough to optimise against.

**Listen for:**

- Correct loss and its link to logistic regression on reward differences.
- Shift invariance and normalisation.
- Assumptions: transitivity, single latent scalar, annotator homogeneity, no ties.
- Evaluation: held-out pairwise accuracy, calibration, length correlation, agreement with gold on policy samples.
- Distribution-shift awareness: RM accuracy on policy outputs drifts.

<details markdown="1">
<summary>Model answer</summary>

Model each response's quality as a scalar $r(x, y)$; preferences follow $P(y_w \succ y_l) = \sigma(r_w - r_l)$. Maximum likelihood gives

$$
\mathcal{L} = -\mathbb{E}_{(x, y_w, y_l)}\left[\log \sigma\!\left(r_\phi(x, y_w) - r_\phi(x, y_l)\right)\right]
$$

which is logistic regression on the difference. Adding any function $c(x)$ to all rewards for a prompt leaves the likelihood unchanged, so the RM is identified only up to per-prompt shifts; normalise rewards (for example, subtract a running mean) before RL. Practical details: one epoch usually (RMs overfit fast), initialise from the SFT model, a small margin term when annotators supply preference strength, and ensembling for uncertainty.

Assumptions: a single latent quality scalar (no context-dependent cycles), transitive preferences, homogeneous annotators (in reality annotator agreement is often only 60% to 75%), and no ties. Disagreement caps achievable accuracy, so a 70% held-out accuracy can be near the ceiling.

Good enough to optimise against?

- Held-out pairwise accuracy compared with inter-annotator agreement.
- Calibration: predicted $\sigma(\Delta r)$ versus empirical win rates in buckets.
- Spurious correlations: correlation of reward with length, with markdown formatting, with confident tone. If length alone predicts the preference at 60%, the policy will learn length.
- Accuracy on *policy samples*, not just on the training distribution: sample from the current policy, have humans or a strong judge label pairs, check RM agreement. This is the number that degrades during RL.
- Best-of-N sanity check: pick the best of 16 samples by RM, have humans compare with a random sample. If best-of-N does not win clearly, RL will not either.

</details>

**Follow-ups:**

- How does a reward model differ from a click model trained on logs? Expected: same logistic form; position bias and exposure confounding are the click-model analogue of annotator bias. See [Learning to rank](./10_learning_to_rank.md).
- How would you model ties? Expected: Rao-Kupper or Davidson extensions, or drop ties.

**Red flags:**

- Regresses absolute scores without discussing scale.
- No mention of distribution shift during RL.

#### Q18.4 — What SFT actually teaches
`Level: Foundations` · `Type: Concept` · `Time: ~8 min`

**Ask:** What does supervised fine-tuning teach a pretrained model, and what does it not? Give me the practical details that make SFT runs succeed or fail.

**Listen for:**

- Format, style and instruction following versus knowledge.
- Loss masking on prompts, chat templates, packing with proper masking.
- Data quality over quantity; diversity.
- Forgetting and hallucination when SFT targets exceed the model's knowledge.
- Evaluation beyond loss.

<details markdown="1">
<summary>Model answer</summary>

SFT mostly teaches *how* to respond: the turn format, instruction following, tone, refusal behaviour, output schemas. Knowledge comes from pretraining; LIMA's result that about 1,000 curated examples produce a competitive chat model supports the "superficial alignment" view, though more data still helps on harder skills. SFT on facts the model does not know tends to teach it to *produce confident answers without grounding*, i.e. hallucination; this is a known effect (fine-tuning on unknown facts is learned slowly and increases hallucination), so SFT data should mostly be answerable from the model's knowledge or from provided context.

Practical details that decide success:

- Mask loss on prompt tokens; train only on assistant turns.
- Use the exact chat template you will serve; special tokens must match.
- Pack examples to fill sequences, with document-level attention masking to avoid cross-example attention, or at least separators.
- LR around 1e-5 to 2e-5 for full fine-tuning of 7B to 70B, 1 to 3 epochs; overfitting shows as degraded open-ended quality before loss looks bad.
- Diversity of tasks and prompts beats volume of near-duplicates; dedup SFT data and decontaminate against evals.
- Mix general instruction data with domain data (10% to 50%) to limit forgetting.
- Evaluate on held-out task metrics and a general regression suite; validation loss is weakly correlated with quality.

</details>

**Follow-ups:**

- When would you skip SFT and go straight to preference tuning? Expected: rarely; ORPO merges them; most pipelines need SFT for format.
- How do you SFT a model to output strict JSON for attribute extraction? Expected: schema-constrained decoding at inference plus SFT; validate with a parser.

**Red flags:**

- Believes SFT is the place to teach large new knowledge.
- Trains on prompts and responses without masking and cannot say why it matters.

#### Q18.5 — Compute budget on the back of an envelope
`Level: Foundations` · `Type: Math` · `Time: ~8 min`

**Ask:** You are asked to pretrain an 8B dense decoder on 15T tokens. Estimate the training FLOPs, the wall-clock time on 1,024 H100s, and explain why anyone would train an 8B model on roughly 90 times more tokens than the Chinchilla-optimal amount.

**Listen for:**

- The $6ND$ rule and where the 6 comes from (2 forward, 4 backward).
- A realistic MFU assumption (35-50%) rather than peak FLOPs.
- Chinchilla: roughly 20 tokens per parameter minimises loss for a fixed training budget, not for total lifetime cost.
- Overtraining is a deliberate trade of training compute for cheaper inference.

<details markdown="1">
<summary>Model answer</summary>

**FLOPs.** For a dense transformer, a forward pass costs about $2N$ FLOPs per token (one multiply and one add per parameter), and the backward pass costs about twice that because you compute gradients with respect to both activations and weights. So training costs

$$
C \approx 6ND = 6 \times 8\times10^{9} \times 15\times10^{12} = 7.2\times10^{23}\ \text{FLOPs}.
$$

This ignores the attention score computation, which adds roughly $6 \cdot n_{\text{layers}} \cdot T \cdot d$ per token for context length $T$ (with causal masking, if the kernel exploits it). At 8K context and $d=4096$ this is a correction of a few percent to around ten percent, not an order of magnitude. Activation recomputation adds another forward pass (about $8ND$ total) if you use full checkpointing.

**Wall-clock.** H100 dense BF16 peak is just under $10^{15}$ FLOP/s. A well-tuned run sustains 40% MFU, so about $4\times10^{14}$ effective FLOP/s per GPU:

$$
\frac{7.2\times10^{23}}{4\times10^{14}} = 1.8\times10^{9}\ \text{GPU-seconds} \approx 5\times10^{5}\ \text{GPU-hours}.
$$

On 1,024 GPUs that is about 490 hours, roughly 20 days. The thing nobody tells you is that the realised number is typically 1.5-3x higher: node failures and restarts, checkpoint stalls, data-loader hiccups, ablation runs, and the annealing and long-context phases all eat budget. Plan for a month and a half of cluster time, not three weeks.

**Why overtrain.** Chinchilla (Hoffmann et al., 2022) answers: for a fixed *training* compute budget, which $(N, D)$ minimises loss? Answer: roughly $D \approx 20N$, i.e. 160B tokens for 8B parameters. But that objective ignores inference. Each generated token costs about $2N$ FLOPs forever. If the model will serve trillions of tokens, a smaller model trained far past the compute-optimal point reaches the quality of a larger Chinchilla-optimal model while being several times cheaper per query. Loss keeps decreasing with more data (with diminishing returns), so the extra training compute buys a permanent inference discount. This is the reasoning behind the Llama 3 and Qwen-style "small model, huge token count" recipes.

The constraint that bites next is data: 15T unique high-quality tokens is near the frontier of what filtered web data provides, so beyond this point teams repeat data (a few epochs are nearly as good as fresh data, per Muennighoff et al., 2023) or lean on synthetic data.

</details>

**Follow-ups:**

- How does the estimate change for a mixture-of-experts model with 8B active and 50B total parameters? (Use active parameters for FLOPs; memory and communication scale with total.)
- What MFU would you consider a red flag at this scale, and what would you check first?
- If inference volume is unknown, how do you choose the model size?

**Red flags:**

- Using peak FLOPs with 100% utilisation.
- Believing Chinchilla-optimal means "best model to ship".
- Off by 1,000x because of confusing tera and peta.

#### Q18.6 — Loss masking and sequence packing in SFT
`Level: Foundations` · `Type: Coding` · `Time: ~10 min`

**Ask:** Write the label construction for a multi-turn chat SFT example so that only assistant tokens contribute to the loss. Then explain what goes wrong when you pack several short examples into one 4K sequence, and how to fix it.

**Listen for:**

- Labels set to the ignore index (-100) for system, user and template tokens; the end-of-turn token of the assistant *is* trained.
- Shift-by-one is done by the model or the loss, not twice.
- Packing without document-aware attention lets examples attend to each other.
- Loss normalisation: per-token versus per-example averaging changes the effective weighting of long answers.

<details markdown="1">
<summary>Model answer</summary>

**Masking.** The chat template turns messages into a token stream with role markers. We want the model to learn to *produce* assistant turns, not to imitate users, so every non-assistant token gets label -100, which PyTorch's cross-entropy ignores.

```python
IGNORE = -100

def build_example(messages, tok):
    input_ids, labels = [], []
    for m in messages:
        header = tok.encode(f"<|{m['role']}|>\n", add_special_tokens=False)
        body = tok.encode(m["content"], add_special_tokens=False)
        end = [tok.convert_tokens_to_ids("<|end|>")]
        input_ids += header + body + end
        if m["role"] == "assistant":
            labels += [IGNORE] * len(header) + body + end
        else:
            labels += [IGNORE] * (len(header) + len(body) + len(end))
    return input_ids, labels
```

Two details matter. First, train the end-of-turn token: if you mask it, the model never learns to stop and rambles at inference. Second, Hugging Face causal-LM models shift labels internally; if you also shift in your collator, you train the model to predict the current token, which gives a suspiciously low loss and a useless model.

**Packing.** SFT examples are short and variable, so padding to 4K wastes most of the compute. Packing concatenates examples into full rows. The naive version keeps a single causal mask over the whole row, so tokens of example B can attend to example A. Effects: contamination across unrelated conversations, a model that learns to tolerate junk context, and a train-inference mismatch because at serving time there is no preceding conversation. Position ids also keep counting, so example B starts at position 2,700 instead of 0.

The fix is a block-diagonal causal mask plus position ids that reset per document. FlashAttention's variable-length kernels take cumulative sequence lengths (`cu_seqlens`) and do exactly this with no wasted FLOPs; frameworks expose it as "packing with position-id reset" or document masking. For pretraining, cross-document attention is often tolerated, though document masking helps there too, especially for long-context training.

**Normalisation.** With masking, the loss is a mean over unmasked tokens in the batch. That means an example with a 2,000-token answer has 100 times the weight of a 20-token answer. Sometimes that is desired; often it biases the model toward verbose styles. Alternatives are averaging per example first, or reweighting by source. Also note that with gradient accumulation, averaging per micro-batch and then over micro-batches is not the same as a global token average when micro-batches have different token counts; this was a real bug in several popular trainers until 2024.

</details>

**Follow-ups:**

- Should you train on the user turns at all? When might it help? (Some work finds small gains on tiny datasets; usually a regulariser, not a default.)
- How do you handle multi-turn data where earlier assistant turns are low quality?
- How does packing interact with sequence-level metrics like per-example loss logging?

**Red flags:**

- Computing loss on the whole sequence including the prompt without being aware of it.
- Masking the end-of-turn token.
- Not knowing that packed examples can attend across boundaries.

### Depth

#### Q18.7 — Derive DPO
`Level: Senior` · `Type: Math` · `Time: ~15 min`

**Ask:** Starting from the KL-regularised reward maximisation objective, derive the DPO loss. Then tell me what $\beta$ does and two ways DPO misbehaves in practice.

**Listen for:**

- Closed-form optimal policy via the Gibbs variational principle or a Lagrangian.
- Reward reparametrisation and cancellation of $Z(x)$.
- Final loss written correctly with reference model ratios.
- $\beta$ as inverse temperature controlling deviation from the reference.
- Failure modes: offline distribution shift, decreasing chosen likelihood, length exploitation, overfitting on deterministic preferences.

<details markdown="1">
<summary>Model answer</summary>

Objective for each prompt $x$:

$$
\max_{\pi} \; \mathbb{E}_{y \sim \pi(\cdot \mid x)}[r(x, y)] - \beta\, \mathbb{D}_{\mathrm{KL}}[\pi(\cdot \mid x) \Vert \pi_{\text{ref}}(\cdot \mid x)]
$$

Rewrite as

$$
\max_\pi \; \sum_y \pi(y \mid x)\left[r(x,y) - \beta \log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)}\right]
= -\beta \min_\pi \sum_y \pi(y \mid x) \log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)\, e^{r(x,y)/\beta}}
$$

Define $\pi^*(y \mid x) = \pi_{\text{ref}}(y \mid x)\, e^{r(x,y)/\beta} / Z(x)$ with $Z(x) = \sum_y \pi_{\text{ref}}(y \mid x) e^{r(x,y)/\beta}$. The minimand becomes $\mathbb{D}_{\mathrm{KL}}[\pi \Vert \pi^*] - \log Z(x)$, minimised uniquely at $\pi = \pi^*$.

Invert: $r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$.

Plug into Bradley-Terry; the $\beta \log Z(x)$ terms cancel in $r(x, y_w) - r(x, y_l)$:

$$
P(y_w \succ y_l \mid x) = \sigma\!\left(\beta \log \frac{\pi^*(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi^*(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)
$$

Replace $\pi^*$ with $\pi_\theta$ and maximise preference likelihood:

$$
\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l)}\left[\log \sigma\!\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)\right]
$$

The gradient weights each pair by $\sigma(\hat{r}_l - \hat{r}_w)$, i.e. how wrong the implicit reward currently is, raising $\log \pi_\theta(y_w)$ and lowering $\log \pi_\theta(y_l)$. Sequence log-probs are sums over tokens.

$\beta$: the inverse temperature of the implied reward. Small $\beta$ allows large departures from $\pi_{\text{ref}}$ (stronger optimisation, more risk); large $\beta$ keeps the policy close. Typical 0.05 to 0.5.

Misbehaviour:

1. **Offline shift.** The derivation assumes the optimum over all $y$, but we only see pairs from some other policy. The loss can be reduced by pushing down $y_l$ and moving mass to responses never seen, so chosen and rejected likelihoods often both fall while the margin grows. Quality can degrade in odd ways (verbosity, repetition). Remedies: on-policy or iterative DPO with fresh samples, adding an SFT term on $y_w$ (as in some variants), conservative $\beta$.
2. **Deterministic preferences overfit.** If $y_w$ always wins, the optimum pushes the margin to infinity regardless of $\beta$; the KL regulariser is effectively ignored. IPO fixes this with a bounded target.
3. **Length exploitation.** Summed log-probs and length-biased labels reward longer responses; SimPO-style length normalisation or length-controlled pairs help.

</details>

**Follow-ups:**

- Why is $\pi_{\text{ref}}$ needed at all? Expected: it anchors the implicit reward and the KL; reference-free variants replace it with length normalisation and margins.
- How would you use DPO to align a query-rewriting model with click logs? Expected: pairs from rewrites with better downstream engagement; beware exposure bias.

**Red flags:**

- Claims DPO and PPO are mathematically equivalent in practice.
- Cannot explain the cancellation of $Z(x)$.

#### Q18.8 — PPO in RLHF
`Level: Senior` · `Type: Concept` · `Time: ~12 min`

**Ask:** Walk me through one PPO iteration in RLHF: what runs, what each model does, how the KL penalty is applied and why. What makes it fragile?

**Listen for:**

- Rollout generation, reward scoring, reference log-probs, value estimates, GAE, clipped updates for several epochs.
- Per-token KL shaping versus a KL term in the loss.
- Four models and memory or throughput implications.
- Fragility: reward hacking, value-function errors, hyperparameter sensitivity, generation throughput.
- Practical tricks: reward normalisation, adaptive KL, whitening advantages.

<details markdown="1">
<summary>Model answer</summary>

One iteration:

1. **Rollout.** Sample prompts; generate responses with the current policy $\pi_\theta$ (the slow part, often 50% to 80% of wall time, which is why high-throughput inference engines are bolted into RL frameworks).
2. **Score.** Reward model gives scalar $R$ per response. Reference model computes $\log \pi_{\text{ref}}(y_t \mid \cdot)$ per token; the policy's old log-probs are recorded.
3. **Shape rewards.** Per-token reward $r_t = -\beta \left(\log \pi_\theta^{\text{old}}(y_t) - \log \pi_{\text{ref}}(y_t)\right)$, plus $R$ at the last token. This is a sample estimate of the sequence KL penalty distributed over tokens.
4. **Advantages.** Value network $V_\psi$ predicts returns per token; GAE computes $\hat{A}_t = \sum_l (\gamma\lambda)^l \delta_{t+l}$ with $\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$, usually $\gamma = 1$, $\lambda \approx 0.95$; whiten advantages per batch.
5. **Update.** Several epochs of minibatch steps on the clipped objective $\min(\rho_t \hat{A}_t, \mathrm{clip}(\rho_t, 1 \pm \epsilon) \hat{A}_t)$ with $\rho_t = \pi_\theta / \pi_\theta^{\text{old}}$, plus value loss.

Why the KL: the reward model is accurate only near the distribution it was trained on. Without a leash the policy finds adversarial regions (reward hacking) and drifts in language quality. The KL keeps it near the SFT model; adaptive controllers adjust $\beta$ to hit a target KL.

Fragility: four large models (policy, value, reward, reference), often each 7B to 70B, competing for memory; generation throughput dominates cost; the value network is hard to train for long sparse-reward sequences and its errors inject noise into advantages; many hyperparameters interact (KL target, clip range, LR, batch size, epochs, reward normalisation); and reward hacking can look like success on RM score while human evals decline. Ablations in the literature show implementation details (advantage whitening, reward clipping, value init from RM) matter as much as the algorithm.

</details>

**Follow-ups:**

- Why does GRPO drop the value network and what does it cost? Expected: group baseline replaces the critic; needs multiple samples per prompt.
- KL in reward versus KL in loss: any difference? Expected: in-reward KL enters advantages and is discounted; in-loss KL is a direct gradient term; GRPO uses the latter.

**Red flags:**

- Thinks the reward model is updated during PPO.
- No idea why the reference model exists.

#### Q18.9 — Choose a parallelism layout
`Level: Senior` · `Type: Design` · `Time: ~15 min`

**Ask:** You have 256 H100s (32 nodes of 8, NVLink within node, 400 Gb/s per GPU across nodes) to continue-pretrain a 70B dense model at 8K context. Choose a parallelism layout and justify it with memory and communication arguments. What is the pipeline bubble?

**Listen for:**

- TP within node (8), not across.
- PP or FSDP across nodes; reasoning about which.
- Memory per GPU computed.
- Bubble formula with chosen micro-batches.
- Activation checkpointing and SP; global batch in tokens.

<details markdown="1">
<summary>Model answer</summary>

Memory: 70B at 16 bytes per param is 1.12 TB; activations at 8K context per sequence are about $34 \cdot 8192 \cdot 8192 \cdot 80 \approx 183$ GB without recomputation.

Option A, **TP 8 x PP 4 x DP 8 with ZeRO-1**:

- TP 8 inside each node: each GPU holds 1/8 of every layer it owns; the two all-reduces per layer per pass stay on NVLink (about 900 GB/s).
- PP 4 across nodes: 20 layers per stage. Model state per GPU: $70\text{B} / 32$ params $\approx 2.19$B params. Weights plus grads bf16: $4 \times 2.19 = 8.8$ GB; optimizer states sharded over DP 8: $12 \times 2.19 / 8 = 3.3$ GB. About 12 GB.
- Activations: with SP, activations per GPU per micro-batch for 20 layers are about $34 sh \cdot 20 / 8 = 5.7$ GB per micro-batch; 1F1B keeps up to $p = 4$ micro-batches in flight at the first stage: about 23 GB. Selective recomputation (recompute attention internals only) helps further. Fits comfortably in 80 GB.
- DP 8 across the remaining dimension: gradient all-reduce (or reduce-scatter with ZeRO-1) over inter-node links, overlapped with backward.
- Global batch: say 512 sequences of 8K, 4M tokens. Per DP replica 64 sequences; micro-batch 1, so $m = 64$ micro-batches per step.
- Bubble: $(p - 1)/(m + p - 1) = 3 / 67 \approx 4.5\%$. Good.

Option B, **TP 8 x FSDP 32** (no PP): simpler (no pipeline schedule, no stage balancing). Per-layer all-gather of $0.86\text{B}/8$ params $\approx 215$ MB per GPU per layer in forward and backward across nodes. At 50 GB/s per GPU that is about 4 ms per gather versus per-layer compute of roughly $6 \times 0.86 \times 10^9 \times 8192 \times \text{(micro-batch)} / 8$ FLOPs per GPU, about 5.3 TFLOP for micro-batch 1, around 13 ms at 400 TFLOP/s; overlappable. Also viable and operationally simpler; many teams now prefer it at this scale.

I would pick B if the framework's FSDP plus TP is mature, A if we need the last few percent of MFU or longer contexts. Either way: activation checkpointing on, SP on, bf16 with fp32 master and norms, checkpoint every 30 to 60 minutes to a parallel filesystem, and an automated restart path, because at 256 GPUs you will see hardware failures weekly.

</details>

**Follow-ups:**

- Why not TP 16 across two nodes? Expected: per-layer all-reduces over inter-node links would dominate.
- How does context parallelism enter at 128K? Expected: shard the sequence for attention via ring attention; activations scale with sequence.

**Red flags:**

- TP across nodes.
- Ignores activations or bubble.

#### Q18.10 — Debugging a loss spike
`Level: Senior` · `Type: Debugging` · `Time: ~12 min`

**Ask:** Three weeks into a pretraining run, loss spikes from 2.1 to 4.5 and slowly recovers to 2.3; two days later it spikes again and diverges. Walk me through diagnosis and what you change. Where do z-loss, $\mu$P and the LR schedule enter?

**Listen for:**

- Immediate operations: rewind, skip data, lower LR.
- Diagnostics: per-layer gradient norms, attention logit max, output logit norm, Adam update ratios, data at the spike.
- Root-cause hypotheses tied to mechanisms.
- Fixes: QK-norm, z-loss, $\beta_2$, epsilon, clipping, warmup, embedding scaling.
- WSD for flexibility, $\mu$P for hyperparameter transfer next time.

<details markdown="1">
<summary>Model answer</summary>

Immediate: stop, rewind to the last good checkpoint well before the first spike (say 200 to 500 steps), skip the data window around the spike, optionally lower peak LR by 10% to 30%, resume. This alone resolves a large fraction of spikes and buys time.

Diagnose with the telemetry you should already log per layer: gradient norm, update-to-weight ratio, max attention logit, output logit norm and log-partition, activation RMS, Adam second-moment statistics for embeddings.

Hypotheses and signatures:

1. **Attention logit growth.** Max QK logit trending up for days before the spike in some layers; attention entropy collapsing. Fix: QK-norm (requires restart or careful insertion), or lower LR on QK projections.
2. **Output logit drift.** Log-partition $\log Z$ drifting far from 0; softmax in bf16 losing precision. Fix: z-loss $10^{-4} \log^2 Z$, fp32 logits.
3. **Adam epsilon and rare parameters.** Embedding rows for rare tokens have tiny second moments; when they get a gradient, $m / (\sqrt{v} + \epsilon)$ is huge. Signature: spike coincides with batches containing rare tokens; update ratios explode in embedding layers. Fix: $\beta_2 = 0.95$, larger $\epsilon$, update clipping, embedding normalisation.
4. **Bad data.** A batch of extremely repetitive or binary-like content. Signature: per-sample losses at the spike dominated by few documents. Fix: filter, skip.
5. **LR too high for the current phase.** If spikes grow more frequent as training proceeds at peak LR, the stable phase is too aggressive.

Changes for the continuation: QK-norm if feasible, z-loss, clipping at 1.0, $\beta_2 = 0.95$, and possibly a WSD schedule so we can enter decay early from a good checkpoint if instability recurs, rather than being locked into a cosine horizon.

Next run: adopt $\mu$P (or empirically fitted LR scaling) so the peak LR is tuned on small proxies and transferred, instead of guessed at the target scale; run short "stress" proxies at higher LR to find the instability boundary.

</details>

**Follow-ups:**

- Why does a slow recovery after a spike still matter? Expected: lost compute and possibly damaged representations; the model may never fully return to the trajectory.
- How do you distinguish a data spike from an optimisation spike? Expected: replay the same batch from an earlier checkpoint; per-example loss attribution.

**Red flags:**

- "Just lower the learning rate" with no diagnostics.
- No checkpoint and rewind strategy.

#### Q18.11 — Beyond DPO: IPO, KTO, ORPO, SimPO
`Level: Senior` · `Type: Concept` · `Time: ~10 min`

**Ask:** Our product generates thumbs-up and thumbs-down feedback on LLM-generated product summaries, not pairwise preferences. Which preference-optimisation method fits, and how do IPO, KTO, ORPO and SimPO differ from DPO?

**Listen for:**

- KTO handles unpaired binary feedback.
- IPO's bounded objective addresses DPO overfitting.
- ORPO removes the reference model and merges SFT.
- SimPO: length-normalised, reference-free, margin.
- Feedback bias: selection effects in who rates and what is shown.

<details markdown="1">
<summary>Model answer</summary>

- **DPO** needs pairs $(y_w, y_l)$ for the same prompt and a reference model.
- **IPO** keeps pairs but replaces $-\log \sigma(h)$ with $(h - \frac{1}{2\tau})^2$ where $h$ is the reference-normalised log-ratio margin. The squared loss stops pushing once the margin reaches the target, so deterministic preferences do not drive margins to infinity.
- **KTO** works with unpaired labels: each example is $(x, y, \text{desirable or not})$. It maximises a prospect-theory-style utility of the implied reward $\beta \log \frac{\pi_\theta(y)}{\pi_{\text{ref}}(y)}$ relative to a reference point (an estimate of the KL between policy and reference), with separate weights for desirable and undesirable examples to handle imbalance and loss aversion.
- **ORPO** adds to the SFT loss a term $-\log \sigma\!\left(\log \frac{\mathrm{odds}_\theta(y_w)}{\mathrm{odds}_\theta(y_l)}\right)$ where $\mathrm{odds}(y) = \frac{P(y)}{1 - P(y)}$; no reference model and one stage.
- **SimPO** uses the average per-token log-probability as the implicit reward (length normalised), with a target margin $\gamma$, and no reference model: cheaper, and directly combats length exploitation.

For thumbs feedback, KTO is the natural fit, or you can construct pairs by matching up- and down-rated responses for the same or similar prompts and use DPO. Before either: debias the feedback. Ratings come from a self-selected minority, skew negative for visible errors and positive for confident tone, and are conditional on what was shown (exposure). Weight by rater propensity, remove raters with degenerate patterns, and validate the learned direction against a small, controlled human evaluation before shipping. Also keep a holdout of traffic without the new model to measure true engagement effect.

</details>

**Follow-ups:**

- Can you combine KTO with a learned reward model? Expected: yes, label on-policy samples with an RM threshold; becomes online.
- What happens if 95% of feedback is positive? Expected: imbalance weights in KTO; otherwise the model learns little from rare negatives.

**Red flags:**

- Treats all variants as interchangeable "DPO with tweaks" without knowing the data each needs.

#### Q18.12 — Design a pretraining data pipeline
`Level: Senior` · `Type: Design` · `Time: ~15 min`

**Ask:** Design the data pipeline for a 3T-token pretraining mix for a model that will specialise in commerce: web, product catalogue, reviews, code, multilingual. Cover dedup, quality, mixture and how you validate choices.

**Listen for:**

- Ordered stages with concrete methods and parameters.
- MinHash LSH with the S-curve reasoning.
- Quality classifiers and their biases.
- Mixture via small-scale ablations; annealing phase.
- Decontamination, PII, licences; provenance tracking.

<details markdown="1">
<summary>Model answer</summary>

**Sources and supply.** Estimate available unique tokens per source after filtering: high-quality English web is plentiful (FineWeb-scale corpora are 10T+ tokens before quality filtering), our catalogue and reviews maybe 50B to 200B tokens, code from permissively licensed repositories, multilingual web per target locale. Token supply sets the maximum epochs per source.

**Pipeline.**

1. Extraction with a main-content extractor; keep structure for catalogue (attributes as key-value text).
2. Language ID with per-language thresholds; script-aware.
3. Heuristic filters (length, symbol ratios, repetition, boilerplate), tuned per language since thresholds for English misfire on CJK.
4. PII scrubbing (emails, phones, addresses), especially in reviews and support logs; licence and consent tags carried as metadata.
5. Dedup: exact (hash of normalised text), then MinHash on word 5-gram shingles with 112 hashes as 14 bands of 8 rows (threshold about 0.72). Catalogue needs special care: millions of near-identical variant listings (colour, size) are legitimately similar; dedup aggressively there or you overtrain on templates. Consider dedup within snapshot plus a global cap on cluster size rather than full global dedup.
6. Quality: a fastText or small transformer classifier trained to separate curated positives (high-quality reference text, or LLM-annotated quality scores on a sample) from random web; keep the top 10% to 30% depending on supply. Separate classifiers for code and catalogue. Audit what the classifier removes: they often penalise dialects, informal registers and non-Western content.
7. Decontamination against all eval sets, including our internal ones, via 13-gram overlap.

**Mixture.** Start from a reasonable prior (for example 60% web, 15% code, 10% catalogue and reviews, 10% multilingual, 5% math and books). Run small proxy models (1B at 20B to 50B tokens) with perturbed mixtures, measure on a broad eval suite plus commerce tasks, fit a regression from mixture to metrics, and pick the frontier point. Cap catalogue at about 4 epochs. Reserve the highest-quality domain and general data for an annealing phase in the last 5% to 10% of tokens as LR decays.

**Validation.** Every filter decision is an ablation at proxy scale with a fixed budget and a fixed eval suite. Track provenance per document (source, filters passed, version) so a post-hoc removal request or contamination finding can be acted on. Version datasets like code.

</details>

**Follow-ups:**

- How do you handle reviews with spam and fake content? Expected: platform trust signals as features in the filter.
- How do you detect that dedup hurt quality? Expected: proxy ablations with and without; examine what clusters were removed.

**Red flags:**

- "Use Common Crawl and filter toxicity" as the whole answer.
- No validation plan for filter choices.

#### Q18.13 — DPO made answers longer and worse
`Level: Senior` · `Type: Debugging` · `Time: ~12 min`

**Ask:** After a DPO run on your preference data, reward accuracy on the held-out pairs is 78%, the LLM-judge win rate went up 6 points, but users complain that answers got long and sometimes fabricated. Logs show the log-probability of the *chosen* responses fell during training. Diagnose and fix.

**Listen for:**

- DPO optimises a margin; both chosen and rejected log-probs can fall while the margin grows.
- Probability mass displaced from both responses goes somewhere, often to out-of-distribution outputs.
- Length bias in the preference data and in the LLM judge.
- Concrete fixes: length-controlled evaluation, SFT/NLL term, length normalisation, beta tuning, on-policy data.

<details markdown="1">
<summary>Model answer</summary>

**What the loss actually rewards.** DPO minimises

$$
-\log \sigma\left(\beta\left[\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)} - \log\frac{\pi_\theta(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}\right]\right).
$$

Only the difference matters. The easiest way to grow the margin is often to push $\pi_\theta(y_l)$ down hard and let $\pi_\theta(y_w)$ drift down a little. Both chosen and rejected likelihoods falling is a well-documented pattern (sometimes called likelihood displacement). Because the chosen and rejected answers often share most tokens, the gradient on shared tokens nearly cancels, and the gradient on differing tokens can push mass away from the whole neighbourhood. That mass lands on sequences neither in the data nor favoured by the reference: unusual continuations, longer answers, confident fabrications.

**Why length.** Two compounding biases. Preference data from human raters and LLM judges favour longer, more thorough-looking answers, so $y_w$ is longer than $y_l$ in, say, 60-65% of pairs; the model learns "longer wins". The sequence log-ratio is also a sum over tokens, so length directly scales the implicit reward. Then the evaluation judge has the same bias, so the 6-point win rate is partly length. That is why online metrics and offline metrics disagree.

**Diagnosis steps.**

1. Plot mean response length and the chosen and rejected log-probs over training steps; check whether the margin growth is mostly from the rejected side.
2. Compute the fraction of pairs where chosen is longer; fit win rate against length difference.
3. Re-run the judge with length control (AlpacaEval-LC style regression, or truncate/pair responses of matched length).
4. Run a factuality eval (closed-book QA with known answers) before and after; fabrication rising is consistent with mass moving off-distribution.

**Fixes, roughly in order of cost.**

- Lower the learning rate and train fewer steps; DPO overfits in one or two epochs.
- Raise $\beta$ to stay closer to the reference.
- Add an NLL term on the chosen response (as in RPO or ORPO-style objectives), which anchors $\pi_\theta(y_w)$ from falling.
- Length-normalise the implicit reward (SimPO) or add an explicit length penalty in the margin (R-DPO).
- Rebalance the data: subsample pairs so length is decorrelated from preference; filter pairs with tiny edit distance between chosen and rejected, which produce the strongest displacement.
- Move to on-policy or iterative DPO: generate pairs from the current policy and label with a reward model, so the model learns about its own outputs rather than another model's.

The lesson: a preference metric that goes up is not evidence of a better model until you control for the biases shared by your training data and your judge.

</details>

**Follow-ups:**

- Why does on-policy preference data reduce displacement?
- How would you set up an eval that would have caught this before shipping?
- When would you prefer a reward model plus RL over DPO for this product?

**Red flags:**

- Assuming falling chosen log-prob means the code has a sign bug, without understanding the margin.
- Trusting a raw LLM-judge win rate.
- "Just add more preference data" with no analysis of its biases.

#### Q18.14 — Learning-rate schedules and hyperparameter transfer
`Level: Senior` · `Type: Trade-off` · `Time: ~10 min`

**Ask:** Your team uses cosine decay for pretraining and tunes the learning rate at the target model size with a handful of expensive runs. Make the case for warmup-stable-decay (WSD) schedules and for muP, and say what each one does not solve.

**Listen for:**

- Cosine requires committing to total steps up front; WSD decouples the run length from the schedule.
- The loss drop during the decay phase, and that the decay can be branched from any stable-phase checkpoint.
- muP: parameterisation under which optimal learning rate and init are approximately width-invariant, so you tune on a small proxy.
- Limits: muP is about width, depth transfer needs extra rules; batch size and data mix still need tuning.

<details markdown="1">
<summary>Model answer</summary>

**The cosine problem.** Cosine decay sets the learning rate at step $t$ as a function of $t/T$. You must fix $T$ in advance. If you later want to train longer (more data arrived, the run is going well), you cannot just continue: the learning rate is already near zero, and rewarming causes a loss bump. Scaling-law sweeps are also expensive, because each data budget needs its own full run.

**WSD.** Warmup for a short period, then hold a constant learning rate for most of training, then decay quickly (often linearly or to zero over the final 10-20% of steps). Observations from MiniCPM (2024) and follow-up work (Hägele et al., 2024): the loss stays relatively flat during the stable phase and then drops sharply in the decay, ending at or slightly below where an equal-length cosine run lands. Operational wins:

- You can branch a decay from any stable-phase checkpoint. One long stable run yields a family of "finished" models at different token counts, which makes data-scaling curves nearly free.
- You can extend training indefinitely while stable.
- The decay phase is a natural place to switch the data mix to high-quality and domain data (annealing), which is now a standard recipe.

What it does not solve: choosing the peak learning rate and the decay length, and stability spikes during the long constant phase, which can be worse because the rate never comes down.

**muP.** In standard parameterisation, the optimal learning rate shifts as you widen the model, so tuning at 100M parameters does not transfer to 10B. Maximal Update Parametrization (Yang et al., Tensor Programs V, 2022) rescales initialisation, per-layer learning rates and output multipliers so that the size of each layer's update stays order-one as width grows. For Adam, roughly: hidden matrices get learning rate scaled as $1/\text{width}$, the output logits get a $1/\text{width}$ multiplier, and embeddings are treated differently from hidden layers. Under muP the optimal learning rate and init scale found on a narrow proxy model are approximately optimal for the wide one. Tuning cost drops from several runs at target scale to a sweep of dozens of cheap runs.

What muP does not solve:

- Depth. Extensions such as depth-muP scale residual branches by $1/\sqrt{L}$, but transfer across depth is less reliable.
- Batch size, warmup, weight decay and data mix are not covered by the theory.
- It must be implemented exactly; one missed multiplier (commonly on the attention logits, which use $1/d$ rather than $1/\sqrt{d}$) silently breaks transfer. Always check with a coordinate check: activation scales should be flat across widths after a few steps.

**Recommendation.** Use muP (or a verified equivalent) to tune on proxies, and WSD for the main run so you can branch decays and extend. Validate both at an intermediate scale before betting the big run.

</details>

**Follow-ups:**

- How would you pick the decay length for WSD?
- Why does the loss drop so much during decay? (One view: the constant rate keeps the iterate bouncing in a valley; decaying lets it settle toward the floor.)
- How do you transfer the learning rate when batch size changes?

**Red flags:**

- Thinking the learning rate is width-independent in standard parameterisation.
- Not knowing that cosine requires a fixed horizon.
- Treating muP as a guarantee rather than an approximation to verify.

### Staff

#### Q18.15 — GRPO and RL with verifiable rewards
`Level: Staff` · `Type: Math` · `Time: ~15 min`

**Ask:** Explain GRPO: the advantage estimator, why it removes the critic, the KL term, and its known biases. Then propose a verifiable reward for training an LLM that generates structured product-search queries from natural language.

**Listen for:**

- Group-normalised advantage formula and its role as a baseline.
- KL estimator and placement in the loss, not the reward.
- Zero-variance groups, length normalisation bias, difficulty bias via std normalisation.
- A sensible verifiable reward with anti-hacking considerations.
- Compute accounting: $G$ samples per prompt.

<details markdown="1">
<summary>Model answer</summary>

For prompt $x$, sample $G$ responses $y_1, \dots, y_G$ from $\pi_{\theta_{\text{old}}}$ (typical $G$ = 8 to 64). Rewards $r_i$. Advantage for every token of response $i$:

$$
\hat{A}_i = \frac{r_i - \bar{r}}{\sigma_r + \epsilon}
$$

The group mean is a Monte Carlo baseline for $V(x)$, so no value network is needed; that removes one large model, its training instability and the difficulty of per-token value estimation with a sparse terminal reward. The objective per token is PPO's clipped surrogate with $\hat{A}_i$, averaged over tokens and responses, minus $\beta\, \widehat{\mathbb{D}}_{\mathrm{KL}}$ using the per-token estimator $\frac{\pi_{\text{ref}}}{\pi_\theta} - \log \frac{\pi_{\text{ref}}}{\pi_\theta} - 1$, which is non-negative and unbiased for the KL under samples from $\pi_\theta$. Some recent recipes set $\beta = 0$ for verifiable-reward reasoning training.

Known issues:

- **Zero-signal groups.** If all $G$ responses are correct or all wrong, $\hat{A} = 0$. Prompts must be in the band where the model succeeds sometimes; filter or dynamically resample (DAPO), and curriculum prompts by pass rate.
- **Length bias.** Averaging the loss per response (dividing by $\lvert y_i \rvert$) means a long wrong answer receives a smaller per-token penalty than a short wrong answer, encouraging long incorrect outputs. Normalise by a constant or by total tokens in the batch.
- **Difficulty bias.** Dividing by $\sigma_r$ up-weights prompts with low reward variance (nearly all right or all wrong). Dr. GRPO removes the std normalisation.
- **Entropy collapse.** The policy becomes deterministic early; mitigate with higher clip on the upside (clip-higher), temperature, or entropy bonuses.

Verifiable reward for NL-to-structured-query:

- **Validity**: the output parses against the query schema (fields, operators, enum values). Hard gate: invalid gets 0.
- **Execution-based correctness**: execute the structured query against a snapshot index for prompts with gold result sets (from curated labels or high-confidence logs) and reward set overlap (for example F1 of the top-$k$ results versus gold, or recall of the gold item for navigational queries).
- **Anti-hacking terms**: penalise overly broad queries that inflate recall (cap results or use precision-aware F1); penalise filters not grounded in the input (a deterministic check that every value appears in, or maps from, the query); length cap.
- **Held-out human audit** of a sample per checkpoint because the verifier is imperfect.

Compute: each prompt costs $G$ generations plus executions; generation dominates; pipeline async rollouts with a fast inference engine and keep the policy-inference weight sync cheap.

</details>

**Follow-ups:**

- Why might you still want a learned reward alongside the verifier? Expected: style, helpfulness, partial credit where execution cannot judge.
- What does off-policy staleness of async rollouts do? Expected: importance ratios drift; clipping limits damage; keep staleness to one or two steps.

**Red flags:**

- Thinks GRPO needs a reward model by definition.
- Reward based only on output length or format.

#### Q18.16 — Reward hacking, process and outcome rewards
`Level: Staff` · `Type: Debugging` · `Time: ~12 min`

**Ask:** After RLHF, your assistant's reward-model score is up 30% and human preference win rate is flat. Diagnose it. When would you invest in process rewards instead of outcome rewards?

**Listen for:**

- Over-optimisation curve: proxy reward up, gold down or flat, as KL grows.
- Concrete hack hypotheses: length, sycophancy, formatting, refusal changes.
- Diagnostics: KL trajectory, length distribution, RM-versus-human disagreement analysis.
- Mitigations: early stopping by KL, ensembles, RM refresh on policy samples, length control.
- PRM versus ORM trade-off with cost and hackability.

<details markdown="1">
<summary>Model answer</summary>

This is the textbook Goodhart signature. Gao et al. showed that as KL from the initial policy grows, proxy RM score rises monotonically while gold reward rises, peaks, and falls; larger RMs and more RM data push the peak out but do not remove it.

Diagnosis:

1. Plot RM score and a human or strong-judge win rate against KL from the SFT model across checkpoints. Find the checkpoint where gold peaked.
2. Compare distributions before and after: response length, use of lists and headings, hedging phrases, agreement with user premises, refusal rate. Length is the most common culprit: RM training labels were length-biased, and the policy learned to be long.
3. Sample cases where RM strongly prefers the new policy but humans do not; cluster them. Usually a few patterns explain most of it.

Mitigations: select an earlier checkpoint (cheap and effective); increase $\beta$ or cap KL; length-controlled RM training (balance pairs by length, or regress out length); RM ensembles with uncertainty penalties (optimise mean minus k standard deviations); periodically relabel fresh policy samples and retrain the RM (iterated RLHF); add explicit penalties for detected hacks; use verifiable signals where available.

Process versus outcome. Outcome rewards are cheap and robust when the final answer is checkable, but they credit lucky reasoning and give sparse signal on long chains. Process rewards give dense credit assignment and select better solutions in best-of-N, as Lightman et al. showed with step-level human labels. Costs: step labels are expensive; automated MC-rollout labels are noisy; and a PRM used as an RL reward becomes a new attack surface (the policy learns to write steps that look good). I would invest in PRMs for (a) reranking or best-of-N at inference, where the policy is not optimising against them, and (b) domains where the final answer is not checkable but intermediate steps are (for example verifying each extracted attribute against the source text). For RL training on checkable tasks, outcome rewards with strong verifiers are usually the better first bet.

</details>

**Follow-ups:**

- How is this analogous to optimising a ranker for a proxy engagement metric? Expected: clickbait is reward hacking; guardrail metrics and long-term value. See [Evaluation, metrics and the online-offline gap](./21_evaluation_metrics_and_the_online_offline_gap.md).
- What would make you stop RLHF and fix data instead? Expected: if most hacks trace to RM label biases.

**Red flags:**

- Celebrates the RM score.
- Proposes only "train longer".

#### Q18.17 — Train an embedding model from an LLM
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** Design the training recipe to turn an open 7B decoder LLM into a multilingual product-search embedding model, and how you would ship something affordable from it.

**Listen for:**

- Pooling and attention choice for decoders; instruction formatting.
- Data stages: weak pairs, labelled pairs, synthetic pairs, hard negatives with false-negative filtering.
- Loss details: InfoNCE, temperature, batch size and GradCache, LoRA versus full.
- Evaluation on in-domain and MTEB-style suites, slices by locale and query type.
- Distillation into a small encoder for serving; index refresh plan.

<details markdown="1">
<summary>Model answer</summary>

**Architecture.** Decoder with last-token pooling on an appended EOS, or LLM2Vec-style bidirectional conversion (enable bidirectional attention, a short masked next-token prediction phase, then contrastive). I would try both on a pilot; last-token pooling with contrastive fine-tuning is simpler and strong. Query side gets an instruction prefix ("Instruct: retrieve products matching this shopping query. Query: ..."); documents get none so the index is task-agnostic. L2-normalise; add Matryoshka loss at 64, 128, 256, 512, 1024, 4096 dims.

**Data.**

1. Weak pairs (hundreds of millions): query-to-clicked-product from logs across locales, title-to-description, review-title-to-product, question-to-answer in Q&A sections. Dedup, cap per query and per product to avoid head dominance.
2. Labelled pairs: human relevance judgments; LLM-judge labels calibrated against human labels for scale.
3. Synthetic: prompt a strong LLM to write diverse queries (including tail, attribute-heavy, multilingual, misspelled) for sampled products, and filter by round-trip consistency (the product must be retrieved in top-$k$ by a baseline or judged relevant).
4. Hard negatives: mine top-ranked non-clicked products from the current retriever; filter false negatives with a cross-encoder teacher score threshold, since catalogues are full of duplicates and near-equivalents.

**Training.** InfoNCE with in-batch plus hard negatives, temperature about 0.02 to 0.05 (or learned). Batch size matters for in-batch negatives: use GradCache to reach effective batches of 16K+ on limited memory. Stage 1 on weak pairs (a few thousand steps), stage 2 on labelled plus synthetic plus hard negatives. LoRA rank 16 to 64 on all linear layers works well and preserves the backbone (E5-Mistral used LoRA); full fine-tuning if compute allows and ablations favour it. Optionally distil from a cross-encoder teacher with a KL loss over candidate lists.

**Evaluation.** In-domain recall@k and NDCG on held-out queries sliced by locale, head/torso/tail, identifier-like queries, attribute-constrained queries; MTEB-style general retrieval to catch collapse; latency and index size.

**Making it affordable.** The 7B embedder becomes the teacher: (a) embed the catalogue offline with it if the document-side cost is acceptable (weekly re-embedding cost from Chapter 17's arithmetic, about 1,000+ H100-hours for $10^9$ docs); (b) train a 100M to 300M multilingual encoder student whose *query* tower maps into the teacher's document space (asymmetric distillation: MSE or cosine to teacher query embeddings plus contrastive loss against teacher document embeddings), so the online path is cheap while the index benefits from the large model. If the asymmetric approach underperforms, distil both towers into the small model. Ship behind an A/B with recall and conversion guardrails.

</details>

**Follow-ups:**

- How do you keep the student and the teacher-built index compatible across model updates? Expected: version the space; retrain student on each teacher update; dual-index transitions.
- Why can synthetic queries hurt? Expected: style mismatch with real queries, too-easy positives; mix with logs and filter.

**Red flags:**

- Mean pooling over a causal model without comment.
- No false-negative filtering on a catalogue with duplicates.

#### Q18.18 — Evaluation you can trust
`Level: Staff` · `Type: Design` · `Time: ~12 min`

**Ask:** Your team reports a new fine-tuned relevance-judging LLM beats the old one by 6 points on a public benchmark and agrees better with an LLM-as-judge. Leadership wants to replace human labelling. What do you check before believing it?

**Listen for:**

- Contamination checks for public benchmarks, including paraphrase.
- Judge biases and self-preference; same-family judge problem.
- Agreement with fresh human labels on in-distribution data, with $\kappa$ and confidence intervals.
- Downstream validity: does training rankers on its labels move online metrics?
- Ongoing monitoring and human audit sampling.

<details markdown="1">
<summary>Model answer</summary>

1. **Contamination.** Was the benchmark or its source data in pretraining, continued pretraining, SFT or synthetic data (teacher models may have memorised it)? Check n-gram overlap against all training corpora we control, run membership-inference style probes (Min-K% probability), and evaluate on a freshly authored or time-split variant. A 6-point gain that halves on a fresh set is contamination or overfitting to benchmark style.
2. **Judge validity.** If the LLM judge is from the same family or was used to generate training labels, agreement is circular. Self-preference and verbosity bias inflate scores. Swap positions, use a different-family judge, and above all compare to humans.
3. **Human agreement on our distribution.** Sample 2,000 to 5,000 fresh query-document pairs stratified by locale, query class and difficulty; collect multiple human labels; compute model-human Cohen's $\kappa$ and human-human $\kappa$. If model-human approaches human-human with tight confidence intervals in every important slice, it is a credible replacement for the bulk of labelling. Check calibration of graded labels, not just binary agreement.
4. **Downstream validity.** Train the production ranker on LLM labels versus human labels (matched volume and cost) and compare offline NDCG on a human-labelled test set, then A/B online. Label quality that does not move ranking quality is not worth defending.
5. **Failure analysis.** Where does it disagree? Systematic errors (brand bias, misreading attribute constraints, locale gaps) are worse than random noise because rankers learn them.

Recommendation shape: replace most routine labelling with the LLM, keep a continuous human audit stream (for example 5% of volume) for drift detection and recalibration, keep humans for new locales and policy-sensitive categories, and gate every judge-model update on the same audit.

</details>

**Follow-ups:**

- How do you detect drift in an LLM judge over months? Expected: fixed anchor sets re-labelled periodically; agreement trend.
- What about Goodhart: rankers optimised to the judge? Expected: the judge becomes the target; keep human-labelled evaluation separate from training labels.

**Red flags:**

- Trusts benchmark gains.
- Uses the judge to evaluate a model trained on that judge's labels.

#### Q18.19 — Continued pretraining for a domain
`Level: Staff` · `Type: Design` · `Time: ~12 min`

**Ask:** We have 40B tokens of commerce text (catalogue, reviews, queries, support transcripts). Should we continue-pretrain an open 8B model before SFT, and how exactly? What do you measure to decide it worked?

**Listen for:**

- Cost estimate and expected benefit pattern.
- LR re-warming and re-decay; replay ratio; epochs.
- Tokenizer extension decision with fertility data.
- Formatting of structured data; query logs privacy.
- Evaluation: domain perplexity, downstream task deltas after identical SFT, general regression suite.

<details markdown="1">
<summary>Model answer</summary>

Cost: $6 \times 8 \times 10^9 \times 4 \times 10^{10} \approx 1.9 \times 10^{21}$ FLOPs per epoch: about 1,300 H100-hours at 40% MFU. Cheap relative to the value if it helps.

Expected benefit: better handling of domain vocabulary (brands, attribute names, units), entity knowledge (product lines, compatibility), and the style of queries and listings. Gururangan et al. showed consistent gains from domain-adaptive pretraining for classification tasks; for strong modern bases the gain is smaller but real on tail entities and non-English commerce text.

Recipe:

- Data: dedup heavily (catalogue variants), quality-filter reviews (spam), serialise catalogue records as readable text with attribute names, include query logs only after privacy review and aggregation (frequency thresholds, PII removal).
- Replay: mix 10% to 25% general high-quality data (web, code, math) to limit forgetting.
- Schedule: re-warm LR to about 1e-5 to 3e-5 for an 8B model (well below original peak), hold, then decay; 1 to 2 epochs of domain data (40B to 80B tokens). If the base was released mid-WSD (pre-decay), continuing from it is ideal; most are released fully decayed, so re-warming is needed and causes a transient loss increase.
- Tokenizer: measure fertility on our text per locale. If it is within 10% to 20% of general text, do not touch it. If a locale is badly served, extending the vocabulary with a few thousand tokens initialised as means of their constituent subword embeddings can pay, but it creates a new tokenizer contract for every downstream system.

Decide it worked by:

1. Domain held-out perplexity (necessary, not sufficient).
2. Run the *same* SFT recipe on the base and on the continued model, and compare on downstream tasks: query rewriting quality, attribute extraction F1, relevance-judging agreement, embedding quality after identical contrastive training.
3. General regression suite (reasoning, instruction following, multilingual) to bound forgetting.
4. Cost-benefit: if downstream gains are within noise for head locales but meaningful for tail locales, the decision may be per-locale.

</details>

**Follow-ups:**

- Why does loss go up right after re-warming? Expected: the model leaves the sharp minimum reached by the final decay; it recovers.
- Would you rather spend those 1,300 GPU-hours on SFT data? Expected: depends on ablations; often better synthetic SFT data wins for narrow tasks.

**Red flags:**

- No replay; no general regression eval.
- Re-warms to the original pretraining peak LR.

#### Q18.20 — Distil a 70B teacher into a 3B serving model
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** A 70B model fine-tuned for query rewriting and relevance explanations beats production by a clear margin, but your latency budget allows a 3B model at most. Design the distillation: data, objective, and how you know the student is good enough.

**Listen for:**

- Sequence-level distillation (train on teacher outputs) versus token-level logit distillation (match the distribution).
- Forward KL is mode-covering; reverse KL is mode-seeking; and why that matters for a small student.
- Exposure bias: off-policy distillation trains on teacher prefixes the student will not produce; on-policy distillation fixes it.
- Tokeniser compatibility for logit matching; storage cost of top-k logits.
- Evaluation sliced by query type, plus online metrics, not just average loss.

<details markdown="1">
<summary>Model answer</summary>

**Data.** Distillation quality is mostly about the prompt distribution. Sample real production queries, stratified so head, torso and tail and every locale are present, with extra weight on the slices where the teacher's gain over production is largest. A few million prompts is a reasonable start. Deduplicate and remove PII. Hold out a slice-balanced eval set that never enters training.

**Objective, stage 1: sequence-level KD.** Generate teacher outputs (greedy or low temperature, possibly best-of-n filtered by a verifier or reward model) and SFT the student on them (Kim and Rush, 2016). Simple, tokeniser-agnostic, and gets most of the gain. Its weakness: the student only sees the teacher's single answer, not how confident the teacher was about alternatives.

**Stage 2: token-level KD.** If teacher and student share a tokeniser (pick the student from the same family for this reason), match distributions:

$$
\mathcal{L} = \sum_t \mathrm{KL}\left(p_T(\cdot \mid y_{<t}, x)\,\|\,p_S(\cdot \mid y_{<t}, x)\right).
$$

Storing full 128K-vocabulary logits is impossible at scale, so store the teacher's top-k (k around 20-50) with renormalisation, or run the teacher online. Forward KL (teacher first, as above) forces the student to cover all modes of the teacher; with a 20x capacity gap, the student spreads probability thinly and generates blends that the teacher would never output. Reverse KL, $\mathrm{KL}(p_S\|p_T)$, is mode-seeking: the student picks the teacher's dominant modes and stays sharp. For generation tasks, reverse KL or a mixture (generalised JSD) usually gives better samples (MiniLLM, Gu et al., 2023).

**Stage 3: on-policy distillation.** Both stages above train on teacher-written prefixes. At inference the student conditions on its own prefixes, and its errors compound (exposure bias). On-policy distillation (GKD, Agarwal et al., 2024) samples continuations from the student and asks the teacher for token-level distributions on those sequences. It is more expensive (teacher forward per student sample) but fixes the mismatch and is now standard for small model releases. Mix on-policy and offline data to keep cost bounded.

**Is it good enough?** Define the bar before training: e.g. student must retain at least 90% of the teacher's offline gain over production overall and no slice may regress against production.

- Offline: task metrics per slice (rewrite recall at the retrieval stage, relevance agreement with human labels), not just KL.
- Calibration: if the student's scores feed a ranker, check calibration and score distribution shift; a ranker trained on production features may react badly.
- Latency and cost under real load, including tail latency.
- Online A/B against production, with the teacher in a shadow arm if affordable, to measure the "distillation gap" directly.

**Things that go wrong.** The student copies teacher hallucinations faithfully; filter teacher outputs with a verifier. The student over-fits to the teacher's style on head queries and loses tail coverage; reweight. And the teacher gets updated next quarter; build the pipeline so redistillation is a scheduled job, not a project.

</details>

**Follow-ups:**

- Teacher and student have different tokenisers. What are your options?
- How do you decide between distillation and simply fine-tuning the 3B on human labels?
- Would you prune or quantise the 70B instead? When does that win?

**Red flags:**

- Only average loss as the success metric.
- No awareness of exposure bias or forward versus reverse KL.
- Assuming full-vocabulary logits can be stored for millions of sequences.

#### Q18.21 — An MoE run where a few experts do all the work
`Level: Staff` · `Type: Debugging` · `Time: ~15 min`

**Ask:** You are training a 64-expert, top-2 mixture-of-experts model. After 20K steps, dashboards show 6 experts receive over half the tokens, 20 receive almost none, throughput dropped 30%, and loss is worse than the dense baseline at equal active compute. Explain the mechanics and fix it.

**Listen for:**

- Router collapse is a rich-get-richer feedback loop.
- The standard auxiliary load-balancing loss, its form, and its cost to quality when too strong.
- Capacity factor and token dropping explain the throughput and quality hit.
- Router z-loss for logit stability; auxiliary-loss-free balancing via per-expert bias (DeepSeek-V3).
- Expert-parallel all-to-all makes imbalance a systems problem, not just a modelling one.

<details markdown="1">
<summary>Model answer</summary>

**Mechanics of collapse.** The router is a linear layer producing logits over experts; each token goes to the top-2. An expert that gets more tokens early gets more gradient, becomes better, gets higher router scores, and gets even more tokens. Unused experts get no gradient and never catch up. Nothing in the language-modelling loss alone prevents this.

**Why throughput fell.** With expert parallelism, experts live on different GPUs and tokens are routed with all-to-all communication. Each expert has a capacity of $\text{CF} \times \frac{k \cdot \text{tokens}}{E}$. Overloaded experts either drop the excess tokens (they pass through the residual only, which hurts quality) or, in dropless implementations, force the GPUs hosting hot experts to do far more work while the rest idle. Either way the step time is set by the slowest GPU.

**Why loss is worse than dense.** You are paying for 64 experts but effectively training 6, with dropped tokens on top. The model has the capacity of a much smaller network.

**Fixes.**

1. *Auxiliary balance loss* (Switch Transformer style):

$$
\mathcal{L}_{\text{bal}} = \alpha \, E \sum_{i=1}^{E} f_i \, P_i,
$$

where $f_i$ is the fraction of tokens dispatched to expert $i$ and $P_i$ is the mean router probability for expert $i$. It is minimised by uniform routing. Typical $\alpha$ is around $10^{-2}$. Too large and the router ignores content, hurting quality; too small and collapse returns. Check it is computed per micro-batch over enough tokens, and per layer.

2. *Router z-loss* (ST-MoE): penalise $\left(\log\sum_j e^{z_j}\right)^2$ to keep router logits small. Large logits make routing brittle and are a common source of bf16 instability and loss spikes.

3. *Auxiliary-loss-free balancing* (DeepSeek-V3, 2024): add a per-expert bias $b_i$ to the scores used only for top-k selection, not for the gating weights. After each step, decrease $b_i$ for overloaded experts and increase it for underloaded ones by a small step. This balances load without a gradient term fighting the LM objective. A very small sequence-level auxiliary loss is kept as a safety net.

4. *Initialisation and warm-up*: small router init, possibly jitter or noise on logits early, and sometimes upcycling from a dense checkpoint so experts start as copies and diverge.

5. *Fine-grained and shared experts*: many smaller experts plus one or two always-on shared experts (DeepSeekMoE) reduce redundancy and give common knowledge a home, which makes specialisation easier.

6. *Systems*: compute the router in fp32; monitor per-expert load, dropped-token rate and per-GPU step time every step; set capacity factor 1.25-2 during training if dropping is used.

**Recovery for this run.** If collapse is severe, restart from an earlier checkpoint with balancing enabled rather than hoping the dead experts revive. Reinitialising dead experts as noisy copies of hot ones is a possible rescue, but it is usually cheaper to rewind.

</details>

**Follow-ups:**

- Why compute gating weights without the balancing bias?
- How does load balancing interact with inference batching, where batch composition is not random?
- When would you choose expert-choice routing instead of token-choice?

**Red flags:**

- Thinking imbalance only affects speed, not quality.
- Turning the balance coefficient up until loads are perfectly uniform with no regard for loss.
- Unaware of the all-to-all communication pattern.

### Principal

#### Q18.22 — Synthetic data and self-distillation strategy
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Over the next two years, our teams want to replace most human-labelled training data (relevance labels, query rewrites, embedding pairs, ad-quality labels) with LLM-generated synthetic data and self-distillation loops. Set the strategy: where is it safe, where is it dangerous, and what governance do you put in place?

**Listen for:**

- Distinguishes task types: verifiable, teacher-stronger-than-student, and self-referential loops.
- Model collapse mechanism and the accumulate-not-replace mitigation.
- Correlated errors and bias amplification; diversity loss.
- Legal and licence constraints on teacher outputs.
- Governance: provenance tagging, human anchor sets, budgets for fresh human data, audit cadence, kill criteria.

<details markdown="1">
<summary>Model answer</summary>

**Where it is safe and high-leverage.**

- *Teacher much stronger than student, with verification.* Distilling a 70B relevance judge into a cross-encoder, or a cross-encoder into a bi-encoder. The student cannot exceed the teacher, but serving cost drops 10x to 100x. Value is clear and errors are bounded by the teacher, which we audit against humans.
- *Verifiable outputs.* Structured query generation checked by execution; attribute extraction checked against source text; code checked by tests. Rejection sampling plus verification yields clean data.
- *Coverage expansion.* Synthetic queries for long-tail products and new locales where logs are thin, filtered by round-trip retrieval.

**Where it is dangerous.**

- *Self-referential loops.* A model generating its own training data across generations without fresh signal loses distribution tails first (model collapse), homogenises style, and amplifies its own systematic errors. Accumulating real data alongside synthetic rather than replacing largely prevents collapse in the studies to date; the operational rule is never to let the share of fresh human or behavioural signal go to zero.
- *Correlated errors.* When the same LLM family labels data, trains the ranker, and judges the evaluation, errors are invisible because every instrument shares them. Brand bias or a locale blind spot becomes a company-wide blind spot.
- *Ads and policy-sensitive labels.* Ad-quality and policy labels carry regulatory and advertiser-trust risk; synthetic labels need the strictest human audit.
- *Licence.* Some model licences restrict using outputs to train competing models; legal review of every teacher.

**Governance.**

1. *Provenance on every example*: source (human, behavioural, synthetic), generator model and version, prompt template, filters applied. Training pipelines report the synthetic share per dataset.
2. *Human anchor sets*: stable, privately authored, never used for training, re-labelled periodically; every synthetic-data-trained model is evaluated on them, and evaluation is never performed by the same model family that generated the training data.
3. *Fresh-signal budget*: a protected annual budget for human labels (for example 10% to 20% of current spend) concentrated on hard, new and high-risk slices, plus behavioural signals from online experiments.
4. *Diversity monitoring*: embedding-space coverage and n-gram diversity of synthetic sets versus real; alarms on shrinkage across generations.
5. *Kill criteria*: if a synthetic-data model regresses on anchor sets or in online guardrails in any protected slice, revert to the last human-grounded data version.

**Roadmap.** Year 1: distillation and verifiable synthetic data everywhere it is clearly safe, measured by cost per quality point. Year 2: extend to judgement tasks with calibrated LLM judges and the audit regime above. Expect human labelling spend to fall by more than half, with human effort shifting from bulk labelling to rubric design, adjudication and anchor-set curation.

</details>

**Follow-ups:**

- How do you detect early signs of collapse in a production loop? Expected: tail-slice metrics, diversity metrics, drift in label distributions.
- Who owns the anchor sets? Expected: a central evaluation function independent of modelling teams.

**Red flags:**

- "Synthetic data is free labels" with no verification or audit.
- Same model generates, trains and evaluates.

#### Q18.23 — The post-training platform bet
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Five teams across search, recommendations and ads each run their own fine-tuning, preference-tuning and embedding-training stacks on different open models. Costs are rising, results are irreproducible, and one team's DPO'd query rewriter caused a three-week revenue incident nobody could root-cause. Propose what the organisation should build, buy or stop, and how you would land it.

**Listen for:**

- Diagnosis of the incident class: unversioned data, eval gaps, no rollback provenance.
- A platform scope that centralises the right things (data provenance, eval, base model lifecycle, training recipes) and leaves task modelling to teams.
- Build versus buy reasoning for training infrastructure, RL frameworks, labelling.
- Adoption strategy: paved road, migration incentives, not mandates alone.
- Success metrics and staged milestones.

<details markdown="1">
<summary>Model answer</summary>

**Diagnosis.** The incident is a symptom of three missing controls: (1) no lineage from a deployed model back to its base, data versions, preference pairs and hyperparameters, so nobody could diff the bad model against the good one; (2) offline evaluation that measured the rewriter's own quality (judge win rate) rather than its downstream effect on retrieval and revenue; (3) no staged rollout with guardrails specific to query rewriting (for example rewrite rate, zero-result rate, revenue per query by query class). Five stacks multiply these gaps.

**What to centralise (build, as a thin platform).**

- *Base model lifecycle*: a curated set of approved open bases per size class, with licence review, tokenizer contracts, security review, and a cadence for upgrading. Teams do not each pick bases.
- *Data and lineage*: versioned datasets (SFT, preference, contrastive pairs) with provenance tags; every trained artefact records base, data versions, code commit and config; one-command reproduction.
- *Evaluation service*: shared contamination-checked anchor sets per task family, calibrated LLM judges with human audit, and mandatory downstream-impact evaluation (a rewriter is evaluated by the retrieval and ranking metrics it moves).
- *Recipes*: maintained, tested recipes for SFT, LoRA, DPO/KTO, GRPO with verifiers, contrastive embedding training and distillation, on one training stack with standard parallelism configs.
- *Serving integration*: multi-adapter serving over shared bases so teams' LoRA adapters run on common infrastructure.

**What to buy or adopt.** Training and RL frameworks: adopt mature open-source stacks rather than building; the value is in integration and recipes, not reinventing FSDP or rollout engines. Labelling: buy workforce and tooling; own rubrics and anchor sets. Possibly managed fine-tuning for low-volume experiments.

**What to stop.** Team-specific bases without justification; preference tuning without downstream evaluation; launches without lineage.

**Landing it.** A mandate alone fails. Offer a paved road that is faster than the status quo: first migrate the team that had the incident (motivated) and one high-volume team; show reproducibility and cost reduction (shared bases and multi-adapter serving typically cut GPU spend substantially); then make lineage and the evaluation gate a launch requirement after the paved road exists. Staff it with a small core team (platform, evaluation science, recipes) and embedded liaisons.

**Milestones and metrics.** Quarter 1: lineage and evaluation gate for all new launches. Quarter 2: shared bases and recipes, two teams migrated. Quarter 3 to 4: all teams, multi-adapter serving. Metrics: time from idea to A/B, reproducibility rate, GPU spend per launched improvement, incidents with unknown root cause (target zero).

</details>

**Follow-ups:**

- One team insists their task needs a different base. How do you decide? Expected: evidence through the same eval gate; exceptions are allowed but carry their own maintenance cost.
- How do you prevent the platform from becoming a bottleneck? Expected: self-serve, recipes as code, SLAs, contribution model.

**Red flags:**

- "Build our own RL framework."
- Centralises modelling decisions that belong to product teams.

#### Q18.24 — Pretrain, adapt open weights, or rent an API
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Your company runs search, recommendations and ads. Leadership asks whether to pretrain an in-house foundation model, fine-tune open-weight models, or rely on frontier APIs. Give a three-year recommendation with the reasoning, the decision criteria, and what would make you change your mind.

**Listen for:**

- Separates use cases by latency, volume, data sensitivity and differentiation rather than one answer for the whole company.
- Cost per token at real volume, not list price on a pilot.
- Where proprietary data creates advantage: post-training and domain adaptation, rarely pretraining from scratch.
- Dependency risk: deprecations, silent model changes, price changes, licence terms.
- Organisational capability as part of the cost: what talent and infra each option needs.

<details markdown="1">
<summary>Model answer</summary>

**Segment the workloads first.** One answer for everything is the mistake. Three rough classes:

1. *High-volume, latency-critical inference in the serving path*: query understanding, relevance scoring, ad-text features. Billions of calls a day, tens of milliseconds. Needs small, owned, distilled models on your own hardware.
2. *Offline, high-value, moderate-volume*: relevance labelling, catalogue enrichment, synthetic training data, policy review. Quality matters most; latency does not.
3. *Low-volume, frontier-capability tasks*: internal coding assistants, analytics agents, exploratory product prototypes.

**Economics.** Do the arithmetic at volume. If query understanding runs on 2B queries a day at 300 tokens each, that is 600B tokens a day. At even a cheap API price of a few tenths of a unit per million tokens, the annual bill is in the tens of millions, plus network latency that likely breaks the budget. A distilled 1-3B model on owned GPUs serves that for a fraction of the cost. Conversely, for class 3 the volume is small and the API is cheaper than staffing a training team.

**Where proprietary data is an advantage.** Your moat is click logs, conversion data, catalogue and query distributions. That signal enters most efficiently through post-training: continued pretraining on domain text, SFT and preference tuning on behavioural data, embedding models trained on your pairs, and distillation. Pretraining a general model from scratch spends most of its compute relearning the open web, which open-weight releases already provide at a quality that has trailed the frontier by months, not years, since 2024. Pretraining from scratch is justified only with a unique, very large data modality (e.g. trillions of tokens of interaction sequences, which might warrant a foundation model for recommendations rather than a language model), or regulatory constraints on provenance.

**Recommendation.**

- Year 1: APIs for class 3 and for bootstrapping class 2 (teacher models, labelling). Adopt one or two open-weight families as the base for class 1 and 2; build the fine-tune, distil, evaluate and serve pipeline. Contract terms must allow using API outputs to train internal models; check licences.
- Year 2: move class 2 in-house where volume justifies it; own a domain continued-pretrained mid-size model as the internal teacher. Invest in evaluation as the core asset: if you can measure, you can swap bases cheaply.
- Year 3: re-evaluate a domain foundation model (possibly a behavioural sequence model, not text) only if experiments show scaling gains that open bases cannot match.

**Risk management.** Abstract providers behind an internal gateway with logging, so switching costs stay low. Pin model versions and run regression evals on every provider change. Keep at least two viable base-model families.

**What would change my mind.** Open-weight quality falling far behind the frontier for our tasks (licence tightening, or a capability jump only available via API); API price collapse below our own serving cost at volume; or evidence that our behavioural data gives a step change when used in pretraining. The decision is reviewed annually with numbers, not re-litigated quarterly with opinions.

</details>

**Follow-ups:**

- How large a team does each option need, and what is the hiring risk?
- How do you handle a base-model licence that restricts use above a user threshold?
- Which metrics go in the annual review?

**Red flags:**

- "Always build" or "always buy" without segmentation.
- Ignoring inference cost at volume.
- No plan for vendor model changes or deprecations.

#### Q18.25 — Allocating a fixed GPU budget across the model lifecycle
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** You own a fixed GPU budget for the next two years for an LLM-backed relevance and assistant platform. Teams want it for bigger pretraining runs, RL post-training with verifiable rewards, test-time compute (reasoning models, best-of-n), and distillation. How do you decide the split, and how do you revisit it?

**Listen for:**

- The three scaling axes (pretraining, post-training RL, inference-time compute) have different marginal returns per FLOP and different cost structures (one-off versus per-query).
- Test-time compute is paid on every request; training compute amortises over request volume.
- Use reasoning-heavy models offline as teachers and labellers; distil into cheap serving models.
- A measurement framework: marginal quality gain per GPU-hour on the business metric, measured with small experiments.
- Reserve capacity for evaluation and for unplanned work; avoid one giant bet.

<details markdown="1">
<summary>Model answer</summary>

**Frame it as marginal returns.** Each axis has a curve of quality versus compute, and the goal is to spend until the marginal gains are equal. The curves have different shapes and different cost accounting:

- *Pretraining* is a one-off cost that improves everything downstream, but returns are logarithmic, and open-weight releases often give you a similar base for free. Unless your domain is badly served, this is the axis where an application company should spend least.
- *RL post-training* (GRPO-style with verifiable rewards, or reward-model-based) gave large gains since 2024 on tasks with checkable answers. For relevance and query understanding, "verifiable" means agreement with high-quality labels or downstream engagement; the gains are real but the reward is noisier than maths.
- *Test-time compute* (long reasoning, sampling n candidates with a verifier) improves quality smoothly with spend, but the cost multiplies with traffic. Roughly, if a request costs $c$ FLOPs and you serve $Q$ requests, raising thinking tokens by 10x costs $10cQ$ every day, forever.

A simple break-even: training compute $C_{\text{train}}$ that yields the same quality gain as an extra $\Delta c$ per query is worth it when

$$
C_{\text{train}} < \Delta c \cdot Q \cdot H,
$$

where $H$ is the deployment horizon. At high $Q$ (online ranking), training and distillation win easily. At low $Q$ (internal analytics agents, offline labelling), test-time compute wins because it needs no training project and adapts instantly.

**The pattern that falls out.** Spend test-time compute *offline*: reasoning models with best-of-n and verifiers produce labels, rewrites, explanations and synthetic preference data. Spend training compute to distil that behaviour into small serving models. Spend RL on the tasks where you have a reliable reward and enough traffic to amortise. Spend pretraining compute only on continued pretraining of an open base for domain coverage.

**An initial split (illustrative, to be revised by data).** Roughly 10-15% continued pretraining, 25-30% post-training (SFT, preference, RL), 20-25% offline test-time compute for teachers and data generation, 15-20% distillation and serving-model training, and 15-20% held for evaluation, ablations and unplanned needs. The reserve is not slack: evaluation at scale (judges, replay, red-teaming) is GPU-hungry and the first thing to be starved.

**Governance.** Each team submits experiments with a predicted quality gain on agreed metrics and a GPU-hour cost. Run small pilots, fit the curve, and reallocate quarterly based on measured marginal gain per GPU-hour. Track a portfolio dashboard: gain realised per GPU-hour by axis, utilisation, queue time. Avoid committing more than about a third of the budget to any single multi-month run without staged go/no-go checkpoints.

**What could shift the split.** Cheaper inference hardware or speculative decoding gains make test-time compute relatively cheaper; a strong new open base reduces the pretraining share to near zero; a breakthrough in reward modelling for relevance would justify more RL. The point of the framework is that these shifts change numbers in a model the organisation already trusts, rather than restarting the argument.

</details>

**Follow-ups:**

- How do you measure "quality gain" consistently across such different investments?
- A team claims a reasoning model in the serving path improves relevance by 3%. What do you ask before approving?
- How do you protect the evaluation reserve from being raided?

**Red flags:**

- Treating training and inference compute as interchangeable without amortisation.
- A fixed split with no measurement or revision process.
- Putting a reasoning model in a high-QPS serving path without cost analysis.

## Case study / design exercise

**Prompt.** Build an LLM relevance labeller for product search that replaces 80% of human relevance labelling across 12 locales within two quarters, and use it to improve the production bi-encoder and cross-encoder. Human labellers currently produce 2M graded labels per year (4-point scale) at substantial cost; human-human Cohen's $\kappa$ is 0.62. You may use open-weight models up to 70B; budget 128 H100s for training for the project and 64 for labelling inference.

**Constraints and numbers.** Each label needs about 600 prompt tokens (query, product title, attributes, description snippet, rubric) and about 50 output tokens with a short rationale. Target throughput: 50M labels per year for training data, plus the 2M currently done by humans. Existing human-labelled history: 5M labels.

**Expected phases.**

1. Define the label contract: rubric, locales, what "replace 80%" means (which slices stay human).
2. Choose base and adaptation: continued pretraining or not, SFT on human labels, preference tuning on disagreements, distillation.
3. Inference cost and throughput maths.
4. Evaluation design: agreement versus human-human $\kappa$, slices, calibration, downstream ranker experiments.
5. Using labels: training the cross-encoder and bi-encoder, guarding against judge-ranker circularity.
6. Rollout, audit, and drift monitoring.

| Area | Meets bar (Staff) | Exceeds bar (Principal) |
|---|---|---|
| Modelling | SFT on human labels with sensible base and LoRA; handles locales | Adds calibration, rationale distillation, uncertainty-based routing to humans; ablates CPT |
| Cost | Computes throughput and GPU needs | Optimises with distillation to a small labeller and caching; ties cost to label value |
| Evaluation | Agreement versus human-human on held-out sets with slices | Downstream validity via ranker A/B; anchor-set governance and drift detection |
| Risk | Identifies bias and circularity | Designs separation of labeller and evaluator, human audit budget and kill criteria |
| Organisation | Plans labeller workforce transition | Redefines human role toward rubric design and adjudication with metrics |

<details markdown="1">
<summary>Reference solution sketch</summary>

**Label contract.** Keep the 4-point rubric; require rationale before the grade (improves accuracy and auditability). Humans retain: new locales until validated, policy-sensitive categories, and a 5% random audit stream. "80%" is measured in label volume.

**Model.** Start from a strong multilingual open 70B instruct model as the teacher-labeller. Zero-shot baseline first with careful prompting and few-shot exemplars per locale; measure $\kappa$ against held-out human labels. Then SFT with LoRA (rank 32, all linear layers) on 4M of the 5M historical human labels (1M held out, stratified), formatted as rubric prompt, rationale, grade. Rationales: generate with the base model conditioned on the human grade, filter for consistency. Then DPO on pairs where the SFT model disagreed with adjudicated human consensus (chosen: rationale leading to correct grade). Training cost: 4M examples x 650 tokens = 2.6B tokens per epoch; at $6 \times 70 \times 10^9$ FLOPs per token (LoRA backward still traverses the frozen base, roughly $4N$ to $6N$), about $10^{21}$ FLOPs per epoch, roughly 700 H100-hours: a few days on 128 GPUs.

**Calibration and routing.** Read grade probabilities from the logits of the grade tokens; calibrate with temperature scaling per locale; route low-confidence items (for example max probability below 0.6) to humans. This is how you safely reach 80%: the machine takes the confident majority.

**Throughput.** 52M labels/year x 650 tokens = 34B tokens/year, about 1,080 tokens/s on average. A 70B model in fp8 on 8 H100s with batching sustains several thousand tokens/s of mixed prefill and decode for this short-output workload, so one or two nodes cover average load; 64 GPUs give ample headroom for backfills. Cheaper still: distil the 70B labeller into an 8B labeller on 20M teacher labels, keep 70B for low-confidence items and audits.

**Evaluation.** Model-human $\kappa$ on held-out labels per locale, query class and category, with bootstrap confidence intervals; success if it matches or exceeds the human-human 0.62 in every protected slice. Calibration curves. Then downstream: train the cross-encoder on (a) human labels only, (b) human plus 50M LLM labels; evaluate on a human-labelled test set never seen by the labeller; A/B online. Distil the improved cross-encoder into the bi-encoder with hard negatives.

**Circularity guard.** The evaluation set is human-labelled and independent; the labeller is never used to judge rankers trained on its own labels in launch decisions; periodic anchor-set re-labelling for drift.

**Rollout.** Locale by locale; shadow period where both humans and model label the same items; cut over when slice-level $\kappa$ and downstream results pass. Human labellers shift to adjudication, rubric refinement, anchor-set curation and new locales.

</details>

## Rapid-fire round

1. Bytes per parameter for weights, grads and Adam states in mixed precision?
2. ZeRO stage that shards parameters?
3. Pipeline bubble with 8 stages and 56 micro-batches?
4. LoRA trainable parameters for a $4096 \times 4096$ matrix at rank 8?
5. Why is $B$ initialised to zero in LoRA?
6. What does $Z(x)$ do in the DPO derivation?
7. What feedback format does KTO accept?
8. Coefficient commonly used for z-loss?
9. What does WSD stand for and its main advantage?
10. What is GRPO's baseline?
11. One cheap detector of benchmark contamination?
12. Two biases of LLM-as-judge?
13. Typical replay fraction in continued pretraining?
14. What does NF4 stand for?
15. Why compute softmax and norms in fp32 under bf16 training?

<details markdown="1">
<summary>Answers</summary>

1. 16: 2 (bf16 weights) + 2 (bf16 grads) + 4 (fp32 master) + 8 (two fp32 Adam moments).
2. Stage 3 (equivalent to FSDP full sharding).
3. $7 / 63 \approx 11\%$.
4. $8 \times (4096 + 4096) = 65{,}536$.
5. So the model starts exactly at the pretrained weights while gradients still flow to $B$.
6. It is the per-prompt partition function of the optimal policy; it cancels in reward differences, which is why no reward model is needed.
7. Unpaired binary desirable or undesirable labels.
8. About $10^{-4}$ times the squared log-partition.
9. Warmup-stable-decay; no need to fix total training length in advance, and checkpoints from the stable phase can be decayed or continued.
10. The mean reward of the group of samples for the same prompt, with std normalisation.
11. 13-gram overlap between benchmark items and training data, or a Min-K% probability membership test.
12. Position bias, verbosity bias, self-preference.
13. About 5% to 25% general data.
14. 4-bit NormalFloat.
15. bf16 has only 8 bits of mantissa; large reductions lose precision and exponentials amplify error.

</details>

## Preparation notes for candidates

- Derive on paper until fluent: 16 bytes per parameter and ZeRO stages, pipeline bubble, LoRA parameter counts, Bradley-Terry, the DPO derivation including $Z(x)$ cancellation, GRPO's advantage. These are the warm-ups; interviewers escalate to cost and failure modes immediately.
- Run small experiments: LoRA-tune a 1B to 8B model on a narrow task, then DPO it on synthetic pairs, and watch chosen and rejected log-probs both fall. Train a small embedding model contrastively from a decoder with last-token pooling versus mean pooling. Personal evidence beats recited papers.
- Know your numbers: memory per GPU for your last training job, MFU, tokens per second, cost.
- Common traps: treating offline benchmark gains as real without contamination checks; using an LLM judge from the same family as the trained model; ignoring forgetting in continued pretraining; claiming DPO "is RLHF without RL" without understanding the offline caveat.
- For Principal loops, prepare one story about data or evaluation governance you changed and its measurable effect.
- Related chapters: [Transformers and LLM internals](./17_transformers_and_llm_internals.md) for architecture and FLOP maths, [Bi-encoders and contrastive learning](./06_bi_encoders_and_contrastive_learning.md) for the contrastive objective, [Cross-encoders, late interaction and distillation](./08_cross_encoders_late_interaction_and_distillation.md) for distillation into serving models.

## Further reading

- Lee et al., 2022, *Deduplicating Training Data Makes Language Models Better* — exact and near-dedup effects.
- Penedo et al., 2024, *The FineWeb Datasets* — open web pipeline with quality classifiers and dedup ablations.
- Li et al., 2024, *DataComp-LM* — controlled benchmark for data curation choices.
- Xie et al., 2023, *DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining* — learned mixture weights.
- Rajbhandari et al., 2020, *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models* — sharded data parallelism.
- Shoeybi et al., 2019, *Megatron-LM*; Korthikanti et al., 2022, *Reducing Activation Recomputation in Large Transformer Models* — tensor and sequence parallelism, activation maths.
- Yang et al., 2022, *Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer* — $\mu$P.
- Hu et al., 2021, *LoRA: Low-Rank Adaptation of Large Language Models*; Dettmers et al., 2023, *QLoRA* — PEFT foundations.
- Ouyang et al., 2022, *Training Language Models to Follow Instructions with Human Feedback* — the RLHF reference pipeline.
- Rafailov et al., 2023, *Direct Preference Optimization* — the derivation every candidate should own.
- Azar et al., 2023, *A General Theoretical Paradigm to Understand Learning from Human Preferences* — IPO.
- Ethayarajh et al., 2024, *KTO: Model Alignment as Prospect Theoretic Optimization* — unpaired feedback.
- Shao et al., 2024, *DeepSeekMath* — GRPO.
- DeepSeek-AI, 2025, *DeepSeek-R1* — large-scale RL with verifiable rewards.
- Gao et al., 2023, *Scaling Laws for Reward Model Overoptimization* — quantified Goodhart.
- Lightman et al., 2023, *Let's Verify Step by Step* — process reward models.
- Shumailov et al., 2024, *AI Models Collapse When Trained on Recursively Generated Data* — the synthetic-data risk.
- Zheng et al., 2023, *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena* — judge biases.
- Wang et al., 2024, *Improving Text Embeddings with Large Language Models* — synthetic-data decoder embedders.
- Gururangan et al., 2020, *Don't Stop Pretraining* — domain-adaptive pretraining.
