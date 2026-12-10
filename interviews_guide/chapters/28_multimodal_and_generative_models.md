---
title: "28 - Multimodal and Generative Models"
tags: [interviews, multimodal, clip, siglip, vision-language, diffusion, vae, generative-models, recommendation, ads]
---

# 28. Multimodal and generative models

[Contents](../README.md) | [Previous: Self-supervised and representation learning](./27_self_supervised_and_representation_learning.md) | [Next: LLM agents, tool use and reasoning](./29_llm_agents_tool_use_and_reasoning.md)

> *A picture is worth a thousand words only if your ranker was never shown the thousand words.*

## Why this matters at Staff and Principal level

Every catalogue is multimodal. Products have photos, listings have videos, ads have creatives, songs have audio, and users increasingly search with a camera instead of a keyboard. For a decade, ranking systems mostly ignored pixels because ids and behavioural features were cheaper and stronger. Two shifts broke that equilibrium: contrastive image-text pretraining (CLIP and its descendants) produced general-purpose visual embeddings that transfer without labels, and vision-language models made it possible to read an image the way a merchandiser would, extracting attributes, writing descriptions and flagging policy violations at catalogue scale. At the same time, diffusion models made it cheap to generate images, so ads and marketplace teams now have to decide whether, when and how to generate creatives for millions of advertisers.

At Staff level the bar is mechanistic: write the CLIP and SigLIP losses and say why one needs an all-gather and the other does not; derive the ELBO; explain why predicting noise in DDPM is denoising score matching; reason about fusion choices and their serving cost; and diagnose why a shiny image embedding added to a CTR model produced no lift. At Principal level the questions are about economics and bets: what it costs to embed a billion images and refresh them, whether to build a single foundation item embedding for search, recommendations and ads, how to run a generative-creative programme without a brand-safety or copyright incident, and where multimodal signals genuinely move business metrics rather than offline AUC.

Where senior candidates plateau: they treat multimodal as "concatenate a CLIP vector" and are surprised when it does nothing for warm items with rich behavioural history. They know diffusion produces pretty pictures but cannot write the training objective. They quote FID without knowing what it measures or why it is biased. They do not budget for the operational reality: image decoding, storage egress, embedding versioning, and the fact that the content teams' images change more often than anyone expects.

## Level calibration

| Dimension | Senior | Staff | Principal |
|---|---|---|---|
| Representation mechanics | Uses pretrained CLIP embeddings; knows ViT exists | Derives contrastive losses, patch-token counts, fusion costs; explains modality gap | Chooses representation strategy across surfaces; one foundation embedding vs many |
| Generative models | Knows GAN, VAE, diffusion by name | Derives ELBO and DDPM objective; explains CFG and latent diffusion; knows FID's failure modes | Decides where generation belongs in the product and how to govern it |
| Systems and cost | Runs batch embedding jobs | Sizes GPU, storage and refresh for catalogue-scale embedding; frame sampling for video | Multi-year compute and vendor strategy; build vs buy of VLMs and generators |
| Ranking impact | Adds image features, reports AUC | Predicts where multimodal helps (cold start, visual categories) and designs ablations to prove it | Ties multimodal investment to marketplace outcomes and kills it where it does not pay |
| Risk and governance | Aware of moderation | Designs moderation and attribute-extraction pipelines with precision targets | Owns brand safety, IP and provenance policy for generated content, with legal and trust partners |

## Primer: what you must own

This primer covers two connected areas. The first half is about *understanding* images, video and audio: vision encoders, contrastive image-text models such as CLIP and SigLIP, how modalities are fused, and how these models feed search, recommendation and ads systems at catalogue scale. The second half is about *generating* images: VAEs, GANs, diffusion and autoregressive image tokens, how to evaluate them, and how to govern generated ad creatives. Each section starts with the idea in one sentence, builds intuition with a small worked example, and only then introduces formulas, with every symbol defined where it appears.

### 1. Vision encoders: CNNs and ViTs

**The idea in one sentence.** A vision encoder turns pixels into vectors; CNNs do it with small sliding filters that bake in assumptions about images, while Vision Transformers cut the image into patches and treat them like words in a sentence.

**Building intuition.** Picture a product photo. A **CNN** (convolutional neural network) slides the same small filter, say $3 \times 3$ pixels, across the whole image. Because the same weights are reused everywhere (**weight sharing**), an edge detector that works in the top-left corner also works in the bottom-right. This gives two hard-coded **inductive biases**, meaning built-in assumptions the model does not have to learn: **locality** (nearby pixels matter most) and **translation equivariance** (if the object moves, the features move with it). ResNet-50 costs about 4 GMACs (billion multiply-accumulates) at 224 pixels and has 25M parameters. Those biases make CNNs data-efficient: they train well on ImageNet-1k.

A **Vision Transformer** or ViT (Dosovitskiy et al., 2021) takes a different route. It cuts the image into non-overlapping $P \times P$ patches, linearly projects each flattened patch to dimension $d$, adds position embeddings and a class token, and runs a standard transformer encoder. For an $H \times W$ image the sequence length is

$$
N = \frac{H W}{P^2}.
$$

Here $H$ and $W$ are the image height and width in pixels, $P$ is the patch side length, and $N$ is the number of patch tokens.

**Worked example.** ViT-B/16 at 224 pixels: $224 / 16 = 14$, so there are $14 \times 14 = 196$ patches plus a class token. ViT-L/14 at 224 pixels: $224 / 14 = 16$, giving 256 patches. At 336 pixels: $336 / 14 = 24$, giving 576 patches. Now double ViT-B/16's input to 448 pixels: $28 \times 28 = 784$ patches, four times as many.

The patch embedding is exactly a convolution with kernel size and stride $P$. Compute scales as roughly $2 \cdot \text{params} \cdot N$ FLOPs for the dense layers plus $O(N^2 d)$ for attention. So doubling resolution quadruples $N$, which quadruples the dense cost and multiplies the attention cost by 16: more than quadruple overall. This is why VLMs (vision-language models) that need fine detail, such as reading text on packaging or small logos, use tiling or dynamic resolution rather than simply raising input size.

The diagram below shows the ViT pipeline.

```mermaid
flowchart LR
    A[Image H by W] --> B[Cut into P by P patches]
    B --> C[Linear projection to dimension d]
    C --> D[Add position embeddings and class token]
    D --> E[Transformer encoder]
    E --> F[Class token or pooled patches as embedding]
```

**CNN or ViT?** ViTs have weak inductive bias: they underperform CNNs on small data and overtake them with large-scale pretraining (JFT, LAION, web image-text pairs) or strong self-supervision (MAE, DINO; see [Self-supervised and representation learning](./27_self_supervised_and_representation_learning.md)). Modern CNNs such as ConvNeXt close much of the gap at equal compute. The honest statement is that at scale the architecture matters less than data and objective. ViTs won anyway because they share infrastructure with language transformers, accept variable token counts, and plug directly into LLMs as a token sequence.

**Production notes.**

- **Preprocessing is part of the model.** Resize interpolation, crop policy and normalisation constants must match training. A centre-crop on a tall product image can cut off the product; a different JPEG decoder can shift embeddings measurably. Version the preprocessing with the weights.
- **Throughput is often decode-bound.** A ViT-L/14 forward pass on a modern GPU processes several hundred images per second; decoding and resizing full-size JPEGs on CPU can be the bottleneck. GPU decoding (nvJPEG and equivalents) or pre-resized thumbnails matter more than model tricks.

### 2. Contrastive image-text pretraining: CLIP

**The idea in one sentence.** CLIP trains an image encoder and a text encoder together so that a photo and its own caption land close in a shared vector space, and mismatched pairs land far apart.

**Building intuition.** Imagine a batch of three web photos with captions: a dog, a red dress, a coffee mug. Put the three image vectors as rows and the three caption vectors as columns, and you get a $3 \times 3$ grid of similarities. The diagonal holds the true pairs. CLIP's job is a matching game: for each image, pick its caption out of the row (and for each caption, pick its image out of the column). Every other caption in the batch acts as a free negative example.

CLIP (Radford et al., 2021) trains an image encoder $f$ and text encoder $g$ on about 400M web image-caption pairs. For a batch of $B$ pairs with L2-normalised embeddings $u_i = f(x_i)$, $v_j = g(t_j)$ and a learned inverse temperature $s$, the logits are $z_{ij} = s \, u_i^\top v_j$ and the loss is the symmetric InfoNCE:

$$
\mathcal{L}_{\text{CLIP}} = -\frac{1}{2B} \sum_{i=1}^{B} \left[ \log \frac{e^{z_{ii}}}{\sum_{j} e^{z_{ij}}} + \log \frac{e^{z_{ii}}}{\sum_{j} e^{z_{ji}}} \right].
$$

Here $x_i$ is the $i$-th image and $t_j$ the $j$-th caption, $u_i$ and $v_j$ are their unit-length embeddings, $u_i^\top v_j$ is their cosine similarity, and $s$ scales cosines into logits. The first log term is a softmax over each row (image-to-text), the second over each column (text-to-image), and the loss averages both directions.

**Worked example.** Take image 1 with cosines $(0.30, 0.10, 0.05)$ to the three captions, and $s = 10$. The logits are $(3, 1, 0.5)$. Then $e^3 = 20.09$, $e^1 = 2.72$, $e^{0.5} = 1.65$, summing to $24.46$. The probability of the correct caption is $20.09 / 24.46 = 0.82$, so this row contributes $-\log 0.82 \approx 0.20$. A larger $s$ makes the softmax sharper, which is why the temperature matters so much.

The original used batch size 32,768, initial temperature 0.07 (logit scale $1/0.07 \approx 14.3$), and clipped the logit scale at 100.

**Zero-shot classification.** CLIP can classify without training on labels. Turn class names into prompts ("a photo of a {label}"), embed them with the text tower, and pick the class with highest cosine to the image. ViT-L/14 at 336 pixels reached about 76% zero-shot ImageNet top-1 without seeing an ImageNet label.

The diagram below shows the training setup.

```mermaid
flowchart LR
    A[Batch of B images] --> B[Image encoder f]
    C[Batch of B captions] --> D[Text encoder g]
    B --> E[Normalise to unit length]
    D --> F[Normalise to unit length]
    E --> G[B by B similarity matrix times s]
    F --> G
    G --> H[Softmax over rows and columns]
    H --> I[Symmetric InfoNCE loss]
```

**Why this matters for retrieval teams.** CLIP is a bi-encoder, so everything in [Bi-encoders and contrastive learning](./06_bi_encoders_and_contrastive_learning.md) applies: in-batch negatives, false negatives (two captions of "a white t-shirt" in one batch), temperature, and the need for large batches.

**The scaling cost.** The softmax denominator couples all $B$ items, so in data-parallel training each device must all-gather the embeddings from every other device to compute its rows of the $B \times B$ matrix. Memory for the logits is $O(B^2)$ overall. At $B = 32{,}768$ that is about $1.07 \times 10^9$ logits, roughly 4.3 GB in fp32, before gradients.

### 3. SigLIP: the sigmoid loss

**The idea in one sentence.** SigLIP replaces CLIP's "pick the right caption out of the batch" softmax with an independent yes/no question for every image-caption pair.

**Building intuition.** In CLIP, each row of the similarity grid is one multiple-choice question, so every answer depends on every other entry in the row. SigLIP turns the grid into $B^2$ separate true/false questions: "do this image and this caption belong together?" The diagonal answers are "yes", everything else "no". Because each question stands alone, you can grade the grid one block at a time.

SigLIP (Zhai et al., 2023) writes this as:

$$
\mathcal{L}_{\text{SigLIP}} = -\frac{1}{B} \sum_{i=1}^{B} \sum_{j=1}^{B} \log \sigma\big( y_{ij} ( t \, u_i^\top v_j + b ) \big),
$$

Here $\sigma$ is the logistic sigmoid, $y_{ij} = +1$ if $i = j$ and $-1$ otherwise, $t$ is a learnable temperature (initialised at 10) and $b$ is a learnable bias (initialised at $-10$).

**Why the bias matters: a worked example.** With $B$ pairs there are $B$ positives and $B^2 - B$ negatives. Take $B = 1{,}000$ and a fresh model where every cosine is about 0. Without the bias, every logit is 0 and every pair costs $\log 2 \approx 0.693$. Negatives then contribute $999{,}000 \times 0.693 \approx 692{,}000$ of the loss while positives contribute only about 693: the first steps are dominated by pushing negatives away. With $b = -10$, a negative pair has loss $-\log \sigma(10) \approx 4.5 \times 10^{-5}$, nearly zero, while a positive pair has loss $-\log \sigma(-10) \approx 10$. The learning signal now starts on the positives, which is where it should be.

**Why it scales.**

1. **No global normalisation.** Each pair's loss depends only on its own logit, so the loss decomposes over blocks of the similarity matrix. Devices can hold their image embeddings, pass text-embedding chunks around a ring, accumulate the loss block by block, and never materialise the full $B \times B$ matrix or do a full all-gather. Memory per device becomes $O(b^2)$ for local batch $b$ rather than $O(bB)$.
2. **Better at small batches.** Softmax needs many negatives to estimate the partition function (the normalising denominator); the sigmoid loss is a well-defined objective at any batch size. Reported results show SigLIP beats softmax CLIP at batch sizes below about 16k, with both saturating around 32k; very large batches (hundreds of thousands to a million) gave no further gain.
3. **Robust to noisy and duplicate pairs.** A false negative in softmax steals probability mass from the positive; in sigmoid it is a single wrong binary label.

The diagram below shows the chunked computation that makes SigLIP cheap to distribute.

```mermaid
flowchart LR
    A[Device 1: local images and text chunk] --> B[Compute local block loss]
    B --> C[Pass text chunk to next device]
    C --> D[Compute next block loss]
    D --> E[Repeat around the ring]
    E --> F[Sum block losses, no full B by B matrix]
```

| | CLIP softmax | SigLIP sigmoid |
|---|---|---|
| Per-pair loss depends on | Whole row and column | Only its own logit |
| Cross-device communication | Full all-gather | Ring of chunks |
| Memory per device | $O(bB)$ | $O(b^2)$ |
| Small batches, below about 16k | Weaker | Better |
| Large clean batches | Similar | Similar |

**The debated part.** At very large batch and with clean data, the two losses perform similarly. SigLIP's advantage is mostly engineering efficiency and small-batch quality, not a fundamentally better representation.

### 4. Multimodal retrieval patterns

**The idea in one sentence.** Every multimodal search product is a bi-encoder with a query tower and an index tower, but what goes into each tower and how it is trained differs sharply by task.

**Building intuition.** A shopper types "white linen shirt" and expects photos of shirts: text goes in, image embeddings come out. Another shopper photographs a lamp in a friend's living room and wants to buy that exact lamp: an image goes in, but the answer must be one specific product, not "something lamp-like". These look similar but need different training data and different preprocessing.

| Task | Query side | Index side | Typical model |
|---|---|---|---|
| Text-to-image search | Text tower | Image tower embeddings | CLIP or SigLIP, fine-tuned on click logs |
| Image-to-product (visual search) | Image tower plus object detection crop | Product image embeddings, often multiple per product | Image-image metric learning on same-product pairs |
| Video retrieval | Text tower | Frame or clip embeddings pooled per video, plus ASR transcript | CLIP over sampled frames plus text from speech |
| Audio | Text or audio | Audio embeddings | CLAP-style contrastive audio-text, or audio fingerprinting for exact match |

The diagram below shows the visual-search flow for the lamp example.

```mermaid
flowchart LR
    A[User photo of living room] --> B[Object detector]
    B --> C[Boxes: sofa, lamp, rug]
    C -->|user picks or most salient| D[Crop the lamp]
    D --> E[Image encoder trained on same-product pairs]
    E --> F[ANN search over product image embeddings]
    F --> G[Exact or near-exact products]
```

**Production rules of thumb.**

- **Image-to-product is not text-to-image.** Street photos versus studio shots is a domain gap; a generic CLIP embedding captures "red dress" well but not "this exact red dress". Train with same-product positives (multiple images of a listing, user photos in reviews) and hard negatives from the same category.
- **Detect, then embed.** A user photo of a living room contains a sofa, a lamp and a rug. Run a detector, let the user pick or default to the most salient box, then embed the crop.
- **Video is a pooling problem.** Mean-pooling frame embeddings is a strong baseline; attention pooling or a small temporal transformer helps for action-centric content. ASR (automatic speech recognition) transcripts and on-screen text (OCR) often carry more retrieval signal than pixels for talking-head and tutorial videos.
- **Audio** splits into exact-match fingerprinting (spectral peak hashing, robust to noise, near-zero false positives) and semantic similarity (contrastive audio-text models, or embeddings from audio tagging models). Music recommendation uses both, plus collaborative signals that dominate for warm tracks.

### 5. Fusion strategies and VLM bridges

**The idea in one sentence.** How early two modalities are allowed to interact decides both what the model can understand and what it costs to serve.

**Building intuition.** Think of a hiring panel. In *late fusion*, two interviewers write separate reports and someone compares them at the end: cheap, and reports can be written in advance, but nobody can ask "what exactly did you mean by that?". In *cross-attention fusion*, one interviewer reads the other's notes while interviewing. In *early fusion*, both sit in the same room from the first minute. More interaction means richer judgement and higher cost.

The diagram below shows the three options.

```mermaid
flowchart LR
  A[Image] --> E1[Image encoder]
  B[Text] --> E2[Text encoder]
  E1 --> L[Late fusion - dot product or concat]
  E2 --> L
  E1 --> X[Cross-attention fusion]
  E2 --> X
  A --> EF[Early fusion - joint token sequence]
  B --> EF
```

- **Late fusion**: encode each modality independently and combine with a dot product (dual encoder) or concatenation into an MLP. Precomputable, cheap, indexable. Cannot do fine-grained grounding ("the logo on the left sleeve").
- **Cross-attention fusion**: one modality's tokens attend to the other's (ALBEF, BLIP, Flamingo's gated cross-attention layers inserted into a frozen LM). Expressive; requires the pair at inference time, so it is a reranker or a generator, not a retriever.
- **Early fusion**: tokens from both modalities in one sequence from the first layer (VisualBERT-style, or fully token-based models such as Chameleon that tokenise images into discrete codes). Most expressive, most expensive, hardest to train.

**Bridging a vision encoder to an LLM.** Two designs dominate VLMs built on frozen or pretrained LLMs.

- **Q-Former (BLIP-2, Li et al., 2023).** A small transformer with 32 learned query vectors that cross-attend to frozen image-encoder patch features and output 32 tokens, which are projected into the LLM's embedding space. It is trained in two stages: representation learning with image-text contrastive, matching and captioning objectives, then generative alignment to a frozen LLM. Benefit: compresses hundreds of patch tokens into 32, so the LLM context cost is small and both big models stay frozen.
- **Projection (LLaVA, Liu et al., 2023).** Take all patch tokens from a CLIP ViT (576 at 336 pixels), map them with a linear layer (LLaVA-1.5: a two-layer MLP) into the LLM embedding space, and feed them as a prefix. Stage 1 trains only the projector on captions; stage 2 fine-tunes projector and LLM on visual instruction data. Simple and strong, but each image costs 576 LLM tokens, which dominates prefill cost for multi-image inputs.

**Worked example.** A listing has 4 photos. With a Q-Former the LLM sees $4 \times 32 = 128$ image tokens. With LLaVA-style projection it sees $4 \times 576 = 2{,}304$ image tokens, 18 times more prefill before the model reads a single word of the prompt.

The diagram below contrasts the two bridges.

```mermaid
flowchart LR
    subgraph QFormer
        A1[Frozen ViT: hundreds of patch tokens] --> B1[32 learned queries cross-attend]
        B1 --> C1[32 tokens into frozen LLM]
    end
    subgraph Projection
        A2[CLIP ViT: 576 patch tokens] --> B2[Linear or 2-layer MLP]
        B2 --> C2[576 tokens into LLM]
    end
```

**Trade-offs.** The choice is compression versus fidelity: learned-query resamplers (Q-Former, Perceiver resampler) bound tokens per image; projection preserves spatial detail that helps OCR and fine attributes. Many current models use projection with token pooling or dynamic tiling as a middle ground.

### 6. Vision-language models for item understanding

**The idea in one sentence.** The highest-ROI use of VLMs in commerce is usually not end-user chat; it is turning images into structured data that the existing stack already knows how to use.

**Building intuition.** A seller uploads a dress photo with the title "Summer dress". Search cannot filter it by sleeve length, the ranker has no "pattern" feature, and the colour facet is empty. A VLM that reads the photo and writes `{"colour": "navy", "pattern": "floral", "sleeve": "short"}` makes the item findable by every system that already uses those fields, without changing those systems.

- **Attribute extraction.** Colour, pattern, sleeve length, material, style, room type. Framed as constrained generation ("return JSON with keys from this schema; values from this vocabulary") or as classification heads on top of a frozen encoder. Structured outputs feed filters, facets, query understanding and ranker features.
- **Catalogue enrichment.** Filling missing titles and descriptions, normalising seller-provided attributes, detecting mismatches between image and text (the listing says "blue", the image is green), deduplicating near-identical listings.
- **Content moderation.** Prohibited items, adult content, counterfeit indicators, misleading claims in ad creatives. A VLM is typically the second stage after cheap classifiers, with human review for the uncertain band.

**Production pattern: a cascade.** The diagram below shows how work is routed.

```mermaid
flowchart LR
    A[All items] --> B[Embedding plus linear probe classifier]
    B -->|confident| C[Accept label]
    B -->|uncertain, high-value or policy-sensitive| D[VLM]
    D -->|agrees and not policy-critical| C
    D -->|disagreement or policy-critical| E[Human review]
    E --> F[Labels feed back into training]
    F --> B
```

A cheap embedding-plus-linear-probe classifier handles the bulk; items where it is uncertain, high-value or policy-sensitive go to a VLM; disagreements and policy-critical cases go to human review, whose labels feed back into training. For example, if the probe is confident on 90% of 10M items, the VLM sees only 1M, and if it disagrees with the probe on 5% of those, humans review 50,000.

**Precision targets are set per attribute.** A wrong "waterproof" attribute creates returns and legal exposure; a wrong "style: bohemian" mostly does not. So "waterproof" might need 99% precision and abstain often, while "style" can run at a lower bar.

**The dominant failure: hallucination.** VLMs confidently fill attributes not visible in the image, such as fabric composition from a photo. Mitigations:

- Schema constraints with an explicit "not determinable" value, so the model has a legal way to abstain.
- Grounding checks against seller text.
- Calibration measured on a labelled audit set, never on the model's own self-reported confidence.

### 7. Video understanding for recommendation

**The idea in one sentence.** Video is where multimodal compute bills explode, so the first design decision is which few frames to look at, and when.

**Building intuition.** A 5-minute video at 30 fps has $5 \times 60 \times 30 = 9{,}000$ frames; running a ViT-B/16 on all of them costs roughly 9,000 times one image. Sampling 16 frames instead costs about 560 times less, and for "what is this video about?" those 16 frames usually tell you almost as much. Neighbouring frames are nearly identical, so most of the 9,000 are redundant.

**Frame sampling options.**

- **Uniform sparse sampling** of 8 to 32 frames per video (or one frame every few seconds) captures most of the semantic content for recommendation-grade understanding.
- **Shot-boundary or keyframe sampling** uses cheap pixel-difference or codec I-frame signals to pick representative frames; better coverage for edited content at similar cost.
- **Two-tier processing**: a cheap pass on every upload (thumbnail, a few frames, ASR transcript, title), and a dense pass only for videos that cross a popularity or policy-risk threshold.

The diagram below shows two-tier processing.

```mermaid
flowchart TD
    A[New upload] --> B[Cheap pass: thumbnail, few frames, ASR, title]
    B --> C[Content embedding for cold start]
    C --> D[Popular or policy-risky]
    D -->|yes| E[Dense pass: many frames, temporal model]
    D -->|no| F[Keep cheap features]
    E --> G[Richer features and moderation]
```

**Where the signal really is.**

- For short-form feeds, the first 1 to 3 seconds and the thumbnail drive skip behaviour disproportionately; weighting those frames is a cheap win.
- Audio and ASR often outperform frames for topical classification.
- For warm videos with millions of impressions, collaborative signals dwarf content features. Content embeddings earn their keep in the first hours after upload, which is exactly when the compute must be spent and latency matters.

### 8. Multimodal embeddings in rankers

**The idea in one sentence.** You can plug image or video embeddings into a ranker at three levels of coupling, and the cheapest level usually captures most of the value.

**Building intuition.** A home-décor marketplace adds 50,000 new listings a day. None has clicks yet, so the ranker's item-id embeddings and click counters are empty for them. A pretrained image embedding tells the ranker "this looks like the mid-century lamps users loved last month", which is exactly the missing information. For a bestselling lamp with a million impressions, the id embedding has already memorised all that, and the image adds little.

**Three integration options, in order of cost and benefit.**

1. **Frozen embeddings as features.** Compute once per item with a pretrained encoder, store, feed into the ranker (often after PCA or a learned projection to 32 to 128 dimensions). Cheap, decoupled release cycles. Weakness: the embedding geometry was optimised for web captions, not for your users' preferences.
2. **Frozen encoder with a trainable adapter.** A small MLP on the frozen embedding, trained end-to-end with the ranker. Most of the benefit, little extra cost; embeddings still precomputable.
3. **Fine-tuned or end-to-end encoder.** Backpropagate the ranking loss into the vision tower. Best quality on paper; in practice expensive (image I/O in the training loop), it couples ranker and encoder release cycles, and every encoder update requires re-embedding the catalogue.

The diagram below shows where gradients flow in each option.

```mermaid
flowchart LR
    A[Item image] --> B[Vision encoder]
    B --> C[Stored embedding]
    C --> D[Adapter MLP]
    D --> E[Ranker]
    E --> F[Ranking loss]
    F -->|option 2: train adapter only| D
    F -->|option 3: also train encoder| B
```

In option 1 the adapter is absent or fixed (for example PCA) and only the ranker trains.

**Staleness has two meanings here.**

- **Content staleness**: the seller changes the main image and the embedding is not recomputed.
- **Model staleness**: the ranker was trained on embeddings from encoder version $k$ but serving uses version $k+1$ for new items, so the feature distribution silently shifts. Here $k$ is just the encoder release number. Two versions produce vectors in unrelated coordinate systems, so a ranker trained on one reads the other as noise.

Treat the embedding as a versioned feature with a contract: one version per ranker model, backfill before switch, and monitor the fraction of items with missing or out-of-version embeddings.

**Where multimodal features move ranking metrics.**

| Helps | Does not help much |
|---|---|
| Cold-start items with no behavioural history | Warm head items with dense id embeddings and counters |
| Visually driven categories: fashion, home décor, art, food | Functional categories such as phone chargers, batteries, where specs and price decide |
| Creative-level prediction in ads, where the same advertiser runs many creatives | Any surface where the item id already memorises everything the image says |
| Long-tail queries in search | |

**Measure it on the right slice.** Measure lift on cold and tail slices specifically; global AUC will hide it. If cold items are 3% of impressions and the image feature lifts their AUC by 0.02, global AUC moves by well under 0.001, easily lost in noise.

### 9. The modality gap

**The idea in one sentence.** In CLIP-style models, all image embeddings sit in one region of the sphere and all text embeddings in another, so raw cosines across modalities are systematically lower than cosines within a modality.

**Building intuition.** Imagine two crowds standing on opposite sides of a park: images on the left, captions on the right. Training only teaches each image to stand closer to its own caption than to other captions. It never asks the two crowds to mix. So every image is closer to every other image than to its own caption in absolute terms, even though, row by row, the ranking of captions is correct.

**Worked example (illustrative numbers).** You query a mixed index with the text "red running shoes". A relevant shoe photo scores cosine 0.30. An irrelevant text document about tax law scores 0.45, simply because it lives in the text crowd. Raw cosine ranks the tax document first. After subtracting each modality's mean embedding and renormalising, the relevant photo might score 0.55 and the tax document 0.10, and the order becomes sensible.

**Where it comes from.** The finding is from Liang et al. (2022): in trained CLIP-style models, image embeddings and text embeddings occupy two separate cones on the unit sphere, and the mean image embedding and mean text embedding are far apart. The gap arises from the narrow-cone effect of random initialisation in deep networks (a freshly initialised deep network already maps all inputs into a narrow cone, and each tower gets its own cone), preserved by the contrastive loss at low temperature: the loss is invariant to a shared offset between the two clouds as long as the relative ordering within each row is right.

**Consequences that bite in production.**

- **Mixed-modality indexes.** If you index images and text documents in the same ANN index and query with text, text documents win on raw cosine regardless of relevance. Either keep separate indexes and merge with calibrated scores, or remove the gap (centre each modality by subtracting its mean, then renormalise; or fine-tune with a gap penalty).
- **Thresholds.** Absolute cosine thresholds ("0.3 means relevant") are model- and modality-specific and break across model versions.
- **Fusion by addition.** Averaging an image and a text embedding into one item vector mostly averages two offsets; concatenation or learned projection is safer.

**A common confusion.** The gap does not mean CLIP retrieval is broken. Within a single direction (text query against an image-only index) every candidate pays the same offset, so the ranking is unaffected. The gap only bites when scores from different modalities are compared with each other or against a fixed threshold.

### 10. Multilingual multimodal

**The idea in one sentence.** Most open image-text data is English-heavy, so serving other markets needs a deliberate strategy to make the text side understand other languages.

**Building intuition.** A Japanese shopper searches for a local snack brand. An English-trained CLIP may never have seen that brand name, and translating the query to English may turn it into a generic phrase like "rice cracker", losing exactly the specificity the user wanted.

**Three options.**

| Option | How it works | Strengths | Weaknesses |
|---|---|---|---|
| Distil a multilingual text tower | Align a multilingual text tower to a frozen English CLIP text tower by distillation on translated captions (teacher-student, as in Multilingual-CLIP) | Reuses the existing image index | Inherits English data's blind spots |
| Train on multilingual pairs | Train directly on multilingual web pairs (SigLIP variants trained on multilingual WebLI data) | Learns local concepts natively | Needs large multilingual data and a full retrain |
| Translate at serve time | Translate queries into English, then use English CLIP | Fastest baseline | Loses culturally specific concepts and adds latency |

**Evaluation.** Evaluate per language with locally built test sets; translated English benchmarks overstate quality because they lack local products, brands and visual conventions.

### 11. Compute economics at catalogue scale

**The idea in one sentence.** Embedding a billion images costs surprisingly little GPU time; the real bills are I/O, decoding, storage, version management, and anything involving a generative VLM.

**Building intuition.** A worked example worth memorising: embed 1B images with ViT-L/14 at 224 pixels (about 304M parameters, 257 tokens: 256 patches plus the class token). A dense transformer forward pass costs about 2 FLOPs per parameter per token (one multiply and one add), so:

$$
\text{FLOPs per image} \approx 2 \times 3.04 \times 10^{8} \times 257 \approx 1.6 \times 10^{11}.
$$

Here $3.04 \times 10^{8}$ is the parameter count and 257 the number of tokens per image.

**Step by step.**

1. Total: $10^{9}$ images $\times 1.6 \times 10^{11} = 1.6 \times 10^{20}$ FLOPs.
2. Assume an effective 125 TFLOP/s per GPU (an A100-class chip at about 40% utilisation in bf16).
3. GPU time: $1.6 \times 10^{20} / 1.25 \times 10^{14} \approx 1.3 \times 10^{6}$ GPU-seconds, roughly 360 GPU-hours.
4. Throughput: $1.25 \times 10^{14} / 1.6 \times 10^{11} \approx 800$ images per second per GPU.
5. At a few dollars per GPU-hour, model compute is in the low thousands of dollars.

**The surprise is that compute is not the expensive part.**

- **I/O.** 1B images at 200 KB average is 200 TB to read; cross-region egress or cold storage retrieval can cost more than the GPUs.
- **Decode.** 800 images per second per GPU needs several CPU cores per GPU for JPEG decoding and resizing, or GPU decode.
- **Storage.** 1B $\times$ 768 dims $\times$ 2 bytes (fp16) is 1.5 TB; 256 dims in int8 is 256 GB. Multiply by the number of model versions you keep alive during migration.
- **Refresh.** If 2% of images change daily, 20M images per day is a steady 7 GPU-hours per day ($2 \times 10^{7} / 800 \approx 25{,}000$ seconds), trivial; the engineering cost is change detection and keeping versions consistent.
- **VLM enrichment is different.** Generating 200 output tokens per item with a 7B VLM costs on the order of $2 \times 7 \times 10^{9} \times (576 + 200) \approx 10^{13}$ FLOPs per item, about 70 times the encoder cost, and decode is memory-bandwidth bound so effective utilisation is far lower. Running a VLM over 1B items is a serious budget line; cascade it (Section 6).

### 12. Generative models: the four families, and VAEs

**The idea in one sentence.** Image generators come in four families that differ in how they turn random noise into a picture: through a learned latent space (VAE), an adversarial game (GAN), many small denoising steps (diffusion), or one discrete token at a time (autoregressive).

The diagram below shows the four families; Sections 12 to 16 take them in turn.

```mermaid
flowchart LR
  G[Generative models] --> V[VAE - latent variable and ELBO]
  G --> GA[GAN - adversarial game]
  G --> D[Diffusion - iterative denoising]
  G --> AR[Autoregressive - discrete image tokens]
```

#### Variational autoencoders

**Building intuition.** Suppose every product photo could be described by a short hidden code $z$: "shoe, side view, white background, red". A decoder draws the image from the code. To generate, you pick a random code and decode it. The hard part is training: for a given image you do not know its code, so you also learn an encoder that guesses one, and you penalise codes that stray too far from a simple standard distribution so random codes still decode to sensible images.

Formally, a latent-variable model is

$$
p_\theta(x) = \int p_\theta(x \mid z) p(z) \, dz
$$

with prior $p(z) = \mathcal{N}(0, I)$. Here $x$ is an image, $z$ the hidden code, $p(z)$ the prior over codes (a standard Gaussian), $p_\theta(x \mid z)$ the decoder with parameters $\theta$, and $p_\theta(x)$ the probability the model assigns to the image.

**Deriving the ELBO, step by step.** The integral is intractable, so introduce an encoder $q_\phi(z \mid x)$ with parameters $\phi$ that approximates the true posterior $p_\theta(z \mid x)$, and write

$$
\log p_\theta(x) = \mathbb{E}_{q_\phi(z \mid x)}\left[ \log \frac{p_\theta(x, z)}{q_\phi(z \mid x)} \right] + \mathrm{KL}\big(q_\phi(z \mid x) \,\|\, p_\theta(z \mid x)\big).
$$

Here KL is the Kullback-Leibler divergence, a non-negative measure of how different two distributions are. Since KL is non-negative, the first term is a lower bound on $\log p_\theta(x)$: the evidence lower bound, or ELBO. Splitting $p_\theta(x, z) = p_\theta(x \mid z) p(z)$ gives

$$
\mathrm{ELBO} = \mathbb{E}_{q_\phi(z \mid x)}[\log p_\theta(x \mid z)] - \mathrm{KL}\big(q_\phi(z \mid x) \,\|\, p(z)\big).
$$

Read it as reconstruction minus a regulariser: the first term rewards decoding the image well from codes the encoder proposes; the second keeps those codes close to the prior.

**The closed-form KL and the reparameterisation trick.** With a diagonal Gaussian encoder $q = \mathcal{N}(\mu, \mathrm{diag}(\sigma^2))$ the KL is closed form, $\tfrac{1}{2} \sum_k (\mu_k^2 + \sigma_k^2 - \log \sigma_k^2 - 1)$, where $\mu_k$ and $\sigma_k$ are the mean and standard deviation of latent dimension $k$. For one dimension with $\mu = 1$ and $\sigma = 0.5$: $\tfrac{1}{2}(1 + 0.25 - \log 0.25 - 1) = \tfrac{1}{2}(0.25 + 1.386) \approx 0.82$. With $\mu = 0$ and $\sigma = 1$ it is exactly 0.

Sampling $z$ blocks gradients, so the **reparameterisation trick** writes $z = \mu + \sigma \odot \epsilon$ with $\epsilon \sim \mathcal{N}(0, I)$, where $\odot$ is element-wise multiplication. The randomness now lives in $\epsilon$, and gradients flow through $\mu$ and $\sigma$ with low variance.

```mermaid
flowchart LR
    A[Image x] --> B[Encoder: mu and sigma]
    B --> C[z equals mu plus sigma times noise]
    N[Standard Gaussian noise] --> C
    C --> D[Decoder]
    D --> E[Reconstruction term]
    B --> F[KL to standard Gaussian]
    E --> G[ELBO]
    F --> G
```

**Strengths and weaknesses.** VAEs produce blurry samples when the decoder is a Gaussian with fixed variance, because the reconstruction term is then an L2 loss that averages modes: if a sleeve could be red or blue, the L2-optimal answer is purple. But they are the workhorse **autoencoder inside latent diffusion** (Section 15), where a KL-regularised (or VQ) autoencoder compresses images before diffusion. In recommendation, VAEs appear as Mult-VAE for collaborative filtering (Liang et al., 2018).

### 13. GANs, briefly

**The idea in one sentence.** A GAN trains a forger and a detective against each other until the forger's images are indistinguishable from real ones.

**Building intuition.** The generator $G$ maps noise to samples; the discriminator $D$ classifies real versus fake. Each time the detective learns a new tell, the forger learns to hide it. The objective is

$$
\min_G \max_D \; \mathbb{E}_{x \sim p_{\text{data}}}[\log D(x)] + \mathbb{E}_{z}[\log(1 - D(G(z)))].
$$

Here $p_{\text{data}}$ is the real-image distribution, $z$ is input noise, $D(x)$ is the discriminator's probability that $x$ is real, and $p_g$ (below) is the distribution of generated images.

**What the game optimises.** For fixed $G$ the optimal discriminator is $D^*(x) = p_{\text{data}}(x) / (p_{\text{data}}(x) + p_g(x))$. For example, where real images have density 0.3 and generated ones 0.1, $D^* = 0.3 / 0.4 = 0.75$; where the two densities are equal, $D^* = 0.5$. Substituting $D^*$ gives $2 \, \mathrm{JSD}(p_{\text{data}} \| p_g) - \log 4$, where JSD is the Jensen-Shannon divergence. So the generator minimises JSD, and the minimum $-\log 4$ is reached when $p_g = p_{\text{data}}$.

**Trade-offs.** GANs give sharp samples and single-step generation but suffer mode collapse (the generator covers only a few kinds of output) and unstable training, and have no likelihood. StyleGAN-class models remain relevant for fast, narrow-domain generation; for general text-to-image, diffusion won on diversity, controllability and training stability.

### 14. Diffusion models: noising, denoising and the simple loss

**The idea in one sentence.** Diffusion slowly destroys images with Gaussian noise using a fixed recipe, then trains a network to undo one small step at a time, so that generation becomes "start from pure noise and denoise repeatedly".

**Building intuition.** Think of a photo dissolving into TV static over 1,000 frames. Any single frame-to-frame change is tiny, so undoing one step is an easy, local prediction: "which bit of this is noise?". Chain 1,000 easy predictions backwards and you get from static to a photo.

**Forward process.** Fix a variance schedule $\beta_1, \dots, \beta_T$ (DDPM: linear from $10^{-4}$ to $0.02$, $T = 1000$) and add Gaussian noise:

$$
q(x_t \mid x_{t-1}) = \mathcal{N}\big(\sqrt{1 - \beta_t} \, x_{t-1}, \, \beta_t I\big).
$$

Here $x_0$ is the clean image, $x_t$ the image after $t$ noising steps, and $\beta_t$ the amount of noise variance added at step $t$. Shrinking by $\sqrt{1 - \beta_t}$ keeps the overall variance from growing.

With $\alpha_t = 1 - \beta_t$ and $\bar\alpha_t = \prod_{s \le t} \alpha_s$, the marginal is closed form, so you can jump straight from $x_0$ to any $x_t$:

$$
q(x_t \mid x_0) = \mathcal{N}\big(\sqrt{\bar\alpha_t} \, x_0, \, (1 - \bar\alpha_t) I\big), \qquad x_t = \sqrt{\bar\alpha_t} \, x_0 + \sqrt{1 - \bar\alpha_t} \, \epsilon.
$$

Here $\bar\alpha_t$ is the fraction of signal variance left after $t$ steps and $\epsilon \sim \mathcal{N}(0, I)$ is standard Gaussian noise. As $\bar\alpha_T \to 0$, $x_T$ is pure noise; with the DDPM schedule $\bar\alpha_{1000}$ is about $4 \times 10^{-5}$.

**Worked example (one pixel).** Let $x_0 = 1.0$, pick a step where $\bar\alpha_t = 0.64$, and draw $\epsilon = 0.5$. Then $\sqrt{\bar\alpha_t} = 0.8$ and $\sqrt{1 - \bar\alpha_t} = 0.6$, so $x_t = 0.8 \times 1.0 + 0.6 \times 0.5 = 1.1$. If the network predicts $\hat\epsilon = 0.4$, its squared error is $(0.5 - 0.4)^2 = 0.01$, and its implied clean image is $(1.1 - 0.6 \times 0.4) / 0.8 = 1.075$, close to the true 1.0.

**Reverse process.** Learn $p_\theta(x_{t-1} \mid x_t) = \mathcal{N}(\mu_\theta(x_t, t), \sigma_t^2 I)$, where $\mu_\theta$ is the network's predicted mean and $\sigma_t^2$ a fixed variance. The variational bound decomposes into KL terms between Gaussians, each comparing $p_\theta$ with the tractable posterior $q(x_{t-1} \mid x_t, x_0)$, whose mean is

$$
\tilde\mu_t(x_t, x_0) = \frac{1}{\sqrt{\alpha_t}} \left( x_t - \frac{\beta_t}{\sqrt{1 - \bar\alpha_t}} \epsilon \right).
$$

The only unknown in this expression is the noise $\epsilon$. So parameterise $\mu_\theta$ the same way with a network $\epsilon_\theta(x_t, t)$ that predicts the noise. Each KL term becomes a weighted squared error between true and predicted noise; dropping the per-step weights gives the DDPM simple loss (Ho et al., 2020):

$$
\mathcal{L}_{\text{simple}} = \mathbb{E}_{x_0, t, \epsilon} \left[ \left\| \epsilon - \epsilon_\theta\big(\sqrt{\bar\alpha_t} x_0 + \sqrt{1 - \bar\alpha_t} \epsilon, \, t\big) \right\|^2 \right].
$$

In words: pick a training image, a random step $t$ and random noise, make the noisy image in one shot, and train the network to recover the noise.

The diagram below shows one training step and the sampling loop.

```mermaid
flowchart LR
    subgraph Training
        A[Clean image x0] --> B[Pick random t and noise]
        B --> C[Make xt in one shot]
        C --> D[Network predicts noise]
        D --> E[Squared error to true noise]
    end
    subgraph Sampling
        F[Pure noise xT] --> G[Predict noise at step t]
        G --> H[Step to x t-1]
        H -->|repeat until t is 0| G
        H --> I[Generated image]
    end
```

### 15. Diffusion models: scores, guidance and latent diffusion

**The idea in one sentence.** Predicting the noise is the same as estimating which direction makes an image more probable (the score), and that view explains fast samplers, classifier-free guidance, and why production systems diffuse in a compressed latent space.

**Why it is denoising score matching.** The **score** of a distribution is the gradient of its log-density, $\nabla_x \log p(x)$: an arrow pointing toward more likely images. The score of the noising kernel is

$$
\nabla_{x_t} \log q(x_t \mid x_0) = -\frac{x_t - \sqrt{\bar\alpha_t} x_0}{1 - \bar\alpha_t} = -\frac{\epsilon}{\sqrt{1 - \bar\alpha_t}}.
$$

The second equality uses $x_t - \sqrt{\bar\alpha_t} x_0 = \sqrt{1 - \bar\alpha_t} \, \epsilon$ from Section 14. In the one-pixel example ($\epsilon = 0.5$, $\sqrt{1 - \bar\alpha_t} = 0.6$) the score is $-0.5 / 0.6 \approx -0.83$: it points back toward the clean value, against the noise.

Vincent (2011) showed that regressing a network onto $\nabla \log q(x_t \mid x_0)$ has the same minimiser as regressing onto the marginal score $\nabla \log q(x_t)$. So the noise predictor is a scaled score estimator, $s_\theta(x_t, t) = -\epsilon_\theta(x_t, t) / \sqrt{1 - \bar\alpha_t}$, and sampling is annealed Langevin-like dynamics along the learned score (repeatedly stepping uphill on log-density plus a little noise, at decreasing noise levels). Song et al. (2021) unify this as a reverse-time SDE (stochastic differential equation) and an equivalent probability-flow ODE (ordinary differential equation), which is what fast deterministic samplers (DDIM, DPM-Solver) integrate in 20 to 50 steps instead of 1,000.

**Classifier-free guidance (CFG).** The goal is to make images follow the prompt more strongly. Step by step:

1. Bayes gives $\nabla \log p(x \mid c) = \nabla \log p(x) + \nabla \log p(c \mid x)$, where $c$ is the condition (for example the text prompt).
2. To sharpen conditioning, upweight the implicit classifier term: $\nabla \log p(x) + w' \nabla \log p(c \mid x)$, with $w'$ a guidance weight.
3. Substitute $\nabla \log p(c \mid x) = \nabla \log p(x \mid c) - \nabla \log p(x)$, so no separate classifier is needed.
4. In noise space, with one network trained on both conditional and unconditional inputs (drop the condition 10 to 20% of the time):

$$
\tilde\epsilon_\theta(x_t, c) = \epsilon_\theta(x_t, \varnothing) + w \big( \epsilon_\theta(x_t, c) - \epsilon_\theta(x_t, \varnothing) \big).
$$

Here $\varnothing$ means "no condition" (empty prompt) and $w$ is the guidance scale. $w = 1$ is plain conditional sampling; $w$ of 5 to 10 trades diversity for prompt adherence and saturation. It doubles inference cost (two forward passes per step) unless distilled.

**Worked example.** For one pixel, the unconditional prediction is 0.2 and the conditional one is 0.5. With $w = 7.5$: $0.2 + 7.5 \times (0.5 - 0.2) = 2.45$. Guidance extrapolates far past the conditional prediction in the direction the prompt pushes, which is why high $w$ gives vivid, prompt-faithful but less varied and sometimes over-saturated images.

**Latent diffusion** (Rombach et al., 2022). Run diffusion in the latent space of a pretrained autoencoder. With downsampling factor 8, a $512 \times 512 \times 3$ image (786,432 numbers) becomes a $64 \times 64 \times 4$ latent (16,384 numbers), 48 times fewer elements. The denoiser (a U-Net or, increasingly, a diffusion transformer) then spends capacity on semantics instead of imperceptible high-frequency detail. Text conditioning enters via cross-attention from latent tokens to text-encoder outputs (CLIP or T5). This is the architecture behind Stable Diffusion and most production image generators.

The diagram below shows the latent diffusion architecture.

```mermaid
flowchart LR
    P[Text prompt] --> T[Text encoder: CLIP or T5]
    N[Random latent 64 by 64 by 4] --> U[Denoiser: U-Net or diffusion transformer]
    T -->|cross-attention| U
    U -->|20 to 50 sampler steps| L[Clean latent]
    L --> D[Autoencoder decoder]
    D --> I[Image 512 by 512]
```

### 16. Autoregressive image tokens

**The idea in one sentence.** Turn an image into a short sequence of discrete codes, then generate those codes one at a time with the same kind of transformer that writes text.

**Building intuition.** Picture a mosaic built from a box of 8,192 tile designs. An encoder looks at each region of the image and picks the closest tile; the image becomes a grid of tile numbers. A language model then "writes" a new mosaic tile by tile, and a decoder turns the tile numbers back into pixels.

**How it works.** Tokenise images with a VQ-VAE or VQGAN (vector-quantised autoencoders): an encoder maps a $256 \times 256$ image to a $16 \times 16$ grid, each cell snapped to the nearest of 8,192 to 16,384 codebook vectors. A transformer then models the 256-token sequence like text. DALL-E used a $32 \times 32$ grid; Parti scaled this to 20B parameters.

**Worked example.** With 8,192 codes each token carries $\log_2 8192 = 13$ bits, so a $16 \times 16$ grid holds $256 \times 13 = 3{,}328$ bits, about 416 bytes. The raw $256 \times 256 \times 3$ image is 196,608 bytes. The tokeniser compresses by roughly 470 times, which is why its reconstruction quality caps what the generator can produce. Decoding is also sequential: 256 tokens means 256 forward passes, and DALL-E's $32 \times 32$ grid means 1,024.

| | Autoregressive tokens | Diffusion |
|---|---|---|
| Architecture | Same as text LLMs; one loss for text and images | Separate denoiser |
| Fit with mixed-modal LLMs | Natural (Chameleon-style early fusion) | Needs a bridge |
| Serving | LLM serving infrastructure applies | Its own sampler stack |
| Speed | Sequential decoding of hundreds to thousands of tokens is slow; masked parallel decoding as in MaskGIT helps | 20 to 50 steps with fast samplers |
| Quality ceiling | Bounded by the tokeniser's reconstruction quality | Bounded by the autoencoder in latent diffusion |

**The open debate.** Whether autoregressive or diffusion wins long term is genuinely debated. Hybrids (autoregressive over coarse tokens, diffusion for detail; or continuous-token autoregression) are an active area.

### 17. Evaluating generative models

**The idea in one sentence.** No single number captures "good images", so you combine a distribution-level score (FID), a prompt-alignment score (CLIPScore), fidelity-versus-coverage diagnostics, and humans, and for ads, the final judge is an online experiment.

**FID** (Heusel et al., 2017). Fit Gaussians to Inception-v3 pool features (2048-d) of real and generated sets and compute the Fréchet distance:

$$
\mathrm{FID} = \|\mu_r - \mu_g\|^2 + \mathrm{Tr}\big(\Sigma_r + \Sigma_g - 2 (\Sigma_r \Sigma_g)^{1/2}\big).
$$

Here $\mu_r, \Sigma_r$ are the mean and covariance of features of real images, $\mu_g, \Sigma_g$ the same for generated images, and $\mathrm{Tr}$ is the trace (sum of diagonal entries). The first term penalises a shifted average; the second penalises a wrong spread.

**Worked example (one feature).** Real features have mean 0 and variance 1; generated have mean 1 and variance 4. Then FID $= (0 - 1)^2 + (1 + 4 - 2\sqrt{1 \times 4}) = 1 + 1 = 2$. A generator with the right mean but variance 1 would score 0.

Lower is better. FID measures both fidelity and diversity, but:

- it is biased by sample size (always report with 50k samples, and compare only at equal $N$);
- it depends on the Inception network's ImageNet-centric features;
- it is sensitive to resizing and JPEG details;
- it says nothing about prompt adherence.

**CLIPScore** (Hessel et al., 2021): $2.5 \cdot \max(\cos(E_I, E_T), 0)$, where $E_I$ and $E_T$ are the CLIP image and text embeddings. A cosine of 0.32 gives a CLIPScore of 0.8. It is reference-free image-text alignment. It inherits CLIP's blind spots (counting, spatial relations, negation, text rendering) and can be gamed by models trained with CLIP guidance.

**Precision and recall for generative models** separate fidelity (are generated images realistic?) from coverage (does the generator cover the variety of real images?), which FID conflates.

**Human evaluation**: side-by-side preference with fixed prompt sets covering hard cases, rated for alignment, quality and safety; the only thing that ultimately counts for creatives. For ads, the business evaluation is an online experiment on CTR, CVR and advertiser outcomes.

### 18. Generative ads creatives

**The idea in one sentence.** Generation in ads ranges from low risk to high risk, and the governance you need grows with how much of the creative the model invents.

**Building intuition.** Swapping the plain white background behind a real photo of a sneaker for a city street is low risk: the product pixels are untouched. Generating a whole lifestyle scene with a model wearing the sneaker is high risk: the model can draw the wrong logo, the wrong colour, or a hand with six fingers, and the advertiser never approved any of it.

The spectrum, from low to high risk: background replacement and resizing of advertiser product photos; text variants of headlines; fully generated lifestyle scenes; and per-user personalised creatives. Governance requirements grow along that list.

**Governance requirements.**

- **Brand safety**: the generated output must not put a brand next to unsafe content, distort the product (wrong logo, wrong colour, extra fingers on a model holding it), or make claims the advertiser did not approve. Product-preserving pipelines (segment the real product, generate only the background, composite) avoid most product distortion.
- **IP and copyright**: training data provenance, avoiding output that reproduces trademarks, characters or a living artist's distinctive style; indemnity terms if using a vendor model; provenance metadata (content credentials) and disclosure labels where regulation requires them. Policy here is set with legal counsel and varies by jurisdiction; the engineer's job is to make enforcement possible: filters, logs, provenance and advertiser approval.
- **Advertiser control**: approval workflows, opt-out, and attribution of performance to generated versus original creatives.

The diagram below shows a product-preserving pipeline with the controls attached.

```mermaid
flowchart LR
    A[Advertiser product photo] --> B[Segment the real product]
    B --> C[Generate background only]
    C --> D[Composite product onto background]
    D --> E[Safety, trademark and claim filters]
    E --> F[Advertiser approval]
    F --> G[Serve with provenance metadata and logs]
```

**Testing creatives.** Creative-level A/B tests are confounded by auction dynamics and by the ranker learning creative-specific CTR: a generated creative that wins early gets more impressions, which changes its estimated CTR, which changes how often it wins. Run them as advertiser-level or campaign-level randomised splits, or with bandits over creative variants with a held-out uniform arm for unbiased measurement; see [Computational advertising](./15_computational_advertising.md) and [Evaluation, metrics and the online-offline gap](./21_evaluation_metrics_and_the_online_offline_gap.md).

### Key takeaways

- ViTs turn an image into $N = HW/P^2$ tokens; doubling resolution quadruples tokens and more than quadruples cost, so detail-hungry VLMs tile instead. Preprocessing and decode are part of the model and often the bottleneck.
- CLIP is a bi-encoder trained with symmetric InfoNCE over a $B \times B$ matrix; SigLIP's per-pair sigmoid loss (with bias initialised at $-10$) removes the global softmax, scales cheaply across devices and wins at small batches, but performs similarly at large clean batches.
- Fusion is a cost-versus-expressiveness ladder: late fusion retrieves, cross-attention reranks or generates, early fusion unifies. Q-Former compresses each image to 32 tokens; LLaVA-style projection keeps 576 for fidelity.
- The best commerce use of VLMs is structured attribute extraction inside a cascade with human review, per-attribute precision targets and an explicit "not determinable" value to contain hallucination.
- Multimodal features pay off for cold-start, tail and visually driven items; treat embeddings as versioned features and measure lift on cold and tail slices, not global AUC.
- The modality gap makes cross-modal raw cosines incomparable with within-modality ones; centre per modality or keep separate indexes, and never trust absolute thresholds across versions.
- At catalogue scale encoder compute is cheap (about 360 GPU-hours for 1B images); I/O, decode, storage, versioning and VLM generation (about 70 times encoder FLOPs) dominate.
- Diffusion trains a noise predictor that is a scaled score estimator; classifier-free guidance trades diversity for adherence at double cost, latent diffusion cuts elements 48 times, and evaluation needs FID, CLIPScore, humans and, for ads, governed online experiments.

## Question bank

The bank moves from encoders and losses to generative mechanics, then to catalogue-scale systems and finally to bets and governance; the richest signal usually comes from asking a candidate where multimodal features failed to help in their own work.

### Foundations

#### Q28.1 — CNN versus ViT and the cost of patches
`Level: Foundations` · `Type: Math` · `Time: ~10 min`

**Ask:** Explain how a Vision Transformer turns an image into tokens. For ViT-L/14, how many tokens do you get at 224 and at 448 pixels, and roughly how does inference cost change? When would you still choose a CNN?

**Listen for:**

- Patch embedding as a strided convolution; $N = HW / P^2$; class token and position embeddings
- 256 versus 1,024 tokens; dense cost 4x, attention cost 16x
- Inductive bias trade-off: CNNs better with small data, ViTs at scale
- Position-embedding interpolation when changing resolution
- Practical CNN cases: edge devices, small labelled datasets, latency-critical detection

<details markdown="1">
<summary>Model answer</summary>

The image is split into non-overlapping $14 \times 14$ patches; each patch ($14 \cdot 14 \cdot 3 = 588$ values) is linearly projected to $d = 1024$. That projection is identical to a convolution with kernel 14 and stride 14. A learned class token is prepended (or global average pooling is used) and learned 1D position embeddings are added.

At 224 pixels: $(224/14)^2 = 256$ patch tokens. At 448: $32^2 = 1024$ tokens. The MLP and projection layers scale linearly in $N$, so that part costs 4x more; attention scores scale with $N^2$, so that part costs 16x. For ViT-L at these lengths, dense layers dominate at 224 (since $d = 1024$ is large relative to $N = 257$), and attention becomes a substantial fraction at 1,024 tokens, so total cost goes up by somewhat more than 4x, roughly 4.5 to 5x. Position embeddings learned at 224 must be bicubically interpolated to the 32 x 32 grid, and a short fine-tune at the new resolution is usual.

CNNs bake in locality and translation equivariance, so they learn faster from less data and are efficient on hardware with good convolution kernels (mobile NPUs). ViTs win with large-scale pretraining and integrate natively with transformers and LLMs. I would pick a CNN (or a hybrid such as a conv stem) for an on-device visual search model, for a detector at tight latency, or for a domain with 50k labelled images and no relevant pretrained ViT. For anything that feeds a VLM or needs image-text alignment, I would use a pretrained ViT.

</details>

**Follow-ups:**

- How do VLMs handle a 1,344 x 1,344 product infographic? (Tiling into sub-images plus a low-resolution global view; token pooling.)
- What does MAE pretraining exploit about patches? (High masking ratio, 75%, because images are spatially redundant.)

**Red flags:**

- Thinks cost scales linearly with pixel count for all layers.
- Cannot relate patches to convolution.

#### Q28.2 — Implement the CLIP loss and zero-shot classification
`Level: Foundations` · `Type: Coding` · `Time: ~12 min`

**Ask:** Write the CLIP training loss in PyTorch for a single device, then show how you would use the trained model for zero-shot classification. What changes in multi-GPU training?

**Listen for:**

- L2 normalisation, learnable log-scale temperature with clamp
- Symmetric cross-entropy with diagonal targets
- Prompt templates and ensembling for zero-shot
- All-gather of embeddings across devices, with gradients flowing to local shards

<details markdown="1">
<summary>Model answer</summary>

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class ClipLoss(nn.Module):
    def __init__(self, init_temp: float = 0.07, max_scale: float = 100.0):
        super().__init__()
        self.log_scale = nn.Parameter(torch.tensor(math.log(1.0 / init_temp)))
        self.max_log_scale = math.log(max_scale)

    def forward(self, img_emb: torch.Tensor, txt_emb: torch.Tensor) -> torch.Tensor:
        img = F.normalize(img_emb, dim=-1)
        txt = F.normalize(txt_emb, dim=-1)
        scale = self.log_scale.clamp(max=self.max_log_scale).exp()
        logits = scale * img @ txt.t()          # [B, B]
        target = torch.arange(img.size(0), device=img.device)
        return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.t(), target))

@torch.no_grad()
def zero_shot_classifier(text_encoder, tokenizer, class_names, templates):
    weights = []
    for name in class_names:
        tokens = tokenizer([t.format(name) for t in templates])
        emb = F.normalize(text_encoder(tokens), dim=-1).mean(dim=0)
        weights.append(F.normalize(emb, dim=-1))
    return torch.stack(weights, dim=1)        # [d, C]

@torch.no_grad()
def predict(image_encoder, images, classifier):
    img = F.normalize(image_encoder(images), dim=-1)
    return (img @ classifier).argmax(dim=-1)
```

Zero-shot: each class becomes a text embedding, averaged over templates ("a photo of a {}", "a close-up photo of a {}", and so on); prompt ensembling gives a few points on ImageNet. The classifier is just the matrix of normalised class text embeddings.

Multi-GPU: each device all-gathers image and text embeddings from all devices to form its $b \times B$ slice of logits (its local rows against all columns). The gathered tensors from other devices are treated as constants; gradients flow through the local shard, and because every device computes the loss for its own rows (and columns, for the transposed term), every embedding receives the right gradient after the usual data-parallel gradient all-reduce. Implementations either use a differentiable all-gather or replace the local slice in the gathered tensor with the original (gradient-carrying) tensor.

</details>

**Follow-ups:**

- Why clamp the logit scale? (Without it the temperature collapses, logits blow up, training destabilises.)
- What happens if the batch has two identical captions? (False negative; the softmax pushes apart a true pair.)

**Red flags:**

- Uses only the image-to-text direction without comment.
- Forgets normalisation, so the temperature is meaningless.

#### Q28.3 — Sigmoid versus softmax for image-text pretraining
`Level: Foundations` · `Type: Concept` · `Time: ~10 min`

**Ask:** SigLIP replaces CLIP's softmax with a sigmoid loss. Write the loss, explain why it scales better, and tell me when you would not expect it to help.

**Listen for:**

- Per-pair binary log-loss with $\pm 1$ labels, temperature and bias
- Why the bias is initialised strongly negative: $B$ positives versus $B^2 - B$ negatives
- Decomposability: blockwise computation, no global partition function, no full all-gather
- Better small-batch performance; parity at very large batch
- Mentions robustness to label noise and duplicates

<details markdown="1">
<summary>Model answer</summary>

$$
\mathcal{L} = -\frac{1}{B} \sum_{i,j} \log \sigma\big(y_{ij}(t \, u_i^\top v_j + b)\big), \quad y_{ii} = 1, \; y_{i \ne j} = -1.
$$

**Imbalance and the bias.** In a batch of 32k there are 32k positives and about $10^9$ negatives. If $b$ starts at zero, $\sigma(0) = 0.5$ for every pair, and the initial gradient is overwhelmingly "push negatives apart", which wastes early training and can destabilise it. Initialising $b = -10$ means the model starts by predicting "not a match" for everything, so the loss is already small on negatives and the gradient focuses on positives. Temperature $t$ is learned (log-parameterised, initialised at 10).

**Why it scales.** The softmax loss for row $i$ needs $\log \sum_j e^{z_{ij}}$ over all $B$ columns, so every device must see every embedding: an all-gather of $B \times d$ on each device and $O(bB)$ logits memory per device. The sigmoid loss is a sum of independent pair terms. In the chunked implementation each of $D$ devices keeps its image chunk, text chunks are passed around a ring in $D$ steps, and each step computes a $b \times b$ block. Peak memory is $O(b^2)$, communication is a peer-to-peer permute rather than a collective, and there is no numerically delicate global log-sum-exp.

**Quality.** At batch sizes up to about 16k the sigmoid loss is reported to be clearly better, because softmax's partition-function estimate is poor with few negatives. Both saturate around 32k; pushing to around a million did not help either. A false negative in sigmoid is one mislabelled binary term; in softmax it competes directly with the true positive for probability mass.

**When not to expect gains.** If you already train at 32k+ with clean, deduplicated data and the communication is not the bottleneck, expect parity. Also, in fine-tuning for retrieval with structured hard negatives, the ranking-style softmax over a candidate list is often the better match to the evaluation metric. And the sigmoid model's absolute scores are calibrated-ish probabilities of a match, which is useful for thresholding but only within that model version.

</details>

**Follow-ups:**

- How would you combine SigLIP with logQ-style popularity correction on product data? (Add $-\log Q$ to negative logits, as for in-batch softmax, or reweight negatives.)
- Does the sigmoid loss need large batches at all? (Less so; but more negatives per positive still improve hard-negative coverage.)

**Red flags:**

- Claims the sigmoid loss "doesn't need negatives".
- Cannot explain where the all-gather requirement comes from.

#### Q28.4 — Derive the ELBO
`Level: Foundations` · `Type: Math` · `Time: ~12 min`

**Ask:** Derive the evidence lower bound for a VAE, explain each term, and tell me why VAE samples are blurry and why we still use VAEs everywhere in image generation.

**Listen for:**

- Derivation via KL decomposition or Jensen, with the gap identified as KL to the true posterior
- Reconstruction plus KL to prior; closed form Gaussian KL
- Reparameterisation trick and why it reduces variance
- Blurriness from Gaussian likelihood averaging modes; posterior collapse with powerful decoders
- Role as the compression stage for latent diffusion

<details markdown="1">
<summary>Model answer</summary>

For any distribution $q(z \mid x)$:

$$
\log p(x) = \mathbb{E}_{q}\left[\log p(x)\right] = \mathbb{E}_{q}\left[\log \frac{p(x,z)}{p(z \mid x)}\right] = \mathbb{E}_{q}\left[\log \frac{p(x,z)}{q(z \mid x)}\right] + \mathbb{E}_{q}\left[\log \frac{q(z \mid x)}{p(z \mid x)}\right].
$$

The second term is $\mathrm{KL}(q(z \mid x) \| p(z \mid x)) \ge 0$, so the first is a lower bound, tight when $q$ equals the true posterior. Expanding $p(x, z) = p(x \mid z) p(z)$:

$$
\mathrm{ELBO} = \mathbb{E}_{q}[\log p(x \mid z)] - \mathrm{KL}(q(z \mid x) \| p(z)).
$$

The first term rewards reconstruction; the second keeps the aggregate posterior close to the prior so that sampling $z \sim \mathcal{N}(0, I)$ at generation time lands in regions the decoder understands. With a diagonal Gaussian encoder the KL is $\tfrac{1}{2}\sum_k(\mu_k^2 + \sigma_k^2 - \log\sigma_k^2 - 1)$. The reconstruction expectation is estimated with one sample using $z = \mu + \sigma \odot \epsilon$, which moves the randomness out of the parameters so gradients flow through $\mu$ and $\sigma$ by ordinary backprop. The alternative, the score-function (REINFORCE) estimator, has much higher variance.

Blurriness: a Gaussian decoder with fixed variance makes $\log p(x \mid z)$ an L2 loss. When several sharp images are consistent with a latent, the L2-optimal output is their mean, which is blurry. A very powerful autoregressive decoder causes the opposite failure, posterior collapse: the decoder ignores $z$ and the KL goes to zero; KL annealing or free bits mitigate it.

Why VAEs are still everywhere: latent diffusion needs a compressor with a smooth, roughly Gaussian latent space. A KL-regularised autoencoder with a small KL weight plus perceptual and adversarial losses gives sharp reconstructions at 8x downsampling, and the diffusion model handles the generative modelling in that latent space. The VAE's job shifts from generator to tokenizer.

</details>

**Follow-ups:**

- What is the $\beta$-VAE and what does $\beta > 1$ buy? (Pressure toward disentangled, more compressed latents at the cost of reconstruction.)
- How does Mult-VAE adapt this to collaborative filtering? (Multinomial likelihood over items, KL annealing; strong baseline on implicit feedback.)

**Red flags:**

- Writes the ELBO with the KL sign wrong or cannot say what the gap is.
- Thinks reparameterisation is about making the model deterministic.

#### Q28.5 — The embedding that changed between notebook and production
`Level: Foundations` · `Type: Debugging` · `Time: ~8 min`

**Ask:** You compute CLIP image embeddings for the catalogue in a notebook and get good offline recall. The same model, deployed behind an image service, produces embeddings whose cosine similarity with the notebook versions is only about 0.85 to 0.93 for the same images, and online recall drops. The weights are identical. Where do you look, and how do you prove which cause it is?

**Listen for:**

- Preprocessing is part of the model: resize interpolation, resize-then-centre-crop versus resize-with-padding, and the input resolution.
- Normalisation constants (CLIP mean and std versus ImageNet), channel order (RGB versus BGR), value range (0 to 1 versus 0 to 255).
- Decoding differences: JPEG decoder versions, EXIF orientation, alpha channels on PNGs, colour profiles, re-compression by a CDN thumbnailer.
- Numerical differences (fp16 versus fp32) are real but small; a cosine of 0.9 is too large to blame on precision alone.
- A bisection method: dump the tensor fed to the model in both paths and compare stage by stage.

<details markdown="1">
<summary>Model answer</summary>

Identical weights with divergent outputs means the inputs differ. For vision models the "input" is the pixel tensor after a chain of decode, resize, crop, convert and normalise steps, and every step has a version in the notebook and a version in the service. Precision alone does not explain it: fp16 versus fp32 inference on a ViT typically gives cosine above 0.999. A cosine of 0.85 to 0.93 means the model is seeing a visibly different image.

The usual suspects, roughly in order of how often they bite:

1. **Wrong normalisation.** CLIP uses its own mean and std, not the ImageNet ones; some services also skip division by 255. The image is still recognisable, so the embedding is "close but wrong", which matches the symptom.
2. **Channel order.** OpenCV decodes to BGR; PIL decodes to RGB. Swapping channels on a model trained on RGB shifts colour-dependent attributes (a red dress looks blue), which hurts fashion and home categories most.
3. **Resize and crop policy.** CLIP preprocessing resizes the short side then centre-crops. A service that squashes the whole image to a square distorts aspect ratio; one that pads changes the content. Interpolation (bicubic versus bilinear, with or without antialiasing) matters at small resolutions such as 224.
4. **Decode differences.** EXIF orientation ignored (the phone photo is rotated), PNG alpha composited onto black instead of white, CMYK JPEGs, or the service receiving a CDN thumbnail that was re-compressed and downscaled before your code saw it.
5. **Precision and kernels.** fp16 or bf16, fused attention kernels, TensorRT conversion. Expect tiny drifts, unless a conversion step is broken.

To prove the cause, bisect. Take 100 images, run both pipelines, and save the tensor right before the model forward pass. Compare per-pixel statistics (mean per channel, max absolute difference). If the tensors match, the problem is in the runtime; if they differ, walk backwards through each stage until they agree. A cheap smoke test: embed one image in the service and in the notebook, then swap the preprocessing functions between them and check which one moves the cosine back to 0.999.

The fix is structural, not a patch. Ship preprocessing as versioned code inside the model artefact (or export it into the graph), add a golden-set test in CI that asserts cosine above 0.999 against reference embeddings, and log the preprocessing version alongside each stored embedding so the index never mixes versions. Mixed versions in one ANN index are worse than either version alone, because neighbours become a function of when an item was indexed.

</details>

**Follow-ups:**

- The index already holds 200 million embeddings from the wrong pipeline. Do you re-embed everything, or can you serve a mix during the backfill?
- Why are colour-sensitive categories hit harder than shape-sensitive ones by a channel swap?
- What golden-set threshold would you set, and how did you pick it?

**Red flags:**

- Blames fp16 for a 0.1 cosine drop without measuring.
- Proposes fine-tuning the model on production images to "absorb" the difference.
- Has no plan to stop mixed-version embeddings from landing in the same index.

#### Q28.6 — Zero-shot, linear probe or fine-tune
`Level: Foundations` · `Type: Concept` · `Time: ~8 min`

**Ask:** A product team wants to tag 50 million catalogue images with one of 40 style attributes ("mid-century", "boho", "industrial" and so on). You have a pretrained CLIP-style model and a budget for about 2,000 labelled images. Walk me through zero-shot prompting, a linear probe and full fine-tuning: what each costs, what accuracy you expect, and which you would start with.

**Listen for:**

- Zero-shot works by embedding text prompts as class prototypes; it is free in labels but sensitive to prompt wording and weak on niche or ambiguous vocabulary.
- A linear probe on frozen embeddings needs tens of examples per class, trains in seconds and leaves the shared embedding untouched.
- Full fine-tuning needs more data, risks forgetting the general-purpose alignment, and forks the embedding used by other systems.
- Prompt ensembling and initialising the probe from the text prototypes as cheap wins.
- An evaluation set built before any of this, because 40 fuzzy style classes have real label noise.

<details markdown="1">
<summary>Model answer</summary>

**Zero-shot.** Encode one or more prompts per class ("a photo of a mid-century living room chair") with the text tower, L2-normalise them, and assign each image to the class with the highest cosine, $\hat{y} = \arg\max_c \, \mathbf{v}^\top \mathbf{t}_c$. Cost: zero labels, and the image embeddings probably already exist for retrieval, so tagging 50 million items is a matrix multiply of $50\text{M} \times d$ by $d \times 40$. Prompt ensembling (averaging the text embeddings of 5 to 20 templates per class) is usually worth a few points. The weakness is vocabulary: CLIP knows "red dress" far better than "japandi", and style words are exactly the long tail where web captions are sparse and inconsistent.

**Linear probe.** Freeze the image tower and train a 40-way logistic regression on the 2,000 labelled embeddings, about 50 per class. That takes seconds on a CPU. It nearly always beats zero-shot when you have more than a handful of examples per class, because it learns which directions in embedding space carry *your* definition of each style rather than the internet's. The trap is the low-shot regime: at 1 to 4 examples per class a naive probe can be worse than zero-shot. Initialising the weights from the zero-shot text prototypes, or adding a penalty that keeps them close (the idea behind methods such as WiSE-FT style interpolation and prototype-initialised probes), removes that dip.

**Full fine-tuning.** Unfreezing the image tower with 2,000 images will overfit unless heavily regularised, and it changes the embedding. If that embedding also feeds search, recommendations and dedup, you now have two embeddings to store, refresh and version, or you silently break the other consumers. Fine-tuning pays off when you have tens of thousands of labels, a domain far from web photos (medical, satellite, line drawings) or a hard fine-grained task, and even then parameter-efficient methods (LoRA, adapters) on a separate head keep the shared embedding intact.

**What I would do.** First spend a slice of the label budget on a clean test set (say 400 images double-labelled) and measure inter-annotator agreement; if humans agree only 75% of the time, no model will score 95%. Then run zero-shot with prompt ensembling as the baseline (an afternoon), train a prototype-initialised linear probe on the remaining 1,600 labels, and compare per-class. Expect the probe to win by a clear margin on the niche classes and to tie on the obvious ones. Use calibrated probabilities with a confidence threshold so low-confidence items go to "unknown" or human review instead of a wrong tag. Only revisit fine-tuning if the probe plateaus well below human agreement. The linear probe is also the right deployment shape: one tiny matrix per attribute family, retrained in minutes when merchandisers redefine "boho".

</details>

**Follow-ups:**

- Some items are both "industrial" and "minimalist". How do the three approaches change for multi-label output? (Sigmoid per class, per-class thresholds.)
- Zero-shot accuracy on "japandi" is near chance. What cheap fix would you try before collecting more labels? (Richer descriptive prompts, synonyms, image-based prototypes from a few examples.)
- When would you fine-tune the text tower instead of the image tower?

**Red flags:**

- Jumps straight to full fine-tuning on 2,000 images.
- Ignores that the embedding is shared with other systems.
- Spends the entire label budget on training with no held-out evaluation.

### Depth

#### Q28.7 — DDPM objective as denoising score matching
`Level: Senior` · `Type: Math` · `Time: ~15 min`

**Ask:** Describe the forward and reverse diffusion processes, derive the closed-form marginal $q(x_t \mid x_0)$, and show why training a network to predict the added noise is equivalent to learning the score. Then write the training step.

**Listen for:**

- Gaussian composition giving $\sqrt{\bar\alpha_t} x_0 + \sqrt{1-\bar\alpha_t}\epsilon$
- Score of the Gaussian kernel equals $-\epsilon / \sqrt{1 - \bar\alpha_t}$
- Vincent's result: conditional-score regression has the same minimiser as marginal-score regression
- Simple loss as a reweighted variational bound
- Sampling cost and fast samplers

<details markdown="1">
<summary>Model answer</summary>

**Forward.** $x_t = \sqrt{\alpha_t} x_{t-1} + \sqrt{1-\alpha_t}\,\epsilon_t$. Unrolling two steps: $x_t = \sqrt{\alpha_t\alpha_{t-1}} x_{t-2} + \sqrt{\alpha_t(1-\alpha_{t-1})}\,\epsilon_{t-1} + \sqrt{1-\alpha_t}\,\epsilon_t$. The two independent Gaussian noises sum to variance $\alpha_t - \alpha_t\alpha_{t-1} + 1 - \alpha_t = 1 - \alpha_t\alpha_{t-1}$. By induction, $x_t = \sqrt{\bar\alpha_t}x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon$. This lets training sample any $t$ directly without simulating the chain.

**Reverse.** The true reverse $q(x_{t-1} \mid x_t)$ is intractable, but conditioned on $x_0$ it is Gaussian with mean $\tilde\mu_t$ that, after substituting $x_0 = (x_t - \sqrt{1-\bar\alpha_t}\epsilon)/\sqrt{\bar\alpha_t}$, becomes $\frac{1}{\sqrt{\alpha_t}}(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon)$. Each ELBO term is a KL between two Gaussians with fixed variance, i.e. a weighted squared error between means, which under this parameterisation is a weighted squared error between $\epsilon$ and $\epsilon_\theta(x_t,t)$. Ho et al. dropped the weights; the "simple" loss is a reweighted bound that emphasises harder, noisier steps and gives better samples.

**Score view.** $\nabla_{x_t}\log q(x_t \mid x_0) = -(x_t - \sqrt{\bar\alpha_t}x_0)/(1-\bar\alpha_t) = -\epsilon/\sqrt{1-\bar\alpha_t}$. Denoising score matching: for any noise kernel,

$$
\mathbb{E}_{x_0, x_t}\big\|s_\theta(x_t) - \nabla\log q(x_t \mid x_0)\big\|^2 = \mathbb{E}_{x_t}\big\|s_\theta(x_t) - \nabla\log q(x_t)\big\|^2 + C,
$$

with $C$ independent of $\theta$ (the cross term reduces because $\mathbb{E}[\nabla\log q(x_t\mid x_0) \mid x_t] = \nabla\log q(x_t)$). So with $s_\theta = -\epsilon_\theta/\sqrt{1-\bar\alpha_t}$, the noise-prediction loss is, up to per-$t$ weights, score matching on the noised marginals. Equivalently, by Tweedie's formula the optimal $\epsilon_\theta$ gives the posterior mean $\mathbb{E}[x_0 \mid x_t]$: the network is an MMSE denoiser at every noise level.

```python
import torch
import torch.nn.functional as F

def ddpm_train_step(model, x0, alphas_bar, optimizer, cond=None, p_uncond=0.1):
    B = x0.size(0)
    t = torch.randint(0, alphas_bar.numel(), (B,), device=x0.device)
    a_bar = alphas_bar[t].view(B, *([1] * (x0.dim() - 1)))
    eps = torch.randn_like(x0)
    xt = a_bar.sqrt() * x0 + (1.0 - a_bar).sqrt() * eps
    if cond is not None:
        drop = torch.rand(B, device=x0.device) < p_uncond
        cond = cond.masked_fill(drop.view(B, *([1] * (cond.dim() - 1))), 0.0)
    loss = F.mse_loss(model(xt, t, cond), eps)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return loss.item()
```

(The zeroed condition stands in for a learned null embedding, which enables classifier-free guidance later.) Sampling with ancestral DDPM takes $T = 1000$ network calls; DDIM or ODE solvers on the probability-flow ODE take 20 to 50, and distillation (progressive, consistency models) gets to 1 to 4.

</details>

**Follow-ups:**

- What is v-prediction and why is it used? (Predict $\sqrt{\bar\alpha}\epsilon - \sqrt{1-\bar\alpha}x_0$; better conditioned at high noise and for few-step distillation.)
- Why does the noise schedule's endpoint matter? (If $\bar\alpha_T$ is not near zero, train-test mismatch at the start of sampling; zero-terminal-SNR fixes brightness bias.)

**Red flags:**

- Thinks the network predicts $x_{t-1}$ directly and cannot connect to scores.
- Claims diffusion training requires simulating the whole chain.

#### Q28.8 — Classifier-free guidance and latent diffusion in production
`Level: Senior` · `Type: Concept` · `Time: ~10 min`

**Ask:** Derive classifier-free guidance, explain what the guidance scale does to outputs, and explain why nearly every production text-to-image model is a latent diffusion model. What are the serving costs?

**Listen for:**

- Bayes decomposition of the conditional score; implicit classifier
- Conditioning dropout during training
- Diversity versus adherence trade-off; oversaturation at high scale
- Compression factor and its effect on compute; autoencoder as quality ceiling
- Cost per image: steps times 2 passes; distillation

<details markdown="1">
<summary>Model answer</summary>

$\nabla\log p(x\mid c) = \nabla\log p(x) + \nabla\log p(c\mid x)$. Classifier guidance adds a scaled gradient of a separately trained noisy classifier. Classifier-free guidance avoids that classifier: train one network with the condition dropped 10 to 20% of the time, so it learns both $\epsilon(x_t, c)$ and $\epsilon(x_t, \varnothing)$. The implicit classifier gradient is proportional to $\epsilon(x_t,\varnothing) - \epsilon(x_t, c)$ in score terms, so sampling uses $\tilde\epsilon = \epsilon_\varnothing + w(\epsilon_c - \epsilon_\varnothing)$, which corresponds to sampling from $p(x)\,p(c\mid x)^{w}$ approximately. Larger $w$ concentrates mass where the condition is most identifiable: better prompt adherence and "cleaner" images, less diversity, and at high $w$ oversaturated colours and artefacts. Typical $w$ is 3 to 8.

Latent diffusion: pixel-space diffusion at 512 or 1024 pixels wastes most compute modelling imperceptible detail, and attention over $512^2$ positions is impossible. An autoencoder with downsampling 8 reduces a 512 image to a 64 x 64 x 4 latent (48x fewer values); a diffusion transformer with patch size 2 then sees 1,024 tokens. Perceptual compression is handled once by the autoencoder; semantic generation by the diffusion model. The ceiling: anything the autoencoder cannot reconstruct (small text, fine logos, faces at low resolution) the generator cannot produce, which matters for ads where logos and product text must be exact.

Serving: cost per image is roughly steps x 2 (for CFG) x denoiser forward, plus one decoder pass. At 30 steps with CFG that is 60 denoiser passes; a 2 to 3 second latency on one GPU for a 1024 image is common for a multi-billion-parameter model. Levers: fewer-step samplers, guidance distillation (bake CFG into one pass), step distillation to 1 to 4 steps, caching text embeddings, batching, and generating offline rather than per request. For ads personalisation, per-impression generation is economically absurd; generate a bounded set of variants per creative offline and let the ranker or a bandit select.

</details>

**Follow-ups:**

- How would you condition on an exact product image rather than a prompt? (Image conditioning via adapters or inpainting around a segmented product mask.)
- What does negative prompting do mechanically? (Replaces $\epsilon_\varnothing$ with $\epsilon$ conditioned on the negative prompt.)

**Red flags:**

- Thinks CFG requires a separate classifier.
- Proposes per-request generation for every ad impression without cost math.

#### Q28.9 — Fusion choices for a vision-language model
`Level: Senior` · `Type: Design` · `Time: ~12 min`

**Ask:** Compare late fusion, cross-attention fusion and early fusion. Then compare BLIP-2's Q-Former with LLaVA's projection approach. For a catalogue attribute-extraction model that must read small text on packaging, which would you pick?

**Listen for:**

- Precomputability versus interaction expressiveness
- Q-Former: 32 learned queries, frozen encoder and LLM, compression
- LLaVA: all patch tokens via MLP, more tokens, better spatial fidelity
- OCR-heavy tasks need resolution and tokens, not compression
- Serving cost in LLM prefill tokens

<details markdown="1">
<summary>Model answer</summary>

Late fusion (dual encoder): independent embeddings, dot product or concat-MLP. Precomputable, indexable, the right choice for retrieval and as ranker features; weak at compositional and fine-grained grounding. Cross-attention fusion: text tokens attend to image patches (or vice versa) in some layers; strong on matching and grounded generation; needs both inputs at inference, so it is for reranking or generation. Early fusion: one token stream; maximal interaction and the cleanest path to mixed-modal generation; most expensive to train and requires a good image tokenizer.

BLIP-2: frozen image encoder, frozen LLM, and a 100M-parameter-class Q-Former whose 32 learned queries cross-attend to patch features. Output: 32 soft tokens per image regardless of resolution. Pros: cheap to train, small LLM context per image, good for captioning and VQA on natural images. Cons: a fixed 32-token bottleneck discards fine spatial detail. LLaVA: patch features from CLIP ViT-L/14 (576 at 336 pixels) through an MLP into the LLM; the LLM sees every patch. Pros: preserves detail, trivially simple, scales with better encoders; cons: 576 tokens per image (more with tiling), so prefill cost and context grow with images.

For packaging text, I would choose projection-style with high-resolution tiling (for example a 336 global view plus 4 tiles, about 2,900 visual tokens), because OCR is limited by resolution and token budget. Cost math for a 7B model: about $2 \times 7\times10^9 \times 3{,}000 \approx 4\times10^{13}$ FLOPs prefill per item. For 100M items that is $4\times10^{21}$ FLOPs, around 9,000 GPU-hours at 125 TFLOP/s effective: affordable once, painful to repeat weekly. So I would cascade: a cheap OCR engine plus a small model for most items, the high-resolution VLM only where the OCR confidence or attribute coverage is low.

</details>

**Follow-ups:**

- How would you reduce visual tokens without losing OCR quality? (Token merging or pooling for non-text regions, crop to detected text regions.)
- Would you fine-tune the vision encoder? (Usually unfreeze the later layers at low learning rate for domain shift such as packaging, keeping a frozen copy for retrieval embeddings to avoid version churn.)

**Red flags:**

- Picks Q-Former for OCR-heavy tasks without noticing the bottleneck.
- No sense of tokens-per-image cost.

#### Q28.10 — The modality gap in a mixed index
`Level: Senior` · `Type: Debugging` · `Time: ~10 min`

**Ask:** Your team built a single ANN index containing both product images and help-centre articles, all embedded with the same CLIP model. Text queries return almost only articles, even for "red sneakers". What is happening and how do you fix it?

**Listen for:**

- Modality gap: separate cones; text-text cosine systematically higher than text-image
- Not a bug in ANN; relevance ordering within each modality may be fine
- Fixes: separate indexes with calibrated merge, mean-centring, fine-tuning
- Evaluation: per-modality recall and merged-list metrics

<details markdown="1">
<summary>Model answer</summary>

CLIP's image and text embeddings live in separated regions of the sphere. A text query's cosine to any text document is typically much higher (for example 0.6 to 0.8) than to even its best matching image (0.25 to 0.35). The contrastive loss only cares about relative ordering within image-to-text rows and columns, so it never had to close the gap. In a mixed index, any text document beats any image.

Fixes, roughly in order of effort:

1. **Separate indexes per modality**, retrieve top-$k$ from each, and merge with per-modality score calibration (z-scoring or isotonic mapping to a relevance probability learned from click data), or let the downstream ranker merge with a modality feature.
2. **Gap removal**: subtract each modality's mean embedding (computed on a large sample) and renormalise. This often largely closes the gap for retrieval purposes; verify that within-modality ordering is unchanged and cross-modal recall improves.
3. **Fine-tune** with a mixed-modality contrastive objective (text queries against both text and image positives with in-batch negatives drawn from both), so the model must rank across modalities.
4. Product decision: should articles and products even be in one result list? Often intent classification routes the query instead.

Evaluate with recall on labelled queries per modality and a merged-list nDCG; watch for the gap reappearing after model refreshes because mean vectors change.

</details>

**Follow-ups:**

- Why does the gap exist at initialisation? (Random deep networks map inputs into a narrow cone; two separately initialised towers produce two cones.)
- Does closing the gap improve zero-shot classification? (Not necessarily; the debated finding is that gap size and downstream accuracy are not monotonically related.)

**Red flags:**

- Blames the ANN index or suggests raising $k$.
- Proposes one global cosine threshold across modalities.

#### Q28.11 — What FID, CLIPScore and human evaluation actually measure
`Level: Senior` · `Type: Concept` · `Time: ~10 min`

**Ask:** Your generative creative team reports that their new model improved FID from 12 to 9 and CLIPScore from 0.31 to 0.33. Should we ship it to advertisers? What would you want instead or in addition?

**Listen for:**

- FID definition, Inception features, sample-size bias, domain mismatch with ad creatives
- CLIPScore blind spots: counting, text rendering, spatial relations; gaming via CLIP-guided training
- Neither measures product fidelity, brand safety or business outcome
- Human side-by-side on a stratified prompt set; online test design

<details markdown="1">
<summary>Model answer</summary>

FID compares Gaussian fits of Inception-v3 features of generated and reference images. A drop from 12 to 9 says the generated distribution is closer to the reference set in an ImageNet-trained feature space. Caveats: FID is biased upward at small $N$, so both numbers must use the same $N$ (ideally 50k) and the same reference set and preprocessing; Inception features are poor at ad-relevant properties (text legibility, logo correctness); and a reference set of generic photos says nothing about our advertisers' categories. CLIPScore rising 0.31 to 0.33 means slightly better average image-text alignment as judged by CLIP, which is weak on counting, negation, spatial layout and rendered text; if the model was trained with CLIP-based rewards or filtering, CLIPScore is partially circular.

Neither measures what advertisers care about: is the product unchanged (colour, logo, shape), is the image brand-safe, is it legally clean, and does it perform. I would ask for:

- **Product fidelity**: image similarity between the segmented product in the source and in the output (a same-product embedding, plus logo and OCR checks); reject below threshold.
- **Safety and policy**: classifier pass rates and human red-team results on adversarial prompts.
- **Human side-by-side**: raters compare old versus new on a fixed, stratified prompt set (categories, hard cases such as transparent products, text-heavy packaging, people), with inter-rater agreement reported.
- **Advertiser acceptance rate** in a pilot: share of generated variants advertisers approve.
- **Online**: CTR and CVR of generated versus original creatives in a randomised test at the campaign level, plus advertiser retention and complaint rates.

Ship decision: FID and CLIPScore improvements are necessary-ish signals of model health, never sufficient for launch.

</details>

**Follow-ups:**

- Why might FID improve while human preference drops? (Better feature statistics but worse aesthetics or prompt adherence; FID rewards diversity humans do not value.)
- What would you use instead of Inception features? (Features from DINOv2 or CLIP; still a proxy.)

**Red flags:**

- Treats FID as an absolute quality score comparable across papers with different setups.
- No mention of product fidelity for ads.

#### Q28.12 — Autoregressive image tokens versus diffusion
`Level: Senior` · `Type: Concept` · `Time: ~10 min`

**Ask:** Some teams generate images autoregressively over discrete tokens; others use diffusion. Explain how image tokenisation works and argue which you would bet on for a product that must both understand and generate images inside one assistant.

**Listen for:**

- VQ-VAE and VQGAN: encoder, codebook lookup, straight-through estimator, commitment loss
- Token counts and decoding latency
- Unified token stream advantages for mixed-modal models
- Tokeniser as quality ceiling; codebook collapse
- Honest acknowledgement that this is an open question; hybrids

<details markdown="1">
<summary>Model answer</summary>

A VQ tokenizer encodes an image to a grid of continuous vectors, replaces each with its nearest codebook entry, and decodes. Gradients pass the non-differentiable lookup with a straight-through estimator; a codebook loss pulls codes toward encoder outputs and a commitment loss does the reverse. VQGAN adds perceptual and adversarial losses so that a 16 x 16 grid of codes reconstructs a sharp 256 image. Then an autoregressive transformer models the token sequence with next-token cross-entropy, exactly like text.

Autoregression pros: one model, one loss, one serving stack for text and images; native interleaving (caption, image, edit, image) and the LLM's scaling and alignment tools apply directly. Cons: 256 to 1,024+ sequential steps per image (slow, though speculative or masked parallel decoding helps), and quality is capped by the tokeniser; codebook collapse wastes capacity. Diffusion pros: state-of-the-art image quality, strong controllability (CFG, inpainting, adapters), parallel refinement of the whole image. Cons: a separate model family to serve; integrating with an LLM usually means the LLM emits a conditioning signal for a separate diffusion decoder.

My bet for a single assistant: an LLM backbone that understands images via continuous encoder features and generates through either discrete tokens for tight integration or a diffusion decoder conditioned on LLM hidden states for quality. Practically I would start with the decoupled design (LLM plus diffusion decoder) because each part can be upgraded independently, and revisit unified models as they mature. This is genuinely contested; I would want a bake-off on our own quality bar and latency budget rather than a religious choice.

</details>

**Follow-ups:**

- How is this connected to generative retrieval's semantic ids? (Same residual or product quantisation tokenisation ideas applied to items; see [Generative retrieval](./09_generative_retrieval.md).)
- What is codebook collapse and how do you fix it? (Few codes used; k-means initialisation, dead-code restarts, lower-dimensional factorised codes.)

**Red flags:**

- States that one paradigm has definitively won.
- Cannot explain how gradients pass through the quantiser.

#### Q28.13 — Flow matching and rectified flow
`Level: Senior` · `Type: Math` · `Time: ~15 min`

**Ask:** Most image generators released since 2024 (Stable Diffusion 3, Flux and others) train with flow matching rather than the DDPM noise-prediction loss. Write down the rectified-flow training objective, explain why it is a valid way to learn the data distribution, show how it relates to noise prediction, and say why it is claimed to need fewer sampling steps.

**Listen for:**

- The linear interpolation path between a noise sample and a data sample, and a velocity target equal to their difference.
- Why regressing on the per-pair (conditional) velocity recovers the marginal velocity field: the minimiser of a squared loss is a conditional expectation.
- Sampling as integrating an ODE, not a stochastic reverse process.
- Noise prediction, data prediction and velocity prediction are linear reparametrisations of each other at a given $t$.
- Honest nuance: straight conditional paths do not make the marginal paths straight; reflow or distillation is what buys very few steps.

<details markdown="1">
<summary>Model answer</summary>

**Objective.** Draw data $x_1 \sim p_{\text{data}}$, noise $x_0 \sim \mathcal{N}(0, I)$ and a time $t \in [0, 1]$. Define the straight-line interpolant and its velocity:

$$
x_t = (1 - t)\, x_0 + t\, x_1, \qquad \frac{d x_t}{d t} = x_1 - x_0 .
$$

Train a network $v_\theta(x_t, t)$ to regress that velocity:

$$
\mathcal{L}(\theta) = \mathbb{E}_{t, x_0, x_1} \left\| v_\theta(x_t, t) - (x_1 - x_0) \right\|^2 .
$$

(Some codebases flip the convention so $t=0$ is data; the algebra is identical.)

**Why it works.** The per-pair target $x_1 - x_0$ is random given $x_t$, because many pairs pass through the same point. The minimiser of a squared loss is the conditional mean, so the optimum is $v^\ast(x, t) = \mathbb{E}[x_1 - x_0 \mid x_t = x]$. This marginal velocity field transports the noise distribution at $t=0$ to the data distribution at $t=1$: it satisfies the continuity equation for the marginal densities $p_t$ induced by the interpolant. The conditional flow matching result (Lipman et al., 2023; Liu et al., 2023) is that the gradient of this tractable per-pair loss equals the gradient of the intractable loss against $v^\ast$, up to a constant. So you get a simulation-free regression loss, like DDPM, but for an ODE.

**Sampling.** Draw $x_0 \sim \mathcal{N}(0, I)$ and integrate $dx/dt = v_\theta(x, t)$ from 0 to 1, for example with Euler steps $x_{t+\Delta} = x_t + \Delta\, v_\theta(x_t, t)$. Deterministic, invertible, and any ODE solver works.

**Relation to noise prediction.** Given $x_t$ and $t$, any one of $\{x_0, x_1, v\}$ determines the others, because $x_t = (1-t)x_0 + t x_1$ and $v = x_1 - x_0$. Solving gives

$$
\hat{x}_1 = x_t + (1 - t)\, v, \qquad \hat{x}_0 = x_t - t\, v .
$$

Since $x_0$ is the noise, $\hat{x}_0$ is exactly the $\epsilon$-prediction of DDPM. The differences between formulations are the noise schedule (the path) and how the loss is weighted across $t$, which is why SD3 pairs flow matching with a logit-normal distribution over $t$ that spends more training on the middle of the path, where the task is hardest.

**Why fewer steps.** Euler integration is exact on straight trajectories. Each conditional path is straight, which tends to make the learned marginal field less curved than the variance-preserving diffusion path, so 20 to 30 steps can match what older samplers needed 50 or more for. But the marginal paths are not straight: where trajectories for different pairs cross, the field averages them and curves. Reflow (retraining on noise-image pairs produced by the model's own ODE) straightens them further and enables 1 to 4 step sampling, usually combined with distillation. In production, the step count is a cost lever: generation cost is roughly linear in steps, so going from 50 to 4 steps is more than a 10x saving per image.

</details>

**Follow-ups:**

- Why does classifier-free guidance still work with a velocity model? (Guidance combines conditional and unconditional velocities linearly, just as with scores.)
- What goes wrong if you sample $t$ uniformly for a high-resolution model?
- Derive the $\epsilon$-prediction from a velocity prediction at $t = 0.3$.

**Red flags:**

- Claims rectified flow guarantees straight marginal trajectories.
- Cannot explain why regressing on a random per-pair target is still correct.
- Treats flow matching and diffusion as unrelated model families.

#### Q28.14 — The visual token budget of a VLM
`Level: Senior` · `Type: Math` · `Time: ~12 min`

**Ask:** You plan to run a 7B-parameter vision-language model over 100 million product images to extract attributes, emitting about 100 output tokens per item. Estimate how many visual tokens one image costs at 336 pixels with 14-pixel patches, what happens with high-resolution tiling, what the job costs in GPU-hours, and which knobs you would turn to cut it.

**Listen for:**

- $(336/14)^2 = 576$ tokens per tile; tiling schemes multiply that by the number of tiles plus a global view.
- Prefill cost scales with prompt length at about $2N$ FLOPs per token; decode is memory-bandwidth bound and scales with output tokens.
- KV-cache memory per request limits batch size, so long visual prompts hurt throughput twice.
- Token compression options (pooling, resamplers, token merging) and the tasks they damage: OCR and small details.
- Matching resolution to the attribute: colour needs few tokens, ingredient lists need many.

<details markdown="1">
<summary>Model answer</summary>

**Tokens per image.** A ViT with 14-pixel patches at 336 by 336 produces $(336/14)^2 = 24^2 = 576$ patch tokens, which an MLP projector maps one-to-one into the LLM's embedding space (the LLaVA design). High-resolution "AnyRes" tiling splits the image into up to four 336 tiles plus a downscaled global view, so $5 \times 576 = 2{,}880$ tokens. Native dynamic-resolution models that merge 2 by 2 patches spend about one token per $28 \times 28$ pixels, so a $1024 \times 1024$ image costs roughly $(1024/28)^2 \approx 1{,}340$ tokens. The image dominates the prompt: a 50-token instruction is noise next to it.

**Prefill compute.** A forward pass costs about $2N$ FLOPs per token for an $N$-parameter decoder (attention's quadratic term is small at a few thousand tokens). With 576 visual tokens plus 50 text tokens:

$$
2 \times 7 \times 10^{9} \times 626 \approx 8.8 \times 10^{12} \text{ FLOPs per image.}
$$

An H100 at around 40% utilisation of roughly $10^{15}$ dense bf16 FLOP/s delivers about $4 \times 10^{14}$ FLOP/s, so prefill is about 22 ms per image, or $100\text{M} \times 0.022\text{ s} \approx 2.2 \times 10^6$ GPU-seconds, roughly 600 GPU-hours. The vision encoder (about 0.3B parameters over 576 tokens, about $0.35 \times 10^{12}$ FLOPs) adds a few percent.

**Decode.** 100 output tokens per item is $10^{10}$ tokens. Decode is bound by memory bandwidth, so throughput depends on batch size; a well-batched 7B model on one H100 might sustain a few thousand tokens per second. At 5,000 tokens per second that is $2 \times 10^6$ GPU-seconds, again about 550 GPU-hours. Total: on the order of 1,200 GPU-hours, a few thousand US dollars at typical cloud rates. Cheap enough to do, expensive enough to not redo weekly.

**Tiling changes the picture.** At 2,880 visual tokens prefill rises about 4.7x to roughly 2,800 GPU-hours. Worse, KV-cache memory grows with context: a 7B model without grouped-query attention stores about $2 \times 32 \times 4096 \times 2$ bytes $\approx 0.5$ MB per token, so a 2,900-token request holds around 1.5 GB of cache, which caps batch size and drags decode throughput down too. GQA cuts that several-fold, but the direction holds.

**Knobs, in order of value.**

1. **Output length.** Ask for terse structured JSON with short keys; 100 tokens can often become 40.
2. **Resolution by task.** Colour, category and pattern work at 336 or lower; reading a nutrition label or a model number needs tiles. Route by category, or run low resolution first and escalate only when confidence is low.
3. **Token compression.** 2 by 2 average pooling cuts 576 to 144; resamplers (Q-Former, Perceiver-style) emit a fixed 32 to 64 tokens. These cost accuracy on OCR and fine detail, so measure per attribute.
4. **Distil.** Use the 7B model to label a few million items, then train a small classifier on frozen image embeddings for the high-volume attributes, as in [chapter 8](./08_cross_encoders_late_interaction_and_distillation.md).
5. **Serving tricks.** Prefix caching for the shared instruction, large batches, quantised weights (see [chapter 20](./20_efficient_inference_and_serving.md)).

</details>

**Follow-ups:**

- A merchant uploads 8 images per product. How do you avoid paying 8x? (Pick representative images, dedup near-identical shots, or pool image embeddings before the LLM.)
- Why does a resampler with 32 learned queries struggle to read small text?
- How does the estimate change if you switch to a mixture-of-experts LLM with 3B active parameters?

**Red flags:**

- Treats the image as "one token" or ignores that it dominates the prompt.
- Estimates decode cost with FLOPs alone and ignores memory bandwidth and KV-cache size.
- Proposes running the largest tiling setting for every attribute.

### Staff

#### Q28.15 — Design camera-based visual search for a marketplace
`Level: Staff` · `Type: Design` · `Time: ~20 min`

**Ask:** Design "search with your camera" for a marketplace with 500M listings and 1.5B listing images. A user photographs a lamp in a friend's house and wants to buy it or something similar. Walk me through models, training data, index and evaluation.

**Listen for:**

- Detection and cropping before embedding; user-selectable regions
- Same-product metric learning, not generic CLIP; street-to-shop domain gap
- Multiple images per listing; aggregation at listing level
- Index sizing with numbers; filters (category, availability)
- Evaluation on real user photos, exact-match versus similar-item metrics

<details markdown="1">
<summary>Model answer</summary>

**Pipeline.** On-device or server-side detector proposes objects; default to the most salient box, let the user tap others. Crop with margin, embed with an image encoder, ANN search over listing images, collapse to listings, rerank, show results with "exact match" and "similar style" sections.

**Model.** Start from a strong pretrained ViT (CLIP or SigLIP image tower, or a self-supervised DINO-class model, which is often better for instance-level similarity). Fine-tune with metric learning where positives are images of the same product: multiple seller photos of one listing, the same catalogue product across sellers, and best of all user-uploaded review photos paired with the listing's studio photo, which directly targets the street-to-shop gap. Hard negatives: same category, visually similar, different product; filter near-duplicates across sellers to avoid false negatives. Augmentations that mimic phone photos (perspective, lighting, blur, partial occlusion). Optionally a multi-task head with the text tower so text refinements ("in black") work.

**Index.** 1.5B images at 256-d int8 is 384 GB; with product-quantised codes at 64 bytes per vector, about 96 GB, shardable across a handful of hosts. Store image-to-listing mapping; retrieve top 1,000 images, group to listings by max score, filter for availability and shipping region, then rerank with a model that uses image similarity, category agreement, price, seller quality and engagement.

**Freshness.** New listings embedded at ingestion (seconds), daily delta index, weekly rebuild. Version the encoder with the index.

**Evaluation.** Offline: recall@k for exact product on a labelled set of real user photos (not studio photos, which overstate quality by a wide margin), similar-item relevance by human raters per category. Online: engagement with results, add-to-cart and purchase per visual search, query reformulation (re-cropping), zero-result rate.

</details>

**Follow-ups:**

- How would you handle a query photo containing a logo of a luxury brand? (Counterfeit risk: route to authenticated sellers, policy filters, avoid surfacing replicas as "exact match".)
- How do you combine the photo with a text refinement? (Composed retrieval: fuse image and text embeddings or use text as a filter or rerank feature.)

**Red flags:**

- Uses off-the-shelf CLIP embeddings with no fine-tuning or no detection step.
- Evaluates only on catalogue images.

#### Q28.16 — The image embedding that did nothing
`Level: Staff` · `Type: Debugging` · `Time: ~15 min`

**Ask:** A team added a frozen 768-d CLIP image embedding of the main photo as a feature to the CTR model for a home-goods feed. Offline AUC moved by +0.0003, the A/B test was flat, and they want to give up. What do you investigate and what would you try?

**Listen for:**

- Slice analysis: cold-start and tail items versus warm head items
- Feature integration: raw 768-d into a wide model, scaling, dropout of the feature by strong id features
- Coverage and staleness: missing or out-of-version embeddings at serving
- Better integration: adapter, projection, similarity to user's history
- Using the embedding in retrieval or cold-start exploration rather than the ranker

<details markdown="1">
<summary>Model answer</summary>

First, the global AUC hides the expected effect. For warm items, item id embeddings and counters already memorise what the photo conveys. Slice offline AUC and online metrics by item age and impression count: items in their first 48 hours, items with fewer than 1,000 impressions, and new sellers. I would expect gains there and nothing on the head. If cold items are 5% of impressions, a large lift there is a small global number, and the A/B may be underpowered for the slice.

Second, check plumbing:

- **Coverage and parity**: what fraction of served items have the embedding? If training used a backfilled table but serving falls back to zeros for new items, the feature is missing exactly where it should help.
- **Version skew**: was the training embedding from the same encoder and preprocessing as serving?
- **Integration**: a 768-d dense vector concatenated into a model dominated by sparse id features often gets ignored; the optimiser finds the ids first. Try a learned projection to 32 to 64 dimensions, normalisation, and feature dropout on the item id embedding during training so the model learns to use content features.

Third, make the signal personal. An item's image embedding alone says "this is a mid-century lamp"; CTR depends on whether this user likes mid-century lamps. Add the cosine between the item embedding and the user's recent engaged-item image embeddings (or a target-attention over history in image space); this is usually where visual features earn their keep in ranking. See [User modeling and embeddings](./13_user_modeling_and_embeddings.md).

Fourth, the biggest wins may not be in the ranker at all: use visual embeddings in candidate generation for new items (similar-item retrieval, cold-start tower) and in exploration, so new items get impressions in the first place. A ranker cannot rank what retrieval never surfaced.

Only after these would I conclude there is no value, and even then only for this category and surface.

</details>

**Follow-ups:**

- How would you size the A/B test for a cold-start slice effect? (Power on the slice metric; longer duration; consider item-side randomisation.)
- Would fine-tuning the encoder on engagement help? (Maybe on visual categories; costs a coupled release cycle and catalogue re-embedding.)

**Red flags:**

- Concludes "images don't matter" from global AUC.
- Never checks serving coverage.

#### Q28.17 — VLM-based catalogue enrichment at scale
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** Product wants a VLM to extract 40 attributes (colour, material, style, pattern and so on) for 200M fashion listings, refreshed as listings change, to power filters and ranking features. Design it, including quality control and cost.

**Listen for:**

- Schema-constrained output with "unknown"; per-attribute precision targets
- Cascade: embedding classifiers, then VLM, then human review
- Labelled audit set; calibration; hallucination checks against seller text
- Cost estimate and refresh via change detection
- Downstream contracts: versioning attributes as features

<details markdown="1">
<summary>Model answer</summary>

**Schema.** For each attribute define a closed vocabulary plus "not visible or not determinable". Attributes split into visually determinable (colour, pattern, sleeve length) and not (material composition, size fit); the second group should come from seller text with the VLM only checking consistency.

**Cascade.** Stage 1: linear probes on a frozen image embedding (already computed for retrieval) predict each visual attribute; cost is negligible. Accept predictions above a per-attribute confidence threshold calibrated to the precision target (for example 97% for colour used in filters). Stage 2: the remainder, say 30%, goes to a fine-tuned VLM with constrained JSON decoding, seeing the image and seller title. Stage 3: high-impact disagreements (seller says "leather", model says "fabric") go to human review or are flagged to the seller.

**Quality.** A stratified, human-labelled audit set of 20k listings across categories, refreshed quarterly; measure per-attribute precision and coverage; monitor drift weekly on a rolling sample. Never trust the VLM's self-reported confidence; calibrate using its token log-probabilities or agreement across prompts against the audit set.

**Cost.** VLM prefill with 576 visual tokens plus 150 text tokens and 100 output tokens with a 7B model: about $2 \times 7 \times 10^9 \times 826 \approx 1.2 \times 10^{13}$ FLOPs per item. For 60M items in stage 2, about $7 \times 10^{20}$ FLOPs; with decode inefficiency assume 20% utilisation, so about 25 TFLOP/s effective, giving roughly 8,000 GPU-hours for the initial pass. Refresh only listings whose image or title hash changed, perhaps 1% per day.

**Contracts.** Attributes carry a source (seller, probe, VLM, human) and an extractor version. Filters use only high-precision sources; rankers can consume all with the source as a feature. Changing the extractor is a feature-version change for rankers and requires retraining or backfill.

</details>

**Follow-ups:**

- How do you detect the VLM hallucinating "floral" on plain shirts? (Audit precision per value; contrastive checks with image-text similarity; prompt for evidence regions.)
- Would you distil the VLM into the stage 1 probes? (Yes: VLM outputs on the hard band become training labels, shrinking stage 2 over time.)

**Red flags:**

- Runs a large VLM on every listing every day with no cost estimate.
- No audit set; evaluates by eyeballing outputs.

#### Q28.18 — Video understanding for a short-video feed
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** A short-video platform receives 20M uploads per day, average length 40 seconds. You need content embeddings for cold-start recommendation and policy screening within 10 minutes of upload. Design the frame sampling and model pipeline, with cost.

**Listen for:**

- Frame budget per video and sampling strategy (uniform, keyframes, first seconds)
- Multimodal: frames, audio, ASR, OCR, title and hashtags
- Cost arithmetic in GPU-hours per day
- Two-tier processing based on early traction or risk
- Feeding embeddings into retrieval and ranker for the first hours

<details markdown="1">
<summary>Model answer</summary>

**Frame budget.** Dense 30 fps would be 1,200 frames per video, 24B frames per day: impossible to justify. Sample 1 frame per 2 seconds plus the first-second frame and the cover thumbnail: about 22 frames. Encode with a ViT-B/16 at 224 (about $2 \times 8.6\times10^7 \times 197 \approx 3.4\times10^{10}$ FLOPs per frame). Daily: $20\text{M} \times 22 \times 3.4\times10^{10} \approx 1.5\times10^{19}$ FLOPs, about 33 GPU-hours per day at 125 TFLOP/s effective; with video decode overhead and real utilisation, budget a few hundred GPU-hours per day, which is fine. Video decoding (seeking to keyframes, hardware decoders) is the real throughput limiter.

**Signals.** Frame embeddings pooled with a small attention module trained on engagement; audio embedding (music, speech, ambient); ASR transcript and OCR of on-screen text fed to a text encoder; title, hashtags and creator features. For short videos, the first 2 seconds drive swipe-away rate, so give them their own pooled embedding.

**Tiering.** Tier 1 on every upload within minutes: the pipeline above plus fast policy classifiers on frames and transcript. Tier 2 for videos that cross an early traction threshold (for example 10k views) or a risk score: denser sampling, a VLM pass for policy nuance and fine topic tags. Most compute goes to the content that will actually be seen.

**Use.** Content embeddings feed a cold-start retrieval tower (similar-content to user history), the ranker as features with an item-age interaction, and exploration allocation. After a few thousand impressions, behavioural signals dominate and content features matter mainly for diversity and policy.

</details>

**Follow-ups:**

- When is a temporal model worth it over mean pooling? (Action or narrative-driven categories such as sports and tutorials; measure on those slices.)
- How do you handle reuploads and near-duplicates? (Perceptual hashing and embedding near-duplicate detection; dedup before recommendation and for creator attribution.)

**Red flags:**

- Processes every frame, or ignores audio and ASR entirely.
- No cost arithmetic.

#### Q28.19 — Multilingual multimodal retrieval
`Level: Staff` · `Type: Design` · `Time: ~12 min`

**Ask:** Your English text-to-image product search works well. You are launching in Japanese, Arabic, Hindi and Portuguese. What are your options, how do you evaluate, and what goes wrong?

**Listen for:**

- Query translation baseline versus multilingual text tower distilled to the English space versus natively multilingual training
- Keep the image index fixed to avoid re-embedding
- Locally built evaluation sets; translated sets overstate quality
- Script, tokenisation, code-mixing, local brands and visual conventions

<details markdown="1">
<summary>Model answer</summary>

Options:

1. **Translate queries to English** at serving time. Fast to ship, no re-embedding. Costs latency, fails on local brand names, transliterated or code-mixed queries ("kurta cotton blue"), and culturally specific concepts with no clean English equivalent.
2. **Distil a multilingual text tower into the existing space.** Freeze the English text tower as a teacher; train a multilingual student so that student(translated caption) is close to teacher(English caption) with an MSE or contrastive loss, on machine-translated captions plus any native pairs. The image index stays unchanged, which is the main engineering win.
3. **Train natively multilingual** on multilingual image-text pairs and local click logs. Best quality, requires re-embedding all images and a migration.

I would ship option 2 quickly, with option 1 as a fallback for low-confidence languages, and invest in option 3 if local logs reveal concepts the English space represents poorly.

Evaluation: build per-market query sets from real local queries, judged by native raters; translated English benchmarks miss local products, brands, and visual norms (what "formal wear" looks like differs by market). Slice by script and code-mixing. Watch tokenisation: Arabic and Hindi may be badly served by an English-centric tokenizer, inflating sequence length and hurting quality. Online: per-market A/B with zero-result rate and reformulation.

</details>

**Follow-ups:**

- How do you get training pairs without local logs? (Seller-written titles in local language paired with listing images; then bootstrap from clicks.)
- What about right-to-left text in images for OCR? (Separate OCR models; evaluate end to end.)

**Red flags:**

- Assumes the English model just works via a multilingual tokenizer.
- Evaluates only on translated test sets.

#### Q28.20 — Generated creatives win the auction and lose the user
`Level: Staff` · `Type: Debugging` · `Time: ~15 min`

**Ask:** You launched a feature that generates 10 image variants per ad with a diffusion model and lets the ad system choose among them. In the first two weeks, generated variants win 60% of impressions, predicted CTR on them is 25% higher than on human-made creatives, but realised CTR is only 3% higher and advertiser conversion rate is down 8%. Advertisers are complaining. Diagnose it.

**Listen for:**

- Selection on noisy predictions inflates the winner's estimate: the optimiser's curse, which grows with the number of variants.
- The CTR model is out of distribution on synthetic imagery and has no click history for brand-new creatives.
- Calibration broken down by creative source, not just globally.
- Conversion falling while clicks rise points at click-bait or image to landing-page mismatch, not at the CTR model alone.
- Fixes that combine shrinkage or exploration, source-aware calibration, and a conversion guardrail.

<details markdown="1">
<summary>Model answer</summary>

Two separate failures hide in these numbers: the system overestimates generated variants, and the clicks they do get convert worse.

**1. The optimiser's curse.** For each ad we score 10 variants and serve the highest. Even if every estimate were unbiased, the maximum of noisy estimates is biased upwards. If prediction error per variant is roughly Gaussian with standard deviation $\sigma$ and the true CTRs are similar, the expected overestimate of the selected variant is about $\sigma \, \mathbb{E}[\max_{k \le K} Z_k]$, which is about $1.54\sigma$ for $K = 10$, against zero for a single human creative. A 25% predicted lift collapsing to 3% realised is the signature. Human creatives competing one per ad do not get this inflation, so generated variants win auctions they should not.

**2. Out-of-distribution scoring.** New creatives have no click history, so the CTR model leans on content features such as image embeddings. Diffusion images are glossy, high-contrast and well composed, the visual traits that correlated with high CTR in historical, human-made data. The model extrapolates a correlation that does not transfer. Check: reliability curves of predicted versus observed CTR split by creative source and by impressions served. Expect generated, low-impression creatives to sit well above the diagonal.

**3. Conversion loss.** Clicks up 3% but conversion rate down 8% means the clicks are worse. Typical causes: the generated image shows a product that does not match the landing page (wrong colour, invented feature, altered packaging), or an idealised scene sets expectations the product does not meet. Check: CVR by variant, an image to landing-page consistency score (embedding similarity between creative and the product's catalogue images), and a manual review of the top-spending generated variants. In ads, a creative that misrepresents the product is also a policy problem, not just a metrics problem.

**Diagnostic order.** First split calibration by source (an hour of work, confirms 1 and 2). Then measure how the overestimate scales with $K$ by sampling ads with 2, 5 and 10 variants; growth with $K$ confirms the selection effect. Then the CVR and consistency analysis for 3.

**Fixes.**

- Shrink new-variant predictions towards the ad's prior (a Bayesian or empirical-Bayes treatment per ad), or select among variants with Thompson sampling so the bandit pays for exploration explicitly instead of trusting point estimates. See [chapter 26](./26_reinforcement_learning_for_recommendation.md).
- Add creative source and age as features and calibrate per segment, as in [chapter 11](./11_ctr_prediction.md).
- Rank with a downstream objective (expected conversions or value per impression), not CTR alone, and gate variants whose consistency score with the catalogue images falls below a threshold.
- Hold out a randomised slice where variants are served uniformly; it is the only clean source of unbiased variant-level labels.

</details>

**Follow-ups:**

- Why would the curse also hit human creatives if advertisers uploaded 10 each?
- Advertisers pay per click. Who bears the cost of the conversion drop, and how does that change your launch criteria?
- How would you detect that a generated image has invented a product feature?

**Red flags:**

- Concludes users "do not like AI images" without separating selection bias from content effects.
- Only recalibrates globally, which hides the per-source bias.
- Optimises CTR harder when the business metric is conversions.

#### Q28.21 — Sizing and cutting the GPU bill for creative generation
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** Leadership wants generated creative variants for every active ad: about 2 million ads refreshed weekly, 10 variants each, at $1024 \times 1024$, using a 12B-parameter latent diffusion transformer. Estimate the GPU cost per image and per week, then design the pipeline so the bill is defensible. What would you cut first?

**Listen for:**

- Sequence length of a latent DiT: VAE downsampling then patchifying, giving a few thousand tokens per image.
- Cost per step at about $2N$ FLOPs per token, times steps, times two if classifier-free guidance runs both branches.
- The big multipliers: step count, guidance, resolution, number of variants; distillation attacks the first two.
- Generation as an offline, prioritised batch job, not a request-path service.
- Spending generation where it can pay back: ads with enough traffic to learn which variant wins.

<details markdown="1">
<summary>Model answer</summary>

**Per-image cost.** A VAE with 8x downsampling turns $1024 \times 1024$ pixels into a $128 \times 128$ latent; patchifying at 2 by 2 gives $64^2 = 4{,}096$ tokens. One forward pass of a 12B transformer costs about

$$
2 \times 12 \times 10^{9} \times 4096 \approx 10^{14} \text{ FLOPs,}
$$

plus attention, which at 4,096 tokens adds a noticeable but not dominant share. With 30 sampling steps and classifier-free guidance evaluating conditional and unconditional branches, that is $30 \times 2 \times 10^{14} = 6 \times 10^{15}$ FLOPs. At an effective $4 \times 10^{14}$ FLOP/s on an H100, about 15 GPU-seconds per image. Treat it as an order of magnitude; real kernels and the VAE decode shift it by tens of percent.

**Per week.** $2\text{M} \times 10 = 20\text{M}$ images, times 15 s, is $3 \times 10^{8}$ GPU-seconds, about 83,000 GPU-hours a week, roughly 500 H100s running flat out. At a few dollars per GPU-hour that is a six-figure weekly bill in US dollars, before safety filtering and retries. That is the number to put in front of leadership, followed by how to cut it by 20x.

**The cuts, by leverage.**

1. **Guidance distillation.** Train the model to produce the guided output in a single branch: 2x.
2. **Step distillation.** Consistency, adversarial or rectified-flow distillation to 4 to 8 steps: another 4x to 7x, with a modest quality hit that you must measure on your own creative categories.
3. **Fewer variants where they cannot be evaluated.** An ad with 200 impressions a week cannot tell 10 variants apart; the optimiser's curse just picks noise. Give 10 variants to the top few percent of ads by spend, 2 to 3 to the middle, and none to the tail. Since spend is heavily concentrated, this often cuts volume by 3x to 5x while keeping most of the revenue impact.
4. **Generate small, upscale winners.** Produce candidates at $512 \times 512$ (4x fewer tokens, more than 4x cheaper once attention is counted), score them with cheap filters, and upscale only the ones that pass.
5. **Do not regenerate unchanged ads.** Cache by a hash of product image, prompt and model version; weekly refresh only for ads whose inputs or performance changed.

Combined, 2x times 5x times 3x already gives 30x, bringing the job to a few thousand GPU-hours a week.

**Pipeline shape.** A priority queue ordered by expected value (ad spend times estimated lift), feeding batched offline workers on preemptible capacity. After generation: safety and policy classifiers, a brand and logo check, OCR to catch garbled rendered text, and an image to catalogue-image consistency score so the product is not altered. Survivors go to the creative store with lineage metadata (model version, seed, prompt, source images) and an AI-generated flag for disclosure. Serving never calls the generator; it reads from the store, so a generator outage degrades freshness, not ad delivery.

**What I would cut first:** variants on low-traffic ads. It costs nothing in quality, it fixes a statistical problem at the same time, and it does not depend on a distillation project landing.

</details>

**Follow-ups:**

- How would you measure whether a 4-step distilled model is good enough for ads, not just on FID?
- Advertisers want to generate interactively in a self-serve tool. What changes in the latency and capacity plan?
- Where does the VAE decode cost appear in this budget, and when does it matter?

**Red flags:**

- No numeric estimate, or one that is off by orders of magnitude without noticing.
- Puts the generator in the ad-serving request path.
- Generates equally for every ad regardless of traffic.

### Principal

#### Q28.22 — One multimodal item embedding for search, recommendations and ads
`Level: Principal` · `Type: Strategy` · `Time: ~25 min`

**Ask:** Three teams each maintain their own image and text embeddings for the same 1B-item catalogue. You are asked whether to build a single multimodal item foundation embedding. Make the case, the cost model, the migration plan and the conditions under which you would stop.

**Listen for:**

- Cost model with numbers: embedding compute, I/O, storage, versions in flight
- Shared base plus task-specific heads or adapters, rather than one frozen vector for everything
- Versioning contract, backward-compatible training, migration sequencing
- Organisational ownership and SLAs
- Explicit kill criteria and measurement

<details markdown="1">
<summary>Model answer</summary>

**Case.** Today three pipelines each read 1B images, decode, embed and store, each with its own refresh lag and failure modes. A shared foundation gives one ingestion path, one freshness SLA, better cold-start coverage for all surfaces, and lets a central team invest in a much stronger model than any one team could justify. The risk is a lowest-common-denominator embedding that serves nobody well, and a single team that becomes a bottleneck.

**Design.** A shared multimodal encoder (image, title, attributes) producing a base representation, trained on a mixture: image-text contrastive on catalogue pairs, same-product metric learning, co-engagement pairs from all three surfaces. Each surface owns a light adapter or projection trained on its own objective, and can keep its own id embeddings. Matryoshka output so retrieval uses 128-d and rankers can use 512-d.

**Cost model.** Full re-embed with a ViT-L-class image tower: about 360 GPU-hours of model compute, plus text, so under 1,000 GPU-hours. The dominant costs are reading 200 TB of images (do it once per refresh, from the same region) and storage: 1B x 512 x 2 bytes is about 1 TB per version; with three versions alive during migration, 3 TB plus indexes. Consolidation saves two of three pipelines, so even the compute argument is positive, but the real saving is engineering headcount and incidents.

**Versioning.** The foundation team publishes versions with a compatibility contract: either backward-compatible training (new embeddings compatible with old indexes, as in backward-compatible representation learning) for minor versions, or a scheduled major version with a backfill and a deprecation window. Consumers pin versions; a central registry tracks which models use which version.

**Migration.** Start with the surface where content matters most and the team is willing (often ads creative understanding or search cold start), prove parity or better in A/B, then the second surface. Never force the recommendations ranker to drop its specialised embeddings until the foundation proves itself on its slices.

**Kill criteria.** If after two quarters the adapter-on-foundation approach is more than a small margin below each surface's specialised embedding on its primary online metric, or the coordination cost (release cadence conflicts, blocked launches) exceeds the infra savings, revert to a shared ingestion and decode pipeline only, with surface-owned models. That fallback still captures most of the operational savings.

</details>

**Follow-ups:**

- Who owns the training objective mixture when surfaces disagree? (A governance forum with surface metrics as acceptance gates; see [Staff and principal leadership](./24_staff_and_principal_leadership.md).)
- How do you avoid the ads team's objective leaking commercial bias into organic search? (Separate heads; audit organic metrics on every foundation release.)

**Red flags:**

- Proposes one frozen vector with no adapters, or ignores versioning.
- No numbers on cost or no stop condition.

#### Q28.23 — A generative creatives programme for advertisers
`Level: Principal` · `Type: Strategy` · `Time: ~25 min`

**Ask:** Leadership wants to offer generative creatives to two million small advertisers: automatic background generation, resizing and headline variants, eventually personalised per audience. Lay out the programme over 18 months: architecture, governance, measurement, and what you would refuse to build.

**Listen for:**

- Risk-tiered rollout: edits before full generation; product-preserving compositing
- Brand safety, IP and provenance controls designed with legal and trust teams
- Advertiser consent, approval and attribution
- Experiment design that is not confounded by auction and ranker learning
- Cost per variant and offline generation; refusal of per-impression personalisation where unjustified

<details markdown="1">
<summary>Model answer</summary>

**Phase 1 (0 to 6 months): low-risk enhancement.** Resizing and outpainting to new aspect ratios, background cleanup, and headline variants from advertiser-provided text. The product pixels are segmented and composited, never regenerated, so product fidelity is guaranteed by construction. All outputs pass safety classifiers (adult, violence, hate symbols, prohibited goods), OCR checks for generated text, and a logo and trademark detector. Advertisers opt in and approve variants; every asset carries provenance metadata and a generation log (model version, prompt, seed).

**Phase 2 (6 to 12 months): generated scenes.** Lifestyle backgrounds conditioned on product category and brand style, using a licensed or internally trained model with documented training-data provenance. IP controls: block prompts naming living artists, characters and third-party brands; similarity checks of outputs against a reference set of known protected works; vendor indemnity if buying. Human review samples, plus 100% review in sensitive categories (health, finance, children). Disclosure labels per jurisdiction.

**Phase 3 (12 to 18 months): audience-level variants.** Not per-impression. Generate a bounded set (say 5 to 20 variants per creative per audience segment) offline; select with a bandit or the ranker's creative-level model. Per-impression generation would cost tens of GPU-seconds per impression at billions of impressions per day, has no measurable benefit over selection from a good variant set, and is impossible to review.

**Measurement.** Creative-level A/B within an auction is confounded: a new variant starts with no history, the ranker's creative CTR estimate shapes its exposure, and advertisers' budgets couple arms. Use campaign- or advertiser-level randomisation (feature on versus off) for the programme effect, measuring advertiser outcomes (conversions per spend, retention, adoption) and platform revenue; use bandits with a uniform-exploration slice for variant selection; and monitor user-side guardrails (hide and report rates, landing-page bounce). Track advertiser complaint and rejection rates as a quality metric.

**Cost.** At about 2 GPU-seconds per variant and 10 variants for 2M advertisers with 5 creatives each, that is 100M variants, about 55,000 GPU-hours per full refresh: a real but bounded budget, which is why regeneration is event-driven, not scheduled.

**What I would refuse.** Generating images of real people (likeness rights) or faces of minors; generated product depictions that could misrepresent the item; any generation in regulated categories without human review; and per-impression personalisation based on sensitive attributes. These are policy decisions I would bring to legal, trust and safety and leadership with a recommendation, not make unilaterally.

</details>

**Follow-ups:**

- An advertiser's generated creative contains a near-copy of a competitor's logo, and it ran for 6 hours. Post-mortem? (Detection gap, takedown and notification, provenance logs to scope impact, add the logo to the detector and regression set.)
- How do you prove the programme causes advertiser retention, not just selection of engaged advertisers? (Randomised eligibility or staggered rollout with a holdout.)

**Red flags:**

- Jumps to per-user generated creatives without cost or review.
- Treats IP and brand safety as an afterthought or "the legal team's problem".

#### Q28.24 — Where multimodal actually moves the business
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Your VP asks for a three-year multimodal roadmap across search, feed and ads with a headcount ask of 25. Before writing it, tell me where you expect multimodal signals to move the top-line metrics, where you expect them not to, and how you would structure the bets so the org learns fast.

**Listen for:**

- Clear hypotheses: cold start, visual categories, visual search, creative understanding, moderation and catalogue quality
- Where it will not help: warm head, functional categories, already-memorised ids
- Shared infrastructure first; staged bets with kill criteria
- Metrics at the right granularity: slice-level and marketplace health, not global AUC
- Honest cost and opportunity cost relative to other investments

<details markdown="1">
<summary>Model answer</summary>

**Where it moves metrics.**

- **Cold start and the long tail.** New items and new sellers have no behavioural signal; content embeddings determine their first impressions. The business metric is time-to-first-sale for new listings and new-seller retention, a marketplace-health metric that compounds.
- **Visually driven categories.** Fashion, home, art, beauty, food delivery imagery. Visual similarity to a user's history is a strong ranking signal here.
- **New interaction modes.** Camera search and "more like this" on images create queries that text cannot express.
- **Catalogue quality.** Attribute extraction and mismatch detection improve filters and search relevance across all categories, often more than the ranker features do.
- **Ads.** Creative understanding (what is in the creative) improves creative-level CTR prediction for new creatives and supports generative tooling; moderation reduces policy incidents.

**Where it will not.** Warm head items whose id embeddings already encode the content; functional categories (electronics accessories, groceries by brand) where price, specs and delivery speed dominate; surfaces where position and freshness dominate content.

**Structure.**

1. **Year 1, platform:** one ingestion, decode and embedding service with versioning (shared by all surfaces), and catalogue enrichment for filters. Low regret: it pays for itself in pipeline consolidation and catalogue quality.
2. **Year 1, two scoped bets** with pre-registered success criteria: cold-start retrieval with content embeddings (target: a measurable lift in new-listing first-week sales, randomised at item level) and visual search in two categories.
3. **Year 2:** scale what worked; integrate visual user-history features into rankers in visual categories; creative understanding for ads.
4. **Year 3:** generative tooling and VLM-powered assistants if the earlier layers proved the data and infra.

Staffing: not 25 at once; 10 for platform and two bets, with the rest gated on year-1 results. Each bet has a kill date. Report slice-level and marketplace-level outcomes to leadership, because a global CTR lift of 0.2% may be hiding a 15% improvement in new-seller success that matters more strategically.

**Opportunity cost.** I would state explicitly what the same headcount would yield in, say, ranking-objective work or latency, and why multimodal wins or loses that comparison for our catalogue mix.

</details>

**Follow-ups:**

- Year-1 cold-start bet is flat. Do you kill it? (Check exposure: if retrieval surfaced new items but ranker suppressed them, the problem is exploration policy, not content features.)
- How do you prevent each surface building its own VLM stack anyway? (Platform with good SLAs and self-serve adapters; make the shared path the easiest path.)

**Red flags:**

- "Multimodal will improve everything" with no slices.
- Asks for full headcount up front with no gating.

#### Q28.25 — Frontier multimodal API or your own open-weight VLM
`Level: Principal` · `Type: Strategy` · `Time: ~25 min`

**Ask:** Three teams (catalogue enrichment, search query understanding with photo queries, and trust and safety review) each want a vision-language model. One camp wants to standardise on a frontier multimodal API; another wants to fine-tune and host an open-weight VLM. You own the multi-year platform decision. How do you decide, and what do you commit to for the next two years?

**Listen for:**

- Segmenting workloads by volume, latency, data sensitivity and how fast quality must improve, rather than one answer for all.
- Real unit economics: API cost per million images against amortised GPU, engineering and on-call cost of self-hosting.
- Dependency risks: model deprecations and silent behaviour changes, rate limits, data-use terms, region constraints.
- Capability trend: open-weight models have tracked frontier ones with a lag of months, and per-token prices fall steeply each year.
- An abstraction layer plus an evaluation harness owned in-house, so the decision can be revisited cheaply.

<details markdown="1">
<summary>Model answer</summary>

The wrong framing is "API or self-host". The right one is: which workloads need frontier capability, which need cost and control, and how do I keep the option to move each one as prices and models change every six months.

**Segment the workloads.**

- *Catalogue enrichment* is high volume (hundreds of millions of images, re-run on model upgrades), latency-tolerant, and narrow: a fixed attribute schema. This is the textbook case for a fine-tuned open-weight model of a few billion parameters, or for distilling a frontier model into one. Per-item cost dominates; frontier generality is wasted.
- *Photo search* is on the request path: tight latency, peaky traffic, and user images that may contain faces and homes. Latency and data residency argue for self-hosting a small model, with the heavy lifting done by an embedding model rather than a generative VLM.
- *Trust and safety review* is lower volume, high stakes, adversarial and fast-changing. Reasoning quality and fast policy updates via prompting matter more than unit cost. A frontier API is often right here, subject to the provider's data-handling terms for sensitive content.

**Do the unit economics honestly.** For each workload: images per month times tokens per image (see the visual token budget question) times API price, against GPUs needed at target throughput, plus the people cost of fine-tuning, evaluation, serving and on-call. Self-hosting has a large fixed cost and a low marginal cost; APIs are the reverse. Below some volume the API wins outright; above it self-hosting wins, and that crossover moves every time API prices drop, which historically has been fast.

**Price the risks.** API: model versions deprecated on the provider's schedule, behaviour drift that breaks your parsers or shifts label distributions, rate limits during your peak, data-use terms your legal team must accept. Self-hosted: you own security patches, GPU capacity planning, and falling behind the frontier if you do not refresh. Both: vendor or base-model concentration.

**What I commit to.**

1. **A thin model gateway**: one interface, structured outputs, logging, cost attribution per team, and the ability to route a workload to any backend.
2. **An in-house evaluation harness** per workload: golden sets, label-agreement baselines, cost and latency, rerun on every candidate model. This is the real asset; models are interchangeable, evaluations are not.
3. **A default policy:** prototype on a frontier API, because it is the fastest way to learn whether the task is solvable. Graduate to a distilled or fine-tuned open-weight model when volume passes the crossover or data constraints require it, using frontier outputs as training labels where the provider's terms allow.
4. **A semi-annual review** of the crossover points and of the gap between open and frontier models on our own evaluations.

**What I would not do:** sign a multi-year exclusive commitment to one API, or build a bespoke VLM pretraining effort. Pretraining a competitive VLM is a frontier-lab budget; our edge is our data, our evaluations and our serving efficiency.

</details>

**Follow-ups:**

- The provider deprecates the model version enrichment depends on, with 90 days' notice. What does your gateway and evaluation harness let you do in that window?
- Finance asks for one number: what does multimodal understanding cost us per year in 2027? How do you build it?
- The trust and safety team cannot send certain content to any third party. How does that change the plan?

**Red flags:**

- One answer for all three workloads.
- Ignores people and on-call cost in the self-hosting estimate.
- No mechanism to re-evaluate as model prices and capabilities shift.

#### Q28.26 — When the catalogue fills with generated images
`Level: Principal` · `Type: Strategy` · `Time: ~25 min`

**Ask:** On your marketplace, the share of listing images that are AI-generated or heavily AI-edited has gone from near zero to an estimated 15% in eighteen months, and is rising. Some are legitimate (background replacement, lifestyle scenes), some misrepresent the product. Your ranking models, visual search and future training data all consume these images. What is your multi-year position, and what do you build across ranking, policy and the ML data pipeline?

**Listen for:**

- Separating presentation edits from product misrepresentation; the policy question is honesty about the item, not the tool used.
- Provenance signals (C2PA content credentials, generator watermarks) as useful but incomplete; classifiers as a noisy supplement.
- Ranking effects: models trained on real-photo engagement mis-score synthetic images; returns and complaint rates as the ground truth.
- Training-data hygiene: tagging synthetic content so future models are not trained on their own outputs without knowing it.
- An org answer: who owns the policy, how sellers are told, and what metrics prove it is working.

<details markdown="1">
<summary>Model answer</summary>

**Position.** Generated imagery is not the enemy; misrepresentation is. A seller who places a real lamp in a generated living room helps buyers. A seller whose generated image shows a sofa in a fabric that does not exist harms buyers, and through returns and lost trust, harms the marketplace. The policy and the systems should target the second, and be indifferent to the first beyond disclosure.

**Detection and provenance.** Three layers, each imperfect. First, provenance metadata: C2PA content credentials and generator watermarks where present. These are strong positive evidence but easy to strip, so absence proves nothing. Second, classifiers for synthetic imagery: useful at scale, but they degrade as generators improve and they misfire on heavy legitimate editing, so treat outputs as risk scores, never as automatic takedowns. Third, and most important for a marketplace: consistency checks. Compare listing images with each other, with the product's catalogue images from other sellers, and with the text attributes; a VLM can flag "image shows leather, title says polyester". Misrepresentation is detectable as inconsistency even when "AI-generated" is not detectable at all.

**Ranking.** Engagement-trained rankers will reward polished synthetic images because polish predicted clicks in the historical data. If those clicks lead to returns, ranking on clicks actively pays sellers to misrepresent. Fixes: add post-purchase outcomes (return rate, "not as described" complaints, review sentiment about accuracy) into the objective or as guardrails, add image-provenance and consistency features so the model can learn their real effect, and require at least one image that passes consistency checks for top placements. Measure with holdouts, because the effect plays out over weeks through returns, not in a CTR readout.

**Visual search.** Query-by-photo users are matching against reality. Generated lifestyle images are poor index entries; prefer product-only or verified images as the indexed representation of each item.

**Training data.** Every image entering training sets carries a provenance flag and a synthetic-risk score. Train and evaluate with the ability to include, exclude or down-weight synthetic content, and track evaluation on real-only slices. Training repeatedly on unlabelled model outputs narrows distributions over successive generations (the model-collapse results); the cheap insurance is lineage now, because it cannot be reconstructed later.

**Organisation and roadmap.** Policy is owned jointly by trust and safety and the marketplace product lead, not by an ML team. Year one: disclosure requirement and seller tooling that applies edits honestly (and labels them), consistency checks, provenance logging, return-rate guardrails in ranking. Year two: consistency-driven enforcement, seller reputation tied to "not as described" rates, synthetic-aware training defaults across teams. Success metrics: "not as described" return rate, buyer trust survey scores, and seller adoption of the honest tooling, not the share of images detected as synthetic.

</details>

**Follow-ups:**

- A large seller argues that their generated images lift conversion and that buyers do not care. What evidence would change your mind either way?
- Your synthetic-image classifier has 5% false positives on real photos from cheap phones. Who gets hurt, and how do you use it anyway?
- Regulators in one market require labelling of AI-generated commercial content. What does your system need to have logged to comply?

**Red flags:**

- Bans AI-generated images outright, or ignores them entirely.
- Relies on a synthetic-image classifier as the enforcement mechanism.
- Keeps optimising ranking on clicks while returns rise.

## Case study / design exercise

**Prompt.** A home and fashion marketplace with 800M active listings (2.4B images, 30M new listings per month) wants to use images seriously for the first time. Goals: (1) cold-start recommendation for new listings, (2) visual "shop the look" search, (3) attribute filters derived from images, (4) a later generative background tool for sellers. Today rankers use ids, counters and text only. Budget: 200 A100-class GPUs shared with other teams; storage is cheap but cross-region egress is expensive.

**Constraints to provide on request.** Images average 300 KB in one region; 4% of listings change their main image per month; feed ranker serves 50k QPS with 500 candidates; 35% of feed impressions are in fashion and home; new listings get 2% of impressions today and 40% of new sellers churn within 60 days.

**Expected phases.**

1. Clarify and size (5 min): which goal first; data available (review photos, co-engagement, seller text); compute and storage numbers.
2. Representation (10 min): encoder choice, fine-tuning objective, dimensions, versioning.
3. Applications (10 min): cold-start retrieval, ranker features, visual search, attribute extraction cascade.
4. Generative tool (5 min): product-preserving design, safety, measurement.
5. Evaluation and rollout (5 to 10 min): slices, item-level randomisation, marketplace metrics.

| Area | Meets bar (Staff) | Exceeds bar (Principal) |
|---|---|---|
| Sizing | Correct embedding and storage arithmetic | Identifies I/O, decode and versioning as dominant costs; plans refresh by change detection |
| Representation | Fine-tuned image tower with sensible positives | Shared foundation with per-surface adapters and a version contract |
| Ranking impact | Adds features and tests | Predicts slice-level effects, fixes exploration so cold items are seen, measures new-seller outcomes |
| Generative | Safety filters and approval | Product-preserving pipeline, provenance, IP policy, campaign-level experiment design |
| Sequencing | Reasonable plan | Staged bets with kill criteria and shared platform first |

<details markdown="1">
<summary>Reference solution sketch</summary>

**Sizing.** 2.4B images with a ViT-L/14-class encoder: $2.4\times10^9 \times 1.6\times10^{11} \approx 3.8\times10^{20}$ FLOPs, about 850 GPU-hours, so the initial backfill fits in a weekend on 50 GPUs. Reading 720 TB once, in-region, is the real constraint; schedule it next to the storage. New and changed images: about 30M new listings x 3 images plus 4% changes, roughly 130M images per month, about 45 GPU-hours. Storage: 2.4B x 256-d int8 = 614 GB for retrieval; 512-d fp16 for ranker features is 2.5 TB.

**Representation.** Start from a SigLIP-class image-text model. Fine-tune with three signals: listing image to listing title (contrastive), same-product pairs including buyer review photos (metric learning), and co-engagement pairs (users who saved A also saved B) for style similarity. Matryoshka 512-d output. Version contract: minor versions backward-compatible; major versions with a planned backfill.

**Cold start.** A content-only retrieval tower maps listing embeddings into the existing two-tower space (trained to predict the warm items' learned id embeddings from content, then used for new items), plus a "similar to your recent saves" image-space retriever. Reserve an exploration budget so new listings in fashion and home get impressions; the ranker gets the image embedding via a 64-d adapter and a user-history visual similarity feature, with id-embedding dropout in training.

**Visual search.** Detector plus crop; same-product embeddings; 2.4B images collapsed to listings; filters for availability. Evaluate on real buyer photos.

**Attributes.** Linear probes on the shared embedding for 30 visual attributes; VLM for the uncertain 25%; human audit set; source and version attached to every attribute.

**Generative backgrounds.** Segment product, generate background with a licensed latent diffusion model, composite, run safety and logo checks, seller approval, provenance metadata. Measure with seller-level randomisation: listing conversion, seller adoption, and complaint rate.

**Evaluation.** Item-level randomisation for cold-start (half of new listings get the content-based path), measuring first-week impressions, saves, sales, and new-seller 60-day retention; slice ranker A/B by category and item age; visual search engagement and purchases.

</details>

## Rapid-fire round

1. Tokens for ViT-B/16 at 224 pixels?
2. What operation is ViT's patch embedding equivalent to?
3. Why does SigLIP initialise its bias near -10?
4. CLIP's initial temperature and logit-scale clamp?
5. Closed-form KL between $\mathcal{N}(\mu, \sigma^2)$ and $\mathcal{N}(0, 1)$?
6. Closed-form $q(x_t \mid x_0)$ in DDPM?
7. Relationship between predicted noise and score?
8. CFG formula in noise space?
9. Downsampling factor and latent shape for Stable Diffusion at 512 pixels?
10. What features does FID use, and what sample size?
11. What is CLIPScore's scale factor?
12. What is the modality gap?
13. Optimal GAN discriminator?
14. Why is VLM enrichment much more expensive than embedding?
15. Name two categories where image features rarely move ranking.

<details markdown="1">
<summary>Answers</summary>

1. 196 patch tokens plus one class token, 197.
2. A convolution with kernel size and stride equal to the patch size.
3. Positives are $B$ and negatives are $B^2 - B$; a strongly negative bias starts with near-zero loss on negatives so early gradients are not dominated by them.
4. Temperature 0.07 (logit scale about 14.3), clamped at a logit scale of 100.
5. $\tfrac{1}{2}(\mu^2 + \sigma^2 - \log\sigma^2 - 1)$, summed over dimensions.
6. $\mathcal{N}(\sqrt{\bar\alpha_t}\,x_0, (1-\bar\alpha_t) I)$.
7. $s_\theta(x_t, t) = -\epsilon_\theta(x_t, t)/\sqrt{1-\bar\alpha_t}$.
8. $\tilde\epsilon = \epsilon_\varnothing + w(\epsilon_c - \epsilon_\varnothing)$.
9. Factor 8; $64 \times 64 \times 4$.
10. Inception-v3 2048-d pool features; 50k samples, compared only at equal sample size.
11. 2.5, applied to the clipped cosine $\max(\cos, 0)$.
12. Image and text embeddings occupy separate cones on the sphere, so cross-modal cosines are systematically lower than within-modal ones.
13. $D^*(x) = p_{\text{data}}(x) / (p_{\text{data}}(x) + p_g(x))$.
14. Hundreds of visual tokens through a multi-billion-parameter LLM plus memory-bound autoregressive decoding, versus one encoder pass.
15. Functional categories such as chargers or batteries; warm head items whose id embeddings already memorise content.

</details>

## Preparation notes for candidates

- Derive, on paper and without notes: the ELBO, the DDPM marginal and simple loss, the score identity, and classifier-free guidance from Bayes' rule. These are the four derivations interviewers reach for.
- Implement CLIP and SigLIP losses and fine-tune a small CLIP on a product dataset; measure the modality gap before and after mean-centring.
- Memorise a small set of numbers: tokens per image at common resolutions, FLOPs for ViT-B and ViT-L, the 1B-image embedding cost, storage per vector, VLM prefill cost per item.
- Prepare one story where content features did not help and why; interviewers trust candidates who know the limits.
- Traps: concatenating a raw CLIP vector into a ranker and calling it multimodal; quoting FID across papers; ignoring decode, I/O and version skew; treating generative ads as a model problem rather than a governance problem.
- Related chapters: [Bi-encoders and contrastive learning](./06_bi_encoders_and_contrastive_learning.md), [ANN search and vector indexing](./07_ann_search_and_vector_indexing.md), [CTR prediction](./11_ctr_prediction.md), [LLMs for search and recommendation](./19_llms_for_search_and_recommendation.md), [Efficient inference and serving](./20_efficient_inference_and_serving.md), [Production ML systems](./22_production_ml_systems.md).

## Further reading

- Dosovitskiy et al., 2021, *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale* — the ViT.
- Radford et al., 2021, *Learning Transferable Visual Models From Natural Language Supervision* — CLIP and zero-shot transfer.
- Zhai et al., 2023, *Sigmoid Loss for Language Image Pre-Training* — SigLIP and the chunked loss.
- Jia et al., 2021, *Scaling Up Visual and Vision-Language Representation Learning With Noisy Text Supervision* — ALIGN, noisy data at scale.
- Liang et al., 2022, *Mind the Gap: Understanding the Modality Gap in Multi-modal Contrastive Representation Learning*.
- Li et al., 2023, *BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models* — Q-Former.
- Alayrac et al., 2022, *Flamingo: a Visual Language Model for Few-Shot Learning* — Perceiver resampler and gated cross-attention.
- Liu et al., 2023, *Visual Instruction Tuning* — LLaVA projection design.
- Kingma and Welling, 2014, *Auto-Encoding Variational Bayes* — the VAE and reparameterisation.
- Goodfellow et al., 2014, *Generative Adversarial Nets*.
- Ho et al., 2020, *Denoising Diffusion Probabilistic Models* — the simple loss.
- Song et al., 2021, *Score-Based Generative Modeling through Stochastic Differential Equations* — the SDE and ODE unification.
- Vincent, 2011, *A Connection Between Score Matching and Denoising Autoencoders*.
- Ho and Salimans, 2021, *Classifier-Free Diffusion Guidance*.
- Rombach et al., 2022, *High-Resolution Image Synthesis with Latent Diffusion Models*.
- van den Oord et al., 2017, *Neural Discrete Representation Learning* (VQ-VAE); Esser et al., 2021, *Taming Transformers for High-Resolution Image Synthesis* (VQGAN).
- Heusel et al., 2017, *GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium* — introduces FID.
- Hessel et al., 2021, *CLIPScore: A Reference-free Evaluation Metric for Image Captioning*.
- Liang et al., 2018, *Variational Autoencoders for Collaborative Filtering* — Mult-VAE.
