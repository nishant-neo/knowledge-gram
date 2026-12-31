# 8. Post-training and multimodality

**Class material:** [Lecture 15: Mid/post-training, SFT and RLHF](https://github.com/stanford-cs336/lectures/blob/main/lecture_15.pdf), [Lecture 16: Reinforcement learning with verifiable rewards](https://github.com/stanford-cs336/lectures/blob/main/lecture_16.pdf), and [Lecture 17: Alignment and multimodality](https://cs336.stanford.edu/lectures/?trace=lecture_17).

**Recording checkpoints:** [Distillation around 4:34](https://www.youtube.com/watch?v=2oH6PWPrYFo&t=274s), [rollouts around 4:44](https://www.youtube.com/watch?v=dIFAi87Ws4E&t=284s), and [contrastive image/text training at 4:20](https://www.youtube.com/watch?v=26FtD08ZpOU&t=260s).

## Start with the difference in supervision

Pretraining teaches a model to predict the continuation of a large corpus. Mid-training typically continues training on a selected or reshaped mixture before specialized post-training; the name is not a standardized boundary between objectives. Post-training changes which answers a model tends to produce in response to a prompt. Three common signals answer different questions:

| Signal | Example input | What it rewards |
| --- | --- | --- |
| Supervised fine-tuning (SFT) | Prompt and one demonstrated answer | Higher probability of the demonstration's target tokens |
| Preference data | Prompt, preferred response, less preferred response | A better relative score for the preferred output |
| Verifiable reward | Prompt plus a rule to score a sampled answer | Producing outputs that pass the verifier |

SFT still uses next-token loss, but its label mask can target only assistant tokens. If prompt and padding positions are not meant to train the model, exclude them from both the numerator and denominator. Match the training chat template at evaluation; a wrong role marker can look like a model regression. In a multi-turn transcript, be explicit about whether to supervise every assistant reply or just the final one.

### Construct and inspect the SFT labels

Imagine the serialized sequence is `[USER, Q, ASSISTANT, A, B, END]`, where `Q` is a question token and `A,B` are answer tokens. If you supervise the answer and end marker but not the role markers, the prediction positions are:

| Input position's token | Next token | Included in loss? |
| --- | --- | --- |
| `USER` | `Q` | No |
| `Q` | `ASSISTANT` | No |
| `ASSISTANT` | `A` | Yes |
| `A` | `B` | Yes |
| `B` | `END` | Yes |

The `ASSISTANT` token is an unsupervised input, yet the logit at that position predicts a supervised label. Masking according to input token IDs rather than shifted label positions can erase exactly that first answer target. Prompt tokens should remain visible to the answer; excluding their labels from the loss does not remove them from the attention context. Before training, decode a few examples and print their supervised spans, including a truncation case. A truncated example with zero supervised labels doesn't provide a gradient; count and handle it explicitly.

### Distillation can supervise a sequence or a distribution

With sequence distillation, sample responses from a teacher and treat them as SFT demonstrations. This works even if the teacher exposes only text. With compatible vocabularies and teacher logits, distributions can also supervise individual positions on a shared prefix. Suppose the teacher assigns $(0.6,0.3,0.1)$ to three tokens and a student assigns $(0.4,0.4,0.2)$. Cross-entropy against the full teacher distribution gives the student logit gradient $(-0.2,0.1,0.1)$; training on only the teacher's top token gives $(-0.6,0.4,0.2)$. The full distribution tells the student the second choice is more plausible than the third. Hard-target supervision cannot preserve that in a single example, though samples can carry that information in aggregate.

Teacher generations are not verified answers. Hold teacher, prompts, and student starting point fixed when comparing demonstration selection rules; otherwise you cannot tell whether the gain came from the teacher, the prompts, or filtering. Measure whether the student inherits wrong refusals, incorrect answers, or excessive length as well as desirable behavior.

## Preference learning and RLHF

A common RLHF pipeline collects comparisons, fits a reward model, then uses reinforcement learning to increase expected reward under the policy while limiting drift from a reference model. With reward scores $r_w,r_l$ for the preferred and other answer, one pairwise likelihood is $\sigma(r_w-r_l)$. Adding the same constant to both scores does not change it. The model learns relative preferences, not an absolute unit of helpfulness.

The RL stage samples answers and observes reward after generation. A policy gradient increases the log-probability of output tokens when their sampled trajectory has positive advantage relative to a baseline. A KL penalty or other reference constraint can limit excessive divergence; it does not prevent all reward hacking. A separate held-out assessment matters because the model can exploit the reward model rather than improve the intended behavior.

Direct Preference Optimization (DPO) is an alternative that trains on fixed preferred/rejected pairs without an explicit reward-model-plus-rollout loop. Its comparison uses how much the policy changes the chosen versus rejected log-probability relative to a reference. It still inherits limitations of the preference data. A pairwise label that mainly rewards longer answers can teach verbosity rather than correctness.

### Compute the relative margin rather than comparing raw scores

Let $\ell_w$ and $\ell_l$ be the policy's summed log-probabilities for the preferred and rejected completions, conditioning on the same prompt. Let $\ell_w^0,\ell_l^0$ denote the frozen reference scores. A DPO-style loss on a pair is:

$$
-\log \sigma\big(\beta[(\ell_w-\ell_w^0)-(\ell_l-\ell_l^0)]\big).
$$

If policy scores are $(-4,-6)$ and reference scores are $(-5,-6)$, the policy margin is 2 but the **change** in margin is 1. At $\beta=1$ the loss is about 0.313. If the policy equals the reference it starts at $\log 2$ for the pair, even if the reference already likes the preferred answer more. Score only completion targets and use the same formatting for the policy and reference. Track absolute preferred log-probability as well as the margin: the margin can improve while the probability of *both* answers falls, provided the rejected answer falls more.

## RL with verifiable rewards

For arithmetic or other tasks with a reliable check, a verifier can score rollouts without human comparisons for each answer. A basic loop samples answers, parses them or runs the check, estimates an advantage, and updates the policy. Group-based methods can compare several completions for the same prompt; this lowers dependence on a separate value model but does not solve scarce successes or a broken verifier.

**Worked example.** Four outputs for a prompt get rewards `1, 0, 0, 1`. With mean reward as a simple baseline, their centered advantages are `0.5, -0.5, -0.5, 0.5` before normalization or clipping. If all four fail, these centered advantages are all zero. For that group the relative reward supplies no learning direction; inspect sampler difficulty and verification failures before interpreting the plateau as a learning-rate problem.

A verifier that only accepts exact formatting may mostly reward formatting. One that accepts too many outputs can produce impressive training curves without useful reasoning. Track parse rate, reward accuracy on audited examples, held-out accuracy and output length. Passing a correct-answer check is not evidence that every explanatory step is sound.

### Why rollouts change the engineering problem

For one prompt $x$ and sampled answer $y$, its sequence log-probability is the sum of $\log \pi_\theta(y_t\mid x,y_{<t})$. For fixed reward $R(y)$, the score-function identity gives a policy-gradient term proportional to $(R(y)-b)\nabla_\theta\log\pi_\theta(y\mid x)$, with an action-independent baseline $b$ in the basic derivation. Positive advantage moves the sampled answer up; negative advantage moves it down. There is no gradient through a string parser. Group-relative methods instead estimate the relative signal from the sampled group; the exact normalization and treatment of ties depend on the objective.

A rollout collection produced by the old policy is becoming stale as you update. A probability ratio compares the current policy with the policy that generated the samples, not necessarily with the frozen reference used to measure KL drift. A PPO-style clipped surrogate limits the incentive to move that ratio far from one; it does not guarantee a hard bound on the update or KL. Log policy version, prompt version, sampled token IDs, reward, and the old log-probabilities you need for the chosen objective. Otherwise it is easy to compute a ratio against the wrong checkpoint or omit part of a completion.

Separate throughput for rollout generation from throughput for updates. Long completions can dominate generation cost and may get more weight if your implementation sums token contributions without the intended reduction. Bucket results by response length and prompt difficulty. If training reward rises while the proportion of groups with all correct answers grows, those groups can provide little relative learning signal even though they still consume rollout time.

## Multimodality is a data and interface problem too

A vision-language model can map image patches through an encoder and projector to embeddings the language model can consume. Other designs keep the encoder outputs separate and expose them through cross-attention. With embedding concatenation, visual tokens use context and attention budget; with cross-attention, the adapter's interface and layers determine when the model can use the image. Inputs such as images can inform text generation without making pixels language-model target tokens.

Pairing image and text at scale can teach broad associations, while multimodal instruction examples teach the response format and when to attend to visual evidence. For an image question, compare performance with the real image, a blank image, and a mismatched image. If scores hardly change, text priors or dataset leakage may be doing the work. Test OCR, counting, grounding and text-only regression separately rather than hiding them in a single average.

### Contrastive alignment is not visual instruction tuning

For a batch of matched image/caption pairs, a CLIP-style objective scores every image against every caption, then uses a softmax in each direction to make the matched pair stand out. Suppose an image scores 2 against its own caption and 1 against one distractor. That row assigns about 0.731 probability to the correct match before the column-direction term is included. Adding another distractor with score 1 lowers that row probability to about 0.576 even though the positive score has not changed. The other batch entries are part of the task. Two captions that accurately describe the same scene can be false negatives if only the original pair counts as positive.

SigLIP instead uses pairwise sigmoid terms to distinguish positive and negative image/text pairs. Adding a pair introduces a term rather than changing the softmax denominator of all existing pairs. Negative selection and weighting still matter. Either objective can align encoders for retrieval without training the model to produce a grounded answer. For that, a visual instruction example supplies an image, a prompt, and answer targets. Keep retrieval and answer generation evaluations separate so you know which objective improved which behavior.

For a concrete budget, a $224\times224$ image split into nonoverlapping $16\times16$ patches yields $14^2=196$ visual positions before any pooling or extra tokens. A $448\times448$ image yields 784, four times as many at the same patch size. If there are also 256 text positions and all positions enter a dense attention stack, sequence length grows from 452 to 1,040, and the full-square pair count grows by about $5.3\times$. Actual cost depends on the attention pattern and how many visual features are passed through. Test whether the extra resolution helps on small-text or fine-detail questions rather than paying the higher cost everywhere by default.

**Final check:** A model beats its SFT baseline on an in-distribution verifier but loses on a held-out test. Look for verifier shortcuts, changed decoding settings, training/evaluation leakage and per-slice regressions before concluding that more RL is needed.
