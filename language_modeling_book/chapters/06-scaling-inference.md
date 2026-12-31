# 6. Scaling and inference

**Class material:** [Lecture 9: Scaling laws](https://github.com/stanford-cs336/lectures/blob/main/lecture_09.pdf), [Lecture 10: Inference](https://cs336.stanford.edu/lectures/?trace=lecture_10), and [Lecture 11: Scaling laws](https://github.com/stanford-cs336/lectures/blob/main/lecture_11.pdf).

**Recording checkpoints:** [Batch size and learning rate around 41:30](https://www.youtube.com/watch?v=Q15rhEWZPQ4&t=2490s), inference on [arithmetic intensity at 14:23](https://www.youtube.com/watch?v=EfM546A79aM&t=863s) and [KV caching at 20:34](https://www.youtube.com/watch?v=EfM546A79aM&t=1234s), and the [second scaling lecture](https://www.youtube.com/watch?v=vTfEyOyzV9E).

## Use scaling laws to choose an experiment

If models improve with size and data, what should you buy with a fixed training budget? An illustrative family of empirical fits separates a loss floor and the penalties for not enough model or data:

$$
L(N,D)=L_\infty+A N^{-\alpha}+B D^{-\beta}.
$$

$N$ is parameter count, $D$ is training tokens, and $A,B,\alpha,\beta$ are positive fitted coefficients for the tested setup. It is not a universal law of intelligence. Data mix, tokenizer, architecture, optimizer and context length all affect what the fit means.

Approximate training compute by $C=kND$. Substituting $D=C/(kN)$ leaves one decreasing term and one increasing term:

$$
L(N)=L_\infty + A N^{-\alpha} + B(kN/C)^\beta.
$$

At the minimum, differentiating with respect to $\log N$ gives $\alpha A N^{-\alpha}=\beta B D^{-\beta}$. In this model, the compute-optimal exponents for $N$ and $D$ are $\beta/(\alpha+\beta)$ and $\alpha/(\alpha+\beta)$ respectively. Equal exponents give a square-root rule: quadrupling compute doubles both model size and training tokens. It does **not** say to train every model on a fixed tokens-to-parameter ratio regardless of the fit.

To test the prescription, train several model sizes and token budgets, keeping tokenizer and comparable evaluation fixed. At each compute budget compare the loss over model sizes, or fit across the grid and hold out the largest budget for a sanity check. Treat a failed or under-tuned small run as evidence about that recipe, not automatic evidence for a new exponent. The best pretraining loss per FLOP may not give the lowest serving cost: a smaller model trained longer can be preferable when every generated token has a price.

### An equal-compute sweep you can do on paper

Measure model size and token count in chosen base units. Suppose $ND=16$ in those units and the fitted excess loss is $1/N+4/D$. Compare three allocations:

| Model size $N$ | Tokens $D$ | Model penalty | Data penalty | Excess loss |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 1 | 0.25 | 1.25 |
| 2 | 8 | 0.5 | 0.5 | 1 |
| 4 | 4 | 0.25 | 1 | 1.25 |

Equal exponents do not imply equal $N$ and $D$ in their original units: the coefficients matter. Here the optimum is $N=2,D=8$. In a real sweep, choose candidates around a plausible minimum and repeat the nearest runs with extra seeds if their differences are small. Plot held-out loss versus model size at each fixed budget; a minimum at the edge means you need a wider sweep, not that the edge is optimal.

A practical fitting problem: the irreducible floor and exponents can compensate for one another over a narrow budget range. A curve can fit the small runs beautifully while making poor predictions far outside them. Report the fit range and held-out prediction error, compare alternative allocations at your target, and plan a pilot before spending the full budget. Also say whether “tokens” counts repeats: a fit with ample fresh data may not transfer to repeated passes through a smaller corpus.

### Separate the training schedule from the compute budget

Two candidates can have the same estimated FLOPs and still have very different optimizer histories. At 1 billion tokens, a global batch of 250,000 tokens gives 4,000 steps; a batch of 1 million gives 1,000. A 500-step warmup now consumes half the run rather than one eighth. If the larger-batch candidate loses, you have not isolated batch size: the fraction spent warming up changed too. Keep track of schedule coordinates in both tokens and steps, and compare candidates with plausible learning rates and schedule lengths rather than assuming a recipe tuned for one will transfer.

One diagnostic grid crosses compute budget with model size; for each point record valid tokens, step count, and held-out loss at matched fractions of that run's budget. Do not equate loss measured early in a long schedule with the final loss of a short schedule at the same token count. The short run might already have decayed to a much smaller learning rate. If the goal is to transfer hyperparameters, explicitly hold out a larger configuration and compare recipe predictions there.

## Inference has two different shapes

* **Prefill:** process the input prompt in parallel and write its keys and values. Long prompts require substantial attention work. Time to first token includes prefill and any queueing.
* **Decode:** process new tokens iteratively. For each new query you can reuse previous keys and values instead of running the prompt again. At low batch size, reading weights and the KV cache can dominate. Measure time per output token separately from total throughput.

For $L$ layers, batch $B$, sequence length $T$, $H_{kv}$ KV heads of width $d_h$, and $s$ bytes per element, ideal KV cache bytes are:

$$
2L B T H_{kv} d_h s .
$$

The leading two counts keys and values. Paging metadata, fragmentation, and transient scratch space are not included. With 32 layers, batch 1, 4,096 positions, 8 KV heads, head width 128, and BF16, this gives 512 MiB. A batch of 8 equally long sequences uses 4 GiB under the same assumptions, before weights and overhead.

### Why caching changes computation but does not remove attention

For a prompt `a b c`, prefill computes and stores three K/V pairs per layer. When the sampled token `d` is sent back to the model, each layer computes `d`'s query, key, and value, then attends over `a b c d`. It stores one new pair. The old positions do not need to be recomputed because causality means their hidden states cannot depend on `d`. The new query still reads the allowed old K/V. For full attention, this is linear in current context length per new token, not constant. A correctness test compares the final-position logits of an ordinary forward on `a b c d` with a prefill-and-decode run at the same positions and dtype.

With fixed 16-token pages, two active requests of lengths 17 and 31 occupy four pages altogether: 64 slots for 48 useful positions. The wastes are 15 and 1 slots at their tails. Paging reduces the need to reserve the maximum allowed length up front, not the need to budget already allocated tail space. If requests have identical cached prefixes, sharing immutable prefix pages can save memory. A shared last page needs an ownership policy before either request appends divergent tokens.

### Put a lower bound on decode time

Say a low-batch decode step must stream 14 decimal GB of weights from HBM at 2 TB/s. The weight traffic alone would take at least 7 ms under those assumptions. If the step generates one token for each of eight requests, the aggregate bound is about 1,143 tokens/s from weight traffic alone, not 1,143 tokens/s per request. Add KV reads, arithmetic, scheduling, and less-than-peak memory bandwidth before predicting actual service rates. As context grows, KV traffic may take over even if quantization has made the weights cheap to read.

**Worked serving comparison:** Using the 512 MiB cache from above, suppose all of that cache is read once per sequence per new-token step. With eight 4K contexts that adds 4 GiB per step; at 32K it adds 32 GiB. If weights are streamed once per step, the long-context batch can read more KV than weights even though the number of requests is unchanged. Check this hypothesis with a sweep over batch *and* context length. If the latency curve steepens with context only after raising batch, quantizing weights alone may not address that high-load regime.

## Improving throughput can hurt latency

Continuous batching can replace completed requests without waiting for the longest request in a fixed batch. Paging the KV cache in blocks avoids having to pre-allocate a single maximum-length region for every request. Weight quantization reduces weight traffic; it doesn't necessarily reduce KV traffic unless the cache itself is quantized. Speculative decoding proposes multiple tokens with a smaller or cheaper draft mechanism and verifies them with the target model; the gain depends on acceptance and draft overhead. A correct stochastic scheme needs the acceptance and correction rules, not just “take the draft when the tokens agree.”

For one speculative position, suppose the draft distribution $q$ over `(A, B)` is `(0.75, 0.25)` and the target distribution $p$ is `(0.50, 0.50)`. Accept a proposed token $x$ with probability $\min(1,p(x)/q(x))$. Accepted mass is 0.50 for `A` and 0.25 for `B`. The remaining mass is 0.25 and the positive residual $p-q$ lies entirely on `B`. Sampling from that residual on rejection yields the target `(0.50, 0.50)` overall. When extending this procedure to several draft positions, the probabilities are conditional on the prefix and verification stops at the first rejection. Measure accepted tokens per target pass, not just the raw acceptance percentage.

**Check:** You increase batch size and total tokens per second improves, but time to first token deteriorates. Is that a contradiction? **No.** The system is using hardware more efficiently while individual requests may wait longer. Compare at the same prompt and output length distribution and report time-to-first-token and inter-token latency percentiles together with aggregate throughput.
