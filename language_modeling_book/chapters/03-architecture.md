# 3. Transformer architecture

**Class material:** [Lecture 3: Architectures and hyperparameters](https://github.com/stanford-cs336/lectures/blob/main/lecture_03.pdf) and [Lecture 4: Attention alternatives and mixture of experts](https://github.com/stanford-cs336/lectures/blob/main/lecture_04.pdf).

**Recording checkpoints:** Lecture 3 covers [normalization at 7:27](https://www.youtube.com/watch?v=lVynu4bo1rY&t=447s), [parallel blocks at 27:16](https://www.youtube.com/watch?v=lVynu4bo1rY&t=1636s), and [training stability around 1:08:55](https://www.youtube.com/watch?v=lVynu4bo1rY&t=4135s). Lecture 4 discusses [linear attention at 5:14](https://www.youtube.com/watch?v=cKSwj_qZ8Jg&t=314s), [sparse attention at 22:54](https://www.youtube.com/watch?v=cKSwj_qZ8Jg&t=1374s), [expert routing at 47:30](https://www.youtube.com/watch?v=cKSwj_qZ8Jg&t=2850s), and [MoE training and systems at 58:31](https://www.youtube.com/watch?v=cKSwj_qZ8Jg&t=3511s). The examples below are independent; the links let you check the corresponding classroom discussion.

## Follow a token through the block

The embedding lookup turns an ID into a row of $d$ numbers. Each decoder layer edits that row in two ways: attention reads information from other positions, and the feed-forward network transforms features within each position. The residual stream carries the state across layers. In a pre-norm block, each transform reads a normalized copy but adds its output to the original residual stream:

$$
h' = h + \operatorname{Attention}(\operatorname{Norm}(h)),\qquad
h'' = h' + \operatorname{MLP}(\operatorname{Norm}(h')).
$$

RMSNorm divides by the root mean square of the features (with an epsilon for stability) and learns a scale; unlike LayerNorm it does not subtract the mean. A gated MLP such as SwiGLU forms two expanded projections, applies SiLU to one, multiplies them elementwise, and projects back to width $d$. It uses three dense matrices, so comparing it with a two-matrix MLP at the same expansion width does not match parameter counts.

### Normalization placement changes the path through the network

Strip a block down to one residual sublayer. Pre-norm computes $x+F(N(x))$; post-norm computes $N(x+F(x))$. If the learned branch $F$ outputs zero, the first block passes $x$ through unchanged, while the second passes $N(x)$. In backpropagation, the pre-norm residual addition supplies a direct identity contribution to the Jacobian; the post-norm path takes a normalization derivative even when bypassing $F$. This helps explain why pre-norm can be easier to optimize in deep stacks. It doesn't establish that pre-norm always wins: residual scale can still grow with depth and training settings matter.

The distinction between **serial** and **parallel** blocks is separate. In a serial pre-norm block, the MLP sees the attention-updated residual $h'$. In a parallel block, both sublayers are functions of the incoming residual and their outputs are added to it. The parallel layout can expose more scheduling or fusion opportunities, but its MLP cannot transform a feature introduced by that layer's attention until a later block. To compare the layouts, keep the parameter and token budgets fixed and compare both learning curves and measured step time.

## Query, key, and value

The **query** describes what a position is looking for, a **key** describes what another position can match, and its **value** is the content copied into the mixture. Per head:

$$
\operatorname{Attention}(Q,K,V)=\operatorname{softmax}(QK^\top/\sqrt{d_h}+M)V.
$$

$d_h$ is head width and the mask $M$ is zero for allowed pairs and negative infinity for forbidden pairs. The softmax is row-wise over key positions. Scaling keeps the score variance from growing directly with $d_h$ under a simple independent-coordinate model. Causal attention permits position $i$ to use keys up to and including $i$. Because the labels are shifted, this does not reveal the next token.

Rotary position embeddings (RoPE) rotate pairs of query/key coordinates by position-dependent angles. The dot product then depends on the relative rotation, while the value vectors need not be rotated. A model trained at a short context does not automatically generalize merely because the implementation accepts larger position IDs.

### Work an attention row by hand

Take a width-two head whose query at position 1 is $(1,0)$. Keys at positions 0 and 1 are $(0,1)$ and $(1,0)$, and their values are $(2,0)$ and $(0,4)$. The allowed logits are $0$ and $1/\sqrt{2}$, so their weights are approximately 0.330 and 0.670. The output is about $(0.660,2.679)$. A third key at position 2 could have an enormous raw score and still contributes exactly zero because it is masked before normalization. If you normalize first and zero it afterward without renormalizing, the allowed weights will sum to less than one.

RoPE has a useful algebraic check. In one two-dimensional pair, let $R_i$ rotate by $\theta i$. The score contribution $(R_iq)^\top(R_jk)$ equals $q^\top R_{j-i} k$, since transposing a rotation reverses its angle. This also explains a cache invariant: your decode path must apply position IDs consistent with the positions used when caching the keys. Resetting the new query's position to zero after prefill changes the scores despite perfectly correct cache shapes.

### Stability: first identify which softmax misbehaved

**Attention softmax** normalizes over positions. A few very large query/key dot products can make it effectively one-hot. Log attention score ranges and attention entropy before changing the model; a head with sharply focused attention isn't evidence of instability on its own. Query/key normalization directly controls the magnitude of the vectors entering that softmax. Soft-capping is a different intervention: for example, mapping score $s$ to $c\tanh(s/c)$ limits extreme scores while approximately preserving small scores. Apply the causal mask after such a transform so masked positions remain impossible.

**Vocabulary softmax** normalizes over candidate tokens. Subtracting the maximum in its implementation prevents exponential overflow but doesn't train the raw logits to stay small. For logits $(0,1)$ and $(100,101)$, ordinary cross-entropy and probabilities are identical; the log partition $\log\sum_j e^{z_j}$ differs by 100. An auxiliary z-loss proportional to the squared log partition can discourage drift in that scale. The same form can be applied to **router** logits, which are a third softmax over a different axis. A router z-loss does not directly make expert traffic balanced.

### Size the block before buying compute

For hidden width $d$, head width $d_h$, $H_q$ query heads and $H_{kv}$ KV heads, assume $H_qd_h=d$. Ignoring biases, query and output each use $d^2$ parameters, while key and value each use $dH_{kv}d_h$. The feed-forward part of a gated block with inner width $f$ uses $3df$. To match the parameter count of a two-matrix MLP at inner width $4d$, solve $3df=8d^2$, which gives $f=8d/3$ before rounding for hardware.

At $d=1024$, $H_q=16$, $H_{kv}=4$, $d_h=64$, and $f=2816$, the attention projections contain 2,621,440 parameters and the gated MLP contains 8,650,752. That leaves norms, embeddings, and output heads uncounted. An untied 32,000-token input embedding and output projection add about 65.5 million parameters together, independent of block count. Tying them shares the weights but doesn't eliminate the vocabulary projection compute during the forward pass.

## Change the architecture only for a named cost

| Choice | What changes | Cost or trade-off |
| --- | --- | --- |
| Grouped-query attention | Multiple query heads share each KV head. | Less KV storage and bandwidth; query heads still compute attention. |
| Sliding-window attention | Each position can see only a recent window in that layer. | Less long-sequence work with a matching kernel, but fewer direct long-distance interactions. |
| Recurrent or state-space layers | Carry a compressed state rather than explicitly retaining every past position in that layer. | Different memory and sequence scaling; test tasks requiring exact recall. |
| Mixture of experts (MoE) | A router selects a subset of feed-forward experts per token. | More total parameters without activating all of them; routing, expert imbalance, and communication matter. |

### What linear attention actually rearranges

Softmax attention computes weights using $\exp(q_t^\top k_i)$, then normalizes them over all allowed positions. In a simple **kernel-feature** alternative, replace the similarity by $\phi(q_t)^\top\phi(k_i)$ for a nonnegative feature map $\phi$. The key/value contributions can then be added *before* evaluating the query. For a causal prefix:

$$
S_t=S_{t-1}+\phi(k_t)v_t^\top,\qquad
z_t=z_{t-1}+\phi(k_t),\qquad
y_t=\frac{\phi(q_t)^\top S_t}{\phi(q_t)^\top z_t}.
$$

With feature width $r$ and value width $d_v$, the cache here holds an $r\times d_v$ matrix and an $r$-vector, independent of prefix length. This is exact for the chosen feature kernel, **not** generally exact for softmax attention. For example, take scalar values 6 and 2, key features $(1,0)$ and $(1,1)$, and query features $(1,2)$. The similarity weights are 1 and 3, giving $(6+6)/4=3$. The compact state is $S=(8,2)^\top$ and $z=(2,1)^\top$; querying it gives the same $12/4$.

A sliding window instead keeps exact attention over a fixed neighborhood. A content-selected sparse layer tries to reach useful distant tokens, but the selector and data movement cost time, and an omitted key cannot contribute downstream in that layer. Hybrid stacks keep some full attention layers for direct access to older positions. Compare these choices on both length-swept latency and exact retrieval, such as recovering a randomly chosen earlier key/value pair: a faster architecture that answers from recent tokens alone may score well on ordinary validation text while missing your actual requirement.

For MoE, follow one microbatch: route tokens, dispatch them to the selected experts, run the expert MLPs, and combine their outputs with routing weights. If most tokens choose the same expert, that expert is slow while others wait. A balancing signal, routing diagnostics, and a stated capacity policy matter as much as the advertised top-$k$. Active parameters are not the same as the number of weights that must be stored.

### Diagnose a routing imbalance

For 128 tokens with eight experts and top-2 routing there are 256 token-to-expert assignments, an average of 32 per expert. If one expert receives 70 assignments while another gets 5, increasing the number of experts may make the long tail worse, not better. Decide what happens above capacity: dropping assignments changes the computation, rerouting changes specialization, and processing variable batches can increase the critical-path time. Monitor assignment counts and combine weights separately: an expert can receive many small-weight assignments and still consume most of a device's time.

### Follow two experts from router choice to output

Suppose one token gets probabilities `(0.55, 0.30, 0.15)` over three experts. With top-2 routing and renormalization over selected scores, expert 0 gets weight $0.55/0.85$ and expert 1 gets $0.30/0.85$. If their output vectors are `(2, 0)` and `(0, 4)`, the combined vector is approximately `(1.294, 1.412)`. The unselected expert doesn't run for that token. A router that retains the original weights after selection would instead return `(1.10, 1.20)`, so the choice of normalization changes the block even at identical top-$k$ assignments.

Dispatch reorders tokens by destination expert. Combine must use the **original token index** and routing weight, and it must add contributions if a token appears twice. A useful unit test gives the two experts different constant outputs, shuffles the dispatch order, and checks that every combined row is unchanged. For distributed runs, report maximum per-expert load and bytes transferred alongside average active FLOPs. A router can have the same theoretical FLOP count across two runs while one run waits on a single overloaded device.

One illustrative top-1 balancing objective multiplies each expert's hard assignment fraction $f_i$ by its mean soft router probability $p_i$, sums across experts, and scales by the number of experts. Uniform routing gives 1. With two experts, $f=(0.9,0.1)$ and $p=(0.8,0.2)$ give $2(0.72+0.02)=1.48$. This supplies a training signal through the soft probabilities even though top-1 counts are discrete. A different approach is to adjust per-expert biases used for selection based on observed load. These methods affect assignment and specialization differently; check task performance, traffic skew, and dropped assignments rather than tuning to the auxiliary scalar alone.

For a recurrence-shaped alternative, a simple illustration is $s_t=A_ts_{t-1}+b_t$. It summarizes previous inputs in the state rather than keeping a separate KV pair per position. If the update has an associative composition law, training can use a parallel scan instead of a naive serial loop; decode still updates the state one step at a time. This is an illustration of the memory/compute trade-off, not a claim that every alternative uses this recurrence. Compare with full attention on a synthetic exact-retrieval task as well as average language loss: a compact state can be efficient and still struggle to preserve a particular detail over a long span.

**Worked check:** At width 1024 with 16 query heads, each head has width 64. Reducing the KV head count from 16 to 4 reduces stored K and V elements by fourfold, with four query heads sharing each pair of projections. It does not reduce the number of query heads or imply a fourfold end-to-end speedup.

**Debugging order:** Check mask orientation and output shapes, test a tiny attention input by hand, and try to overfit a single training batch. Once shape and data-path errors are ruled out, compare initialization, learning rate, width, depth, and other hyperparameters using a matched training budget.
