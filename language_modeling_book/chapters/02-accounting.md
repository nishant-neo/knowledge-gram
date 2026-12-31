# 2. Accounting for training

**Class material:** [Lecture 2: PyTorch and resource accounting](https://cs336.stanford.edu/lectures/?trace=lecture_02).

**Recording checkpoints:** [Named tensor operations around 18:05](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=1085s) and [arithmetic intensity around 40:32](https://www.youtube.com/watch?v=kuYAsz7zspQ&t=2432s).

## Start with shapes

Write the shapes before writing the operation. Let $B$ be the number of sequences, $T$ their length, $d$ the hidden width, and $V$ the vocabulary size. A matrix from width $d$ to $V$ converts a residual stream of shape `[B, T, d]` into logits of shape `[B, T, V]`. It does not mix time positions. Cross-entropy then selects the correct column at each supervised position and normalizes across the vocabulary.

Named-axis notation makes contractions reviewable: `b t d, d v -> b t v` says which dimensions survive and which are summed. Rearrangement and broadcasting are different from contraction. Reshaping may be a view, but a layout that requires a contiguous copy moves real bytes. Confirm the layout and cost rather than inferring them from the new shape.

### Trace one attention contraction

Assume `q` and `k` have axes `[batch, head, token, head_width]` and both sequence lengths are 4. In `b h i d, b h j d -> b h i j`, the shared `d` is reduced, while `i` and `j` remain separate. Those are the query and key positions; using the same index in both places would compute only matched positions, not all query-key pairs. The next contraction, `b h i j, b h j d -> b h i d`, reduces the key positions. The head axes neither disappear nor mix until concatenation and the output projection.

If you compute `q.shape == k.shape` after rearranging, that check won't detect an accidental swap of head and token when the sizes happen to be equal. Use different sizes in unit tests and compare at least one entry with a hand calculation. After transposing, inspect strides: in an original row-major `3 x 4` matrix the next column is one element away and the next row is four away. In its transpose those strides swap. A subsequent flatten can't preserve that transposed element order with a single constant stride, so flattening may allocate and copy.

## Count what the hardware must do

Treat a multiply and an add as two FLOPs. Multiplying an $M\times K$ matrix by a $K\times N$ matrix takes about $2MKN$ FLOPs. With training gradients for both inputs, two more products of comparable cost are needed, for about $6MKN$ total in the simple case.

For a dense Transformer dominated by parameter matrix multiplies, a useful first estimate is $6ND$, with $N$ parameters participating in those multiplies and $D$ training tokens. It is not an exact model FLOP count. It omits, for example, sequence-length-dependent attention work, elementwise operations, and recomputation. For full attention, score and value products add a forward term proportional to $BT^2d$ per layer; whether a causal kernel skips masked work changes the constant. At a fixed token count $BT$, doubling $T$ roughly doubles that attention term while leaving the simple parameter-matmul estimate unchanged.

### Write a forward FLOP ledger

Consider ordinary multihead attention where each of $Q,K,V$ and the output maps width $d$ to width $d$. Across $BT$ positions the four projections cost $8BTd^2$ FLOPs. Ignoring the causal triangle for this estimate, each of the score and value products costs $2BT^2d$, or $4BT^2d$ together. With an MLP containing two matrices and expansion $4d$, its forward cost is $16BTd^2$. The full block's three entries are therefore:

| Term | Forward FLOPs for this block | When it grows |
| --- | ---: | --- |
| Attention projections | $8BTd^2$ | Quadratic in width |
| Attention score and value products | $4BT^2d$ | Quadratic in sequence length |
| Two-matrix MLP | $16BTd^2$ | Quadratic in width; linear in expansion multiplier |

At $T=6d$, the full-square attention products equal the two parameter-matmul terms combined in this toy ledger. With causal skipping, grouped-query projections, a gated MLP, or sparse attention, redo the ledger rather than preserving that crossover. The output vocabulary projection also costs $2BTdV$ per forward pass, independent of the number of layers. A large vocabulary can make that line significant for a shallow model.

## Account for bytes separately

Parameter count is not total training memory. A configuration with BF16 parameters, BF16 gradients, FP32 master weights, and two FP32 Adam moment tensors uses $2+2+4+8=16$ bytes per parameter before activations, temporary buffers, or allocator overhead. Those choices are illustrative, not a property of all Adam implementations. A 1B-parameter model under those assumptions needs 16 decimal GB for training state alone. Activations can dominate at long context; checkpointing trades saved activation memory for extra forward work.

Separate the global batch from the local microbatch. With 8 data-parallel workers, 2 sequences per microbatch, 4 accumulation steps, and 1,024 valid tokens per sequence, an optimizer step consumes 65,536 tokens. If microbatches contain different numbers of valid targets, averaging per-microbatch means gives equal weight to microbatches rather than tokens. Accumulate loss numerators and valid-token counts consistently across microbatches and workers.

### Walk one optimizer step

1. **Forward:** save whatever backward needs; activations can outlive the kernel that creates them.
2. **Backward:** accumulate gradients into parameter buffers. Some saved activations can now be released as their backward operations complete.
3. **Update:** the optimizer reads parameters, gradients, and its own state. AdamW keeps running estimates of gradient and squared-gradient magnitude; bias correction adjusts the initially zero averages. Decoupled weight decay shrinks the weights separately from the adaptive gradient update. Global norm clipping, if used, should apply to the intended accumulated gradient, not to each microbatch independently.
4. **Reset:** clear gradients before the next accumulation cycle. For a resumable comparison, checkpoint optimizer and scheduler state as well as weights, and record the data and random state needed for the promised reproducibility level.

Measure peak memory across the entire step, not immediately after forward. A first optimizer step can allocate moment buffers that weren't present at the previous sample. Compare peak **allocated** tensor memory with **reserved** allocator memory; reserved space can be reused by tensors and is not necessarily a leak.

## Compute-bound or bandwidth-bound?

Arithmetic intensity is operations per byte transferred at a stated memory boundary. A simple roofline bounds sustained throughput by the smaller of peak compute and bandwidth multiplied by intensity. For a hypothetical device with 200 TFLOP/s and 2 TB/s HBM bandwidth, the crossover is 100 FLOPs per byte. A kernel doing 20 FLOPs per byte has a 40 TFLOP/s bandwidth ceiling even if its arithmetic units are capable of much more. The bound is not a prediction: launch latency, occupancy, and non-ideal memory access can lower actual throughput.

**Worked check:** For a square $1024\times1024$ BF16 matmul, suppose each input and the output are transferred once. The FLOP count is about 2.15 billion and traffic is about 6.29 MB, giving about 341 FLOPs/byte. That is an idealized intensity for this accounting boundary. If the tile schedule rereads inputs from HBM, real intensity is lower.

**Worked check:** Eight GPUs each peak at 100 TFLOP/s in the dtype being measured. A measured run processes 40,000 tokens/s and your training estimate is 6 billion FLOPs/token. Estimated model work is 240 TFLOP/s and model FLOP utilization is 30%. This does not imply the remaining 70% is idle. Communication, recomputation, optimizer work, kernel inefficiencies, or an inaccurate model-FLOP estimate can all contribute. Name the exact FLOP convention and device peak before comparing two MFU numbers.

**Before scaling:** Record model parameters, valid tokens per step, measured step time, peak allocated memory, and whether the timing includes data loading and optimizer work. Otherwise two runs with equal “steps per second” can be doing very different amounts of work.

### Same weights, different hardware behavior

Consider the same BF16 weight matrix of shape $4096\times4096$ used for one row or 128 rows. Multiply $[M,4096]$ by $[4096,4096]$, counting a read of each input and a write of the output. For $M=1$, the operation is about 33.6 MFLOPs and the ideal traffic is about 33.6 MB, or almost one FLOP per byte. For $M=128$, the arithmetic grows 128-fold but the weight matrix is still counted once. Under this ideal traffic model the intensity is about 120 FLOPs/byte. Apply the same roofline from this chapter: the one-row case is far below the crossover, while the 128-row case is just above it. This is a reason to batch work, not a promise of proportional speedup.

Now ask where the ideal ledger might break. Repeated reads by different tiles can raise real traffic; a warm cache can lower HBM reads for a small matrix; and launch overhead can dominate the thinnest shape. If your measured throughput contradicts the roofline, first check that your FLOP numerator and bandwidth boundary match. HBM bandwidth and bytes counted in a register-level ledger do not belong on the same chart.

**Implementation check:** For both shapes, time after warmup and keep dtype, accumulation precision, and output allocation policy fixed. Measure each separately before testing a mixed workload. Report both step latency and useful rows per second; a faster time per row does not imply a lower latency for the first row.
