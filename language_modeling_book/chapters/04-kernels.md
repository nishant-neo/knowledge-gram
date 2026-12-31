# 4. Hardware and kernels

**Class material:** [Lecture 5: GPUs and TPUs](https://github.com/stanford-cs336/lectures/blob/main/lecture_05.pdf) and [Lecture 6: Kernels and Triton](https://cs336.stanford.edu/lectures/?trace=lecture_06).

**Recording checkpoints:** [Accelerator fusion and tiling at 44:08](https://www.youtube.com/watch?v=izZba4UA7iY&t=2648s), and Lecture 6 on [occupancy at 11:09](https://www.youtube.com/watch?v=xnDHaNUvHBg&t=669s), [shared-memory banks at 14:21](https://www.youtube.com/watch?v=xnDHaNUvHBg&t=861s), and [Triton at 30:14](https://www.youtube.com/watch?v=xnDHaNUvHBg&t=1814s).

## Follow the bytes

An accelerator has fast arithmetic and several storage levels. Datacenter GPUs typically place a large model and its tensors in HBM, then reuse tiles through caches, shared memory, and registers. Matrix hardware (for example GPU tensor cores or TPU matrix units) rewards large, regular operations with reuse. A GPU organizes many threads into groups and runs other ready groups when one waits; a TPU compiler maps tensor operations to matrix units and on-chip memory. Neither makes a chain of tiny operations or repeated transfers free.

Consider `y = relu(x + bias)`. A separate add kernel writes an intermediate tensor and a separate ReLU kernel reads it back. A fused kernel can read `x` and `bias`, compute both, and write `y` once. The arithmetic barely changes; the byte traffic and launch count do. Conversely, fusing too much can increase register pressure and lower occupancy.

### Build a bandwidth hypothesis before writing a kernel

Ignore the bias traffic for a first estimate (for instance a small, well-reused bias). For a million BF16 elements, the separate kernels read 2 MB of input, write and reread 2 MB of intermediate, and write 2 MB of output. The fused kernel reduces this idealized HBM ledger from 8 MB to 4 MB if the intermediate would otherwise spill all the way to HBM. If it stays in cache, the HBM difference can be smaller while launch savings remain. Benchmark both cold and repeated shapes when the expected deployment repeatedly processes buffers that fit in cache.

Nearby threads reading adjacent addresses can be served by relatively few memory transactions; a strided or misaligned access can increase transactions even when the tensor contains the same number of elements. Contiguous iteration over the short dimension is not automatically fastest when that dimension isn't contiguous in the storage layout. A transpose can improve the next kernel's access, but its own read and write belong in the end-to-end benchmark.

## Tiling in Triton

### Coalescing and bank conflicts are different problems

Coalescing is about how lane addresses turn into global-memory transactions. Shared-memory banking is about whether simultaneous requests compete for the same on-chip bank. Under a simplified model of 32 banks and 32-bit words, word index $i$ maps to bank $i\bmod 32$. If 32 lanes read a row of contiguous words, all banks can serve one word. If they read a column from a row-major tile with pitch 32 words, the indices are $0,32,\ldots,992$: different addresses all hit bank 0. Padding the tile to a pitch of 33 words makes those lane addresses land in separate banks. This example assumes one word per lane and ignores architecture-specific broadcast and transaction behavior; always check what the generated kernel actually does.

Padding uses additional shared memory. Increasing the tile or the number of values held live can reduce the number of blocks that fit on a multiprocessor; spilling registers can introduce additional memory traffic. A useful experiment is to hold shapes fixed, sweep two tile configurations, and check runtime alongside register or shared-memory use. The best setting is not necessarily the one with the highest occupancy: reusing more data per resident block can be worth a lower resident block count.

Think of a kernel as many programs, each owning an output tile. A program computes element offsets from its program ID, loads its slice, operates on a block of values, and stores the result. If the array length is not divisible by the block size, mask the out-of-bounds lanes. A reduction needs a safe neutral value for masked lanes: zero for sum, negative infinity for max.

With matrix multiply, tiles reuse elements in two directions: one loaded tile of $A$ contributes to several output columns, and one tile of $B$ contributes to several output rows. The loop walks the shared dimension and accumulates the partial products. Changing tile size trades reuse against on-chip storage and parallel work. Choose configurations using measured shapes and dtypes rather than one benchmark size.

For one $64\times64$ output tile with a reduction tile of 32, each iteration loads two $64\times32$-sized tiles (one is laid out $32\times64$), about 8 KiB at two bytes per input element. That iteration does $2\cdot64\cdot64\cdot32=262{,}144$ FLOPs. This is 32 FLOPs per input byte **for those tile loads**, without output traffic or cache reuse between programs. A $128\times128$ tile doubles that ratio under the same assumptions, but quadruples accumulator elements and halves the number of blocks in *each* output dimension for the same matrix. On a skinny workload that can leave devices underutilized.

## Why tiled attention can be exact

Materializing the full $T\times T$ score and probability matrices can make long attention expensive in memory traffic. A FlashAttention-style kernel works with blocks of keys and values. For each query, it keeps a running maximum $m$, softmax denominator $\ell$, and unnormalized output vector $a$.

For a new block with scores $s_j$ and values $v_j$, set $m'=\max(m,\max_j s_j)$. Then update:

$$
\ell' = e^{m-m'}\ell + \sum_j e^{s_j-m'},\qquad
a' = e^{m-m'}a + \sum_j e^{s_j-m'}v_j.
$$

Start with zero sums and, after processing all allowed keys, return $a/\ell$. A fully masked block contributes nothing; handle it without computing an indeterminate negative-infinity subtraction. The rescaling puts contributions from old and new blocks under the same maximum before adding. This avoids writing the intermediate attention matrix to HBM; it does not make full attention linear in arithmetic.

**Worked check:** Scores 0 and 1 arrive in separate blocks with scalar values 2 and 4. After the first block, the denominator is 1 and the numerator is 2. When score 1 arrives, the new denominator is $e^{-1}+1$ and the numerator is $2e^{-1}+4$. The result agrees with normalizing both scores together, about 3.46.

### Check an online implementation before porting it

This CPU reference uses scalar values to isolate rescaling. Empty blocks stand for fully masked blocks. A row with no valid keys does not define a softmax; this implementation rejects it rather than silently returning a number.

```python
from math import exp, isclose

def online_weighted_mean(blocks):
    peak, denom, numer = float("-inf"), 0.0, 0.0
    for block in blocks:
        if not block:
            continue
        next_peak = max(peak, max(score for score, _ in block))
        keep = exp(peak - next_peak)
        denom *= keep
        numer *= keep
        for score, value in block:
            weight = exp(score - next_peak)
            denom += weight
            numer += weight * value
        peak = next_peak
    if not denom:
        raise ValueError("softmax requires at least one unmasked score")
    return numer / denom

values = [(1000.0, 2.0), (1001.0, 4.0), (999.0, -1.0)]
weights = [exp(score - 1001.0) for score, _ in values]
reference = sum(w * v for w, (_, v) in zip(weights, values)) / sum(weights)
assert isclose(online_weighted_mean([values]), reference)
assert isclose(online_weighted_mean([[], values[:1], [], values[1:]]), reference)
```

In a real kernel, each query has a vector accumulator and separate running normalization. For causal attention, a tile entirely to the right of a query tile may be skipped; a tile crossing the diagonal needs an elementwise mask. The backward pass can recompute local scores and probabilities rather than storing the full matrix. Test a length that straddles the diagonal *and* is not a multiple of the tile size, as that stresses both masking rules at once.

## Benchmark like you mean it

Warm up to exclude compilation and setup. GPU work is asynchronous, so synchronize around the measured interval or use device events. Compare numerically against a reference, then vary shapes that exercise short, long, and partial tiles. For training kernels, check gradients as well as outputs. Report dtype, device, shapes, repetitions, and whether timing is forward-only. A faster kernel that produces the wrong answer for the last tile is not an optimization.
