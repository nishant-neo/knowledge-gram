---
title: "22 - Fused Attention in Triton"
tags: [triton, attention, flashattention, softmax, autograd]
---

# 22. Fused attention in Triton

[Contents](../README.md) | [Previous](./21_triton_advanced_patterns.md) | [Next](./23_fused_optimizers.md)

## From online softmax to a fused attention kernel

A single query in attention produces one score for each key. **Softmax** exponentiates those scores and divides by their sum, giving weights that add to one; the output is a weighted average of the corresponding values. The straightforward implementation writes out all the scores and weights so that later operations can read them. **Fused attention** keeps that work inside the kernel: it computes scores in small blocks and accumulates the average without writing either full matrix to device memory.

The hard part is that the denominator depends on *all* the keys. [Chapter 17](./17_triton_fusion_and_normalization.md#online-softmax-and-attention-a-route-beyond-whole-row-tiles) gave us the missing tool: combine blocks after putting their sums on the same numerical scale. We'll follow one query row by hand, check the algorithm in PyTorch, and carry the same state into Triton. Then we'll see which pieces the backward pass can reconstruct and what a fair comparison with a built-in kernel looks like.

The order of recommendations does not change because this kernel is famous. For standard softmax attention, use `torch.nn.functional.scaled_dot_product_attention` (SDPA, see [chapter 12](./12_inference_attention_and_quantization.md#124-sdpa-preserve-the-mathematics-and-mask-semantics)) first. For score modifications and structured masks, try FlexAttention next ([see below](#prefer-sdpa-and-flexattention-before-a-custom-kernel)). Write your own kernel to learn the algorithm, or when a measured requirement falls outside what those paths support.

> **Compatibility boundary.** APIs were checked against PyTorch 2.15.0 and Triton 3.9.0. All code in this chapter was executed on CPU, with Triton kernels run under `TRITON_INTERPRET=1`. None of it was run on a GPU, and no performance was measured.

Notation: `B` is batch size, `H` the number of heads, `N_q` and `N_k` the query and key lengths (`N` when equal), `d` the head dimension, and `scale` the softmax scale, usually `1/sqrt(d)`. For one (batch, head) pair:

$$
S=\mathrm{scale}\cdot QK^\top,\qquad
P=\operatorname{softmax}_{\mathrm{row}}(S+M),\qquad
O=PV,
$$

where `M` is 0 at allowed positions and `-inf` at masked ones. Dropout is out of scope here; [chapter 21](./21_triton_advanced_patterns.md#randomness-inside-kernels) shows the counter-based randomness a fused dropout would need.

## The cost model: what materialization costs

A direct implementation **materializes** `S` and `P`: it stores all their entries in `(N_q, N_k)` matrices for every (batch, head), so storage is quadratic when query and key lengths grow together. Doubling both lengths quadruples the number of score entries, even though the number of output rows only doubles. Eager PyTorch also moves these matrices through device memory several times: the score matmul writes `S`, scaling, masking, and softmax read and write it, and the value matmul reads `P`. In training, autograd also keeps `P`, or an equivalent, alive until that layer's backward pass runs.

The tiled algorithm instead saves **log-sum-exp (LSE)**, one number per query row: the log of the sum of unshifted exponential scores. You'll see below how that number lets backward reconstruct a weight without keeping the weight matrix.

Arithmetic is the same for both approaches. `QK^T` costs `2*N_q*N_k*d` FLOPs and `PV` the same, so a non-causal forward pass costs `4*B*H*N_q*N_k*d` FLOPs. With a causal mask and `N_q = N_k = N`, only `N(N+1)/2` pairs are valid, and the usual convention halves the count. The FlashAttention-2 paper uses this convention and counts backward as 2.5 times forward: five matrix products instead of two, including recomputing `S`.

Exponentials, maxima, and row sums are not counted, but they are not free. The FlashAttention-2 paper cites an A100's 312 TFLOP/s of FP16 matmul throughput against 19.5 TFLOP/s of non-matmul FP32 work. That gap is why the algorithm below keeps non-matmul work in its inner loop to a minimum.

This standard-library calculation uses a **hypothetical** training shape:

<!-- book-test: stdlib -->
```python
GiB = 2**30
b, h, n, d, fp16 = 8, 16, 8192, 128, 2  # hypothetical training shape
score_bytes = b * h * n * n * fp16  # one (N, N) matrix per (batch, head)
print(f"S or P materialized in FP16: {score_bytes / GiB:.0f} GiB each")
print(f"write S, read S, write P, read P: {4 * score_bytes / GiB:.0f} GiB")
print(f"Q, K, V, and O together: {4 * b * h * n * d * fp16 / GiB:.0f} GiB")
print(f"FP32 LSE saved for backward: {b * h * n * 4 / 2**20:.0f} MiB")
flops = 4 * b * h * n * n * d
print(f"forward: {flops / 1e12:.2f} TFLOP non-causal, {flops / 2e12:.2f} causal")
for block_m in (64, 128, 256):
    kv_stream = (n // block_m) * 2 * b * h * n * d * fp16  # no cache reuse
    print(f"BLOCK_M={block_m}: K/V streamed {kv_stream / GiB:.0f} GiB, "
          f"{2 * block_m // fp16} FLOP per streamed byte")
```

It prints 16 GiB for each materialized score matrix, compared with 1 GiB for `Q`, `K`, `V`, and `O` together and 4 MiB for the per-row log-sum-exp (LSE) that the streaming algorithm saves instead of `P`. That capacity saving is unconditional.

The traffic saving is more nuanced. A streaming kernel keeps one `(BLOCK_M, d)` query tile on chip and streams key/value tiles past it. Without cache reuse, every query block reads all of `K` and `V`, so K/V traffic is about `(N_q/BLOCK_M) * 2 * N_k * d` elements per head. If on-chip memory holds `M` elements, `BLOCK_M` can grow in proportion to `M/d`, which gives the FlashAttention paper's bound of $O(N^2d^2/M)$ device-memory accesses, against $\Omega(Nd+N^2)$ for standard attention. The paper also proves that no exact attention algorithm can asymptotically improve on this over all on-chip memory sizes.

The last loop makes the dependence concrete. With `d = 128`, `BLOCK_M = 64` streams as many bytes as the four-pass minimum for materialized attention, while `BLOCK_M = 128` halves them, before counting eager code's extra passes. Programs for the same head may also share K/V tiles through the L2 cache, so measured DRAM traffic may be lower than this no-reuse estimate. Treat that as a hypothesis to check with a profiler ([chapter 19](./19_triton_debugging_and_profiling.md)).

Per K/V tile, a program performs `4*BLOCK_M*BLOCK_N*d` FLOPs after loading `2*BLOCK_N*d` elements: `2*BLOCK_M/element_size` FLOP per byte, or `BLOCK_M` for FP16. This is [chapter 18](./18_triton_matmul_and_tuning.md#reuse-is-the-central-idea)'s reuse argument again. A larger query tile raises reuse, but its `(BLOCK_M, d)` FP32 accumulator consumes registers.

## Deriving the FlashAttention-2 forward recurrence

Try two one-key blocks for a single query with scalar values. The first score is `0`, with value `3`; the second is `ln(2)`, with value `9`. If each block measures its exponential relative to *its own* maximum, both weights look like `1`. **Predict:** Is the result their simple average, `6`?

**Check:** The unshifted weights are `1` and `2`, so the result is `(3 + 2·9) / 3 = 7`. Shift both scores by the new maximum, `ln(2)`, and the same calculation is `(0.5·3 + 9) / (0.5 + 1) = 7`. The first block's accumulated numerator **and** denominator must both shrink by `0.5`.

The **recurrence** is the rule for updating those running totals. Fix one query row and write $s_j$ for its scaled, masked scores. Let $J_{\le t}$ be all keys seen in the first $t$ blocks. After each block, keep the maximum $m$, the shifted weight sum $\ell$ (denominator), and the shifted weighted value sum $\tilde o$ (numerator):

$$
m^{(t)}=\max_{j\in J_{\le t}} s_j,\qquad
\ell^{(t)}=\sum_{j\in J_{\le t}} e^{s_j-m^{(t)}},\qquad
\tilde o^{(t)}=\sum_{j\in J_{\le t}} e^{s_j-m^{(t)}}v_j .
$$

For block $t+1$, compute a new maximum and a correction factor:

$$
m^{(t+1)}=\max\Bigl(m^{(t)},\ \max_{j\in J_{t+1}} s_j\Bigr),\qquad
\alpha=e^{m^{(t)}-m^{(t+1)}},
$$

$$
\ell^{(t+1)}=\alpha\,\ell^{(t)}+\sum_{j\in J_{t+1}} e^{s_j-m^{(t+1)}},\qquad
\tilde o^{(t+1)}=\alpha\,\tilde o^{(t)}+\sum_{j\in J_{t+1}} e^{s_j-m^{(t+1)}}v_j .
$$

The invariant holds by induction, because $\alpha\,e^{s_j-m^{(t)}}=e^{s_j-m^{(t+1)}}$ rescales every old term to the new maximum. After the final block $T$:

$$
o=\tilde o^{(T)}/\ell^{(T)},\qquad
\mathrm{LSE}=m^{(T)}+\log\ell^{(T)}=\log\sum_j e^{s_j}.
$$

Every exponent is at most zero, so nothing overflows, and $0\le\alpha\le1$. The result is exact attention, not an approximation, but its summation order differs from a materialized softmax. Expect agreement within floating-point tolerance, not bitwise equality.

For a `(BLOCK_M, d)` query tile, `m` and `l` become vectors of length `BLOCK_M`, `o~` becomes a `(BLOCK_M, d)` accumulator, and `alpha` broadcasts across the head dimension. The block sum $\sum_j e^{s_j-m}v_j$ is the matrix product `P_tile @ V_tile`, so the loop stays matmul-heavy.

Relative to the original FlashAttention, FlashAttention-2 makes four changes:

- It divides the unnormalized `o~` by `l` once at the end, instead of renormalizing at every step.
- It saves only LSE for backward, instead of both `m` and `l`.
- It parallelizes over query blocks as well as batch and heads. The paper credits Triton's tutorial with first using this outer-query, inner-key loop order.
- It splits the query tile, not the keys, across warps, so warps need not combine partial outputs through shared memory. In Triton, the compiler makes this last decision.

### Base-2 exponentials

Because $e^x=2^{x\log_2 e}$, multiply the softmax scale by $\log_2 e$ once. With $s'=s\log_2 e$ and $m'=m\log_2 e$, $2^{s'-m'}=e^{s-m}$, so `l` is unchanged and the natural-log LSE is $(m'+\log_2\ell)\ln 2$.

On NVIDIA GPUs, for example, fast exponentials are built from a base-2 hardware approximation plus a multiply. Folding the constant into the scale removes that multiply for every score, as the official tutorial does. The rewrite is exact in real arithmetic and changes floating-point rounding only slightly.

### Negative infinity and fully masked rows

Masked scores are `-inf`, and $e^{-\infty}=0$ removes them from both sums, provided the running maximum is finite. Imagine masking the first block in our two-key example. **Predict:** What should the second block return? **Check:** Only its value `9` should remain. But a row whose keys have all been masked *so far* still has maximum `-inf`; naively subtracting it gives `-inf - (-inf) = NaN`, which poisons `l` and `o~` permanently. Two defenses are common:

- **A safe maximum.** Subtract 0 instead of `m` while `m == -inf`. Masked scores then give $e^{-\infty-0}=0$, `alpha` is 0, and `l` and `o~` stay exactly 0. This chapter's code uses this defense.
- **A large finite fill** such as `-1.0e6`, which the official tutorial uses on its causal diagonal block. It avoids NaN, but a row with no valid key then averages the masked values uniformly. That is acceptable there only because every causal row sees its own position.

At the end, `l == 0` identifies a fully masked row, and you must choose an output policy. This chapter returns zeros and `LSE = -inf`. SDPA in the tested CPU build also returned zeros for such a row, but its documentation does not promise this, so specify and test your own policy. In backward, `exp(S - LSE)` for such a row is NaN or infinite, so recomputed probabilities must be masked explicitly.

## A tiled reference in PyTorch

Before writing Triton, check the algorithm itself. This **standalone example** implements the recurrence block by block with CPU PyTorch. It is deliberately slow, so that every intermediate can be printed and compared.

The tests cross causal and non-causal masking, equal and unequal lengths, lengths that are not block multiples, blocks from `1x1` to larger than the sequence, and natural versus base-2 exponentials. A final case with two fully masked query rows exercises the empty-row policy.

```python
import math

import torch
import torch.nn.functional as F

LOG2E = 1.0 / math.log(2.0)
NEG_INF = float("-inf")


def tiled_attention_forward(
    q, k, v, *, causal=False, allowed=None, scale=None,
    block_m=16, block_n=16, use_exp2=False,
):
    """FlashAttention-2 forward recurrence with PyTorch tensor operations.

    q is (..., Nq, d); k and v are (..., Nk, d) and (..., Nk, dv).
    `allowed` is an optional Boolean mask broadcastable to (..., Nq, Nk)
    with SDPA's convention (True may attend). `causal` uses upper-left
    alignment like SDPA's is_causal. Returns (out, lse) where lse is the
    natural-log log-sum-exp of the scaled, masked scores. Fully masked rows
    return zeros and lse = -inf.
    """
    n_q, n_k = q.shape[-2], k.shape[-2]
    scale = 1.0 / math.sqrt(q.shape[-1]) if scale is None else scale
    # Base-2 variant: fold log2(e) into the scale and use exp2 throughout.
    score_scale = scale * LOG2E if use_exp2 else scale
    exp = torch.exp2 if use_exp2 else torch.exp
    log = torch.log2 if use_exp2 else torch.log
    lead = q.shape[:-2]
    out = q.new_empty(lead + (n_q, v.shape[-1]))
    lse = q.new_empty(lead + (n_q,))
    for m0 in range(0, n_q, block_m):
        rows = torch.arange(m0, min(m0 + block_m, n_q))
        q_blk = q[..., m0:m0 + block_m, :]
        m_i = q.new_full(lead + (len(rows),), NEG_INF)
        l_i = q.new_zeros(lead + (len(rows),))
        acc = q.new_zeros(lead + (len(rows), v.shape[-1]))
        # Upper-left causal: keys at or after m0 + block_m are never visible.
        n_end = min(n_k, m0 + block_m) if causal else n_k
        for n0 in range(0, n_end, block_n):
            cols = torch.arange(n0, min(n0 + block_n, n_k))
            s = (q_blk @ k[..., n0:n0 + block_n, :].transpose(-2, -1))
            s = s * score_scale
            ok = torch.ones(len(rows), len(cols), dtype=torch.bool)
            if causal:
                ok = cols[None, :] <= rows[:, None]
            if allowed is not None:
                ok = ok & allowed[..., m0:m0 + block_m, n0:n0 + block_n]
            s = s.masked_fill(~ok, NEG_INF)
            m_new = torch.maximum(m_i, s.amax(dim=-1))
            # Guard: a row with no valid key so far keeps m = -inf.
            m_safe = torch.where(m_new == NEG_INF, 0.0, m_new)
            p = exp(s - m_safe[..., None])
            alpha = exp(m_i - m_safe)
            l_i = alpha * l_i + p.sum(dim=-1)
            acc = alpha[..., None] * acc + p @ v[..., n0:n0 + block_n, :]
            m_i = m_new
        empty = l_i == 0
        l_safe = torch.where(empty, 1.0, l_i)
        out[..., m0:m0 + block_m, :] = acc / l_safe[..., None]
        row_lse = m_i + log(l_safe)
        if use_exp2:
            row_lse = row_lse / LOG2E
        lse[..., m0:m0 + block_m] = torch.where(empty, NEG_INF, row_lse)
    return out, lse


def naive_attention(q, k, v, *, causal=False, allowed=None, scale=None):
    scale = 1.0 / math.sqrt(q.shape[-1]) if scale is None else scale
    s = (q @ k.transpose(-2, -1)) * scale
    ok = torch.ones(s.shape[-2:], dtype=torch.bool)
    if causal:
        ok = torch.ones_like(ok).tril()
    if allowed is not None:
        ok = ok & allowed
    s = s.masked_fill(~ok, NEG_INF)
    return s.softmax(dim=-1) @ v, torch.logsumexp(s, dim=-1)


if __name__ == "__main__":
    torch.manual_seed(22)
    f64 = dict(dtype=torch.float64)
    cases = [(1, 1, 8), (7, 7, 8), (33, 33, 16), (50, 50, 16), (13, 41, 8),
             (41, 13, 8)]
    for n_q, n_k, d in cases:
        q = torch.randn(2, 3, n_q, d, **f64)
        k = torch.randn(2, 3, n_k, d, **f64)
        v = torch.randn(2, 3, n_k, d, **f64)
        for causal in (False, True):
            ref_out, ref_lse = naive_attention(q, k, v, causal=causal)
            sdpa = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
            torch.testing.assert_close(ref_out, sdpa)
            for bm, bn in ((1, 1), (4, 8), (16, 16), (5, 3), (64, 64)):
                for use_exp2 in (False, True):
                    out, lse = tiled_attention_forward(
                        q, k, v, causal=causal, block_m=bm, block_n=bn,
                        use_exp2=use_exp2,
                    )
                    torch.testing.assert_close(out, sdpa)
                    torch.testing.assert_close(lse, ref_lse)
    # Arbitrary Boolean mask with two fully masked query rows.
    q, k, v = (torch.randn(2, 3, 19, 8, **f64) for _ in range(3))
    allowed = torch.rand(2, 3, 19, 19) > 0.6
    allowed[0, 1, 4] = False
    allowed[1, 2, 17] = False
    out, lse = tiled_attention_forward(q, k, v, allowed=allowed, block_m=8,
                                       block_n=8)
    some = allowed.any(dim=-1)
    sdpa = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
    torch.testing.assert_close(out[some], sdpa[some])
    torch.testing.assert_close(lse[some], naive_attention(
        q, k, v, allowed=allowed)[1][some])
    assert torch.all(out[~some] == 0) and torch.all(lse[~some] == NEG_INF)
    print("Tiled forward reference matches naive attention and SDPA.")
```

The reference already contains the kernel's control decisions: the `n_end` bound is causal block skipping, `m_safe` is the empty-row guard, and the final division is the delayed normalization. The comparisons run in FP64, so any disagreement is a logic error, not rounding noise. To watch the rescaling, print `m_i`, `l_i`, and `alpha` for one row with `block_n=1`.

## A standalone Triton forward kernel

### Ownership and causal phases

Program `(pid_m, pid_bh)` owns output rows `[pid_m*BLOCK_M, (pid_m+1)*BLOCK_M)` of one (batch, head) pair. It is the only writer of those rows and their LSE values, so no atomics are required. The grid is `(cdiv(N_q, BLOCK_M), B*H)`. On CUDA, the second grid axis is limited to 65,535 programs, so the wrapper rejects larger `B*H` rather than failing at launch.

Causal masking uses the same upper-left alignment as SDPA's `is_causal=True`: query `i` may attend key `j` only when `j <= i`. For a tile containing queries 2 and 3, both may see keys 0 and 1, but only query 3 may see key 3. Both must ignore keys 4 onward. A whole block can therefore be skipped in the last region, while the middle region still needs per-element decisions. For a query tile starting at `lo = pid_m*BLOCK_M`, the three ranges are:

| Key range | Relationship to every row in the tile | Work |
| --- | --- | --- |
| `[0, lo)` | Strictly earlier than every row | Phase 1: key-length mask only |
| `[lo, lo + BLOCK_M)` | Diagonal band | Phase 2: elementwise `j <= i` mask |
| `[lo + BLOCK_M, N_k)` | Later than every row | Skipped; never loaded |

Each phase's range is clipped to `N_k`. Phase 2 steps by `BLOCK_N`, so `BLOCK_M` must be a multiple of `BLOCK_N`; exercise 3 shows what breaks otherwise. The non-causal kernel runs a single phase over `[0, N_k)`.

### Masks, precision, and layout

- **Query tail.** Rows at or beyond `N_q` load zeros and are never stored.
- **Key tail.** Keys at or beyond `N_k` must receive score `-inf`. Loading them as zero is not enough, because a zero key yields the legitimate score 0. `V` must be loaded with a mask too: a zero probability times an unmasked garbage value can still be NaN.
- **Mask placement.** For clarity, this kernel evaluates the key-length mask in every iteration. Production kernels often peel the final partial block, or require padded lengths, to keep tail logic out of the inner loop.
- **Precision.** Both dots accumulate in FP32, and `m`, `l`, and LSE are FP32. The probability tile is cast to the input dtype before the `P @ V` product, as in the official tutorial. With FP16 or BF16 inputs this rounds probabilities to 11 or 8 significant bits, a deliberate trade for tensor-core throughput that the test tolerances reflect.
- **FP32 inputs.** On GPUs with tensor cores, `tl.dot` defaults to TF32 for FP32 operands. These kernels pass `input_precision="ieee"` so that FP32 remains a high-precision correctness configuration. The option is ignored for FP16 and BF16 operands.
- **Indices.** Batch, head, and row offsets are cast to 64 bits before being multiplied by strides, because `B*H*N*d` can exceed $2^{31}$.
- **Head dimension.** `HEAD_DIM` is a `tl.constexpr` in `{16, 32, 64, 128}`. `tl.arange` needs a power-of-two extent, and `tl.dot` needs dimensions of at least 16. A head dimension such as 80 needs a padded `d` tile with a `d` mask.
- **Layout.** Inputs may have arbitrary strides, because `(B, N, H, d)` projections are commonly viewed as `(B, H, N, d)` without a copy. Outputs are contiguous, and LSE is a contiguous FP32 `(B, H, N_q)` tensor of natural logarithms.

This **standalone example** follows the book's interpreter-compatible convention. Save it as `flash_fwd.py`; the backward and benchmark scripts import it. On a GPU it needs a target that supports `tl.dot` for the tested tile sizes. Under `TRITON_INTERPRET=1` it runs on CPU.

```python
import math
import os
from contextlib import nullcontext

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
DEVICE = torch.device("cpu" if INTERPRET else "cuda")
HEAD_DIMS = (16, 32, 64, 128)
DTYPES = (torch.float16, torch.bfloat16, torch.float32)
# The Triton 3.9.0 interpreter computes BF16 tl.dot incorrectly; check BF16 on GPU.
TEST_DTYPES = (torch.float16, torch.float32) if INTERPRET else DTYPES


def _device_guard(tensor: torch.Tensor):
    return torch.cuda.device(tensor.device) if tensor.is_cuda else nullcontext()


@triton.jit
def _fwd_inner(
    acc, l_i, m_i, q, k_base, v_base,
    stride_kn, stride_kd, stride_vn, stride_vd,
    offs_m, offs_d, lo, hi, n_keys, qk_scale,
    BLOCK_N: tl.constexpr, ON_DIAGONAL: tl.constexpr,
):
    for start_n in range(lo, hi, BLOCK_N):
        offs_n = (start_n + tl.arange(0, BLOCK_N)).to(tl.int64)
        key_ok = offs_n < n_keys
        k_t = tl.load(  # (HEAD_DIM, BLOCK_N): K loaded transposed
            k_base + offs_n[None, :] * stride_kn + offs_d[:, None] * stride_kd,
            mask=key_ok[None, :], other=0.0,
        )
        s = tl.dot(q, k_t, input_precision="ieee") * qk_scale  # base-2 logits
        valid = key_ok[None, :]
        if ON_DIAGONAL:
            valid = valid & (offs_n[None, :] <= offs_m[:, None])
        s = tl.where(valid, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.math.exp2(s - m_safe[:, None])
        alpha = tl.math.exp2(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        v = tl.load(
            v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd,
            mask=key_ok[:, None], other=0.0,
        )
        acc = tl.dot(p.to(v.dtype), v, acc * alpha[:, None], input_precision="ieee")
        m_i = m_new
    return acc, l_i, m_i


@triton.jit
def _attn_fwd(
    Q, K, V, O, LSE, sm_scale,
    stride_qz, stride_qh, stride_qm, stride_qd,
    stride_kz, stride_kh, stride_kn, stride_kd,
    stride_vz, stride_vh, stride_vn, stride_vd,
    stride_oz, stride_oh, stride_om, stride_od,
    H, N_Q, N_K,
    HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    CAUSAL: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1).to(tl.int64)
    off_z = off_hz // H
    off_h = off_hz % H
    q_base = Q + off_z * stride_qz + off_h * stride_qh
    k_base = K + off_z * stride_kz + off_h * stride_kh
    v_base = V + off_z * stride_vz + off_h * stride_vh
    o_base = O + off_z * stride_oz + off_h * stride_oh

    offs_m = (start_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    offs_d = tl.arange(0, HEAD_DIM).to(tl.int64)
    row_ok = offs_m < N_Q
    q = tl.load(  # loaded once, reused for every K/V block
        q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd,
        mask=row_ok[:, None], other=0.0,
    )
    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    qk_scale = sm_scale * 1.4426950408889634  # fold log2(e) into the scale

    if CAUSAL:
        diag = start_m * BLOCK_M
        # Phase 1: key blocks strictly left of the diagonal need no causal mask.
        acc, l_i, m_i = _fwd_inner(
            acc, l_i, m_i, q, k_base, v_base,
            stride_kn, stride_kd, stride_vn, stride_vd,
            offs_m, offs_d, 0, tl.minimum(diag, N_K), N_K, qk_scale,
            BLOCK_N, False,
        )
        # Phase 2: the diagonal band; blocks to its right are skipped.
        acc, l_i, m_i = _fwd_inner(
            acc, l_i, m_i, q, k_base, v_base,
            stride_kn, stride_kd, stride_vn, stride_vd,
            offs_m, offs_d, diag, tl.minimum(diag + BLOCK_M, N_K), N_K,
            qk_scale, BLOCK_N, True,
        )
    else:
        acc, l_i, m_i = _fwd_inner(
            acc, l_i, m_i, q, k_base, v_base,
            stride_kn, stride_kd, stride_vn, stride_vd,
            offs_m, offs_d, 0, N_K, N_K, qk_scale, BLOCK_N, False,
        )

    empty = l_i == 0.0  # no valid key: zero output, LSE = -inf
    l_safe = tl.where(empty, 1.0, l_i)
    out = acc / l_safe[:, None]
    lse = tl.where(empty, float("-inf"), (m_i + tl.math.log2(l_safe)) * 0.6931471805599453)
    tl.store(
        o_base + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od,
        out.to(O.dtype.element_ty), mask=row_ok[:, None],
    )
    tl.store(LSE + off_hz * N_Q + offs_m, lse, mask=row_ok)


def _check_inputs(q, k, v):
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("Expected (batch, heads, seq, head_dim) tensors.")
    if q.dtype not in DTYPES or not q.dtype == k.dtype == v.dtype:
        raise TypeError("q, k, v must share dtype float16, bfloat16, or float32.")
    if q.device.type != DEVICE.type or not q.device == k.device == v.device:
        raise ValueError(f"q, k, v must share one {DEVICE.type} device.")
    b, h, _, d = q.shape
    if k.shape != v.shape or k.shape[:2] != (b, h) or k.shape[3] != d:
        raise ValueError("k and v must be (batch, heads, n_k, head_dim) like q.")
    if d not in HEAD_DIMS:
        raise ValueError(f"head_dim must be one of {HEAD_DIMS}.")
    if b * h > 65535:
        raise ValueError("batch * heads exceeds this launch grid's axis-1 limit.")


def _flash_forward(q, k, v, causal, sm_scale, block_m=64, block_n=32):
    _check_inputs(q, k, v)
    if block_m % block_n or block_n < 16 or block_n & (block_n - 1):
        raise ValueError("Blocks must be powers of two >= 16, block_m % block_n == 0.")
    if not math.isfinite(sm_scale) or sm_scale <= 0:
        raise ValueError("sm_scale must be finite and positive.")
    b, h, n_q, d = q.shape
    n_k = k.shape[2]
    out = torch.empty((b, h, n_q, d), device=q.device, dtype=q.dtype)
    lse = torch.empty((b, h, n_q), device=q.device, dtype=torch.float32)
    if out.numel() == 0:
        return out, lse
    if n_k == 0:  # every row is fully masked
        return out.zero_(), lse.fill_(float("-inf"))
    grid = (triton.cdiv(n_q, block_m), b * h)
    with _device_guard(q):
        _attn_fwd[grid](
            q, k, v, out, lse, sm_scale,
            *q.stride(), *k.stride(), *v.stride(), *out.stride(),
            h, n_q, n_k,
            HEAD_DIM=d, BLOCK_M=block_m, BLOCK_N=block_n, CAUSAL=causal,
            num_warps=4, num_stages=2,
        )
    return out, lse


def attention_forward(q, k, v, *, causal=False, sm_scale=None,
                      block_m=64, block_n=32):
    """Forward-only fused attention. Returns (out, lse); lse is FP32, natural log."""
    if any(t.requires_grad for t in (q, k, v)):
        raise ValueError("Forward-only; use the autograd wrapper for training.")
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(q.shape[-1])
    return _flash_forward(q, k, v, bool(causal), float(sm_scale), block_m, block_n)


def _reference(q, k, v, causal, sm_scale):
    q, k, v = (t.detach().cpu().double() for t in (q, k, v))
    out = F.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=sm_scale)
    s = (q @ k.transpose(-2, -1)) * sm_scale
    if causal:
        keep = torch.ones(s.shape[-2:], dtype=torch.bool).tril()
        s = s.masked_fill(~keep, float("-inf"))
    return out, torch.logsumexp(s, dim=-1)


if __name__ == "__main__":
    if not INTERPRET and not torch.cuda.is_available():
        raise RuntimeError(
            "Run on a supported CUDA/ROCm GPU, or set TRITON_INTERPRET=1 for a CPU logic check."
        )
    torch.manual_seed(22)
    tol = {torch.float32: 1e-4, torch.float16: 5e-3, torch.bfloat16: 3e-2}
    shapes = [  # (batch, heads, n_q, n_k, head_dim)
        (1, 1, 1, 1, 16), (2, 3, 37, 37, 16), (1, 2, 64, 64, 32),
        (1, 2, 45, 17, 16), (2, 1, 17, 45, 64),
    ]
    for dtype in TEST_DTYPES:
        for b, h, n_q, n_k, d in shapes:
            q = torch.randn(b, h, n_q, d, device=DEVICE, dtype=dtype)
            k = torch.randn(b, h, n_k, d, device=DEVICE, dtype=dtype)
            v = torch.randn(b, h, n_k, d, device=DEVICE, dtype=dtype)
            for causal in (False, True):
                for block_m, block_n in ((16, 16), (32, 16)):
                    scale = 0.5 / math.sqrt(d)
                    out, lse = attention_forward(
                        q, k, v, causal=causal, sm_scale=scale,
                        block_m=block_m, block_n=block_n,
                    )
                    ref_out, ref_lse = _reference(q, k, v, causal, scale)
                    t = tol[dtype]
                    torch.testing.assert_close(out.cpu().double(), ref_out, rtol=t, atol=t)
                    torch.testing.assert_close(lse.cpu().double(), ref_lse, rtol=1e-4, atol=1e-4)
    # (batch, seq, heads, dim) storage viewed as (batch, heads, seq, dim): strided input.
    x = torch.randn(3, 2, 41, 3, 32, device=DEVICE).transpose(2, 3)
    out, _ = attention_forward(x[0], x[1], x[2], causal=True, block_m=32, block_n=16)
    ref_out, _ = _reference(x[0], x[1], x[2], True, 1.0 / math.sqrt(32))
    torch.testing.assert_close(out.cpu().double(), ref_out, rtol=1e-4, atol=1e-4)
    # Host-handled edge cases: no queries, and no keys at all.
    empty_q = torch.randn(1, 2, 0, 16, device=DEVICE)
    assert attention_forward(empty_q, torch.randn(1, 2, 5, 16, device=DEVICE),
                             torch.randn(1, 2, 5, 16, device=DEVICE))[0].shape == empty_q.shape
    none_k = torch.randn(1, 2, 0, 16, device=DEVICE)
    out, lse = attention_forward(torch.randn(1, 2, 3, 16, device=DEVICE), none_k, none_k)
    assert torch.all(out == 0) and torch.all(lse == float("-inf"))
    print("Fused attention forward matches FP64 SDPA (causal and non-causal).")
```

The checks cover a single token, a length of 37 (not a multiple of any block), `N_q > N_k` and `N_q < N_k` under causal alignment, `BLOCK_M > BLOCK_N`, a strided view of `(B, N, H, d)` storage, and host-handled empty inputs. Each output and LSE is compared with FP64 SDPA and `logsumexp`.

Under `TRITON_INTERPRET=1`, the script checks FP32 and FP16. In the tested Triton 3.9.0 interpreter, BF16 loads, stores, and casts behaved correctly, but `tl.dot` on BF16 operands returned wrong values. BF16 is therefore checked only on a GPU, and its tolerances are untested starting points. The interpreter validates indexing, masks, phase boundaries, the recurrence, and dtype handling with NumPy semantics. It does **not** validate GPU code generation, register or shared-memory limits, tensor-core rounding, scheduling, or performance. The causal phases are most worth checking this way, because a mistake there can still produce plausible numbers.

## Backward: recomputation instead of storage

A forward pass can finish without ever storing the matrix of probabilities, but several gradient formulas still need those probabilities. Given saved LSE and a freshly computed score, `exp(score - LSE)` reconstructs its forward probability for a valid key. For the two-key example, `LSE = ln(3)`, and the second probability is `exp(ln(2) - ln(3)) = 2/3`. The alternative is to keep every probability until backward. This is the memory-for-compute trade the gradients below exploit.

### Deriving the gradients

For one head, `O = P V`, `P = softmax(S)` row-wise, and `S = scale * Q K^T`. Given the upstream gradient `dO`:

$$
dV=P^\top dO,\qquad dP=dO\,V^\top .
$$

The softmax Jacobian for row $i$ gives $dS_{ij}=P_{ij}\bigl(dP_{ij}-\sum_k P_{ik}dP_{ik}\bigr)$. The inner sum simplifies because $dP_{ik}=dO_i\cdot v_k$:

$$
\sum_k P_{ik}\,dP_{ik}=dO_i\cdot\sum_k P_{ik}v_k=dO_i\cdot O_i=:D_i .
$$

So `D = rowsum(dO * O)` is an $O(Nd)$ computation instead of an $O(N^2)$ one, and:

$$
dS=P\circ(dP-D),\qquad
dQ=\mathrm{scale}\cdot dS\,K,\qquad
dK=\mathrm{scale}\cdot dS^\top Q .
$$

Masked entries have $P_{ij}=0$ and contribute nothing. `P` is never stored: each tile is rebuilt as $P_{ij}=\exp(S_{ij}-\mathrm{LSE}_i)$ from the saved LSE, so forward saves only `Q`, `K`, `V`, `O`, and LSE. The price is one recomputed `QK^T` per tile, hence the factor of 2.5: five matrix products (`S`, `dV`, `dP`, `dQ`, `dK`) against forward's two.

A frequent bug lives at the boundary between passes. If forward stores a base-2 LSE, as the official tutorial does, but backward assumes natural logarithms, the forward test passes and every gradient is wrong. This chapter stores the natural-log LSE and converts it explicitly in backward.

### Choosing who owns each reduction

`dK_j` and `dV_j` are sums over query rows, while `dQ_i` is a sum over key blocks. No single ownership map makes both reductions local:

```mermaid
flowchart LR
    F["Forward: one program per query block<br/>loops over K/V blocks<br/>writes O and LSE"] --> D["D = rowsum(dO * O)"]
    D --> KV["dK/dV pass: one program per K/V block<br/>loops over query blocks<br/>owns dK_j and dV_j"]
    D --> Q["dQ pass: one program per query block<br/>loops over K/V blocks<br/>owns dQ_i"]
```

The options trade arithmetic against determinism:

1. **KV-block-major with atomic `dQ`.** The FlashAttention-2 paper parallelizes backward over K/V blocks and accumulates `dQ` with atomic adds: five matmuls, one pass. The order of floating-point additions then depends on scheduling, so results are not bitwise reproducible. It also needs a zero-initialized FP32 `dQ` buffer and usually a conversion pass for FP16/BF16 output.
2. **Separate `dQ` pass.** A query-block-major kernel recomputes `S`, `P`, and `dP` and owns `dQ_i` outright. It costs two extra matmuls (seven in total) but is deterministic and atomic-free. This chapter uses this option.
3. **One launch, two roles.** In the official tutorial's backward kernel, each program computes `dK/dV` for one K/V block and then `dQ` for one query block. The arithmetic matches option 2 in a single launch.

PyTorch's `torch.use_deterministic_algorithms` cannot see inside your kernel. If you choose atomics, document the nondeterminism, and consider raising an error when `torch.are_deterministic_algorithms_enabled()` is true. [Chapter 21](./21_triton_advanced_patterns.md#atomics-shared-ownership-at-a-price) discusses atomics' general obligations.

### A tiled backward reference

This **standalone example** checks the formulas with CPU PyTorch in FP64, against autograd through naive attention. Its loop order is KV-block-major. The `dq[...] +=` line is exactly the cross-program reduction that needs atomics or a separate pass on a GPU.

```python
import math

import torch

NEG_INF = float("-inf")


def naive_attention(q, k, v, *, causal=False, scale=None):
    s = (q @ k.transpose(-2, -1)) * scale
    if causal:
        ok = torch.ones(s.shape[-2:], dtype=torch.bool).tril()
        s = s.masked_fill(~ok, NEG_INF)
    return s.softmax(dim=-1) @ v, torch.logsumexp(s, dim=-1)


def tiled_attention_backward(
    q, k, v, out, lse, d_out, *, causal=False, scale=None,
    block_m=16, block_n=16,
):
    """FlashAttention-2 backward, KV-block-major, with P rebuilt from LSE."""
    n_q, n_k = q.shape[-2], k.shape[-2]
    delta = (d_out * out).sum(dim=-1)  # D_i = rowsum(dO * O)
    dq, dk, dv = torch.zeros_like(q), torch.zeros_like(k), torch.zeros_like(v)
    for n0 in range(0, n_k, block_n):  # this "program" owns dK/dV rows
        cols = torch.arange(n0, min(n0 + block_n, n_k))
        k_blk, v_blk = k[..., n0:n0 + block_n, :], v[..., n0:n0 + block_n, :]
        dk_acc, dv_acc = torch.zeros_like(k_blk), torch.zeros_like(v_blk)
        # Upper-left causal: query blocks ending before n0 never see this block.
        m_start = (n0 // block_m) * block_m if causal else 0
        for m0 in range(m_start, n_q, block_m):
            rows = torch.arange(m0, min(m0 + block_m, n_q))
            q_blk = q[..., m0:m0 + block_m, :]
            do_blk = d_out[..., m0:m0 + block_m, :]
            s = (q_blk @ k_blk.transpose(-2, -1)) * scale
            p = torch.exp(s - lse[..., m0:m0 + block_m, None])
            if causal:
                p = p.masked_fill(cols[None, :] > rows[:, None], 0.0)
            dv_acc += p.transpose(-2, -1) @ do_blk           # dV = P^T dO
            dp = do_blk @ v_blk.transpose(-2, -1)            # dP = dO V^T
            ds = p * (dp - delta[..., m0:m0 + block_m, None])  # dS
            dk_acc += (ds.transpose(-2, -1) @ q_blk) * scale  # dK = dS^T Q
            # dQ needs a sum over KV blocks: atomics or a separate pass on GPU.
            dq[..., m0:m0 + block_m, :] += (ds @ k_blk) * scale
        dk[..., n0:n0 + block_n, :] = dk_acc
        dv[..., n0:n0 + block_n, :] = dv_acc
    return dq, dk, dv


if __name__ == "__main__":
    torch.manual_seed(22)
    for n_q, n_k, d in ((1, 1, 4), (9, 9, 8), (37, 37, 16), (13, 29, 8),
                        (29, 13, 8)):
        scale = 1.0 / math.sqrt(d)
        q, k, v = (
            torch.randn(2, 3, n, d, dtype=torch.float64, requires_grad=True)
            for n in (n_q, n_k, n_k)
        )
        d_out = torch.randn(2, 3, n_q, d, dtype=torch.float64)
        for causal in (False, True):
            out, lse = naive_attention(q, k, v, causal=causal, scale=scale)
            expected = torch.autograd.grad(out, (q, k, v), d_out)
            for bm, bn in ((4, 4), (16, 8), (5, 7)):
                actual = tiled_attention_backward(
                    q.detach(), k.detach(), v.detach(), out.detach(),
                    lse.detach(), d_out, causal=causal, scale=scale,
                    block_m=bm, block_n=bn,
                )
                for got, want in zip(actual, expected):
                    torch.testing.assert_close(got, want)
    print("Tiled backward reference matches autograd.")
```

### Triton backward and an autograd wrapper

The next **standalone example** is a second file. Save it as `flash_attention.py` next to `flash_fwd.py`, which it imports. It adds two Triton kernels and an `autograd.Function`:

- `D` is computed in FP32 with PyTorch operations; the official tutorial uses a small preprocessing kernel instead.
- `_bwd_dkdv` has one program per K/V block. It loops over the visible query blocks, rebuilds `P^T` from LSE, accumulates `dV += P^T dO` and `dK += dS^T Q` in FP32, and writes each block once. In causal mode it starts at the first query block that can see its keys.
- `_bwd_dq` has one program per query block, loops over the visible K/V blocks, and owns `dQ` outright.
- Backward makes all five inputs contiguous, so one stride set serves `Q`, `dO`, and `dQ` and another serves `K`, `V`, `dK`, and `dV`. `.contiguous()` is free for contiguous tensors and a full copy otherwise; count that copy in benchmarks.
- `@once_differentiable` makes double backward fail loudly instead of returning wrong second derivatives.

[Chapter 20](./20_triton_backward_and_custom_ops.md) covers the general `autograd.Function` contract and registration through `torch.library` (for example `torch.library.triton_op`), the recommended route to an operator that composes with `torch.compile` and other PyTorch subsystems. This wrapper is deliberately unregistered.

```python
import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from flash_fwd import DEVICE, INTERPRET, TEST_DTYPES, _device_guard, _flash_forward


@triton.jit
def _bwd_dkdv(
    Q, K, V, DO, LSE, DELTA, DK, DV, sm_scale,
    stride_qz, stride_qh, stride_qm, stride_qd,  # shared by Q, DO
    stride_kz, stride_kh, stride_kn, stride_kd,  # shared by K, V, DK, DV
    H, N_Q, N_K,
    HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    CAUSAL: tl.constexpr,
):
    start_n = tl.program_id(0) * BLOCK_N
    off_hz = tl.program_id(1).to(tl.int64)
    q_off = (off_hz // H) * stride_qz + (off_hz % H) * stride_qh
    k_off = (off_hz // H) * stride_kz + (off_hz % H) * stride_kh
    offs_n = (start_n + tl.arange(0, BLOCK_N)).to(tl.int64)
    offs_d = tl.arange(0, HEAD_DIM).to(tl.int64)
    key_ok = offs_n < N_K
    kv_offsets = offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd
    k = tl.load(K + k_off + kv_offsets, mask=key_ok[:, None], other=0.0)
    v = tl.load(V + k_off + kv_offsets, mask=key_ok[:, None], other=0.0)
    dk = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
    qk_scale = sm_scale * 1.4426950408889634
    lo = 0
    if CAUSAL:  # query blocks that end before start_n cannot see this block
        lo = (start_n // BLOCK_M) * BLOCK_M
    for start_m in range(lo, N_Q, BLOCK_M):
        offs_m = (start_m + tl.arange(0, BLOCK_M)).to(tl.int64)
        row_ok = offs_m < N_Q
        q_offsets = offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
        q = tl.load(Q + q_off + q_offsets, mask=row_ok[:, None], other=0.0)
        do = tl.load(DO + q_off + q_offsets, mask=row_ok[:, None], other=0.0)
        lse2 = tl.load(LSE + off_hz * N_Q + offs_m, mask=row_ok, other=0.0) * 1.4426950408889634
        delta = tl.load(DELTA + off_hz * N_Q + offs_m, mask=row_ok, other=0.0)
        s_t = tl.dot(k, tl.trans(q), input_precision="ieee") * qk_scale  # S^T, base 2: (BLOCK_N, BLOCK_M)
        valid = key_ok[:, None] & row_ok[None, :]
        if CAUSAL:
            valid = valid & (offs_n[:, None] <= offs_m[None, :])
        p_t = tl.where(valid, tl.math.exp2(s_t - lse2[None, :]), 0.0)  # P^T from LSE
        dv = tl.dot(p_t.to(do.dtype), do, dv, input_precision="ieee")  # dV += P^T dO
        dp_t = tl.dot(v, tl.trans(do), input_precision="ieee")  # dP^T = V dO^T
        ds_t = p_t * (dp_t - delta[None, :])  # dS^T = P^T * (dP^T - D)
        dk = tl.dot(ds_t.to(q.dtype), q, dk, input_precision="ieee")  # dK += dS^T Q  (scale applied below)
    tl.store(DK + k_off + kv_offsets, (dk * sm_scale).to(DK.dtype.element_ty), mask=key_ok[:, None])
    tl.store(DV + k_off + kv_offsets, dv.to(DV.dtype.element_ty), mask=key_ok[:, None])


@triton.jit
def _bwd_dq(
    Q, K, V, DO, LSE, DELTA, DQ, sm_scale,
    stride_qz, stride_qh, stride_qm, stride_qd,  # shared by Q, DO, DQ
    stride_kz, stride_kh, stride_kn, stride_kd,  # shared by K, V
    H, N_Q, N_K,
    HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    CAUSAL: tl.constexpr,
):
    start_m = tl.program_id(0) * BLOCK_M
    off_hz = tl.program_id(1).to(tl.int64)
    q_off = (off_hz // H) * stride_qz + (off_hz % H) * stride_qh
    k_off = (off_hz // H) * stride_kz + (off_hz % H) * stride_kh
    offs_m = (start_m + tl.arange(0, BLOCK_M)).to(tl.int64)
    offs_d = tl.arange(0, HEAD_DIM).to(tl.int64)
    row_ok = offs_m < N_Q
    q_offsets = offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
    q = tl.load(Q + q_off + q_offsets, mask=row_ok[:, None], other=0.0)
    do = tl.load(DO + q_off + q_offsets, mask=row_ok[:, None], other=0.0)
    lse2 = tl.load(LSE + off_hz * N_Q + offs_m, mask=row_ok, other=0.0) * 1.4426950408889634
    delta = tl.load(DELTA + off_hz * N_Q + offs_m, mask=row_ok, other=0.0)
    dq = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    qk_scale = sm_scale * 1.4426950408889634
    hi = N_K
    if CAUSAL:  # key blocks right of the diagonal band contribute nothing
        hi = tl.minimum(start_m + BLOCK_M, N_K)
    for start_n in range(0, hi, BLOCK_N):
        offs_n = (start_n + tl.arange(0, BLOCK_N)).to(tl.int64)
        key_ok = offs_n < N_K
        kv_offsets = offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd
        k = tl.load(K + k_off + kv_offsets, mask=key_ok[:, None], other=0.0)
        v = tl.load(V + k_off + kv_offsets, mask=key_ok[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k), input_precision="ieee") * qk_scale
        valid = row_ok[:, None] & key_ok[None, :]
        if CAUSAL:
            valid = valid & (offs_n[None, :] <= offs_m[:, None])
        p = tl.where(valid, tl.math.exp2(s - lse2[:, None]), 0.0)
        dp = tl.dot(do, tl.trans(v), input_precision="ieee")
        ds = p * (dp - delta[:, None])
        dq = tl.dot(ds.to(k.dtype), k, dq, input_precision="ieee")  # dQ += dS K  (scale applied below)
    tl.store(DQ + q_off + q_offsets, (dq * sm_scale).to(DQ.dtype.element_ty), mask=row_ok[:, None])


def _flash_backward(q, k, v, out, lse, d_out, causal, sm_scale,
                    block_m=32, block_n=32):
    # One stride set for Q-like and one for K-like tensors: normalize layouts.
    q, k, v, out, d_out = (t.contiguous() for t in (q, k, v, out, d_out))
    dq, dk, dv = torch.zeros_like(q), torch.zeros_like(k), torch.zeros_like(v)
    b, h, n_q, d = q.shape
    n_k = k.shape[2]
    if b * h == 0 or n_q == 0 or n_k == 0:
        return dq, dk, dv
    delta = (out.float() * d_out.float()).sum(dim=-1)  # D_i, FP32 (B, H, N_q)
    common = dict(HEAD_DIM=d, BLOCK_M=block_m, BLOCK_N=block_n, CAUSAL=causal,
                  num_warps=4, num_stages=2)
    with _device_guard(q):
        _bwd_dkdv[(triton.cdiv(n_k, block_n), b * h)](
            q, k, v, d_out, lse, delta, dk, dv, sm_scale,
            *q.stride(), *k.stride(), h, n_q, n_k, **common,
        )
        _bwd_dq[(triton.cdiv(n_q, block_m), b * h)](
            q, k, v, d_out, lse, delta, dq, sm_scale,
            *q.stride(), *k.stride(), h, n_q, n_k, **common,
        )
    return dq, dk, dv


class _FlashAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, causal, sm_scale):
        out, lse = _flash_forward(q, k, v, causal, sm_scale)
        ctx.save_for_backward(q, k, v, out, lse)  # O(N) extra state: LSE, not P
        ctx.causal, ctx.sm_scale = causal, sm_scale
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, d_out):
        q, k, v, out, lse = ctx.saved_tensors
        dq, dk, dv = _flash_backward(q, k, v, out, lse, d_out, ctx.causal, ctx.sm_scale)
        return dq, dk, dv, None, None


def flash_attention(q, k, v, *, causal=False, sm_scale=None):
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(q.shape[-1])
    return _FlashAttention.apply(q, k, v, bool(causal), float(sm_scale))


if __name__ == "__main__":
    if not INTERPRET and not torch.cuda.is_available():
        raise RuntimeError(
            "Run on a supported CUDA/ROCm GPU, or set TRITON_INTERPRET=1 for a CPU logic check."
        )
    torch.manual_seed(22)
    tol = {torch.float32: 1e-4, torch.float16: 1e-2, torch.bfloat16: 1e-1}
    shapes = [(1, 1, 1, 1, 16), (2, 3, 37, 37, 16), (1, 2, 45, 17, 32), (1, 2, 17, 45, 16)]
    for dtype in TEST_DTYPES:
        for b, h, n_q, n_k, d in shapes:
            for causal in (False, True):
                q = torch.randn(b, h, n_q, d, device=DEVICE, dtype=dtype, requires_grad=True)
                k = torch.randn(b, h, n_k, d, device=DEVICE, dtype=dtype, requires_grad=True)
                v = torch.randn(b, h, n_k, d, device=DEVICE, dtype=dtype, requires_grad=True)
                d_out = torch.randn(b, h, n_q, d, device=DEVICE, dtype=dtype)
                out = flash_attention(q, k, v, causal=causal)
                grads = torch.autograd.grad(out, (q, k, v), d_out)
                ref_inputs = [t.detach().cpu().double().requires_grad_() for t in (q, k, v)]
                ref = F.scaled_dot_product_attention(*ref_inputs, is_causal=causal)
                ref_grads = torch.autograd.grad(ref, ref_inputs, d_out.cpu().double())
                for got, want in zip(grads, ref_grads):
                    t = tol[dtype]
                    torch.testing.assert_close(got.cpu().double(), want, rtol=t, atol=t)
    print("Fused attention backward matches FP64 SDPA autograd.")
```

The test compares all three gradients with FP64 SDPA autograd for causal and non-causal attention, unequal lengths in both directions, and lengths that are not block multiples. The FP16 tolerance absorbs the deliberate rounding of `P` and `dS` before their dots; in the interpreter runs, the largest FP16 gradient error was about `2e-3`. Tighten tolerances only after measuring the error distribution for your shapes, as [chapter 7](./07_precision_and_amp.md) recommends.

## Prefer SDPA and FlexAttention before a custom kernel

`F.scaled_dot_product_attention` dispatches among several implementations: FlashAttention, memory-efficient attention, cuDNN attention, a math fallback, and an "overrideable" slot for out-of-tree backends. Eligibility depends on device, dtype, head dimension, mask type, dropout, and layout. In a benchmark, restrict the backends with `torch.nn.attention.sdpa_kernel` so that you know what you measured:

```python
from torch.nn.attention import SDPBackend, sdpa_kernel

with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
```

This **integration fragment** assumes `F`, `q`, `k`, and `v` already exist. If no listed backend is eligible, the call raises a `RuntimeError` instead of silently falling back to the math path. SDPA also accepts `scale=` and, since PyTorch 2.5, `enable_gqa=True` for grouped-query attention.

**FlexAttention** (`torch.nn.attention.flex_attention`, introduced in PyTorch 2.5) covers much of the space that once required a custom kernel:

- A `score_mod(score, b, h, q_idx, kv_idx)` callable edits each scaled score before the softmax.
- A `mask_mod(b, h, q_idx, kv_idx)` callable returns whether a position may be attended.
- `create_block_mask` evaluates `mask_mod` per tile, so the kernel skips fully masked tiles and drops the elementwise mask on fully visible ones. This generalizes this chapter's hand-written causal phases.
- In PyTorch 2.15, it can also return the LSE through `return_aux=AuxRequest(lse=True)`.

Under `torch.compile` on a GPU, Inductor generates fused Triton kernels for FlexAttention's forward and backward passes. Called eagerly, FlexAttention warns and runs a reference implementation that materializes scores. This **standalone example** uses that eager path on CPU to check the semantics of ALiBi plus causal masking against SDPA with an additive mask:

```python
import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

torch.manual_seed(22)
B, H, N, D = 2, 4, 37, 16
q, k, v = (torch.randn(B, H, N, D) for _ in range(3))
slopes = 2.0 ** (-8.0 * torch.arange(1, H + 1) / H)


def alibi(score, b, h, q_idx, kv_idx):  # score_mod: edit one scaled score
    return score - slopes[h] * (q_idx - kv_idx)


def causal(b, h, q_idx, kv_idx):  # mask_mod: True means "may attend"
    return q_idx >= kv_idx


block_mask = create_block_mask(causal, B=None, H=None, Q_LEN=N, KV_LEN=N, device="cpu")
out = flex_attention(q, k, v, score_mod=alibi, block_mask=block_mask)

pos = torch.arange(N)
bias = -slopes[:, None, None] * (pos[:, None] - pos[None, :])
bias = bias.masked_fill(pos[None, :] > pos[:, None], float("-inf"))
expected = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-5)
print("FlexAttention ALiBi + causal matches SDPA with an additive mask.")
```

For performance, wrap `flex_attention` in `torch.compile`, build the block mask on the target device, and reuse it across calls with the same mask, because building one is not free. The eager CPU run validates semantics only.

A custom kernel remains justified when a measured requirement falls outside both paths:

- The computation is not `softmax(scale*QK^T + bias) V` in a form `score_mod` and `mask_mod` can express, such as a different normalizer, non-dot-product scores, or extra per-tile outputs.
- Work must be fused into the loads, for example dequantizing a compressed K/V format, in a way no available backend supports.
- The target dtype or hardware has no eligible backend, and the profile shows the math fallback dominating the step.

Then you own the backward, `torch.compile` integration ([chapter 20](./20_triton_backward_and_custom_ops.md)), numerical policy, test matrix, and re-tuning for each GPU generation. Those obligations are the real price, not the kernel's line count.

## Variants and their index changes

Most attention variants are changes to the index map or the score, not new algorithms:

| Variant | Forward change | Backward obligation |
| --- | --- | --- |
| **GQA/MQA**: `H_kv` key/value heads shared by `H_q = G*H_kv` query heads | K/V base pointer uses head `h // G`; MQA is `H_kv = 1` | `dK`/`dV` of one KV head sum over its `G` query heads |
| **Sliding window** `W` (causal) | Valid iff `i - W < j <= i`. Start the key loop at `max(0, lo - W + 1)` rounded down to `BLOCK_N`, mask both band edges, and use no mask inside | The same bounds in both backward passes; work becomes about `N*W` instead of `N^2/2` |
| **ALiBi / score modification** | Add `-slope_h*(i - j)` (times `log2(e)` in base 2) before the running max | Recompute the identical bias when rebuilding `P`; a learnable bias also needs its own gradient from `dS` |
| **Variable length**: packed `(total_tokens, H, d)` plus `cu_seqlens` of length `B+1` | Program `(pid_m, b*H + h)` reads `start = cu[b]` and `len = cu[b+1] - start`, exits if `pid_m*BLOCK_M >= len`, and offsets rows by `start`. Axis 0 is sized by the maximum length | Same offsets; no FLOPs are spent on padding |
| **Split-KV decode** (flash-decoding) | `N_q = 1` gives only `B*H` programs, so split `N_k` across programs. Each emits `(o_c, LSE_c)`, then a small combine runs | Inference only; see [chapter 25](./25_llm_serving_systems.md) |

The combine step for split-KV decoding is the online-softmax merge in LSE form:

$$
\mathrm{LSE}=\log\sum_c e^{\mathrm{LSE}_c},\qquad
o=\sum_c e^{\mathrm{LSE}_c-\mathrm{LSE}}\,o_c .
$$

GQA's backward choice mirrors the `dQ` choice. One `dK/dV` program can loop over all `G` query heads of its group, accumulating deterministically in registers. Alternatively, per-query-head partials can be reduced afterward, at a cost in memory and traffic, or accumulated with atomics, nondeterministically. In PyTorch, variable-length batches can also use nested (jagged) tensors with SDPA, or FlexAttention with a document mask. KV-cache paging, decode scheduling, and when split-KV pays off belong to [chapter 25](./25_llm_serving_systems.md#split-kv-attention-for-long-contexts).

This **standalone example** checks four of these index maps on CPU in FP64 against SDPA. It uses a small oracle rather than the Triton kernel, to prove each map before adding it to a kernel.

```python
import itertools
import math

import torch
import torch.nn.functional as F

torch.manual_seed(22)
NEG_INF = float("-inf")


def attend(q, k, v, allowed=None, bias=None):
    """Small FP64 oracle returning (out, natural-log LSE)."""
    s = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
    if bias is not None:
        s = s + bias
    if allowed is not None:
        s = s.masked_fill(~allowed, NEG_INF)
    return s.softmax(dim=-1) @ v, torch.logsumexp(s, dim=-1)


def causal_mask(n_q, n_k):
    return torch.ones(n_q, n_k, dtype=torch.bool).tril()


f64 = dict(dtype=torch.float64)

# 1. GQA/MQA: query head h reads KV head h // group (MQA is h_kv == 1).
b, h_q, h_kv, n, d = 2, 8, 2, 11, 16
q = torch.randn(b, h_q, n, d, **f64)
k, v = torch.randn(b, h_kv, n, d, **f64), torch.randn(b, h_kv, n, d, **f64)
kv_head = torch.arange(h_q) // (h_q // h_kv)
out, _ = attend(q, k[:, kv_head], v[:, kv_head], allowed=causal_mask(n, n))
expected = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
torch.testing.assert_close(out, expected)

# 2. Variable length: packed tokens addressed through cumulative offsets.
lengths, h, d = [3, 7, 1, 5], 2, 8
cu_seqlens = torch.tensor([0, *itertools.accumulate(lengths)])  # [0, 3, 10, 11, 16]
q_packed, k_packed, v_packed = (torch.randn(int(cu_seqlens[-1]), h, d, **f64)
                                for _ in range(3))
out_packed = torch.empty_like(q_packed)
for seq in range(len(lengths)):  # one grid row of a varlen kernel
    start, end = int(cu_seqlens[seq]), int(cu_seqlens[seq + 1])
    qs, ks, vs = (t[start:end].transpose(0, 1) for t in (q_packed, k_packed, v_packed))
    o_seq, _ = attend(qs, ks, vs, allowed=causal_mask(end - start, end - start))
    out_packed[start:end] = o_seq.transpose(0, 1)
max_len = max(lengths)  # padded equivalent, used only as a check
padded = [torch.zeros(len(lengths), h, max_len, d, **f64) for _ in range(3)]
for seq, length in enumerate(lengths):
    start = int(cu_seqlens[seq])
    for dst, src in zip(padded, (q_packed, k_packed, v_packed)):
        dst[seq, :, :length] = src[start:start + length].transpose(0, 1)
key_ok = torch.arange(max_len)[None, :] < torch.tensor(lengths)[:, None]
allowed = key_ok[:, None, None, :] & causal_mask(max_len, max_len)
expected = F.scaled_dot_product_attention(*padded, attn_mask=allowed)
for seq, length in enumerate(lengths):
    start = int(cu_seqlens[seq])
    torch.testing.assert_close(out_packed[start:start + length],
                               expected[seq, :, :length].transpose(0, 1))

# 3. Split-KV decode: chunk partials (o_c, lse_c) merge exactly through LSE.
q1 = torch.randn(b, h, 1, d, **f64)
k, v = torch.randn(b, h, 29, d, **f64), torch.randn(b, h, 29, d, **f64)
parts = [attend(q1, k[..., s:s + 8, :], v[..., s:s + 8, :]) for s in range(0, 29, 8)]
o_c = torch.stack([o for o, _ in parts])
lse_c = torch.stack([l for _, l in parts])
lse = torch.logsumexp(lse_c, dim=0)
merged = (torch.exp(lse_c - lse)[..., None] * o_c).sum(dim=0)
full_out, full_lse = attend(q1, k, v)
torch.testing.assert_close(merged, full_out)
torch.testing.assert_close(lse, full_lse)

# 4. ALiBi: a per-head linear distance bias added to the scaled scores.
h, n = 4, 13
q, k, v = (torch.randn(1, h, n, d, **f64) for _ in range(3))
slopes = 2.0 ** (-8.0 * torch.arange(1, h + 1, **f64) / h)
pos = torch.arange(n)
bias = -slopes[:, None, None] * (pos[:, None] - pos[None, :])
out, _ = attend(q, k, v, allowed=causal_mask(n, n), bias=bias)
float_mask = bias.masked_fill(~causal_mask(n, n), NEG_INF)
expected = F.scaled_dot_product_attention(q, k, v, attn_mask=float_mask)
torch.testing.assert_close(out, expected)
print("GQA, varlen, split-KV, and ALiBi index maps match SDPA.")
```

The varlen check also shows the waste that varlen kernels avoid: the padded batch computes `4 * 7^2 = 196` score entries per head where the real sequences need `9 + 49 + 1 + 25 = 84`, before causal halving.

## Benchmark methodology

Decide what you are comparing before starting the timer. If one implementation includes the cost of making a noncontiguous input contiguous and the other receives a previously copied tensor, a single timing cannot tell you whether the attention algorithm got faster. Measure the same caller-visible work, or report separate kernel-only and end-to-end comparisons. A timing comparison is meaningful only when:

- **The work matches.** Use the same dtype, mask semantics, scale, zero dropout, and layout, including any `.contiguous()` copies your wrapper makes. `is_causal=True` and an equivalent explicit Boolean mask can route SDPA to different backends.
- **Correctness is checked at the benchmark shape** before timing, for the output and all three gradients, not only on small test shapes.
- **The backend is named.** Pin SDPA to a single backend with `sdpa_kernel`, because a list lets the dispatcher choose among its members. Report the backend, and fail loudly rather than silently timing the math fallback.
- **FLOPs follow a stated convention.** Forward is `4*B*H*N_q*N_k*d`, times 0.5 for causal attention, 2.5 for backward, and 3.5 for forward plus backward. The convention ignores masked work on diagonal tiles and this chapter's extra `dQ` recomputation. Reporting these "model FLOPs" keeps a kernel that does extra work from looking more efficient.
- **Traffic is a lower bound.** Reading `Q`, `K`, and `V` once and writing `O` and LSE once gives a minimum byte count. Dividing it by time gives a lower bound on achieved bandwidth, not a measurement; measure DRAM bytes with a profiler.
- **The sweep is wide.** Vary `N`, `d`, `B*H`, and causality. Include small `B*H` with long `N`, where query-block parallelism matters. Do not use this kernel for decode shapes, which need split-KV.

This **standalone example** is a third file, next to `flash_fwd.py` and `flash_attention.py`. Under the interpreter it explains why it skips timing. On a GPU, for each shape it:

1. Pins the first fused SDPA backend (FlashAttention, then memory-efficient, then cuDNN) that completes a forward and backward pass. It raises an error if none does.
2. Compares the output, `dQ`, `dK`, and `dV` of both SDPA and this chapter's kernel with an FP32 math-backend reference. The reference is computed one batch element at a time, which needs a few GiB of scratch at `N = 4096`.
3. Reports the backend, median times, TFLOP/s under the convention above, and the minimal-traffic bandwidth of the forward pass.

The FP16 tolerances are starting points; they were not calibrated on a GPU.

```python
import math

import torch
import torch.nn.functional as F
import triton
from torch.nn.attention import SDPBackend, sdpa_kernel

from flash_attention import flash_attention
from flash_fwd import INTERPRET

FUSED_BACKENDS = (SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION,
                  SDPBackend.CUDNN_ATTENTION)


def attention_flops(b, h, n_q, n_k, d, causal, backward=False):
    flops = 4.0 * b * h * n_q * n_k * d  # QK^T and PV: 2 * (2 * n_q * n_k * d)
    if causal:
        flops *= 0.5  # convention for n_q == n_k; exact useful ratio is (n+1)/(2n)
    return flops * 3.5 if backward else flops  # fwd + bwd(2.0 + 0.5 recompute)


def min_forward_bytes(b, h, n_q, n_k, d, element_size):
    # Read Q, K, V once, write O once, plus the FP32 LSE: a lower bound.
    return (2 * n_q + 2 * n_k) * b * h * d * element_size + 4 * b * h * n_q


def sdpa(q, k, v, causal, scale):
    return F.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=scale)


def pick_backend(q, k, v, causal, scale):
    """First fused backend that runs forward and backward for these inputs."""
    for backend in FUSED_BACKENDS:
        try:
            with sdpa_kernel(backend):
                torch.autograd.grad(sdpa(q, k, v, causal, scale).sum(), (q, k, v))
            return backend
        except torch.OutOfMemoryError:
            raise
        except RuntimeError:  # "No viable backend": ineligible for these inputs
            continue
    raise RuntimeError(f"No fused SDPA backend accepts {tuple(q.shape)} {q.dtype}, "
                       f"causal={causal}; refusing to time the math fallback.")


def check_at_shape(q, k, v, d_out, causal, scale, backend):
    """Check O, dQ, dK, dV of SDPA and ours against an FP32 math reference."""
    results = {}
    with sdpa_kernel(backend):
        out = sdpa(q, k, v, causal, scale)
        results[f"sdpa[{backend.name}]"] = (out, *torch.autograd.grad(out, (q, k, v), d_out))
    out = flash_attention(q, k, v, causal=causal, sm_scale=scale)
    results["ours"] = (out, *torch.autograd.grad(out, (q, k, v), d_out))
    for i in range(q.shape[0]):  # one batch element at a time bounds FP32 scratch
        ref_in = [t[i:i + 1].detach().float().requires_grad_() for t in (q, k, v)]
        with sdpa_kernel(SDPBackend.MATH):
            ref_out = sdpa(*ref_in, causal, scale)
            ref = (ref_out, *torch.autograd.grad(ref_out, ref_in, d_out[i:i + 1].float()))
        for name, got in results.items():
            for label, g, r, tol in zip(("O", "dQ", "dK", "dV"), got, ref,
                                        (1e-2, 2e-2, 2e-2, 2e-2)):
                torch.testing.assert_close(
                    g[i:i + 1].float(), r, rtol=tol, atol=tol,
                    msg=lambda m: f"{name} {label} (batch {i}, causal={causal}): {m}",
                )


def main():
    if INTERPRET:
        print("TRITON_INTERPRET=1: skipping timing; interpreter time says nothing about GPUs.")
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Benchmarking needs a supported CUDA/ROCm GPU.")
    torch.manual_seed(22)
    b, h, d, dtype = 4, 16, 64, torch.float16
    scale = 1.0 / math.sqrt(d)
    print("n     causal  sdpa_backend         mode     sdpa_ms  ours_ms  "
          "sdpa_TF/s  ours_TF/s  ours_min_GB/s")
    for n in (1024, 2048, 4096):
        q, k, v = (torch.randn(b, h, n, d, device="cuda", dtype=dtype, requires_grad=True)
                   for _ in range(3))
        d_out = torch.randn_like(q)
        for causal in (False, True):
            backend = pick_backend(q, k, v, causal, scale)
            check_at_shape(q, k, v, d_out, causal, scale, backend)
            fwd = [lambda: sdpa(q, k, v, causal, scale),
                   lambda: flash_attention(q, k, v, causal=causal, sm_scale=scale)]
            with sdpa_kernel(backend):  # the pinned backend applies to every timed call
                for mode in ("fwd", "fwd+bwd"):
                    if mode == "fwd":
                        fns, ctx = fwd, torch.no_grad
                    else:
                        fns = [lambda f=f: torch.autograd.grad(f(), (q, k, v), d_out)
                               for f in fwd]
                        ctx = torch.enable_grad
                    with ctx():
                        ms = [triton.testing.do_bench(fn, return_mode="median") for fn in fns]
                    flops = attention_flops(b, h, n, n, d, causal, mode != "fwd")
                    tflops = [flops / (t * 1e-3) / 1e12 for t in ms]
                    gbs = min_forward_bytes(b, h, n, n, d, q.element_size()) / (ms[1] * 1e-3) / 1e9
                    gbs_text = f"{gbs:13.0f}" if mode == "fwd" else "          n/a"
                    print(f"{n:<5} {causal!s:<7} {backend.name:<20} {mode:<8} "
                          f"{ms[0]:7.3f}  {ms[1]:7.3f}  {tflops[0]:9.1f}  {tflops[1]:9.1f}  "
                          f"{gbs_text}")


if __name__ == "__main__":
    main()
```

`triton.testing.do_bench` handles warmup and repetition and clears the L2 cache before each timed run. [Chapter 3](./03_measurement_and_experiments.md) and [Appendix B](../appendices/b_correctness_and_benchmark_recipes.md) explain why one table of medians is still not an experiment: repeat runs, record GPU, driver, PyTorch, and Triton versions, and report variance.

Do not expect this teaching kernel to match SDPA's FlashAttention backend. It has no autotuning, no peeled tail blocks, fixed tile sizes, and a separate `dQ` pass. The size of the gap is informative: use [chapter 18](./18_triton_matmul_and_tuning.md#tuning-as-a-controlled-experiment)'s controlled tuning and [chapter 19](./19_triton_debugging_and_profiling.md)'s profiling to find which of those choices costs most.

## Failure modes and the engineering contract

Most attention bugs produce plausible numbers. Check for these specifically:

| Symptom | Likely cause |
| --- | --- |
| Small error only when `N_k % BLOCK_N != 0` | Padded keys loaded as zero but not given score `-inf` |
| NaN only at the sequence tail | `V` tail loaded without a mask |
| NaN in rows with heavy masking | `-inf - (-inf)` without a safe maximum |
| Causal output wrong only when `N_q != N_k` | Upper-left versus bottom-right alignment confusion ([chapter 12](./12_inference_attention_and_quantization.md#124-sdpa-preserve-the-mathematics-and-mask-semantics)) |
| Causal output wrong for some block configurations | `BLOCK_M` not a multiple of `BLOCK_N` in the phase split |
| Forward passes, all gradients wrong | LSE base or scale mismatch between passes; missing `scale` in `dQ` or `dK` |
| Correct for small shapes, garbage for huge ones | 32-bit offset overflow, or the grid-axis limit |
| FP32 results looser than expected on GPU | `tl.dot` defaulting to TF32 for FP32 operands |
| Gradients differ in the last bits between runs | Atomic accumulation |

The engineering contract for this chapter's kernels:

- **Inputs.** `q` is `(B, H, N_q, d)` and `k` and `v` are `(B, H, N_k, d)`, all with one dtype: FP16, BF16, or FP32. `d` is in `{16, 32, 64, 128}` and `B*H <= 65,535`. The scale is finite and positive, and no dropout or explicit mask is supported.
- **Semantics.** Causal mode uses upper-left alignment, matching SDPA's `is_causal`. `N_k = 0` yields zeros with `LSE = -inf`, and empty batches return empty outputs.
- **Layout.** Forward accepts arbitrary strides. Backward copies non-contiguous inputs, and outputs are contiguous.
- **Precision.** Accumulation is FP32, and FP32 operands use IEEE dot precision. LSE is FP32 in natural logarithms, and probabilities are rounded to the input dtype before the value product.
- **Gradients.** First-order gradients are deterministic, with no atomics. Double backward raises an error.
- **Integration.** The wrapper is not registered as a custom operator, and its behavior under `torch.compile` is untested here ([chapter 20](./20_triton_backward_and_custom_ops.md#triton-kernels-inside-torchcompile-direct-calls-or-registered-operators)).

## Exercises

1. A **hypothetical** causal forward pass with `B=4`, `H=16`, `N=4096`, `d=128` takes 2.0 ms, and forward plus backward takes 8.0 ms. Compute both TFLOP/s values under this chapter's convention. What would the forward figure be if you forgot the causal factor?
2. A row's first key block is fully masked, for example by a sliding window. Trace `m`, `alpha`, `l`, and `o~` through that block and the next, first without the safe-maximum guard and then with it.
3. Why must `BLOCK_M` be a multiple of `BLOCK_N` in the forward causal phase split? Give a concrete failure with `BLOCK_M=16` and `BLOCK_N=32`.
4. A model has `H_q=32` query heads and `H_kv=8` key/value heads. Which query heads contribute to `dK` of KV head 3? Describe two deterministic ways to compute it.
5. A **hypothetical** 24-layer model trains with `B=8`, `H=16`, `N=8192`, `d=128`, and FP16 attention. How much activation memory does saving `P` for every layer cost, compared with saving LSE?
6. One decode query is split into two KV chunks with `LSE_1 = 2.0`, `o_1 = [1, 0]`, `LSE_2 = 0.0`, and `o_2 = [0, 1]`. Compute the merged LSE and output. Why must each chunk report a normalized output together with its LSE, rather than only its unnormalized accumulator?

### Solutions

<details markdown="1">
<summary>Show solutions</summary>

1. Forward FLOPs are `4*4*16*4096^2*128*0.5 = 274,877,906,944`, so 2.0 ms gives about 137 TFLOP/s. Forward plus backward is 3.5 times that count, `962,072,674,304`, so 8.0 ms gives about 120 TFLOP/s. Forgetting the causal factor would report about 275 TFLOP/s for the forward pass. A figure above the device's documented peak is a red flag for a wrong formula.
2. Without the guard, the first block's scores are all `-inf`, so `m_new = -inf`, `s - m_new = NaN`, and `p`, `l`, and `o~` become NaN. Later blocks only multiply and add, so the row stays NaN after valid keys arrive. With the guard, `m_safe = 0`, `p = exp(-inf) = 0`, `alpha = 0`, `l = o~ = 0`, and `m` stays `-inf`. At the next block with a valid key, `m_new` is finite and `alpha = exp(-inf - m_new) = 0` multiplies zeros, so the row proceeds as if the masked block had not existed.
3. Phase 1 steps from 0 to `diag = pid_m*BLOCK_M` in strides of `BLOCK_N` without a causal mask, and phase 2 starts at `diag`. If `diag` is not a multiple of `BLOCK_N`, the last phase-1 block crosses into the diagonal band. With `pid_m=3`, `diag=48`, and `BLOCK_N=32`, phase 1 loads keys 32-63 unmasked, so row 48 attends key 63, violating causality. Phase 2 then processes keys 48-63 again, double-counting them. When `BLOCK_M` is a multiple of `BLOCK_N`, `diag` is always a block boundary.
4. With `G = 32/8 = 4`, query heads 12-15 map to KV head 3, because `h // 4 == 3`. First, one `dK/dV` program per (KV head, K/V block) can loop over the four query heads and their visible query blocks, accumulating in FP32 registers in a fixed order. Second, per-query-head gradients can go to an FP32 scratch tensor of shape `(B, H_q, N_k, d)`, then be summed in fixed order, for example with `view(B, H_kv, G, N_k, d).sum(2)`, at a cost in memory and traffic. Atomic accumulation is also correct but nondeterministic.
5. One `P` matrix is `8*16*8192^2*2` bytes: 16 GiB per layer, 384 GiB for 24 layers. LSE is `8*16*8192*4` bytes: 4 MiB per layer, 96 MiB in total. The ratio is `2N/4 = N/2 = 4,096`, and both approaches also save `Q`, `K`, `V`, and `O` (1 GiB per layer). At this shape, saving `P` would dwarf everything else in device memory, which is why recomputation wins.
6. `LSE = log(e^2 + e^0) = log(8.389) ≈ 2.127`. The weights are `exp(2.0 - 2.127) ≈ 0.881` and `exp(0.0 - 2.127) ≈ 0.119`, so `o ≈ [0.881, 0.119]`. The merge assumes each `o_c` is its chunk's softmax-weighted average and that `LSE_c` carries the chunk's total mass. An unnormalized accumulator is relative to its own private maximum, so merging it needs both `m_c` and `l_c`; LSE packs them into one number.

</details>

## Summary

Fused attention is online softmax plus a rescaled value accumulator. Streaming keys and values past an on-chip query tile removes quadratic score storage and cuts traffic by a factor set by tile size and head dimension, but not arithmetic: count `4*B*H*N_q*N_k*d` forward FLOPs, half for causal, and 2.5 times as much for backward.

Correctness lives in the details: `-inf` handling, padding masks, causal phases, and consistent LSE units. Backward rebuilds `P` from LSE, uses `D = rowsum(dO*O)`, and trades arithmetic against determinism when reducing `dQ`. Use SDPA and FlexAttention first, and accept a custom kernel's full obligations only when a measured requirement falls outside them.

## Official reading

- [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness (arXiv:2205.14135)](https://arxiv.org/abs/2205.14135)
- [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning (arXiv:2307.08691)](https://arxiv.org/abs/2307.08691)
- [Online normalizer calculation for softmax (arXiv:1805.02867)](https://arxiv.org/abs/1805.02867)
- [Self-attention Does Not Need O(n^2) Memory (arXiv:2112.05682)](https://arxiv.org/abs/2112.05682)
- [Flex Attention: A Programming Model for Generating Optimized Attention Kernels (arXiv:2412.05496)](https://arxiv.org/abs/2412.05496)
- [Triton fused-attention tutorial](https://github.com/triton-lang/triton/blob/main/python/tutorials/06-fused-attention.py)
- [Triton `tl.dot` reference, including `input_precision`](https://triton-lang.org/main/python-api/generated/triton.language.dot.html)
- [PyTorch `scaled_dot_product_attention`](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)
- [PyTorch `torch.nn.attention` and `sdpa_kernel`](https://docs.pytorch.org/docs/stable/nn.attention.html)
- [PyTorch FlexAttention API](https://docs.pytorch.org/docs/stable/nn.attention.flex_attention.html)
