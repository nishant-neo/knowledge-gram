---
title: "12. Inference, Attention, and Quantization"
tags: [pytorch, optimization, inference, attention, quantization]
---

# 12. Inference, attention, and quantization

[Book](../README.md) | [Previous: Inference roadmap](./34_inference_optimization_path.md) | [Next: LLM serving](./25_llm_serving_systems.md)

In [chapter 00](./00_tensor_and_model_primer.md), we trained a classifier and then asked it to make predictions without updating its weights. That second job is **inference**: take a model whose weights are already set and use it to make predictions. Now imagine requests arriving throughout the day. Should we score each as it arrives, or collect several and group them into one call? Grouping can do more work per second, but the first request in a batch may spend longer waiting for an answer.

On a first read, [run the CPU classifier below](#start-here-make-predictions-without-training), then [work through the batching example](#122-batching-improves-utilization-but-can-worsen-tails). Those two steps teach the main workflow: **get a correct prediction, measure a concrete change, and check that it improves what users care about**. Come back to compilation, attention, and quantization when you have a workload that needs them.

> **Compatibility boundary.** Core API behavior below was checked against official PyTorch **v2.15.0** sources; quantization configuration details against **torchao v0.18.0**. These versions identify inspected contracts, not a claim that arbitrary wheels, devices, and compiler backends are compatible. The SDPA example runs on CPU; no GPU execution or timing is reported.

## Start here: Make predictions without training

Take the same `4 → 8 → 2` classifier. Instead of computing a loss and calling `backward()`, ask for the class with the highest score. Call `model.eval()` to select evaluation behavior, and use `torch.inference_mode()` to tell PyTorch it won't need to compute gradients. They do different jobs: `eval()` changes how layers such as dropout behave; inference mode changes what PyTorch tracks. Our tiny classifier has no dropout, but the same setup works for models that do.

This standalone CPU example uses fixed random weights so you don't need a saved model. It checks that grouping requests preserves the predictions, not that those predictions are accurate.

```python
import torch
from torch import nn

torch.manual_seed(0)
requests = torch.randn(32, 4)
model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
model.eval()

with torch.inference_mode():
    one_at_a_time = torch.stack([model(row) for row in requests])
    together = model(requests)
    torch.testing.assert_close(together, one_at_a_time)
    predictions = together.argmax(dim=1)
    torch.testing.assert_close(predictions, one_at_a_time.argmax(dim=1))

print(f"{predictions.numel()} requests, same predicted classes")
```

Now we have a **baseline**: the simple behavior we'll compare against. To time a batch that's already available, reuse the CPU timing method from [chapter 03](./03_measurement_and_experiments.md#a-complete-cpu-microbenchmark). That measures execution, not how long someone had to wait for a batch to fill. For a service, measure from request arrival to completed response as well. If the batch finishes sooner but requests spend longer waiting in line, that can still be a bad change.

## 12.1 Establish the correct eager and compiled baselines

`model.eval()` changes modules with training-dependent behavior, notably dropout and batch normalization. It does not disable autograd. `torch.inference_mode()` disables gradient recording and additional tracking overhead, but does not call `eval()`. Use both for ordinary pure inference.

Inference tensors are more restrictive than tensors created under `no_grad`; do not assume they can later participate in autograd-recorded training. Inference mode is thread-local, so each execution thread needs the intended context. Use `no_grad` instead when its less restrictive tensor semantics are required.

**Integration fragment - existing stateless model and representative `sample`.** Both are already on the target device with the chosen floating dtype. The installed compiler backend/toolchain must support the workload. This checks one shape, not application quality.

```python
import torch

model.eval()
compiled = torch.compile(model)
with torch.inference_mode():
    expected = model(sample)
    for _ in range(3):
        actual = compiled(sample)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
```

Choose tolerances for the actual dtype and task, following [chapter 07](./07_precision_and_amp.md). Measure compilation/first-call cost separately from warmed execution, test the real shape distribution, and include transfers when the service includes them. Comparing quantized compiled inference only against uncompiled eager inference confounds two interventions. Keep a floating compiled baseline as well as an eager correctness reference.

## 12.2 Batching improves utilization but can worsen tails

Larger batches spread the cost of launching operations and reading weights over more predictions. They can also turn several small operations into one efficient matrix multiplication (often called a **GEMM**). However, waiting to fill a batch consumes latency budget; padding and one long request can delay many short ones. **Dynamic batching** groups requests as they arrive, so give the scheduler both a maximum batch/token budget and a maximum wait.

Measure useful examples or output tokens, not padded tokens. Separate time to first token, inter-token latency, and complete-request latency. Continuous batching can retire completed sequences and admit new ones during decoding, but requires correct per-request cache ownership, positions, and cancellation handling. Its scheduling benefit is not a property of calling `torch.compile`. [Chapter 25](./25_llm_serving_systems.md) develops these serving-system mechanisms in depth.

**Predict.** Say one request takes 3 ms to run alone and eight take 12 ms together. The first request waits 15 ms for the other seven. Does the larger batch meet a 20 ms response deadline for that first request?

<details markdown="1">
<summary>Check device throughput against response latency</summary>

No. Device throughput rises from roughly 333 to 667 requests/s, but the first response takes at least $15+12=27$ ms. A later arrival can get the same prediction sooner because it spends less time waiting for the batch. Measure latency from each request's own arrival.

</details>

## 12.3 Prefill and decode have different cost models

**Prefill** processes the prompt positions together. **Decode** processes each new position as generation proceeds. In attention, a *query* scores candidate *keys*, and those scores determine how much of each candidate's *value* to mix into the result. A **KV cache** keeps old keys and values, so decode can reuse them instead of recomputing them. For a four-token prompt, dense prefill has a $4\times4$ score grid per head before masking. At a later step with one query and five available keys, the grid is $1\times5$: one new row, not five.

An attention **head** is one of the model's parallel sets of these comparisons; $d$ is the width of a query or key vector in a head. For batch $B$, sequence length $S$, and $H_q$ query heads, full dense prefill uses roughly $4BH_qS^2d$ floating-point operations to score keys and mix values, counting multiply and add separately. Causal attention restricts which keys are visible and supporting kernels can skip some work. Projections and feed-forward layers add terms approximately linear in $S$ and quadratic in model width. Decode with one new position and $S$ available keys replaces the square grid with one row: about $4BH_qSd$ operations per step.

For $L$ layers, $H_{kv}$ key/value heads, and $b$ bytes per cached element,

$$
M_{\mathrm{KV}}=2LBH_{kv}Sdb.
$$

**Hypothetical worked scenario.** With 32 layers, batch four, eight KV heads, 4,096 cached positions, dimension 128, and two-byte elements, the cache holds exactly 2 GiB of K/V payload. Weights, allocator slack, reserved cache capacity, and metadata are additional. Grouped-query attention reduces KV heads relative to query heads, saving cache storage without proportionally reducing all query computation.

Small-batch decode can be dominated by weight and cache traffic rather than peak arithmetic throughput. Longer contexts increase cache reads; more concurrent sequences increase both memory pressure and scheduling opportunity. Cache quantization, eviction, and prefix sharing need separate quality and ownership validation, not just weight-size calculations.

## 12.4 SDPA: preserve the mathematics and mask semantics

Scaled dot-product attention computes

$$
A=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt d}+M\right),
\qquad O=\operatorname{Dropout}_p(A)V.
$$

For roughly independent unit-variance query/key components, a dot product has variance proportional to $d$; dividing by $\sqrt d$ stabilizes its scale. A masking bias of $-\infty$ excludes a position.

`torch.nn.functional.scaled_dot_product_attention` dispatches among eligible implementations. Fused attention avoids materializing the full score matrix in device memory; it does not eliminate quadratic dense-attention arithmetic. Backend eligibility and numerical differences depend on hardware, dtype, layout, masks, and dimensions. [Chapter 22](./22_triton_fused_attention.md) derives the tiled online-softmax algorithm behind such kernels.

Crucial contracts:

- A Boolean `attn_mask` uses **True for allowed positions**, unlike `MultiheadAttention`'s Boolean key-padding convention.
- A floating mask is additive and must have a supported dtype/device and broadcast to the attention scores.
- SDPA applies the supplied `dropout_p` even during evaluation. Pass `0.0` explicitly for inference.
- In the inspected API, do not combine an explicit mask with `is_causal=True`. Non-square causal alignment is upper-left; a one-row query against a long cache is not automatically aligned to the last absolute position. For end-aligned causality, pass `attn_mask=torch.nn.attention.bias.causal_lower_right(L, S)` instead.

Two further arguments matter for decoder inference. `enable_gqa=True` lets keys and values carry fewer heads than queries (query heads must be a multiple) without repeating them in user code; check the documented backend support for your device. To test whether a particular fused backend accepts your inputs, restrict selection with the `torch.nn.attention.sdpa_kernel(...)` context manager, which the documentation names the preferred control. Masks that are structured but awkward to express as one tensor, such as sliding windows or document boundaries, are the target of `torch.nn.attention.flex_attention`, which compiles a fused kernel from user mask and score functions.

**Standalone example - CPU, finite FP32 tensors.** Two queries occupy absolute positions three and four; keys occupy zero through four. Every query has at least one valid key. Fully masked rows require an explicit application policy rather than reliance on backend-dependent edge behavior.

Before running it, write the two mask rows. The query at position three allows `[True, True, True, True, False]`; the query at position four allows all five. If you got one and two allowed keys, respectively, you used the row numbers rather than the queries' positions in the sequence.

```python
import math

import torch
import torch.nn.functional as F
from torch.nn.attention.bias import causal_lower_right

torch.manual_seed(9)
q = torch.randn(1, 2, 2, 8)
k = torch.randn(1, 2, 5, 8)
v = torch.randn(1, 2, 5, 8)
query_positions = torch.arange(3, 5)
key_positions = torch.arange(5)
allowed = key_positions[None, :] <= query_positions[:, None]

with torch.inference_mode():
    actual = F.scaled_dot_product_attention(
        q, k, v, attn_mask=allowed, dropout_p=0.0, is_causal=False
    )
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
    scores = scores.masked_fill(~allowed, float("-inf"))
    expected = scores.softmax(dim=-1) @ v
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    end_aligned = F.scaled_dot_product_attention(
        q, k, v, attn_mask=causal_lower_right(2, 5)
    )
    torch.testing.assert_close(end_aligned, expected, rtol=1e-5, atol=1e-6)
```

The explicit implementation is a small correctness oracle, not the preferred production path. The last check confirms that `causal_lower_right` encodes the same end-aligned mask without building it by hand. For a single final-position query whose cache contains only valid past/current keys, all keys may be allowed; do not accidentally apply a one-row upper-left triangular mask.

## 12.5 Quantization exchanges representation error for resource savings

**Quantization** stores values on a coarser grid. In uniform affine quantization, a *scale* $s$ sets the spacing, a *zero point* $z$ is the integer code for zero, and $q_{\min},q_{\max}$ are the smallest and largest available codes. Clipping moves anything outside the code range to the nearest endpoint. For example, with $s=0.25$, $z=0$, and signed four-bit codes $[-8,7]$, the value $0.62$ rounds to code $2$ and decodes to $0.50$; $3.0$ clips to code $7$ and decodes to $1.75$. These are two different sources of error:

$$
q=\operatorname{clip}(\operatorname{round}(x/s)+z,q_{\min},q_{\max}),
\qquad \hat{x}=s(q-z).
$$

Without clipping, rounding error is bounded by approximately $s/2$. Outliers enlarge a shared scale and reduce resolution for ordinary values. Per-tensor scales are cheap; per-channel and per-group scales adapt locally but add metadata and kernel constraints.

**Hypothetical storage calculation.** Four-bit weights with one 16-bit scale and one 16-bit zero point per 64 weights need $4+32/64=4.5$ bits/weight, before alignment and packing. Relative to BF16, ideal payload compression is $16/4.5\approx3.56$, not four. Real formats may omit zero points or use different metadata.

Weight-only methods reduce weight traffic while activations remain floating point. Activation quantization can enable other arithmetic kernels but adds range selection and conversion costs. Static activation ranges need representative calibration; dynamic ranges are computed at runtime. Neither approach guarantees faster execution if kernels fall back, dequantize inefficiently, or encounter unfavorable dimensions.

Calibration data must cover expected lengths, domains, and outliers without becoming the held-out quality test. Post-training quantization chooses a representation for existing weights; quantization-aware training exposes training to quantization effects. Assess both tensor error and task behavior: rankings, rare classes, long-context retrieval, and generated outputs can change despite small average error.

TorchAO APIs evolve, and quantization development for PyTorch is now centralized there: the 2.15 documentation asks users of the in-core `torch.ao.quantization` eager and FX flows to migrate to TorchAO's `quantize_` and PT2E APIs, and plans to delete the old module. In the inspected v0.18.0 release, `quantize_(model, config)` modifies the model's linear weights in place, configurations are objects such as `Int4WeightOnlyConfig(group_size=128)` whose packing format selects a kernel path, the older version-one layout system and lowercase recipe functions are gone, and PyTorch 2.11 or newer is required. Choose a documented release-specific workflow and supported kernel, preserve the original checkpoint, and compile/benchmark a separate candidate. The project's current main README also documents changing project boundaries: a moving example is not a timeless deployment specification.

## 12.6 Exercises

### 1. Why is inference stochastic after `eval()`?

A module calls SDPA with `dropout_p=0.1`.

<details markdown="1">
<summary>Solution</summary>

SDPA follows its argument, not the enclosing module's evaluation flag. Pass zero during inference, or select `self.p if self.training else 0.0` in a training-capable wrapper. Also check other explicit random operations.

</details>

### 2. What happens when cache length doubles?

Hold layers, batch, heads, dimension, and dtype fixed.

<details markdown="1">
<summary>Solution</summary>

KV payload doubles, and the attention component of one-token decode approximately doubles its work and cache traffic. Full dense prefill's attention term grows fourfold. Other layers and fixed overhead prevent those factors from being universal end-to-end ratios.

</details>

### 3. Is a twofold quantized speedup attributable?

A report compares compiled INT4 against eager BF16.

<details markdown="1">
<summary>Solution</summary>

Not yet. Add compiled BF16 under the same batching, shapes, timing boundary, and warmup. Report compilation and packing separately. Measure quality and memory as independent acceptance gates in the [workbook](../appendices/c_experiment_workbook.md).

</details>

### 4. Why does cached decoding attend only to the first token?

A one-position query uses `is_causal=True` against many cached keys.

<details markdown="1">
<summary>Solution</summary>

Upper-left alignment permits only the first key for that row. Construct an absolute-position mask, or allow all keys when every cached key is valid past/current context. Handle padding and future preallocated cache slots separately.

</details>

## Summary

Establish evaluation and autograd semantics first. Benchmark eager and compiled floating baselines, distinguish prefill from decode, budget KV storage, and test SDPA masks explicitly. Quantization succeeds only when supported kernels improve the real objective without violating task-quality limits.

## Official references

Checked 2026-12-01.

- [Inference mode source, PyTorch v2.15.0](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/autograd/grad_mode.py).
- [SDPA API documentation source, v2.15.0](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/nn/functional.py): masks, dropout, scaling, GQA, and causal alignment; [causal bias helpers](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/nn/attention/bias.py).
- [Quantization status page, v2.15.0](https://github.com/pytorch/pytorch/blob/v2.15.0/docs/source/quantization.md): migration from `torch.ao.quantization` to TorchAO.
- [TorchAO quantization API, v0.18.0](https://github.com/pytorch/ao/blob/v0.18.0/torchao/quantization/quant_api.py) and [release README](https://github.com/pytorch/ao/blob/v0.18.0/README.md).
- [TorchAO maintenance and current workflow context](https://github.com/pytorch/ao/blob/main/README.md), a moving reference to recheck before deployment.

[Book](../README.md) | [Previous: Inference roadmap](./34_inference_optimization_path.md) | [Next: LLM serving](./25_llm_serving_systems.md)
