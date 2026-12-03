---
title: "34 - Inference Optimization: From Prediction to Production"
tags: [pytorch, inference, llm, serving]
---

# 34. Inference optimization: from prediction to production

[Contents](../README.md) | [Previous: Pretraining capstone](./33_pretraining_capstone.md) | [Next: Inference basics](./12_inference_attention_and_quantization.md)

Suppose your model already gives good answers, but users wait too long. Before choosing an optimization, follow one request. Did it wait for a batch? Did the model take a long time to produce its first result? Or did results arrive slowly after that? Each answer points to a different layer of the system, so each calls for a different experiment.

We'll start with a classifier that returns one prediction, then follow a language model that produces a sequence of tokens. After that we'll look at what changes when several users share a GPU. You can reason through this chapter without a GPU; the numbers are illustrative, not measurements.

## 1. Start with one prediction

Run the [CPU classifier](./12_inference_attention_and_quantization.md#start-here-make-predictions-without-training). It computes the same predictions one row at a time and as a batch. For a first benchmark, time only the model call on data that's already available. For a service benchmark, start the clock when the request arrives and stop when the response is ready. That second clock includes waiting in line, input preparation, copies, and output handling. An improvement on the first clock can disappear on the second.

**Throughput** counts completed work per second. **Latency** measures how long one request waits for its result. For example, say a batch of eight finishes in 12 ms instead of serving each request in 3 ms. **Predict:** Is the batch an improvement with a 25 ms latency target if a request waited 15 ms before execution? **Check:** The model processes about 667 requests per second during execution versus about 333 one at a time, but the waiting request sees at least 27 ms. Ask for both clocks and report a percentile such as **p95** (roughly the time 95% of requests finish within), not just the average.

## 2. Follow one prompt and two generated tokens

Imagine entering a four-token prompt. A **token** is a piece of text represented by an integer. In the first model pass, called **prefill**, the model processes the prompt and produces scores used to choose the first output token. It saves the attention **keys** (what later tokens match against) and **values** (what they read from matched positions) in the **KV cache**. In the next pass, called **decode**, the model processes the newly generated token using those saved vectors and predicts the next one. It needn't recompute the prompt's keys and values each time, but the cache still grows as the sequence gets longer.

```text
request arrives -> waits -> prefill -> first output token -> decode -> second output token
|---------------- time to first token ---------------|
                                    |--- time between output tokens ---|
```

**Time to first token (TTFT)** measures the wait for the first token; **inter-token latency** measures the gaps between outputs. One request waits 80 ms for the first token, then gets a token every 10 ms. Another starts at 30 ms, but tokens follow every 40 ms. **Predict:** Which gets to three tokens first? **Check:** The slower starter wins, 100 ms versus 110 ms, ignoring any time to finalize the response. There are two gaps for three tokens. Record complete-request latency and input/output lengths too.

Next, separate three ways to save memory or work:

- **Store fewer intermediate attention results.** FlashAttention is an algorithm that computes exact dense attention up to floating-point rounding without writing the full attention matrix to GPU memory. Start with PyTorch's [scaled dot-product attention (SDPA)](./12_inference_attention_and_quantization.md#124-sdpa-preserve-the-mathematics-and-mask-semantics), which can select a fused implementation when eligible. Read the [FlashAttention derivation and Triton implementation](./22_triton_fused_attention.md) when you need to understand or change the kernel. Triton is a tool for writing GPU kernels, not a requirement for using a fused backend.
- **Store fewer bytes per value.** [Quantization](./12_inference_attention_and_quantization.md#125-quantization-exchanges-representation-error-for-resource-savings) changes how weights, activations, or KV values are represented. Weight quantization and KV-cache quantization solve different memory problems. Smaller storage doesn't guarantee a faster kernel; measure speed and check task quality separately.
- **Organize the cache so more requests fit.** [Paged KV storage](./25_llm_serving_systems.md#paged-kv-cache) allocates cache space in blocks instead of reserving one large contiguous region per request. [Prefix caching](./25_llm_serving_systems.md#prefix-caching) can reuse work when requests begin with the same eligible tokens. These change storage or reuse; neither is the same idea as FlashAttention.

## 3. Follow two users sharing a GPU

Alice is receiving tokens. Bob arrives with a long prompt. If the server processes all of Bob's prompt at once before returning to Alice, Alice may see a long pause. A scheduler can instead break Bob's prefill into chunks and mix those chunks with decode work. It could also use **continuous batching**: reconsider which requests run at each generation step, rather than waiting for every request in a fixed batch to finish. Both choices trade someone's wait against GPU capacity; neither is automatically better for every traffic pattern.

For a tiny scheduling thought experiment, give Bob three prefill chunks. Compare these two orders (not timings):

```text
Prefill first:       Bob 1 → Bob 2 → Bob 3 → Alice's next token
Alternate work:      Bob 1 → Alice's next token → Bob 2 → Bob 3
```

In the second order Alice waits through less prefill, but Bob's first token may arrive later. If Alice's pauses are the complaint, compare her stream gaps *and* Bob's first-token wait; reporting only aggregate throughput could hide either cost.

[Chapter 25](./25_llm_serving_systems.md) develops that example into scheduling, admission limits, cancellation, and cache ownership. It also covers **speculative decoding**, which proposes several tokens and verifies them with the main model to try to produce more than one token per verification pass. **vLLM**, **SGLang**, and **TensorRT-LLM** are serving engines that combine different implementations of these ideas. Compare engines on the same model, precision, workload, and output settings before attributing a difference to a particular technique.

**NVIDIA Triton Inference Server** is a general-purpose model server that runs models through backends. It is not the Triton kernel language discussed above. [Chapter 35](./35_nvidia_triton_inference_server.md) walks through a classifier deployment and request batching; [chapter 36](./36_vllm_serving.md) walks through streaming and measuring generation with vLLM.

## 4. Choose the next experiment from the symptom

| What you observe | What to investigate next | What to check besides speed |
| --- | --- | --- |
| One prediction is expensive even with inputs ready | [Profile](./04_profiling_and_diagnosis.md) first. Compare eager versus [compiled execution](./08_torch_compile.md), eligible attention backends, or a more suitable precision. Separate first-call and warmed timings. | Equivalent scores or acceptable task quality under the new configuration. |
| The CPU repeatedly waits or submits many small operations | Inspect host-to-device copies, scalar reads, and launch gaps in the trace. Consider [overlap or CUDA graph replay](./11_transfers_streams_and_graphs.md) only if the workload fits their constraints. | Correct execution order, buffer lifetimes, and coverage of real input shapes. |
| Long prompts delay the first token | Separate queueing, tokenization, and prefill. Compare fused attention, prefix reuse when prompts truly share prefixes, or chunked prefill under mixed traffic. | Short and long requests separately; check that a win for new requests doesn't stall ongoing streams. |
| Long generations or many users exhaust memory | Account separately for weights, KV cache, and temporary allocations. Compare paged storage, cache/weight precision, and request limits. | Long-context quality, rejection rates, and memory headroom under pressure. |
| A single replica can't fit or meet the goal | [Split model work across devices](./24_tensor_and_pipeline_parallelism.md) if it must be shared; add independent replicas if one already fits and the problem is aggregate load. | Communication cost, per-request latency, and cost per completed request. |
| Benchmarks look good but users still wait | [Replay representative arrivals](./14_production_performance.md), including bursts and varied lengths. Track successful requests that meet latency targets, queue depth, and errors. | Cancellation, overload behavior, and whether a deployment change can be rolled back. |

## A first serving experiment

With an available serving engine and a small supported model, hold the model revision, tokenizer, and generation settings fixed. First run a few single-user requests and separate startup from warm results. Then replay a mix of short and long requests with overlapping arrivals. Record TTFT, token gaps, complete-request latency, output tokens/s, failures, and peak device memory. Change **one** setting, such as a scheduling budget, and repeat the same workload. Before changing the setting, write down who you expect to benefit and who might wait longer.

Use the [vLLM walkthrough](./36_vllm_serving.md) for the concrete commands and [the serving capstone](./27_capstones_and_mastery.md#project-j-llm-serving-capacity-and-latency-study) for a fuller study. Collect the GPU measurements on your own hardware; the walkthrough does not claim measured server results. More specialized topics such as separating prefill and decode onto different machines, routing among replicas, or serving many adapters belong after the single-replica experiment: they add operational complexity, and the same measurements should justify it.
