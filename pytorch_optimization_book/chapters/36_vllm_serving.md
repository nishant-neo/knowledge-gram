---
title: "36 - Serve and Benchmark an LLM with vLLM"
tags: [inference, serving, vllm]
---

# 36. Serve and benchmark an LLM with vLLM

[Contents](../README.md) | [Previous: NVIDIA Triton Inference Server](./35_nvidia_triton_inference_server.md) | [Next: Retrieval case study](./26_retrieval_case_study.md)

The classifier in the previous chapter answered each request with one forward pass. Now imagine a request for a paragraph. After we send the first token, it isn't finished: it keeps its place in GPU memory and needs more model passes. A second request can arrive while the first is still generating. **vLLM** is an inference engine and HTTP server that organizes that work.

We'll start with one streaming request, then test what changes when eight can be in flight. You don't need to write a Triton kernel or install NVIDIA Triton Inference Server. This lab uses a Linux x86-64 host with a supported NVIDIA GPU, Docker with GPU access, and access to download the container and public model. It pins **vLLM 0.10.2** to make the options below reproducible; review current supported releases for production. The lab was checked against that release's sources, but the GPU server and benchmarks were not run on the authoring machine.

## 1. Start one replica with one GPU

A **replica** is an independently running copy of the serving system. Start with one so you can explain what changes before adding a load balancer or more GPUs:

```bash
docker run --rm --name vllm-lab --gpus '"device=0"' --shm-size=1g \
  -p 127.0.0.1:8200:8000 \
  --mount type=volume,source=vllm-lab-models,target=/root/.cache/huggingface \
  vllm/vllm-openai:v0.10.2 \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --max-model-len 2048 \
  --max-num-seqs 8 \
  --gpu-memory-utilization 0.80
```

Wait for startup, then run `curl -fsS http://127.0.0.1:8200/v1/models`. The response lists the model ID to send in requests. The named volume keeps downloaded weights and tokenizer files between runs.

| Setting | What to picture |
| --- | --- |
| `--max-model-len 2048` | The context limit for one request includes the input and generated tokens. Long prompts leave less room for the answer. |
| `--max-num-seqs 8` | The scheduler can process up to eight sequences in one iteration. More incoming requests can still wait in line. |
| `--gpu-memory-utilization 0.80` | The engine uses this fraction of GPU memory as its budget for model execution and cache sizing. It isn't a GPU activity target or isolation from other processes. |

**Predict:** A formatted prompt already takes 2,000 tokens. Can it leave room to generate 64 with a 2,048-token context limit? **Check:** No; at most 48 fit. Count the formatted prompt, not just the words the user typed: chat roles and separators can use tokens too.

Use the same model and tokenizer snapshot throughout. For a reproducible report, record the resolved snapshot and image digest; to freeze them before the experiment, mount a trusted, complete local model snapshot and pass its in-container path to both `--model` options below. The public model name in the quickstart can otherwise resolve to a newer snapshot.

## 2. Watch one response arrive

```bash
curl -fsS -N http://127.0.0.1:8200/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen/Qwen2.5-0.5B-Instruct",
    "messages": [{"role": "user", "content": "Explain a GPU warp in two short sentences."}],
    "temperature": 0,
    "max_tokens": 48,
    "stream": true
  }'
```

`-N` disables curl's output buffering. The response is a stream of **server-sent events**: look for `data:` lines whose `choices[0].delta.content` adds text, then the final `[DONE]` marker. The first event may only announce the assistant role. Also, one chunk isn't guaranteed to correspond to exactly one tokenizer token. This command makes streaming visible; don't use the output by eye as a latency measurement.

In the server, **prefill** works through the prompt and produces the first output token. **Decode** uses a growing [KV cache](./25_llm_serving_systems.md#kv-cache-memory-is-the-capacity-limit) to continue the answer. With **continuous batching**, the engine can admit another request when space opens instead of making it wait until the entire original group finishes. By contrast, the classifier lab's dynamic batch groups requests before a single model call.

Picture two available slots. A and B have both started generating when C arrives. B finishes first; A still has several tokens to go. **Predict:** Must C wait for A? **Check:** No. If the scheduler has token and cache capacity, it can start C while continuing A. A sequence slot is not a guarantee of admission: the new request also needs room for its work and cache.

## 3. Measure one user, then overlapping users

Run the matching vLLM client **inside** the server container. Here `127.0.0.1:8000` is the container's own server port, not the host mapping. For this synthetic test use raw text completions rather than chat formatting, so chat-template overhead doesn't change the workload. The smoke test above still checks the chat path.

```bash
for concurrency in 1 8; do
  docker exec vllm-lab vllm bench serve \
    --backend openai --endpoint /v1/completions \
    --base-url http://127.0.0.1:8000 \
    --model Qwen/Qwen2.5-0.5B-Instruct \
    --dataset-name random --seed 7 --num-prompts 128 \
    --random-input-len 256 --random-output-len 64 --random-range-ratio 0 \
    --ignore-eos --request-rate inf --max-concurrency "$concurrency" \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95 \
    || break
done
```

The seed makes the synthetic request sequence repeatable. `--ignore-eos` is for the synthetic test: it helps hold the output length fixed rather than letting an early end-of-sequence token change the comparison. `--request-rate inf` with a concurrency cap is a **closed-loop saturation test**: the client fills any free slot rather than replaying user arrivals. Run a warm-up trial before collecting numbers, then repeat both orders. Since the client shares the server host, consider a separate load generator when client CPU usage is significant.

| Record | How to read it |
| --- | --- |
| Successful requests, errors, and output tokens/s | More tokens/s means higher aggregate throughput. Check how many requests actually finished and how many tokens they produced before comparing. |
| TTFT p50/p95 | Median and 95th percentile of time to first token as observed by the benchmark client. It can include queueing as well as prefill. |
| ITL p50/p95 and TPOT p50/p95 | Inter-token latency (ITL) measures gaps between streamed outputs; time per output token (TPOT) summarizes the average after the first token for each request. With one token per chunk and gaps of 10, 10, and 70 ms, TPOT is 30 ms but the stream still stalled for 70 ms. |
| End-to-end latency p95 | How long slower requests take to finish, not just how quickly they start. |

Predict the trade-off before running: overlapping requests may raise throughput while some requests wait longer. Write down what actually happened. If you have a latency target, also count the fraction of offered requests that complete within it, keeping timeouts and failures visible. For instance, if 100 were sent, 96 finished and 84 finished on time, 84% met the target. A faster aggregate result that misses the target is not a serving win.

## 4. Change one thing and check the consequences

Start by changing only `--max-num-seqs` and rerun the same input sequence, output length, and concurrency. Check the server's `/metrics` on `127.0.0.1:8200` for running/waiting request counts and KV-cache usage. Those observations help distinguish “the server queued more requests” from “generation itself slowed down.” Then try a second experiment using a mix of short and long prompts with a controlled arrival rate. The synthetic fixed-length run is not a production workload.

| Symptom | Next check |
| --- | --- |
| Model fails before accepting requests | Read startup logs. Check GPU visibility, supported hardware, model files, and memory available to this replica. |
| Requests fail at longer prompt lengths | Compare prompt tokens plus requested output tokens against the configured context limit. Don't hide failures by reporting only successful requests. |
| TTFT grows under load | Check the waiting queue and prompt lengths. This alone doesn't tell you whether prefill or queueing is responsible. |
| Long streams pause or memory stays near its limit | Check cache pressure, scheduling, and concurrency. Try a smaller workload or a different scheduler budget before changing multiple settings. |

For a basic cancellation drill, start a long streaming request and stop its client with Ctrl+C. Watch the running-request metrics and send another short request. Check that the server remains responsive and that work from the canceled request eventually stops; don't assume that closing the connection immediately releases every cache block. For deployment, add controlled admission, authentication, representative quality checks, and rollback as in [chapter 14](./14_production_performance.md). Changing precision or decoding settings is a separate experiment that needs a quality check, not just a speed comparison.

Stop the server with Ctrl+C in its terminal. The model cache volume remains for later runs.

## Which server should I start with?

Start with **NVIDIA Triton Inference Server** when the job is hosting models through different backends and the priority is a consistent serving interface. Start with **vLLM** when the primary job is streaming autoregressive text and measuring the queue, cache, and decode behavior that comes with it. These are different layers, not a rule that you must always deploy both. Start with the simplest setup that meets the workload and test it before adding another serving layer.

## Further reading

- [vLLM 0.10.2 Docker setup](https://github.com/vllm-project/vllm/blob/v0.10.2/docs/deployment/docker.md)
- [vLLM 0.10.2 serving benchmark source](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/benchmarks/serve.py)
