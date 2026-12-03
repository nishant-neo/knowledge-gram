---
title: "35 - Serve a Classifier with NVIDIA Triton Inference Server"
tags: [inference, serving, nvidia-triton]
---

# 35. Serve a classifier with NVIDIA Triton Inference Server

[Contents](../README.md) | [Previous: Production performance](./14_production_performance.md) | [Next: vLLM](./36_vllm_serving.md)

In [chapter 12](./12_inference_attention_and_quantization.md) we predicted a class from four numbers in the same Python process that held the model. What if the caller is a different program? We need something to load the model, accept inputs over a network, run the prediction, and send back the scores. **NVIDIA Triton Inference Server** does that. It is not the Triton language for writing GPU kernels.

We'll follow one request from a JSON body to a model output, check it against local PyTorch, then see whether several requests can share one model call. The lab pins the server to NVIDIA's `25.08-py3` image as a teaching baseline, not a production version recommendation. Use a disposable Linux x86-64 Docker environment with access to NVIDIA's container registry; this example explicitly runs the model on **CPU** and does not require GPU passthrough. Container execution wasn't verified on the book's authoring machine.

## 1. Give the server a model and a contract

The **model repository** is a directory the server reads. It contains the model named `classifier`, a numbered version (`1`), and the configuration that describes its inputs and outputs. A **backend** is the part of the server that knows how to execute a particular model format. Here we use PyTorch's LibTorch backend with a TorchScript artifact. TorchScript is used for this specific backend path, not as a recommendation for all new PyTorch exports.

The export writes two things for different readers. The server needs `models/classifier/1/model.pt`, the executable model. The client needs `fixture.json`, four known inputs and their expected outputs from local PyTorch. Don't use the server's own responses as expected answers: a mismatched model version could be consistently wrong.

Save the following as `export_classifier.py` in a fresh lab directory and run `python export_classifier.py` with CPU PyTorch. The fixed random weights let us check serving mechanics without downloading a model. The resulting scores aren't evidence of classifier accuracy.

```python
import json
from pathlib import Path

import torch
from torch import nn

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2)).eval()
rows = torch.randn(4, 4)
version = Path("models/classifier/1")
version.mkdir(parents=True, exist_ok=True)

with torch.no_grad():
    exported = torch.jit.trace(model, rows[:1])
    torch.testing.assert_close(exported(rows), model(rows))
    exported.save(str(version / "model.pt"))
    fixture = {"rows": rows.tolist(), "scores": model(rows).tolist()}
Path("fixture.json").write_text(json.dumps(fixture), encoding="utf-8")
```

Save this as `models/classifier/config.pbtxt`:

```text
name: "classifier"
platform: "pytorch_libtorch"
max_batch_size: 8
input [{ name: "INPUT__0" data_type: TYPE_FP32 dims: [4] }]
output [{ name: "OUTPUT__0" data_type: TYPE_FP32 dims: [2] }]
instance_group [{ kind: KIND_CPU count: 1 }]
```

The `__0` suffix identifies the first input or output. The `dims` list describes **one example** because batching is enabled. Sending one example therefore uses shape `[1, 4]` and returns `[1, 2]`. `max_batch_size` says that the model accepts batches up to eight; it does not, by itself, tell the server to combine separate requests.

**Predict:** If a caller sends three examples in one request, what shapes cross the interface? **Check:** `[3, 4]` in and `[3, 2]` out. That's an explicit client batch, distinct from the server receiving three `[1, 4]` requests and grouping them itself.

## 2. Start the server and check the response

```bash
docker run --rm --name triton-classifier \
  -p 127.0.0.1:8100:8000 -p 127.0.0.1:8102:8002 \
  --mount "type=bind,source=$PWD/models,target=/models,readonly" \
  nvcr.io/nvidia/tritonserver:25.08-py3 \
  tritonserver --model-repository=/models --strict-readiness=true
```

In another terminal, wait until the server reports ready, then check the model:

```bash
curl -fsS http://127.0.0.1:8100/v2/health/ready
curl -fsS http://127.0.0.1:8100/v2/models/classifier/versions/1
```

Save the client below as `check_classifier.py`. It uses only Python's standard library. Each call sends one row to the versioned endpoint and compares both returned scores to PyTorch. Run `python check_classifier.py --workers 1` from the lab directory for one request at a time, or use `--workers 8` to allow overlap.

Trace one row before running the load test: the client puts four numbers in `INPUT__0`; Triton uses the name and shape in the config to pass a tensor to LibTorch; the response carries two scores in `OUTPUT__0`. Readiness tells you the server can accept work. The numeric comparison tells you this particular route produces the expected result.

```python
import argparse
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from time import perf_counter
from urllib.request import Request, urlopen

parser = argparse.ArgumentParser()
parser.add_argument("--workers", type=int, choices=(1, 8), default=1)
args = parser.parse_args()
fixture = json.loads(Path("fixture.json").read_text(encoding="utf-8"))
url = "http://127.0.0.1:8100/v2/models/classifier/versions/1/infer"


def infer(index):
    payload = {
        "inputs": [{
            "name": "INPUT__0", "shape": [1, 4], "datatype": "FP32",
            "data": fixture["rows"][index],
        }],
        "outputs": [{"name": "OUTPUT__0"}],
    }
    request = Request(url, json.dumps(payload).encode(),
                      {"Content-Type": "application/json"})
    started = perf_counter()
    with urlopen(request, timeout=10) as response:
        output, = json.load(response)["outputs"]
    elapsed_ms = (perf_counter() - started) * 1000
    expected = fixture["scores"][index]
    if (output["name"] != "OUTPUT__0" or output["shape"] != [1, 2]
            or output["datatype"] != "FP32" or len(output["data"]) != 2
            or not all(math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-6)
                       for a, b in zip(output["data"], expected))):
        raise RuntimeError(f"Incorrect scores for fixture row {index}: {output}")
    return elapsed_ms


for index in range(len(fixture["rows"])):
    infer(index)
with ThreadPoolExecutor(max_workers=args.workers) as pool:
    samples = sorted(pool.map(infer, list(range(len(fixture["rows"]))) * 32))
p95 = samples[math.ceil(0.95 * len(samples)) - 1]
print(f"{len(samples)} requests passed; median={median(samples):.2f} ms, "
      f"p95={p95:.2f} ms")
```

Each timing starts inside the client worker and ends after reading the response. It includes HTTP and server waiting, but not waiting for a worker in the client's own pool.

## 3. Let the server combine requests

Run the client with eight workers before enabling batching. Stop the server, append the following to `config.pbtxt`, restart, and repeat with the same client and model:

```text
dynamic_batching { max_queue_delay_microseconds: 2000 }
```

Now the server can combine compatible requests into a single model execution. The delay setting lets the batcher wait briefly for more requests; it is **not** a guarantee that every request leaves the queue in 2 ms. A busy model instance can make requests wait longer. Try the one-worker run too: when no other request is arriving, waiting to batch can hurt.

**Predict:** If the counters rise by 12 inferences and four executions, did the server keep requests separate? **Check:** No. Each request carries one example here, so there were three examples per execution *on average*. A mix of small and large batches could give the same ratio; it does not mean every batch held three.

Use the counters to check whether batching actually occurred:

```bash
curl -fsS http://127.0.0.1:8102/metrics | grep -E '^nv_inference_(count|exec_count)\{'
```

For `model="classifier",version="1"`, subtract the counters before a run from those after it. Divide the increase in inference count by the increase in execution count. In this lab each request supplies one example; a ratio above `1` means at least some executions combined requests. The client includes four warm-up calls, so these deltas include them too. Compare the ratio alongside p95; a fuller batch is not a win if it pushes users over their latency target. This bounded client tests overlapping requests, not realistic production arrival rates.

## 4. Diagnose the first failure

| What you see | Check first |
| --- | --- |
| Server starts, but the model isn't ready | Container logs, the repository mount, the numbered version directory, and the backend/image compatibility. A weights-only file is not the TorchScript program exported here. |
| Server rejects the request | Check the model version, tensor names, `FP32` type, and `[1, 4]` shape. The request includes the batch dimension even though the config omits it. |
| Requests succeed but batching does not happen | Compare counter deltas, then check client overlap and whether the server loaded the updated config. |
| Batching works but p95 grows | Sweep the queue delay and offered load. Decide the acceptable p95 before choosing a setting. |

Stop the server with Ctrl+C. Keep the ports bound to localhost for this lab. A real deployment also needs controlled model loading, authentication at the serving boundary, request limits, monitoring, and rollback; see [production performance](./14_production_performance.md).

**Next:** A classifier takes one model pass per request. A language model may take dozens. [Chapter 36](./36_vllm_serving.md) shows why batching those requests is a different job.

## Further reading

- [Triton 25.08 model configuration](https://github.com/triton-inference-server/server/blob/r25.08/docs/user_guide/model_configuration.md), [batcher](https://github.com/triton-inference-server/server/blob/r25.08/docs/user_guide/batcher.md), and [metrics](https://github.com/triton-inference-server/server/blob/r25.08/docs/user_guide/metrics.md)
- [Triton 25.08 PyTorch backend](https://github.com/triton-inference-server/pytorch_backend/blob/r25.08/README.md)
