---
title: "11. Transfers, Streams, and CUDA Graphs"
tags: [pytorch, optimization, cuda, streams, cuda-graphs]
---

# 11. Transfers, streams, and CUDA graphs

[Book](../README.md) | [Previous](./10_data_pipeline.md) | [Next](./13_distributed_training.md)

In [chapter 10](./10_data_pipeline.md), a batch ended up in CPU memory. Now follow it across to the GPU: Python can submit the copy and move on while the device is still working. A **CUDA stream** is an ordered queue of device work. One queue might copy the next batch while another runs the model on the current batch, but putting work in two queues does not tell either queue when its inputs are safe to use.

First draw what can run together, then draw the dependency between copy and compute, and finally mark when each buffer can be reused. These are three independent checks: **overlap, ordering, and storage lifetime**. The first script puts those checks into practice; the second uses a repeated launch sequence to show what CUDA graph replay saves and what it leaves unchanged.

> **CUDA-only scope.** Both standalone examples require a CUDA-enabled PyTorch build and one NVIDIA GPU. Contracts were checked against PyTorch **v2.15.0** official sources. They are syntax/source checked, not locally GPU-executed; there is no CPU fallback that purports to validate CUDA behavior.

## 11.1 Pinned memory and the meaning of nonblocking

The host is the CPU side. Ordinary host memory is **pageable**: the operating system can move its pages. CUDA transfers may need to stage data through **pinned** (page-locked) memory, a stable source for direct memory access (DMA), where hardware handles the transfer. Pinning itself costs time and consumes a limited host resource. Calling `pin_memory()` immediately before every transfer adds a host copy and can lose to an ordinary transfer. Prefer producing pinned batches ahead of consumption, as in [chapter 10](./10_data_pipeline.md).

`tensor.to(device, non_blocking=True)` requests avoiding a host-side synchronization where supported. It does **not** promise simultaneous copy and computation. Pageable staging, unavailable copy engines, dependencies, small transfers, bandwidth contention, and stream placement can prevent overlap.

In particular, copying an input and then consuming it on the **same stream** serializes those two operations. Useful overlap usually means transferring batch $n+1$ while computing batch $n$, with pinned source memory, independent work, a separate stream, and capable hardware.

| Queue | First interval | Next interval |
| --- | --- | --- |
| Copy | Transfer A | Transfer B |
| Compute | Wait for A | Run model on A |

**Predict.** Can the model start on B as soon as it finishes A?

<details markdown="1">
<summary>Check which copy needs to finish</summary>

Only if B's transfer has finished too. The dependency is between each batch and its own copy, not between the compute stream and every copy on the copy stream. An **event** is a marker in a stream; recording it just after B's copy gives the compute stream a point to wait for.

</details>

**Hypothetical worked scenario.** A transfer takes 4 ms and computation 10 ms. Serialized execution needs 14 ms/batch. An ideal two-stage pipeline approaches $\max(4,10)=10$ ms/batch after filling, not 4 ms. Its first result still needs roughly 14 ms, and the final drain remains. Shared memory-system contention may increase either stage's duration.

## 11.2 Ordering and lifetime are different obligations

A stream preserves its own operation order. Different streams have no implicit application-level dependency relationship.

- `consumer.wait_event(ready)` orders future consumer work after the event.
- `consumer.wait_stream(producer)` waits for work already submitted to the producer when the wait is established; it is not a permanent relationship.
- `tensor.record_stream(consumer)` tells the caching allocator about another stream's use of that tensor, preventing premature storage reuse after Python releases it. It does **not** insert a data dependency.

Thus a cross-stream consumer typically needs both an ordering edge and lifetime protection. Retaining tensors and explicitly joining their uses back to the allocation stream can replace `record_stream`, but requires disciplined ownership.

Host buffers introduce another hazard: after submitting an asynchronous host-to-device (H2D) copy, **do not mutate or refill its pinned source until that copy completes**. Keeping the Python object alive prevents deallocation, not mutation. GPU stream waits do not stop the CPU from executing `zero_()` on that host buffer. A buffer pool needs a copy-completion event before returning a source slot to its producer. Likewise, asynchronous device-to-host (D2H) results must not be read on the CPU before completion.

## 11.3 A small, lifetime-safe transfer pipeline

**Standalone example - CUDA inference.** Three pinned sources are retained unchanged until the consumer stream completes. This intentionally simple finite example uses more host retention than a bounded production ring. It makes no speed claim; numerical assertions are outside any benchmark.

```python
import torch


@torch.inference_mode()
def run_pipeline():
    if not torch.cuda.is_available():
        raise RuntimeError("This example requires CUDA")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    model = torch.nn.Linear(128, 64).to(device).eval()
    hosts = [torch.randn(32, 128, pin_memory=True) for _ in range(3)]
    compute = torch.cuda.current_stream(device)
    copy_stream = torch.cuda.Stream(device=device)
    copy_stream.wait_stream(compute)

    def stage(host):
        with torch.cuda.stream(copy_stream):
            batch = host.to(device, non_blocking=True)
            ready = torch.cuda.Event()
            ready.record(copy_stream)
        return batch, ready

    pending = stage(hosts[0])
    outputs = []
    for index in range(len(hosts)):
        batch, ready = pending
        compute.wait_event(ready)
        batch.record_stream(compute)
        if index + 1 < len(hosts):
            pending = stage(hosts[index + 1])
        outputs.append(model(batch))

    compute.synchronize()
    for output, host in zip(outputs, hosts):
        torch.testing.assert_close(output, model(host.to(device)))
    return outputs


if __name__ == "__main__":
    run_pipeline()
```

The initial stream wait also protects initialization and allocator history associated with the current stream. Each readiness event covers exactly its transfer; waiting on the entire copy stream after prefetching another batch could unnecessarily wait for that later copy too. Recording device-buffer use on the compute stream protects storage allocated on the copy stream. Retaining `hosts` separately protects source ownership.

The example queues the next transfer before the current model invocation, permitting overlap rather than forcing it. Profile a real workload to establish whether overlap occurs. More streams do not create more PCIe bandwidth.

## 11.4 CUDA graphs replay an execution, not Python

CUDA graphs reduce repeated CPU submission overhead by capturing a launch sequence and replaying it. They do not automatically fuse kernels, reduce tensor traffic, or repair a slow decoder. Distinguish CUDA graph capture from the compiler graphs in [chapter 08](./08_torch_compile.md), although compilers may use CUDA graphs internally.

Replay uses the same captured virtual addresses. Imagine capturing `out = 2 * static_input` with input values `[1, 3]`. Predict what happens if you point the Python name `static_input` at a new tensor containing `[5, 6]`: the graph still reads its original address. Copy `[5, 6]` **into** the original storage instead and the replay can produce `[10, 12]`. Keep input, output, model state, and graph alive. Shapes, layouts, and the captured operation sequence must remain compatible. Python branches execute during capture, not per replay; data-dependent Python control flow and CPU/GPU synchronization such as `.item()` are unsuitable. The 2.15 documentation permits a branch on GPU data only when it is expressed with `torch.cond`.

Warm up on a side stream before capture so initialization and library setup happen outside the captured region. `torch.cuda.graph` supplies a capture stream; raw capture methods have additional stream responsibilities. During capture, exclude other noncaptured CUDA work in the process. RNG has specialized graph-safe rules: do not infer that every random generator or state-management operation is capturable.

**Hypothetical amortization.** Suppose a serialized launch-bound request falls from 100 to 48 microseconds, while warmup/capture costs 30 ms. Break-even is approximately $30{,}000/(100-48)=577$ replays. If ordinary launch and execution already overlap, adding their durations would overstate the opportunity.

## 11.5 Safe, fixed-shape inference capture

**Standalone example - CUDA, inference only.** This stateless evaluation model has no dropout, optimizer, changing buffers, concurrent callers, or dynamic shapes. Requests and output clones use one current stream. The warmup count is illustrative, not universally sufficient for arbitrary models.

```python
import torch


@torch.inference_mode()
def run_graph():
    if not torch.cuda.is_available():
        raise RuntimeError("This example requires CUDA")
    torch.cuda.set_device(0)
    model = torch.nn.Sequential(
        torch.nn.Linear(16, 32),
        torch.nn.ReLU(),
        torch.nn.Linear(32, 4),
    ).cuda().eval()
    static_input = torch.zeros(8, 16, device="cuda")
    current = torch.cuda.current_stream()
    warmup = torch.cuda.Stream()
    warmup.wait_stream(current)
    with torch.cuda.stream(warmup):
        for _ in range(3):
            model(static_input)
    current.wait_stream(warmup)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_output = model(static_input)

    saved = []
    for value in (0.25, 1.0):
        request = torch.full_like(static_input, value)
        static_input.copy_(request)
        graph.replay()
        result = static_output.clone()
        torch.testing.assert_close(result, model(request))
        saved.append(result)
    torch.cuda.synchronize()
    return saved


if __name__ == "__main__":
    run_graph()
```

The clone matters: returning `static_output` repeatedly would return aliases overwritten by later replays. Copy, replay, and clone are ordered on the same stream. A concurrent service needs separate static-buffer ownership or explicit serialization; it cannot safely let two requests overwrite one input slot.

Do not transplant this into training unchanged. Optimizer state, gradient allocation, AMP scaling, RNG, and parameter updates introduce additional contracts; the official CUDA notes show whole-network capture including the optimizer step, and `torch.cuda.make_graphed_callables` captures chosen modules' forward and backward work separately. `torch.compile(mode="reduce-overhead")` from [chapter 08](./08_torch_compile.md) instead manages static buffers, warmup, and per-shape graphs automatically, trading explicit control for convenience. Captured memory pools and one graph per shape bucket can also increase retained memory; measure the entire deployed graph set.

## 11.6 Exercises

### 1. Why did nonblocking not overlap?

A timeline shows H2D immediately followed by its model kernels on one stream.

<details markdown="1">
<summary>Solution</summary>

The kernels depend on that copy, and same-stream ordering serializes them. Stage a future batch on another stream while the current batch computes, then wait only when its input is needed. Verify pinned sources and actual hardware overlap.

</details>

### 2. Is an event enough?

A tensor allocated on a copy stream is consumed after an event wait, then its Python reference disappears.

<details markdown="1">
<summary>Solution</summary>

The event establishes readiness, not allocator knowledge of later consumer work. Record the consumer stream on the tensor or explicitly retain and join its lifetime. Otherwise its storage can be reused before consumption completes.

</details>

### 3. Can a source slot be reused after enqueue?

An application enqueues H2D, then immediately decodes the next sample into that pinned buffer.

<details markdown="1">
<summary>Solution</summary>

No. DMA may still read it, producing mixed old/new values. Reuse only after the transfer's completion event is complete; another free ring slot can preserve concurrency without globally synchronizing the device.

</details>

### 4. Why do saved graph results all change?

A service stores references to the graph's static output.

<details markdown="1">
<summary>Solution</summary>

Every replay writes the same storage. Clone outputs before the next overwrite, preserving stream order, or use a correctly synchronized output-buffer pool. Include copies and graph setup in the relevant [experiment boundaries](../appendices/c_experiment_workbook.md).

</details>

## Summary

Host asynchrony, hardware overlap, execution ordering, and storage lifetime are distinct. Events order work; `record_stream` protects allocator reuse; source ownership prevents mutation. CUDA graphs trade flexibility and retained memory for lower repeated submission cost.

## Official references

Checked 2026-12-01.

- [CUDA semantics, PyTorch v2.15.0](https://github.com/pytorch/pytorch/blob/v2.15.0/docs/source/notes/cuda.md): streams, pinned memory, warmup, graph constraints, and replay.
- [Tensor API documentation source, v2.15.0](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/_tensor_docs.py): `record_stream` and `copy_`.
- [Official pinned-memory/nonblocking tutorial source](https://github.com/pytorch/tutorials/blob/main/intermediate_source/pinmem_nonblock.py): overlap requirements and host-buffer mutation hazards; this moving reference contains hardware-specific measurements, not guarantees.

[Book](../README.md) | [Previous](./10_data_pipeline.md) | [Next](./13_distributed_training.md)
