---
title: "23 - Optimizer Steps and Fused Updates"
tags: [optimizers, training, fusion, memory]
---

# 23. Optimizer steps and fused updates

[Contents](../README.md) | [Previous](./22_triton_fused_attention.md) | [Next](./24_tensor_and_pipeline_parallelism.md)

> **Part V. Advanced training systems.** Parts I-IV built cost models, optimized ordinary PyTorch, and wrote Triton kernels. Part V applies those tools to the optimizer step and to [tensor and pipeline parallelism](./24_tensor_and_pipeline_parallelism.md). For serving, see [Part VIII](./34_inference_optimization_path.md).

Return to the line that actually changed a weight in our first classifier: `optimizer.step()`. In plain SGD, one weight update reads the weight and its gradient, subtracts the learning-rate-scaled gradient, and writes the new weight. AdamW does more: it also reads and updates two running statistics for each weight. The arithmetic for one weight is short, but a large model must move those values for millions or billions of weights. A computation that mostly reads and writes data in this fashion is called a **streaming workload**.

Start by counting the reads and writes for one weight. Then compare how PyTorch groups those updates across tensors. Keeping several operations in one kernel is called **fusion**; it can avoid writing and rereading intermediate results. Try PyTorch's implementations before opening the custom Triton example, which shows what the fused path has to preserve.

**Evidence and versions.** Flags and behavior were checked against PyTorch **v2.15.0** source and documentation and a CPU build (`2.15.0+cpu`) with Triton 3.9.0 in a Linux validation VM, where every runnable example executed on CPU (the Triton script under `TRITON_INTERPRET=1`). No GPU was measured. Bandwidths, model sizes, and launch overheads are hypothetical unless labeled as VM output.

## The optimizer step is a streaming workload

### Bytes per parameter

Read the following update as a recipe for a single weight $\theta$. The gradient $g$ comes from backward. AdamW carries two **moments**, running averages of $g$ and $g^2$, called $m$ and $v$. Because they start at zero, **bias correction** compensates for that initial pull toward zero. **Decoupled weight decay** shrinks $\theta$ separately instead of changing the gradient used to update the moments. With learning rate $\eta$, decay $\lambda$, and step $t$, PyTorch's AdamW performs:

$$
\begin{aligned}
\theta &\leftarrow \theta\,(1-\eta\lambda),\\
m &\leftarrow \beta_1 m + (1-\beta_1)\,g,\\
v &\leftarrow \beta_2 v + (1-\beta_2)\,g^2,\\
\theta &\leftarrow \theta-\frac{\eta}{1-\beta_1^{t}}\cdot\frac{m}{\sqrt{v}\,/\sqrt{1-\beta_2^{t}}+\epsilon}.
\end{aligned}
$$

For a tiny first step, take $g=-2$, $m=v=0$, $\beta_1=1/2$, and $\beta_2=3/4$. The new $m$ is $-1$ and the new $v$ is $1$. Those are the values saved for the next step; the bias-corrected values $-2$ and $4$ are only needed while evaluating this update. The bias correction factors depend only on $t$ and the betas, so they are scalars for a parameter group with the same step and betas.

**Predict:** Which of the four FP32 values read by the update does an ideal AdamW kernel not need to write back? **Check:** The gradient $g$ is input only. Read $\theta$, $g$, $m$, $v$ once and write $\theta$, $m$, $v$ once: $16+12=28$ bytes per parameter for about a dozen FLOPs. The ratio of work to bytes moved, or **arithmetic intensity**, is near 0.5 FLOP/byte, far below the [ridge point](./02_hardware_and_cost_models.md#arithmetic-intensity-and-the-roofline) where an accelerator goes from bandwidth-limited to compute-limited.

| One-pass update | Reads per parameter | Writes per parameter | Bytes |
| --- | --- | --- | --- |
| SGD, FP32 | $\theta$, $g$ | $\theta$ | 12 |
| SGD with momentum, FP32 | $\theta$, $g$, buffer | $\theta$, buffer | 20 |
| Adam/AdamW, FP32 | $\theta$, $g$, $m$, $v$ | $\theta$, $m$, $v$ | 28 |
| AdamW with AMSGrad, FP32 | adds $v_{\max}$ | adds $v_{\max}$ | 36 |
| AdamW, BF16 gradient, FP32 master weight, BF16 model copy | $g$ (2), master, $m$, $v$ | master, $m$, $v$, BF16 copy (2) | 28 |
| AdamW, FP32 parameter/gradient, BF16 moments | $\theta$, $g$, $m$ (2), $v$ (2) | $\theta$, $m$ (2), $v$ (2) | 20 |

Decay and bias correction add no traffic in a fused pass. These are floors for the update alone. Conventional [AMP](./07_precision_and_amp.md) keeps FP32 parameters and gradients, so the update is still 28 bytes, but `GradScaler` adds gradient passes. From the v2.15.0 CUDA sources: an explicit `unscale_` reads and writes every gradient (8 bytes, so about 36 with a fused step). Without it, `GradScaler.step` still runs the non-finite check over every gradient with an inverse scale of 1 (that kernel stores its result in place), and the fused kernel then writes the unscaled gradient back: about $8+28+4=40$ bytes. The **master-weight** recipe of [mixed-precision training](https://arxiv.org/abs/1710.03740) keeps a low-precision model copy for forward/backward and an FP32 copy for updates; reading a 2-byte gradient and writing a fresh 2-byte copy coincidentally also totals 28 bytes (30 with FP32-accumulated gradients).

### A bandwidth floor

For $P$ parameters, $b$ bytes per parameter, and sustained bandwidth $B$, no implementation can beat

$$
t_{\mathrm{step}} \ge \frac{bP}{B}.
$$

**Hypothetical example.** A 7-billion-parameter FP32 AdamW step moves $28 \times 7\times10^{9} = 196$ GB; at an assumed sustained 2 TB/s the floor is 98 ms--on *every* data-parallel replica holding full optimizer state. [Sharding](./13_distributed_training.md#135-sharding-solves-a-different-memory-problem) divides it: each of $R$ ranks updates $P/R$ elements.

Kernel-per-operation code pays more. The v2.15.0 single-tensor AdamW path issues eight elementwise kernels per tensor (`mul_` for decay, `lerp_`, `mul_` and `addcmul_` for $v$, `sqrt`, a division, `add_` for $\epsilon$, `addcdiv_`). Counting operands and ignoring cache reuse gives about 80 bytes per parameter, 2.9 times the floor.

### Launch counts

For many small tensors, host-side launch cost dominates instead of bytes. With $T$ tensors and $K$ operations per tensor:

- a per-parameter loop issues about $KT$ launches;
- a **foreach** (multi-tensor) implementation issues about $K\lceil T/L\rceil$ per device/dtype group, where $L$ is how many tensors one launch can carry;
- a **fused** implementation issues about $\lceil T/L\rceil$ per group, plus a small step-counter update.

On CUDA, `multi_tensor_apply` packs tensor addresses into kernel arguments. In v2.15.0 a launch over four lists (Adam's parameters, gradients, two moments) carries at most 36 tensors in builds with the 4 KB argument limit and 252 in CUDA 13+ builds (32 KB); launches are also split into 65,536-element chunks. Treat $L$ as release- and build-specific.

<!-- book-test: stdlib -->
```python
import math

P = 7e9            # hypothetical parameter count
BANDWIDTH = 2e12   # hypothetical sustained device bandwidth, bytes/s

# Ideal one-pass updates: (bytes read, bytes written) per parameter.
ONE_PASS = {
    "SGD, FP32": (4 + 4, 4),
    "SGD + momentum, FP32": (4 + 4 + 4, 4 + 4),
    "AdamW, FP32": (4 + 4 + 4 + 4, 4 + 4 + 4),
    "AdamW + AMSGrad, FP32": (5 * 4, 4 * 4),
    "AdamW, BF16 grad, FP32 master, BF16 copy": (2 + 4 + 4 + 4, 4 + 4 + 4 + 2),
    "AdamW, FP32 param/grad, BF16 moments": (4 + 4 + 2 + 2, 4 + 2 + 2),
}
# The single-tensor AdamW path as a sequence of FP32 kernels:
# (tensors read, tensors written) per element, ignoring cache reuse.
FOR_LOOP_ADAMW = [(1, 1), (2, 1), (1, 1), (2, 1), (1, 1), (1, 1), (1, 1), (3, 1)]

print(f"{'one-pass update':42s} {'B/param':>7s} {'GB/step':>8s} {'ms bound':>9s}")
for name, (reads, writes) in ONE_PASS.items():
    b = reads + writes
    print(f"{name:42s} {b:7d} {b * P / 1e9:8.0f} {1e3 * b * P / BANDWIDTH:9.1f}")
loop_bytes = 4 * sum(r + w for r, w in FOR_LOOP_ADAMW)
print(f"{'AdamW for-loop, op by op (estimate)':42s} {loop_bytes:7d} "
      f"{loop_bytes * P / 1e9:8.0f} {1e3 * loop_bytes * P / BANDWIDTH:9.1f}")
assert sum(ONE_PASS["AdamW, FP32"]) == 28 and loop_bytes == 80


def launches(tensors, ops, per_launch):
    batches = math.ceil(tensors / per_launch)
    return {"for-loop": tensors * ops, "foreach": batches * ops, "fused": batches}


counts = launches(tensors=400, ops=8, per_launch=36)
assert counts == {"for-loop": 3200, "foreach": 96, "fused": 12}
print("launches:", counts, "| floor at 5 us each (ms):",
      {k: round(v * 5e-3, 2) for k, v in counts.items()})

# Persistent bytes/parameter: (params, grads, optimizer state incl. master copy).
BUDGET = {
    "FP32 params/grads, FP32 AdamW": (4, 4, 8),
    "BF16 params/grads, FP32 master + AdamW": (2, 2, 12),
    "FP32 params/grads, BF16 AdamW moments": (4, 4, 4),
    "BF16 params/grads, FP32 master, 8-bit moments": (2, 2, 4 + 2),
    "BF16 everything, no master copy": (2, 2, 4),
    "FP32 SGD + momentum": (4, 4, 4),
    "FP32 Adafactor-style factored, no momentum": (4, 4, 0),
}
print(f"{'7B budget (excl. activations)':46s} {'B/param':>7s} {'GB':>6s}")
for name, parts in BUDGET.items():
    print(f"{name:46s} {sum(parts):7d} {sum(parts) * P / 1e9:6.0f}")
ranks = 8
zero1 = 2 + 2 + 12 / ranks
zero2 = 2 + (2 + 12) / ranks
zero3 = 16 / ranks
print(f"ZeRO over {ranks} ranks, GB/rank: stage1 {zero1 * P / 1e9:.1f}, "
      f"stage2 {zero2 * P / 1e9:.2f}, stage3 {zero3 * P / 1e9:.1f}")
assert math.isclose(zero1 * P / 1e9, 38.5) and math.isclose(zero3 * P / 1e9, 14.0)
link = 25e9  # hypothetical host link, bytes/s
print(f"offload: {4 * P / 1e9:.0f} GB of BF16 grads+params cross the link per step, "
      f"{4 * P / link:.2f} s serial at 25 GB/s")
```

For a hypothetical 400-tensor model, eight operations per tensor, and 36 tensors per launch: 3,200 launches for the loop, 96 for foreach, 12 for fused. At an assumed 5 µs per launch, the loop spends 16 ms just launching--small next to a 7B model's 98 ms floor, large next to a small model's math. The printed memory budget is discussed in [optimizer-state memory](#optimizer-state-memory).

## Three implementations in torch.optim

The **for-loop** (single-tensor) path issues several kernels per parameter tensor. The **foreach** path groups tensors by device and dtype and calls `torch._foreach_*` operations, one launch per operation per batch of tensors ("horizontal fusion" in the docs). The **fused** path adds vertical fusion: the whole update for a batch runs in one kernel such as `torch._fused_adamw_`.

Picture three small tensors, each needing two simple operations. In this idealized count the loop launches six kernels; grouping across tensors gives two launches; combining the two operations as well gives one. These are different savings: grouping removes launches, while combining operations can also keep intermediates off device memory. For one huge tensor, only the second mechanism helps in this model; real paths have the batching limits and extra work described below.

### Which optimizers and devices have which path

From the v2.15.0 documentation tables and source:

| Algorithm | Foreach | Fused (status by device) |
| --- | --- | --- |
| Adam, AdamW | yes | CUDA stable; CPU and MPS beta |
| SGD | yes | CPU, CUDA, MPS beta |
| Adagrad | yes | CPU only (beta) |
| Adadelta, Adamax, ASGD, NAdam, RAdam, RMSprop, Rprop | yes | none |
| Adafactor | explicit `foreach=True` only | none |
| LBFGS, SparseAdam, Muon | no | none |

Adafactor defaults to the loop because, per its docstring, foreach intermediates cost about one extra parameter-sized buffer and Adafactor is chosen when memory is tight.

### How the default is chosen

With neither flag set, `_default_to_fused_or_foreach` picks **foreach** only if `differentiable=False`, the code is not TorchScript, and every parameter's type is exactly `Tensor` or `Parameter` on a foreach device (`cuda`, `xpu`, `mtia`, or the private-use backend in v2.15.0). **Fused is never the default**; the documented reason is bake-in time, not speed. Consequences:

1. **CPU and MPS parameters default to the for-loop**, even where faster paths exist.
2. **Tensor subclasses fail the type check**, so FSDP2's DTensor parameters default to the loop unless you pass a flag (see [sharded gradients](#sharded-and-dtensor-gradients)).
3. **A tensor LR without `capturable=True` silently turns the default foreach off.**

`foreach=True` with `fused=True`, or `fused=True` with `differentiable=True`, raises at construction. Fused device/dtype validity is checked during lazy state initialization, so an unsupported parameter fails at the first `step()`. Passing `False` for either flag forces the loop. Foreach intermediates cost roughly one parameter-sized buffer of extra **peak** memory.

### capturable, differentiable, and tensor hyperparameters

`capturable=True` keeps the step counter on the parameters' device and computes bias corrections with tensor operations instead of host `.item()` reads, so the step can be captured in a [CUDA graph](./11_transfers_streams_and_graphs.md#114-cuda-graphs-replay-an-execution-not-python). Otherwise the loop and foreach paths deliberately keep `step` as a CPU scalar tensor; the fused path keeps it on the device either way. Capturing a step with `capturable=False` raises; the docstring warns that `capturable=True` can slow ungraphed runs. v2.15.0 accepts it only for `cuda`, `xpu`, `hpu`, `xla`, and private-use devices (the VM rejected CPU parameters). `differentiable=True` runs the step under grad mode for meta-learning; it disables the foreach default and is incompatible with fused.

Adam and AdamW accept `lr` and both `betas` as one-element tensors. Changing a tensor in place (`fill_`, which v2.15.0 LR schedulers use for tensor LRs) lets a captured graph or compiled function see the new value without re-capture or recompilation. Tensor LR with `foreach=True` requires `capturable=True`; otherwise the docstring recommends a float LR unless you use `fused=True`.

Fused Adam, AdamW, and SGD set `_step_supports_amp_scaling`: `GradScaler.step` hands them `grad_scale` and `found_inf` tensors, and the kernel unscales and skips the update on the device after an overflow (Adam and AdamW also roll back their step counter). The ordinary path instead synchronizes on the overflow flag with `.item()` every step. What the fused integration removes is that **host synchronization, not a gradient pass**: the finite check still scans every gradient (see the traffic estimate above).

### Comparing the paths on CPU

**Standalone example.** AdamW over 96 small CPU tensors: identical injected gradients for 20 steps, then the median of 50 timed steps on one intra-op thread (CPU fused AdamW is beta in v2.15.0).

```python
import copy
import statistics
import time

import torch

torch.manual_seed(23)
torch.set_num_threads(1)  # fewer scheduling effects; still not a GPU proxy
STEPS = 20
TIMED_STEPS = 50


def make_model() -> torch.nn.Module:
    layers = []
    for _ in range(24):
        layers += [torch.nn.Linear(64, 64), torch.nn.LayerNorm(64)]
    return torch.nn.Sequential(*layers)


base = make_model()
params = list(base.parameters())
grads = [
    [torch.randn_like(p) for p in params]
    for _ in range(STEPS)
]
print(f"PyTorch {torch.__version__}; {len(params)} parameter tensors; "
      f"{sum(p.numel() for p in params):,} elements; threads={torch.get_num_threads()}")

CONFIGS = {
    "for-loop": dict(foreach=False),
    "foreach": dict(foreach=True),
    "fused": dict(fused=True),
}


def run(config: dict) -> tuple[list[torch.Tensor], list[float]]:
    model = copy.deepcopy(base)
    opt = torch.optim.AdamW(
        model.parameters(), lr=1e-3, betas=(0.9, 0.999), weight_decay=0.01, **config
    )
    plist = list(model.parameters())
    for step_grads in grads:
        for p, g in zip(plist, step_grads):
            p.grad = g.clone()
        opt.step()
    final = [p.detach().clone() for p in plist]

    samples = []
    for _ in range(TIMED_STEPS):
        start = time.perf_counter()
        opt.step()
        samples.append(1e6 * (time.perf_counter() - start))
    return final, samples


results = {name: run(cfg) for name, cfg in CONFIGS.items()}
reference = results["for-loop"][0]

print(f"{'implementation':14s} {'max |diff| vs for-loop':>24s} {'median us/step':>15s}")
for name, (final, samples) in results.items():
    diff = max((a - b).abs().max().item() for a, b in zip(final, reference))
    print(f"{name:14s} {diff:24.3e} {statistics.median(samples):15.1f}")
    for a, b in zip(final, reference):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
print("All implementations agree within rtol=1e-5, atol=1e-6 after", STEPS, "steps.")
```

Three consecutive runs in the shared validation VM (102,912 elements):

| Implementation | Max absolute difference from for-loop | Median µs/step (three runs) |
| --- | --- | --- |
| for-loop | 0 | 1583, 1290, 1285 |
| foreach | 0 | 945, 893, 783 |
| fused | 1.19e-7 | 260, 252, 234 |

Loop and foreach were bitwise identical here; fused differed by one FP32 rounding step at unit scale because it evaluates the formula in another order. Earlier six-thread runs, while other jobs shared the VM, gave fused medians from 0.49 ms to 77 ms. Read the table as evidence of numerical agreement and a working harness, not speed: **CPU timing does not predict GPU behavior**, where launch overhead, batching limits, bandwidth, and asynchrony all differ. Measure on the target device with [chapter 03](./03_measurement_and_experiments.md#gpu-events-and-host-wall-time-answer-different-questions)'s discipline.

## The work around the step

Don't stop the memory ledger at `optimizer.step()`. The gradient may be read to undo loss scaling, read again to compute the clipping factor, and read and written to apply it. Unscaling converts gradients back to the original loss's units; clipping limits their norm. For one gradient of `2` scaled to `16`, clipping at norm `1` before unscaling gives `1/8` instead of `1`. The order of the passes in the diagram is a correctness requirement, not just a timing choice.

```mermaid
flowchart LR
    B["backward<br/>(grads written)"] --> U["scaler.unscale_<br/>read+write grads"]
    U --> C["clip_grad_norm_<br/>norm pass + scale pass"]
    C --> S["optimizer.step<br/>28 B/param one-pass"]
    S --> Z["zero_grad<br/>set_to_none: no kernel"]
    Z --> F["next forward"]
```

### zero_grad and the cost of zeros

`Optimizer.zero_grad` and `Module.zero_grad` default to `set_to_none=True`, which launches no kernel: the block returns to the caching allocator and the next backward installs a fresh gradient (stealing the incoming tensor when it can). `set_to_none=False` writes 4 bytes per FP32 parameter, per tensor--or batched with `torch._foreach_zero_` if the optimizer was built with `foreach=True` or `fused=True`. The [chapter 06](./06_autograd_and_training_loops.md#63-a-missing-gradient-is-not-a-gradient-containing-zero) semantics matter more than the bandwidth: `None` skips the update; zero still lets momentum and decay move the parameter.

`None` is a correctness bug for a custom consumer that reads gradients through a preallocated buffer, such as the [flat buffer below](#a-fused-adamw-in-triton-over-a-flat-buffer). Autograd accumulates in place into an existing `.grad`, preserving the alias, but after `None` the next backward allocates a fresh tensor outside the buffer. DDP's `gradient_as_bucket_view=True` handles this case: its v2.15.0 reducer copies a freshly allocated gradient into the bucket and re-points `.grad` at the bucket view. For DDP the choice is therefore a trade-off: an allocation and copy per step versus a zero fill, plus the usual `None`-versus-zero semantics.

### Gradient clipping is two more passes

`clip_grad_norm_` computes per-tensor norms (with `torch._foreach_norm` where supported, including CPU), takes the norm of norms, and multiplies every gradient by `clamp(max_norm / (total + 1e-6), max=1)`; v2.15.0 also exposes the halves as `torch.nn.utils.get_total_norm` and `clip_grads_with_norm_`. The multiply is unconditional by design, because asking "is clipping needed?" on the host would synchronize. Cost: a read pass plus a read-write pass, about 12 bytes per FP32 parameter--43% of AdamW's own floor.

`error_if_nonfinite=True` checks the norm in Python, a host synchronization, and raises; so does logging the norm with `.item()` each step. Under dynamic loss scaling, overflows are expected events for `GradScaler` to skip, so raising on them is usually the wrong policy.

### Ordering with GradScaler

The [AMP protocol](./07_precision_and_amp.md#74-scaling-clipping-and-step-skipping-form-one-protocol) is: scaled backward, `scaler.unscale_(optimizer)`, clip, `scaler.step`, `scaler.update`. After an explicit `unscale_`, `GradScaler.step` tells a fused optimizer not to unscale again but still passes the overflow flag. Without it, `step` runs the finite-check pass itself and the fused kernel unscales and writes gradients back, so neither ordering avoids a gradient pass; both avoid the host synchronization.

**Standalone CPU example.** `GradScaler("cpu")` with fused momentum SGD and an injected overflow on step 2, against an unscaled FP32 run and a run that clips **before** unscaling.

```python
import copy

import torch
import torch.nn.functional as F

torch.manual_seed(7)
base = torch.nn.Sequential(
    torch.nn.Linear(8, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1)
)
x, y = torch.randn(32, 8), torch.randn(32, 1)
MAX_NORM = 0.05


def make():
    model = copy.deepcopy(base)
    return model, torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, fused=True)


scaled, scaled_opt = make()       # scale -> unscale_ -> clip -> step
wrong, wrong_opt = make()         # scale -> clip -> step (clips scaled grads)
plain, plain_opt = make()         # FP32 reference without scaling
scaler = torch.amp.GradScaler("cpu", init_scale=2.0**12)
wrong_scaler = torch.amp.GradScaler("cpu", init_scale=2.0**12)

for step in range(4):
    overflow = step == 2
    scaled_opt.zero_grad(set_to_none=True)
    scaler.scale(F.mse_loss(scaled(x), y)).backward()
    if overflow:
        scaled[0].weight.grad[0, 0] = float("inf")  # simulate an FP16 overflow
    scaler.unscale_(scaled_opt)
    if overflow:
        try:
            torch.nn.utils.clip_grad_norm_(
                scaled.parameters(), MAX_NORM, error_if_nonfinite=True
            )
            raise AssertionError("expected a non-finite norm error")
        except RuntimeError:
            pass
    torch.nn.utils.clip_grad_norm_(scaled.parameters(), MAX_NORM)
    before = [p.detach().clone() for p in scaled.parameters()]
    old_scale = scaler.get_scale()
    scaler.step(scaled_opt)
    scaler.update()
    if overflow:
        assert scaler.get_scale() == old_scale / 2
        for b, p in zip(before, scaled.parameters()):
            assert torch.equal(b, p), "an overflowed step must not update"

    wrong_opt.zero_grad(set_to_none=True)
    wrong_scaler.scale(F.mse_loss(wrong(x), y)).backward()
    if not overflow:
        torch.nn.utils.clip_grad_norm_(wrong.parameters(), MAX_NORM)
        wrong_scaler.step(wrong_opt)
        wrong_scaler.update()

    if not overflow:
        plain_opt.zero_grad(set_to_none=True)
        F.mse_loss(plain(x), y).backward()
        torch.nn.utils.clip_grad_norm_(plain.parameters(), MAX_NORM)
        plain_opt.step()

for a, b in zip(scaled.parameters(), plain.parameters()):
    torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-7)
gap = max((a - b).abs().max().item() for a, b in zip(wrong.parameters(), plain.parameters()))
assert gap > 1e-4, gap
print(f"unscale_-then-clip matches the unscaled reference; clip-before-unscale differs by {gap:.2e}")
```

In the VM the correct order matched the unscaled run, the overflowed step left parameters untouched and halved the scale, and clipping before unscaling diverged by 1.8e-2 because the threshold hit gradients 4,096 times too large. The example uses SGD deliberately: Adam's $m/\sqrt{v}$ is nearly invariant to a constant gradient rescaling, so a short Adam test that clips every step can **hide** this bug.

### Sharded and DTensor gradients

A global norm needs a global reduction. Under DDP each rank holds full averaged gradients, so a local norm is global. Under [sharding](./13_distributed_training.md#135-sharding-solves-a-different-memory-problem) each rank owns a slice, and clipping by the norm of `grad.to_local()` gives every rank a different, too-small norm. FSDP2 gradients are DTensors, so `clip_grad_norm_` on them includes the cross-shard reduction; FSDP1 provides `FullyShardedDataParallel.clip_grad_norm_`. Test parameters from different device meshes (tensor parallel plus FSDP) explicitly on your release.

**Standalone CPU example (two processes).** Run with `torchrun --standalone --nproc-per-node 2 dtensor_clip.py`. It uses the `gloo` backend and a one-dimensional CPU mesh.

```python
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard, distribute_tensor


def main():
    dist.init_process_group("gloo")
    mesh = init_device_mesh("cpu", (dist.get_world_size(),))
    torch.manual_seed(0)  # identical full tensors on every rank
    full_weight = torch.randn(8, 4)
    full_grad = 3.0 * torch.randn(8, 4)
    true_norm = torch.linalg.vector_norm(full_grad)

    weight = torch.nn.Parameter(distribute_tensor(full_weight, mesh, [Shard(0)]))
    weight.grad = distribute_tensor(full_grad, mesh, [Shard(0)])
    shard_only = torch.linalg.vector_norm(weight.grad.to_local())  # the bug

    total = torch.nn.utils.clip_grad_norm_([weight], max_norm=1.0)
    total = total.full_tensor() if isinstance(total, DTensor) else total
    torch.testing.assert_close(total, true_norm)
    assert not torch.allclose(shard_only, true_norm)
    clipped = torch.linalg.vector_norm(weight.grad.full_tensor())
    torch.testing.assert_close(clipped, torch.tensor(1.0), rtol=1e-5, atol=1e-6)

    for flags in ({"foreach": False}, {"foreach": True}, {"fused": True}):
        param = torch.nn.Parameter(distribute_tensor(full_weight, mesh, [Shard(0)]))
        param.grad = distribute_tensor(full_grad, mesh, [Shard(0)])
        opt = torch.optim.AdamW([param], lr=1e-2, **flags)
        opt.step()
        reference = torch.nn.Parameter(full_weight.clone())
        reference.grad = full_grad.clone()
        torch.optim.AdamW([reference], lr=1e-2, foreach=False).step()
        torch.testing.assert_close(param.full_tensor(), reference.detach())

    if dist.get_rank() == 0:
        print(f"global norm {total.item():.4f}; rank-0 shard-only norm {shard_only.item():.4f}")
        print("Sharded clipping and AdamW steps match the unsharded reference.")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
```

In the VM the global norm was 18.41 and rank 0's shard-only norm 10.59, and all three AdamW paths reproduced the unsharded update. Elementwise AdamW needs no communication to shard; per-matrix optimizers (factored moments, orthogonalization) need parameter boundaries, one reason FSDP2's per-parameter sharding matters.

## Compiling the optimizer step

`torch.compile` can trace `optimizer.step()` and let Inductor fuse the foreach sequence into far fewer kernels--attractive for algorithms without a fused implementation (NAdam, RAdam, Adamax, your own update) and for absorbing neighboring elementwise work. From v2.15.0's `torch/_dynamo/variables/optimizer.py`:

- `_init_group` (lazy state creation) runs eagerly rather than traced, with guards on the resulting state; parameters are marked as static addresses, which helps CUDA graph capture.
- During tracing, `capturable` is treated as `True` for every group, so the traced step takes the tensor path instead of `.item()`; for fresh GPU parameters the step counter is placed on the device. Inductor then decides whether CUDA graphs are safe.
- `step` has explicit graph breaks around its body, so use `fullgraph=False`, as the official tutorial does.

Guards include Python scalars in `param_groups`: a scheduler changing a float LR fails `param_groups[0]['lr'] == 0.01`. The official LR-scheduler recipe therefore wraps the LR in a tensor, turning it into data.

**Standalone CPU example.** Needs a C++ toolchain for Inductor's CPU backend; `torch.compiler.set_stance("fail_on_recompile")` turns any recompilation into an error.

```python
import copy

import torch

torch.manual_seed(5)
base = torch.nn.Sequential(*[torch.nn.Linear(32, 32) for _ in range(6)])
x = torch.randn(16, 32)


def train(model, opt, sched, step_fn, steps):
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        model(x).square().mean().backward()
        step_fn()
        sched.step()


eager_model = copy.deepcopy(base)
eager_opt = torch.optim.AdamW(eager_model.parameters(), lr=torch.tensor(1e-2))
eager_sched = torch.optim.lr_scheduler.ExponentialLR(eager_opt, gamma=0.9)

model = copy.deepcopy(base)
opt = torch.optim.AdamW(model.parameters(), lr=torch.tensor(1e-2))
sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.9)


@torch.compile
def compiled_step():
    opt.step()


train(model, opt, sched, compiled_step, steps=3)          # warm-up and compile
with torch.compiler.set_stance("fail_on_recompile"):
    train(model, opt, sched, compiled_step, steps=5)      # LR keeps changing
train(eager_model, eager_opt, eager_sched, eager_opt.step, steps=8)

# Adam moves each element by at most about lr (1e-2) per step; 1e-5 is 0.1% of that.
gap = max((a - b).abs().max().item() for a, b in zip(model.parameters(), eager_model.parameters()))
assert gap < 1e-5, gap
print(f"Tensor LR: no recompiles over 5 changing LRs; max |compiled - eager| = {gap:.1e}")

torch.compiler.reset()  # Optimizer.step's code object is shared across instances
float_model = copy.deepcopy(base)
float_opt = torch.optim.AdamW(float_model.parameters(), lr=1e-2)
float_sched = torch.optim.lr_scheduler.ExponentialLR(float_opt, gamma=0.9)


@torch.compile
def float_lr_step():
    float_opt.step()


train(float_model, float_opt, float_sched, float_lr_step, steps=1)
try:
    with torch.compiler.set_stance("fail_on_recompile"):
        train(float_model, float_opt, float_sched, float_lr_step, steps=1)
    raise AssertionError("expected the first LR change to need a recompile")
except RuntimeError as error:
    print("Float LR: first change forced a recompile:", type(error).__name__)
train(float_model, float_opt, float_sched, float_lr_step, steps=1)  # recompiles
with torch.compiler.set_stance("fail_on_recompile"):
    train(float_model, float_opt, float_sched, float_lr_step, steps=4)
print("Float LR: no further recompiles after the guard was relaxed (this release).")
```

In the VM the tensor-LR step never recompiled and stayed within 1.9e-6 of eager. The tolerance derives from Adam's per-step movement of about `lr`: the traced capturable path computes bias corrections in FP32 tensors rather than Python float64, and generated code may reorder operations. The float-LR run recompiled once on the first change; Dynamo's automatic-dynamic policy then treated the value as symbolic. The tutorial describes recompiling every iteration on an older release. Either way, a tensor LR removes the guard.

Compiling helps when launches or extra passes dominate and no fused kernel exists, or to fuse your own additions (a weight EMA, a cast to a BF16 model copy). It costs compile time that grows with tensor count, recompiles when parameter groups change, and must be revalidated like any [compiled region](./08_torch_compile.md#86-validate-outputs-derivatives-and-state-together). For Adam, AdamW, or SGD on CUDA, try the one-line `fused=True` first.

## Optimizer-state memory

Persistent memory is parameters plus gradients plus optimizer state, before activations, foreach intermediates, communication buffers, and [allocator slack](./09_memory_and_checkpointing.md#91-allocated-reserved-and-externally-visible-are-different-quantities). The stdlib block computes this hypothetical 7B budget (decimal GB):

| Recipe (persistent state only) | Params | Grads | Optimizer state | B/param | 7B total |
| --- | --- | --- | --- | --- | --- |
| FP32 params/grads, FP32 AdamW | 4 | 4 | $m,v$: 8 | 16 | 112 GB |
| BF16 params/grads, FP32 master + AdamW | 2 | 2 | master, $m$, $v$: 12 | 16 | 112 GB |
| FP32 params/grads, BF16 moments | 4 | 4 | 4 | 12 | 84 GB |
| BF16 params/grads, FP32 master, 8-bit moments | 2 | 2 | 4 + about 2 | about 10 | about 70 GB |
| BF16 params/grads/moments, no master copy | 2 | 2 | 4 | 8 | 56 GB |
| FP32 SGD with momentum | 4 | 4 | 4 | 12 | 84 GB |
| FP32, factored second moment, no momentum | 4 | 4 | about 0 | about 8 | about 56 GB |
| BF16 + master (row 2), ZeRO-1 over 8 ranks | 2 | 2 | 12/8 | 5.5 | 38.5 GB/rank |
| Row 2, ZeRO-3 or FSDP full shard over 8 ranks | | | | 2 | 14 GB/rank |
| Row 2, optimizer state offloaded to CPU | 2 | 2 | 0 on device | 4 | 28 GB + 84 GB host |

Mixed precision **does not shrink** the Adam budget by itself: master weights keep it at 16 bytes per parameter, the $16\Psi$ of the [ZeRO paper](https://arxiv.org/abs/1910.02054). The levers:

- **Lower-precision moments.** v2.15.0 documents a functional recipe (`torch.optim.functional.adamw`, `fused=True`) in which the fused **CUDA** kernel loads BF16 moments, computes in FP32, and stores BF16, with FP32 parameters, gradients, and device step counters. Convergence must be validated.
- **Factored moments.** Adafactor ([Shazeer and Stern](https://arxiv.org/abs/1804.04235)) keeps row and column statistics instead of a full second moment: 8,192 values for a $4096\times4096$ weight instead of 16.8 million. v2.15.0's `torch.optim.Adafactor` stores `row_var`/`col_var` for matrices, `variance` for vectors, and no first moment--an algorithm change, not a memory flag.
- **Low-bit states.** Block-wise 8-bit optimizers ([Dettmers et al.](https://arxiv.org/abs/2110.02861), originally in bitsandbytes) store about one byte per state element plus per-block scales. The [torchao `optim` README](https://github.com/pytorch/ao/blob/main/torchao/optim/README.md) currently documents `AdamW8bit`, `AdamW4bit`, and `AdamWFp8` drop-in replacements (default block sizes 256, 128, and 256 respectively), implemented with tensor subclasses and relying on `torch.compile`; check the README for your release, and validate trajectories, not just memory.
- **Sharding.** ZeRO stages 1-3 shard optimizer state, then gradients, then parameters. `torch.distributed.optim.ZeroRedundancyOptimizer` shards an arbitrary optimizer's state across DDP ranks; FSDP full sharding approaches stage 3. Each rank also updates only its shard, dividing the step's bandwidth cost; [chapter 13](./13_distributed_training.md#135-sharding-solves-a-different-memory-problem) covers the added communication.
- **CPU offload.** Moving master weights and moments to the host ([ZeRO-Offload](https://arxiv.org/abs/2101.06840); torchao documents `CPUOffloadOptimizer` for one GPU) leaves about 4 bytes per parameter on the device. Hypothetically, 28 GB of BF16 gradients and parameters then cross a 25 GB/s link each step--1.12 s serially, before the host's memory-bound update. As in [chapter 09](./09_memory_and_checkpointing.md#96-offload-exchanges-device-capacity-for-transfer-and-host-capacity), that pays off only when each step does enough device work to hide it.

## A fused AdamW in Triton over a flat buffer

A one-pass AdamW is a simple Triton kernel *if* the parameters live in one contiguous buffer. The **flat-parameter design** allocates one FP32 buffer each for parameters, gradients, and both moments; each trainable parameter is rebound as a view of the parameter buffer, with `.grad` preset to the matching view of the gradient buffer. One launch then updates everything with exactly the 28-byte traffic.

**Kernel contract.** Four non-overlapping, equal-length, 1-D contiguous FP32 buffers on the target device, none requiring gradients. AdamW with decoupled decay; no AMSGrad or `maximize`. `step` (positive int) and `lr` (finite, non-negative) arrive as **host scalars**. Raw-pointer stores are invisible to autograd, so the wrapper calls `torch.autograd.graph.increment_version`; views share their base's version counter, so a forward that saved a parameter still detects the in-place update.

**Scalar precision.** Triton 3.9 passes an unannotated Python `float` to a GPU kernel as FP32 (`mangle_type` reports `fp32`), but the interpreter passes it through unconverted. A kernel that formed `1.0 - beta2` itself would therefore get exactly 0.001 under the interpreter but $1-\mathrm{fp32}(0.999)\approx 0.00099998713$ on a GPU, a $1.3\times10^{-5}$ relative error in $v$; a $\beta$ within about $3\times10^{-8}$ of 1 (half the FP32 spacing below 1) would round to exactly 1. So the wrapper forms every scalar expression ($1-\eta\lambda$, $1-\beta_1$, $1-\beta_2$, $\eta/(1-\beta_1^t)$, $\sqrt{1-\beta_2^t}$) in float64 on the host, as `torch.optim`'s non-capturable path does, and then rounds each through FP32 itself. Both execution modes then see identical values. The kernel uses only the $1-\beta$ forms, in PyTorch's two-sided `lerp` formulation, which stays exact at weight 1 ($\beta_1=0$).

**FlatAdamW contract.** Only trainable parameters are flattened; frozen ones keep `requires_grad=False` and stay outside the buffer. `torch.optim.AdamW` skips a parameter whose `.grad` is `None`. A flat buffer with permanently allocated gradients and one global step cannot: an unused parameter would still be decayed (1.0 to 0.999 at `lr*weight_decay=1e-3`). The class therefore **requires every trainable parameter to receive a gradient before every step**, checks it with `register_post_accumulate_grad_hook`, and raises instead of updating. Per-segment step counters and activity masks would lift this restriction at the cost of extra metadata traffic.

**Standalone Triton script.** Runs on a supported GPU or under `TRITON_INTERPRET=1`.

```python
import copy
import math
import os
from contextlib import nullcontext

import torch
import triton
import triton.language as tl

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
DEVICE = torch.device("cpu" if INTERPRET else "cuda")


def _device_guard(tensor: torch.Tensor):
    return torch.cuda.device(tensor.device) if tensor.is_cuda else nullcontext()


@triton.jit
def _lerp(start, end, weight):
    # PyTorch's two-sided lerp: exact at weight 0 and at weight 1.
    diff = end - start
    return tl.where(weight < 0.5, start + weight * diff, end - diff * (1.0 - weight))


@triton.jit
def _adamw_flat_kernel(
    P, G, M, V, n_elements,
    decay, one_minus_beta1, one_minus_beta2, eps, step_size, bias_correction2_sqrt,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offsets = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offsets < n_elements
    p = tl.load(P + offsets, mask=mask, other=0.0)
    g = tl.load(G + offsets, mask=mask, other=0.0)
    m = tl.load(M + offsets, mask=mask, other=0.0)
    v = tl.load(V + offsets, mask=mask, other=0.0)

    # Every scalar arrives precomputed; no 1 - beta is formed in FP32 here.
    p = p * decay                                  # 1 - lr * weight_decay
    m = _lerp(m, g, one_minus_beta1)
    v = _lerp(v, g * g, one_minus_beta2)
    denom = tl.sqrt(v) / bias_correction2_sqrt + eps
    p = p - step_size * (m / denom)                # step_size = lr / (1 - beta1**t)

    tl.store(P + offsets, p, mask=mask)
    tl.store(M + offsets, m, mask=mask)
    tl.store(V + offsets, v, mask=mask)


def _fp32(x: float) -> float:
    # GPU launches pass Python floats as fp32; the interpreter does not. Round
    # here so both execution modes see exactly the same scalar values.
    return float(torch.tensor(x, dtype=torch.float32))


def _overlaps(a: torch.Tensor, b: torch.Tensor) -> bool:
    a0, b0 = a.data_ptr(), b.data_ptr()
    a1 = a0 + a.numel() * a.element_size()
    b1 = b0 + b.numel() * b.element_size()
    return a0 < b1 and b0 < a1


def adamw_flat_(param, grad, exp_avg, exp_avg_sq, *, step, lr,
                betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2, block=1024):
    """One AdamW step, in place, on four flat FP32 buffers (no AMSGrad/maximize)."""
    buffers = {"param": param, "grad": grad, "exp_avg": exp_avg, "exp_avg_sq": exp_avg_sq}
    for name, t in buffers.items():
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"{name} must be a tensor")
        if t.dtype != torch.float32:
            raise TypeError(f"{name} must be float32, got {t.dtype}")
        if t.ndim != 1 or not t.is_contiguous():
            raise ValueError(f"{name} must be a 1-D contiguous buffer")
        if t.device.type != DEVICE.type or t.device != param.device:
            raise ValueError(f"{name} must be on {param.device} ({DEVICE.type} expected)")
        if t.numel() != param.numel():
            raise ValueError(f"{name} has {t.numel()} elements, expected {param.numel()}")
        if t.requires_grad:
            raise ValueError(f"{name} must not require grad; the kernel bypasses autograd")
    names = list(buffers)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if _overlaps(buffers[a], buffers[b]):
                raise ValueError(f"{a} and {b} must not share memory")
    if isinstance(step, bool) or not isinstance(step, int) or step < 1:
        raise ValueError("step must be a positive Python int (1 on the first update)")
    beta1, beta2 = (float(b) for b in betas)
    lr, eps, weight_decay = float(lr), float(eps), float(weight_decay)
    if not (math.isfinite(lr) and lr >= 0.0):
        raise ValueError("lr must be finite and non-negative")
    if not (0.0 <= beta1 < 1.0 and 0.0 <= beta2 < 1.0):
        raise ValueError("betas must lie in [0, 1)")
    if not (eps > 0.0 and weight_decay >= 0.0):
        raise ValueError("eps must be positive and weight_decay non-negative")
    if block < 16 or block & (block - 1):
        raise ValueError("block must be a power of two >= 16")
    n = param.numel()
    if n == 0:
        return
    # Form every scalar expression in float64 on the host, then round once.
    scalars = (
        1.0 - lr * weight_decay,
        1.0 - beta1,
        1.0 - beta2,
        eps,
        lr / (1.0 - beta1 ** step),
        math.sqrt(1.0 - beta2 ** step),
    )
    grid = (triton.cdiv(n, block),)
    with _device_guard(param):
        _adamw_flat_kernel[grid](
            param, grad, exp_avg, exp_avg_sq, n, *(_fp32(x) for x in scalars),
            BLOCK=block, num_warps=4,
        )
    # Raw-pointer stores bypass autograd's in-place bookkeeping; restore it.
    torch.autograd.graph.increment_version([param, exp_avg, exp_avg_sq])


class FlatAdamW:
    """Rebinds a module's trainable parameters as views of one flat buffer.

    Contract: frozen parameters stay outside the buffer, and every trainable
    parameter must receive a gradient before every step. torch.optim.AdamW
    skips a parameter whose .grad is None; one global step over a flat buffer
    cannot, so a missing gradient is an error rather than a silent update.
    """

    def __init__(self, module, *, lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2):
        if len(list(module.named_parameters())) != len(
            list(module.named_parameters(remove_duplicate=False))
        ):
            raise ValueError("tied/shared parameters are outside this example's contract")
        named = [(name, p) for name, p in module.named_parameters() if p.requires_grad]
        if not named or any(p.dtype != torch.float32 or p.device.type != DEVICE.type
                            for _, p in named):
            raise ValueError(f"expected trainable float32 parameters on {DEVICE.type}")
        total = sum(p.numel() for _, p in named)
        device = named[0][1].device
        self.flat_param = torch.empty(total, dtype=torch.float32, device=device)
        self.flat_grad = torch.zeros_like(self.flat_param)
        self.exp_avg = torch.zeros_like(self.flat_param)
        self.exp_avg_sq = torch.zeros_like(self.flat_param)
        self.params = []
        self._ready = set()
        offset = 0
        for name, p in named:
            n = p.numel()
            view = self.flat_param[offset:offset + n].view_as(p)
            view.copy_(p.detach())
            alias = torch.nn.Parameter(view, requires_grad=True)  # shares storage
            alias.grad = self.flat_grad[offset:offset + n].view_as(p)
            alias.register_post_accumulate_grad_hook(self._mark_ready)
            owner_name, _, leaf = name.rpartition(".")
            setattr(module.get_submodule(owner_name), leaf, alias)
            self.params.append((name, alias))
            offset += n
        self.hyper = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        self.step_count = 0

    def _mark_ready(self, param):
        self._ready.add(id(param))

    def zero_grad(self):
        self.flat_grad.zero_()  # one fill; never set the aliased grads to None
        self._ready.clear()

    def check_contract(self):
        lo = self.flat_grad.data_ptr()
        hi = lo + self.flat_grad.numel() * self.flat_grad.element_size()
        for name, p in self.params:
            if p.grad is None or not lo <= p.grad.data_ptr() < hi:
                raise RuntimeError(f"{name}: gradient escaped the flat buffer (set_to_none?)")
            if id(p) not in self._ready:
                raise RuntimeError(f"{name} received no gradient; AdamW would skip it")

    @torch.no_grad()
    def step(self, lr=None):
        self.check_contract()
        self.step_count += 1
        hyper = dict(self.hyper)
        if lr is not None:
            hyper["lr"] = lr
        adamw_flat_(self.flat_param, self.flat_grad, self.exp_avg, self.exp_avg_sq,
                    step=self.step_count, **hyper)
        self._ready.clear()


def _check_flat_kernel(n, weight_decay, betas=(0.9, 0.999), steps=6):
    gen = torch.Generator().manual_seed(1000 + n)
    p0 = torch.randn(n, generator=gen)
    ref_p = p0.to(torch.float64).clone().requires_grad_()
    ref = torch.optim.AdamW([ref_p], lr=1.0, betas=betas, eps=1e-8,
                            weight_decay=weight_decay, foreach=False)
    p = p0.to(DEVICE).clone()
    m, v = torch.zeros_like(p), torch.zeros_like(p)
    for step in range(1, steps + 1):
        magnitude = 10.0 ** torch.empty(n).uniform_(-4, 2, generator=gen)
        g = torch.randn(n, generator=gen) * magnitude
        if n > 2:
            g[::7] = 0.0
        lr = 1e-3 * (0.5 + 0.1 * step)  # a changing schedule, passed as a scalar
        ref.param_groups[0]["lr"] = lr
        ref_p.grad = g.to(torch.float64)
        ref.step()
        adamw_flat_(p, g.to(DEVICE), m, v, step=step, lr=lr, betas=betas,
                    weight_decay=weight_decay)
    state = ref.state[ref_p]
    for got, want in ((p, ref_p.detach()), (m, state["exp_avg"]), (v, state["exp_avg_sq"])):
        torch.testing.assert_close(got.cpu().double(), want, rtol=1e-5, atol=1e-6)


def _check_contract():
    good = [torch.zeros(8, device=DEVICE) for _ in range(4)]
    cases = [
        ((good[0], good[0], good[2], good[3]), {}),  # grad aliases param
        ((good[0].double(), *good[1:]), {}),
        ((torch.zeros(16, device=DEVICE)[::2], *good[1:]), {}),
        (tuple(good), {"step": 0}),
    ]
    for args, override in cases:
        kwargs = {"step": 1, "lr": 1e-3, **override}
        try:
            adamw_flat_(*args, **kwargs)
        except (TypeError, ValueError):
            continue
        raise AssertionError("contract violation was not rejected")
    empty = [torch.empty(0, device=DEVICE) for _ in range(4)]
    adamw_flat_(*empty, step=1, lr=1e-3)


def _check_trajectory(steps=5):
    torch.manual_seed(23)
    model = torch.nn.Sequential(
        torch.nn.Linear(7, 13), torch.nn.GELU(), torch.nn.LayerNorm(13),
        torch.nn.Linear(13, 3),
    ).to(DEVICE)
    model[2].requires_grad_(False)  # frozen parameters must stay frozen
    reference = copy.deepcopy(model)
    ref_opt = torch.optim.AdamW(reference.parameters(), lr=3e-3, weight_decay=0.05,
                                foreach=False)
    flat = FlatAdamW(model, lr=3e-3, weight_decay=0.05)
    assert not any(p.requires_grad for p in model[2].parameters())
    assert len(flat.params) == 4
    for _ in range(steps):
        x = torch.randn(32, 7, device=DEVICE)
        y = torch.randn(32, 3, device=DEVICE)
        flat.zero_grad()
        torch.nn.functional.mse_loss(model(x), y).backward()
        flat.step()
        ref_opt.zero_grad(set_to_none=True)
        torch.nn.functional.mse_loss(reference(x), y).backward()
        ref_opt.step()
        for a, b in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)


def _check_unused_parameter_rejected():
    model = torch.nn.ModuleDict(
        {"used": torch.nn.Linear(4, 4), "unused": torch.nn.Linear(4, 4)}
    ).to(DEVICE)
    flat = FlatAdamW(model, lr=1e-3)
    before = flat.flat_param.clone()
    flat.zero_grad()
    model["used"](torch.randn(2, 4, device=DEVICE)).sum().backward()
    try:
        flat.step()
    except RuntimeError:
        assert torch.equal(flat.flat_param, before)
        return
    raise AssertionError("a parameter without a gradient was updated")


def _benchmark():
    if INTERPRET:
        print("Skipping benchmark: interpreter timing says nothing about GPU speed.")
        return
    n = 64 * 1024 * 1024
    bufs = [torch.randn(n, device=DEVICE) * 1e-3 for _ in range(2)]
    bufs += [torch.zeros(n, device=DEVICE), torch.ones(n, device=DEVICE)]
    ms = triton.testing.do_bench(lambda: adamw_flat_(*bufs, step=10, lr=1e-6))
    print(f"flat Triton AdamW: {ms:.3f} ms, {28 * n / (ms * 1e-3) / 1e9:.0f} GB/s effective")


if __name__ == "__main__":
    if not INTERPRET and not torch.cuda.is_available():
        raise RuntimeError(
            "Run on a supported CUDA/ROCm GPU, or set TRITON_INTERPRET=1 for a CPU logic check."
        )
    for n in (1, 15, 1023, 1024, 1025, 4099):
        for wd in (0.0, 0.1):
            _check_flat_kernel(n, wd)
    _check_flat_kernel(1025, 0.1, betas=(0.0, 1.0 - 1e-8))  # betas at the edges
    _check_contract()
    _check_trajectory()
    _check_unused_parameter_rejected()
    print("Flat AdamW matches torch.optim.AdamW (rtol=1e-5, atol=1e-6).")
    _benchmark()
```

The kernel check runs six steps with a changing LR against an **FP64** `torch.optim.AdamW` reference, at sizes straddling the 1,024-element block, with gradient magnitudes from $10^{-4}$ to $10^{2}$ and exact zeros, plus edge betas $(0, 1-10^{-8})$. The tolerance `rtol=1e-5, atol=1e-6` reflects FP32 rounding near unit scale. The trajectory check trains a model with a frozen LayerNorm for five real forward/backward steps against FP32 `torch.optim.AdamW`. That tests the flat-buffer mechanics (in-place accumulation into aliased gradients) and that frozen weights stay frozen; its worst VM difference was 1.5e-8. A final check confirms that an unused parameter makes `step()` raise without touching the buffer. Each of these deliberate breakages made the script fail: removing the second bias correction, dropping `lr` from the decay factor, perturbing the first-moment update, using a one-sided lerp, and forming `1 - beta2` inside the kernel. The last one **passed** when the FP32 rounding of scalars was removed, which is exactly the GPU-only bug the rounding exposes.

Interpreter validation establishes indexing, boundary masking, arithmetic agreement with PyTorch, the host contract, and aliasing. It does **not** establish GPU code generation, register or occupancy behavior, stream interactions, or speed. On a GPU, the benchmark reports effective bandwidth $28n/t$ for comparison with the cost-model floor; compare it with `torch.optim.AdamW(fused=True)` on the same tensors, using the methods of [chapter 19](./19_triton_debugging_and_profiling.md).

### What the flat buffer costs

- **Construction order.** Flatten after the module reaches its final device and dtype (a dtype-changing `.to()` reassigns parameter data and breaks aliasing), then build the optimizer and any DDP/FSDP wrapper.
- **Gradient aliasing and skip semantics.** Never set gradients to `None`; `module.zero_grad()` defaults to `set_to_none=True` and breaks aliasing silently. Preallocated gradients also erase the `None` signal AdamW uses to skip unused parameters. This is why the script checks gradient addresses and per-parameter readiness before every step.
- **Checkpoints.** The module `state_dict` keeps per-parameter shapes, but optimizer state is flat; `torch.optim` interoperability needs an offset map.
- **Hyperparameter groups.** Excluding biases and norms from decay, or mixing dtypes, needs one buffer per group or per-element metadata--the grouping foreach does by device and dtype.
- **Sharding.** FSDP1 flattened, concatenated, and chunked parameters, so shards cut through tensors; the v2.15.0 FSDP2 documentation describes DTensor dim-0 per-parameter sharding instead, for simpler reasoning and sharded state dicts. Elementwise AdamW is indifferent; per-matrix optimizers are not.
- **Alignment and layout.** Segments start at arbitrary offsets, which can defeat vectorized loads in per-parameter kernels (implementations often pad), and non-contiguous memory formats do not map to a 1-D view.

### Multi-tensor alternatives, and why PyTorch's fused path comes first

The alternative keeps parameters separate and passes a device table of base addresses and lengths, mapping each program to a (tensor, chunk) pair--what `multi_tensor_apply` does. It avoids every constraint above at the cost of an indirection and a metadata budget; in Triton it requires building typed pointers from integer addresses, which is harder to get right and validate.

For Adam, AdamW, and SGD, `fused=True` already provides one-pass multi-tensor CUDA kernels with in-kernel `GradScaler` handling, capturable mode, tensor LRs, AMSGrad and `maximize`, BF16 moments, standard checkpoints, and upstream maintenance. Write your own update only to change the algorithm or fuse work PyTorch does not (clipping, an EMA, stochastic rounding into BF16 weights, a quantized state format), and keep it only if it beats `fused=True` on the target.

## Designing an optimizer experiment

### Measure the optimizer's share

Decide whether you are timing just the update or everything after backward that prepares parameters for the next forward. A faster update that leaves clipping and gradient clearing untouched might barely change the latter. Measure both boundaries and report the fraction of total step time spent in the region you actually changed.

In v2.15.0, `step` and `zero_grad` emit profiler ranges named `Optimizer.step#<Class>.step` and `Optimizer.zero_grad#<Class>.zero_grad`, so no loop changes are needed.

**Standalone CPU example.**

```python
import torch
from torch.profiler import ProfilerActivity, profile, record_function


def optimizer_share(width, depth, batch, foreach):
    torch.manual_seed(0)
    model = torch.nn.Sequential(*[torch.nn.Linear(width, width) for _ in range(depth)])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=foreach)
    x = torch.randn(batch, width)

    def train_step():
        with record_function("train_step"):
            opt.zero_grad(set_to_none=True)
            model(x).square().mean().backward()
            opt.step()

    for _ in range(3):
        train_step()  # lazy optimizer state, allocator warm-up
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        for _ in range(10):
            train_step()
    events = {e.key: e for e in prof.key_averages()}
    step_us = events["train_step"].cpu_time_total
    opt_us = events["Optimizer.step#AdamW.step"].cpu_time_total
    return opt_us / step_us


print(f"PyTorch {torch.__version__}, CPU only; shares are not GPU predictions")
for label, cfg in {
    "128 tiny layers (16x16), batch 8": dict(width=16, depth=128, batch=8),
    "4 wide layers (512x512), batch 512": dict(width=512, depth=4, batch=512),
}.items():
    for foreach in (False, True):
        share = optimizer_share(foreach=foreach, **cfg)
        print(f"{label:36s} foreach={foreach!s:5s} optimizer share {100 * share:5.1f}%")
```

Three VM runs gave optimizer shares of 42-48% (loop) and 37-39% (foreach) for 256 tiny tensors versus 7-11% for eight large ones, where foreach even measured higher--a reminder that CPU samples are noisy and CPU foreach is not GPU foreach. On CPU, operators run synchronously, so a range's CPU time approximates elapsed time. **On a GPU it does not**: it measures launch work while kernels run later. Read device-kernel time under the range in the [timeline](./04_profiling_and_diagnosis.md#a-timeline-reading-method), and count unscaling, clipping, and clearing as one post-backward phase. By Amdahl's law, removing a 5% phase entirely yields at most 1.053x.

### When the step is worth optimizing

The optimizer matters when steps are short relative to the update: small models at high step rates (reinforcement learning, small fine-tunes), many small tensors (deep stacks of norms and biases, adapters with thousands of tiny matrices), small per-step batches, and large replicated models whose memory-bound step costs tens of milliseconds on every DDP rank. It matters little when large matrix multiplications dominate and the step is already fused or sharded. State each change as a falsifiable hypothesis ("fused AdamW removes N launches and 52 bytes per parameter"), predict it from the cost model, and test it with the [experiment workbook](../appendices/c_experiment_workbook.md).

### Verifying trajectory equivalence

Equivalence has levels; establish them in order.

1. **Step-level:** from copied parameters and empty state, inject identical gradients and compare parameters **and** optimizer state (including `step`) after several updates, using an FP64 reference for small cases and a tolerance derived from the per-step update size.
2. **Loop-level:** run real forward/backward with identical data order and RNG for tens of steps. Differences grow because rounding feeds back through gradients; bound them and confirm the growth is smooth, not a jump.
3. **Outcome-level:** for long runs, bitwise agreement is neither expected nor required; compare validation-metric distributions across seeds, as in [chapter 07](./07_precision_and_amp.md#76-validate-quality-at-the-level-where-mistakes-matter). Also test checkpoint interchange in both directions between fused and for-loop runs, since they keep the step counter on different devices.

## Exercises

1. Derive the one-pass bytes per parameter for FP32 SGD with momentum and Nesterov, then the bandwidth floor for a hypothetical 1.3-billion-parameter model at a sustained 1.5 TB/s. How does the floor change if every rank in an 8-way ZeRO-1 group updates only its shard?
2. A model has 600 parameter tensors on one CUDA device, all FP32. Using the v2.15.0 limit of 36 four-list tensors per launch (4 KB build) and eight operations per tensor for foreach, estimate launches for the loop, foreach, and fused AdamW paths. What changes in a CUDA 13+ build?
3. A CUDA AMP loop calls `clip_grad_norm_(..., error_if_nonfinite=True)` after `unscale_` and logs `scaler.get_scale()` every step. Identify every host synchronization and the behavioral problem.
4. Make the Triton kernel **capturable**. What must change so that a CUDA graph replay applies a different learning rate and the correct bias correction each step? What numerical trade-off appears?
5. A colleague's flat-buffer run stops learning after the first step, with no error. Their loop calls `model.zero_grad()` instead of `FlatAdamW.zero_grad()`. Explain the failure and how the chapter's script detects it.
6. Using the budget table, choose a recipe for full fine-tuning of the hypothetical 7B model on eight 80 GB devices with 20 GB per device reserved for activations. Justify the choice and name what you must validate.

### Solutions

<details markdown="1">
<summary>Solution 1</summary>

Nesterov changes the formula, not the operands: read $\theta$, $g$, buffer (12 bytes), write $\theta$, buffer (8 bytes), so 20 bytes per parameter. The floor is $20 \times 1.3\times10^{9} / 1.5\times10^{12} \approx 17.3$ ms. Under ZeRO-1 each rank updates $P/8$ elements: about 2.2 ms per rank, plus an all-gather of updated parameters that belongs to the communication budget, not the optimizer's.

</details>

<details markdown="1">
<summary>Solution 2</summary>

Loop: $600 \times 8 = 4800$. Foreach: $\lceil 600/36\rceil = 17$ batches per operation, about $17\times8=136$ launches (approximate, since each foreach operation has its own list depth and limit). Fused: about 17 plus step-counter updates. With 252 tensors per launch, fused needs $\lceil600/252\rceil = 3$ batches; large tensors can still add launches through element chunking.

</details>

<details markdown="1">
<summary>Solution 3</summary>

`error_if_nonfinite=True` synchronizes to evaluate its check in Python; `get_scale()` synchronizes to read the scale; with a non-fused optimizer, `scaler.step` synchronizes on the overflow flag. Behaviorally, dynamic scaling *expects* occasional overflow, and the clip call raises on exactly the steps the scaler would skip. Use `error_if_nonfinite=False`, log the scale infrequently, and prefer a fused optimizer so skipping stays on the device.

</details>

<details markdown="1">
<summary>Solution 4</summary>

A graph replays recorded kernel arguments, so host scalars freeze at capture. Pass `lr` and `step` as pointers to one-element device tensors, load them in the kernel, and compute $1-\beta^t$ on the device (for example $\exp_2(t\log_2\beta)$). Increment `step` with a device operation inside the captured region and update `lr` with `fill_` between replays. Trade-off: FP32 bias corrections lose precision where $1-\beta_2^t$ is small (about $10^{-5}$ relative at $t=1$ for $\beta_2=0.999$)--the effect seen when the compiled step was compared with eager. Validate against an FP64 reference.

</details>

<details markdown="1">
<summary>Solution 5</summary>

`Module.zero_grad()` defaults to `set_to_none=True`, dropping the aliased `.grad` views; the next backward allocates ordinary gradients outside `flat_grad`. The kernel keeps reading the stale buffer--the last gradient accumulated before aliasing broke--so parameters move along an outdated direction instead of learning from new data. `FlatAdamW.check_contract` verifies before every step that each `.grad` address lies inside the flat buffer (and that each parameter received a gradient) and raises otherwise.

</details>

<details markdown="1">
<summary>Solution 6</summary>

About 60 GB per device remain for persistent state. Replicated BF16 plus master (112 GB) and even 8-bit moments (about 70 GB) do not fit; ZeRO-1 (38.5 GB), ZeRO-2 (26.25 GB), and full sharding (14 GB) do, before unsharded-layer temporaries and communication buffers. Start with full sharding or ZeRO-2 and a standard FP32-master AdamW: it leaves headroom, keeps the optimizer's numerics, and also divides the step's bandwidth cost, so low-bit states are unnecessary. Validate the measured per-rank peak, step- and loop-level equivalence against a small unsharded reference, and global-norm clipping.

</details>

## Summary

The optimizer step is a memory-bound stream: 28 bytes per parameter for one-pass FP32 AdamW, more when unfused, repeated on every replica; with many small tensors, launches dominate instead. `torch.optim` defaults to foreach only for plain tensors on foreach-capable accelerators and never to fused; fused Adam, AdamW, and SGD cooperate with `GradScaler` without host synchronization, while `capturable` and tensor LRs serve graphs and compilation. Clearing, unscaling, and clipping are extra passes with synchronization hazards, and sharded gradients need a global norm. State memory shrinks through precision, factoring, sharding, or offload, each with its own cost. The flat-buffer Triton AdamW shows what one-pass fusion demands--and why the maintained fused path comes first. Measure the optimizer's share before optimizing, and verify equivalence at step, loop, and outcome levels.

## Official reading

- [`torch.optim` documentation, v2.15.0](https://github.com/pytorch/pytorch/blob/v2.15.0/docs/source/optim.md): implementation categories, default and fused-support tables, functional API with BF16 moments, step hooks.
- [`torch/optim/optimizer.py`](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/optim/optimizer.py), [`adam.py`](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/optim/adam.py), and [`adamw.py`](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/optim/adamw.py), v2.15.0: default selection, `capturable`, tensor hyperparameters, and the three AdamW paths.
- [`torch/nn/utils/clip_grad.py`, v2.15.0](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/nn/utils/clip_grad.py) and [`torch/amp/grad_scaler.py`, v2.15.0](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/amp/grad_scaler.py): clipping passes and the fused-optimizer scaling contract.
- [AMP documentation](https://github.com/pytorch/pytorch/blob/v2.15.0/docs/source/amp.md) and [AMP examples](https://github.com/pytorch/pytorch/blob/v2.15.0/docs/source/notes/amp_examples.md), v2.15.0: unscale-before-clip ordering.
- [`MultiTensorApply.cuh`, v2.15.0](https://github.com/pytorch/pytorch/blob/v2.15.0/aten/src/ATen/native/cuda/MultiTensorApply.cuh): per-launch tensor and chunk limits.
- [FSDP2 `fully_shard` documentation, v2.15.0](https://github.com/pytorch/pytorch/blob/v2.15.0/docs/source/distributed.fsdp.fully_shard.md): per-parameter DTensor sharding and optimizer requirements.
- Official tutorials: [compiled optimizer](https://github.com/pytorch/tutorials/blob/main/recipes_source/compiling_optimizer.rst) and [compiled optimizer with an LR scheduler](https://github.com/pytorch/tutorials/blob/main/recipes_source/compiling_optimizer_lr_scheduler.py).
- [torchao low-bit and offload optimizers README](https://github.com/pytorch/ao/blob/main/torchao/optim/README.md).
- Papers: [Adam](https://arxiv.org/abs/1412.6980), [Decoupled Weight Decay Regularization (AdamW)](https://arxiv.org/abs/1711.05101), [Mixed Precision Training](https://arxiv.org/abs/1710.03740), [Adafactor](https://arxiv.org/abs/1804.04235), [8-bit Optimizers via Block-wise Quantization](https://arxiv.org/abs/2110.02861), [ZeRO](https://arxiv.org/abs/1910.02054), and [ZeRO-Offload](https://arxiv.org/abs/2101.06840).

[Contents](../README.md) | [Previous](./22_triton_fused_attention.md) | [Next](./24_tensor_and_pipeline_parallelism.md)
