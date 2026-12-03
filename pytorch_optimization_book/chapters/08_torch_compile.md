---
title: "08. Compilation with torch.compile"
tags: [pytorch, optimization, compilation, dynamo, inductor]
---

# 08. Compilation with torch.compile

[Book](../README.md) | [Previous](./07_precision_and_amp.md) | [Next](./09_memory_and_checkpointing.md)

Imagine `y = x.square() + 1`. In eager PyTorch, the square is one operation and the addition is another. A compiler looking at both together might compute each final value without first writing a whole tensor of squares. Combining operations this way is called **fusion**. It is an opportunity, not a promise: the compiler might choose a different implementation, and it has to spend time setting it up.

We'll follow what happens on the first call, what PyTorch can reuse on the next call, and what happens if the input shape changes. Then we'll compare results and timing against eager execution. Keep first-call time separate from repeated-call time, just as in [chapter 03](./03_measurement_and_experiments.md).

API statements were checked against PyTorch 2.15.0 sources. Backend availability and generated kernels depend on the installed build, compiler toolchain, device, and release.

## 8.1 What gets captured, and what gets optimized?

TorchDynamo observes Python execution and captures supported tensor operations into FX graphs. The backend lowers these graphs into executable work. The default backend, Inductor, can generate kernels and call existing libraries rather than replacing every operation with custom code.

For training, AOTAutograd participates in constructing forward/backward programs and their partitioning. Compiling a model does not automatically mean that the data loader, logging, scheduler, and optimizer update are all compiled. Those belong to the region only if deliberately included and supported.

Fusion is valuable when it removes a costly boundary. An eager sequence that reads an activation, writes an intermediate, then reads that intermediate again may become one kernel. But a library matrix multiplication dominating runtime leaves less opportunity for surrounding pointwise fusion. Likewise, compilation cannot remove an essential device-to-host dependency requested by application logic.

Start with a stable tensor-heavy module or function. Expand the boundary only when the measured trace justifies doing so. This isolates capture problems from unrelated Python input processing.

## 8.2 Guards are executable assumptions

Imagine that the compiler prepared a version for the classifier's contiguous batch of shape `(32, 4)`. It cannot blindly use that version for every future input. It first checks what that version assumed. Think of the following as a decision sketch, not a promise to generate exactly one version per shape:

```text
new input -> does an existing version's guard pass?
              yes -> reuse that version
              no  -> try capturing another version, or run eagerly
```

A captured region is specialized under assumptions about its inputs and environment. **Guards** check those assumptions before reusing compiled code. They can cover tensor shape, stride, dtype, device, gradient requirements, module state, Python values, and object identity.

**Pause and predict:** In a straightforward tensor computation with no value-dependent Python, which change is more likely to invalidate a guard: replacing the contents of a `(32, 4)` FP32 input or passing a `(32, 4)` BF16 input?

<details markdown="1">
<summary>Check what the existing version assumed</summary>

The dtype change is the likely candidate. Changing ordinary values without changing guarded properties generally leaves the version reusable. Check the actual guards rather than assuming this from a slow call; the logging section shows how.

</details>

Changing a tensor's ordinary data values does not inherently require recompilation. Changing an input from contiguous to transposed may. A Python float used as a coefficient can be specialized by value, so repeatedly changing it may produce variants even when tensor shapes stay fixed.

On a call, the runtime looks for an existing variant whose guards pass. If none applies, it may trace and compile another variant. Repeated failures can reach the recompilation limit (in 2.15, `torch._dynamo.config.recompile_limit`, default 8; `torch.compile` also accepts a per-call `recompile_limit`), after which that code runs eagerly. Increasing a limit without understanding the failed guard merely allows more expensive specialization. In tests, `torch.compiler.set_stance("fail_on_recompile")` turns an unexpected recompilation into an error instead of a silent slowdown.

An optimizer or scheduler inside the compiled boundary can introduce changing Python learning rates or counters. Compiling only the model can avoid those particular guards, although it also leaves optimizer overhead outside the optimized region.

## 8.3 Graph breaks are not the same as recompilation

Think about two calls to the same function. A **break** is about where capture stops *within* a call: for example, the compiler may hand control back to Python for logging before capturing more tensor work. A **recompile** is about what can be reused *between* calls: a later input may not match any existing variant. A function can compile again for a new dtype without ever breaking its graph.

A **graph break** occurs when capture cannot continue through some code. With the normal `fullgraph=False` behavior, supported regions can be compiled around unsupported Python execution. A **recompilation** instead means previously captured variants cannot serve a later call. A program can have either problem, both, or neither.

Reading tensor values with `.item()` and branching in Python on tensor data commonly cause capture problems. Some scalar-capture cases are supported or configurable, but capturing a scalar does not automatically represent arbitrary data-dependent control flow. In 2.15, `fullgraph=True` also turns on scalar-output and dynamic-output-shape capture by default, so `.item()` can become an unbacked symbolic value instead of a break; a Python branch on that value still fails to capture.

Move diagnostic printing and Python reporting outside a performance-critical region. Where appropriate, express elementwise selection with tensor operations. However, `torch.where` generally evaluates both branch expressions: replacing a Python branch with an invalid logarithm or division in the unused branch can introduce non-finite gradients. A syntactic rewrite is not sufficient evidence of semantic equivalence.

`fullgraph=True` is a useful diagnostic: require the selected function to be captured as one graph or raise an error at a break. It does **not** promise one GPU kernel, guaranteed speed, or a portable exported artifact. A deliberate boundary around an awkward helper can be better than rewriting the entire application to satisfy full-graph capture. When the awkward code is your own kernel or extension call, registering it as a custom operator lets the compiler keep it as one opaque graph node instead of breaking; [chapter 20](./20_triton_backward_and_custom_ops.md) builds that contract for Triton kernels.

## 8.4 Choose knobs according to the cost you are attacking

The core interface is `torch.compile(model_or_function, backend=..., mode=..., fullgraph=..., dynamic=...)`. Keep the wrapper outside hot loops so calls reuse the intended compiled callable.

| Knob | Meaning and trade-off |
| --- | --- |
| `backend="inductor"` | Default optimizing backend; requires a functioning target toolchain |
| `mode="default"` | Balanced baseline; start here |
| `mode="reduce-overhead"` | Attempts to reduce launch/Python overhead, including CUDA graphs where applicable; can retain workspace memory |
| `mode="max-autotune"` | Spends more work selecting implementations on supported devices; enables CUDA graphs by default on GPU |
| `mode="max-autotune-no-cudagraphs"` | Similar tuning objective without CUDA graph use |
| `fullgraph=True` | Reject graph breaks within the selected boundary |
| `dynamic` | Controls the attempt to generalize tensor sizes |

Modes are bundles of backend policies, not ordered quality levels. More tuning can lose overall when runs are short. CUDA graph behavior has applicability constraints and can change retained memory; connect this choice to [Chapter 09](./09_memory_and_checkpointing.md).

**Worked amortization budget - hypothetical, not measured:** let initial compilation cost $C=12$ seconds, eager time $T_e=3$ ms/call, and warmed compiled time $T_c=2$ ms/call. Compilation wins only when

$$
C+NT_c<NT_e
\quad\Longrightarrow\quad
N>\frac{C}{T_e-T_c}=12000.
$$

Additional variants add compilation costs. Cache hits can reduce them, but are not grounds for hiding cold starts from a deployment budget. Report first-use cost, warmed execution, and the actual shape distribution separately. If $T_c\geq T_e$, more repetition does not amortize a positive compilation cost.

## 8.5 Dynamic shapes and bucketing are competing resource policies

With `dynamic=None`, the default behavior attempts to generalize sizes after relevant shape changes. `dynamic=False` requests static specialization. `dynamic=True` attempts more dynamic capture up front; unsupported operations or required specialization can still prevent a single variant from serving everything. To generalize only a dimension you know will vary, call `torch._dynamo.mark_dynamic(x, dim)` on that input before the first compiled call.

Dynamic shape support is not support for arbitrary rank changes or arbitrary Python control flow. A branch on sequence length can partition a symbolic size range into guarded cases. Data-dependent output sizes add another layer of constraints.

Bucketing reduces shape variety by padding inputs to a small set of sizes. It can improve reuse but performs extra arithmetic and uses more memory. Padding length 130 to 256 creates about $256^2/130^2\approx3.88$ times as many dense attention score positions; that ratio does not describe the whole model. Padding masks, positions, outputs, and loss denominators must preserve the intended task.

Compare dynamic execution, sensible buckets, and static specialization using the real distribution, including rare large inputs. A final short batch can create a new specialization even when almost every other batch is identical. Dropping it just to simplify compilation changes the dataset and update schedule.

## 8.6 Validate outputs, derivatives, and state together

`torch.compile(module)` wraps behavior around the module's parameters; it does not produce an independent reference model. Deep-copy before constructing the candidate. Keep training mode, precision policy, inputs, and optimizer setup equivalent.

**Standalone CPU correctness script.** Requires PyTorch 2.x (checked against 2.15) plus a working CPU Inductor toolchain (a C++ compiler). It compiles a small training-mode model and checks three updates; the tolerances are illustrative screening thresholds, not universal acceptance criteria. No AMP, stochastic layer, or timing is involved.

```python
import copy

import torch
import torch.nn.functional as F

torch.manual_seed(8)
eager = torch.nn.Sequential(
    torch.nn.Linear(4, 8),
    torch.nn.BatchNorm1d(8),
    torch.nn.Tanh(),
    torch.nn.Linear(8, 2),
).train()
candidate = copy.deepcopy(eager)
compiled = torch.compile(
    candidate, backend="inductor", fullgraph=True, dynamic=False
)
opt_eager = torch.optim.SGD(eager.parameters(), lr=0.03, momentum=0.9)
opt_candidate = torch.optim.SGD(
    candidate.parameters(), lr=0.03, momentum=0.9
)
tolerance = {"rtol": 1e-4, "atol": 1e-5}

for _ in range(3):
    inputs = torch.randn(6, 4)
    target = torch.randn(6, 2)
    opt_eager.zero_grad(set_to_none=True)
    opt_candidate.zero_grad(set_to_none=True)
    out_eager = eager(inputs)
    out_candidate = compiled(inputs)
    torch.testing.assert_close(out_candidate, out_eager, **tolerance)
    loss_eager = F.mse_loss(out_eager, target)
    loss_candidate = F.mse_loss(out_candidate, target)
    torch.testing.assert_close(loss_candidate, loss_eager, **tolerance)
    loss_eager.backward()
    loss_candidate.backward()
    for a, b in zip(eager.parameters(), candidate.parameters()):
        assert (a.grad is None) == (b.grad is None)
        if a.grad is not None:
            torch.testing.assert_close(b.grad, a.grad, **tolerance)
    opt_eager.step()
    opt_candidate.step()
    torch.testing.assert_close(
        candidate.state_dict(), eager.state_dict(), **tolerance
    )
    torch.testing.assert_close(
        opt_candidate.state_dict(), opt_eager.state_dict(), **tolerance
    )
```

BatchNorm makes buffers part of the test; momentum makes optimizer history part of it. Add scheduler and scaler state when those mechanisms are present. For stochastic modules, use fixed explicit noise/masks for local equivalence checks where possible. Restoring RNG state is useful, but eager and compiled random kernels need not generate identical samples from the same seed; also test statistical behavior and task quality.

Arithmetic reassociation and fusion can change rounding. Apply [Chapter 07's numerical contracts](./07_precision_and_amp.md), inspect non-finites and gradients, and replay multiple updates before accepting a faster trace.

## 8.7 Ask logs a specific question

**Integration command:** for an existing `train.py`, set logging before starting Python:

```text
TORCH_LOGS="graph_breaks,recompiles,guards,dynamic" python train.py
```

`graph_breaks` locates capture interruptions; `recompiles` reports failed assumptions; `guards` shows installed conditions; `dynamic` explains symbolic-size decisions. Begin with the smallest relevant category, then combine evidence. Match a log entry to a particular input shape, layout, mode, or Python value. Disable verbose logs for timing and treat traces as potentially containing sensitive application information.

Two further categories answer backend questions. `perf_hints` reports some reasons CUDA graphs were not applied under `reduce-overhead`. `output_code` prints the Triton or C++ source Inductor generated, which shows what was actually fused and what remained a library call; [chapter 19](./19_triton_debugging_and_profiling.md) explains how to read and profile those generated kernels.

## Exercises with solutions

1. A fixed-shape function changes only its tensor values, then later receives a different stride pattern. Which change is more likely to invalidate a tensor metadata guard?

   **Solution:** The stride change. Ordinary data values need not be guarded unless they escape into specialized Python behavior or other value-dependent assumptions.

2. Compilation costs 6 seconds and saves 0.75 ms/call. Find the break-even count.

   **Solution:** $6/0.00075=8000$ calls for equality; more are needed for a net saving. Include additional variants and setup costs before using this as a deployment estimate.

3. Why is `fullgraph=True` insufficient evidence that a workload launches one kernel?

   **Solution:** A graph is an intermediate program, not a launch. Lowering may produce several kernels, external library calls, and separate backward work.

4. Eager and compiled validation outputs match, but training diverges. What evidence is missing?

   **Solution:** Training-mode gradients and state transitions: BatchNorm buffers, optimizer moments, stochastic behavior, scheduler/scaler steps, and precision settings. Validation mode exercises a different program.

## Chapter summary

Treat compilation as guarded program reuse with a startup budget. Separate graph breaks from guard failures, choose the compilation boundary deliberately, and compare dynamic shapes with padding costs rather than assuming either wins. Preserve outputs, gradients, buffers, and optimizer state before using the [benchmark recipes](../appendices/b_correctness_and_benchmark_recipes.md) to evaluate amortized performance.

## Official sources

- [`torch.compile` signature, modes, recompile limits, and dynamic behavior, PyTorch v2.15.0](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/__init__.py).
- [Official compiler troubleshooting: capture, guards, logs, and correctness diagnosis](https://github.com/pytorch/pytorch/blob/v2.15.0/docs/source/user_guide/torch_compiler/torch.compiler_troubleshooting.md).
- [Dynamic shapes and the guard model](https://github.com/pytorch/pytorch/blob/v2.15.0/docs/source/user_guide/torch_compiler/torch.compiler_dynamic_shapes.md).
- [Versioned logging registrations](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/_logging/_registrations.py).
- [`torch.compiler.set_stance` source and stances](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/compiler/__init__.py).

[Book](../README.md) | [Previous](./07_precision_and_amp.md) | [Next](./09_memory_and_checkpointing.md)
