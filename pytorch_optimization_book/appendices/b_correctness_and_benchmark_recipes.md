---
title: "Appendix B - Correctness and Benchmark Recipes"
tags: [testing, correctness, benchmarking, recipes]
---

# Appendix B. Correctness and benchmark recipes

[Contents](../README.md) | [Glossary](./a_glossary_and_math.md) | [Workbook](./c_experiment_workbook.md)

## 1. Write a contract before a comparison

Specify input shape, dtype, device, layout, finite-value assumptions, allowed aliasing, mutation, gradient support, empty-input behavior, and output semantics. Include unsupported cases and how they fail.

Then distinguish three forms of validation:

1. **Structural:** Schema, shape, dtype, device, row count, keys, ordering, and mutation.
2. **Numerical:** Values and gradients against a suitable reference.
3. **Application-level:** Accuracy, retrieval quality, convergence, stability, and serving behavior.

Passing one layer does not imply passing the others.

## 2. Build an adversarial but focused input matrix

| Dimension | Useful cases |
| --- | --- |
| Size | Empty when supported; 1; tile boundary minus/at/plus one; irregular larger sizes |
| Layout | Contiguous, transpose, stride-2 slice, relevant expanded views |
| Values | Zeros, constants, mixed signs, cancellation, ordinary random values, specified extremes |
| Dtype | Every supported dtype; reject unsupported ones |
| Device | Intended device; mismatched-device errors where applicable |
| Gradient | Forward-only rejection or tested backward behavior |
| Aliasing | Distinct inputs/output plus specifically supported overlaps |
| State | Train/eval behavior, optimizer/RNG reset, repeated invocations |

Do not demand unsupported behavior merely to enlarge a test suite. A small explicit contract can be safer and more useful than an accidentally general API.

For low-precision tests, retain a higher-precision reference where feasible. Quantized or stochastic systems additionally need task-level evaluation; a single elementwise tolerance is not the whole contract.

## 3. Understand the tolerance rule

`torch.testing.assert_close` uses an absolute-plus-relative criterion, conceptually:

$$
|a-r|\leq\mathrm{atol}+\mathrm{rtol}|r|.
$$

It also checks structural properties such as dtype/device by default. Choose tolerances based on dtype, algorithm, reduction length, expected magnitudes, and the application's error budget.

Near zero, absolute tolerance matters. For very large values, relative tolerance can allow a large absolute difference. Do not keep enlarging tolerances until a broken mask passes.

Check NaNs/infinities according to an explicit policy. Accidentally allowing equal NaNs can conceal an invalid denominator or unsupported fully masked row.

## 4. A complete forward-and-gradient comparison pattern

This standalone CPU PyTorch example compares two formulations of the same small affine/ReLU computation. It is a pattern for isolating gradient checks, not a universal harness for stateful models or custom layouts.

```python
import torch


def reference(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.relu(x @ w + b)


def candidate(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.relu(torch.einsum("nd,dk->nk", x, w) + b)


torch.manual_seed(23)
for batch in (1, 17):
    values = (
        torch.randn(batch, 7, dtype=torch.float64),
        torch.randn(7, 5, dtype=torch.float64),
        torch.randn(5, dtype=torch.float64),
    )
    left_inputs = tuple(t.clone().requires_grad_(True) for t in values)
    right_inputs = tuple(t.clone().requires_grad_(True) for t in values)
    left = reference(*left_inputs)
    right = candidate(*right_inputs)
    torch.testing.assert_close(left, right, rtol=1e-10, atol=1e-10)
    left_grads = torch.autograd.grad(left.square().sum(), left_inputs)
    right_grads = torch.autograd.grad(right.square().sum(), right_inputs)
    for actual, expected in zip(right_grads, left_grads):
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
    for inputs in (left_inputs, right_inputs):
        for actual, original in zip(inputs, values):
            torch.testing.assert_close(actual, original, rtol=0.0, atol=0.0)
print("Affine/ReLU forward, gradient, and mutation checks passed.")
```

For custom backward implementations, use appropriate analytical comparisons and `gradcheck` where the function, dtype support, and differentiability assumptions permit. Random values near a nondifferentiable point need deliberate treatment.

For stateful training, compare from equivalent model, optimizer, RNG, data order, gradient, and scaler state. A one-step check is necessary but does not replace longer-run quality checks after a changed numerical policy.

## 5. A bounded inference timing and peak-memory recipe

This integration helper requires a warmed, single-device, tensor-returning inference operation and a CUDA/ROCm device. The caller sets evaluation mode and provides the actual operation. It includes output allocation performed by that operation.

It does not establish a stable statistical performance claim from one invocation. Repeat it appropriately and avoid unrelated concurrent work in the process.

```python
from collections.abc import Callable
from time import perf_counter
import torch


def measure_inference(
    operation: Callable[[], torch.Tensor],
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, int | float]]:
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("Provide an available CUDA/ROCm GPU device.")
    with torch.cuda.device(device):
        torch.cuda.synchronize(device)
        starting_bytes = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        with torch.inference_mode():
            output = operation()
        torch.cuda.synchronize(device)
        elapsed_ms = (perf_counter() - start) * 1000
        peak_bytes = torch.cuda.max_memory_allocated(device)
        result = {
            "wall_ms": elapsed_ms,
            "starting_allocated_bytes": starting_bytes,
            "peak_allocated_bytes": peak_bytes,
            "peak_above_start_bytes": peak_bytes - starting_bytes,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        }
    return output, result
```

Peak allocated memory is not all GPU memory in the process or machine. External libraries, driver allocations, other processes, and allocator reservation have separate interpretations.

The returned output stays live. Repeating measurements while storing every returned output changes the live-memory baseline; do not accidentally create a "memory leak benchmark" in the harness.

## 6. Compute quantiles with a named convention

There are several quantile definitions. State which your reporting tool uses, especially for small sample sets.

The following standard-library example uses the **nearest-rank** definition on artificial samples. It demonstrates arithmetic only; the repeated synthetic values are not real service measurements.

<!-- book-test: stdlib -->
```python
import math


def nearest_rank(values: list[float], quantile: float) -> float:
    if not values or not 0 < quantile <= 1:
        raise ValueError("Require samples and a quantile in (0, 1].")
    if any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("Latency samples must be finite and nonnegative.")
    ordered = sorted(values)
    return ordered[math.ceil(quantile * len(ordered)) - 1]


samples_ms = [1.0 + (index % 10) / 10 for index in range(1000)]
assert math.isclose(nearest_rank(samples_ms, 0.50), 1.4)
assert math.isclose(nearest_rank(samples_ms, 0.95), 1.9)
assert math.isclose(nearest_rank(samples_ms, 0.99), 1.9)
print("Named quantile convention checked.")
```

A computed p99 is not automatically a reliable estimate. Collect enough observations of the relevant tail, inspect run-to-run variation, and preserve the arrival/workload distribution.

Measure throughput as completed useful work divided by an appropriate wall-time window. Do not infer concurrent-service throughput by simply inverting average per-request latency.

## 7. A pre-approval checklist

- Same problem, candidate set, masks, reduction units, and output contract.
- Correct outputs and gradients, or documented forward-only behavior.
- Numerical and task-level quality gates passed.
- Equivalent allocation/transfer boundaries or explicitly reported differences.
- Cold and warm behavior separated.
- Representative sizes, layouts, and input diversity covered.
- No benchmark-only copies, caching, or preprocessing omitted from the real boundary.
- Multiple samples/runs and environmental contention recorded.
- Peak memory and retained state understood.
- Unsupported inputs fail clearly; no silent dtype/device/layout conversion.
- End-to-end impact measured, not inferred solely from isolated kernel speed.
- For Triton kernels: the matrix passed under the interpreter **and** on the target GPU, including every shipped configuration ([section 9](#9-interpreter-first-kernel-checks)).
- For custom operators: `opcheck` and `gradcheck` passed, and the double-backward policy is tested ([section 8](#8-custom-operator-registration-and-gradient-checks)).

## 8. Custom-operator registration and gradient checks

A custom operator makes two separate claims: its gradients are mathematically right, and its `torch.library` registration tells the compiler the truth. `gradcheck` tests the first against finite differences; `torch.library.opcheck` tests the second (schema, autograd registration, fake kernel, and an eager-versus-compiled AOT dispatch check). [Chapter 20](../chapters/20_triton_backward_and_custom_ops.md#registering-the-operator-with-torchlibrary) applies both to a Triton layer normalization; this standalone CPU example is the smallest reusable template, with PyTorch operations standing in for kernel launches. It needs PyTorch 2.4 or newer.

```python
import torch
from torch import Tensor


@torch.library.custom_op("book_recipe::scaled_tanh", mutates_args=())
def scaled_tanh(x: Tensor, scale: float) -> Tensor:
    if not x.is_floating_point():
        raise TypeError("scaled_tanh expects a floating-point tensor")
    return (torch.tanh(x) * scale).contiguous()  # a fresh, contiguous output


@scaled_tanh.register_fake
def _(x, scale):
    if not x.is_floating_point():
        raise TypeError("scaled_tanh expects a floating-point tensor")
    return x.new_empty(x.shape)  # metadata only: same shape and dtype, contiguous


def _setup_context(ctx, inputs, output):
    x, scale = inputs
    ctx.save_for_backward(x)
    ctx.scale = scale


def _backward(ctx, grad):
    (x,) = ctx.saved_tensors
    return grad * ctx.scale * (1 - torch.tanh(x).square()), None


scaled_tanh.register_autograd(_backward, setup_context=_setup_context)

torch.manual_seed(8)
x = torch.randn(4, 6, dtype=torch.float64, requires_grad=True)
examples = [
    (x, 2.0),
    (x.detach().T, 0.5),  # non-contiguous input, no gradients
    (torch.empty(0, 3), 1.0),  # empty input
    (x.detach().float().requires_grad_(), 3.0),
]
for args in examples:
    torch.library.opcheck(scaled_tanh, args)  # the registration tells the truth
assert torch.autograd.gradcheck(lambda t: scaled_tanh(t, 2.0), (x,))  # the math
expected = torch.autograd.grad((torch.tanh(x) * 2.0).sum(), x)[0]
actual = torch.autograd.grad(scaled_tanh(x, 2.0).sum(), x)[0]
torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
print("opcheck, gradcheck, and reference-gradient checks passed.")
```

Replacing the fake kernel's `x.new_empty(x.shape)` with `torch.empty_like(x)` still passes the contiguous example but fails `test_faketensor` for the transposed one, because the fake output keeps strides the real output does not have. Matching eager values never catch that bug.

Points that save time:

- **Use FP64 and small shapes for `gradcheck`.** If the kernels lack an FP64 path, compare against an FP64 reference instead.
- **`gradcheck` checks reentrancy bitwise** (`nondet_tol=0.0` by default): a backward built on floating-point atomics can fail while being numerically fine. Fix the ownership or document a nonzero `nondet_tol`.
- **Inputs near nondifferentiable points** (clamps, `max`, zero norms) need deliberate cases rather than random values.
- **Second order:** run `gradgradcheck` if you support it; otherwise assert the error that an unregistered backward operator or `once_differentiable` raises.
- **Feed `opcheck` what callers send:** with and without `requires_grad`, empty, non-contiguous, and each supported dtype and device. It validates the registration, not the mathematics.
- **Kernels launched from `backward` must themselves be registered operators** for the compiler to trace them; [chapter 20's checklist](../chapters/20_triton_backward_and_custom_ops.md#a-testing-checklist-for-custom-training-operators) lists the remaining obligations.

## 9. Interpreter-first kernel checks

Check a Triton kernel's logic on the CPU before spending GPU time, then repeat the same checks on the GPU. [Chapter 19](../chapters/19_triton_debugging_and_profiling.md#the-interpreter-sequential-programs-on-the-cpu) explains the interpreter; [appendix D](./d_sources_and_compatibility.md#set-up-the-triton-cpu-interpreter-track) sets it up.

1. Write the script in the book's dual-mode form: `DEVICE` is the CPU when `TRITON_INTERPRET=1` is set before import and `cuda` otherwise, and `__main__` runs the full test matrix against an FP64 reference.
2. Run `TRITON_INTERPRET=1 python kernel.py`. Use NaN-filled outputs, guard bands, and index-encoded inputs so that unwritten or misplaced elements are visible; debug with `print` or `breakpoint()` inside the kernel.
3. Fix logic failures here, where a failing shape can be traced by hand. Do not loosen tolerances to pass.
4. Run `python kernel.py` on the target GPU with the same matrix, every shipped `num_warps`/`num_stages`/autotuning configuration, and repeated runs.
5. Only then benchmark.

Each interpreter blind spot needs a covering check:

| The interpreter does not... | Cover it with |
| --- | --- |
| Run programs concurrently | Repeated GPU runs with bitwise comparison where determinism is promised; review every shared write |
| Check bounds | Guard bands and NaN-filled outputs in both modes; `compute-sanitizer --tool memcheck` with PyTorch's caching allocator disabled on the GPU |
| Execute `tl.device_assert` | Scalar Python `assert` under the interpreter; `debug=True` or `TRITON_DEBUG=1` on the GPU |
| Specialize Python float arguments to FP32 | Cases where FP32 scalars matter (tiny `eps`, `1 - beta2` near 1), checked on the GPU; or pass such values precomputed or as tensors |
| Enforce grid limits | Host-side checks against CUDA's 65,535 limit on grid axes 1 and 2 |
| Compute BF16 `tl.dot` correctly, or round FP32-to-BF16 casts to nearest | BF16 results and tolerances validated on the GPU |
| Emulate `input_precision` (TF32) | FP32 accuracy tests on the GPU for each precision setting |
| Model `num_warps`, `num_stages`, registers, shared memory, or speed | Compiled-artifact inspection (`n_spills`, shared bytes) and GPU benchmarks |
| Benchmark multiple autotuning configurations | A single configuration under the interpreter; tuning on the GPU |

## Official reading

- [assert_close](https://docs.pytorch.org/docs/stable/testing.html)
- [gradcheck](https://docs.pytorch.org/docs/stable/generated/torch.autograd.gradcheck.html) and [gradcheck mechanics](https://docs.pytorch.org/docs/stable/notes/gradcheck.html)
- [`torch.library`: `custom_op`, `register_fake`, `register_autograd`, `opcheck`](https://docs.pytorch.org/docs/stable/library.html)
- [Triton debugging guide (v3.9.0 source)](https://github.com/triton-lang/triton/blob/v3.9.0/docs/programming-guide/chapter-3/debugging.rst)
- [Benchmark utilities](https://docs.pytorch.org/docs/stable/benchmark_utils.html)
- [CUDA memory management](https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-memory-management)
