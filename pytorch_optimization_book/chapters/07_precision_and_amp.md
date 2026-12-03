---
title: "07. Precision, numerical error, and AMP"
tags: [pytorch, optimization, precision, amp, numerics]
---

# 07. Precision, numerical error, and AMP

[Book](../README.md) | [Previous](./06_autograd_and_training_loops.md) | [Next](./08_torch_compile.md)

So far our classifier's inputs have been FP32: four bytes for each number. Could we use two bytes instead? Think of a calculator with fewer display digits. It can round two nearby numbers to the same value. It may also be unable to display a number at all if it is too large or too small. Floating-point formats make those two trade-offs separately: **precision** is how finely they distinguish values, and **range** is how large or small the values can be.

First compare the formats, then see why a calculation can fail even when its final answer fits. Only then change the training loop with **automatic mixed precision (AMP)**, which lets selected operations use different precisions. Our goal isn't to make every number smaller; it's to save work without breaking the model's training or predictions.

API examples use interfaces available since PyTorch 2.9 and were re-checked against PyTorch 2.15. The numerical CPU example requires PyTorch; the explicitly labeled CUDA script additionally requires a supported NVIDIA GPU and CUDA-enabled PyTorch. Neither reports a performance measurement.

## 7.1 Range and precision solve different problems

Try a decimal analogy: `1.23 × 10^4` means `12,300`. The **exponent** (`4`) determines the scale; the digits in `1.23` determine how finely you can distinguish numbers at that scale. Floating-point hardware uses base two instead of ten, but the roles are similar. The exponent controls the scale and the stored fraction bits help set the spacing between nearby values. For ordinary normalized binary values, the leading significand bit is implicit.

**Pause and predict:** FP16 and BF16 both use two bytes. If your main concern is representing `100,000` as a finite value, which one would you try first? If your concern is distinguishing nearby values around `1`, which one has smaller steps?

<details markdown="1">
<summary>Check range and spacing separately</summary>

BF16 has the larger range; `100,000` is above FP16's largest finite value. FP16 has the smaller gap above `1`. Neither format is automatically better for a whole operation: look at intermediate values too.

</details>

| Format | Storage | Exponent / stored fraction bits | Smallest positive normal | Largest finite value | Gap above 1 |
| --- | --- | --- | --- | --- | --- |
| FP32 | 32 bits | 8 / 23 | $1.18\times10^{-38}$ | $3.40\times10^{38}$ | $2^{-23}$ |
| FP16 | 16 bits | 5 / 10 | $6.10\times10^{-5}$ | 65,504 | $2^{-10}$ |
| BF16 | 16 bits | 8 / 7 | $1.18\times10^{-38}$ | $3.39\times10^{38}$ | $2^{-7}$ |
| TF32 arithmetic | FP32 tensors | 8 / 10 for multiplicands | FP32-like exponent range | FP32-like exponent range | $2^{-10}$ for rounded inputs |

Subnormals extend the mathematical range below the smallest normal, but device instructions can flush them to zero. The gap above one is not an all-purpose bound on a program's error; conditioning and accumulated rounding also matter.

**Worked rounding example:** BF16's gap above one is 0.0078125. Rounding `1.001` to BF16 therefore loses the increment, while FP16 can retain an approximation to it because its gap is about 0.0009766. In contrast, `100000` exceeds FP16's finite range but fits approximately in BF16. BF16 is not "more precise FP16"; it exchanges fraction bits for exponent range.

TF32 is not a tensor storage dtype. On supported NVIDIA hardware, selected FP32 matrix multiplications and convolutions can round multiplicands to TF32 precision while accumulating in FP32. Inputs and outputs can still report `torch.float32`. Thus checking output dtype alone does not establish an IEEE-FP32 arithmetic baseline.

## 7.2 Stabilize the computation before selecting its dtype

Floating-point addition is not associative. Changing a reduction tree, batch shape, or fused implementation can change the result without changing the real-number formula. Near cancellation, small absolute errors become large relative errors. Widening a final result cannot recover information already lost upstream.

**Standalone CPU example - widen before the dangerous operation:**

```python
import torch

values = torch.tensor([300.0, 300.0], dtype=torch.float16)
too_late = (values * values).sum(dtype=torch.float32)
wide_first = values.float().square().sum()
assert torch.isinf(too_late).item()
assert wide_first.item() == 180000.0

logits = torch.tensor([12.0, 11.0, 0.0], dtype=torch.float32)
log_probabilities = torch.nn.functional.log_softmax(logits, dim=-1)
assert torch.isfinite(log_probabilities).all().item()
```

Each square is 90,000, so FP16 multiplication overflows before the FP32 sum can help. Casting first changes that intermediate's representability. It still cannot restore precision lost when the input was originally quantized.

Similarly, directly exponentiating a logit of 12 exceeds FP16 range. Stable softmax subtracts a maximum; stable log-softmax avoids taking a logarithm of a probability rounded to zero. Prefer established `log_softmax`, `logsumexp`, and logits-based loss functions over fragile compositions. For very long reductions, consider accumulation dtype, reduction ordering, and scaling together. Backend FP16/BF16 GEMMs can also use reduced-precision intermediate reductions; on CUDA these are governed by `torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction` and `allow_bf16_reduced_precision_reduction`. Record their values in the installed release when investigating unexplained overflow.

## 7.3 Autocast chooses operation precision, not a universal model dtype

Think of **autocast** as a rule for how to run each eligible operation, not a command to rewrite every stored number. For example, on CUDA with FP16 autocast, a linear layer can run in FP16 while cross-entropy runs in FP32. We still give the optimizer FP32 parameters in the conventional recipe. This is how one forward pass can use both formats without asking the reader to cast each tensor by hand.

Modern AMP uses `torch.amp.autocast` and, for the common CUDA FP16 training recipe, `torch.amp.GradScaler`. The older device-specific `torch.cuda.amp` entry points are deprecated in the checked documentation.

Keep model parameters and optimizer construction in FP32 for the conventional recipe. Put forward and loss computation inside autocast; put backward outside it. Eligible operations choose their documented execution dtype. This does not mean every activation, reduction, parameter, or optimizer buffer becomes FP16.

Eligibility is important: explicit `dtype` arguments are honored, and in-place or `out=` variants do not follow the same autocast path as eligible out-of-place operators. Autocast policies also differ by backend. For a sensitive region, disable autocast locally **and explicitly cast incoming lower-precision tensors**; merely disabling it does not widen existing tensors.

Custom autograd functions sit outside autocast's operator lists. Decorate `forward` with `torch.amp.custom_fwd(device_type="cuda")` and `backward` with `torch.amp.custom_bwd(device_type="cuda")` (PyTorch 2.4+) so backward runs under the same autocast state as forward; `custom_fwd(..., cast_inputs=torch.float32)` instead runs the function in FP32 with autocast disabled. The `torch.cuda.amp` spellings are deprecated. [Chapter 20](./20_triton_backward_and_custom_ops.md) applies this to Triton-backed operators.

BF16 often does not need loss scaling because of its wider exponent range, but it still has rounding error and can overflow in sufficiently large computations. Verify hardware/operator support instead of silently substituting a backend or dtype.

## 7.4 Scaling, clipping, and step skipping form one protocol

Multiplying a loss by scale $S$ multiplies its derivatives by $S$. Small gradients can then survive lower-precision intermediate arithmetic. Before updating FP32 parameters, gradients must be divided by $S$. Scaling cannot repair a forward activation that already became infinite, nor can it make an FP16-incompatible pretrained model safe.

For one hypothetical gradient, scaling a loss by `128` turns a gradient of `0.000001` into `0.000128` in exact arithmetic. Dividing by `128` before the update restores the intended magnitude; it doesn't undo any rounding that already happened. Clipping belongs **after** that division: otherwise you'd compare `0.000128`, not `0.000001`, to the clip threshold. In the typical FP16 recipe, the **gradient scaler** manages the scale and skips the update if it finds non-finite gradients.

**Standalone CUDA training script - one optimizer and an update-based scheduler.** This uses ordinary, unfused SGD and default automatic scale updates. The scale-comparison skip test assumes a finite positive scale and no manually supplied `new_scale`; it is not a general multiple-optimizer protocol.

```python
import torch
import torch.nn.functional as F

if not torch.cuda.is_available():
    raise RuntimeError("This example requires CUDA-enabled PyTorch and a GPU")

torch.manual_seed(19)
device = torch.device("cuda:0")
model = torch.nn.Sequential(
    torch.nn.Linear(16, 32),
    torch.nn.GELU(),
    torch.nn.Linear(32, 4),
).to(device)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
scheduler = torch.optim.lr_scheduler.StepLR(
    optimizer, step_size=2, gamma=0.9
)
scaler = torch.amp.GradScaler("cuda")
inputs = torch.randn(64, 16, device=device)
targets = torch.randn(64, 4, device=device)

model.train()
for _ in range(3):
    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        prediction = model(inputs)
        loss = F.mse_loss(prediction, targets)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    previous_scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    if scaler.get_scale() >= previous_scale:
        scheduler.step()
```

Unscale **after all contributing backward passes and before clipping**. Clipping scaled gradients applies the wrong threshold to the true gradient. Call `unscale_` at most once per optimizer per update. `scaler.step` checks recorded non-finite gradients and can skip the parameter update; `scaler.update` then adjusts the scale.

In the script's scoped configuration, a scale decrease identifies a skipped update. Equality or growth indicates an accepted update in normal operation. `get_scale()` synchronizes with the GPU, so this transparent correctness-oriented bookkeeping has a cost. Do not infer success from `scaler.step()` returning `None`: many optimizers return `None` even when they step.

A scheduler intended to count successful updates must not advance after overflow-skipped updates. Epoch-based or metric-based schedulers have different contracts. With multiple optimizers, skip decisions are independent and one global scale comparison cannot identify which optimizer stepped.

Fused optimizers (`fused=True`) change where part of this protocol runs. `scaler.step` hands them the scale and the non-finite flag, so a fused step can unscale and skip inside its kernel when you did not call `unscale_` yourself. Calling `unscale_` before clipping remains valid. [Chapter 23](./23_fused_optimizers.md) examines fused steps in detail.

Combine AMP with [accumulation](./06_autograd_and_training_loops.md) by normalizing each summed microbatch loss correctly, scaling each backward with the **same scale**, and unscaling, clipping, stepping, and updating only at the effective-batch boundary. Updating the scale midway mixes incompatible gradient units.

## 7.5 Make FP32 arithmetic policy explicit

PyTorch 2.9 introduced a per-backend `fp32_precision` control family, including `torch.backends.fp32_precision`, `torch.backends.cuda.matmul.fp32_precision`, and `torch.backends.cudnn.conv.fp32_precision`, with `"ieee"` and `"tf32"` policies. The 2.15 notes add `"bfx9"` for CUDA matmuls on CUDA 12.9+ builds; it permits cuBLAS's BF16x9 algorithm, which is not IEEE-754 FP32 arithmetic and is used only on some architectures. The official notes recommend these controls and say the old `allow_tf32` flags are going to be deprecated. Use the new controls only on releases that provide them; for older installations, follow that release's legacy controls. **Do not mix new `fp32_precision` controls with old `allow_tf32` flags**; the runtime can raise an error when it detects inconsistent settings.

The broader `torch.set_float32_matmul_precision("high")` API permits alternative internal matmul arithmetic (`"medium"` additionally permits BF16-based algorithms where available); it does not change output dtype or configure convolution precision. In current releases it writes the matmul `fp32_precision` settings itself, so treat it as part of the legacy family rather than combining it with the new controls. "High" is an allowance, not proof that a particular kernel used TF32. Defaults also differ by operator: FP32 CUDA matmuls default to IEEE arithmetic, whereas cuDNN convolutions have long defaulted to allowing TF32. Record actual settings and hardware alongside an experiment, rather than relying on release-dependent defaults.

## 7.6 Validate quality at the level where mistakes matter

Use two gates. First, compare finite outputs, losses, unscaled gradients, updates, and relevant state against a reference, optionally using FP64 for small diagnostic cases. Check dtype/device contracts separately when widening values for comparison. An elementwise tolerance typically means

$$
|a-r|\leq \mathrm{atol}+\mathrm{rtol}|r|.
$$

Absolute tolerance matters near zero; relative tolerance matters at scale. There is no universal "FP16 tolerance." Choose thresholds from expected magnitudes and downstream sensitivity, not from whatever makes a failing assertion pass.

Second, evaluate task quality: retrieval rankings near ties, segmentation boundaries, calibration, validation metrics, or time to a fixed training target. Short gradient agreement is necessary evidence, not proof of long-run convergence. Track overflow frequency and scale behavior; persistent skips indicate a problem, not a successful fast run. Apply the same gates again after [compilation](./08_torch_compile.md), which can change arithmetic ordering. The 2.15 AMP documentation also warns that compiled backward assumes the forward's autocast context by default (`torch._functorch.config.backward_pass_autocast = "same_as_forward"`); when backward runs outside autocast, as recommended, it directs setting that option to `"off"`. Compare against eager AMP gradients either way.

## Exercises with solutions

1. Why can BF16 accept a large activation yet lose a small residual correction that FP16 retains?

   **Solution:** BF16 has the larger exponent range but fewer fraction bits. Range protects against overflow; precision determines whether the residual survives rounding.

2. Does `half_product.float().sum()` prevent multiplication overflow?

   **Solution:** No. Once `half_product` contains infinity, widening preserves infinity. Cast operands before multiplication or use a suitably stable wider operation.

3. True gradient norm is 2, scale is 1024, and the intended clipping limit is 1. What happens if scaled gradients are clipped to 1 first?

   **Solution:** Their norm becomes 1 before unscaling, then $1/1024$, rather than 1. The update is over-clipped by a factor of 1024.

4. Loss scaling skips two of ten attempted updates. How many times should an update-count scheduler advance?

   **Solution:** Eight, if its contract is successful optimizer updates. Also verify the actual skip mechanism for the optimizer configuration; neither loop count nor an optimizer's return value is sufficient.

## Chapter summary

Separate storage precision, arithmetic precision, exponent range, and stable formulation. Use AMP's complete update protocol, especially around clipping and accumulation. Establish both numerical and task-quality acceptance gates before measuring performance. Consult the [correctness and benchmark recipes](../appendices/b_correctness_and_benchmark_recipes.md) when specifying tolerances and preserving comparable training state.

## Official sources

- [AMP API, eligibility, and deprecations](https://github.com/pytorch/pytorch/blob/v2.9.0/docs/source/amp.md).
- [Official AMP examples: clipping and accumulation](https://github.com/pytorch/pytorch/blob/v2.9.0/docs/source/notes/amp_examples.rst).
- [`GradScaler` implementation and synchronization contract](https://github.com/pytorch/pytorch/blob/v2.9.0/torch/amp/grad_scaler.py).
- [Numerical accuracy, PyTorch 2.9](https://github.com/pytorch/pytorch/blob/v2.9.0/docs/source/notes/numerical_accuracy.rst) and [`set_float32_matmul_precision`](https://github.com/pytorch/pytorch/blob/v2.9.0/torch/__init__.py).
- [Current official CUDA precision controls](https://github.com/pytorch/pytorch/blob/main/docs/source/notes/cuda.md): the `fp32_precision` controls introduced in 2.9 and the prohibition on mixing API families. This moving source is distinct from the versioned examples above.

[Book](../README.md) | [Previous](./06_autograd_and_training_loops.md) | [Next](./08_torch_compile.md)
