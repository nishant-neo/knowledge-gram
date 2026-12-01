---
title: "Appendix D - Sources, Setup, and Compatibility"
tags: [sources, setup, compatibility, reference]
---

# Appendix D. Official sources, setup, and compatibility

[Contents](../README.md) | [Glossary](./a_glossary_and_math.md) | [Experiment workbook](./c_experiment_workbook.md)

## How to use documentation without version mistakes

This book teaches stable concepts, but performance APIs and backends evolve. PyTorch's `stable` documentation describes the current stable release, while GitHub `main` and Triton's `main` documentation describe development state.

When an example fails because an API is unavailable, do not wrap it in a broad exception and claim a successful fallback. Determine the installed version, select matching documentation, and either use the supported interface or state that the exercise needs another environment.

Prefer this order of evidence:

1. The input/output contract and your actual workload.
2. Documentation/source for your installed release.
3. A focused correctness test in your environment.
4. A representative benchmark and profiler trace.
5. General advice or results measured on somebody else's hardware.

An official tutorial's speedup is evidence about its stated workload and configuration, not a promise for yours.

## Choose an execution track

| Track | Suitable material | Important limitation |
| --- | --- | --- |
| CPU PyTorch | Foundations, tensor semantics, CPU benchmarks, many gradient checks | Does not validate CUDA kernels or GPU timing |
| Apple MPS | Supported ordinary PyTorch workloads, with backend-appropriate measurement | CUDA events/graphs and classic Triton GPU examples are not MPS tests |
| Linux NVIDIA GPU | CUDA-specific chapters and compatible Triton kernels | Exact GPU generation, driver, runtime, precision, and library support matter |
| Linux AMD GPU | Supported ROCm PyTorch and compatible Triton workloads | `torch.cuda` namespace is reused, but NVIDIA-specific tools/features are not automatically portable |
| Triton CPU interpreter (Linux CPU or a Linux VM on macOS) | Logic checks of every standalone Triton script, plus the CPU PyTorch, `torch.compile`, custom-operator, and gloo distributed examples | Validates indexing, masks, and arithmetic only; see the [limitations found during validation](#interpreter-limitations-found-during-validation) |
| Multiple workers/devices | Distributed experiments | Launcher, backend, collective schedule, network, and sampling must be configured correctly |

The classic Triton project compatibility section checked during authoring lists Linux, NVIDIA compute capability 8.0+, and AMD with ROCm 6.2+. Check the chosen release's exact support and GPU architecture. CPU interpreter/debug functionality is not a promise of a production CPU backend or an installable native macOS GPU stack.

## Set up the Triton CPU interpreter track

Triton 3.9 publishes Linux wheels only (x86-64 and AArch64), so macOS needs a Linux virtual machine. This book's validation used [Lima](https://lima-vm.io/) 2.3 on an Apple-silicon Mac; its `ubuntu-lts` template then provided Ubuntu 26.04 LTS (ARM64) with Python 3.14. On macOS, create and enter the VM:

```bash
limactl start --name=triton-book template:ubuntu-lts
limactl shell triton-book
```

Inside the VM, or directly on any Linux CPU machine, create an isolated environment with a CPU-only PyTorch build and Triton:

```bash
sudo apt-get update
sudo apt-get install -y python3-venv python3-dev build-essential
python3 -m venv ~/book-venv
source ~/book-venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install triton==3.9.0 numpy
python -c "import torch, triton; print(torch.__version__, triton.__version__)"
```

Then run any Triton script with the interpreter enabled, for example `TRITON_INTERPRET=1 python lab2a_row_reductions.py`. Set the variable in the environment: `@triton.jit` reads it when a kernel is defined, so setting it inside a script after the kernels are imported has no effect.

- **Versions.** The CPU index installs the newest CPU build (2.15.0+cpu during validation); pin `torch==2.15.0` to reproduce this book exactly. The CPU wheel does not depend on Triton, hence the explicit `triton==3.9.0`. On a GPU track, keep the Triton version your PyTorch build requires instead.
- **Extra packages.** The interpreter executes kernels with NumPy, and the DTensor and pipelining examples of [chapter 24](../chapters/24_tensor_and_pipeline_parallelism.md) import it too. `build-essential` supplies the C/C++ compiler that CPU `torch.compile` (Inductor's C++ backend) needs in chapters 19 and 20.
- **Files.** Lima's default configuration mounts your macOS home directory inside the VM at the same path, **read-only**: the VM can run scripts saved there but cannot write next to them. Keep outputs, caches, and scratch files in the VM's own home directory.
- **Package mirrors.** Ubuntu serves ARM64 packages from `ports.ubuntu.com/ubuntu-ports`, not `archive.ubuntu.com`. If `apt-get update` fails because `archive.ubuntu.com` is unreachable on an ARM image, point the entries in `/etc/apt/sources.list.d/ubuntu.sources` at `http://ports.ubuntu.com/ubuntu-ports/`.

### Interpreter limitations found during validation

Each behavior below was reproduced with a small probe kernel in the validation VM (Triton 3.9.0, PyTorch 2.15.0+cpu). [Chapter 19](../chapters/19_triton_debugging_and_profiling.md#what-the-interpreter-cannot-tell-you) explains the interpreter's design and further gaps (unsupported inline assembly and `extern_elementwise`, NumPy transcendental functions without fused multiply-add), and [appendix B](./b_correctness_and_benchmark_recipes.md#9-interpreter-first-kernel-checks) pairs each gap with a covering check.

| Limitation | Observed in the probe | Consequence |
| --- | --- | --- |
| Programs run sequentially | 1,000 programs incrementing one counter with a non-atomic load and store produced exactly 1,000; programs ran in grid order | Races, lost updates, and atomic contention never appear; a determinism test proves nothing |
| No bounds checking | An unmasked 64-element load from a 4-element tensor raised nothing and returned the 4 values followed by zeros | Missing masks pass silently; use guard bands, and a sanitizer on the GPU |
| `tl.device_assert` does not fire | A failing assertion passed, with and without `TRITON_DEBUG=1` | Assert on scalars with Python `assert`, or check on the GPU in debug mode |
| BF16 `tl.dot` is wrong | A 16x16 BF16 dot differed from FP64 by about `2e10`; the same FP16 dot was within `1.3e-6` | BF16 matmul and attention numerics are GPU-only checks |
| FP32-to-BF16 casts truncate | `1 + 2^-8 + 2^-9` became `1.0`; PyTorch's round-to-nearest-even gives `1.0078125` | Interpreter BF16 outputs can be one unit in the last place from GPU results |
| `input_precision` is not emulated | `"ieee"`, `"tf32"`, and `"tf32x3"` FP32 dots were bitwise identical | TF32 error never appears on the CPU |
| Python `float` arguments stay double precision | The GPU JIT types an unannotated Python float argument as `fp32` (`mangle_type`), and cross-compiled TTIR performs `1.0 - beta2` as an `f32` subtraction; the interpreter passes the Python float unconverted. With `beta2 = 1 - 1e-9`, the interpreter computed `1 - beta2 ≈ 1e-9` where FP32 gives 0, and `eps = 1e-50` survived where FP32 underflows to 0 | Scalar-precision bugs (bias corrections, tiny epsilons) pass interpreter tests and fail on the GPU |
| Grid limits are not enforced | A launch with 70,000 programs on grid axis 1 ran; CUDA allows at most 65,535 on axes 1 and 2 | Check grid extents on the host |
| Multi-configuration autotuning needs a GPU driver | A two-configuration `@triton.autotune` kernel raised `RuntimeError: 0 active drivers ([]). There should only be one.`; a single configuration ran | Pass one configuration under the interpreter and tune on the GPU |
| Code generation is skipped | `num_warps`, `num_stages`, layouts, registers, and shared-memory limits have no effect | Resource failures, spills, and all timing need the GPU |

## Environment setup workflow

1. Select the execution track and hardware before choosing package builds.
2. Create an isolated project environment.
3. Use the [official PyTorch installation selector](https://pytorch.org/get-started/locally/) for the target runtime.
4. Keep framework/compiler dependencies compatible. Do not blindly upgrade PyTorch and Triton independently.
5. Add optional packages only for the chosen exercise, such as a supported quantization stack.
6. Save a reproducible manifest after installation and before measuring.

Useful read-only checks in that environment:

```bash
python --version
python -m pip show torch triton
python -m pip check
```

If a package is intentionally absent for a CPU-only track, interpret that explicitly rather than calling the missing GPU exercises validated.

This standalone PyTorch check prints framework/runtime identity. It reports accelerator availability without pretending that an unavailable GPU passed a GPU test:

```python
import platform
import torch

print("Python:", platform.python_version())
print("PyTorch:", torch.__version__)
print("PyTorch CUDA build:", torch.version.cuda)
print("PyTorch HIP build:", torch.version.hip)
print("CUDA/ROCm available:", torch.cuda.is_available())
print("CPU intra-op threads:", torch.get_num_threads())
if torch.cuda.is_available():
    print("Selected GPU:", torch.cuda.get_device_name(torch.cuda.current_device()))
else:
    print("GPU exercises are unavailable in this environment.")
```

For a GPU-required lab, use a strict availability check and fail clearly, as the lab scripts do. The manifest check above has a different purpose: inventory, not GPU validation.

Do not store secrets in a manifest. Package listings can contain private repository URLs or credentials; review/redact before sharing.

## Version-sensitive areas to revisit

| Area | What to verify |
| --- | --- |
| AMP | Modern `torch.amp` constructor/signature and device/dtype support; `torch.amp.custom_fwd`/`custom_bwd` with `device_type` (2.4+) replace the deprecated `torch.cuda.amp` decorators |
| FP32/TF32 controls | PyTorch 2.9 introduced per-backend `fp32_precision` controls (`torch.backends.fp32_precision`, `torch.backends.cuda.matmul.fp32_precision`, `torch.backends.cudnn.conv.fp32_precision`); 2.15 adds `"bfx9"` for CUDA matmuls on CUDA 12.9+ builds. The old `allow_tf32` flags are slated for deprecation. Do not mix the two families ([chapter 07](../chapters/07_precision_and_amp.md)) |
| Compilation | Supported backend, dynamic-shape behavior, modes, diagnostics, and cache policy |
| Attention | SDPA masks, dropout, backend eligibility, and numerical differences; `enable_gqa` (2.5+); FlexAttention (introduced in 2.5) and its LSE return API |
| Quantization | Current TorchAO/PT2E APIs, calibration/export flow, and hardware kernels. This book checked TorchAO 0.18.0, which requires PyTorch 2.11+; the project's README now says new feature development is minimized, with low-level primitives moving into `torch` and end-to-end workflows maintained for future releases ([chapter 12](../chapters/12_inference_attention_and_quantization.md)) |
| Checkpointing | Explicit mode choice, RNG/state handling, and interaction with compilation |
| Distributed sharding | FSDP2's `fully_shard` is public as `torch.distributed.fsdp.fully_shard` from 2.6 (earlier releases from 2.4 exposed it under the private `torch.distributed._composable.fsdp`); FSDP1's `FullyShardedDataParallel` remains, but the documentation points to FSDP2. DTensor, tensor parallelism, and pipelining are documented as experimental or alpha |
| Pipelining | `torch.distributed.pipelining` schedules accept `scale_grads` (default `True`, dividing gradients by the microbatch count) from 2.7; earlier releases reject the argument and sum microbatch gradients ([chapter 24](../chapters/24_tensor_and_pipeline_parallelism.md#torchdistributedpipelining)) |
| Custom operators | `custom_op`, `register_fake`, `register_autograd`, and `opcheck` need 2.4+; `torch.library.triton_op` and `wrap_triton` need 2.6+ (2.5 had only a private predecessor); `register_autocast` appears from 2.7 ([chapter 20](../chapters/20_triton_backward_and_custom_ops.md)) |
| Optimizers | Which optimizers and devices have `foreach` and `fused` paths, the default-selection rule, and per-launch tensor limits ([chapter 23](../chapters/23_fused_optimizers.md#which-optimizers-and-devices-have-which-path)) |
| Triton | Target support, dot shapes/dtypes, precision options (`TRITON_F32_DEFAULT`), launch settings, interpreter limitations, and the FP-fusion default, which Triton 3.9 warns will change in 3.10 (`TRITON_DEFAULT_FP_FUSION`) |
| Triton block pointers | Deprecated in 3.7 and removed in 3.9: `tl.make_block_ptr` raises `NotImplementedError`, `tl.advance` is gone, and `tl.load`/`tl.store` no longer accept `boundary_check` or `padding_option`. Port to `tl.make_tensor_descriptor` or the host-side `TensorDescriptor`, which on TMA targets need `triton.set_allocator` ([chapter 21](../chapters/21_triton_advanced_patterns.md#block-pointers-and-tensor-descriptors)) |
| Profiling | Supported activities and table column names for the installed backend/release; Inductor kernel naming (`r0_numel`/`R0_BLOCK` replaced `rnumel`/`RBLOCK`) |
| Serving engines | Defaults for batching budgets, chunked prefill, preemption, prefix caching (including the hash function), and speculative decoding change between releases; record them in the manifest ([chapter 25](../chapters/25_llm_serving_systems.md#build-or-adopt-a-serving-engine)) |

Avoid depending on implicit defaults in a performance report. Precision, compiler, deterministic-algorithm, and sampling policies should be recorded explicitly.

## Source map: fundamentals and measurement

- [Tensor basics](https://docs.pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html)
- [Training-loop basics](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html)
- [Tensor views](https://docs.pytorch.org/docs/stable/tensor_view.html)
- [Native cosine and distance implementations](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/Distance.cpp)
- [Autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html)
- [Numerical accuracy](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html)
- [Benchmark recipe](https://docs.pytorch.org/tutorials/recipes/recipes/benchmark.html)
- [Benchmark utilities](https://docs.pytorch.org/docs/stable/benchmark_utils.html)
- [Profiler recipe](https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html)
- [Profiler API](https://docs.pytorch.org/docs/stable/profiler.html)
- [CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html)
- [CUDA memory visualization](https://docs.pytorch.org/docs/stable/torch_cuda_memory.html)

## Source map: framework and systems optimization

- [Performance tuning guide](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html)
- [AMP documentation](https://docs.pytorch.org/docs/stable/amp.html)
- [Compiler documentation](https://docs.pytorch.org/docs/stable/torch.compiler.html)
- [Activation checkpointing](https://docs.pytorch.org/docs/stable/checkpoint.html)
- [Data loading](https://docs.pytorch.org/docs/stable/data.html)
- [Scaled dot-product attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)
- [torchao](https://docs.pytorch.org/ao/stable/index.html)
- [Distributed overview](https://docs.pytorch.org/docs/stable/distributed.html)
- [DistributedDataParallel](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html)
- [FSDP documentation](https://docs.pytorch.org/docs/stable/fsdp.html)
- [Reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html)

## Source map: hardware and Triton

- [CUDA best-practices guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)
- [Triton repository and compatibility](https://github.com/triton-lang/triton)
- [Official vector addition](https://github.com/triton-lang/triton/blob/main/python/tutorials/01-vector-add.py)
- [Official fused softmax](https://github.com/triton-lang/triton/blob/main/python/tutorials/02-fused-softmax.py)
- [Official matrix multiplication](https://github.com/triton-lang/triton/blob/main/python/tutorials/03-matrix-multiplication.py)
- [Official layer normalization, including backward](https://github.com/triton-lang/triton/blob/main/python/tutorials/05-layer-norm.py)
- [Official debugging guide source](https://github.com/triton-lang/triton/blob/main/docs/programming-guide/chapter-3/debugging.rst)
- [Official benchmark utilities source](https://github.com/triton-lang/triton/blob/main/python/triton/testing.py)

Where rendered documentation was inaccessible during authoring, official public GitHub sources supplied the API/tutorial evidence. For example, current PyTorch CUDA semantics are available in the repository as [cuda.md](https://github.com/pytorch/pytorch/blob/main/docs/source/notes/cuda.md); older source paths can differ.

## Source map: Triton debugging, training kernels, and advanced patterns

Links pinned to `v3.9.0` or `v2.15.0` show the exact releases the chapters were checked against; `main` and `stable` links move.

- **Chapter 19, debugging and profiling:** Triton [debugging guide](https://github.com/triton-lang/triton/blob/v3.9.0/docs/programming-guide/chapter-3/debugging.rst), [README and environment variables](https://github.com/triton-lang/triton/blob/v3.9.0/README.md), [`knobs.py`](https://github.com/triton-lang/triton/blob/v3.9.0/python/triton/knobs.py), [`testing.py`](https://github.com/triton-lang/triton/blob/v3.9.0/python/triton/testing.py), and [Proton](https://github.com/triton-lang/triton/tree/v3.9.0/third_party/proton) (all v3.9.0); PyTorch [compile troubleshooting (v2.15.0)](https://github.com/pytorch/pytorch/blob/v2.15.0/docs/source/user_guide/torch_compiler/torch.compiler_troubleshooting.md), [`torch._logging`](https://docs.pytorch.org/docs/stable/logging.html), and [CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html); NVIDIA [Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html), [Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html), [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html), and [Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/index.html); AMD [rocprofv3](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/how-to/using-rocprofv3.html).
- **Chapter 20, backward kernels and custom operators:** the [Triton layer-norm tutorial](https://github.com/triton-lang/triton/blob/main/python/tutorials/05-layer-norm.py); PyTorch [custom operators landing page](https://docs.pytorch.org/tutorials/advanced/custom_ops_landing_page.html), [Python custom operators](https://docs.pytorch.org/tutorials/advanced/python_custom_ops.html), [`torch.library`](https://docs.pytorch.org/docs/stable/library.html), [Custom Operators Manual](https://docs.pytorch.org/docs/main/notes/custom_operators.html), [user-defined Triton kernels with `torch.compile`](https://docs.pytorch.org/tutorials/recipes/torch_compile_user_defined_triton_kernel_tutorial.html), [extending PyTorch](https://docs.pytorch.org/docs/stable/notes/extending.html), [extending `torch.func`](https://docs.pytorch.org/docs/stable/notes/extending.func.html), [gradcheck mechanics](https://docs.pytorch.org/docs/stable/notes/gradcheck.html), [autocast and custom autograd functions](https://docs.pytorch.org/docs/stable/notes/amp_examples.html#autocast-and-custom-autograd-functions), [AMP op reference](https://docs.pytorch.org/docs/stable/amp.html), [stream semantics of backward passes](https://docs.pytorch.org/docs/stable/notes/cuda.html#stream-semantics-of-backward-passes), and [custom C++ and CUDA operators](https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html); the [Layer Normalization](https://arxiv.org/abs/1607.06450) and [RMSNorm](https://arxiv.org/abs/1910.07467) papers.
- **Chapter 21, advanced patterns:** [Triton 3.9.0 release notes](https://github.com/triton-lang/triton/releases/tag/v3.9.0); the [`triton.language` reference](https://triton-lang.org/main/python-api/triton.language.html), [`triton.autotune`](https://triton-lang.org/main/python-api/generated/triton.autotune.html), and [`triton.heuristics`](https://triton-lang.org/main/python-api/generated/triton.heuristics.html); release/3.9.x tutorials for [matrix multiplication](https://github.com/triton-lang/triton/blob/release/3.9.x/python/tutorials/03-matrix-multiplication.py), [low-memory dropout](https://github.com/triton-lang/triton/blob/release/3.9.x/python/tutorials/04-low-memory-dropout.py), [grouped GEMM](https://github.com/triton-lang/triton/blob/release/3.9.x/python/tutorials/08-grouped-gemm.py), [persistent matmul](https://github.com/triton-lang/triton/blob/release/3.9.x/python/tutorials/09-persistent-matmul.py), and [block-scaled matmul](https://github.com/triton-lang/triton/blob/release/3.9.x/python/tutorials/10-block-scaled-matmul.py); PyTorch [reproducibility notes](https://docs.pytorch.org/docs/stable/notes/randomness.html) and [`torch.use_deterministic_algorithms`](https://docs.pytorch.org/docs/stable/generated/torch.use_deterministic_algorithms.html); papers on [Philox](https://doi.org/10.1145/2063384.2063405), [Stream-K](https://arxiv.org/abs/2301.03598), and [FP8 formats](https://arxiv.org/abs/2209.05433).
- **Chapter 22, fused attention:** [FlashAttention](https://arxiv.org/abs/2205.14135), [FlashAttention-2](https://arxiv.org/abs/2307.08691), [online softmax normalizer](https://arxiv.org/abs/1805.02867), [self-attention without O(n^2) memory](https://arxiv.org/abs/2112.05682), and [FlexAttention](https://arxiv.org/abs/2412.05496) papers; the [Triton fused-attention tutorial](https://github.com/triton-lang/triton/blob/main/python/tutorials/06-fused-attention.py) and [`tl.dot` reference](https://triton-lang.org/main/python-api/generated/triton.language.dot.html); PyTorch [SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html), [`torch.nn.attention` and `sdpa_kernel`](https://docs.pytorch.org/docs/stable/nn.attention.html), and [FlexAttention API](https://docs.pytorch.org/docs/stable/nn.attention.flex_attention.html).
- **Lab 2, reductions and layer normalization:** the [Triton fused-softmax tutorial](https://github.com/triton-lang/triton/blob/main/python/tutorials/02-fused-softmax.py), [`triton.testing.do_bench`](https://triton-lang.org/main/python-api/generated/triton.testing.do_bench.html), [`F.layer_norm`](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.layer_norm.html), [`torch.testing`](https://docs.pytorch.org/docs/stable/testing.html), and [`torch.compile`](https://docs.pytorch.org/docs/stable/generated/torch.compile.html); [Welford (1962)](https://doi.org/10.1080/00401706.1962.10490022) and [Chan, Golub, and LeVeque (1983)](https://doi.org/10.1080/00031305.1983.10483115) on variance algorithms; plus the layer-norm tutorial, debugging guide, and AMP reference listed above.
- **Lab 3, matmul and benchmarking:** the [v3.9.0 matrix-multiplication tutorial](https://github.com/triton-lang/triton/blob/v3.9.0/python/tutorials/03-matrix-multiplication.py), [autotuner source](https://github.com/triton-lang/triton/blob/v3.9.0/python/triton/runtime/autotuner.py), and [interpreter source](https://github.com/triton-lang/triton/blob/v3.9.0/python/triton/runtime/interpreter.py) (what the CPU interpreter emulates); PyTorch [numerical accuracy notes](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html); [Higham and Mary (2019)](https://doi.org/10.1137/18M1226312) on probabilistic rounding-error analysis; plus the `tl.dot`, `autotune`, `do_bench`, and `torch.compile` references above.

## Source map: optimizers, parallelism, and serving

- **Chapter 23, optimizer steps:** v2.15.0 sources for the [`torch.optim` documentation](https://github.com/pytorch/pytorch/blob/v2.15.0/docs/source/optim.md), [`optimizer.py`](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/optim/optimizer.py), [`adam.py`](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/optim/adam.py), [`adamw.py`](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/optim/adamw.py), [`clip_grad.py`](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/nn/utils/clip_grad.py), [`grad_scaler.py`](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/amp/grad_scaler.py), [AMP](https://github.com/pytorch/pytorch/blob/v2.15.0/docs/source/amp.md), [AMP examples](https://github.com/pytorch/pytorch/blob/v2.15.0/docs/source/notes/amp_examples.md), [`MultiTensorApply.cuh`](https://github.com/pytorch/pytorch/blob/v2.15.0/aten/src/ATen/native/cuda/MultiTensorApply.cuh), and [FSDP2 `fully_shard`](https://github.com/pytorch/pytorch/blob/v2.15.0/docs/source/distributed.fsdp.fully_shard.md); tutorials on the [compiled optimizer](https://github.com/pytorch/tutorials/blob/main/recipes_source/compiling_optimizer.rst) and [compiled optimizer with an LR scheduler](https://github.com/pytorch/tutorials/blob/main/recipes_source/compiling_optimizer_lr_scheduler.py); the [torchao low-bit and offload optimizers README](https://github.com/pytorch/ao/blob/main/torchao/optim/README.md); papers on [Adam](https://arxiv.org/abs/1412.6980), [AdamW](https://arxiv.org/abs/1711.05101), [mixed-precision training](https://arxiv.org/abs/1710.03740), [Adafactor](https://arxiv.org/abs/1804.04235), [8-bit optimizers](https://arxiv.org/abs/2110.02861), [ZeRO](https://arxiv.org/abs/1910.02054), and [ZeRO-Offload](https://arxiv.org/abs/2101.06840).
- **Chapter 24, tensor, sequence, and pipeline parallelism:** PyTorch 2.15 documentation for [tensor parallelism](https://docs.pytorch.org/docs/2.15/distributed.tensor.parallel.html), [DTensor](https://docs.pytorch.org/docs/2.15/distributed.tensor.html), [pipelining](https://docs.pytorch.org/docs/2.15/distributed.pipelining.html), [the distributed package](https://docs.pytorch.org/docs/2.15/distributed.html), and [distributed checkpoint](https://docs.pytorch.org/docs/2.15/distributed.checkpoint.html); the [tensor-parallel tutorial](https://docs.pytorch.org/tutorials/intermediate/TP_tutorial.html), [DeviceMesh recipe](https://docs.pytorch.org/tutorials/recipes/distributed_device_mesh.html), and [TorchTitan](https://github.com/pytorch/torchtitan); papers on [Megatron-LM](https://arxiv.org/abs/1909.08053), [Megatron-LM at scale and interleaved schedules](https://arxiv.org/abs/2104.04473), [sequence parallelism and activation recomputation](https://arxiv.org/abs/2205.05198), [GPipe](https://arxiv.org/abs/1811.06965), [PipeDream](https://arxiv.org/abs/1806.03377), [memory-efficient pipelining (PipeDream-Flush)](https://arxiv.org/abs/2006.09503), [zero-bubble pipelining](https://arxiv.org/abs/2401.10241), [ring attention](https://arxiv.org/abs/2310.01889), [ring-based sequence parallelism](https://arxiv.org/abs/2105.13120), and [DeepSpeed Ulysses](https://arxiv.org/abs/2309.14509); NVIDIA [nccl-tests performance notes](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md) and [NCCL environment variables](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html).
- **Chapter 25, LLM serving:** papers on [PagedAttention](https://arxiv.org/abs/2309.06180), [Orca](https://www.usenix.org/conference/osdi22/presentation/yu), [SARATHI](https://arxiv.org/abs/2308.16369), [Sarathi-Serve](https://arxiv.org/abs/2403.02310), [DistServe](https://arxiv.org/abs/2401.09670), [Splitwise](https://arxiv.org/abs/2311.18677), [speculative decoding](https://arxiv.org/abs/2211.17192), [speculative sampling](https://arxiv.org/abs/2302.01318), [Medusa](https://arxiv.org/abs/2401.10774), [EAGLE](https://arxiv.org/abs/2401.15077), [multi-query attention](https://arxiv.org/abs/1911.02150), [GQA](https://arxiv.org/abs/2305.13245), [KIVI](https://arxiv.org/abs/2402.02750), [KVQuant](https://arxiv.org/abs/2401.18079), and [SGLang](https://arxiv.org/abs/2312.07104); the [FlashAttention README](https://github.com/Dao-AILab/flash-attention/blob/main/README.md) (split-KV inference and paged KV); engine documentation for [SGLang](https://docs.sglang.io/), vLLM's [prefix-caching design](https://github.com/vllm-project/vllm/blob/main/docs/design/prefix_caching.md), [optimization and tuning](https://github.com/vllm-project/vllm/blob/main/docs/configuration/optimization.md), and [repository](https://github.com/vllm-project/vllm), and TensorRT-LLM's [paged attention, in-flight batching, and scheduling](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/features/paged-attention-ifb-scheduler.md); PyTorch's [numerical accuracy notes (v2.9.0)](https://github.com/pytorch/pytorch/blob/v2.9.0/docs/source/notes/numerical_accuracy.rst) and the [gpt-fast reference decoder](https://github.com/meta-pytorch/gpt-fast/blob/main/generate.py).

## What was and was not verified locally

The book is written on macOS, which has no supported Triton installation, so its code was validated in a Linux ARM virtual machine set up exactly as in [the interpreter track](#set-up-the-triton-cpu-interpreter-track): Ubuntu 26.04, Python 3.14, PyTorch 2.15.0+cpu, and Triton 3.9.0.

What ran:

- Every standalone Triton script passed its `__main__` correctness checks under `TRITON_INTERPRET=1` against PyTorch references, in FP64 where practical. The code-inspection script of chapter 19 cross-compiled kernels for NVIDIA and AMD targets without a GPU.
- CPU PyTorch examples ran: `torch.compile` on CPU, `torch.library` operators with `opcheck` and `gradcheck`, eager FlexAttention, optimizer comparisons, and gloo-backend distributed examples (two processes, plus one eight-process composition check) covering DTensor, tensor and pipeline parallelism, distributed checkpointing, and collective-mismatch debugging.
- The [tiny decoder and restart capstone](../chapters/33_pretraining_capstone.md#gate-1-reference-and-resume) uses native macOS CPU PyTorch 2.6.0. It is a synthetic correctness check, not a GPU pilot or a model-quality benchmark.
- Every standard-library block ran with plain Python, every Python block parses, and the site builds in strict mode with all internal links and anchors resolving.

Still **not** verified:

- GPU compilation, register and shared-memory limits, and the performance of any kernel. Every timing, speedup, bandwidth, throughput, and goodput figure is hypothetical or simulator output.
- Concurrency effects: races, atomic nondeterminism, and bitwise-determinism claims for GPU reductions. The interpreter runs programs one at a time.
- NCCL collectives, multi-node behavior, and communication/computation overlap.
- CUDA streams, CUDA graphs, and the GPU compiler paths that generate Triton (GPU Inductor; the fake-tensor and compiled paths of `triton_op`).
- FP8 and TMA hardware paths, BF16 `tl.dot` numerics (the 3.9 interpreter computes them incorrectly), and TF32 behavior.
- Serving-engine behavior; chapter 25's mechanisms were checked with reference oracles and a simulator.
- Training convergence or model quality after any precision, optimizer, or parallelism change.

The material was first written against PyTorch 2.9 and re-checked against 2.15.0 for this edition. Some source links in chapters 05, 06, 07, and 25 remain pinned to the `v2.9.0` tag; they show the source as of that tag, so compare with your release before relying on a detail.

Run the relevant checks from [appendix B](./b_correctness_and_benchmark_recipes.md) and each chapter in your target environment. Source review and interpreter or CPU execution reduce errors but do not replace execution on the target hardware.

This book's sources were reviewed on 2026-12-01 against PyTorch 2.15.0, Triton 3.9.0, and TorchAO 0.18.0, the newest releases on PyPI that day. Preserve your own environment manifest and review fast-moving APIs when returning to the material later.
