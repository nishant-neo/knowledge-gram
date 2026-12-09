---
title: "PyTorch Optimization: From First Principles to Custom GPU Kernels"
tags: [pytorch, optimization, book, index]
---

# PyTorch Optimization
## From First Principles to Custom GPU Kernels

This is a study book, not a list of performance tricks. It develops a way to reason about PyTorch programs, measure them honestly, identify the limiting resource, change the right layer, and verify that the result still computes the intended problem.

**Material:** 37 chapters, three hands-on Triton kernel labs, and four appendices across 45 linked notes. Chapters include worked reasoning, runnable examples, failure modes, and exercises with solutions. The inference part includes hands-on chapters on NVIDIA Triton Inference Server and vLLM.

The route starts with tensors and a training step. It progresses through execution, hardware, measurement, profiling, layouts, differentiation, precision, compilation, memory, input pipelines, inference, and distributed training. Triton is a substantial later part of the book, after the reader has learned when a custom kernel is justified: it runs from the programming model through debugging, training-ready backward kernels, advanced patterns, and fused attention. The book then scales out to optimizer steps, tensor and pipeline parallelism, and LLM serving. The last part applies the training foundations to pretraining a decoder-only base model.

**Starting knowledge:** Basic Python. The opening chapter supplies the tensor/model vocabulary; prior CUDA experience is not required.

**New to PyTorch?** Start with [the first training step](./chapters/00_tensor_and_model_primer.md) and follow the [zero-to-hero route](#zero-to-hero-start-here). You only need a CPU for the opening experiments. On a first pass, run the small example and answer its main question; come back for hardware details and reference tables when you have a reason to use them.

**Destination:** Independently investigate a workload, defend an optimization using evidence, implement selected fused/reduction kernels, and maintain a reproducible performance and correctness report. Finishing a book is not a substitute for running the experiments.

## Read in a browser (localhost)

The whole book, including the Triton labs and LLM pretraining chapters, can be read as a searchable MkDocs Material site. Building the reading site does not require PyTorch, Triton, or a GPU.

From the repository root (the directory containing `mkdocs.yml`), create a documentation-only virtual environment. CI uses Python 3.13.

```bash
python3 -m venv .venv-docs
source .venv-docs/bin/activate
python -m pip install -r requirements-docs.txt
python -m mkdocs serve --dev-addr 127.0.0.1:8000
```

Open [the local book](http://127.0.0.1:8000/knowledge-gram/pytorch-optimization/), or the URL printed by MkDocs. Changes to the book reload automatically. Press `Ctrl+C` to stop the server. On later visits, activate the environment and run the final command again.

The site includes chapter navigation, search, syntax-highlighted code, collapsible answers, equations, and Mermaid diagrams. MathJax and Mermaid load from CDNs, so browser equation and diagram rendering require internet access; the Markdown notes remain usable offline in Obsidian.

To check the site without starting a server:

```bash
python -m mkdocs build --strict
```

The generated site is written to `site/`. Both `site/` and `.venv-docs/` are ignored by Git.

### Read both books from one home page

This book shares a website with the [Interviews Guide](../interviews/). A library home page links to both, and the logo at the top of every book page returns to it. To build and browse the whole library locally:

```bash
scripts/build_library.sh --serve
```

Then open `http://127.0.0.1:8000/knowledge-gram/`. Without `--serve`, the script builds the library into `site/` with strict validation, which is what CI runs.

## Publish on GitHub Pages

GitHub Pages hosts a separate website; it is not needed for the localhost preview.

1. Commit and push the book sources, `mkdocs.yml`, `requirements-docs.txt`, `.gitignore`, and `.github/workflows/pages.yml` to the repository's `main` branch.
2. On GitHub, open **Settings > Pages > Build and deployment** and set **Source** to **GitHub Actions**.
3. In **Actions**, run **Deploy books to GitHub Pages** on `main`, or push a change to either book or its site configuration.
4. After the deployment succeeds, open [the library](https://nishant-neo.github.io/knowledge-gram/) and choose this book, or go straight to [the hosted book](https://nishant-neo.github.io/knowledge-gram/pytorch-optimization/).

Pull requests validate the build but do not deploy. The workflow publishes only the library home page and the two generated book sites, not other vault folders. Review the book for private material before publishing: a Pages website can be public even when its source repository is private. If the repository owner or name changes, update `site_url` and `repo_url` in `mkdocs.yml`.

## Open this in Obsidian

1. In Obsidian, choose **Open folder as vault** and select this `pytorch_optimization_book` directory. Alternatively, place the directory in an existing vault.
2. Open this `README` note and follow the chapter links.
3. Use Reading view for tables, equations, and collapsible solutions. Standard Markdown links, native math, and native Mermaid diagrams are used; no community plugins are required.
4. Use backlinks and search to revisit concepts across chapters. Tags group the book by topic.
5. Put your own experiment notes beside the [experiment workbook](./appendices/c_experiment_workbook.md), rather than changing baseline results after an experiment.

All book notes and the three Triton labs live inside this folder. Official documentation links require internet access; the explanations, exercises, and solutions can be studied offline.

## How to study rather than skim

On a first pass, follow the chapter's small example and pause before opening its answer. Use diagrams to trace a value, a request, or a unit of work. Once you can explain what happens without the diagram, return to the derivation or hardware notes. You don't need to memorize the advanced details to keep reading.

For each chapter:

1. **Predict:** Explain the expected execution or cost before running anything.
2. **Reproduce:** Run the applicable example in an appropriate environment.
3. **Measure:** Record a baseline and the measurement boundary.
4. **Change one variable:** Avoid a bundle of unexplained tweaks.
5. **Validate:** Check outputs, gradients or quality metrics, memory, and performance.
6. **Explain:** Write down why the change helped, did nothing, or regressed.

Read the exercises before expanding their solutions. Return to the same workload after learning a new layer; the point is to improve the quality of your decisions, not to collect unrelated microbenchmark wins.

## Part I: Build the mental model

| Chapter | Main questions |
| --- | --- |
| [00. Tensors, models, and one training step](./chapters/00_tensor_and_model_primer.md) | What are shape, dtype, device, storage, parameters, gradients, and updates? |
| [01. How PyTorch actually executes](./chapters/01_execution_and_autograd_runtime.md) | Where do Python, dispatcher, libraries, kernels, streams, and autograd spend time? |
| [02. Hardware and cost models](./chapters/02_hardware_and_cost_models.md) | Is this limited by compute, memory traffic, launches, transfers, or dependencies? |
| [03. Measurement and experimental design](./chapters/03_measurement_and_experiments.md) | What does the timer measure, and is the comparison meaningful? |
| [04. Profiling and bottleneck diagnosis](./chapters/04_profiling_and_diagnosis.md) | How do tables and timelines turn symptoms into testable hypotheses? |

## Part II: Optimize ordinary PyTorch first

| Chapter | Main questions |
| --- | --- |
| [05. Tensor layouts and vectorization](./chapters/05_tensor_layouts_and_vectorization.md) | Which operations are views, copies, broadcasts, gathers, or real computation? |
| [06. Autograd and training loops](./chapters/06_autograd_and_training_loops.md) | How do gradient lifetimes, accumulation, logging, and optimizer steps affect cost and semantics? |
| [07. Precision, numerical error, and AMP](./chapters/07_precision_and_amp.md) | What can change precision safely, and how should numerical quality be validated? |
| [08. Compilation with torch.compile](./chapters/08_torch_compile.md) | What are graph breaks, guards, specialization, recompilation, and amortization? |
| [09. Memory, allocation, and checkpointing](./chapters/09_memory_and_checkpointing.md) | What occupies memory, why does it remain live, and when is recomputation worthwhile? |

## Part III: Optimize the surrounding system

| Chapter | Main questions |
| --- | --- |
| [10. The input and data pipeline](./chapters/10_data_pipeline.md) | How do storage, decoding, workers, padding, and sampling starve an accelerator? |
| [11. Transfers, streams, and CUDA graphs](./chapters/11_transfers_streams_and_graphs.md) | When is asynchronous work actually overlapped, ordered, and safe? |
| [13. Distributed training](./chapters/13_distributed_training.md) | Which memory and communication problems do DDP and sharding solve? |

## Part IV: Triton as an optimization tool

| Chapter | Main questions |
| --- | --- |
| [15. The Triton programming model](./chapters/15_triton_programming_model.md) | What does one program own, and how are logical tiles mapped to hardware? |
| [16. Triton memory and reductions](./chapters/16_triton_memory_and_reductions.md) | How do pointer tensors, strides, masks, and reduction identities compose? |
| [17. Fusion, softmax, and normalization](./chapters/17_triton_fusion_and_normalization.md) | How can a fused operator remove traffic without changing the mathematics? |
| [18. Tiled matrix multiplication and tuning](./chapters/18_triton_matmul_and_tuning.md) | How do reuse, accumulation, resource limits, and autotuning determine performance? |
| [19. Debugging, profiling, and inspecting Triton kernels](./chapters/19_triton_debugging_and_profiling.md) | How do you localize a wrong result, read compiled artifacts, and explain a kernel's performance? |
| [20. Backward kernels, autograd, and custom operators](./chapters/20_triton_backward_and_custom_ops.md) | What does a training-ready operator need beyond a correct forward kernel? |
| [21. Advanced Triton patterns](./chapters/21_triton_advanced_patterns.md) | When are atomics, split-K, persistent scheduling, tensor descriptors, randomness, and low precision worth their obligations? |
| [22. Fused attention in Triton](./chapters/22_triton_fused_attention.md) | How does streaming softmax avoid materializing attention scores, and what does its backward recompute? |
| [Lab 1: vector addition and softmax](./labs/01_triton_vector_add_softmax.md) | Two complete introductory scripts, numerical checks, and benchmark instructions |
| [Lab 2: reductions and layer normalization](./labs/02_triton_reductions_and_layernorm.md) | Arbitrary-width strided reductions, a LayerNorm kernel, a reusable test matrix, and a bandwidth benchmark |
| [Lab 3: matrix multiplication and benchmarking](./labs/03_triton_matmul_and_benchmarking.md) | A stride-general tiled matmul with grouped ordering, a fused epilogue, autotuning, and a TFLOP/s report |

## Part V: Advanced training systems

| Chapter | Main questions |
| --- | --- |
| [23. Optimizer steps and fused updates](./chapters/23_fused_optimizers.md) | Why is an optimizer step memory-bound, and how do foreach, fused, compiled, and custom updates change it? |
| [24. Tensor, sequence, and pipeline parallelism](./chapters/24_tensor_and_pipeline_parallelism.md) | How are layers and models split across devices, and what communication and bubbles does each split create? |

## Part VI: Synthesize and demonstrate mastery

| Chapter | Main questions |
| --- | --- |
| [27. Capstones and mastery checks](./chapters/27_capstones_and_mastery.md) | What concrete experiments demonstrate beginner, intermediate, and advanced competence? |

## Part VII: LLM pretraining

| Chapter | Main questions |
| --- | --- |
| [28. Pretrain a decoder-only Transformer](./chapters/28_decoder_pretraining.md) | Can a tiny causal decoder learn the prediction task and resume without changing its state? |
| [29. Build a pretraining corpus](./chapters/29_pretraining_data.md) | How do source rights, deduplication, tokenization, packing, and mixtures determine what the model sees? |
| [30. Plan compute, tokens, and memory](./chapters/30_pretraining_compute_budget.md) | What model, data, and hardware budget should a pilot test before scaling? |
| [31. Launch, observe, and recover a multi-node run](./chapters/31_multinode_training_and_recovery.md) | How do you launch distributed training, preserve the token objective, and restore committed progress? |
| [32. Diagnose instability and evaluate progress](./chapters/32_pretraining_stability_and_eval.md) | How do you distinguish a recipe regression from a data change and decide whether to continue? |
| [33. Capstone: From a tiny decoder to a cluster pilot](./chapters/33_pretraining_capstone.md) | What evidence should a single-device, multi-GPU, and multi-node pilot produce? |

## Part VIII: Inference optimization and serving

Read this part in the order shown. Chapter numbers and links are unchanged so existing bookmarks still work.

| Chapter | What you'll do |
| --- | --- |
| [34. From prediction to production](./chapters/34_inference_optimization_path.md) | Follow one prediction, then a streaming response, then two users sharing one GPU. |
| [12. Inference, attention, and quantization](./chapters/12_inference_attention_and_quantization.md) | Start with the CPU classifier, then study batching, attention backends, and lower precision. |
| [25. LLM serving systems](./chapters/25_llm_serving_systems.md) | Work through KV caching, scheduling, and speculative decoding, then see where serving engines fit. |
| [14. Production performance engineering](./chapters/14_production_performance.md) | Measure realistic traffic and reason about queueing, overload, and safe rollouts. |
| [35. NVIDIA Triton Inference Server](./chapters/35_nvidia_triton_inference_server.md) | Serve the classifier, check the scores against PyTorch, and measure dynamic batching. |
| [36. Serve and benchmark an LLM with vLLM](./chapters/36_vllm_serving.md) | Stream a response, compare one user with overlapping requests, and interpret latency and throughput. |
| [26. Retrieval optimization case study](./chapters/26_retrieval_case_study.md) | Practice the same measurement and optimization workflow on a non-generative workload. |

## Appendices

- [A. Glossary and mathematical toolkit](./appendices/a_glossary_and_math.md)
- [B. Correctness and benchmark recipes](./appendices/b_correctness_and_benchmark_recipes.md)
- [C. Experiment workbook and reusable checklists](./appendices/c_experiment_workbook.md)
- [D. Official sources, environment setup, and compatibility](./appendices/d_sources_and_compatibility.md)

## Reading paths

### Zero to hero: start here

**To run the opening examples:** Install a CPU build of PyTorch using the [official installation selector](https://pytorch.org/get-started/locally/) for your operating system. Save each standalone Python example in its own file, such as `classifier.py`, and run `python classifier.py` in the environment where you installed PyTorch. The documentation-only environment used to build this site does not install PyTorch.

The first five chapters are one experiment, not five topics to memorize. Keep your script, prediction, timing, and trace:

1. [Train a tiny classifier](./chapters/00_tensor_and_model_primer.md). Point to the line that actually changes a weight.
2. [Look inside the first layer](./chapters/01_execution_and_autograd_runtime.md). Check that 32 calls and one batched call produce the same scores.
3. [Make a cost prediction](./chapters/02_hardware_and_cost_models.md). The two versions do the same arithmetic, so what might the row loop spend extra time on?
4. [Measure the two versions](./chapters/03_measurement_and_experiments.md). Record the times and what you chose not to measure.
5. [Open a trace](./chapters/04_profiling_and_diagnosis.md). Find the extra layer calls and the stack. Decide what the trace explains and what it doesn't.

From there, build on work you have already done. You don't need to finish every advanced topic to start a project.

| Where to go | First task | You're ready to move on when... |
| --- | --- | --- |
| **II. Optimize ordinary PyTorch** ([start with layouts](./chapters/05_tensor_layouts_and_vectorization.md)) | Change one value through a transpose and check where it changes in the original. Then split a batch without changing its update. | You can check both the answer and the cost before and after a change. |
| **III. Optimize the surrounding system** ([start with the input pipeline](./chapters/10_data_pipeline.md)) | Follow one example from storage to a batch, and locate where the model might wait. | You can say whether faster loading, transfers, or model code would help, and how you'd test that. |
| **IV. Write a GPU kernel** ([start with Triton](./chapters/15_triton_programming_model.md)) | Assign ten outputs to three programs on paper, then run the vector-add lab on a supported setup. Read the advanced kernel chapters after you can explain the last tile. | You can show every output has one writer and check your result against PyTorch. |
| **V. Scale training** ([start with the optimizer step](./chapters/23_fused_optimizers.md)) | Count the values read and written in one weight update, then see what changes when training spans devices. | You can identify a limit in bytes or communication before proposing a change. |
| **VI. Pull it together** ([choose a capstone](./chapters/27_capstones_and_mastery.md)) | Apply the measurement workflow to a project of your choice. | Your report explains one tested change and one hypothesis you ruled out. |
| **VII. Pretrain a language model** ([start with the tiny decoder](./chapters/28_decoder_pretraining.md)) | Write the next-token targets by hand, then train and restart the CPU reference. | You can explain the prediction task and verify a restart before planning a GPU run. |

### Optimizing inference

Start with [Part VIII](./chapters/34_inference_optimization_path.md). It starts with the CPU inference walkthrough and branches by what the workload is waiting for. For a non-generative optimization project, try [the retrieval case study](./chapters/26_retrieval_case_study.md). Read the Triton internals when profiling identifies a plausible kernel-level opportunity or when learning to write kernels is itself the goal.

### Training and scaling focus

Read 02-04, 06-11, 13-14, then 23-24. Distinguish throughput from time-to-target-quality: faster steps with a changed optimization trajectory are not automatically a better training run.

### Pretrain a base LLM from scratch

Start with [chapter 28](./chapters/28_decoder_pretraining.md) and its CPU-runnable reference. Read chapters 29-32 while moving from a synthetic task to a measured training pilot, then complete the gates in [chapter 33](./chapters/33_pretraining_capstone.md). Use chapters 06-10, 13, and 23-24 as prerequisites or references. The later gates require actual GPU access; long-context training, expert parallelism, and post-training are follow-on tracks.

### Triton focus

Do not skip 01-04, 05, and 07. Then read 15-19 alongside labs 1-3, followed by 20-22. Triton cannot rescue a benchmark that measures the wrong boundary or an application dominated by CPU input work. Without a GPU, chapter 19 shows how to check kernel logic with the Triton CPU interpreter.

## Conventions and boundaries

- **Standalone example:** Includes the imports and inputs needed to run it, given the declared dependencies.
- **Integration fragment:** Demonstrates an interface or region inside an existing application; its surrounding assumptions are stated.
- **Pseudocode:** Uses `text` fences rather than pretending to be an executable script.
- **Worked numbers:** Illustrative arithmetic, not measurements from this repository or claims about your hardware.
- **Correctness contract:** Shape, dtype, device, layout, finite-value assumptions, gradients, tolerances, and output semantics are part of an operator's specification.
- **Performance claim:** Requires a measured workload and environment. None of the hypothetical improvements in this book should be read as a measured repository speedup.

CUDA-specific material is labeled. PyTorch also supports CPU and other accelerators; a CUDA example is not silently converted to CPU and declared validated. The Triton examples target an appropriate Linux NVIDIA/AMD GPU environment, not Apple's `mps` backend. Every standalone Triton script also runs under the Triton CPU interpreter (`TRITON_INTERPRET=1`) on Linux, which checks indexing and numerics without a GPU; [chapter 19](./chapters/19_triton_debugging_and_profiling.md) explains what that does and does not establish.

## Validation and maintenance

The book is written on macOS, which has no supported Triton installation. Its code was therefore validated in a Linux ARM virtual machine (Ubuntu 26.04, Python 3.14, PyTorch 2.15.0 CPU build, Triton 3.9.0):

- Every standalone Triton script passed its correctness checks under the Triton CPU interpreter against PyTorch references.
- CPU PyTorch examples ran, including `torch.compile` on CPU, custom-operator checks, and two-process `gloo` distributed examples.
- Standard-library calculations ran with plain Python. Every Python block parses, and the site builds in strict mode with all internal links and anchors resolving.

Still **not runtime-certified**: GPU compilation, register/shared-memory limits, races under true concurrency, CUDA streams and graphs, NCCL collectives, FP8 and TMA hardware paths, BF16 `tl.dot` numerics (the 3.9 interpreter computes these incorrectly), and every performance number. Interpreter limitations and the setup used are listed in [appendix D](./appendices/d_sources_and_compatibility.md).

Use the included numerical checks and the [correctness recipes](./appendices/b_correctness_and_benchmark_recipes.md) in your target environment before trusting a kernel or a timing. API/backend availability changes; the [source and compatibility appendix](./appendices/d_sources_and_compatibility.md) explains how to select documentation matching an installed release.

Documentation dependencies are isolated from the environments used to run examples. The site setup does not change model checkpoints, evaluation data, or the existing inference notebooks.
