# Language Modeling from Scratch

**A text-first study companion to Stanford CS336, Spring 2026.**

Building a language model starts with a deceptively small job: predict the next token. Scaling that job forces decisions about architecture, memory, parallel execution, what data to show the model, and how to measure what it learned. This book follows those decisions in the order they appear in [the Stanford class](https://cs336.stanford.edu/#schedule).

Read straight through without watching the videos, or jump to the chapter matching the lecture you want to review. Each chapter pairs independent explanations, derivations, and worked checks with the corresponding official written materials. Several chapters include small Python reference examples that run on a CPU without extra packages. This is not a transcript, a copy of the slides, or an assignment solution set. For exact classroom notation, demonstrations, and assignment requirements, use Stanford's links.

Every chapter also has recording checkpoints. These point to official video discussions that informed selected additions; the book's examples and explanations are original. You can use the links to cross-check a topic without watching the entire lecture.

## Reading map

| Class lectures | Chapter | What you should be able to do after reading |
| --- | --- | --- |
| 1 | [Text, tokens, and prediction](chapters/01-tokens.md) | Explain byte BPE, build shifted targets, and calculate token loss. |
| 2 | [Accounting for training](chapters/02-accounting.md) | Check tensor shapes, estimate FLOPs and bytes, and reason about arithmetic intensity. |
| 3–4 | [Transformer architecture](chapters/03-architecture.md) | Trace a decoder block and compare attention variants and expert routing. |
| 5–6 | [Hardware and kernels](chapters/04-kernels.md) | Explain memory traffic, tiling, fusion, and online softmax. |
| 7–8 | [Distributed training](chapters/05-parallelism.md) | Map memory and communication costs to sharding and parallelism choices. |
| 9–11 | [Scaling and inference](chapters/06-scaling-inference.md) | Fit and sanity-check a compute allocation; size the KV cache and reason about decode. |
| 12–14 | [Evaluation and data](chapters/07-evaluation-data.md) | Design a defensible evaluation and build an auditable pretraining dataset. |
| 15–17 | [Post-training and multimodality](chapters/08-post-training.md) | Distinguish SFT, preference learning, and RLVR, and trace multimodal inputs and outputs. |

The schedule also lists guest lectures 18 and 19 without written materials alongside them. They are not reconstructed here.

## How to study

You need basic Python, linear algebra, probability, and familiarity with gradients. You do not need a GPU to follow the worked examples. For every chapter, first read the explanation, then solve the check before reading its answer. Keep a notebook with four columns: **tensor shape**, **units**, **assumption**, and **test**. That is more useful than memorizing configurations.

The five official [assignments](https://cs336.stanford.edu/#assignments) cover model basics, systems, scaling, data, and alignment. The text is meant to prepare you to tackle them, not replace them. Where a formula is an estimate, the chapters say what it leaves out.
