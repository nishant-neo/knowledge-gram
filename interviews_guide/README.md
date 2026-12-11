---
title: "Interviews Guide: Retrieval, Ranking, Recommendation and LLMs at Staff and Principal Level"
tags: [interviews, book, index, retrieval, ranking, recommendation, ads, llm]
---

# Interviews Guide
## Retrieval, Ranking, Recommendation and LLMs at Staff and Principal Level

> *A senior engineer knows the answer. A staff engineer knows why it is the answer. A principal knows when it stops being the answer.*

<span id="qa-meta" data-questions="890" data-chapters="39" data-exercises="42"></span>

This is a working book for two people sitting on opposite sides of the same table.

For the **interviewer**, it is a question bank with intent: every question states what to listen for, contains a model answer you can calibrate against, gives escalating follow-ups, and lists the red flags that should end a line of inquiry. You should be able to open any chapter ten minutes before a loop and run a rigorous, levelled conversation.

For the **candidate**, it is a curriculum. Each chapter opens with a primer that is deliberately denser than an interview needs, because you cannot improvise depth. The question bank then shows the shape of a strong answer at each level, so you can rehearse the reasoning rather than memorise conclusions.

The centre of gravity is the work of a modern relevance team: **bi-encoders, cross-encoders, generative retrieval, CTR and CVR rankers, user embeddings, and user-item recommendation**. The guide deliberately extends outward into search, advertising, experimentation mathematics, deep learning, LLMs, production systems and technical leadership, because Staff and Principal engineers are hired for the edges of the map, not the centre.

**Material:** 39 chapters in eleven parts, 890 levelled questions with model answers, 7 full system-design mocks with 29 deep-dive probes, 15 ready-to-run paper-critique, debugging, reverse-design and domain-transfer exercises, a formula sheet, 20 ML coding exercises with reference solutions, and a curated reading list of about 190 papers and books.

## How every chapter is built

| Section | Interviewer uses it to | Candidate uses it to |
| --- | --- | --- |
| Why this matters | Decide whether the area belongs in this loop | Understand what is really being tested |
| Level calibration | Separate Senior, Staff and Principal signal | Self-assess honestly |
| Primer | Refresh before the loop | Build the depth the questions assume |
| Question bank | Pick 2-4 questions and escalate | Rehearse aloud, then open the model answer |
| Case study | Run a 30-45 minute open problem | Practise structuring ambiguity |
| Rapid-fire round | Warm up or probe breadth in 5 minutes | Find blind spots quickly |
| Preparation notes | Brief a new interviewer | Plan study time |

Every question carries three tags: `Level` (Foundations, Senior, Staff, Principal), `Type` (Concept, Math, Design, Debugging, Coding, Strategy) and an approximate `Time`. Model answers are collapsed so that a candidate can attempt the question first. Read [How to use this guide](./chapters/00_how_to_use_this_guide.md) before running your first loop.

## Contents

### Part 0 — Method

- [00. How to use this guide](./chapters/00_how_to_use_this_guide.md) — the levelling model, how to run and score a technical conversation, and how to prepare.

### Part I — Mathematical foundations

- [01. Probability, statistics and experimentation](./chapters/01_probability_statistics_and_experimentation.md) — estimators, A/B testing at scale, variance reduction, interleaving, off-policy evaluation, bandits.
- [02. Linear algebra, optimization and information theory](./chapters/02_linear_algebra_optimization_and_information_theory.md) — geometry of embeddings, factorization, optimizers, softmax, InfoNCE and sampled-softmax correction.
- [03. Deep learning fundamentals](./chapters/03_deep_learning_fundamentals.md) — initialisation, normalisation, attention, embeddings, numerics, debugging training.

### Part II — Retrieval

- [04. Retrieval system architecture](./chapters/04_retrieval_system_architecture.md) — the multi-stage funnel, budgets, hybrid fusion, freshness.
- [05. Lexical and learned sparse retrieval](./chapters/05_lexical_and_learned_sparse_retrieval.md) — BM25, dynamic pruning, SPLADE, when sparse beats dense.
- [06. Bi-encoders and contrastive learning](./chapters/06_bi_encoders_and_contrastive_learning.md) — two towers, negatives, temperature, logQ, distillation.
- [07. ANN search and vector indexing](./chapters/07_ann_search_and_vector_indexing.md) — IVF, PQ, HNSW, DiskANN, filtering, capacity planning.
- [08. Cross-encoders, late interaction and distillation](./chapters/08_cross_encoders_late_interaction_and_distillation.md) — rerankers, ColBERT, LLM rerankers.
- [09. Generative retrieval](./chapters/09_generative_retrieval.md) — DSI, semantic IDs, RQ-VAE, TIGER, constrained decoding.

### Part III — Ranking, recommendation and ads

- [10. Learning to rank](./chapters/10_learning_to_rank.md) — LambdaMART, listwise losses, unbiased LTR.
- [11. CTR prediction](./chapters/11_ctr_prediction.md) — FM to DCN-v2 to DIN, embedding tables, calibration.
- [12. CVR and multi-task learning](./chapters/12_cvr_and_multi_task_learning.md) — ESMM, delayed feedback, MMoE, PLE, value models.
- [13. User modeling and embeddings](./chapters/13_user_modeling_and_embeddings.md) — sequence models, multi-interest, lifelong behaviour.
- [14. Recommender systems end to end](./chapters/14_recommender_systems_end_to_end.md) — candidate generation, re-ranking, exploration, feedback loops.
- [15. Computational advertising](./chapters/15_computational_advertising.md) — auctions, autobidding, pacing, measurement.
- [16. Search: query understanding and relevance](./chapters/16_search_query_understanding_and_relevance.md) — intent, rewriting, labeling, LLM judges.

### Part IV — LLMs and advanced deep learning

- [17. Transformers and LLM internals](./chapters/17_transformers_and_llm_internals.md) — attention variants, RoPE, KV cache, MoE, scaling laws.
- [18. LLM training and alignment](./chapters/18_llm_training_and_alignment.md) — parallelism, PEFT, RLHF, DPO, GRPO, embedding models.
- [19. LLMs for search and recommendation](./chapters/19_llms_for_search_and_recommendation.md) — RAG, LLM rankers, generative recommenders.
- [20. Efficient inference and serving](./chapters/20_efficient_inference_and_serving.md) — latency anatomy, quantization, speculative decoding, cost.

### Part V — Systems, judgement and leadership

- [21. Evaluation, metrics and the online-offline gap](./chapters/21_evaluation_metrics_and_the_online_offline_gap.md)
- [22. Production ML systems](./chapters/22_production_ml_systems.md) — skew, leakage, versioning, monitoring.
- [23. ML system design cases](./chapters/23_ml_system_design_cases.md) — seven full mock design interviews.
- [24. Staff and principal leadership](./chapters/24_staff_and_principal_leadership.md) — strategy, influence, bets, behavioural depth.

### Part VI — Advanced modelling

- [25. Graph learning and knowledge graphs](./chapters/25_graph_learning_and_knowledge_graphs.md) — random walks, GNNs, PinSage, LightGCN, knowledge graphs, GraphRAG.
- [26. Reinforcement learning for recommendation](./chapters/26_reinforcement_learning_for_recommendation.md) — off-policy REINFORCE, SlateQ, offline RL, reward design.
- [27. Self-supervised and representation learning](./chapters/27_self_supervised_and_representation_learning.md) — contrastive, non-contrastive, masked and JEPA-style learning; foundation embeddings.
- [28. Multimodal and generative models](./chapters/28_multimodal_and_generative_models.md) — CLIP and SigLIP, vision-language models, diffusion, generative creatives.
- [29. LLM agents, tool use and reasoning](./chapters/29_llm_agents_tool_use_and_reasoning.md) — function calling, planning, test-time compute, agentic search, agent safety.

### Part VII — Rigour and responsibility

- [30. Causal inference beyond A/B tests](./chapters/30_causal_inference_beyond_ab_tests.md) — DAGs, double ML, uplift, IV, DiD, synthetic control, surrogates.
- [31. Uncertainty, robustness and continual learning](./chapters/31_uncertainty_robustness_and_continual_learning.md) — conformal prediction, shift detection, forgetting, DRO.
- [32. Data-centric ML and labelling](./chapters/32_data_centric_ml_and_labelling.md) — label noise, annotation programs, weak supervision, active learning, LLM labelling.
- [33. Responsible AI, fairness and LLM security](./chapters/33_responsible_ai_fairness_and_llm_security.md) — exposure fairness, regulation, prompt injection, privacy.

### Part VIII — Platform and product

- [34. Forecasting for marketplaces and ads](./chapters/34_forecasting_for_marketplaces_and_ads.md) — inventory, demand and capacity forecasting; probabilistic forecasts and decisions.
- [35. Recsys training infrastructure](./chapters/35_recsys_training_infrastructure.md) — embedding sharding, all-to-all, caching tiers, streaming training.
- [36. ML product sense and metric trees](./chapters/36_ml_product_sense_and_metric_trees.md) — from business goal to ML objective, sizing, prioritisation.

### Part IX — Interview formats

- [37. Paper critique, debugging and reverse design](./chapters/37_interview_formats.md) — ready-to-run rounds with materials, reveal tables and rubrics.

### Part X — Coding

- [38. ML coding from scratch](./chapters/38_ml_coding_from_scratch.md) — a 2-layer network with backprop, softmax, optimisers, normalisation, attention, autograd, BPE, training loops, LoRA and two-tower models, with tested solutions.

### Appendices

- [A. Interview loops and rubrics](./appendices/a_interview_loops_and_rubrics.md) — loop templates, scorecards, debrief protocol.
- [B. Formula sheet](./appendices/b_formula_sheet.md)
- [C. Coding exercises](./appendices/c_coding_exercises.md) — ML coding with reference solutions.
- [D. Reading list](./appendices/d_reading_list.md)

## Suggested routes

```mermaid
flowchart LR
    A[00 Method] --> B[Interviewer route]
    A --> C[Candidate route]
    B --> B1[Appendix A loops] --> B2[Pick chapters by role] --> B3[Rubric and debrief]
    C --> C1[Part I maths] --> C2[Part II retrieval] --> C3[Part III ranking] --> C4[Part IV LLMs] --> C5[Part V design and leadership] --> C6[Parts VI to IX breadth and formats]
```

**Interviewer, one hour before a loop.** Read the level calibration table of the chapter you will use, choose one Depth, one Staff and one Principal question, and skim their follow-ups. Never ask a question whose model answer you have not read.

**Candidate, six-week plan.** Week 1: Part I. Weeks 2-3: Part II and chapters 10-13. Week 4: chapters 14-16 and 21. Week 5: Part IV. Week 6: chapters 22-24 and two mock design cases per day from [chapter 23](./chapters/23_ml_system_design_cases.md), spoken aloud and timed.

**Retrieval specialist loop.** Chapters 04, 06, 07, 08, 09, 21, plus one case from chapter 23.

**Ranking and ads specialist loop.** Chapters 10, 11, 12, 15, 21, plus the ads case from chapter 23.

**LLM-for-relevance loop.** Chapters 17, 18, 19, 20 and 29, plus the RAG and generative-retrieval cases from chapter 23.

**Principal breadth loop.** One Principal question each from chapters 30, 31 and 33, a paper-critique or debugging round from [chapter 37](./chapters/37_interview_formats.md), and a product-sense case from chapter 36.

**Candidate, extended plan.** After the six weeks, add two weeks for Parts VI-IX: they are where Principal loops look for breadth.

## Read in a browser

This guide is part of a small library. A home page links to it, to the [PyTorch Optimization](../pytorch-optimization/) book and to the [Paper Notes](../papers/), and the logo at the top of every page returns there. When GitHub Pages is enabled for the repository, the library is published at [nishant-neo.github.io/knowledge-gram](https://nishant-neo.github.io/knowledge-gram/).

**Locally, both books:** from the repository root, install the documentation tools once, then build and serve the library:

```bash
python3 -m venv .venv-docs
source .venv-docs/bin/activate
python -m pip install -r requirements-docs.txt
scripts/build_library.sh --serve
```

Open `http://127.0.0.1:8000/knowledge-gram/` and choose a book or the paper notes. The paper notes are generated from the Obsidian notes in `Papers/` by `scripts/build_papers.py`, so edit the notes there.

**Locally, this guide only, with live reload while editing:**

```bash
python -m mkdocs serve -f mkdocs-interviews.yml --dev-addr 127.0.0.1:8001
```

Open `http://127.0.0.1:8001/knowledge-gram/interviews/`. In this mode the logo's link to the library home page has nothing to open.

It also opens directly as an Obsidian vault: choose **Open folder as vault** and select this `interviews_guide` folder. Use Reading view for equations, tables and collapsible answers.

### Practice tools on the website

Every chapter's question bank has a toolbar:

- **Level filter:** show only Foundations, Senior, Staff or Principal questions. Interviewers can pull a level-appropriate set in seconds.
- **Practice mode:** hides *Listen for*, follow-ups and red flags until you open the model answer, so candidates attempt each question cold.
- **Random question:** jumps to an unpractised question at the current level. The keyboard shortcut is `r`.
- **Mark practised:** tracks progress per chapter. The home page shows your totals. Progress is stored only in your browser.

## A note on fairness

A question bank is a tool, not a script. Use the same core questions for candidates at the same level, write evidence rather than impressions, and score against the rubric in [Appendix A](./appendices/a_interview_loops_and_rubrics.md). The model answers describe *one* excellent answer; a candidate who reaches a different, defensible conclusion through sound reasoning has met the bar.
