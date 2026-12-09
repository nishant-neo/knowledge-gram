---
title: "D - Reading List"
tags: [interviews, reading-list, papers, books, references]
---

# D. Reading list

[Contents](../README.md) | [Previous: Coding exercises](./c_coding_exercises.md)

> *Read the paper that started it, the paper that broke it, and the paper that shipped it.*

This list is deliberately short for each area. Each entry is one the author would expect a Staff or Principal candidate on a retrieval, ranking, recommendation or ads team to have read — or at least to be able to explain the core idea of and say where it breaks in production. Citations use the form *Author et al., Year, Title*; years refer to the main publication venue where one exists, so a few differ by a year from the preprint. URLs are omitted on purpose: every item is easy to find by title.

How to use it:

- **Candidates:** start with the minimum viable 20 below; then work outward through your weakest area. For each paper, write three lines: the core idea, the key equation or mechanism, and one production caveat. If you cannot write the caveat, you have not finished reading.
- **Interviewers:** a good probe is "Which paper in this area changed how you build systems, and what did it get wrong?" The second half of the question is the signal.

## Minimum viable 20 papers for this team

1. Karpukhin et al., 2020, *Dense Passage Retrieval for Open-Domain Question Answering* — the clean baseline for bi-encoder retrieval with in-batch and hard negatives.
2. Yi et al., 2019, *Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations* — the logQ correction and streaming frequency estimation for two-tower recommenders.
3. Covington et al., 2016, *Deep Neural Networks for YouTube Recommendations* — the canonical candidate-generation plus ranking architecture and its practical lessons.
4. Huang et al., 2020, *Embedding-based Retrieval in Facebook Search* — what it takes to put dense retrieval into a production search engine: hard negatives, hybrid serving, ANN tuning.
5. Khattab and Zaharia, 2020, *ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT* — the middle ground between bi-encoders and cross-encoders.
6. Malkov and Yashunin, 2018, *Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs* — the graph index you will be asked about in every ANN discussion.
7. Jégou et al., 2011, *Product Quantization for Nearest Neighbor Search* — compression and asymmetric distance computation, the basis of billion-scale indexes.
8. Tay et al., 2022, *Transformer Memory as a Differentiable Search Index* — the paper that launched generative retrieval.
9. Rajput et al., 2023, *Recommender Systems with Generative Retrieval* — semantic IDs via residual quantisation applied to sequential recommendation.
10. Burges, 2010, *From RankNet to LambdaRank to LambdaMART: An Overview* — the single best explanation of pairwise LTR and metric-aware gradients.
11. Joachims et al., 2017, *Unbiased Learning-to-Rank with Biased Feedback* — propensity-weighted learning from clicks and the position-bias problem.
12. McMahan et al., 2013, *Ad Click Prediction: a View from the Trenches* — FTRL, calibration, and the engineering realities of web-scale CTR.
13. Wang et al., 2021, *DCN V2: Improved Deep and Cross Network and Practical Lessons for Web-scale Learning to Rank Systems* — explicit feature crossing that actually ships.
14. Zhou et al., 2018, *Deep Interest Network for Click-Through Rate Prediction* — target attention over user behaviour sequences.
15. Ma et al., 2018, *Entire Space Multi-Task Model: An Effective Approach for Estimating Post-Click Conversion Rate* — sample selection bias in CVR and the CTR × CVR factorisation.
16. Ma et al., 2018, *Modeling Task Relationships in Multi-task Learning with Multi-gate Mixture-of-Experts* — the default multi-objective ranking architecture.
17. Kang and McAuley, 2018, *Self-Attentive Sequential Recommendation* — transformer user modelling in its simplest form.
18. Deng et al., 2013, *Improving the Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data* — CUPED; most teams leave half their statistical power on the table without it.
19. Edelman et al., 2007, *Internet Advertising and the Generalized Second-Price Auction: Selling Billions of Dollars Worth of Keywords* — why GSP is not truthful and what its equilibria look like.
20. Rafailov et al., 2023, *Direct Preference Optimization: Your Language Model is Secretly a Reward Model* — preference optimisation without RL, now the default alignment baseline.

## Principal shelf

Books and papers that shape judgement rather than technique. A Principal candidate is expected to have absorbed most of these and to disagree with parts of them.

- Sculley et al., 2015, *Hidden Technical Debt in Machine Learning Systems* — the vocabulary for every platform and consolidation argument.
- Breck et al., 2017, *The ML Test Score: A Rubric for ML Production Readiness and Technical Debt Reduction* — a checklist that doubles as a launch-gate design.
- Kohavi, Tang and Xu, 2020, *Trustworthy Online Controlled Experiments* — the experimentation culture that makes strategy falsifiable.
- Hohnhold, O'Brien and Tang, 2015, *Focusing on the Long-term: It's Good for Users and Business* — long-term holdouts and why short-term wins can be long-term losses.
- Bottou et al., 2013, *Counterfactual Reasoning and Learning Systems: The Example of Computational Advertising* — causal thinking about a production ads system.
- Dacrema et al., 2019, *Are We Really Making Much Progress? A Worrying Analysis of Recent Neural Recommendation Approaches* — the discipline of strong baselines.
- Dean and Barroso, 2013, *The Tail at Scale* — tail latency in fan-out systems; every multi-stage retrieval design should respect it.
- Hoffmann et al., 2022, *Training Compute-Optimal Large Language Models* — compute allocation as a strategic decision.
- Kleppmann, 2017, *Designing Data-Intensive Applications* — the systems foundation under every feature store and logging pipeline.
- Barroso, Hölzle and Ranganathan, 2018, *The Datacenter as a Computer* (3rd ed.) — cost and efficiency thinking at warehouse scale.
- Rumelt, 2011, *Good Strategy Bad Strategy* — diagnosis, guiding policy, coherent action.
- Larson, 2021, *Staff Engineer: Leadership Beyond the Management Track* — the archetypes and the work of Staff+.
- Reilly, 2022, *The Staff Engineer's Path* — practical influence, scope and project leadership.
- Duke, 2018, *Thinking in Bets* — separating decision quality from outcome quality.
- Ali et al., 2019, *Discrimination through Optimization: How Facebook's Ad Delivery Can Lead to Biased Outcomes* — optimisation alone can produce discriminatory delivery.

## Retrieval and representation learning

- Huang et al., 2013, *Learning Deep Structured Semantic Models for Web Search using Clickthrough Data* — DSSM, the ancestor of two-tower retrieval.
- van den Oord et al., 2018, *Representation Learning with Contrastive Predictive Coding* — InfoNCE and its mutual-information interpretation.
- Chen et al., 2020, *A Simple Framework for Contrastive Learning of Visual Representations* — temperature, batch size and augmentations in contrastive learning.
- Karpukhin et al., 2020, *Dense Passage Retrieval for Open-Domain Question Answering* — see above.
- Xiong et al., 2021, *Approximate Nearest Neighbor Negative Contrastive Learning for Dense Text Retrieval* — asynchronously refreshed hard negatives (ANCE).
- Qu et al., 2021, *RocketQA: An Optimized Training Approach to Dense Passage Retrieval for Open-Domain Question Answering* — cross-batch negatives, denoised hard negatives, distillation.
- Hofstätter et al., 2021, *Efficiently Teaching an Effective Dense Retriever with Balanced Topic Aware Sampling* — batch composition and distillation as cheap gains.
- Yang et al., 2020, *Mixed Negative Sampling for Learning Two-tower Neural Networks in Recommendations* — combining in-batch and corpus-sampled negatives.
- Izacard et al., 2022, *Unsupervised Dense Information Retrieval with Contrastive Learning* — Contriever; pretraining retrievers without labels.
- Wang et al., 2022, *Text Embeddings by Weakly-Supervised Contrastive Pre-training* — E5; large-scale weakly supervised embedding training.
- Kusupati et al., 2022, *Matryoshka Representation Learning* — one embedding usable at many dimensions; a serving-cost lever.
- Thakur et al., 2021, *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models* — dense retrievers often lose to BM25 out of domain.
- Muennighoff et al., 2023, *MTEB: Massive Text Embedding Benchmark* — the standard embedding benchmark and its limits.

## Lexical, learned sparse and late interaction

- Robertson and Zaragoza, 2009, *The Probabilistic Relevance Framework: BM25 and Beyond* — the theory behind BM25 and BM25F.
- Broder et al., 2003, *Efficient Query Evaluation using a Two-Level Retrieval Process* — WAND, the basis of fast top-k on inverted indexes.
- Ding and Suel, 2011, *Faster Top-k Document Retrieval Using Block-Max Indexes* — block-max WAND.
- Nogueira et al., 2019, *Document Expansion by Query Prediction* — doc2query; adding predicted queries to documents.
- Formal et al., 2021, *SPLADE: Sparse Lexical and Expansion Model for First Stage Ranking* — learned sparse retrieval served on inverted indexes.
- Nogueira and Cho, 2019, *Passage Re-ranking with BERT* — the cross-encoder re-ranker baseline.
- Khattab and Zaharia, 2020, *ColBERT* — see above; Santhanam et al., 2022, *ColBERTv2: Effective and Efficient Retrieval via Lightweight Late Interaction* for compression.
- Hinton et al., 2015, *Distilling the Knowledge in a Neural Network* — the distillation recipe behind every cross-encoder-to-bi-encoder transfer.

## ANN search and vector indexing

- Indyk and Motwani, 1998, *Approximate Nearest Neighbors: Towards Removing the Curse of Dimensionality* — LSH and the theoretical framing.
- Jégou et al., 2011, *Product Quantization for Nearest Neighbor Search* — see above.
- Ge et al., 2013, *Optimized Product Quantization* — learned rotations to balance subspace variance.
- Shrivastava and Li, 2014, *Asymmetric LSH (ALSH) for Sublinear Time Maximum Inner Product Search* — reducing MIPS to nearest-neighbour search.
- Malkov and Yashunin, 2018, *HNSW* — see above.
- Johnson et al., 2019, *Billion-scale Similarity Search with GPUs* — FAISS and GPU k-selection.
- Subramanya et al., 2019, *DiskANN: Fast Accurate Billion-point Nearest Neighbor Search on a Single Node* — SSD-resident graph indexes.
- Guo et al., 2020, *Accelerating Large-Scale Inference with Anisotropic Vector Quantization* — ScaNN; quantisation loss aligned with inner-product ranking.
- Aumüller et al., 2020, *ANN-Benchmarks: A Benchmarking Tool for Approximate Nearest Neighbor Algorithms* — how to compare indexes honestly (recall versus QPS curves).

## Generative retrieval

- De Cao et al., 2021, *Autoregressive Entity Retrieval* — GENRE; constrained decoding over a prefix trie of entity names.
- Tay et al., 2022, *Transformer Memory as a Differentiable Search Index* — see above.
- Wang et al., 2022, *A Neural Corpus Indexer for Document Retrieval* — hierarchical semantic IDs and query generation for training.
- Bevilacqua et al., 2022, *Autoregressive Search Engines: Generating Substrings as Document Identifiers* — SEAL; n-gram identifiers with an FM-index.
- Lee et al., 2022, *Autoregressive Image Generation using Residual Quantization* — RQ-VAE, the quantiser behind most semantic-ID schemes.
- Rajput et al., 2023, *Recommender Systems with Generative Retrieval* — see above.
- Pradeep et al., 2023, *How Does Generative Retrieval Scale to Millions of Passages?* — the sobering scaling study every GR proposal should cite.
- Zhai et al., 2024, *Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations* — HSTU; generative modelling of user actions at industrial scale.

## Learning to rank

- Joachims, 2002, *Optimizing Search Engines using Clickthrough Data* — pairwise learning from clicks (RankSVM).
- Järvelin and Kekäläinen, 2002, *Cumulated Gain-based Evaluation of IR Techniques* — the origin of (N)DCG.
- Burges et al., 2005, *Learning to Rank using Gradient Descent* — RankNet.
- Cao et al., 2007, *Learning to Rank: From Pairwise Approach to Listwise Approach* — ListNet.
- Liu, 2009, *Learning to Rank for Information Retrieval* — the survey monograph; pointwise, pairwise, listwise taxonomy.
- Burges, 2010, *From RankNet to LambdaRank to LambdaMART* — see above.
- Ke et al., 2017, *LightGBM: A Highly Efficient Gradient Boosting Decision Tree* — the LambdaMART implementation most teams actually use.
- Wang et al., 2018, *The LambdaLoss Framework for Ranking Metric Optimization* — a principled foundation for lambda-style losses.
- Joachims et al., 2017, *Unbiased Learning-to-Rank with Biased Feedback* — see above.
- Wang et al., 2018, *Position Bias Estimation for Unbiased Learning to Rank in Personal Search* — estimating propensities with EM from regular traffic.
- Qin et al., 2021, *Are Neural Rankers still Outperformed by Gradient Boosted Decision Trees?* — when neural LTR wins and what it takes.

## CTR and CVR prediction

- Rendle, 2010, *Factorization Machines* — pairwise interactions in linear time.
- McMahan et al., 2013, *Ad Click Prediction: a View from the Trenches* — see above.
- He et al., 2014, *Practical Lessons from Predicting Clicks on Ads at Facebook* — trees plus logistic regression, normalized entropy, data freshness, downsampling recalibration.
- Chapelle, 2014, *Modeling Delayed Feedback in Display Advertising* — conversions that arrive late.
- Juan et al., 2016, *Field-aware Factorization Machines for CTR Prediction* — FFM and its cost.
- Cheng et al., 2016, *Wide & Deep Learning for Recommender Systems* — memorisation plus generalisation.
- Guo et al., 2017, *DeepFM: A Factorization-Machine based Neural Network for CTR Prediction* — FM and DNN sharing embeddings.
- Wang et al., 2017, *Deep & Cross Network for Ad Click Predictions* — the first cross network; Wang et al., 2021 (DCN V2) above improves it.
- Zhou et al., 2018, *Deep Interest Network* — see above; Zhou et al., 2019, *Deep Interest Evolution Network for Click-Through Rate Prediction* adds interest evolution.
- Pi et al., 2020, *Search-based User Interest Modeling with Lifelong Sequential Behavior Data for Click-Through Rate Prediction* — SIM; retrieval inside the ranker for very long sequences.
- Naumov et al., 2019, *Deep Learning Recommendation Model for Personalization and Recommendation Systems* — DLRM and the embedding-table systems problem.
- Ma et al., 2018, *ESMM* and *MMoE* — see above.
- Tang et al., 2020, *Progressive Layered Extraction (PLE): A Novel Multi-Task Learning (MTL) Model for Personalized Recommendations* — fixing negative transfer and the seesaw effect.
- Niculescu-Mizil and Caruana, 2005, *Predicting Good Probabilities with Supervised Learning* — Platt versus isotonic calibration.
- Guo et al., 2017, *On Calibration of Modern Neural Networks* — temperature scaling and why deep nets are overconfident.

## User modelling and embeddings

- Mikolov et al., 2013, *Distributed Representations of Words and Phrases and their Compositionality* — skip-gram with negative sampling, reused everywhere as item2vec.
- Barkan and Koenigstein, 2016, *Item2Vec: Neural Item Embedding for Collaborative Filtering* — sessions as sentences.
- Hidasi et al., 2016, *Session-based Recommendations with Recurrent Neural Networks* — GRU4Rec.
- Grbovic and Cheng, 2018, *Real-time Personalization using Embeddings for Search Ranking at Airbnb* — practical listing and user-type embeddings.
- Ying et al., 2018, *Graph Convolutional Neural Networks for Web-Scale Recommender Systems* — PinSage.
- Kang and McAuley, 2018, *SASRec* — see above.
- Sun et al., 2019, *BERT4Rec: Sequential Recommendation with Bidirectional Encoder Representations from Transformer* — masked-item modelling (and its reproducibility debates).
- Chen et al., 2019, *Behavior Sequence Transformer for E-commerce Recommendation in Alibaba* — transformers inside an industrial ranker.
- Pal et al., 2020, *PinnerSage: Multi-Modal User Embedding Framework for Recommendations at Pinterest* — multiple embeddings per user.
- Pancha et al., 2022, *PinnerFormer: Sequence Modeling for User Representation at Pinterest* — batch user embeddings trained for long-horizon objectives.

## Recommender systems

- Hu et al., 2008, *Collaborative Filtering for Implicit Feedback Datasets* — confidence-weighted matrix factorisation (implicit ALS).
- Koren et al., 2009, *Matrix Factorization Techniques for Recommender Systems* — the Netflix-prize era foundation.
- Rendle et al., 2009, *BPR: Bayesian Personalized Ranking from Implicit Feedback* — pairwise implicit-feedback loss.
- Li et al., 2010, *A Contextual-Bandit Approach to Personalized News Article Recommendation* — LinUCB and offline replay evaluation.
- Chapelle and Li, 2011, *An Empirical Evaluation of Thompson Sampling* — why Thompson sampling works in practice.
- Covington et al., 2016, *YouTube DNN* — see above.
- He et al., 2017, *Neural Collaborative Filtering* — and Rendle et al., 2020, *Neural Collaborative Filtering vs. Matrix Factorization Revisited*, which shows a well-tuned dot product wins.
- Steck, 2018, *Calibrated Recommendations* — matching the distribution of a user's interests in a slate.
- Singh and Joachims, 2018, *Fairness of Exposure in Rankings* — exposure as the unit of fairness for items and creators.
- Chen et al., 2019, *Top-K Off-Policy Correction for a REINFORCE Recommender System* — off-policy RL for candidate generation.
- Zhao et al., 2019, *Recommending What Video to Watch Next: A Multitask Ranking System* — MMoE plus position-bias shallow tower in production.
- Dacrema et al., 2019 — see Principal shelf.

## Computational advertising and auctions

- Vickrey, 1961, *Counterspeculation, Auctions, and Competitive Sealed Tenders* — the second-price auction.
- Myerson, 1981, *Optimal Auction Design* — virtual values and reserve prices.
- Edelman et al., 2007, *GSP* — see above.
- Varian, 2007, *Position Auctions* — symmetric Nash equilibria of position auctions.
- Bottou et al., 2013 — see Principal shelf.
- Agarwal et al., 2014, *Budget Pacing for Targeted Online Advertisements at LinkedIn* — practical throttling-based pacing.
- Zhang et al., 2014, *Optimal Real-Time Bidding for Display Advertising* — bid functions under budget constraints.
- Roughgarden, 2016, *Twenty Lectures on Algorithmic Game Theory* — the mechanism design toolkit in compact form.
- Zhu et al., 2017, *Optimized Cost per Click in Taobao Display Advertising* — oCPC: platform-side bid adjustment toward advertiser goals.
- Balseiro and Gur, 2019, *Learning in Repeated Auctions with Budgets: Regret Minimization and Equilibrium* — dual-based pacing with guarantees.
- Ali et al., 2019 — see Principal shelf.

## Search: query understanding and relevance

- Broder, 2002, *A Taxonomy of Web Search* — navigational, informational, transactional intent.
- Manning et al., 2008, *Introduction to Information Retrieval* — the textbook.
- Croft et al., 2009, *Search Engines: Information Retrieval in Practice* — the engineering-oriented counterpart.
- Craswell et al., 2008, *An Experimental Comparison of Click Position-Bias Models* — the cascade model.
- Chapelle and Zhang, 2009, *A Dynamic Bayesian Network Click Model for Web Search Ranking* — click models that separate attractiveness from satisfaction.
- Mitra and Craswell, 2018, *An Introduction to Neural Information Retrieval* — the bridge from classic to neural IR.
- Lin et al., 2021, *Pretrained Transformers for Text Ranking: BERT and Beyond* — the comprehensive survey of transformer rankers.
- Thomas et al., 2024, *Large Language Models can Accurately Predict Searcher Preferences* — LLM relevance labelling done carefully.

## Experimentation and evaluation

- Deng et al., 2013, *CUPED* — see above.
- Kohavi et al., 2012, *Trustworthy Online Controlled Experiments: Five Puzzling Outcomes Explained* — the classic catalogue of experiment pathologies.
- Chapelle et al., 2012, *Large-Scale Validation and Analysis of Interleaved Search Evaluation* — interleaving's sensitivity advantage.
- Hohnhold et al., 2015 — see Principal shelf.
- Dudík et al., 2011, *Doubly Robust Policy Evaluation and Learning* — off-policy evaluation that tolerates model or propensity error.
- Swaminathan and Joachims, 2015, *Counterfactual Risk Minimization: Learning from Logged Bandit Feedback* — learning policies from logs.
- Gilotte et al., 2018, *Offline A/B Testing for Recommender Systems* — practical off-policy estimators for slates.
- Athey et al., 2019, *The Surrogate Index: Combining Short-Term Proxies to Estimate Long-Term Treatment Effects More Rapidly and Precisely* — the formal basis for long-term surrogate metrics.
- Fabijan et al., 2019, *Diagnosing Sample Ratio Mismatch in Online Controlled Experiments* — the first check before believing any result.

## Transformers and LLMs

- Vaswani et al., 2017, *Attention Is All You Need* — the architecture.
- Devlin et al., 2019, *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding* — the encoder that powered a generation of rankers.
- Raffel et al., 2020, *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer* — T5 and systematic ablations.
- Brown et al., 2020, *Language Models are Few-Shot Learners* — in-context learning at scale.
- Kaplan et al., 2020, *Scaling Laws for Neural Language Models* — power laws in parameters, data and compute.
- Hoffmann et al., 2022, *Chinchilla* — see Principal shelf.
- Su et al., 2021, *RoFormer: Enhanced Transformer with Rotary Position Embedding* — RoPE.
- Shazeer, 2019, *Fast Transformer Decoding: One Write-Head is All You Need* — multi-query attention.
- Ainslie et al., 2023, *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints* — grouped-query attention.
- Shazeer, 2020, *GLU Variants Improve Transformer* — SwiGLU and friends.
- Fedus et al., 2022, *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity* — mixture-of-experts at scale.
- Touvron et al., 2023, *LLaMA: Open and Efficient Foundation Language Models* — the open-weight recipe.
- Hu et al., 2022, *LoRA: Low-Rank Adaptation of Large Language Models* — parameter-efficient fine-tuning.
- Lewis et al., 2020, *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* — RAG, where retrieval meets generation.

## LLMs for search and recommendation

- Geng et al., 2022, *Recommendation as Language Processing (RLP): A Unified Pretrain, Personalized Prompt and Predict Paradigm (P5)* — recommendation tasks cast as text-to-text.
- Sun et al., 2023, *Is ChatGPT Good at Search? Investigating Large Language Models as Re-Ranking Agents* — listwise LLM re-ranking and its distillation.
- Hou et al., 2024, *Large Language Models are Zero-Shot Rankers for Recommender Systems* — what LLMs can and cannot do as recommenders without training.
- Thomas et al., 2024 — see Search.

## Alignment

- Christiano et al., 2017, *Deep Reinforcement Learning from Human Preferences* — learning a reward from comparisons.
- Schulman et al., 2016, *High-Dimensional Continuous Control Using Generalized Advantage Estimation* — GAE.
- Schulman et al., 2017, *Proximal Policy Optimization Algorithms* — PPO.
- Stiennon et al., 2020, *Learning to Summarize from Human Feedback* — RLHF on a real task, with reward over-optimisation observed.
- Ouyang et al., 2022, *Training Language Models to Follow Instructions with Human Feedback* — InstructGPT; the SFT, RM, PPO pipeline.
- Bai et al., 2022, *Constitutional AI: Harmlessness from AI Feedback* — AI feedback in place of human labels.
- Gao et al., 2023, *Scaling Laws for Reward Model Overoptimization* — Goodhart's law, measured.
- Rafailov et al., 2023, *DPO* — see above.
- Zheng et al., 2023, *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena* — LLM judges and their biases.
- Azar et al., 2024, *A General Theoretical Paradigm to Understand Learning from Human Preferences* — IPO and the over-fitting issue in DPO.
- Shao et al., 2024, *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models* — introduces GRPO.

## Efficient inference and serving

- Williams et al., 2009, *Roofline: An Insightful Visual Performance Model for Multicore Architectures* — compute-bound versus memory-bound reasoning.
- Dean and Barroso, 2013 — see Principal shelf.
- Hinton et al., 2015 — see Lexical section.
- Dao et al., 2022, *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness* — IO-aware attention kernels.
- Yu et al., 2022, *Orca: A Distributed Serving System for Transformer-Based Generative Models* — iteration-level (continuous) batching.
- Dettmers et al., 2022, *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale* — outlier features and mixed-precision quantisation.
- Frantar et al., 2023, *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers* — weight-only post-training quantisation.
- Xiao et al., 2023, *SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models* — moving activation outliers into weights.
- Pope et al., 2023, *Efficiently Scaling Transformer Inference* — partitioning and the latency/throughput frontier.
- Leviathan et al., 2023, *Fast Inference from Transformers via Speculative Decoding* — draft-and-verify decoding with exact output distribution.
- Chen et al., 2023, *Accelerating Large Language Model Decoding with Speculative Sampling* — the concurrent formulation.
- Kwon et al., 2023, *Efficient Memory Management for Large Language Model Serving with PagedAttention* — vLLM and paged KV caches.

## Systems, production ML and foundations (books)

- Bishop, 2006, *Pattern Recognition and Machine Learning* — probabilistic foundations.
- Boyd and Vandenberghe, 2004, *Convex Optimization* — duality, which underlies pacing and constrained ranking.
- Cover and Thomas, 2006, *Elements of Information Theory* — entropy, KL and mutual information properly.
- Goodfellow et al., 2016, *Deep Learning* — the standard deep learning reference.
- Murphy, 2022, *Probabilistic Machine Learning: An Introduction* — a modern, rigorous reference.
- Lattimore and Szepesvári, 2020, *Bandit Algorithms* — the definitive bandit text.
- Kleppmann, 2017, *Designing Data-Intensive Applications* — see Principal shelf.
- Beyer et al., 2016, *Site Reliability Engineering* — SLOs, incident response and postmortems.
- Huyen, 2022, *Designing Machine Learning Systems* — a practical end-to-end view of production ML.
- Kohavi et al., 2020 — see Principal shelf.
- Sculley et al., 2015 and Breck et al., 2017 — see Principal shelf.

For how these map to interview topics, see the chapters listed in the [Contents](../README.md); the formulas referenced throughout are collected in the [formula sheet](./b_formula_sheet.md), and implementations of many of the core ideas are in the [coding exercises](./c_coding_exercises.md).
