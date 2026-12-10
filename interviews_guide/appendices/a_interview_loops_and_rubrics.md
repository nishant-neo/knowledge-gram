---
title: "A - Interview Loops and Rubrics"
tags: [interviews, rubric, loops, hiring]
---

# A. Interview loops and rubrics

[Contents](../README.md) | [Previous: ML coding from scratch](../chapters/38_ml_coding_from_scratch.md) | [Next: Formula sheet](./b_formula_sheet.md)

> *A loop is an instrument. Calibrate it, or it will measure the interviewers.*

This appendix turns the question bank into a hiring process: loop templates for each role profile, a per-round scorecard, the overall levelling rubric, and a debrief protocol.

## 1. Loop templates

Each loop has five or six 60-minute rounds. Chapters in brackets are the primary question sources.

### Staff ML engineer — retrieval

| Round | Focus | Sources |
| --- | --- | --- |
| 1 | Retrieval depth: bi-encoders, negatives, ANN | [06](../chapters/06_bi_encoders_and_contrastive_learning.md), [07](../chapters/07_ann_search_and_vector_indexing.md) |
| 2 | Rerankers and generative retrieval | [08](../chapters/08_cross_encoders_late_interaction_and_distillation.md), [09](../chapters/09_generative_retrieval.md) |
| 3 | Maths and evaluation | [01](../chapters/01_probability_statistics_and_experimentation.md), [02](../chapters/02_linear_algebra_optimization_and_information_theory.md), [21](../chapters/21_evaluation_metrics_and_the_online_offline_gap.md) |
| 4 | ML coding | [38](../chapters/38_ml_coding_from_scratch.md) fundamentals, then [Appendix C](./c_coding_exercises.md) |
| 5 | System design | [23](../chapters/23_ml_system_design_cases.md) cases b, d or e |
| 6 | Leadership | [24](../chapters/24_staff_and_principal_leadership.md) |

### Staff ML engineer — ranking, CTR/CVR and ads

| Round | Focus | Sources |
| --- | --- | --- |
| 1 | CTR modelling depth | [11](../chapters/11_ctr_prediction.md) |
| 2 | CVR, multi-task, LTR | [10](../chapters/10_learning_to_rank.md), [12](../chapters/12_cvr_and_multi_task_learning.md) |
| 3 | Ads economics or experimentation | [15](../chapters/15_computational_advertising.md), [01](../chapters/01_probability_statistics_and_experimentation.md) |
| 4 | ML coding | [38](../chapters/38_ml_coding_from_scratch.md) fundamentals, then [Appendix C](./c_coding_exercises.md) |
| 5 | System design | [23](../chapters/23_ml_system_design_cases.md) cases a or c |
| 6 | Leadership | [24](../chapters/24_staff_and_principal_leadership.md) |

### Staff ML engineer — user modelling and recommendation

| Round | Focus | Sources |
| --- | --- | --- |
| 1 | User modelling depth | [13](../chapters/13_user_modeling_and_embeddings.md) |
| 2 | Recsys end to end | [14](../chapters/14_recommender_systems_end_to_end.md), [06](../chapters/06_bi_encoders_and_contrastive_learning.md) |
| 3 | Deep learning and LLMs | [03](../chapters/03_deep_learning_fundamentals.md), [17](../chapters/17_transformers_and_llm_internals.md), [19](../chapters/19_llms_for_search_and_recommendation.md), [25](../chapters/25_graph_learning_and_knowledge_graphs.md), [26](../chapters/26_reinforcement_learning_for_recommendation.md) |
| 4 | ML coding | [38](../chapters/38_ml_coding_from_scratch.md) fundamentals, then [Appendix C](./c_coding_exercises.md) |
| 5 | System design | [23](../chapters/23_ml_system_design_cases.md) cases a, f or g |
| 6 | Leadership | [24](../chapters/24_staff_and_principal_leadership.md) |

### Principal engineer — relevance platform

| Round | Focus | Sources |
| --- | --- | --- |
| 1 | Depth in strongest area, Principal questions only | Candidate's area |
| 2 | Breadth: rapid-fire plus one Staff question each from retrieval, ranking and LLMs | 06, 11, 19 |
| 3 | Production systems and evaluation | [21](../chapters/21_evaluation_metrics_and_the_online_offline_gap.md), [22](../chapters/22_production_ml_systems.md) |
| 4 | System design as a migration | [23](../chapters/23_ml_system_design_cases.md) case e, or any case reframed as "you inherit this" |
| 5 | Technical strategy round | A real, anonymised roadmap decision, or a paper-critique round from [37](../chapters/37_interview_formats.md) |
| 6 | Leadership and influence | [24](../chapters/24_staff_and_principal_leadership.md) |

Principal loops replace coding with a strategy round unless the role is hands-on. If you keep coding, use the harder exercises in Appendix C and evaluate design choices and testing, not speed.

### Optional rounds for any Staff or Principal loop

| Round | Use when | Sources |
| --- | --- | --- |
| Debugging and incident | The role owns production systems; replaces or complements system design | [37](../chapters/37_interview_formats.md) |
| Reverse design | You want to see judgement about an inherited system rather than a green-field one | [37](../chapters/37_interview_formats.md) |
| Product sense | The role sets direction with product partners | [36](../chapters/36_ml_product_sense_and_metric_trees.md) |
| Rigour and responsibility breadth | Principal candidates; one question each on causality, robustness and responsible AI | [30](../chapters/30_causal_inference_beyond_ab_tests.md), [31](../chapters/31_uncertainty_robustness_and_continual_learning.md), [33](../chapters/33_responsible_ai_fairness_and_llm_security.md) |
| Domain transfer | A strong candidate from an adjacent domain | [37](../chapters/37_interview_formats.md) |

## 2. Per-round scorecard

Score each dimension 1-4 and attach evidence. Do not average mechanically; the debrief interprets the pattern.

| Dimension | 1 — Below Senior | 2 — Senior | 3 — Staff | 4 — Principal |
| --- | --- | --- | --- | --- |
| Technical depth | Imprecise on mechanism | Correct mechanism | Derives and quantifies; knows failure modes | Knows assumptions of the whole family and their limits |
| Problem framing | Solves the stated problem poorly | Solves the stated problem | Clarifies the real objective and constraints | Reframes toward the problem worth solving |
| Trade-off reasoning | One option | Two options, qualitative | Quantified, with the condition that flips the choice | Includes reversibility, cost, org capacity, risk |
| Production judgement | Unaware of serving and data realities | Knows standard pitfalls | Has handled non-obvious failures; designs guardrails | Designs processes that prevent classes of failure |
| Communication | Hard to follow | Clear | Structured; adapts to the listener | Makes complex decisions legible to executives and engineers |

### Evidence template

```text
Round: ____  Interviewer: ____  Candidate level target: ____
Questions asked: Q__.__ (followed to rung __), Q__.__ (rung __), case ____
Evidence (verbatim where possible):
  + ...
  - ...
Highest follow-up answered precisely: ____ (level: ____)
Hints given and how used: ____
Scores: depth _ / framing _ / trade-offs _ / production _ / communication _
Recommended level: ____   Confidence: low / medium / high
```

## 3. Overall levelling rubric

| Outcome | Pattern of evidence |
| --- | --- |
| Hire at Principal | Mostly 4s in depth, framing and trade-offs, at least one round where the candidate reframed the problem convincingly, and leadership evidence of cross-org influence |
| Hire at Staff | Mostly 3s, with no 1s; precise through Staff follow-ups in at least two technical areas; leadership evidence of group-level direction |
| Down-level to Senior | Strong 2s, occasional 3s; precise on mechanisms, but trade-offs remain qualitative and scope is a component |
| No hire | Any 1 in a core technical round without strong counter-evidence elsewhere, or integrity concerns |

Down-levelling is a legitimate, often good, outcome. Make the offer at the level the evidence supports.

## 4. Debrief protocol

1. **Write first.** All feedback is submitted before anyone sees anyone else's.
2. **Read evidence, not votes.** The facilitator reads each round's evidence aloud before stating recommendations.
3. **Resolve conflicts with specifics.** When two interviewers disagree, compare the highest follow-up each candidate answered precisely. Disagreements usually dissolve into "we asked different questions."
4. **Name the risk.** For every hire decision, state the most likely way this hire could fail and whether the loop tested it.
5. **Record the calibration.** Log which questions were used and the outcomes, so that the question bank can be retired or sharpened over time.

## 5. Question hygiene

- Rotate anchor questions quarterly; a published guide means candidates may have seen them. That is acceptable: the follow-ups and constraint injections are where levels are decided.
- Retire questions that every candidate answers perfectly or none can answer; neither discriminates.
- Keep a private set of company-specific constraint injections (your latency budgets, catalogue sizes, label delays) to pair with public anchors.
- Never ask questions about protected characteristics, and avoid culture-specific references in prompts.

## 6. Interviewer readiness checklist

- [ ] I have read the model answers and follow-ups for every question I plan to ask.
- [ ] I know which rung of the escalation ladder each follow-up targets.
- [ ] I have one constraint injection ready.
- [ ] I will write evidence during the interview, not after.
- [ ] I will leave five minutes for the candidate's questions.
