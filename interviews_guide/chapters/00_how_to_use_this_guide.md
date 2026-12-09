---
title: "00 - How to Use This Guide"
tags: [interviews, method, levelling, rubric]
---

# 00. How to use this guide

[Contents](../README.md) | [Next: Probability, statistics and experimentation](./01_probability_statistics_and_experimentation.md)

> *You are not testing what they know. You are testing how they behave at the edge of what they know.*

## Why this matters at Staff and Principal level

Most interview loops for senior ML roles fail in one of two ways. Either they ask trivia that any well-read Senior engineer can answer, and so they cannot tell Staff from Senior; or they ask a vague "design a recommender" prompt, let the candidate talk for forty minutes, and then level on charisma. Both produce false positives at exactly the levels where a bad hire is most expensive.

A Staff or Principal engineer on a relevance team is paid for **judgement under ambiguity**: picking which of ten plausible projects matters, knowing which metric will lie to you, recognising when a model gain is really a logging bug, and persuading three other teams to change their systems. You cannot observe judgement with a question that has one correct answer. You observe it by starting at a concrete, checkable mechanism and then pushing the candidate toward the place where mechanisms run out and trade-offs begin.

That is the design principle of every chapter in this book: **anchor, escalate, and listen for the transition.** The anchor question confirms the candidate owns the mechanism. The follow-ups move toward production, scale and organisational consequences. The level is determined by where the candidate stops being precise.

## Level calibration

This guide uses three bands. Map them to your company's ladder (for example L5/L6/L7, E5/E6/E7, or IC4/IC5/IC6).

| Dimension | Senior | Staff | Principal |
| --- | --- | --- | --- |
| Mechanism | Explains how a method works and implements it correctly | Explains why it works, when it breaks, and derives the key quantity | Explains the family of methods, the assumptions they share, and what replaces them |
| Trade-offs | Names two options and picks one | Quantifies the trade-off with back-of-envelope numbers and states what would change the decision | Frames the decision in terms of business value, risk, reversibility and team capacity |
| Scope | A model or a component | A system spanning several teams (retrieval plus ranking plus serving) | A platform or product line over multiple years |
| Production judgement | Knows the standard failure modes | Has debugged the non-obvious ones and built guardrails | Designs the organisation and processes that prevent classes of failure |
| Influence | Delivers own work | Sets technical direction for a group; raises others | Changes direction across an org; is sought for decisions they do not own |
| Ambiguity | Needs a defined problem | Defines the problem from a goal | Chooses which goals are worth having |

Two practical tests separate the bands faster than any rubric:

1. **The "why not" test.** Ask the candidate why the obvious alternative is worse. Senior candidates defend their choice; Staff candidates steelman the alternative and give the condition under which it wins; Principal candidates tell you which organisational or data constraint actually decided it.
2. **The "six months later" test.** Ask what breaks six months after launch. Senior candidates mention drift. Staff candidates name the specific feedback loop, versioning or cost problem. Principal candidates describe how they would know before it broke, and who owns it.

## Primer: what you must own

### The anatomy of a levelled question

Every question in this guide follows the same structure:

```text
#### QNN.k — Title
Level · Type · Time
Ask:         what you read aloud
Listen for:  the 3-5 signals that matter
Model answer (collapsed)
Follow-ups:  escalating probes
Red flags:   lines that should end this thread
```

The **Ask** is written to be read verbatim, which keeps the experience consistent across candidates. The **Listen for** list is the scoring key: if you hear these signals, the candidate meets the bar for the question's level, regardless of whether the wording matches the model answer. The **Follow-ups** are ordered: stop escalating at the first follow-up the candidate cannot handle precisely, and note the level of that follow-up. That stopping point is your strongest levelling evidence.

### The escalation ladder

A good technical conversation climbs the same ladder regardless of topic:

```mermaid
flowchart TD
    A[Definition - what is it] --> B[Mechanism - how does it work]
    B --> C[Derivation - why does it work, with numbers]
    C --> D[Failure - when does it break in production]
    D --> E[Trade-off - what would you choose instead and when]
    E --> F[Strategy - should we invest in this at all]
```

Senior candidates should comfortably reach rung C and handle D for systems they have shipped. Staff candidates should reach E with quantified reasoning. Principal candidates should reach F and reframe the problem when it is the wrong problem.

### Running a 60-minute technical deep dive

| Minutes | Phase | What you do |
| --- | --- | --- |
| 0-5 | Context | Ask about the most relevant system they have built; choose your anchor question from it if possible |
| 5-20 | Anchor | One Foundations or Depth question; confirm mechanism and maths |
| 20-40 | Escalate | One Staff question, driven by follow-ups to the point of imprecision |
| 40-55 | Stretch | One Principal question or the chapter's case study, framed as an open decision |
| 55-60 | Candidate questions | Leave real time; their questions are signal too |

Interrupt early and kindly when a candidate is answering a question you did not ask. Time spent on rehearsed material is time not spent finding their edge.

### Writing evidence, not impressions

Write down what the candidate *said*, not what you concluded. "Derived the logQ correction, explained it removes popularity bias in in-batch softmax, did not know how to estimate $Q$ in a streaming setting" is evidence. "Strong on retrieval" is an impression. Debriefs built on evidence converge; debriefs built on impressions are won by the most confident interviewer.

### How candidates should use the book

1. **Read the primer actively.** Close the page and re-derive every displayed equation. If you cannot derive BM25 saturation, InfoNCE, the FM identity or the DPO loss from their objectives, you do not yet own them.
2. **Answer aloud before expanding.** Speak your answer to the *Ask* for the stated time, then open the model answer and compare against *Listen for*, not against wording.
3. **Rehearse the follow-ups.** Most candidates prepare first answers. Staff and Principal loops are decided in the third follow-up.
4. **Bring numbers.** Memorise a small set of anchors: memory of a billion 128-dimensional float32 vectors (≈512 GB), KV-cache bytes per token for a GQA model, typical CTR ranges, p99 budgets for a ranking stack. Back-of-envelope fluency is the single clearest Staff signal.
5. **Prepare three stories in depth** for [chapter 24](./24_staff_and_principal_leadership.md): a technical bet you made, a disagreement you lost or won, and a failure you owned. Know the counterfactuals.

### What this guide deliberately does not do

It does not provide leetcode-style algorithm puzzles; [Appendix C](../appendices/c_coding_exercises.md) contains ML coding instead, because that is what the job requires. It does not claim that any model answer is the only correct one. And it does not replace the interviewer's responsibility to adapt: if a candidate's experience is in ads auctions rather than generative retrieval, find their edge there.

## Question bank

These questions calibrate the *interviewer* and help candidates understand the process. Use them in interviewer training sessions.

### Foundations

#### Q00.1 — Choosing an anchor
`Level: Foundations` · `Type: Strategy` · `Time: ~5 min`

**Ask:** A candidate's résumé lists "built a two-tower retrieval model with hard negative mining." Which question from this guide do you anchor on, and why?

**Listen for:**

- Anchoring on the candidate's own system to avoid rewarding rehearsal of unfamiliar material.
- Choosing a mechanism question that has a checkable answer (for example, how negatives were mined and what false negatives did).
- A plan to escalate toward a less familiar area.

<details markdown="1">
<summary>Model answer</summary>

Start with a Depth question from [chapter 06](./06_bi_encoders_and_contrastive_learning.md) about their specific negative-sampling choice: how hard negatives were mined, how often the index was refreshed, and how false negatives were handled. This is checkable (the mechanics are well understood) and personal (they claim to have built it). Then escalate to the logQ correction or temperature questions to test whether they understand *why* their training objective behaves as it does, and finally to a Principal question about whether the team should move to generative retrieval. The goal is to begin where the candidate should be strongest; if they are imprecise there, that is decisive evidence.

</details>

**Follow-ups:**

- What do you do if the candidate claims the work but cannot describe the negative sampler? *Probe for their actual role; ask what they owned.*
- How do you avoid over-indexing on a single area? *Plan one question outside their stated expertise.*

**Red flags:**

- Choosing a question the interviewer cannot evaluate.

#### Q00.2 — Model answer mismatch
`Level: Foundations` · `Type: Concept` · `Time: ~5 min`

**Ask:** The candidate gives an answer that differs from the model answer but is internally consistent. How do you score it?

**Listen for:**

- Scoring against *Listen for* signals, not wording.
- Verifying the alternative with a follow-up rather than assuming it is wrong.
- Recording the reasoning as evidence.

<details markdown="1">
<summary>Model answer</summary>

Treat the model answer as one excellent answer, not the key. Check whether the candidate's reasoning hits the *Listen for* signals. Probe the alternative with a concrete follow-up ("what happens to your approach when the catalogue grows tenfold?"). If it survives, it meets the bar; if it reveals a gap, record the specific gap. Many of the strongest Principal candidates will give answers that reframe the question, which is exactly the signal the level demands.

</details>

**Follow-ups:**

- What if you are not sure whether the alternative is correct? *Say so in the debrief and record verbatim; do not penalise uncertainty that is yours.*

**Red flags:**

- Penalising non-standard terminology for a correct idea.

### Depth

#### Q00.3 — Finding the edge
`Level: Senior` · `Type: Strategy` · `Time: ~5 min`

**Ask:** Thirty minutes in, the candidate has answered everything fluently. What do you do with the remaining time?

**Listen for:**

- Recognising that fluency without an edge yields no levelling signal.
- Escalating to Principal questions or an unfamiliar adjacent domain.
- Introducing a constraint that breaks their design.

<details markdown="1">
<summary>Model answer</summary>

Fluency is not a level. Escalate until precision drops: move from mechanism to failure modes, then to a strategic decision such as whether to replace the system they described. Alternatively, inject a constraint: halve the latency budget, remove a feature for privacy reasons, or introduce a ten-times traffic spike. If they remain precise through Principal questions, that is strong evidence; if not, you have found the level.

</details>

**Follow-ups:**

- How do you keep this from feeling adversarial? *Signal explicitly that the conversation is meant to reach hard territory.*

**Red flags:**

- Ending early because "they clearly know it."

#### Q00.4 — Detecting rehearsal
`Level: Senior` · `Type: Debugging` · `Time: ~5 min`

**Ask:** How do you distinguish a rehearsed answer from genuine understanding?

**Listen for:**

- Perturbing one assumption and asking for the consequence.
- Asking for a derivation step or a number rather than a description.
- Asking about a failure they personally debugged.

<details markdown="1">
<summary>Model answer</summary>

Rehearsed answers are robust to repetition and fragile to perturbation. Change one assumption: "what if the negatives are sampled uniformly instead of in-batch?", "what if labels arrive seven days late?", "what if the item catalogue churns 30% daily?". Ask for an intermediate quantity: the memory footprint, the gradient, the expected number of accepted tokens. Ask for the most surprising bug they found in that system. People who built things have specific, slightly odd stories; people who read about things have clean summaries.

</details>

**Follow-ups:**

- Is rehearsal bad? *No; preparation is good. The goal is to find what lies beyond it.*

**Red flags:**

- Treating polish as evidence of depth.

### Staff

#### Q00.5 — Separating Staff from Senior
`Level: Staff` · `Type: Strategy` · `Time: ~10 min`

**Ask:** Two candidates both correctly explain DCN-v2 cross layers. What single follow-up most reliably separates a Staff candidate from a Senior one?

**Listen for:**

- A follow-up that forces a trade-off with numbers (cost, latency, gain) or a production consequence.
- Awareness that both levels can know the mechanism.

<details markdown="1">
<summary>Model answer</summary>

Ask a decision question with constraints: "Your ranking model's serving cost must drop 40% with less than 0.1% normalised-entropy regression. Where do you cut, and how do you know?" A Senior candidate tends to propose generic compression. A Staff candidate decomposes cost (embedding lookups versus dense compute versus feature fetching), proposes measurements, ranks options by expected cost per unit of quality, and states which experiment would falsify their plan. The mechanism is the same; the reasoning about consequences is not.

</details>

**Follow-ups:**

- And to separate Staff from Principal? *Ask whether the team should own this ranking model at all, or consolidate with another surface.*

**Red flags:**

- Follow-ups that only test more trivia.

#### Q00.6 — Calibrating across interviewers
`Level: Staff` · `Type: Strategy` · `Time: ~10 min`

**Ask:** Your loop's interviewers consistently disagree by a full level. How do you fix the process?

**Listen for:**

- Shared question sets per level, with read model answers.
- Evidence-based write-ups submitted before discussion.
- Shadowing and reverse-shadowing; periodic calibration on recorded or written mocks.

<details markdown="1">
<summary>Model answer</summary>

Disagreement of a full level usually means interviewers are measuring different things. Standardise the anchor questions per loop slot, require interviewers to read the model answers and rubrics in [Appendix A](../appendices/a_interview_loops_and_rubrics.md), and require written evidence before the debrief so that the first speaker cannot anchor everyone. Run a quarterly calibration where interviewers independently score the same written mock and discuss differences. Track each interviewer's hire/no-hire rate and level distribution to find systematic outliers.

</details>

**Follow-ups:**

- How do you handle a strong interviewer who is a consistent outlier? *Pair them in shadow sessions; review their evidence quality, not their conclusions.*

**Red flags:**

- "We just need better interviewers."

### Principal

#### Q00.7 — Designing the loop
`Level: Principal` · `Type: Strategy` · `Time: ~15 min`

**Ask:** You are asked to design the interview loop for a Principal engineer who will own retrieval and ranking strategy across search, recommendations and ads. What does the loop look like, and what would make you reject a candidate who passes every technical round?

**Listen for:**

- Coverage of depth in one area, breadth across the others, system design, and leadership.
- A strategy round with a real, ambiguous decision from the team's roadmap.
- A clear reject criterion beyond technical skill: inability to make or explain bets, or influence without authority.

<details markdown="1">
<summary>Model answer</summary>

Use five rounds: (1) a depth round in the candidate's strongest area, escalated to Principal questions; (2) a breadth round across the other two surfaces, using rapid-fire and one Staff question per area; (3) a system design round from [chapter 23](./23_ml_system_design_cases.md), framed as a migration rather than a green-field build; (4) a technical strategy round where the candidate is given a real, anonymised roadmap decision (for example, consolidating three retrieval stacks or investing in generative retrieval) and must produce a recommendation with risks and success criteria; (5) a leadership round from [chapter 24](./24_staff_and_principal_leadership.md). Reject a technically excellent candidate who cannot articulate why their past bets were right or wrong, who frames every problem as a modelling problem, or who describes influence purely through authority. A Principal's output is mostly other people's better decisions.

</details>

**Follow-ups:**

- How do you assess influence without authority in 45 minutes? *Ask for a decision they changed in a team they did not lead; probe the mechanism of persuasion.*
- What if the strategy round reveals strong opinions that conflict with your own roadmap? *That is often the signal you want; assess the reasoning, not the agreement.*

**Red flags:**

- Loops that are only harder versions of the Staff loop.

## Case study / design exercise

**Prompt (interviewer training, 30 minutes).** You have a Staff candidate with ads ranking experience interviewing for a retrieval-heavy team. Using this guide, design their 60-minute deep-dive round.

| Area | Meets bar (Staff) | Exceeds bar (Principal) |
| --- | --- | --- |
| Anchor | Picks a CTR or calibration question from chapter 11 or 15 matching their experience | Uses their experience to bridge into retrieval, such as calibrated retrieval scores or ad retrieval |
| Escalation | Plans follow-ups that reach failure modes | Plans a constraint injection that tests transfer to retrieval |
| Stretch | Includes one retrieval Staff question | Includes a strategy question about unifying ads and organic retrieval |
| Evidence | Names concrete signals per phase | Defines what evidence would change the level up or down |

<details markdown="1">
<summary>Reference solution sketch</summary>

1. **Anchor (15 min):** "Why does calibration matter more for ads than for organic ranking?" from [chapter 15](./15_computational_advertising.md), then negative-downsampling recalibration from [chapter 11](./11_ctr_prediction.md).
2. **Bridge (15 min):** ad retrieval with embeddings: how would they train an ad-retrieval two-tower model when the objective is expected revenue, not relevance? This forces in-batch negatives, logQ correction and the mismatch with eCPM ranking.
3. **Stretch (15 min):** Staff question on hard-negative mining from [chapter 06](./06_bi_encoders_and_contrastive_learning.md), then the Principal question on consolidating ads and organic retrieval stacks.
4. **Evidence plan:** meeting the bar means a correct mechanism in both domains and quantified trade-offs. Exceeding it means recognising that ad retrieval must preserve auction-relevant candidates (high bid, low relevance) and proposing an evaluation that measures auction outcomes, not recall alone.

</details>

## Rapid-fire round

1. What is the single best levelling signal in a technical round?
2. How many questions should a 60-minute deep dive cover?
3. Should interviewers share their conclusions before writing feedback?
4. What does "Listen for" represent?
5. What should you do when a candidate asks for a hint?
6. What is the most common failure of system-design interviews?

<details markdown="1">
<summary>Answers</summary>

1. The follow-up rung at which the candidate stops being precise.
2. Typically three to four, deeply; breadth belongs in a dedicated round.
3. No. Written evidence first, discussion second.
4. The scoring key: the signals that meet the bar for the question's level.
5. Give it, and record that you did and what they did with it. Using a hint well is itself signal.
6. Letting the candidate monologue a rehearsed architecture without probing a single component in depth.

</details>

## Preparation notes for candidates

The interviewer is trying to find your edge, not to watch you perform. Make that easy: answer the question asked, state assumptions, put numbers on things, and say "I don't know, but here is how I would find out" when that is true. Saying "here is where my confidence drops" is a Staff behaviour. Bluffing through it is the fastest way to be down-levelled.

## Further reading

- Laszlo Bock, 2015, *Work Rules!* — the evidence behind structured interviews and consistent rubrics.
- Will Larson, 2021, *Staff Engineer: Leadership Beyond the Management Track* — archetypes and expectations for Staff+ roles.
- Tanya Reilly, 2022, *The Staff Engineer's Path* — the scope, influence and execution expectations behind the Staff and Principal bands used in this guide.
- Daniel Kahneman, 2011, *Thinking, Fast and Slow* — anchoring and halo effects in evaluative judgement, which is why evidence is written before debriefs.
