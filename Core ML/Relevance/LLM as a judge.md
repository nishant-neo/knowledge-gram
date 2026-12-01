## 1. Judge model choice

Ranked by expected label quality on a nuanced e-comm relevance rubric:

|Option|Cost / 1M pairs*|When to pick|
|---|---|---|
|**Claude Opus 4** or **GPT-4o**|$2–5k|Default. Best rubric-following, strongest at edge cases.|
|**Gemini 2.5 Pro**|$1–2k|Similar quality, cheaper, huge context (whole guideline + many examples in prompt).|
|**DeepSeek-V3 / Qwen3-72B** (self-hosted)|~$500 (GPU rental)|Cost-sensitive at scale. Slightly weaker on nuance; use for high-volume coverage-fill, not for gold-set replacement.|
|**Multi-judge ensemble** (2 of the above, take consensus)|2×|High-value slices only (e.g. the eval set relabel, or edge-of-rubric cases). Best label quality possible.|

*rough — assumes ~500 input tokens (guideline+pair) + short output, using batch APIs.

## 2. Prompt design (biggest quality lever)

**Use in this order** — each is a cheap incremental improvement:

1. **Rubric-first, not free-form**. Include the full CORAL level definitions verbatim from your guideline. Force the model to output exactly one of your levels.
2. **Anchor with 5–10 examples per level** from your existing gold set. Cover the tricky boundaries (e.g. Level 2 vs Level 3). This is where most of the accuracy gain comes from.
3. **Chain-of-thought before score**. Force `"reasoning": "..."` before `"score": N` in JSON output. Adds ~50% tokens but +5–10 pt agreement with humans. Discard reasoning after use.
4. **Structured input**. Give the model `query`, then a bulleted item card (title / brand / type / description / category), not a flat blob. LLMs follow structure.
5. **Prompt caching for the guideline**. Anthropic + OpenAI both cache the static prompt prefix — the guideline + few-shot examples are ~5k tokens each call, cached at ~10% of normal price. Cuts cost 60–80%.
6. **Self-consistency on borderline cases only**. Sample 3× with `temperature=0.3`, majority-vote. Do this only for pairs where the teacher's confidence is < some threshold — cheap uplift on the hard cases.

Skip: complex agentic prompts, tool-use, multi-turn. Single-shot classification is what you want.

## 3. Which pairs to send (sampling strategy)

Do NOT just send random unlabeled pairs. Highest-value pools, in order:

1. **Relabel your existing training set** (Step 1a — the agreement filter). This is the highest ROI use because it directly cleans noise you're currently training on. Send every training pair through the judge once. Any (human, LLM) disagreement of ≥2 levels → drop or flag for human review.
2. **High-teacher-uncertainty pairs** on unlabeled data. Score your unlabeled pool with the current DeBERTa; the pairs near the decision boundary (or with high across-seed variance) are the ones the model would learn most from. Active learning.
3. **Coverage-gap pairs** stratified by (query freq bucket × product type). Ensure long-tail queries and rare product types are represented — this is where the current teacher likely underperforms most.
4. **Hard negatives from retrieval**. Pairs the current biencoder retrieves at rank 1–10 but that the teacher scores low → these are the pairs the biencoder needs to learn.

Rough split: 50% (1), 20% (2), 20% (3), 10% (4).

## 4. Calibration workflow (do this BEFORE scaling)

Don't launch a 500k-pair job on a prompt you haven't validated:

1. Take **500 pairs with known human labels** (from your gold set).
2. Run the judge on them. Compute Cohen's κ and per-level confusion matrix vs humans.
3. Iterate the prompt (add examples, refine rubric wording) until **κ ≥ 0.75** and no systematic bias per level.
4. Repeat on a **fresh 500** to check you didn't overfit the prompt to the calibration set.
5. Only then launch the big batch.

Budget ~$50 and 2 days on this. Skipping it is how people end up with 100k of subtly-biased labels that make the teacher worse.

## 5. Cost-cutting cascade (optional, useful at scale)

If budget matters at 1M+ pairs:

- **Tier 1**: cheap judge (Gemini Flash / GPT-4o-mini / DeepSeek) labels everything.
- **Tier 2**: expensive judge (Opus / GPT-4o) re-labels only where tier-1 disagreed with the current teacher or where tier-1's own confidence was low.
- **Tier 3**: 2-judge ensemble on tier-2 disagreements.

Typical result: ~3–5% of pairs go through tier 3, cost is 10–20% of "expensive-judge everywhere" for ~95% of the quality.

---

**If I had to name the single most impactful sub-step**: do **step 1a (relabel existing training set with Opus/GPT-4o, prompt-cached guideline + few-shot, drop ≥2-level disagreements)** first. It's ~$1–3k of API spend, ~1 week wall-clock, and the calibration you build here transfers to every subsequent use. Everything else builds on the validated prompt from this step.

-