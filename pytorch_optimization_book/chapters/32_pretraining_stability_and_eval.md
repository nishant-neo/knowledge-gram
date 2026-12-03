---
title: "32 - Diagnose Instability and Evaluate Progress"
tags: [llm, pretraining, evaluation]
---

# 32 - Diagnose Instability and Evaluate Progress

[Contents](../README.md) | [Previous](./31_multinode_training_and_recovery.md) | [Next](./33_pretraining_capstone.md)

The cluster pilot is delivering tokens, but is the model getting better? A faster loss curve is not evidence if the evaluation set changed, and a scary spike is not a diagnosis. First build a fair scorecard, then replay an anomalous update, then decide when the evidence is strong enough to proceed. Set the rules before an expensive run. This chapter evaluates a **base** model on next-token prediction and selected tasks; instruction-following behavior needs separate evaluations.

## Measure comparable validation loss

Use the evaluation split fixed in [chapter 29](./29_pretraining_data.md). Run inference with the model in eval mode and identical tokenizer, context, position, and mask policies across comparisons. Each target contributes a negative log-probability: a better prediction puts more probability on the observed token and earns a smaller penalty. The natural logarithm gives loss units called **nats**. For mean loss $L$ per scored token, **perplexity** is $\exp(L)$; a uniform predictor over four possible tokens scores perplexity 4.

**Predict:** One scored target has loss $\ln 4$; three other targets have loss 0. What is perplexity for all four? **Check:** Sum the losses and divide by four, then exponentiate: $\exp((\ln 4)/4)\approx1.41$. Averaging the two batch perplexities (4 and 1) gives the wrong answer. Aggregate loss sums and valid target counts over disjoint evaluation samples, counting each example once even under tensor or pipeline parallelism. A zero-token evaluation set is an error, not zero loss.

Track held-out loss by source/domain and language as well as the aggregate. A **slice** is one of these subsets. If prose makes up most of the data, an improvement there can outweigh a regression on code. Report the sample size, mixture, token coverage, and any source missing from evaluation. Use a fixed validation budget at a declared token cadence (for example, every million scored training tokens); evaluate checkpoints on the same slices before attributing changes to architecture or compute.

For downstream tasks, freeze the task revision, prompts, scoring rules, sampling settings, and decoding budgets. A base-model likelihood test and a prompted generation test measure different things. Report contamination checks and uncertainty (for example, bootstrap intervals over independent examples or groups where appropriate). Use development results to choose checkpoints and keep final evaluations held out; adding a new task after seeing results is an exploratory comparison.

## Localize a loss spike before changing the recipe

Think of a spike as a fork: did the input get harder, did the optimizer make a larger move, or did the computation itself break? Record global token-mean training loss, learning rate, gradient norm before clipping (how large the gradients were before applying a cap), clipping frequency, skipped steps, scored and input tokens, and data bucket at the update level or in retained diagnostic windows. Capture rank-local anomalies and enough sample IDs to replay the failing update without exposing sensitive training text in logs.

| Observation | Check first |
| --- | --- |
| Training loss jumps on a mixture transition, validation stays stable | Compare realized source weights, sequence lengths, masking, and by-domain loss; replay the batch at the same weights |
| Gradient norm spikes after an LR change | Verify units, schedule boundary, accumulation and clipping order, and restored optimizer moments |
| Non-finite gradients or logits | Identify the first non-finite tensor/rank, inspect valid targets and masks, then replay with safer precision and selected numeric checks; confirm FP16 scale/unscale behavior |
| Training loss improves but held-out loss stalls | Recheck duplication and leakage, overexposure to small sources, domain weights, and the relation between the train and validation sets |
| Loss jump immediately after restore | Compare next logical batch, effective global batch, parameter and optimizer state, scheduler, and RNG before blaming nondeterminism |

Use a known-good checkpoint and the same logical examples for replay. Compare loss and gradient norms against a short uninterrupted run. If a repair changes the data or optimizer, record a new experiment revision; rolling forward under the old label makes curves impossible to interpret. Skipping visibly hard batches is not a general stability technique; quarantine confirmed malformed data and account for the change.

For example, the first update after a restart spikes. Before lowering the learning rate, compare the expected next batch IDs with the IDs actually scored. If they differ, fix the restore path and replay. If they match, compare the recorded schedule, optimizer state, and gradient norm next. Changing LR first could hide the symptom without restoring the original experiment.

## Define go, pause, and stop criteria

Set thresholds using a healthy pilot, not a universal gradient-norm or loss constant. For example:

- **Go:** Token accounting and coverage agree with the manifest, checkpoint restore passes, and held-out comparisons fall within the predeclared baseline tolerance at matched token counts.
- **Pause:** Non-finite state, repeated unexplained skipped updates, scheduler or stream discontinuity, or a persistent loss change outside expected variation. Preserve enough evidence to reproduce before scaling further.
- **Roll back:** Identify a known-good checkpoint and the window to replay, record the cause and any changed recipe, and verify recovery on a short run first.
- **Stop:** A preregistered quality target has been met, a domain or governance requirement cannot be satisfied, or the remaining allocation cannot plausibly meet the goal.

**Exercise:** Validation loss falls but the code slice regresses while its sample count drops by half. Should you conclude the model forgot code? **Answer:** First establish comparable coverage and evaluation policy. Compare the same locked examples with sufficient sample size before attributing the change to the model.

## Further reading

- [The Language Model Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness)
- [OLMo: Accelerating the Science of Language Models](https://arxiv.org/abs/2402.00838), an example of reporting training, data, and evaluation together.
