---
title: "28 - Pretrain a Decoder-Only Transformer"
tags: [pytorch, llm, pretraining]
---

# 28 - Pretrain a Decoder-Only Transformer

[Contents](../README.md) | [Previous](./27_capstones_and_mastery.md) | [Next](./29_pretraining_data.md)

Our first classifier predicted one label per row. A language model does something familiar, but at every position: given the text up to here, predict which piece comes next. A **token** is one piece of text represented by an integer ID. There is one class score per possible next token, just as the first classifier had one score per class.

We'll train a **base model**, meaning a model that learns this prediction task before any instruction tuning. A **decoder-only Transformer** is the model we'll use: it can look at earlier tokens and the current one, but not later ones. That restriction is called **causal** attention. Otherwise the model could read the answer from the next position rather than learn to predict it.

Read this chapter in three steps: first line up inputs and targets, then follow one batch through the model, then run and restart the CPU example. There is no need to write an attention kernel or set up multiple GPUs yet. Later chapters will replace the synthetic data and scale the workload without losing this reference.

## The prediction contract

Use `BOS` for the beginning of a sequence and `EOS` for its end. For `[BOS, red, blue, EOS]`, line up the input and the answer one position later:

| What the model can see | Target to predict |
| --- | --- |
| `BOS` | `red` |
| `BOS red` | `blue` |
| `BOS red blue` | `EOS` |

We can train all three predictions in one forward pass. We feed `[BOS, red, blue]`, use a causal mask to limit what each position sees, and compare the scores to `[red, blue, EOS]`. Like the classifier, we use cross-entropy, averaging over the targets we want to score. Padding and excluded document transitions don't count in that average. The rule about **what the model can see** and the rule about **what it is graded on** are separate. If a framework shifts the labels internally, don't shift them again.

**Predict:** In the input, replace `blue` with `green`. Which score vectors must stay the same? **Check:** The vectors at `BOS` and `red` must stay the same: neither can see the third input. The *loss* at `red` can still change if you also change its target from `blue` to `green`. Masking visibility is not the same as masking the loss.

For one batch, start with a table of token IDs of shape `(batch, positions)`. An **embedding** looks up one learned vector per ID. The Transformer blocks mix information from allowed positions and update those vectors. Finally a linear layer, the **vocabulary head**, turns each vector into raw class scores, or **logits**, of shape `(batch, positions, vocabulary_size)`. With two rows of three positions and a five-token vocabulary you get a `2 × 3 × 5` tensor: six separate predictions, each scored against one target ID.

Inside a block, attention gives each position a **query** to look with, a **key** for other positions to match against, and a **value** to pass along if it gets attention. A **head** is one set of these channels; multiple heads can attend differently. After attention mixes information across positions, a **feed-forward** sublayer transforms each position on its own. Both sublayers add their result to the block's running vector instead of replacing it; that shortcut is the **residual path**.

| Component | What it does | What to check |
| --- | --- | --- |
| Token embedding and vocabulary head | Convert IDs to vectors and residual vectors to vocabulary logits | Vocabulary IDs match the tokenizer; cross-entropy consumes logits, not softmax probabilities |
| Pre-normalized residual blocks | Apply attention and the feed-forward sublayer to normalized inputs before adding their outputs | The residual path preserves shape; RMSNorm scales by the root mean square without subtracting the mean |
| Causal attention with RoPE | Rotary positional embeddings (RoPE) rotate pairs of query and key channels by position before computing attention; values are not rotated | Changing a suffix does not change prefix logits; document-relative positions follow the data contract |
| SwiGLU | Multiply one projection by a learned gate (a separate projection passed through the SiLU activation), then project back | Compare parameter budgets by counting all three matrices, even when two projections share one layer in code |

The reference uses ordinary multi-head attention. Grouped-query attention shares keys and values across multiple query heads; that changes projection sizes and attention layout, so treat it as a new model configuration, not a transparent optimization. Use [chapter 22](./22_triton_fused_attention.md) to understand the fused attention backend after the reference passes its checks.

## Standalone reference: train and restart a tiny decoder

Save this block as `tiny_pretrain.py`. It requires PyTorch with scaled dot-product attention (SDPA) and `nn.RMSNorm` (tested with 2.6.0 on CPU). Its synthetic sequences follow a cyclic counting rule. Train and validation batches use distinct seeds but share the same rule; falling validation loss is a wiring check, not a language-model quality result. The sample uses a fixed FP32 recipe, no dropout, no data workers, and checkpointing only at optimizer-step boundaries.

Read the script from the data outward. `batch` builds a sequence that wraps at `VOCAB`: `14, 15, 0, 1` becomes inputs `14, 15, 0` and targets `15, 0, 1`. Follow `Decoder.forward` to `Block.forward`, where SDPA mixes the values using the rotated queries and keys. Finally, `loss_for` flattens only the batch and position axes, keeping the vocabulary axis intact so each row of logits is compared with its own answer.

```python
import argparse
import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

VOCAB, WIDTH, HEADS, CONTEXT, BATCH = 16, 64, 4, 16, 8
UPDATES, WARMUP, PEAK_LR = 60, 5, 3e-3


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn_norm = nn.RMSNorm(WIDTH, eps=1e-5)
        self.ffn_norm = nn.RMSNorm(WIDTH, eps=1e-5)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH, bias=False)
        self.attn_out = nn.Linear(WIDTH, WIDTH, bias=False)
        self.gate_up = nn.Linear(WIDTH, 4 * WIDTH, bias=False)
        self.down = nn.Linear(2 * WIDTH, WIDTH, bias=False)

    def forward(self, x, cos, sin):
        b, t, _ = x.shape
        q, k, v = self.qkv(self.attn_norm(x)).reshape(
            b, t, 3, HEADS, WIDTH // HEADS
        ).permute(2, 0, 3, 1, 4).unbind(0)

        def rotate(z):
            even, odd = z[..., ::2], z[..., 1::2]
            return torch.stack(
                (even * cos - odd * sin, even * sin + odd * cos), dim=-1
            ).flatten(-2)

        a = F.scaled_dot_product_attention(rotate(q), rotate(k), v, is_causal=True)
        x = x + self.attn_out(a.transpose(1, 2).reshape(b, t, WIDTH))
        gate, up = self.gate_up(self.ffn_norm(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(gate) * up)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, WIDTH)
        self.blocks = nn.ModuleList(Block() for _ in range(2))
        self.norm = nn.RMSNorm(WIDTH, eps=1e-5)
        self.head = nn.Linear(WIDTH, VOCAB, bias=False)
        freq = 10_000 ** (-torch.arange(0, WIDTH // HEADS, 2).float() / (WIDTH // HEADS))
        angles = torch.outer(torch.arange(CONTEXT).float(), freq)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)
        for layer in self.modules():
            if isinstance(layer, (nn.Embedding, nn.Linear)):
                nn.init.normal_(layer.weight, std=0.02)

    def forward(self, ids):
        x = self.embed(ids)
        for block in self.blocks:
            x = block(x, self.cos[: ids.size(1)], self.sin[: ids.size(1)])
        return self.head(self.norm(x))


def batch(seed, device):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    starts = torch.randint(VOCAB, (BATCH, 1), generator=generator)
    ids = ((starts + torch.arange(CONTEXT + 1)) % VOCAB).to(device)
    return ids[:, :-1], ids[:, 1:]


def loss_for(model, inputs, targets):
    return F.cross_entropy(model(inputs).flatten(0, 1), targets.flatten())


def learning_rate(update):
    if update < WARMUP:
        return PEAK_LR * (update + 1) / WARMUP
    phase = (update - WARMUP + 1) / (UPDATES - WARMUP)
    return PEAK_LR * (0.1 + 0.9 * (1 + math.cos(math.pi * phase)) / 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--stop-after", type=int, default=UPDATES)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--resume", type=Path, help="restore a trusted local checkpoint")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(7)
    device = torch.device(args.device)
    model = Decoder().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=PEAK_LR, weight_decay=0.1)
    first = 0
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        if state["device"] != args.device:
            parser.error("resume on the same device type for this experiment")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        first = state["next_update"]
    if not 0 <= first < args.stop_after <= UPDATES:
        parser.error(f"require 0 <= next update < stop-after <= {UPDATES}")

    validation_inputs, validation_targets = batch(10_000, device)
    model.eval()
    with torch.no_grad():
        changed = validation_inputs.clone()
        changed[:, CONTEXT // 2 :] = (changed[:, CONTEXT // 2 :] + 1) % VOCAB
        torch.testing.assert_close(
            model(validation_inputs)[:, : CONTEXT // 2],
            model(changed)[:, : CONTEXT // 2],
        )
        print(f"before: validation loss={loss_for(model, validation_inputs, validation_targets).item():.6f}")

    model.train()
    for update in range(first, args.stop_after):
        inputs, targets = batch(100 + update, device)
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = learning_rate(update)
        loss_for(model, inputs, targets).backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()

    model.eval()
    with torch.no_grad():
        val = loss_for(model, validation_inputs, validation_targets).item()
    print(f"after: updates={args.stop_after} tokens={args.stop_after * BATCH * CONTEXT} validation loss={val:.6f}")
    if args.save:
        tmp = args.save.with_name(args.save.name + ".tmp")
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "next_update": args.stop_after,
                "device": args.device,
            },
            tmp,
        )
        os.replace(tmp, args.save)


if __name__ == "__main__":
    main()
```

```bash
python tiny_pretrain.py --save full.pt
python tiny_pretrain.py --stop-after 30 --save halfway.pt
python tiny_pretrain.py --resume halfway.pt --save resumed.pt
```

The split run uses the same planned 60-update schedule as the uninterrupted run. Both should finish at 7,680 scored tokens, and the final losses should agree on the same CPU build; [the capstone](./33_pretraining_capstone.md#gate-1-reference-and-resume) checks state tensors as well. This example can recover from a clean exit because it saves an optimizer state and derives both the batch and learning rate (LR) from the next update. It omits production concerns such as live sampler state, stochastic layers, and durable distributed publication; see [chapter 31](./31_multinode_training_and_recovery.md) before relying on restart at scale.

Verify the final count by multiplying eight sequences by 16 scored positions and 60 updates. Now imagine restarting after 30 updates with the weights but resetting the update counter to zero. The token total could still look plausible, yet you'd repeat early batches and replay the learning-rate warmup. That is why the restart test checks progress as well as predictions.

## From a reference to a training recipe

- **Sanity first.** Freeze a tiny batch, train repeatedly on it, and expect loss to approach zero for consistent targets. Then try independent sequences. If the loss starts far below $\log V$ with roughly uniform logits, rule out target leakage or a broken loss mask before celebrating.
- **Record the recipe.** Log initialization, AdamW betas and epsilon, decay groups, clip threshold, LR and warmup in steps or tokens, model dimensions, tokenizer identity, and global **scored** tokens per update. Keep total schedule length independent of an interruption. At scale, compare initialization or residual scaling in pilots rather than transferring the toy standard deviation and LR unchanged.
- **Change one thing at a time.** Enable BF16 autocast on supported GPUs only after the FP32 baseline works. Use FP32 for sensitive reductions where needed; for FP16, unscale gradients before clipping. Log skipped updates and decide explicitly how the schedule and counters handle them. See [chapters 07](./07_precision_and_amp.md) and [23](./23_fused_optimizers.md) for numerical and optimizer details.
- **Scale correctness before throughput.** Use [chapter 29](./29_pretraining_data.md) to replace synthetic batches, then compare the same effective batch and validation set under data parallelism.

**Exercise:** If the input contains 512 tokens and 112 targets are masked, what counts toward cross-entropy and throughput? **Answer:** 400 scored tokens go into the loss denominator. Report 512 input positions and 400 scored tokens separately; the difference may still consume compute.

## Further reading

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762), [RoPE](https://arxiv.org/abs/2104.09864), [RMSNorm](https://arxiv.org/abs/1910.07467), and [GLU variants](https://arxiv.org/abs/2002.05202) for the architecture.
- [PyTorch SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) and [AdamW](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html) for the reference APIs.
