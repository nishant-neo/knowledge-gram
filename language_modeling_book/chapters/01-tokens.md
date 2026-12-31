# 1. Text, tokens, and prediction

**Class material:** [Lecture 1: Overview and tokenization](https://cs336.stanford.edu/lectures/?trace=lecture_01).

**Recording checkpoints:** [Tokenization at 1:05:06](https://www.youtube.com/watch?v=JuoVZkPBiKk&t=3906s) and [compression around 1:07:25](https://www.youtube.com/watch?v=JuoVZkPBiKk&t=4045s).

## What is the model predicting?

Imagine keeping a tally of what follows the word “open.” In one corpus it might often be “the”; in another it might be a parenthesis. A language model does the same conceptual job, but it can use a longer prefix and assign nonzero probability to many possibilities. The unit it predicts is a **token**, not necessarily a word. Once a string is encoded as token IDs $x_1,\ldots,x_T$, the probability of the sequence is the product of those conditional predictions:

$$
p(x_1,\ldots,x_T)=\prod_{t=1}^T p(x_t\mid x_{<t}).
$$

A beginning-of-sequence token, if used, gives the model an explicit prefix for predicting the first real token. During training we already know the whole sequence, so we can compute all next-token predictions in parallel. The causal mask ensures a position cannot look ahead at that known answer. At generation time the answer is no longer given: sample or select a token, append it, and repeat.

### What a baseline can and cannot learn

A unigram model assigns the same distribution everywhere. A bigram model estimates a separate distribution for each previous token. In a toy corpus, suppose `open` is followed by `file` three times, `door` once, and no other token. The unsmoothed bigram gives `file` probability 0.75 and `door` 0.25 after `open`. It has no way to distinguish the prefix “the engineer will open” from “the locksmith will open.” Giving it a larger table for trigrams helps only when you have seen enough examples of each context. A neural model instead learns continuous features that can be shared across contexts, including ones never observed verbatim.

The training objective doesn't specify whether to memorize or generalize. It just rewards assigning probability to observed tokens. This is why a held-out split matters from the first experiment. If the train split and validation split contain copies of the same documents, even a weak memorizer can look competent.

## Why start with bytes?

A word vocabulary either grows indefinitely or needs an unknown token. A vocabulary of Unicode characters handles more text but still needs a policy for unseen characters. A byte tokenizer starts from the 256 possible byte values. Every valid UTF-8 string can be converted to those bytes, although it might take multiple bytes for a single visible character. Decoding must join byte pieces **before** interpreting them as UTF-8; a single token might not be a valid UTF-8 string on its own.

Byte-pair encoding (BPE) reduces sequence length by learning frequently used joins:

1. Split the training text into pieces according to a pre-tokenization rule; do not merge across a piece boundary.
2. Represent each piece as bytes. Count adjacent symbol pairs, weighting each piece by its frequency.
3. Join the most frequent pair consistently, add the new symbol to the vocabulary, and update the counts. Repeat to the target vocabulary size. Use a deterministic tie break.
4. To encode new text, use the learned merge **order** within each piece. Do not select the longest substring just because it happens to be in the vocabulary. Reserve and handle special tokens explicitly.

**Worked example.** Suppose the pieces `cat`, `car`, and `cab` each occur twice. The pair `c,a` has six occurrences; each other pair has two. The first merge makes `ca`. If the next merge is `ca,t`, the piece `cap` encodes as `ca` followed by `p` unless a later applicable merge joins them. No match for `cap` is needed for it to be representable.

BPE trades a larger embedding/output vocabulary for fewer token positions. Shorter sequences can reduce the cost of attention, but a bigger vocabulary also makes the output projection more expensive. Compression differs by language and input domain, so report fertility (tokens per word, or bytes per token with the convention stated) on the populations you care about.

### Learn merges and apply merges as separate algorithms

The merge table records dependencies. If merge rank 0 combines `b,c` and rank 1 combines `a,b`, encoding `abc` first makes `a,bc`. Once `b` is consumed, `a,b` no longer exists at that location. This is why applying matches in arbitrary order produces a different tokenizer even with exactly the same vocabulary. Count overlapping adjacent pairs during training, but replace only disjoint occurrences left to right. In `aaaaa`, there are four occurrences of `a,a` to count, but only two can be replaced when that pair is selected.

The small encoder below is a reference for **one** pre-tokenized piece. It uses byte strings as symbols so the result can be checked without a vocabulary-ID table. It scans the whole piece for each rank update. An optimized encoder might maintain candidate positions instead, but should agree with this reference, including repeated and overlapping pairs.

```python
def encode_piece(piece, merges):
    rank = {pair: i for i, pair in enumerate(merges)}
    symbols = [bytes([byte]) for byte in piece]
    while True:
        candidates = [
            pair for pair in zip(symbols, symbols[1:]) if pair in rank
        ]
        if not candidates:
            return symbols
        chosen = min(candidates, key=rank.__getitem__)
        merged, i = [], 0
        while i < len(symbols):
            if tuple(symbols[i:i + 2]) == chosen:
                merged.append(symbols[i] + symbols[i + 1])
                i += 2
            else:
                merged.append(symbols[i])
                i += 1
        symbols = merged

assert encode_piece(b"abc", [(b"b", b"c"), (b"a", b"b")]) == [b"a", b"bc"]
assert encode_piece(b"aaaaa", [(b"a", b"a")]) == [b"aa", b"aa", b"a"]
text = "café".encode("utf-8")
assert b"".join(encode_piece(text, [])) == text
```

In a complete tokenizer, special tokens must be recognized **before** ordinary pre-tokenization, under an explicit policy. Otherwise a literal string resembling an end marker might accidentally be assigned control semantics. Test tokenization of whitespace, newlines, UTF-8 bytes split across tokens, and text adjacent to allowed special tokens. Keep the vocabulary, merge order, and pre-tokenization rule with the training checkpoint: unchanged model tensors won't rescue a mismatched tokenizer.

### Read compression and prediction quality together

Take the same 1,000 UTF-8 bytes. Tokenizer A produces 400 tokens whose total negative log-likelihood under its model is 320 nats. Tokenizer B produces 250 tokens and its model assigns 300 nats. Which looks better? Per-token losses are 0.8 and 1.2, so perplexity favors A. Per-byte losses are 0.32 and 0.30 nats, so B does better when scored on the same unit of text. To express this in bits per byte, divide each per-byte loss by $\log 2$. Neither result establishes that B is cheaper per wall-clock second: sequence lengths shrink, but the vocabulary projection and tokenizer throughput may change.

This comparison needs the same input bytes and a consistent boundary policy. If one tokenizer normalizes text before encoding, or one run scores an end marker and the other does not, explain what was actually scored. When evaluating by language, add total nats and total bytes separately within each slice. Averaging one ratio per document gives short documents as much influence as long ones and answers a different question.

**Try it:** Compare three samples with similar visible length: plain English, English containing accented letters, and text in a different script. Count characters, UTF-8 bytes, and tokens separately. Record the tokenizer and version. If one script needs more tokens per sentence, it gets less text into a fixed context even if the raw byte representation is lossless.

## The one-position shift

For four consecutive IDs, the training input and labels are:

```text
position  0   1   2
input    11  37  19
label    37  19  52
```

The logits at position 1 may depend on `11, 37`; the correct label is `19`. A common bug is moving the mask or labels by a position and accidentally letting the model copy its target. A quick test changes tokens strictly *after* a position and checks that its logits do not change in evaluation mode.

The loss is the negative log-probability of the actual next token, averaged over real target positions. With three correct-token probabilities of 0.5, 0.25, and 0.5, the mean is about 0.924 nats and perplexity is about 2.52. Averaging probabilities first gives a different answer. Perplexity depends on the token unit; when comparing tokenizers on the same text, normalize the total negative log-likelihood by the number of input bytes instead.

### What backpropagation sees

At one position, let $z_j$ be the logit for token $j$ and $y$ the observed token. The loss is $\log\sum_j e^{z_j}-z_y$. Differentiating gives $p_j-\mathbf{1}[j=y]$: the gradient adds the predicted probability for each token, then subtracts one from the answer's entry. If the model assigns `(0.70, 0.20, 0.10)` but the middle token is correct, the gradient at the logits is `(0.70, -0.80, 0.10)`. Gradient descent lowers the first logit and raises the second. The entries sum to zero because adding a constant to all logits leaves the probabilities unchanged.

Loss masking is independent of attention masking. For a padded batch, the attention configuration controls whether real tokens can read padding; the loss mask decides whether padding contributes to the objective. For a supervised batch with 100 real labels and 28 padding labels, the denominator is 100. Dividing by 128 would shrink the update by a factor of $100/128$, changing the effective gradient scale across batches with different padding.

## Try it

This dependency-free calculation uses logits rather than probabilities. Subtracting the maximum prevents overflow and does not change the probabilities.

```python
from math import exp, log

def token_loss(logits, target):
    peak = max(logits)
    return log(sum(exp(x - peak) for x in logits)) - (logits[target] - peak)

assert abs(token_loss([1000.0, 1000.0], 0) - log(2)) < 1e-12
assert abs(token_loss([9.0, 10.0], 1) - token_loss([0.0, 1.0], 1)) < 1e-12
```

**Check:** You pack multiple short documents into a single sequence. Does inserting an end-of-document token make the attention between documents disappear? **No.** It supplies a learned boundary signal. If the requirement is isolation, enforce it in the attention mask and decide how to handle targets at the document boundary.
