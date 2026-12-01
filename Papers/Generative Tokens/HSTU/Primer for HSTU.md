## The one-sentence idea

For each position in a user's history, HSTU builds a summary of the past by **weighting earlier events by how related they are**, then **multiplies that summary by a gate** that decides how much of each feature to let through.

## Symbols in plain words

|Symbol|Meaning|
|---|---|
|$X$|the sequence of token vectors (one row per past event)|
|$Q, K, V$|query, key, value: three versions of each token (as in standard attention)|
|$U$|a "gate" vector: a per-feature volume knob|
|$\phi$ (phi)|an activation function, here SiLU|
|$\mathrm{Norm}$|LayerNorm: rescale a vector to a stable size|
|$\odot$|elementwise multiplication (multiply matching entries)|
|$r_{ab}$|a learned bias that depends on how far apart two events are in time and position|

## Step 1: Make the ingredients (Eq. 1)

$$ U, V, Q, K = \mathrm{Split}\bigl(\phi_1(f_1(X))\bigr) $$

- $f_1(X)$ is a single linear layer: multiply each token by a learned matrix and add a bias. Think of it as a learned recipe.
- $\phi_1$ is **SiLU**: $\text{SiLU}(x) = x \cdot \sigma(x)$, where $\sigma(x) = \frac{1}{1+e^{-x}}$. Quick values: $\text{SiLU}(0) = 0$, $\text{SiLU}(1) \approx 0.731$, $\text{SiLU}(0.5) \approx 0.311$.
- Split just cuts the result into four pieces: $U, V, Q, K$.

## Step 2: Score and aggregate (Eq. 2)

$$ A(X)V(X) = \phi_2\bigl(Q K^\top + r_{ab}\bigr), V $$

Read it as three sub-steps:

1. **Score each pair of events.** $QK^\top$ gives a number for each (current event, past event) pair. A bigger number means "more related."
2. **Add the time/position bias** $r_{ab}$. Recent events can get a bigger bonus than old ones.
3. **Apply SiLU** to each score, giving a weight $w$. Then multiply each past value $V$ by its weight and add them up.

**Toy example.** Token 2 looks at three events with scores (after bias) 0, 1.0, and 0.5, and values $V = 2, 4, 1$.

- Weights: $\text{SiLU}(0)=0$, $\text{SiLU}(1.0)=0.731$, $\text{SiLU}(0.5)=0.311$
- Output: $0(2) + 0.731(4) + 0.311(1) = 2.924 + 0.311 = 3.235$

Event 0 contributes nothing because its score is 0.

## The key difference: no softmax

Transformers use **softmax**, which makes the weights add up to 1. HSTU skips this. Here's why it matters, with two identical past events, each with score 1.0:

- **Softmax:** each gets $\frac{e^1}{e^1 + e^1} = 0.5$. Total weight: **1.0**. The model cannot tell "one event" from "two events."
- **HSTU:** each gets $\text{SiLU}(1) = 0.731$. Total weight: **1.46**. More related events give a stronger signal.

The paper argues this count is what predicts how much a user will engage, so keeping it helps.

## Step 3: Normalize and gate (Eq. 3)

$$ Y(X) = f_2\bigl(\mathrm{Norm}(A V) \odot U\bigr) $$

- **Norm (LayerNorm)**: subtract the vector's mean and divide by its spread. This keeps numbers from blowing up as they grow with count. (Because there's no softmax, the aggregated values can get large.)
- **$\odot U$ (gate)**: multiply each feature by the matching entry of $U$. If $U$ entry is 0.5, that feature is halved. If it's 3, it's tripled. This is the "volume knob."
- **$f_2$**: one more linear layer that maps the result back to the model's width.

## The residual connection

In the paper's full layer, the output is added back to the input: $\text{new} = X + Y(X)$. This lets information skip a layer if it isn't useful, which keeps deep stacks trainable.

## Quick glossary of the maths

- **Dot product $QK^\top$**: how aligned two vectors are. Bigger means more similar.
- **Linear layer**: multiply by a matrix and add a bias. The learned part.
- **Activation (SiLU)**: a bend that lets the model learn non-linear patterns.
- **Elementwise product $\odot$**: multiply matching entries, not whole matrices.
- **LayerNorm**: keep a vector's average and spread under control.

If you want, I can work through the causal mask (why each position only sees the past) or the Stochastic Length formula with numbers next. I can also add this walkthrough to the existing canvas as a new section.