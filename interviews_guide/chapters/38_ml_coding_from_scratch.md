---
title: "38 - ML Coding from Scratch"
tags: [interviews, coding, numpy, pytorch, backpropagation, fundamentals]
---

# 38. ML coding from scratch

[Contents](../README.md) | [Previous: Interview formats](./37_interview_formats.md) | [Next: Interview loops and rubrics](../appendices/a_interview_loops_and_rubrics.md)

> *Anyone can call the library. The interview asks whether you could have written it.*

## Why this matters at Staff and Principal level

Machine-learning coding rounds rarely ask for clever algorithms. They ask you to build a familiar component from nothing: a two-layer network with its backward pass, a numerically stable softmax, an optimiser, a normalisation layer, a training loop that does not leak gradients. These tasks are small enough to finish in 30-45 minutes and revealing enough to separate people who understand the machinery from people who have only used it.

At Staff and Principal level the bar is not "can you write it" but "can you write it correctly, quickly, and explain every line". Interviewers watch for shape discipline, numerical stability, vectorisation, a habit of testing as you go, and the ability to say what would break at scale. Senior candidates often finish the forward pass and stall on the backward pass, or produce code that runs but is silently wrong because a `keepdims` or a transpose is missing. Staff candidates write a gradient check before they are asked. Principal candidates can also tell you when the from-scratch version is the wrong tool and what the production version needs instead.

This chapter complements [Appendix C](../appendices/c_coding_exercises.md), which holds exercises specific to retrieval and ranking (InfoNCE, NDCG, BM25, product quantisation, DCN, DIN and more). Here the focus is the fundamentals that appear in almost every ML coding loop, whatever the domain.

## Level calibration

| Dimension | Senior | Staff | Principal |
| --- | --- | --- | --- |
| Correctness | Forward pass correct; backward mostly right with hints | Forward and backward correct first time, with shapes annotated | Correct, and points out the numerical edge cases unprompted |
| Testing | Runs the code on one example | Writes a gradient check and edge-case tests as part of the solution | Explains which tests catch which classes of bug, and what to monitor in production |
| Vectorisation | Some Python loops over examples | Fully vectorised; explains broadcasting | Knows memory and compute costs and when to fuse or chunk |
| Numerics | Uses library functions | Implements stable softmax, log-sum-exp and stable losses | Reasons about precision, overflow and accumulation in fp16 or bf16 |
| Communication | Silent coding | Narrates the plan, then codes | Frames trade-offs and connects the toy to the production system |

## Primer: what you must own

This primer covers the habits that make from-scratch coding fast and correct. Each exercise in the question bank applies them.

### 1. Plan before you type

**The idea in one sentence.** Spend the first three minutes writing the function signatures, the shapes of every input and output, and the equations, before writing any code.

**Building intuition.** Most bugs in ML coding rounds are shape bugs or formula bugs, not syntax bugs. Writing `X: (N, D)`, `W1: (D, H)`, `logits: (N, C)` next to each line turns many of them into obvious mismatches before you run anything. Interviewers also reward this, because it shows them your plan and lets them correct a misunderstanding early.

A good opening for a two-layer network sounds like this: "Inputs are N examples with D features. The hidden layer is X times W1 plus b1, shape N by H, then ReLU. The output is the hidden layer times W2 plus b2, shape N by C. I will compute softmax cross-entropy, then backpropagate in reverse order: output layer, ReLU, first layer."

The order of work in a typical round:

```mermaid
flowchart LR
    A[Clarify inputs, outputs and constraints] --> B[Write signatures and shapes]
    B --> C[Write the equations]
    C --> D[Code the forward pass]
    D --> E[Code the backward pass]
    E --> F[Gradient check and edge cases]
    F --> G[Discuss complexity and scale]
```

### 2. Shapes and broadcasting

**The idea in one sentence.** Broadcasting lets NumPy and PyTorch combine arrays of different shapes by stretching dimensions of size 1, which is powerful and the most common source of silent bugs.

**Building intuition.** Adding a bias of shape `(H,)` to activations of shape `(N, H)` works as intended: the bias is added to every row. But subtracting a row maximum of shape `(N,)` from logits of shape `(N, C)` fails or, worse, silently does the wrong thing when `N == C`. Keeping the reduced axis with `keepdims=True` gives shape `(N, 1)`, which broadcasts correctly across columns.

Rules worth memorising:

- Two dimensions are compatible if they are equal or one of them is 1; shapes are aligned from the right.
- Reductions (`sum`, `max`, `mean`) drop the reduced axis unless you pass `keepdims=True`.
- Gradients of a broadcast operation must be summed back over the broadcast axes. If `b` of shape `(H,)` was added to every row, its gradient is `dout.sum(axis=0)`.

### 3. Numerical stability

**The idea in one sentence.** Exponentials and logarithms overflow or underflow easily, so stable code rewrites them into equivalent forms that never produce huge or zero intermediate values.

**Three patterns cover most cases.**

- **Softmax:** subtract the row maximum before exponentiating. Softmax is unchanged by adding a constant to every logit, and the largest exponent becomes $e^0 = 1$.
- **Log-sum-exp:** compute $\log\sum_j e^{z_j}$ as $m + \log\sum_j e^{z_j - m}$ with $m = \max_j z_j$.
- **Binary cross-entropy from logits:** never compute `log(sigmoid(z))`. Use the stable form

$$
\ell(z, y) = \max(z, 0) - z y + \log\left(1 + e^{-\lvert z\rvert}\right)
$$

where $z$ is the logit and $y \in \{0, 1\}$ is the label. It never exponentiates a large positive number.

### 4. Check every gradient

**The idea in one sentence.** Compare your analytic gradient with a numerical estimate from finite differences; if they disagree, the backward pass has a bug.

**Building intuition.** The derivative of a function $f$ at $w$ can be estimated by nudging one parameter at a time:

$$
\frac{\partial f}{\partial w_i} \approx \frac{f(w + \epsilon e_i) - f(w - \epsilon e_i)}{2\epsilon}
$$

Here $e_i$ is a vector with 1 in position $i$ and 0 elsewhere, and $\epsilon$ is small, typically $10^{-5}$ in float64. The centred difference has error proportional to $\epsilon^2$, much smaller than the one-sided version. Compare the two gradients with a **relative error**, $\lVert a - b\rVert / (\lVert a\rVert + \lVert b\rVert)$, rather than an absolute difference, so the test works whatever the scale of the gradient. In float64, a relative error below about $10^{-7}$ means the gradient is right; around $10^{-2}$ or above means a bug.

A complete pure-Python gradient check for logistic regression, which runs with no libraries:

```python
import math
import random


def loss_and_grad(w, x, y):
    """Logistic loss for one example and its analytic gradient."""
    z = sum(wi * xi for wi, xi in zip(w, x))
    p = 1.0 / (1.0 + math.exp(-z))
    loss = -(y * math.log(p) + (1 - y) * math.log(1 - p))
    grad = [(p - y) * xi for xi in x]
    return loss, grad


def numerical_grad(f, w, eps=1e-5):
    grad = []
    for i in range(len(w)):
        w_plus = list(w)
        w_minus = list(w)
        w_plus[i] += eps
        w_minus[i] -= eps
        grad.append((f(w_plus) - f(w_minus)) / (2 * eps))
    return grad


def relative_error(a, b):
    num = math.sqrt(sum((ai - bi) ** 2 for ai, bi in zip(a, b)))
    den = math.sqrt(sum(ai * ai for ai in a)) + math.sqrt(sum(bi * bi for bi in b)) + 1e-12
    return num / den


random.seed(0)
w = [random.gauss(0, 1) for _ in range(5)]
x = [random.gauss(0, 1) for _ in range(5)]
y = 1
_, analytic = loss_and_grad(w, x, y)
numeric = numerical_grad(lambda v: loss_and_grad(v, x, y)[0], w)
err = relative_error(analytic, numeric)
print(f"relative error {err:.2e}")
assert err < 1e-7
```

Two practical tips: run gradient checks in float64 (float32 rounding alone produces errors around $10^{-3}$), and turn off dropout and other randomness during the check, or the two evaluations of $f$ see different networks.

### 5. Backpropagation as bookkeeping

**The idea in one sentence.** The backward pass visits the forward operations in reverse, and each operation turns the gradient of its output into gradients of its inputs using a small local rule.

**Building intuition.** Store whatever the backward pass will need (inputs, masks, normalised values) in a cache during the forward pass. Then apply local rules in reverse:

| Forward operation | Backward rule |
| --- | --- |
| $Y = XW + b$ | $dX = dY\,W^\top$, $dW = X^\top dY$, $db = \sum_{\text{rows}} dY$ |
| $Y = \mathrm{ReLU}(X)$ | $dX = dY \odot \mathbb{1}[X > 0]$ |
| $Y = X + Z$ (residual) | $dX = dY$ and $dZ = dY$ |
| softmax plus cross-entropy, mean over $N$ | $dZ = (P - Y_{\text{onehot}}) / N$ |

Here $\odot$ is element-wise multiplication. A quick sanity check: every gradient has exactly the same shape as the tensor it belongs to.

```mermaid
flowchart LR
    X[Input X] --> L1[Linear 1] --> R[ReLU] --> L2[Linear 2] --> S[Softmax cross-entropy] --> Loss[Loss]
    Loss -.->|dZ equals P minus Y over N| L2
    L2 -.->|dH| R
    R -.->|mask where input was positive| L1
    L1 -.->|dW1 and db1| X
```

### 6. Vectorise, then test edge cases

**The idea in one sentence.** Replace Python loops over examples with matrix operations, then test the inputs most likely to break your code.

Vectorised code is typically 10-100 times faster in NumPy and is what interviewers expect. When a loop is natural (BPE merges, k-means assignment in pure Python, autograd graph traversal), say so and explain the complexity.

Edge cases worth testing in almost every exercise:

- A batch of size 1 and an empty input.
- Very large or very small logits (overflow and underflow).
- Ties: equal scores in a ranking metric, equal distances in k-NN.
- Train versus evaluation mode for dropout and batch normalisation.

### 7. Talk about scale at the end

**The idea in one sentence.** Finish by explaining what changes when the toy becomes a production system.

A strong close covers memory (activations saved for backward), precision (bf16 or fp16 with float32 accumulation), throughput (fused kernels, batching) and correctness at scale (distributed training, determinism, checkpointing). Even one or two sentences signal that you know the from-scratch version is a learning tool, not the production path.

### Key takeaways

- Write shapes and equations before code; most bugs are shape or formula bugs.
- Use `keepdims=True` for reductions, and sum gradients over broadcast axes.
- Stabilise every exponential and logarithm: subtract the maximum, use log-sum-exp, compute losses from logits.
- Gradient-check every hand-written backward pass in float64 with a relative error.
- Each gradient has the same shape as its parameter; check this as you go.
- Close with scale: memory, precision, throughput and correctness in production.

## Question bank

Each exercise states its level. Foundations exercises are warm-ups that every candidate should finish; Senior and Staff exercises fill a full coding round; Principal exercises add design decisions to the code. Model answers contain complete solutions with self-tests. Pure-Python solutions were run as written; NumPy solutions were checked against a pure-Python twin of the same maths, including gradient checks; PyTorch solutions were reviewed but not executed, so run them before relying on them.

### Foundations

#### Q38.1 — Linear regression from scratch: normal equations vs gradient descent
`Level: Foundations` · `Type: Coding` · `Time: ~25 min`

**Ask:** Implement linear regression with an intercept and optional L2 (ridge) penalty in NumPy, two ways, and show they agree.

```text
def fit_closed_form(X, y, lam=0.0):  # X: (N, D), y: (N,) -> w: (D+1,), w[0] is the bias
def fit_gd(X, y, lam=0.0, n_iters=5000, tol=1e-9):  # -> (w: (D+1,), iterations_used)
```

Both must minimise the same objective. Do not penalise the bias. Do not use `np.linalg.lstsq` or scikit-learn. Write a short self-test.

**Listen for:**

- Writes down the objective first, then derives both solvers from it, so the two answers match by construction.
- Uses `np.linalg.solve` on the normal equations, not `np.linalg.inv`.
- Leaves the bias out of the penalty and says why (penalising it makes the fit depend on where $y$ is centred).
- Picks a step size with a reason (for example $1/L$, where $L$ is the largest Hessian eigenvalue) and mentions feature scaling.
- Tests: recovers known weights on synthetic data, the two solvers agree, ridge shrinks the weights, and the gradient passes a finite-difference check.

<details markdown="1">
<summary>Model answer</summary>

**Approach.** Add a column of ones to $X$ so the bias becomes weight $w_0$. Call the result $\tilde X$, with shape $(N, D+1)$. Write $\tilde w$ for $w$ with $w_0$ set to zero, so only the real features are penalised. The objective is:

$$
J(w) = \frac{1}{2N}\left(\lVert \tilde X w - y \rVert^2 + \lambda \lVert \tilde w \rVert^2\right)
$$

Here $N$ is the number of rows, $y$ has shape $(N,)$ and $\lambda \ge 0$ is the ridge strength. Let $R$ be $\lambda I$ with $R_{00}=0$, so the bias is not penalised. The gradient is $\nabla J = \frac{1}{N}\left(\tilde X^\top(\tilde X w - y) + R w\right)$.

**Closed form.** Set the gradient to zero. This gives the normal equations $(\tilde X^\top \tilde X + R)\,w = \tilde X^\top y$, a $(D+1)\times(D+1)$ linear system. Solve it with `np.linalg.solve`. It uses an LU factorisation, which is faster and more stable than forming the inverse. When $\lambda > 0$, the matrix is positive definite for the feature weights even if columns are collinear. That is the numerical case for ridge, separate from its statistical case.

**Gradient descent.** Start at $w = 0$ and repeat $w \leftarrow w - \eta \nabla J(w)$. The objective is a quadratic with Hessian $H = (\tilde X^\top \tilde X + R)/N$. With step size $\eta = 1/L$, where $L$ is the largest eigenvalue of $H$, the loss falls every step and converges to the closed-form answer. The speed depends on the condition number $L/\mu$, where $\mu$ is the smallest eigenvalue. That is why we standardise features before running GD.

```python
import numpy as np

def add_bias(X):
    """(N, D) -> (N, D+1) with a leading column of ones."""
    return np.hstack([np.ones((X.shape[0], 1)), X])

def ridge_matrix(D1, lam):
    """lam * I with the bias entry zeroed: the intercept is not penalised."""
    R = lam * np.eye(D1)
    R[0, 0] = 0.0
    return R

def objective(w, X, y, lam=0.0):
    Xb = add_bias(X)
    r = Xb @ w - y                                    # (N,)
    return (r @ r + lam * w[1:] @ w[1:]) / (2 * len(y))

def gradient(w, Xb, y, lam):
    r = Xb @ w - y                                    # (N,)
    g = Xb.T @ r                                      # (D+1,)
    g[1:] += lam * w[1:]
    return g / len(y)

def fit_closed_form(X, y, lam=0.0):
    Xb = add_bias(X)                                  # (N, D+1)
    A = Xb.T @ Xb + ridge_matrix(Xb.shape[1], lam)    # (D+1, D+1)
    b = Xb.T @ y                                      # (D+1,)
    return np.linalg.solve(A, b)                      # never inv(A) @ b

def fit_gd(X, y, lam=0.0, n_iters=5000, tol=1e-9):
    Xb = add_bias(X)
    N, D1 = Xb.shape
    H = (Xb.T @ Xb + ridge_matrix(D1, lam)) / N       # Hessian of J
    lr = 1.0 / np.linalg.eigvalsh(H).max()            # step 1/L is safe for a quadratic
    w = np.zeros(D1)
    for it in range(n_iters):
        g = gradient(w, Xb, y, lam)
        w -= lr * g
        if np.linalg.norm(g) < tol:
            break
    return w, it + 1

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    N, D = 200, 3
    true_w = np.array([0.5, 2.0, -1.0, 3.0])
    X = rng.normal(size=(N, D))
    y = true_w[0] + X @ true_w[1:] + 0.1 * rng.normal(size=N)

    w_cf = fit_closed_form(X, y)
    w_gd, iters = fit_gd(X, y)
    assert np.allclose(w_cf, true_w, atol=0.05)
    assert np.allclose(w_cf, w_gd, atol=1e-6)

    lam = 50.0
    w_r = fit_closed_form(X, y, lam)
    w_rg, _ = fit_gd(X, y, lam)
    assert np.allclose(w_r, w_rg, atol=1e-6)
    assert w_r[1:] @ w_r[1:] < w_cf[1:] @ w_cf[1:]          # ridge shrinks

    # finite-difference gradient check at a random point
    w0 = rng.normal(size=D + 1)
    h = 1e-6
    num = np.array([(objective(w0 + h * e, X, y, lam) - objective(w0 - h * e, X, y, lam)) / (2 * h)
                    for e in np.eye(D + 1)])
    assert np.allclose(gradient(w0.copy(), add_bias(X), y, lam), num, atol=1e-5)

    # duplicated column: X^T X is singular, but a small ridge splits the weight evenly
    Xc = np.hstack([X, X[:, :1]])
    w_c = fit_closed_form(Xc, y, lam=1e-3)
    assert abs(w_c[1] - w_c[4]) < 1e-3 and abs(w_c[1] + w_c[4] - 2.0) < 0.05
    print("linear regression: all tests passed;", iters, "GD iterations")
```

**Why it works / walkthrough.**

- `ridge_matrix` zeroes entry `[0, 0]`. Shifting every $y$ by a constant should only shift the intercept. If the intercept were penalised, that shift would also change the other weights.
- `np.linalg.solve(A, b)` costs about the same as `inv`, but it does not square the rounding error. With an ill-conditioned $\tilde X^\top \tilde X$, `inv(A) @ b` can lose several more digits.
- `lr = 1/L`: for a quadratic, any step size below $2/L$ converges. $1/L$ is the standard safe choice. Computing the eigenvalues costs $O(D^3)$, which defeats the purpose at large $D$. In practice, run a few rounds of power iteration or use a fixed step on standardised features. It is used here so the test is deterministic.
- On standardised, nearly uncorrelated features, $H$ is close to the identity, so GD converges in a few dozen steps. With badly scaled features, it can take thousands.
- In the duplicated-column test, without ridge the system is singular and any split of weight 2.0 between the two copies fits equally well. A small $\lambda$ picks the minimum-norm split: 1.0 and 1.0.

**Complexity.** Closed form: $O(ND^2)$ to form $\tilde X^\top \tilde X$, plus $O(D^3)$ to solve, with $O(D^2)$ memory. GD: $O(ND)$ per iteration and $O(ND)$ memory for the data. GD needs about $\kappa \log(1/\epsilon)$ iterations, where $\kappa$ is the condition number and $\epsilon$ the target accuracy. Use the closed form when $D$ is up to a few thousand. Use GD or SGD when $D$ is large or the data does not fit in memory.

**Testing it.** (1) Generate data from known weights and check both solvers recover them. (2) Check the two solvers agree to about $10^{-6}$. That is a strong test, because they share only the objective. (3) Finite-difference check on `gradient`. (4) Check ridge shrinks $\lVert \tilde w \rVert$ as $\lambda$ grows. (5) Edge case: duplicated columns.

</details>

**Follow-ups:**

- *What if $N = 10^9$ rows and $D = 10^3$?* (Use one streaming pass to accumulate $\tilde X^\top \tilde X$ and $\tilde X^\top y$. These are $D \times D$ and map-reduce friendly. Then solve once. Or use mini-batch SGD.)
- *What if $D = 10^7$ sparse features, as in CTR models?* (You cannot form $D \times D$. Use SGD, or a solver such as L-BFGS or conjugate gradient that needs only matrix-vector products. Add per-coordinate adaptive steps such as AdaGrad or FTRL.)
- *Why is GD slow on unscaled features, and what fixes it?* (The condition number is large and the loss surface is a long thin valley. Fix it with standardisation, preconditioning, or momentum. The closed form does not care, apart from its own conditioning.)
- *What is the Bayesian reading of ridge, and how do you pick $\lambda$?* (Ridge is the MAP estimate under a Gaussian prior on $w$, with $\lambda = \sigma^2_{\text{noise}}/\sigma^2_{\text{prior}}$. Pick $\lambda$ by cross-validation. A thin SVD of $\tilde X$ gives the whole regularisation path cheaply.)

**Red flags:**

- Uses `np.linalg.inv`, or cannot say why `solve` is preferred.
- Closed-form and GD answers disagree and the candidate does not notice, usually from a mismatched $1/N$ scaling between objective and gradient.
- Penalises the bias, or picks a learning rate by trial and error without connecting it to curvature or scaling.

#### Q38.2 — Numerically stable logistic regression with L2
`Level: Foundations` · `Type: Coding` · `Time: ~25 min`

**Ask:** Implement binary logistic regression trained with full-batch gradient descent in NumPy.

```text
def sigmoid(z):                          # z: (N,) -> (N,), must not overflow for |z| up to 1e3
def loss_and_grad(w, b, X, y, lam):      # X: (N, D), y: (N,) in {0, 1}, w: (D,), b: float
                                         # -> (loss: float, grad_w: (D,), grad_b: float)
def fit(X, y, lam=0.0, n_iters=2000):    # -> (w, b, loss_history)
```

The loss is mean binary cross-entropy plus $\frac{\lambda}{2}\lVert w\rVert^2$, with no penalty on $b$. It must return finite values for logits of $\pm 1000$. Include a gradient check.

**Listen for:**

- Computes the loss from logits using softplus, not as `log(sigmoid(z))`, and never clips probabilities to $[\epsilon, 1-\epsilon]$ as the main fix.
- Has a sigmoid that branches on the sign of $z$, or uses `scipy.special.expit`, and can say what overflows in the naive version.
- Derives the clean gradient $X^\top(\sigma(z)-y)/N + \lambda w$ and explains why it is so simple.
- Knows that without L2 the weights diverge on linearly separable data.
- Checks the gradient with finite differences and confirms the loss falls every step.

<details markdown="1">
<summary>Model answer</summary>

**Approach.** For each example $n$, the logit is $z_n = x_n^\top w + b$. Here $x_n$ is row $n$ of $X$, $w$ has shape $(D,)$ and $b$ is a scalar. The predicted probability is $p_n = \sigma(z_n) = 1/(1+e^{-z_n})$. Binary cross-entropy is $-[y_n \log p_n + (1-y_n)\log(1-p_n)]$. Substitute $\log \sigma(z) = -\text{softplus}(-z)$ and $\log(1-\sigma(z)) = -\text{softplus}(z)$, where $\text{softplus}(z) = \log(1+e^{z})$. The loss then becomes a function of the logit only:

$$
\ell_n = \text{softplus}(z_n) - y_n z_n, \qquad J = \frac{1}{N}\sum_n \ell_n + \frac{\lambda}{2}\lVert w \rVert^2
$$

**Stability.** $\log(1+e^{z})$ overflows for $z \gtrsim 710$ in float64, and around 89 in float32. The identity $\text{softplus}(z) = \max(z,0) + \log(1+e^{-|z|})$ only ever exponentiates a non-positive number. `log1p` keeps precision when $e^{-|z|}$ is tiny. The sigmoid has the same problem: $e^{-z}$ overflows for very negative $z$. So use $1/(1+e^{-z})$ when $z \ge 0$ and $e^{z}/(1+e^{z})$ when $z<0$. Never compute $\log(\sigma(z))$: once $\sigma$ rounds to 0, the log is $-\infty$.

**Gradient.** $\frac{d}{dz}\text{softplus}(z) = \sigma(z)$, so $\partial \ell_n/\partial z_n = \sigma(z_n) - y_n$, the error. The chain rule through $z = Xw + b$ gives $\nabla_w J = X^\top(\sigma(z)-y)/N + \lambda w$ and $\partial J/\partial b = \text{mean}(\sigma(z)-y)$. The Hessian is bounded by $\frac14 \tilde X^\top \tilde X / N + \lambda I$, where $\tilde X = [X, \mathbf{1}]$, because $\sigma' \le 1/4$. So the step $\eta = 1/L$, with $L$ the largest eigenvalue of that bound, makes the loss fall every step.

```python
import numpy as np

def sigmoid(z):
    """Stable logistic: never exponentiates a positive number. z: (N,) array."""
    out = np.empty_like(z, dtype=np.float64)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out

def softplus(z):
    """log(1 + e^z) without overflow; equal to np.logaddexp(0, z)."""
    return np.maximum(z, 0.0) + np.log1p(np.exp(-np.abs(z)))

def loss_and_grad(w, b, X, y, lam):
    N = X.shape[0]
    z = X @ w + b                                     # (N,)
    loss = np.mean(softplus(z) - y * z) + 0.5 * lam * (w @ w)
    err = sigmoid(z) - y                              # (N,)  dJ/dz * N
    grad_w = X.T @ err / N + lam * w                  # (D,)
    grad_b = err.mean()                               # bias is not regularised
    return loss, grad_w, grad_b

def fit(X, y, lam=0.0, n_iters=2000):
    N, D = X.shape
    Xb = np.hstack([X, np.ones((N, 1))])
    L = 0.25 * np.linalg.norm(Xb, 2) ** 2 / N + lam   # upper bound on Hessian eigenvalues
    lr = 1.0 / L
    w, b = np.zeros(D), 0.0
    hist = []
    for _ in range(n_iters):
        loss, gw, gb = loss_and_grad(w, b, X, y, lam)
        hist.append(loss)
        w -= lr * gw
        b -= lr * gb
    return w, b, np.array(hist)

if __name__ == "__main__":
    z = np.array([-1000.0, -30.0, 0.0, 30.0, 1000.0])
    with np.errstate(over="raise"):                   # any overflow would raise here
        p, sp = sigmoid(z), softplus(z)
    assert p[0] == 0.0 and p[2] == 0.5 and p[-1] == 1.0
    assert sp[-1] == 1000.0 and sp[0] == 0.0
    assert np.allclose(sp, np.logaddexp(0.0, z))
    # naive np.log(1 + np.exp(1000.0)) is inf, so the loss would be inf or nan

    rng = np.random.default_rng(1)
    N, D = 500, 2
    true_w, true_b = np.array([2.0, -3.0]), 0.5
    X = rng.normal(size=(N, D))
    y = (rng.random(N) < sigmoid(X @ true_w + true_b)).astype(float)

    lam, h = 0.1, 1e-6
    w0, b0 = np.array([0.3, -0.7]), 0.2
    _, gw, gb = loss_and_grad(w0, b0, X, y, lam)
    num_w = np.array([(loss_and_grad(w0 + h * e, b0, X, y, lam)[0]
                       - loss_and_grad(w0 - h * e, b0, X, y, lam)[0]) / (2 * h) for e in np.eye(D)])
    num_b = (loss_and_grad(w0, b0 + h, X, y, lam)[0] - loss_and_grad(w0, b0 - h, X, y, lam)[0]) / (2 * h)
    assert np.allclose(gw, num_w, atol=1e-6) and abs(gb - num_b) < 1e-6

    w, b, hist = fit(X, y, lam=1e-3)
    assert np.all(np.diff(hist) <= 1e-12)             # monotone decrease with the 1/L step
    acc = np.mean((sigmoid(X @ w + b) > 0.5) == (y == 1))
    assert acc > 0.8 and np.allclose(w, true_w, atol=0.75)
    _, gw, gb = loss_and_grad(w, b, X, y, 1e-3)
    assert np.max(np.abs(np.append(gw, gb))) < 1e-5   # reached a stationary point

    # separable data: no L2 -> weights keep growing; with L2 -> bounded
    Xs, ys = np.array([[-2.0], [-1.0], [1.0], [2.0]]), np.array([0.0, 0.0, 1.0, 1.0])
    w_free, _, _ = fit(Xs, ys, lam=0.0, n_iters=3000)
    w_l2, _, _ = fit(Xs, ys, lam=0.1, n_iters=3000)
    assert abs(w_free[0]) > 3 * abs(w_l2[0])
    print("logistic regression: all tests passed, acc =", acc)
```

**Why it works / walkthrough.**

- `softplus`: when $z \ge 0$, $\log(1+e^z) = z + \log(1+e^{-z})$. When $z<0$ the expression is already safe. `np.abs` combines both cases. At $z = 1000$ it returns exactly 1000, so the loss for a confident wrong prediction is large but finite.
- `sigmoid`: the two branches are algebraically equal. Each one only exponentiates a value $\le 0$, so the result is in $[0, 1]$ with no `inf/inf`. Boolean masks keep it vectorised.
- `err = sigmoid(z) - y`: the $p$ and $1-p$ factors from the log-likelihood cancel against $\sigma'(z) = p(1-p)$. That cancellation is why we differentiate with respect to the logit, and why frameworks provide `BCEWithLogitsLoss` rather than `BCELoss` on probabilities.
- `lam * w` without `/N`: the penalty is outside the mean, so its gradient is $\lambda w$. If you write the penalty as $\frac{\lambda}{2N}\lVert w \rVert^2$ instead, be consistent between loss and gradient. Mismatches here are the most common bug.
- On separable data with $\lambda = 0$, scaling $w$ up always lowers the loss, so the weights grow without bound. L2 gives a finite optimum.

**Complexity.** $O(ND)$ time per iteration and $O(N + D)$ extra memory beyond $X$. Computing the step size with the spectral norm costs $O(ND\min(N,D))$ once. A few power-iteration steps cost $O(ND)$ each.

**Testing it.** Finite-difference check on $w$ and $b$. Feed extreme logits under `np.errstate(over="raise")`. Compare `softplus` against `np.logaddexp(0, z)`. Check the loss history is non-increasing, and that the gradient norm at the solution is near zero. Recover known weights from synthetic data.

</details>

**Follow-ups:**

- *Make it multi-class.* (Use softmax with cross-entropy. The gradient keeps the $p - y$ form. See the next exercise.)
- *Train on 1B examples with 100M sparse features.* (Use SGD or FTRL-Proximal with per-coordinate learning rates and hashed features. L1 gives sparsity, and asynchronous or parameter-server updates spread the work.)
- *Your positives are 0.1% of traffic and you downsampled negatives by 100×. What happens to the predicted probabilities?* (They are inflated. Correct them by adding $\log(\text{sampling rate})$ to the logit, or reweighting. Calibration matters because downstream auctions or rankers use $p$ directly.)
- *In fp16 or bf16 training, where does this still break?* (The exp and log in reduced precision. Compute the loss in fp32. bf16 has range but few mantissa bits, so $1-p$ near 1 loses precision. That is another reason to stay in logit space.)

**Red flags:**

- Computes `-y*np.log(p) - (1-y)*np.log(1-p)` from probabilities and "fixes" the NaNs with `np.clip(p, 1e-15, 1)`, without understanding the gradient distortion.
- Writes `1/(1+np.exp(-z))` and does not know it overflows for large negative $z$, or ignores the warning.
- Regularises the bias, or has inconsistent $1/N$ factors between loss and gradient and does not run a gradient check.

#### Q38.3 — Softmax and cross-entropy: stable forward and backward
`Level: Foundations` · `Type: Coding` · `Time: ~20 min`

**Ask:** For a batch of logits `Z` with shape `(N, C)` and integer labels `y` with shape `(N,)`, each in `[0, C)`, implement in NumPy:

```text
def log_softmax(Z):                    # (N, C) -> (N, C)
def cross_entropy_forward(Z, y):       # -> (loss: float, cache), loss = mean over batch
def cross_entropy_backward(cache):     # -> dZ: (N, C), the gradient of the mean loss w.r.t. Z
def softmax_backward(P, dP):           # generic: given P = softmax(Z) and dL/dP, return dL/dZ
```

Show, on paper and in code, that `dZ = (P - Y) / N`, where `Y` is one-hot. It must work for logits of magnitude $10^4$. Write a self-test.

**Listen for:**

- Subtracts the row max, with `keepdims=True`, before exponentiating. Computes log-probabilities as `shifted - logsumexp`, not `log(softmax)`.
- Gets the derivation in two lines using $L = -z_y + \text{logsumexp}(z)$, or via the Jacobian $\text{diag}(p) - pp^\top$.
- Remembers the $1/N$ from the batch mean, and uses fancy indexing `[np.arange(N), y]` instead of building a one-hot matrix in a loop.
- Gives the generic softmax backward as a Jacobian-vector product in $O(NC)$, without building the $C \times C$ Jacobian.
- Tests with finite differences, shift invariance, uniform logits giving $\log C$, and extreme logits.

<details markdown="1">
<summary>Model answer</summary>

**Approach.** For one row of logits $z \in \mathbb{R}^C$, softmax is $p_i = e^{z_i} / \sum_j e^{z_j}$. Adding a constant $m$ to every $z_i$ leaves $p$ unchanged. So subtract $m = \max_j z_j$ first. The largest exponent becomes $e^0 = 1$, nothing overflows, and the denominator is at least 1. Then take the log-softmax directly:

$$
\log p_i = (z_i - m) - \log\sum_j e^{z_j - m}
$$

The second term, plus $m$, is the log-sum-exp. Never compute `np.log(softmax(z))`: a probability that underflows to 0 gives $-\infty$.

**Loss and gradient.** With label $y$, the per-example loss is $\ell = -\log p_y = -z_y + \text{logsumexp}(z)$. The gradient of log-sum-exp with respect to $z_j$ is $e^{z_j}/\sum_k e^{z_k} = p_j$. The gradient of $-z_y$ is $-1$ at $j=y$ and 0 elsewhere. So $\partial \ell / \partial z = p - e_y$, where $e_y$ is the one-hot vector for $y$. The batch loss is $L = \frac1N\sum_n \ell_n$, so stacking rows gives:

$$
\frac{\partial L}{\partial Z} = \frac{P - Y}{N}
$$

$P$ and $Y$ both have shape $(N, C)$. Each row of the gradient sums to zero, because shifting all logits in a row does not change the loss.

**Generic softmax backward.** You need this when softmax is followed by something other than cross-entropy, such as attention weights multiplying values. The softmax Jacobian for one row is $J = \text{diag}(p) - pp^\top$, which is $C \times C$. Multiply it by the upstream gradient $g = \partial L/\partial p$ without building it: $J^\top g = p \odot (g - \langle g, p\rangle)$, where $\odot$ is elementwise multiplication. Plugging in $g = -e_y/(N p_y)$ recovers $(p - e_y)/N$. That is a good consistency test.

```python
import numpy as np

def log_softmax(Z):
    m = Z.max(axis=1, keepdims=True)                         # (N, 1)
    shifted = Z - m                                          # (N, C), max entry 0
    lse = np.log(np.exp(shifted).sum(axis=1, keepdims=True)) # (N, 1)
    return shifted - lse

def softmax(Z):
    return np.exp(log_softmax(Z))

def cross_entropy_forward(Z, y):
    N = Z.shape[0]
    logp = log_softmax(Z)                                    # (N, C)
    loss = -logp[np.arange(N), y].mean()                     # pick log p_y per row
    cache = (np.exp(logp), y)                                # P is all backward needs
    return loss, cache

def cross_entropy_backward(cache):
    P, y = cache
    N = P.shape[0]
    dZ = P.copy()
    dZ[np.arange(N), y] -= 1.0                               # P - Y without a one-hot
    return dZ / N

def softmax_backward(P, dP):
    """Vector-Jacobian product of softmax, row-wise: P * (dP - <dP, P>)."""
    return P * (dP - (dP * P).sum(axis=1, keepdims=True))

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    N, C = 5, 4
    Z = rng.normal(scale=3.0, size=(N, C))
    y = rng.integers(0, C, size=N)

    loss, cache = cross_entropy_forward(Z, y)
    P = cache[0]
    dZ = cross_entropy_backward(cache)
    assert np.allclose(P.sum(axis=1), 1.0)
    assert np.allclose(dZ.sum(axis=1), 0.0)

    h = 1e-6
    num = np.zeros_like(Z)
    for idx in np.ndindex(*Z.shape):
        Zp, Zm = Z.copy(), Z.copy()
        Zp[idx] += h; Zm[idx] -= h
        num[idx] = (cross_entropy_forward(Zp, y)[0] - cross_entropy_forward(Zm, y)[0]) / (2 * h)
    assert np.allclose(dZ, num, atol=1e-7)

    Y = np.eye(C)[y]
    assert np.allclose(dZ, (P - Y) / N)
    dP = -Y / (N * P)                                        # dL/dP for the mean NLL
    assert np.allclose(softmax_backward(P, dP), dZ)

    U = rng.normal(size=(N, C))                              # check generic VJP: L = sum(U * softmax(Z))
    num = np.zeros_like(Z)
    for idx in np.ndindex(*Z.shape):
        Zp, Zm = Z.copy(), Z.copy()
        Zp[idx] += h; Zm[idx] -= h
        num[idx] = ((U * softmax(Zp)).sum() - (U * softmax(Zm)).sum()) / (2 * h)
    assert np.allclose(softmax_backward(softmax(Z), U), num, atol=1e-7)

    big = np.array([[1000.0, 0.0, -1000.0], [-1e4, -1e4, -1e4 + 1]])
    l_big, (Pb, _) = cross_entropy_forward(big, np.array([0, 2]))
    assert np.isfinite(l_big) and Pb[0, 2] == 0.0
    assert np.isclose(Pb[1, 2], np.e / (2 + np.e))
    assert np.isclose(cross_entropy_forward(Z + 123.0, y)[0], loss)     # shift invariance
    assert np.isclose(cross_entropy_forward(np.zeros((N, C)), y)[0], np.log(C))
    assert np.isclose(cross_entropy_forward(np.array([[0.0, 1000.0]]), np.array([0]))[0], 1000.0)
    print("softmax / cross-entropy: all tests passed")
```

**Why it works / walkthrough.**

- `keepdims=True` keeps the max and the log-sum-exp at shape `(N, 1)`, so they broadcast across the `C` columns. Without it, `Z - Z.max(axis=1)` either fails to broadcast or, when $N = C$, silently subtracts along the wrong axis. That is a classic bug.
- After the shift, the largest term in the sum is exactly 1, so `np.log` gets a value in $[1, C]$: no overflow, no `log(0)`. Very negative logits underflow to probability 0, but their log-probability stays finite in `logp`.
- `logp[np.arange(N), y]` selects one entry per row. The backward pass does the same with `-= 1.0`. This is the $-Y$ term, without allocating an $N \times C$ one-hot matrix, which matters when $C$ is a 100k-word vocabulary.
- `cross_entropy_backward` caches only `P`. The gradient needs no other forward value, and that is why frameworks fuse softmax and cross-entropy into one kernel.
- `softmax_backward`: $(J^\top g)_i = p_i g_i - p_i \sum_j p_j g_j$. Computing this costs $O(C)$ per row instead of $O(C^2)$.

**Complexity.** Forward and backward each take $O(NC)$ time and $O(NC)$ memory for `P`. The generic backward is also $O(NC)$. Building the explicit Jacobian would cost $O(NC^2)$.

**Testing it.** Use centred finite differences on every logit; float64 is required for $10^{-7}$ tolerances. Check identities: rows of `P` sum to 1, rows of `dZ` sum to 0, the loss is unchanged when every logit shifts by a constant, uniform logits give $\log C$, and a confidently wrong prediction gives a loss equal to the margin. Check the generic VJP agrees with the fused gradient. Compare against `torch.nn.functional.cross_entropy` if PyTorch is available.

</details>

**Follow-ups:**

- *Add label smoothing $\epsilon$ or soft targets.* (Replace one-hot $Y$ with a target distribution $T$, for example $(1-\epsilon)Y + \epsilon/C$. The gradient becomes $(P - T)/N$, and the loss is $-\sum T \odot \log P$ averaged over rows.)
- *$C = 50{,}000$ vocabulary, $N = 8{,}192$ tokens, in bf16. What breaks and how do you fix it?* (The logits matrix is 400M entries, so memory dominates. Compute log-sum-exp in fp32, and chunk over $N$ or $C$ with an online log-sum-exp: keep a running max and rescale. Fused or chunked CE kernels never materialise `P`.)
- *What if you compute softmax over a sampled subset of classes, as in sampled softmax for retrieval?* (The estimate is biased. Correct it by subtracting $\log Q(\text{class})$ from each logit, the logQ correction. In-batch negatives with popular items need the same fix.)
- *Where does the online, streaming version of this trick appear elsewhere?* (In FlashAttention: tiles keep a running max $m$ and denominator $\ell$, and rescale by $e^{m_{\text{old}} - m_{\text{new}}}$ when a new block raises the max.)

**Red flags:**

- `np.exp(Z) / np.exp(Z).sum()`: no max shift, or a sum over the whole matrix instead of per row.
- `np.log(softmax(Z) + 1e-9)` as the "stability fix".
- Forgets the $1/N$, or builds a $C \times C$ Jacobian per example in the backward pass.

#### Q38.4 — Xavier and He initialisation, and inverted dropout
`Level: Foundations` · `Type: Coding` · `Time: ~25 min`

**Ask:** In NumPy, implement:

```text
def xavier_uniform(fan_in, fan_out, rng):   # -> W: (fan_in, fan_out)
def xavier_normal(fan_in, fan_out, rng):    # -> W: (fan_in, fan_out)
def he_normal(fan_in, fan_out, rng):        # -> W: (fan_in, fan_out), for ReLU layers

class Dropout:                              # p = probability of DROPPING a unit, 0 <= p < 1
    def __init__(self, p, rng): ...
    def train(self): ...                    # switch to training mode
    def eval(self): ...                     # switch to inference mode
    def forward(self, x): ...               # any shape
    def backward(self, dout): ...
```

Explain where each initialisation variance comes from. Explain why inverted dropout multiplies by $1/(1-p)$ during training, and what changes between train and eval. Demonstrate, by pushing data through a 10-layer network, that the right initialisation keeps the activation scale stable.

**Listen for:**

- Derives $\text{Var}(z) = n_{\text{in}}\,\text{Var}(W)\,\mathbb{E}[h^2]$, then gets $1/n_{\text{in}}$ for linear or tanh layers, $2/(n_{\text{in}}+n_{\text{out}})$ as Glorot's forward/backward compromise, and $2/n_{\text{in}}$ for ReLU because ReLU zeroes half the signal.
- Gets the uniform bound right: $U(-a, a)$ has variance $a^2/3$, so $a = \sqrt{6/(n_{\text{in}}+n_{\text{out}})}$.
- Inverted dropout keeps the expected activation unchanged in training, so eval is the identity and inference needs no rescaling.
- The backward pass reuses the same mask, and eval mode uses no mask and no scaling.
- Tests the empirical drop fraction, the preserved mean, eval as identity, and activation scale across depth.

<details markdown="1">
<summary>Model answer</summary>

**Approach: variance preservation.** Consider a layer $z_j = \sum_{i=1}^{n_{\text{in}}} h_i W_{ij}$, where $h$ is the input from the previous layer and $n_{\text{in}}$ its width (the fan-in). Assume the weights are independent and zero-mean, and independent of $h$. Then:

$$
\text{Var}(z_j) = n_{\text{in}}\,\text{Var}(W)\,\mathbb{E}[h^2]
$$

To keep the signal the same size through many layers, pick $\text{Var}(W)$ so the right-hand side does not shrink or grow from layer to layer.

- **Linear or tanh layers.** Tanh is roughly the identity near 0, so $\mathbb{E}[h^2] \approx \text{Var}(z_{\text{prev}})$. That needs $\text{Var}(W) = 1/n_{\text{in}}$. The backward pass multiplies gradients by $W^\top$, and preserving gradient variance needs $1/n_{\text{out}}$. Glorot and Bengio average the two: $\text{Var}(W) = 2/(n_{\text{in}}+n_{\text{out}})$. That is **Xavier normal**. For **Xavier uniform**, use $U(-a, a)$ with $a = \sqrt{6/(n_{\text{in}}+n_{\text{out}})}$, because $\text{Var}(U(-a,a)) = a^2/3$.
- **ReLU layers.** If $z$ is symmetric around 0, then $\mathbb{E}[\text{relu}(z)^2] = \tfrac12 \text{Var}(z)$. ReLU throws away half the second moment, so double the weight variance to compensate: $\text{Var}(W) = 2/n_{\text{in}}$. That is **He (Kaiming) initialisation**.

With the wrong scale, the second moment changes by a constant factor $r$ at every layer, so after $L$ layers it has changed by $r^L$. Xavier on ReLU has $r = 1/2$, so 10 layers shrink the signal about 1000×. Standard deviation 0.01 on width 128 has $r \approx 0.0064$, so the signal effectively vanishes. Gradients shrink or blow up the same way.

**Approach: inverted dropout.** In training, keep each unit independently with probability $1-p$ and scale the survivors by $1/(1-p)$: $\text{out} = x \odot m$, where $m_i = \mathbb{1}[u_i \ge p]/(1-p)$ and $u_i \sim U[0,1)$. Then $\mathbb{E}[\text{out}_i] = (1-p)\cdot x_i/(1-p) = x_i$. The next layer sees inputs of the same expected size in training and at test time. In eval mode, dropout is the identity: no mask, no scaling, deterministic. The alternative, "vanilla" dropout, does no scaling in training and multiplies by $(1-p)$ at inference. That puts a dropout-specific step into the serving path, which is easy to forget. The backward pass is $\text{dx} = \text{dout} \odot m$, using the *same* mask as the forward pass.

```python
import numpy as np

def xavier_uniform(fan_in, fan_out, rng):
    a = np.sqrt(6.0 / (fan_in + fan_out))                 # Var(U(-a, a)) = a^2 / 3
    return rng.uniform(-a, a, size=(fan_in, fan_out))

def xavier_normal(fan_in, fan_out, rng):
    return rng.normal(0.0, np.sqrt(2.0 / (fan_in + fan_out)), size=(fan_in, fan_out))

def he_normal(fan_in, fan_out, rng):
    return rng.normal(0.0, np.sqrt(2.0 / fan_in), size=(fan_in, fan_out))

def deep_forward(init, act, rng, width=128, depth=10, batch=32):
    """Push N(0, 1) inputs through `depth` square layers; return E[h^2] after each layer."""
    h = rng.normal(size=(batch, width))
    moments = []
    for _ in range(depth):
        h = act(h @ init(width, width, rng))
        moments.append(np.mean(h ** 2))
    return moments

class Dropout:
    def __init__(self, p, rng):
        if not 0.0 <= p < 1.0:
            raise ValueError("p (drop probability) must be in [0, 1)")
        self.p, self.rng, self.training, self.mask = p, rng, True, None

    def train(self):
        self.training = True
        return self

    def eval(self):
        self.training = False
        return self

    def forward(self, x):
        if not self.training or self.p == 0.0:
            self.mask = None
            return x                                       # eval: identity, no rescale
        keep = self.rng.random(x.shape) >= self.p          # P(keep) = 1 - p
        self.mask = keep / (1.0 - self.p)                  # inverted scaling, float array
        return x * self.mask

    def backward(self, dout):
        return dout if self.mask is None else dout * self.mask

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    assert np.isclose(xavier_uniform(300, 200, rng).var(), 2.0 / 500, rtol=0.05)
    assert np.isclose(xavier_normal(300, 200, rng).var(), 2.0 / 500, rtol=0.05)
    assert np.isclose(he_normal(300, 200, rng).var(), 2.0 / 300, rtol=0.05)

    relu = lambda z: np.maximum(z, 0.0)
    ident = lambda z: z
    tiny = lambda i, o, r: r.normal(0.0, 0.01, size=(i, o))
    he_relu = deep_forward(he_normal, relu, rng)
    xav_relu = deep_forward(xavier_normal, relu, rng)
    xav_lin = deep_forward(xavier_normal, ident, rng)
    tiny_relu = deep_forward(tiny, relu, rng)
    assert 0.25 < he_relu[-1] < 4.0          # stays O(1) after 10 ReLU layers
    assert xav_relu[-1] < 0.01               # halves every layer: about 2^-10
    assert 0.25 < xav_lin[-1] < 4.0          # Xavier is right for linear/tanh-like layers
    assert tiny_relu[-1] < 1e-20             # vanishes

    p, n = 0.3, 200_000
    drop = Dropout(p, rng)
    x = np.ones(n)
    out = drop.forward(x)
    assert abs(np.mean(out == 0.0) - p) < 0.01
    assert abs(out.mean() - 1.0) < 0.01                     # expectation preserved
    assert np.allclose(out[out != 0], 1.0 / (1.0 - p))
    g = drop.backward(np.full(n, 2.0))
    assert np.array_equal(g == 0, out == 0)                 # same mask in backward

    xs, u = rng.normal(size=50), rng.normal(size=50)        # finite-diff check, mask fixed
    d2 = Dropout(0.5, rng); d2.forward(xs)
    f = lambda z: np.sum(u * z * d2.mask)
    num = np.array([(f(xs + 1e-6 * e) - f(xs - 1e-6 * e)) / 2e-6 for e in np.eye(50)])
    assert np.allclose(d2.backward(u), num, atol=1e-6)

    drop.eval()
    assert np.array_equal(drop.forward(x), x) and np.array_equal(drop.backward(x), x)
    try:
        Dropout(1.0, rng)
        raise AssertionError("p = 1 should be rejected")
    except ValueError:
        pass
    print("init + dropout: all tests passed;", "He/ReLU E[h^2] after 10 layers =", round(he_relu[-1], 3))
```

**Why it works / walkthrough.**

- `deep_forward` measures $\mathbb{E}[h^2]$, the second moment, rather than the variance. ReLU outputs are not zero-mean, and the derivation is about $\mathbb{E}[h^2]$. With He init the value stays around 1, give or take finite-width noise. With Xavier and ReLU it halves every layer. With standard deviation 0.01 it collapses to about $10^{-22}$.
- `keep / (1.0 - self.p)`: dividing a boolean array promotes it to float. Kept entries become $1/(1-p)$ and dropped entries 0. The mask is cached because the backward pass is a multiply by the same Jacobian, which is diagonal.
- `p` is the *drop* probability, as in PyTorch's `nn.Dropout(p)`. TensorFlow 1 used `keep_prob`. Mixing the two conventions is a real bug that silently turns 10% dropout into 90%.
- The `ValueError` guards $p = 1$, which would divide by zero. In `eval()` the method returns `x` unchanged, so serving is deterministic and costs nothing.
- Dropout preserves the mean but *not* the variance: $\text{Var}(\text{out}_i) = x_i^2\,p/(1-p)$. That is why the statistics seen in training and inference differ, which matters when dropout comes just before BatchNorm.

**Complexity.** Initialisation costs $O(n_{\text{in}} n_{\text{out}})$. Dropout forward and backward cost $O(|x|)$ time, and $O(|x|)$ memory for the mask. That can be cut to 1 bit per element, or to zero by storing only the RNG seed and regenerating the mask in the backward pass.

**Testing it.** Check the empirical weight variance against the formula, within a few percent at this size. Check the activation second moment across 10 layers for He, Xavier and a too-small scale. Check the dropout zero fraction is about $p$ and the output mean is about the input mean. Check the backward pass uses the identical mask, eval is the identity, and $p = 0$ and $p = 1$ are handled.

</details>

**Follow-ups:**

- *With BatchNorm or LayerNorm, or with residual connections, does initialisation still matter?* (Less for the forward scale, because normalisation fixes it. But residual branches add variance at every block, so very deep residual networks scale the last layer of each branch by $1/\sqrt{L}$, or initialise it to zero, as in Fixup, T-Fixup and the GPT-2 residual scaling.)
- *Why do Transformers use smaller initialisations, such as standard deviation 0.02, and what does muP change?* (Width-dependent scaling: muP sets per-layer initialisation and learning-rate multipliers so hyperparameters tuned on a small model transfer to a wide one.)
- *Dropout in an LLM pre-training run, or in a recommender with embedding tables: yes or no?* (Large-data LLM pre-training usually uses dropout 0, because it does not overfit in one epoch and dropout costs quality per FLOP. Fine-tuning and small-data settings still benefit. For embeddings, feature-level or embedding dropout helps with sparse IDs.)
- *What goes wrong if someone forgets `model.eval()` at serving time?* (Predictions become random and noisier, and BatchNorm uses batch statistics. Discuss a test that asserts determinism: two forward passes on the same input must be identical in eval mode.)

**Red flags:**

- Scales by $(1-p)$ instead of $1/(1-p)$ during training, or applies dropout or its scaling at inference.
- Generates a fresh mask in the backward pass, or cannot explain why the same mask must be reused.
- Quotes "use He for ReLU" with no variance argument, or confuses fan-in with fan-out in the $2/n$ formula.

#### Q38.5 — Learning-rate schedules: warmup + cosine, and warmup-stable-decay
`Level: Foundations` · `Type: Coding` · `Time: ~15 min`

**Ask:** Write the learning-rate schedule used by most transformer training runs as a pure function of the step number (no state, no framework):

```python
def warmup_cosine_lr(step: int, max_lr: float, min_lr: float,
                     warmup_steps: int, total_steps: int) -> float: ...
```

- `step` is 0-indexed. For the first `warmup_steps` steps the rate rises linearly and reaches `max_lr` at step `warmup_steps - 1`.
- From `warmup_steps` to `total_steps` it follows a half cosine from `max_lr` down to `min_lr` (the floor).
- After `total_steps` it stays at `min_lr`.
- Reject invalid arguments with `ValueError`.

Then implement the warmup-stable-decay (WSD) variant: warmup, a long constant phase at `max_lr`, then a short decay over the last `decay_steps` steps (linear, cosine or "1-sqrt" shape):

```python
def wsd_lr(step, max_lr, min_lr, warmup_steps, decay_steps, total_steps, shape="linear") -> float: ...
```

**Listen for:**

- The correct cosine formula, with progress normalised to $[0, 1]$ over the decay phase only (not over the whole run).
- Explicit off-by-one decisions: the first step should not have a learning rate of exactly 0, and the curve should be continuous where the phases meet.
- Edge cases handled: `warmup_steps = 0`, `warmup_steps == total_steps`, steps past the end.
- Tests that check the key points of the curve (peak, midpoint, floor, monotonic phases) rather than eyeballing a plot.
- Can explain why warmup exists and why WSD is popular.

<details markdown="1">
<summary>Model answer</summary>

**Approach.** Split the step axis into phases and write each phase as a simple formula. Let $\eta_{\max}$ be `max_lr`, $\eta_{\min}$ the floor, $W$ the warmup length, $T$ the total number of steps and $s$ the current step.

- **Warmup** ($s < W$): $\eta(s) = \eta_{\max} \cdot (s+1)/W$. Using $s+1$ means step 0 already gets a small positive rate (with $s/W$ the first update would be wasted) and step $W-1$ reaches exactly $\eta_{\max}$.
- **Cosine decay** ($W \le s < T$): let $p = (s - W)/(T - W)$ be the fraction of the decay phase completed, in $[0, 1)$. Then

$$
\eta(s) = \eta_{\min} + \tfrac12 (\eta_{\max} - \eta_{\min}) \bigl(1 + \cos(\pi p)\bigr).
$$

  At $p=0$ the cosine is 1, so $\eta = \eta_{\max}$; at $p = 0.5$ it is 0, giving the midpoint $(\eta_{\max} + \eta_{\min})/2$; as $p \to 1$ it approaches $-1$, so $\eta \to \eta_{\min}$.
- **After the end** ($s \ge T$): return $\eta_{\min}$, so a run that goes a few steps over budget does not wrap around the cosine and start rising again.

WSD keeps the same warmup, holds $\eta_{\max}$ until $T - D$ (where $D$ is `decay_steps`), then decays with $p = (s - (T - D))/D$ and a shape factor $f(p)$ that goes from 1 to 0: linear $1-p$, cosine $\tfrac12(1+\cos \pi p)$, or $1 - \sqrt{p}$. The rate is $\eta_{\min} + (\eta_{\max} - \eta_{\min}) f(p)$.

```python
import math


def warmup_cosine_lr(step, max_lr, min_lr, warmup_steps, total_steps):
    """Linear warmup to max_lr, then cosine decay to min_lr at total_steps; min_lr afterwards.

    step is 0-indexed (the step about to be taken). Warmup reaches max_lr at step warmup_steps - 1.
    """
    if not (0 <= warmup_steps <= total_steps) or not (0 <= min_lr <= max_lr):
        raise ValueError("need 0 <= warmup_steps <= total_steps and 0 <= min_lr <= max_lr")
    if step < 0:
        raise ValueError("step must be >= 0")
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step >= total_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)  # in [0, 1)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def wsd_lr(step, max_lr, min_lr, warmup_steps, decay_steps, total_steps, shape="linear"):
    """Warmup-stable-decay: linear warmup, constant max_lr, then a short decay to min_lr.

    The decay phase occupies the last decay_steps steps before total_steps.
    shape: "linear", "cosine" or "1-sqrt".
    """
    if not (0 <= warmup_steps <= total_steps - decay_steps) or decay_steps < 0:
        raise ValueError("need warmup_steps + decay_steps <= total_steps")
    if not (0 <= min_lr <= max_lr) or step < 0:
        raise ValueError("bad min_lr/max_lr or negative step")
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    decay_start = total_steps - decay_steps
    if step < decay_start:
        return max_lr                                      # stable phase
    if step >= total_steps:
        return min_lr
    p = (step - decay_start) / decay_steps                 # in [0, 1)
    if shape == "linear":
        frac = 1.0 - p
    elif shape == "cosine":
        frac = 0.5 * (1.0 + math.cos(math.pi * p))
    elif shape == "1-sqrt":
        frac = 1.0 - math.sqrt(p)
    else:
        raise ValueError(f"unknown shape {shape!r}")
    return min_lr + (max_lr - min_lr) * frac


if __name__ == "__main__":
    close = lambda a, b: abs(a - b) < 1e-12
    M, m, W, T = 3e-4, 3e-5, 100, 1000
    lrs = [warmup_cosine_lr(s, M, m, W, T) for s in range(T + 50)]
    assert close(lrs[0], M / W) and close(lrs[W - 1], M)              # warmup end hits the peak
    assert all(a < b for a, b in zip(lrs[:W - 1], lrs[1:W]))          # strictly rising warmup
    assert close(lrs[W], M)                                           # cosine starts at the peak
    assert all(a >= b for a, b in zip(lrs[W:T], lrs[W + 1:T + 1]))    # non-increasing decay
    assert close(lrs[W + (T - W) // 2], (M + m) / 2)                  # cosine midpoint
    assert all(close(x, m) for x in lrs[T:])                          # floor after the end
    assert close(lrs[T - 1], m + 0.5 * (M - m) * (1 + math.cos(math.pi * (T - 1 - W) / (T - W))))
    assert min(lrs[W:]) >= m and max(lrs) <= M      # warmup may start below the floor
    # edge cases: no warmup; warmup == total
    assert close(warmup_cosine_lr(0, M, m, 0, T), M)
    assert close(warmup_cosine_lr(9, M, m, 10, 10), M) and close(warmup_cosine_lr(10, M, m, 10, 10), m)
    for bad in [(0, M, m, 20, 10), (0, m, M, 0, 10), (-1, M, m, 0, 10)]:
        try:
            warmup_cosine_lr(*bad); raise AssertionError("expected ValueError")
        except ValueError:
            pass

    # WSD
    D = 200
    for shape in ("linear", "cosine", "1-sqrt"):
        w = [wsd_lr(s, M, m, W, D, T, shape) for s in range(T + 10)]
        assert close(w[W - 1], M) and all(close(x, M) for x in w[W:T - D + 1])
        assert all(a >= b for a, b in zip(w[T - D:T], w[T - D + 1:T + 1]))
        assert all(close(x, m) for x in w[T:])
    assert close(wsd_lr(T - D // 2, M, m, W, D, T, "linear"), (M + m) / 2)
    assert close(wsd_lr(T - D + D // 4, M, m, W, D, T, "1-sqrt"), m + (M - m) * 0.5)
    print("all lr schedule tests passed")
```

**Why it works / walkthrough.**

- `max(1, total_steps - warmup_steps)` protects against division by zero when warmup fills the whole run; in that case the cosine branch is never reached anyway, but the guard keeps the function total.
- The checks `step < warmup_steps` and `step >= total_steps` come before the cosine, so `progress` is always in $[0, 1)$ and the cosine never "comes back up".
- Continuity at the join: the last warmup step gives $\eta_{\max}$ and the first cosine step ($p = 0$) also gives $\eta_{\max}$, so there is a flat step at the peak rather than a jump.
- The function is pure: the same `step` always gives the same rate. That makes resuming from a checkpoint trivial (just restore the step counter) and makes the schedule easy to test.
- Warmup may start below the floor (`max_lr / warmup_steps` can be smaller than `min_lr`); that is intended, and the test checks the floor only after warmup.

**Complexity.** $O(1)$ time and memory per call.

**Testing it.** The self-test checks the start of warmup, the peak at step $W-1$, strict increase during warmup, non-increasing decay, the exact cosine midpoint, the floor after $T$, edge cases ($W=0$, $W=T$) and invalid arguments. For WSD it checks the flat stable phase, monotone decay for all three shapes, and the analytic midpoints: linear decay is halfway at $p = 0.5$, and 1-sqrt is halfway at $p = 0.25$.

</details>

**Follow-ups:**

- Why warm up at all? *(At initialisation, Adam's second-moment estimates are noisy and the loss surface is sharp; large early steps can blow up activations or cause loss spikes, especially in post-LN transformers. Warmup lets the statistics settle and the model move into a flatter region before taking full-size steps.)*
- Why has WSD become popular for LLM pre-training? *(The stable phase does not depend on the total budget, so you can branch off checkpoints and run a short decay to get a finished model at any length, continue training from the pre-decay checkpoint with more data, and run scaling-law sweeps without retraining for each budget. Cosine fixes $T$ in advance.)*
- How should the schedule change if you double the global batch size? *(Fewer steps for the same tokens, so rescale `warmup_steps` and `total_steps` in steps, or define the schedule in tokens; the peak rate often grows with batch size, roughly linearly for SGD and closer to square-root for Adam, up to a critical batch size.)*
- In a real training loop, where does this function sit? *(Called once per optimiser step, on the global step counter, with the result written into each parameter group's `lr` and possibly scaled per group; with gradient accumulation the step counter counts optimiser steps, not micro-batches.)*

**Red flags:**

- Normalising cosine progress by `total_steps` instead of `total_steps - warmup_steps`, so the decay never reaches the floor.
- No handling past `total_steps`, so the cosine wraps around and the rate rises again.
- Unable to say what the warmup protects against.

#### Q38.6 — Classification metrics from scratch
`Level: Foundations` · `Type: Coding` · `Time: ~25 min`

**Ask:** Without any libraries, implement:

- `confusion_matrix(y_true, y_pred, labels)` returning a square list of counts, rows for true labels and columns for predictions.
- `precision_recall_f1(y_true, y_pred, positive=1)` for binary classification.
- `macro_micro_f1(y_true, y_pred, labels)` for multi-class classification.
- `roc_curve(y_true, scores)` returning false-positive-rate and true-positive-rate points, and `auc_trapezoid(fpr, tpr)`.

Handle division by zero and tied scores correctly, and show how you would test the AUC.

**Listen for:**

- Clear definitions of true positives, false positives and false negatives before coding.
- Guarding against division by zero (a class that is never predicted).
- Knowing that micro-F1 equals accuracy for single-label multi-class data, and when macro-F1 is the better report.
- Grouping tied scores in the ROC sweep, and testing AUC against the pairwise definition.

<details markdown="1">
<summary>Model answer</summary>

**Approach.** Every metric here is built from four counts. For a chosen positive class, a **true positive** (TP) is a positive example predicted positive, a **false positive** (FP) is a negative predicted positive, and a **false negative** (FN) is a positive predicted negative. Then:

$$
\text{precision} = \frac{TP}{TP + FP}, \qquad \text{recall} = \frac{TP}{TP + FN}, \qquad F_1 = \frac{2 \cdot \text{precision} \cdot \text{recall}}{\text{precision} + \text{recall}}
$$

Precision answers "of everything I flagged, how much was right?"; recall answers "of everything I should have flagged, how much did I find?". $F_1$ is their harmonic mean, which is low if either is low.

For several classes there are two ways to average. **Macro-F1** computes $F_1$ per class and takes the plain mean, so every class counts equally, including rare ones. **Micro-F1** pools TP, FP and FN over all classes first. In single-label multi-class data, every mistake is simultaneously a false positive for the predicted class and a false negative for the true class, so micro-precision, micro-recall and micro-F1 all equal accuracy.

The **ROC curve** plots the true-positive rate against the false-positive rate as the decision threshold sweeps from high to low. Its area (AUC) equals the probability that a randomly chosen positive scores higher than a randomly chosen negative, with ties counting one half. That identity gives an independent reference to test against.

```python
from collections import Counter


def confusion_matrix(y_true, y_pred, labels):
    """counts[t][p] = number of examples with true label t predicted as p."""
    index = {label: i for i, label in enumerate(labels)}
    counts = [[0] * len(labels) for _ in labels]
    for t, p in zip(y_true, y_pred):
        counts[index[t]][index[p]] += 1
    return counts


def safe_div(a, b):
    return a / b if b else 0.0


def precision_recall_f1(y_true, y_pred, positive=1):
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == positive and p == positive)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t != positive and p == positive)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == positive and p != positive)
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)
    return precision, recall, f1


def macro_micro_f1(y_true, y_pred, labels):
    per_class = [precision_recall_f1(y_true, y_pred, positive=c)[2] for c in labels]
    macro = sum(per_class) / len(labels)
    # Micro-averaging pools TP, FP and FN over classes. For single-label
    # multi-class data every error is one FP and one FN, so micro-F1 = accuracy.
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    fp = fn = len(y_true) - tp
    micro_p, micro_r = safe_div(tp, tp + fp), safe_div(tp, tp + fn)
    micro = safe_div(2 * micro_p * micro_r, micro_p + micro_r)
    return macro, micro


def roc_curve(y_true, scores):
    """Return (fpr, tpr) points, sweeping the threshold from high to low.

    Examples with tied scores are added together, so ties produce one diagonal
    step instead of an arbitrary staircase that depends on input order.
    """
    pos = sum(y_true)
    neg = len(y_true) - pos
    if pos == 0 or neg == 0:
        raise ValueError("ROC needs at least one positive and one negative")
    by_score = Counter()
    pos_at = Counter()
    for y, s in zip(y_true, scores):
        by_score[s] += 1
        pos_at[s] += y
    fpr, tpr = [0.0], [0.0]
    tp = fp = 0
    for s in sorted(by_score, reverse=True):
        tp += pos_at[s]
        fp += by_score[s] - pos_at[s]
        tpr.append(tp / pos)
        fpr.append(fp / neg)
    return fpr, tpr


def auc_trapezoid(fpr, tpr):
    return sum((fpr[i] - fpr[i - 1]) * (tpr[i] + tpr[i - 1]) / 2 for i in range(1, len(fpr)))


def auc_pairwise(y_true, scores):
    """Reference: probability a random positive outscores a random negative (ties count 0.5)."""
    pos = [s for y, s in zip(y_true, scores) if y == 1]
    neg = [s for y, s in zip(y_true, scores) if y == 0]
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


if __name__ == "__main__":
    import random

    y_true = [1, 0, 1, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 0, 1, 1, 0, 1, 0]
    assert confusion_matrix(y_true, y_pred, [0, 1]) == [[3, 1], [1, 3]]
    p, r, f = precision_recall_f1(y_true, y_pred)
    assert (p, r) == (0.75, 0.75) and abs(f - 0.75) < 1e-12

    yt = ["cat", "dog", "bird", "cat", "dog", "cat"]
    yp = ["cat", "cat", "bird", "cat", "dog", "dog"]
    macro, micro = macro_micro_f1(yt, yp, ["cat", "dog", "bird"])
    assert abs(micro - 4 / 6) < 1e-12  # equals accuracy
    assert abs(macro - (2 / 3 + 1 / 2 + 1.0) / 3) < 1e-12

    # Tied scores: the trapezoid AUC must match the pairwise definition.
    random.seed(0)
    for _ in range(200):
        n = random.randint(2, 30)
        y = [random.randint(0, 1) for _ in range(n)]
        if len(set(y)) < 2:
            continue
        s = [random.choice([0.1, 0.2, 0.3, 0.5, 0.9]) for _ in range(n)]
        fpr, tpr = roc_curve(y, s)
        assert abs(auc_trapezoid(fpr, tpr) - auc_pairwise(y, s)) < 1e-12
    print("metrics: all tests passed")
```

**Why it works / walkthrough.**

- `safe_div` returns 0 when a denominator is 0. A class that is never predicted has undefined precision; reporting 0 (and saying so) is the usual convention, and it is what scikit-learn does by default with a warning.
- The ROC sweep sorts *distinct* scores from high to low and moves all examples at a score together. Processing tied examples one by one would draw a staircase whose shape depends on their input order, and the area would be wrong. Adding them together draws a single diagonal segment, and the trapezoid under that segment is exactly the "ties count one half" rule.
- The test compares the trapezoid AUC with the pairwise definition on 200 random datasets with many ties. Agreement to $10^{-12}$ is strong evidence that the tie handling is right.

**Complexity.** The confusion matrix and the F1 scores are $O(N)$. The ROC curve is $O(N \log N)$ for sorting the distinct scores. The pairwise reference is $O(N_{+} N_{-})$ and is only for testing.

**Testing it.** Hand-check a small confusion matrix; check micro-F1 against accuracy; compare the ROC AUC with the pairwise definition on random data with ties; check that a perfect scorer gives AUC 1, a reversed one 0, and constant scores 0.5.

</details>

**Follow-ups:**

- When would you report macro-F1 rather than micro-F1? *(When rare classes matter as much as common ones; micro-F1 is dominated by frequent classes.)*
- Positives are 0.1% of the data. Is ROC AUC a good metric? *(It can look excellent while precision is poor; the precision-recall curve and its area are more informative under heavy imbalance.)*
- How would you compute AUC over a billion examples that do not fit in memory? *(Bucket scores into a fixed histogram of positives and negatives per bucket, possibly per shard, then sum; the error is bounded by the bucket width.)*
- How does this relate to GAUC in recommendation? *(Compute AUC per user and average weighted by impressions, which removes between-user differences in base rate; see [Chapter 11](./11_ctr_prediction.md).)*

**Red flags:**

- Dividing by zero, or silently returning NaN, for a class that is never predicted.
- Breaking ties in the ROC sweep by input order.
- Claiming micro-F1 and macro-F1 are the same for multi-class data.

### Depth

#### Q38.7 — Two-layer neural network with a hand-written backward pass
`Level: Senior` · `Type: Coding` · `Time: ~40 min`

**Ask:** Build a Linear → ReLU → Linear → softmax classifier in NumPy, with no autograd, and train it with mini-batch SGD on a 3-class 2-D spiral dataset. A linear model cannot fit it.

```text
def init_params(D, H, C, rng):                  # -> {"W1": (D, H), "b1": (H,), "W2": (H, C), "b2": (C,)}
def loss_and_grads(params, X, y, reg=0.0):      # X: (N, D), y: (N,) ints -> (loss, grads with same keys/shapes)
def train(X, y, H=64, lr=1.0, reg=1e-4, batch_size=32, epochs=300, seed=0)  # -> (params, loss_history)
def predict(params, X):                         # -> (N,) class ids
```

The loss is mean cross-entropy plus $\frac{\lambda}{2}(\lVert W_1\rVert^2 + \lVert W_2 \rVert^2)$. The self-test must include a finite-difference gradient check on every parameter and reach more than 90% training accuracy.

**Listen for:**

- Annotates shapes on every line of the forward and backward pass. Each gradient has the same shape as its parameter.
- Bias gradients sum over the batch axis. The ReLU backward masks on the *pre-activation* `z1 > 0`.
- Reuses the fused softmax-cross-entropy gradient $(P - Y)/N$ instead of chaining a separate softmax Jacobian.
- Writes a gradient check with relative error, in float64, on a tiny network, and knows why ReLU kinks can make it fail spuriously.
- Mini-batch loop with reshuffling every epoch, sensible initialisation, and tracks loss and accuracy.

<details markdown="1">
<summary>Model answer</summary>

**Approach.** Forward pass for a batch $X$ of shape $(N, D)$, with $D$ input features, $H$ hidden units and $C$ classes:

$$
z_1 = XW_1 + b_1,\quad a_1 = \max(z_1, 0),\quad z_2 = a_1 W_2 + b_2,\quad L = \frac1N\sum_n -\log \text{softmax}(z_2)_{n, y_n} + \frac{\lambda}{2}\left(\lVert W_1\rVert^2 + \lVert W_2\rVert^2\right)
$$

$z_1$ and $a_1$ have shape $(N, H)$. $z_2$, the logits, has shape $(N, C)$. $\lambda$ is the L2 strength, applied to weights only. Cache $X$, $z_1$ and $a_1$ for the backward pass.

**Backward pass.** Go in reverse and write $dV$ for $\partial L/\partial V$. From the previous exercise, $dz_2 = (P - Y)/N$, with shape $(N, C)$. A linear layer $z = aW + b$ has three gradients. $dW = a^\top dz$ sums the outer products over the batch: $(H, N)(N, C) \to (H, C)$. $db = \sum_n dz_n$, a sum over axis 0, because $b$ was broadcast to every row. $da = dz\,W^\top$ sends the gradient back to the input: $(N, C)(C, H) \to (N, H)$. ReLU passes the gradient through where its input was positive and blocks it elsewhere: $dz_1 = da_1 \odot \mathbb{1}[z_1 > 0]$. Then the first linear layer repeats the same three rules. L2 adds $\lambda W$ to each weight gradient.

**Training.** Each epoch, shuffle the indices, cut them into batches of size $B$, and update every parameter with $\theta \leftarrow \theta - \eta\, d\theta$, where $\eta$ is the learning rate. Initialise $W_1$ with He scaling, $\mathcal{N}(0, 2/D)$, because it feeds a ReLU. Initialise $W_2$ with $\mathcal{N}(0, 1/H)$ and biases with zeros. The spiral data has 3 arms of 100 points each. A linear softmax tops out around 50% on it. A hidden layer of 64 ReLUs gets above 95%.

```python
import numpy as np

def make_spirals(n_per_class=100, n_classes=3, noise=0.2, rng=None):
    rng = rng if rng is not None else np.random.default_rng(0)
    N = n_per_class * n_classes
    X, y = np.zeros((N, 2)), np.zeros(N, dtype=int)
    for c in range(n_classes):
        r = np.linspace(0.0, 1.0, n_per_class)                    # radius
        t = 4.0 * c + 4.0 * r + rng.normal(scale=noise, size=n_per_class)  # angle
        sl = slice(c * n_per_class, (c + 1) * n_per_class)
        X[sl] = np.c_[r * np.sin(t), r * np.cos(t)]
        y[sl] = c
    return X, y

def init_params(D, H, C, rng):
    return {"W1": rng.normal(0.0, np.sqrt(2.0 / D), size=(D, H)),   # He: feeds a ReLU
            "b1": np.zeros(H),
            "W2": rng.normal(0.0, np.sqrt(1.0 / H), size=(H, C)),
            "b2": np.zeros(C)}

def forward(params, X):
    z1 = X @ params["W1"] + params["b1"]                  # (N, H)
    a1 = np.maximum(z1, 0.0)                              # (N, H)
    z2 = a1 @ params["W2"] + params["b2"]                 # (N, C) logits
    return z2, (X, z1, a1)

def loss_and_grads(params, X, y, reg=0.0):
    N = X.shape[0]
    logits, (X, z1, a1) = forward(params, X)
    shifted = logits - logits.max(axis=1, keepdims=True)
    logp = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))   # (N, C)
    loss = -logp[np.arange(N), y].mean()
    loss += 0.5 * reg * (np.sum(params["W1"] ** 2) + np.sum(params["W2"] ** 2))

    dz2 = np.exp(logp)                                    # P, (N, C)
    dz2[np.arange(N), y] -= 1.0
    dz2 /= N                                              # (P - Y) / N
    grads = {"W2": a1.T @ dz2 + reg * params["W2"],       # (H, N)(N, C) -> (H, C)
             "b2": dz2.sum(axis=0)}                       # (C,)
    da1 = dz2 @ params["W2"].T                            # (N, C)(C, H) -> (N, H)
    dz1 = da1 * (z1 > 0)                                  # ReLU gate on the pre-activation
    grads["W1"] = X.T @ dz1 + reg * params["W1"]          # (D, N)(N, H) -> (D, H)
    grads["b1"] = dz1.sum(axis=0)                         # (H,)
    return loss, grads

def predict(params, X):
    return forward(params, X)[0].argmax(axis=1)

def train(X, y, H=64, lr=1.0, reg=1e-4, batch_size=32, epochs=300, seed=0):
    rng = np.random.default_rng(seed)
    params = init_params(X.shape[1], H, int(y.max()) + 1, rng)
    N, history = X.shape[0], []
    for _ in range(epochs):
        perm = rng.permutation(N)                         # reshuffle every epoch
        for s in range(0, N, batch_size):
            idx = perm[s:s + batch_size]
            _, grads = loss_and_grads(params, X[idx], y[idx], reg)
            for k in params:
                params[k] -= lr * grads[k]
        history.append(loss_and_grads(params, X, y, reg)[0])
    return params, history

def grad_check(rng, h=1e-5, reg=1e-2):
    D, H, C, N = 2, 5, 3, 4                               # tiny net, float64
    params = init_params(D, H, C, rng)
    params["b1"] += 0.1                                   # nudge pre-activations away from the ReLU kink
    X, y = rng.normal(size=(N, D)), rng.integers(0, C, size=N)
    _, grads = loss_and_grads(params, X, y, reg)
    worst = 0.0
    for k, P in params.items():
        for idx in np.ndindex(*P.shape):
            old = P[idx]
            P[idx] = old + h; lp, _ = loss_and_grads(params, X, y, reg)
            P[idx] = old - h; lm, _ = loss_and_grads(params, X, y, reg)
            P[idx] = old
            num, ana = (lp - lm) / (2 * h), grads[k][idx]
            worst = max(worst, abs(num - ana) / max(1e-8, abs(num) + abs(ana)))
    return worst

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    assert grad_check(rng) < 1e-6

    X, y = make_spirals(rng=rng)
    params, hist = train(X, y)
    acc = np.mean(predict(params, X) == y)
    assert hist[-1] < hist[0] and acc > 0.9, (hist[0], hist[-1], acc)
    print(f"2-layer net: grad check ok, final loss {hist[-1]:.3f}, train acc {acc:.3f}")
```

**Why it works / walkthrough.**

- `dz2 /= N` happens once, at the top of the backward pass. Every later gradient inherits the $1/N$ through the chain rule. Dividing again in `dW1` is a common bug, and the gradient check catches it.
- `b2: dz2.sum(axis=0)`: in the forward pass the bias was broadcast from $(C,)$ to $(N, C)$. The backward of a broadcast is a sum over the broadcast axis. Using `mean` instead would double-count the $1/N$.
- `dz1 = da1 * (z1 > 0)` uses the cached pre-activation. Masking on `a1 > 0` gives the same result for ReLU, but not for other activations, so get the habit right.
- `a1.T @ dz2`: both the shapes and the meaning are right. Each weight $W_{2,hc}$ collects the gradient from every example in proportion to how active hidden unit $h$ was.
- In the gradient check, relative error is scale-free. Expect about $10^{-7}$ or better in float64 with $h = 10^{-5}$. If a pre-activation lies within $h$ of 0, the centred difference straddles the kink and can show a large error that is not a bug. Hence the tiny network, the bias nudge, and the habit of checking the maximum over all parameters. Run the check with `reg > 0` so the L2 terms are tested too.
- Learning rate 1.0 is large but fine here: inputs are in $[-1, 1]$ and the loss is averaged. With unnormalised inputs it would diverge.

**Complexity.** Forward and backward cost $O(N(DH + HC))$ time per batch. Memory is $O(N H)$ for cached activations, plus $O(DH + HC)$ for parameters and gradients. One epoch costs $O(N_{\text{total}}(DH + HC))$. The gradient check costs $2P$ forward passes for $P$ parameters, so run it only on a tiny network.

**Testing it.** (1) Gradient check, with relative error below $10^{-6}$ on all four tensors. (2) Overfit a tiny batch, for example 10 points, to about zero loss: this catches sign and update bugs quickly. (3) The initial loss should be close to $\log C \approx 1.10$ for small logits. (4) Training accuracy above 90%, and above a linear baseline. (5) Check the training curve decreases, and add a held-out spiral draw to see generalisation.

</details>

**Follow-ups:**

- *Add momentum or Adam, and learning-rate decay. What changes in the update loop?* (Keep a velocity, or first and second moments, per parameter with the same shapes. Adam needs bias correction. Decoupled weight decay as in AdamW differs from L2 in the loss.)
- *Make it $L$ layers deep with modular `Linear` and `ReLU` objects that each have `forward` and `backward`.* (Each layer caches its input and returns `d_input`. This leads to autograd as a tape of vector-Jacobian products, and to activation memory growing with depth. Activation checkpointing trades compute for memory.)
- *Training loss is NaN after 200 steps. Debug it.* (Look for a learning rate that is too high, a missing max-shift, or exploding logits. Log gradient norms per layer. Use gradient clipping, a lower learning rate, or better initialisation. Check for dead ReLUs: the fraction of `z1 > 0` per unit.)
- *Scale this to 1B examples on 64 GPUs.* (Data-parallel all-reduce of gradients. The effective batch grows, so scale the learning rate linearly with warmup. Use mixed precision with loss scaling, and shard parameters and optimiser state as in ZeRO or FSDP once the model no longer fits.)

**Red flags:**

- Gradient shapes do not match parameter shapes, for example `db` with shape `(N, H)`, or a transposed `dW`, and the candidate "fixes" it by reshaping until it runs.
- No gradient check, or a check that uses absolute error with a loose threshold, or runs in float32.
- Applies the ReLU derivative to the post-activation of a non-ReLU unit, or forgets the bias gradients altogether.

#### Q38.8 — Optimisers from scratch: SGD with momentum, Adam, AdamW
`Level: Senior` · `Type: Coding` · `Time: ~30 min`

**Ask:** Implement three optimisers in NumPy as classes. Each takes `params`, a list of float arrays of any shapes, in its constructor and exposes `step(grads)`, where `grads` is a list of arrays with the same shapes as `params`. `step` must update the parameter arrays **in place** (the model holds references to them).

```text
class SGD:   def __init__(self, params, lr=0.01, momentum=0.0, nesterov=False, weight_decay=0.0): ...
class Adam:  def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0): ...
class AdamW: def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01): ...
```

Adam must use bias correction. AdamW must use decoupled weight decay. Then show on the quadratic $f(x) = \tfrac12 \sum_i a_i (x_i - c_i)^2$ with $a = (1, 10, 100)$ that every optimiser converges to $c$. Add Nesterov momentum as a follow-up once plain momentum works.

**Listen for:**

- One state array per parameter (velocity, first and second moments), created with `zeros_like`, and in-place updates so the caller's arrays actually change.
- Bias correction explained, not just typed: $m_0 = 0$ makes the early averages too small, and dividing by $1 - \beta^t$ fixes it.
- A clear statement of the difference between Adam + L2 (decay goes through the adaptive denominator) and AdamW (decay applied directly to the weights).
- A test: hand-computed first steps plus a convergence check, ideally on an ill-conditioned problem where momentum visibly helps.
- Awareness that the learning rate that is stable depends on the curvature and on the method.

<details markdown="1">
<summary>Model answer</summary>

**Approach.** Every optimiser here follows the same pattern: keep some running state per parameter, and on each `step` turn the current gradient $g_t$ (same shape as the parameter $\theta$) into an update. With learning rate $\eta$:

- **SGD with momentum** keeps a velocity $v$, a running sum of past gradients that decays by the momentum factor $\mu$ (typically 0.9): $v_t = \mu v_{t-1} + g_t$, then $\theta_t = \theta_{t-1} - \eta v_t$. Along directions where gradients keep pointing the same way, steps build up to about $1/(1-\mu)$ times the plain step; along directions where they flip sign, they cancel. **Nesterov** "looks ahead": it uses $\theta_t = \theta_{t-1} - \eta (g_t + \mu v_t)$, which is the form PyTorch uses and is equivalent to evaluating the gradient at the extrapolated point.
- **Adam** keeps an exponential moving average of the gradient, $m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t$, and of its elementwise square, $v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2$. Both start at zero, so early on they are biased towards zero. After $t$ steps of a constant gradient $g$, $m_t = (1-\beta_1^t) g$, so we divide it out: $\hat m_t = m_t / (1-\beta_1^t)$ and $\hat v_t = v_t / (1-\beta_2^t)$. The update is

$$
\theta_t = \theta_{t-1} - \eta \, \frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon}.
$$

  Each coordinate is scaled by its own recent gradient size, so the step is roughly $\eta$ per coordinate whatever the gradient scale. $\epsilon$ (e.g. $10^{-8}$) avoids dividing by zero.
- **AdamW.** Classic L2 regularisation adds $\lambda \theta$ to the gradient. Inside Adam that term is then divided by $\sqrt{\hat v}$, so weights with large gradients are barely decayed and the regularisation strength is tangled with the adaptive scaling. AdamW (Loshchilov and Hutter) instead applies the decay directly: $\theta \leftarrow \theta - \eta \lambda \theta$, and then the normal Adam step computed from the raw gradient. Here $\lambda$ is `weight_decay`.

```python
import numpy as np


class SGD:
    """SGD with optional momentum, Nesterov and (coupled, L2-style) weight decay."""

    def __init__(self, params, lr=0.01, momentum=0.0, nesterov=False, weight_decay=0.0):
        self.params = params                        # list of float arrays, updated in place
        self.lr, self.mu, self.nesterov, self.wd = lr, momentum, nesterov, weight_decay
        self.v = [np.zeros_like(p) for p in params]  # velocity, same shape as each param

    def step(self, grads):
        for p, g, v in zip(self.params, grads, self.v):
            g = g + self.wd * p                     # new array: caller's grad is untouched
            v *= self.mu
            v += g                                  # v_t = mu * v_{t-1} + g_t
            d = g + self.mu * v if self.nesterov else v
            p -= self.lr * d


class Adam:
    """Adam with bias correction. decoupled=False adds L2 to the gradient (Adam + L2)."""

    decoupled = False

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        self.params, self.lr, self.betas, self.eps, self.wd = params, lr, betas, eps, weight_decay
        self.m = [np.zeros_like(p) for p in params]  # first moment (mean of g)
        self.v = [np.zeros_like(p) for p in params]  # second moment (mean of g^2)
        self.t = 0

    def step(self, grads):
        self.t += 1
        b1, b2 = self.betas
        bc1, bc2 = 1 - b1 ** self.t, 1 - b2 ** self.t
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            if self.wd and not self.decoupled:
                g = g + self.wd * p                 # L2: decay goes through the adaptive scaling
            m *= b1
            m += (1 - b1) * g
            v *= b2
            v += (1 - b2) * g * g
            m_hat, v_hat = m / bc1, v / bc2
            if self.wd and self.decoupled:
                p -= self.lr * self.wd * p          # AdamW: shrink weights directly
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


class AdamW(Adam):
    decoupled = True

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        super().__init__(params, lr, betas, eps, weight_decay)


if __name__ == "__main__":
    # Hand-checked single steps
    x = np.array([1.0]); o = SGD([x], lr=0.1, momentum=0.9)
    o.step([np.array([2.0])]); assert np.isclose(x[0], 0.8)
    o.step([np.array([2.0])]); assert np.isclose(x[0], 0.8 - 0.1 * 3.8)
    x = np.array([1.0]); SGD([x], lr=0.1, momentum=0.9, nesterov=True).step([np.array([2.0])])
    assert np.isclose(x[0], 1 - 0.1 * (2 + 0.9 * 2))
    x = np.array([1.0, 1.0]); Adam([x], lr=0.1).step([np.array([5.0, -0.001])])
    assert np.allclose(x, [0.9, 1.1], atol=1e-4)   # first Adam step ~ lr * sign(g)
    x = np.array([2.0]); AdamW([x], lr=0.1, weight_decay=0.5).step([np.array([0.0])])
    assert np.isclose(x[0], 2.0 * (1 - 0.05))       # zero grad: pure decoupled decay

    # Ill-conditioned quadratic f(x) = 0.5 * sum_i a_i (x_i - c_i)^2, condition number 100
    a, c = np.array([1.0, 10.0, 100.0]), np.array([1.0, -2.0, 3.0])

    def run(make, steps):
        x = np.zeros(3)
        opt = make([x])
        for _ in range(steps):
            opt.step([a * (x - c)])                 # gradient of f
        return np.linalg.norm(x - c)

    d_sgd = run(lambda p: SGD(p, lr=0.01), 1000)
    d_mom = run(lambda p: SGD(p, lr=0.01, momentum=0.9), 1000)
    d_nag = run(lambda p: SGD(p, lr=0.01, momentum=0.9, nesterov=True), 1000)
    d_adam = run(lambda p: Adam(p, lr=0.05), 2000)
    d_adamw = run(lambda p: AdamW(p, lr=0.05, weight_decay=0.0), 2000)
    for d in (d_sgd, d_mom, d_nag, d_adam, d_adamw):
        assert d < 1e-3, d
    assert d_mom < d_sgd
    print("all optimiser tests passed")
```

**Why it works / walkthrough.**

- `v *= self.mu; v += g` updates the state array in place, so the list `self.v` keeps pointing at the live state. Writing `v = self.mu * v + g` would rebind the loop variable and silently lose the momentum.
- `g = g + self.wd * p` deliberately creates a **new** array. Writing `g += ...` would mutate the caller's gradient buffer, a nasty bug if the gradients are reused for logging or clipping.
- `p -= ...` is in place. `p = p - ...` would leave the model's weights untouched; this is the most common bug in this exercise.
- The first Adam step test shows the effect of bias correction: with $m_1 = 0.1 g$ and $v_1 = 0.001 g^2$, the corrected ratio is $g / |g| = \pm 1$, so both coordinates move by $\eta = 0.1$ even though their gradients differ by a factor of 5,000. Without correction the first step would be $0.1 g / \sqrt{0.001 g^2} \approx 3.2$ times too large.
- In AdamW the decay uses the value of `p` before the Adam step, matching PyTorch's `p.mul_(1 - lr * wd)` followed by the adaptive step.

On the quadratic, the gradient is $a \odot (x - c)$ and the curvature ranges from 1 to 100 (condition number 100). With $\eta = 0.01$, the pure-Python twin of this code needed about 1,375 steps for plain SGD to get within $10^{-6}$ of $c$, 278 with momentum, 207 with Nesterov, and 292 for Adam with $\eta = 0.05$. Plain SGD is limited by the flattest direction ($a=1$ shrinks the error by only 1% per step), while momentum effectively raises the step along it.

**Complexity.** Per step: $O(P)$ time for $P$ total parameters. Extra memory: $P$ floats for SGD with momentum, $2P$ for Adam and AdamW (often the largest single memory cost in LLM training, because the moments are kept in fp32).

**Testing it.**

- Hand-compute one or two steps for each method (done in the self-test above), including a zero-gradient AdamW step that must equal pure decay $\theta (1 - \eta\lambda)$.
- Convergence on an ill-conditioned quadratic, and check that momentum beats plain SGD there.
- Compare to `torch.optim.SGD/Adam/AdamW` on the same seeded gradients for 10 steps; values should match to about $10^{-6}$.
- Edge case: an AdamW run with $\lambda > 0$ must converge to a point shrunk towards zero, not to $c$.

</details>

**Follow-ups:**

- With $\eta = 0.015$ on this quadratic, heavy-ball momentum still converges but Nesterov diverges. Why? *(On a quadratic with curvature $a$, heavy ball is stable when $\eta a < 2(1+\mu)$, Nesterov only when $\eta a < 2(1+\mu)/(1+2\mu)$; with $\mu = 0.9$ and $a = 100$ that is 3.8 versus about 1.36, and $\eta a = 1.5$ sits between them. The method changes the stable learning-rate range.)*
- Why does $\epsilon$ matter in practice, and why do LLM recipes often use $\beta_2 = 0.95$ rather than 0.999? *(Tiny $\hat v$ for rarely-updated parameters, e.g. embedding rows, makes $\epsilon$ set the step size; a lower $\beta_2$ lets $v$ react faster to gradient spikes and reduces loss spikes.)*
- Should weight decay apply to biases, LayerNorm gains and embeddings? How would you support that? *(Usually not on biases and norm gains; support parameter groups, each with its own `lr` and `weight_decay`.)*
- Adam's state is $2P$ fp32 floats. For a 70B-parameter model, how do you fit it? *(About 560 GB of moments alone; shard optimiser state across data-parallel ranks as in ZeRO-1/FSDP, or use 8-bit or factored moments as in 8-bit Adam or Adafactor.)*

**Red flags:**

- Rebinding instead of updating in place (`p = p - lr * g`), so nothing changes, or mutating the caller's gradient.
- Forgetting bias correction, or using one global step counter incorrectly (incrementing `t` once per parameter instead of once per `step`).
- Describing AdamW as "Adam with L2" or being unable to say why the two differ.

#### Q38.9 — Batch normalisation: forward, backward and running statistics
`Level: Senior` · `Type: Coding` · `Time: ~30 min`

**Ask:** Implement batch normalisation for a fully connected layer in NumPy.

```text
class BatchNorm1d:
    def __init__(self, D, eps=1e-5, momentum=0.1): ...
    def forward(self, x):    # x: (N, D) -> y: (N, D); uses self.training
    def backward(self, dy):  # dy: (N, D) -> dx: (N, D); also sets self.dgamma, self.dbeta: (D,)
```

- In training mode, normalise each feature with the mean and variance of the current batch, then apply a learnable scale $\gamma$ and shift $\beta$ (both shape `(D,)`). Update running estimates of the mean and variance with momentum.
- In inference mode, use the running estimates instead, so the output for one example does not depend on the rest of the batch.
- Implement `backward` for training mode in vectorised form and derive the compact formula. Verify it with a finite-difference gradient check.

**Listen for:**

- Statistics over axis 0 (the batch), per feature, with correct broadcasting of `(D,)` against `(N, D)`.
- Clear separation of training and inference behaviour, and running statistics that are updated only in training.
- A backward pass that accounts for $x$ influencing the output through the mean and variance too, not only directly (the "three terms").
- A gradient check, with running statistics frozen while probing.
- Knows the biased/unbiased variance detail and the problems with small batches.

<details markdown="1">
<summary>Model answer</summary>

**Approach.** For a batch $x$ of shape $(N, D)$, work feature by feature (column by column). For feature $j$:

$$
\mu_j = \frac1N \sum_i x_{ij}, \qquad \sigma_j^2 = \frac1N \sum_i (x_{ij} - \mu_j)^2, \qquad \hat x_{ij} = \frac{x_{ij} - \mu_j}{\sqrt{\sigma_j^2 + \epsilon}}, \qquad y_{ij} = \gamma_j \hat x_{ij} + \beta_j .
$$

$\epsilon$ (e.g. $10^{-5}$) keeps the division safe when a feature is constant in the batch. $\gamma$ and $\beta$ let the network undo the normalisation if that helps. During training we also keep running averages, $\text{running} \leftarrow (1-m)\,\text{running} + m \cdot \text{batch stat}$ with momentum $m = 0.1$ (PyTorch's convention: $m$ is the weight on the new value). PyTorch stores the unbiased variance, $\sigma^2 \cdot N/(N-1)$, in the running estimate but normalises with the biased one; we do the same. At inference, $\hat x$ uses the running mean and variance, so BN becomes a fixed per-feature affine map.

**Deriving the backward.** Write $s_j = 1/\sqrt{\sigma_j^2 + \epsilon}$ and $g_{ij} = \partial L / \partial \hat x_{ij} = \gamma_j \, dy_{ij}$. Work with one feature and drop $j$. Each $x_i$ affects every $\hat x_k$ in three ways: directly, through $\mu$ and through $\sigma^2$. Using $\partial \mu / \partial x_i = 1/N$ and $\partial \sigma^2 / \partial x_i = 2(x_i - \mu)/N$:

$$
\frac{\partial \hat x_k}{\partial x_i} = s\Bigl(\delta_{ki} - \frac1N\Bigr) - \frac{s}{N}\, \hat x_k \hat x_i ,
$$

where $\delta_{ki}$ is 1 if $k = i$ and 0 otherwise. Summing over $k$ with weights $g_k$ gives the compact formula

$$
\frac{\partial L}{\partial x_i} = \frac{s}{N}\Bigl( N g_i - \sum_k g_k - \hat x_i \sum_k g_k \hat x_k \Bigr).
$$

The parameter gradients are simpler: $\partial L/\partial \gamma_j = \sum_i dy_{ij} \hat x_{ij}$ and $\partial L/\partial \beta_j = \sum_i dy_{ij}$.

```python
import numpy as np


class BatchNorm1d:
    """Batch normalisation over the batch axis for inputs of shape (N, D)."""

    def __init__(self, D, eps=1e-5, momentum=0.1):
        self.eps, self.momentum = eps, momentum
        self.gamma, self.beta = np.ones(D), np.zeros(D)          # learnable scale and shift, (D,)
        self.running_mean, self.running_var = np.zeros(D), np.ones(D)
        self.training = True

    def forward(self, x):                                        # x: (N, D)
        if self.training:
            N = x.shape[0]
            mu = x.mean(axis=0)                                  # (D,)
            var = x.var(axis=0)                                  # (D,) biased: divides by N
            m = self.momentum
            self.running_mean = (1 - m) * self.running_mean + m * mu
            self.running_var = (1 - m) * self.running_var + m * var * N / (N - 1)  # unbiased
            inv_std = 1.0 / np.sqrt(var + self.eps)              # (D,)
            x_hat = (x - mu) * inv_std                           # (N, D)
            self.cache = (x_hat, inv_std)
        else:
            x_hat = (x - self.running_mean) / np.sqrt(self.running_var + self.eps)
        return self.gamma * x_hat + self.beta                    # (N, D)

    def backward(self, dy):                                      # dy: (N, D), training mode only
        x_hat, inv_std = self.cache
        N = dy.shape[0]
        self.dgamma = (dy * x_hat).sum(axis=0)                   # (D,)
        self.dbeta = dy.sum(axis=0)                              # (D,)
        dx_hat = dy * self.gamma                                 # (N, D)
        return inv_std / N * (N * dx_hat
                              - dx_hat.sum(axis=0)
                              - x_hat * (dx_hat * x_hat).sum(axis=0))


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    N, D = 6, 4
    x = rng.normal(2.0, 3.0, size=(N, D))
    w = rng.normal(size=(N, D))                                  # loss = sum(w * y), so dy = w
    bn = BatchNorm1d(D)
    bn.gamma, bn.beta = rng.normal(1, 0.5, D), rng.normal(0, 0.5, D)

    def loss():
        saved = bn.running_mean.copy(), bn.running_var.copy()
        out = (w * bn.forward(x)).sum()
        bn.running_mean, bn.running_var = saved                  # keep stats fixed during the check
        return out

    bn.forward(x)
    x_hat = bn.cache[0]
    assert np.allclose(x_hat.mean(0), 0) and np.allclose(x_hat.var(0), 1, atol=1e-4)
    dx = bn.backward(w)

    def num_grad(arr, h=1e-6):                                   # central differences, in place
        g = np.zeros_like(arr)
        for idx in np.ndindex(arr.shape):
            old = arr[idx]
            arr[idx] = old + h; lp = loss()
            arr[idx] = old - h; lm = loss()
            arr[idx] = old
            g[idx] = (lp - lm) / (2 * h)
        return g

    for analytic, numeric in ((dx, num_grad(x)), (bn.dgamma, num_grad(bn.gamma)),
                              (bn.dbeta, num_grad(bn.beta))):
        assert np.allclose(analytic, numeric, rtol=1e-5, atol=1e-7)
    assert np.allclose(dx.sum(axis=0), 0)                        # shift invariance per feature

    bn2 = BatchNorm1d(1)
    for _ in range(500):
        bn2.forward(rng.normal(5.0, 2.0, size=(32, 1)))
    assert abs(bn2.running_mean[0] - 5) < 0.3 and abs(bn2.running_var[0] - 4) < 0.6
    bn2.training = False
    out = bn2.forward(np.array([[5.0], [7.0]]))
    assert abs(out[0, 0]) < 0.2 and abs(out[1, 0] - 1) < 0.2
    assert np.isclose(bn2.forward(np.array([[7.0]]))[0, 0], out[1, 0])  # batch of 1 at inference
    print("all batchnorm tests passed")
```

**Why it works / walkthrough.**

- **The three terms in `backward`.** `N * dx_hat` is the direct path (as if $\mu$ and $\sigma$ were constants). `- dx_hat.sum(axis=0)` is the path through the mean: moving one input moves the mean, which shifts every normalised value. `- x_hat * (dx_hat * x_hat).sum(axis=0)` is the path through the variance: moving one input changes the spread, which rescales every normalised value in proportion to $\hat x$. In other words, the gradient is the upstream gradient with its mean and its component along $\hat x$ removed, then scaled by $1/\sigma$.
- **Built-in sanity check.** Adding a constant to a whole column of $x$ does not change the output, so $\sum_i \partial L/\partial x_{ij}$ must be 0. The test asserts this.
- **Shapes.** Every `.sum(axis=0)` gives a `(D,)` vector that broadcasts back over `(N, D)`. No `keepdims` is needed because the reduced axis is the leading one; for `(N, C, H, W)` convolutions you reduce over `(0, 2, 3)` and must keep dims.
- **Caching.** Only `x_hat` and `inv_std` are cached; they are all the backward needs. Recomputing from `x` is also fine.
- **Gradient check.** `loss()` saves and restores the running statistics because every training-mode forward updates them; otherwise the probe changes state between the $+h$ and $-h$ evaluations. (The loss itself does not depend on them in training mode, but a check should not leave side effects.)

**Complexity.** Forward and backward are $O(ND)$ time. Extra memory is $O(ND)$ for the cached $\hat x$ plus $O(D)$ for statistics and parameters.

**Testing it.**

- Central-difference gradient check on $x$, $\gamma$ and $\beta$ with a random linear loss $L = \sum w \odot y$. A pure-Python twin of this code passed with a maximum relative error of about $2 \times 10^{-8}$.
- After the forward, each column of $\hat x$ has mean 0 and variance about 1.
- Running statistics on draws from $\mathcal N(5, 2^2)$ converge near mean 5 and variance 4; inference output for a batch of size 1 equals the same example's output inside a larger batch.
- Compare to `torch.nn.BatchNorm1d` in both modes.

</details>

**Follow-ups:**

- What goes wrong with very small or per-device batches, and what do you do? *(Noisy statistics, and train/inference mismatch; use synchronised BN across devices, GroupNorm or LayerNorm, or batch renormalisation. With batch size 1 in training the variance is 0 and the unbiased correction divides by zero.)*
- In a recommendation model trained on streaming data, where can BN hurt? *(Running statistics lag a shifting distribution; batches built from one user or one request have correlated examples so the batch statistics leak information and differ from serving; at serving time features come from a different distribution than the training mix.)*
- How do you fold BN into the preceding linear layer for inference? *(With $W, b$ before BN: $W' = \gamma s \odot W$ row-wise and $b' = \gamma s (b - \mu_{\text{run}}) + \beta$, with $s = 1/\sqrt{\sigma^2_{\text{run}} + \epsilon}$; one matmul instead of two ops.)*
- Make the backward numerically safer in fp16. *(Compute statistics in fp32, use the two-pass or Welford variance instead of $E[x^2] - E[x]^2$, which can go negative through cancellation.)*

**Red flags:**

- Computing the backward as if $\mu$ and $\sigma$ were constants (only the first term), which fails the gradient check.
- Using batch statistics at inference, or updating running statistics in eval mode.
- Normalising over the wrong axis (per example instead of per feature), which is LayerNorm, not BatchNorm.

#### Q38.10 — Layer normalisation and RMSNorm, and why transformers avoid BatchNorm
`Level: Senior` · `Type: Coding` · `Time: ~25 min`

**Ask:** Implement in NumPy:

```text
class LayerNorm:
    def __init__(self, D, eps=1e-5): ...
    def forward(self, x):    # x: (..., D), e.g. (B, T, D) -> same shape
    def backward(self, dy):  # dy: (..., D) -> dx: (..., D); also sets self.dgamma, self.dbeta: (D,)

def rms_norm(x, gamma, eps=1e-6):  # x: (..., D), gamma: (D,) -> (..., D)
```

LayerNorm normalises each token's feature vector (the last axis) to zero mean and unit variance, then applies a learnable per-feature scale $\gamma$ and shift $\beta$. RMSNorm divides by the root mean square of the features and applies $\gamma$ only. The code must work for any number of leading axes. Verify the backward with a gradient check. Then explain why transformers use LayerNorm or RMSNorm rather than BatchNorm.

**Listen for:**

- Reduction over the last axis with `keepdims=True`, and parameter gradients summed over all the leading axes.
- Recognises that the backward is the BatchNorm formula with the roles of the axes swapped (statistics per row instead of per column), and can still explain the three terms.
- RMSNorm described correctly: no mean subtraction, no $\beta$, $\epsilon$ inside the square root.
- No running statistics and the same behaviour in training and inference.
- A concrete answer to "why not BatchNorm" that mentions variable-length sequences and padding, small per-device batches, autoregressive decoding, and the train/inference mismatch.

<details markdown="1">
<summary>Model answer</summary>

**Approach.** Take one row $x \in \mathbb R^D$ (one token's hidden vector; every other axis is just "more rows"). LayerNorm computes

$$
\mu = \frac1D \sum_{j=1}^{D} x_j, \qquad \sigma^2 = \frac1D \sum_{j=1}^{D} (x_j - \mu)^2, \qquad \hat x_j = \frac{x_j - \mu}{\sqrt{\sigma^2 + \epsilon}}, \qquad y_j = \gamma_j \hat x_j + \beta_j .
$$

The statistics are per row, so each token is normalised on its own: no batch statistics, nothing to track for inference. The backward has the same structure as BatchNorm's, but the sums run over the $D$ features of a row instead of over the batch. With $g_j = \gamma_j \, \partial L/\partial y_j$ and $s = 1/\sqrt{\sigma^2 + \epsilon}$:

$$
\frac{\partial L}{\partial x_j} = \frac{s}{D}\Bigl( D g_j - \sum_k g_k - \hat x_j \sum_k g_k \hat x_k \Bigr),
$$

and $\partial L/\partial \gamma_j = \sum_{\text{rows}} \frac{\partial L}{\partial y_j}\, \hat x_j$, $\partial L/\partial \beta_j = \sum_{\text{rows}} \frac{\partial L}{\partial y_j}$, summed over every leading axis (batch and time).

RMSNorm (used in LLaMA, Mistral, Gemma and many others) drops the centring and the bias:

$$
\text{RMS}(x) = \sqrt{\frac1D \sum_j x_j^2 + \epsilon}, \qquad y_j = \gamma_j \frac{x_j}{\text{RMS}(x)} .
$$

It is cheaper (one reduction instead of two, no $\beta$) and in practice works as well as LayerNorm in transformers.

```python
import numpy as np


class LayerNorm:
    """Normalise over the last axis of x with shape (..., D), e.g. (B, T, D)."""

    def __init__(self, D, eps=1e-5):
        self.eps = eps
        self.gamma, self.beta = np.ones(D), np.zeros(D)              # (D,)

    def forward(self, x):                                            # x: (..., D)
        mu = x.mean(axis=-1, keepdims=True)                          # (..., 1)
        var = x.var(axis=-1, keepdims=True)                          # (..., 1) biased
        inv_std = 1.0 / np.sqrt(var + self.eps)                      # (..., 1)
        x_hat = (x - mu) * inv_std                                   # (..., D)
        self.cache = (x_hat, inv_std)
        return self.gamma * x_hat + self.beta

    def backward(self, dy):                                          # dy: (..., D)
        x_hat, inv_std = self.cache
        D = dy.shape[-1]
        lead = tuple(range(dy.ndim - 1))                             # all axes except the last
        self.dgamma = (dy * x_hat).sum(axis=lead)                    # (D,)
        self.dbeta = dy.sum(axis=lead)                               # (D,)
        g = dy * self.gamma                                          # dL/dx_hat, (..., D)
        return inv_std / D * (D * g
                              - g.sum(axis=-1, keepdims=True)
                              - x_hat * (g * x_hat).sum(axis=-1, keepdims=True))


def rms_norm(x, gamma, eps=1e-6):
    """RMSNorm over the last axis: no mean subtraction, no bias. x: (..., D), gamma: (D,)."""
    rms = np.sqrt((x * x).mean(axis=-1, keepdims=True) + eps)       # (..., 1)
    return x / rms * gamma


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    B, T, D = 2, 3, 5
    x = rng.normal(1.0, 2.0, size=(B, T, D))
    w = rng.normal(size=(B, T, D))                                   # loss = sum(w * y)
    ln = LayerNorm(D)
    ln.gamma, ln.beta = rng.normal(1, 0.5, D), rng.normal(0, 0.5, D)
    loss = lambda: (w * ln.forward(x)).sum()

    y = ln.forward(x)
    x_hat = ln.cache[0]
    assert np.allclose(x_hat.mean(-1), 0) and np.allclose(x_hat.var(-1), 1, atol=1e-4)
    dx = ln.backward(w)

    def num_grad(arr, h=1e-6):
        g = np.zeros_like(arr)
        for idx in np.ndindex(arr.shape):
            old = arr[idx]
            arr[idx] = old + h; lp = loss()
            arr[idx] = old - h; lm = loss()
            arr[idx] = old
            g[idx] = (lp - lm) / (2 * h)
        return g

    for analytic, numeric in ((dx, num_grad(x)), (ln.dgamma, num_grad(ln.gamma)),
                              (ln.dbeta, num_grad(ln.beta))):
        assert np.allclose(analytic, numeric, rtol=1e-5, atol=1e-7)
    assert np.allclose(dx.sum(-1), 0)                                # shift invariance per row
    assert np.allclose(ln.forward(x[:1, :1]), y[:1, :1])             # no dependence on the batch
    assert np.allclose(ln.forward(3.0 * x + 7.0), y, atol=1e-4)      # shift and scale invariant

    z = rms_norm(x, np.ones(D))
    assert np.allclose(np.sqrt((z ** 2).mean(-1)), 1, atol=1e-5)
    assert np.allclose(rms_norm(4.0 * x, np.ones(D)), z, atol=1e-5)  # scale invariant
    assert not np.allclose(rms_norm(x + 5.0, np.ones(D)), z)         # not shift invariant
    assert np.all(rms_norm(np.zeros((1, D)), np.ones(D)) == 0)
    print("all layernorm/rmsnorm tests passed")
```

**Why it works / walkthrough.**

- `keepdims=True` makes `mu`, `var` and `inv_std` shape `(..., 1)`, so they broadcast across the $D$ features of their own row. Without it, `x.mean(-1)` has shape `(B, T)`, and `x - mu` either fails or, in the 2-D case where $N = D$, broadcasts along the wrong axis and silently gives nonsense.
- `lead = tuple(range(dy.ndim - 1))` sums the $\gamma$ and $\beta$ gradients over batch and time, because the same parameters are used at every position.
- The three backward terms mean the same as in BatchNorm: the direct path, the path through the row mean (remove the mean of $g$), and the path through the row variance (remove the component of $g$ along $\hat x$). As a check, each row of `dx` sums to 0, because adding a constant to a whole row does not change LayerNorm's output.
- RMSNorm is invariant to rescaling a row ($x \to c x$ with $c > 0$) but not to shifting it; the tests check both, plus the all-zeros row, where $\epsilon$ prevents a 0/0.

**Why transformers use LayerNorm/RMSNorm instead of BatchNorm.**

- **Variable-length sequences and padding.** BatchNorm's statistics would mix real tokens with padding and mix positions across sequences of different lengths; you would need masking, and the statistics would change with how the batch was packed.
- **Autoregressive decoding.** At inference an LLM processes one new token at a time, often batch size 1, with a KV cache. A per-token normalisation behaves exactly the same in training and generation. BatchNorm would have to rely on running statistics, giving a train/inference mismatch, and in training it would let information flow between sequences in the same batch (and between positions), which breaks the clean causal setup.
- **Small, sharded batches.** Large models run with a few sequences per device. Per-device batch statistics are noisy, and synchronising them across devices at every layer costs communication.
- **Stability.** In pre-LN transformers a normalisation at the start of each residual branch keeps activations at a controlled scale no matter what the rest of the batch looks like, which is a large part of why deep transformers train stably.

**Complexity.** Forward and backward are $O(\text{rows} \times D)$ time; extra memory is the cached $\hat x$ (same size as $x$) plus one scalar per row. RMSNorm forward is $O(\text{rows} \times D)$ with one reduction per row.

**Testing it.**

- Central-difference gradient check on $x$, $\gamma$ and $\beta$ with a 3-D input. A pure-Python twin of this code passed with a maximum relative error of about $3 \times 10^{-9}$.
- Each row of $\hat x$ has mean 0 and variance about 1; one row normalised on its own gives the same output as inside the batch; output is unchanged by $x \to 3x + 7$.
- RMSNorm output has unit RMS when $\gamma = 1$, is unchanged by $x \to 4x$, and does change under $x \to x + 5$.
- Compare to `torch.nn.LayerNorm(D)` and `torch.nn.RMSNorm(D)` on random input.

</details>

**Follow-ups:**

- Derive the RMSNorm backward. *(With $r = \text{RMS}(x)$ and $g_j = \gamma_j\, \partial L/\partial y_j$: $\partial L/\partial x_j = \frac1r \bigl(g_j - \frac{x_j}{D r^2} \sum_k g_k x_k\bigr)$; only two terms, because there is no mean.)*
- Pre-LN versus post-LN: where does the norm go and why does it matter? *(Post-LN, as in the original transformer, normalises after the residual add and needs careful warmup; pre-LN normalises the branch input, keeps a clean identity path, and trains more stably at depth, usually with a final norm before the output head.)*
- How would you write a fast LayerNorm kernel for long rows in fp16/bf16? *(One thread block per row, compute statistics in fp32 with a single-pass Welford or two-pass reduction, fuse the residual add and the affine, and save only mean and inverse std for the backward; recompute $\hat x$.)*
- In a ranking model with tabular features, would you still pick LayerNorm? *(Often BatchNorm or per-feature normalisation suits dense tabular features better, since statistics per feature across examples are meaningful; LayerNorm across heterogeneous features mixes unrelated scales. In feature-interaction towers and sequence encoders of user histories, LayerNorm is common.)*

**Red flags:**

- Reducing without `keepdims` and broadcasting across the wrong axis, or normalising across the batch (which is BatchNorm).
- Keeping running statistics for LayerNorm, or saying it behaves differently at inference.
- "Transformers use LayerNorm because it is faster" with no mention of sequences, decoding or batch dependence.

#### Q38.11 — A pre-LayerNorm transformer decoder block in PyTorch
`Level: Senior` · `Type: Coding` · `Time: ~30 min`

**Ask:** Implement `DecoderBlock(d_model, n_heads, dropout=0.0)` as a PyTorch `nn.Module`. It maps `x` of shape `(B, T, d_model)` to an output of the same shape and contains:

- **Pre-LayerNorm** residual sub-layers: `x = x + Attn(LN(x))`, then `x = x + MLP(LN(x))`.
- **Multi-head causal self-attention** with a fused QKV projection and an output projection. You may use `F.scaled_dot_product_attention`.
- An **MLP** with hidden size `4 * d_model` and a GELU activation.
- **Dropout** on the attention weights and on each residual branch.

Write a small self-test with shape assertions. Then state the parameter count as a formula in `d_model`.

**Listen for:**

- Correct head reshaping: `(B, T, C) -> (B, h, T, d_head)` with `view` + `transpose`, and `contiguous()` before merging the heads back.
- Causal masking (`is_causal=True`), and attention dropout disabled in eval mode (`dropout_p` must be 0 when not training, because SDPA has no module state).
- Pre-LN placement: LayerNorm on the branch input, not on the residual stream, and why this trains more stably than Post-LN.
- A parameter count of about $12d^2$ per block, independent of the number of heads.
- Tests beyond shapes: causality, comparison with a manual reference and gradient flow.

<details markdown="1">
<summary>Model answer</summary>

**Approach.** A decoder block reads from and writes to a *residual stream* $x \in \mathbb{R}^{B \times T \times d}$, where $B$ is the batch size, $T$ the sequence length and $d$ = `d_model`. Each sub-layer normalises a copy of the stream, transforms it and adds the result back:

$$
x \leftarrow x + \operatorname{Attn}(\operatorname{LN}_1(x)), \qquad x \leftarrow x + \operatorname{MLP}(\operatorname{LN}_2(x))
$$

Because nothing normalises $x$ itself, gradients have an identity path from the output all the way back to the input. That is why Pre-LN stacks train stably without a long learning-rate warm-up. Post-LN puts the LayerNorm *after* the addition, $x \leftarrow \operatorname{LN}(x + f(x))$, and is harder to train when deep.

**Attention.** One linear layer produces $Q$, $K$ and $V$ together (shape $(B, T, 3d)$), which we split. Each is reshaped into $h$ heads of size $d_h = d/h$ and transposed to $(B, h, T, d_h)$, so each head runs attention independently:

$$
\operatorname{head} = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_h}} + M\right) V
$$

Here $M_{ij} = -\infty$ for $j > i$ (future positions) and $0$ otherwise. `F.scaled_dot_product_attention(q, k, v, dropout_p=..., is_causal=True)` computes exactly this, and it picks a fused kernel (FlashAttention or memory-efficient) when one is available. We transpose back to $(B, T, h, d_h)$, merge the heads into $(B, T, d)$ and apply the output projection $W_O$.

**MLP.** Two linear layers, $d \to 4d \to d$, with a GELU in between. This is where most of the parameters and FLOPs are.

```python
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.0, bias=True):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=bias)   # fused Q, K, V
        self.proj = nn.Linear(d_model, d_model, bias=bias)      # output W_O
        self.attn_dropout = dropout
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape                                       # (batch, time, d_model)
        q, k, v = self.qkv(x).split(C, dim=-1)                  # 3 x (B, T, C)
        # (B, T, C) -> (B, T, h, d_head) -> (B, h, T, d_head)
        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.attn_dropout if self.training else 0.0,
            is_causal=True,
        )                                                       # (B, h, T, d_head)
        y = y.transpose(1, 2).contiguous().view(B, T, C)        # concat heads
        return self.resid_dropout(self.proj(y))


class MLP(nn.Module):
    def __init__(self, d_model, expansion=4, dropout=0.0, bias=True):
        super().__init__()
        self.fc = nn.Linear(d_model, expansion * d_model, bias=bias)
        self.act = nn.GELU()
        self.out = nn.Linear(expansion * d_model, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.out(self.act(self.fc(x))))


class DecoderBlock(nn.Module):
    """Pre-LN block: x + Attn(LN(x)), then x + MLP(LN(x))."""

    def __init__(self, d_model, n_heads, dropout=0.0, bias=True):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout, bias)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model, 4, dropout, bias)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))     # residual stream is never normalised
        x = x + self.mlp(self.ln2(x))
        return x


# ---------------- self-test ----------------
if __name__ == "__main__":
    torch.manual_seed(0)
    B, T, d, h = 2, 7, 64, 4
    block = DecoderBlock(d, h, dropout=0.1)
    x = torch.randn(B, T, d)

    # 1) shapes
    block.eval()                                   # disables dropout
    y = block(x)
    assert y.shape == (B, T, d)
    qkv = block.attn.qkv(block.ln1(x))
    assert qkv.shape == (B, T, 3 * d)

    # 2) parameter count: 12 d^2 + 13 d with biases, independent of h
    n_params = sum(p.numel() for p in block.parameters())
    assert n_params == 12 * d * d + 13 * d, n_params

    # 3) causality: changing the last token must not change earlier outputs
    x2 = x.clone()
    x2[:, -1] += 10.0
    y2 = block(x2)
    assert torch.allclose(y[:, :-1], y2[:, :-1], atol=1e-5)
    assert not torch.allclose(y[:, -1], y2[:, -1])

    # 4) SDPA matches an explicit masked-softmax reference
    a = block.attn
    q, k, v = a.qkv(block.ln1(x)).split(d, dim=-1)
    q, k, v = (t.view(B, T, h, d // h).transpose(1, 2) for t in (q, k, v))
    scores = q @ k.transpose(-2, -1) / math.sqrt(d // h)    # (B, h, T, T)
    future = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    weights = scores.masked_fill(future, float("-inf")).softmax(dim=-1)
    ref = (weights @ v).transpose(1, 2).reshape(B, T, d)
    ref = x + a.proj(ref)
    ref = ref + block.mlp(block.ln2(ref))
    assert torch.allclose(ref, y, atol=1e-5)

    # 5) dropout is active in train mode, and gradients reach every parameter
    block.train()
    assert not torch.allclose(block(x), block(x))
    block(x).pow(2).mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for p in block.parameters())
    print("all tests passed;", n_params, "parameters")
```

**Why it works / walkthrough.**

- **`split(C, dim=-1)`** cuts the fused $(B, T, 3C)$ tensor into three $(B, T, C)$ chunks. One matmul with a $d \times 3d$ weight is faster than three separate ones.
- **`view` then `transpose(1, 2)`.** The `view` splits the channel dimension into $(h, d_h)$. That is valid because the last dimension is contiguous. The transpose moves heads next to the batch dimension, so SDPA treats $(B, h)$ as batch dimensions. After the transpose the tensor is no longer contiguous, so we call `.contiguous()` before the final `view` (or use `reshape`).
- **`dropout_p` depends on `self.training`.** SDPA is a function, not a module, so `model.eval()` does not switch it off. Forgetting this gives random outputs at inference time.
- **Parameter count.** QKV has $3d^2 + 3d$ parameters, $W_O$ has $d^2 + d$, the MLP has $4d^2 + 4d$ plus $4d^2 + d$, and the two LayerNorms have $2d$ each (scale and shift). The total is $12d^2 + 13d$, so about $12d^2$. It does not depend on $h$, because heads only partition $d$. For GPT-2 small ($d = 768$, 12 blocks) this gives $7{,}087{,}872$ per block and about 85M for the blocks. Adding the token embeddings ($50{,}257 \times 768$, tied with the output layer), position embeddings ($1{,}024 \times 768$) and the final LayerNorm gives the familiar 124M.

**Complexity.** Per block and per sequence, the linear layers cost about $24\,T d^2$ FLOPs ($2 \times 12 d^2$ per token) and attention costs about $4\,T^2 d$ FLOPs. The $T^2$ term dominates once $T > 6d$ or so. Activation memory is $O(BTd)$ for the stream and MLP, plus $O(BhT^2)$ for the attention weights, unless a fused kernel avoids storing them. Training costs about $6N$ FLOPs per token, where $N$ is the parameter count.

**Testing it.** (1) Check output and intermediate shapes. (2) Check the exact parameter count formula. (3) In `eval()` mode, perturb the last token and check that earlier positions are unchanged (causality). (4) Compare the SDPA path with an explicit `masked_fill(-inf) + softmax` reference. (5) In train mode, check that dropout changes the output and that `backward()` gives finite gradients to every parameter. Also try $T = 1$ and a non-divisible `d_model` (the assertion should fire).

</details>

**Follow-ups:**

- Add a KV cache for autoregressive generation. *(Store the past `k` and `v` as `(B, h, T_past, d_h)` and concatenate the new token's values; the query has length 1, so `is_causal` must be False, because it already sees only the past; memory is $2 \cdot L \cdot B \cdot T \cdot d$ values.)*
- Handle padded batches. *(Combine a key-padding mask with the causal mask in a boolean `attn_mask` where True means "may attend", broadcastable to `(B, h, T, T)`; you cannot also pass `is_causal=True`; watch for fully masked rows that give NaN.)*
- What do modern LLMs change in this block? *(RMSNorm instead of LayerNorm, SwiGLU MLP with hidden size about $\tfrac{8}{3}d$ to keep the parameter count, RoPE in Q and K, no biases, grouped-query attention to shrink the KV cache, and sometimes parallel attention and MLP branches.)*
- At Staff level: how would you initialise and scale this to 100 layers? *(Scale the residual-branch output projections by $1/\sqrt{2L}$ at init; use bf16 with fp32 master weights; activation checkpointing per block; FSDP or tensor parallelism that splits QKV by heads and the MLP by columns then rows.)*

**Red flags:**

- Reshapes `(B, T, C)` straight to `(B, h, T, d_head)` with a single `view`, which mixes tokens and channels silently.
- Normalises the residual stream itself (`x = LN(x + f(x))`) while calling it Pre-LN, or leaves attention dropout on in eval mode.
- Says that more heads means more parameters.

#### Q38.12 — k-means with k-means++ and a k-nearest-neighbours classifier
`Level: Senior` · `Type: Coding` · `Time: ~30 min`

**Ask:** In plain Python, implement `kmeans(points, k)` using Lloyd's algorithm with k-means++ initialisation, a convergence check and sensible handling of empty clusters, returning the centres, the cluster label of each point and the inertia (sum of squared distances to assigned centres). Then implement `knn_predict(train_x, train_y, query, k)` with a majority vote and a deterministic tie-break. Test both on synthetic data.

**Listen for:**

- The two alternating steps of Lloyd's algorithm and why each one can only lower the inertia.
- k-means++ sampling proportional to squared distance, and why it beats uniform random starts.
- An explicit decision for empty clusters, and for ties in the k-NN vote.
- Awareness of cost: $O(N K D)$ per iteration, and of using an ANN index for k-NN at scale.

<details markdown="1">
<summary>Model answer</summary>

**Approach.** k-means looks for $K$ centres $\mu_1, \dots, \mu_K$ that minimise the **inertia**

$$
J = \sum_{i=1}^{N} \lVert x_i - \mu_{c(i)} \rVert^2
$$

where $x_i$ is a point and $c(i)$ is the index of the centre it is assigned to. Lloyd's algorithm alternates two steps. The **assignment step** moves every point to its nearest centre; for fixed centres that is the best possible assignment. The **update step** moves every centre to the mean of its points; for a fixed assignment, the mean is the point that minimises the sum of squared distances. Neither step can increase $J$, so the algorithm converges, though only to a local minimum.

The quality of that local minimum depends heavily on the starting centres. **k-means++** picks the first centre uniformly at random, then picks each next centre with probability proportional to $D(x)^2$, the squared distance from $x$ to the nearest centre chosen so far. Far-away points are likely to become new centres, so the starting centres spread out across the data. Arthur and Vassilvitskii proved that this start is within a factor of $O(\log K)$ of the optimal inertia in expectation.

**k-nearest neighbours** needs no training: to classify a query, find the $k$ training points closest to it and take a majority vote of their labels.

```python
import math
import random
from collections import Counter


def sq_dist(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b))


def kmeans_plus_plus_init(points, k, rng):
    """First centre uniform; each next centre sampled with prob. proportional to D(x)^2."""
    centres = [list(rng.choice(points))]
    d2 = [sq_dist(p, centres[0]) for p in points]
    for _ in range(1, k):
        total = sum(d2)
        if total == 0:  # fewer distinct points than k: reuse a random point
            centres.append(list(rng.choice(points)))
            continue
        r = rng.random() * total
        acc = 0.0
        for p, w in zip(points, d2):
            acc += w
            if acc >= r:
                centres.append(list(p))
                break
        d2 = [min(old, sq_dist(p, centres[-1])) for p, old in zip(points, d2)]
    return centres


def kmeans(points, k, max_iter=100, tol=1e-9, seed=0):
    """Lloyd's algorithm. Returns (centres, labels, inertia)."""
    rng = random.Random(seed)
    centres = kmeans_plus_plus_init(points, k, rng)
    labels = [0] * len(points)
    for _ in range(max_iter):
        # Assignment step: nearest centre for every point.
        labels = [min(range(k), key=lambda j: sq_dist(p, centres[j])) for p in points]
        # Update step: mean of assigned points.
        dim = len(points[0])
        sums = [[0.0] * dim for _ in range(k)]
        counts = [0] * k
        for p, j in zip(points, labels):
            counts[j] += 1
            for d in range(dim):
                sums[j][d] += p[d]
        new_centres = []
        for j in range(k):
            if counts[j] == 0:
                # Empty cluster: re-seed it at the point farthest from its centre.
                far = max(range(len(points)), key=lambda i: sq_dist(points[i], centres[labels[i]]))
                new_centres.append(list(points[far]))
            else:
                new_centres.append([s / counts[j] for s in sums[j]])
        shift = max(sq_dist(a, b) for a, b in zip(centres, new_centres))
        centres = new_centres
        if shift < tol:
            break
    labels = [min(range(k), key=lambda j: sq_dist(p, centres[j])) for p in points]
    inertia = sum(sq_dist(p, centres[j]) for p, j in zip(points, labels))
    return centres, labels, inertia


def knn_predict(train_x, train_y, query, k):
    """Majority vote among the k nearest neighbours.

    Ties in the vote are broken by the smallest total distance, then by label,
    so the result never depends on input order.
    """
    nearest = sorted(range(len(train_x)), key=lambda i: (sq_dist(train_x[i], query), i))[:k]
    votes = Counter(train_y[i] for i in nearest)
    dist_sum = Counter()
    for i in nearest:
        dist_sum[train_y[i]] += math.sqrt(sq_dist(train_x[i], query))
    return min(votes, key=lambda c: (-votes[c], dist_sum[c], str(c)))


if __name__ == "__main__":
    rng = random.Random(1)
    true_centres = [(0, 0), (6, 6), (0, 8)]
    points, truth = [], []
    for c, (cx, cy) in enumerate(true_centres):
        for _ in range(60):
            points.append([cx + rng.gauss(0, 0.7), cy + rng.gauss(0, 0.7)])
            truth.append(c)

    centres, labels, inertia = kmeans(points, k=3, seed=0)
    # Each found centre should sit close to one true centre.
    for tc in true_centres:
        assert min(sq_dist(tc, c) for c in centres) < 0.3
    # Clusters should match the true groups up to relabelling.
    mapping = {}
    for l, t in zip(labels, truth):
        mapping.setdefault(l, Counter())[t] += 1
    purity = sum(c.most_common(1)[0][1] for c in mapping.values()) / len(points)
    assert purity > 0.98
    # k-means is not worse than a random-centre start on inertia.
    assert inertia < sum(sq_dist(p, points[0]) for p in points)

    # Empty-cluster handling: duplicated points, more clusters than distinct values.
    dup = [[1.0, 1.0]] * 5 + [[2.0, 2.0]] * 5
    c2, l2, _ = kmeans(dup, k=3, seed=0)
    assert len(c2) == 3 and len(l2) == 10

    # k-NN on the same data, using the first 40 points of each blob for training.
    train_idx = [i for i in range(len(points)) if i % 60 < 40]
    test_idx = [i for i in range(len(points)) if i % 60 >= 40]
    tx = [points[i] for i in train_idx]
    ty = [truth[i] for i in train_idx]
    acc = sum(knn_predict(tx, ty, points[i], k=5) == truth[i] for i in test_idx) / len(test_idx)
    assert acc > 0.98
    # Tie-break: two votes each, the closer class wins.
    assert knn_predict([[0], [1], [3], [4]], ["a", "a", "b", "b"], [1.4], k=4) == "a"
    print("kmeans and knn: all tests passed")
```

**Why it works / walkthrough.**

- `kmeans_plus_plus_init` keeps `d2`, each point's squared distance to its nearest chosen centre, and updates it with a `min` after each new centre. That makes initialisation $O(N K D)$ rather than recomputing all distances from scratch.
- **Empty clusters** happen when no point is nearest to some centre, for example with duplicated points. Leaving the centre where it is wastes a cluster forever; the code re-seeds it at the point that is currently farthest from its own centre, which is also what reduces inertia the most. The test with duplicated points and $K = 3$ exercises this path.
- **Convergence** is checked by how far the centres moved. Checking whether the labels changed works too; a maximum iteration count is a safety net either way.
- **k-NN ties.** With an even $k$, two classes can receive the same number of votes. The code prefers the class whose neighbours are closer in total, then the label itself, so the answer never depends on the order of the training data. Sorting neighbours by `(distance, index)` also makes ties in distance deterministic.

**Complexity.** Each k-means iteration costs $O(N K D)$ for $N$ points, $K$ centres and $D$ dimensions, and k-means++ costs the same once. Brute-force k-NN costs $O(N D)$ per query plus $O(N \log N)$ for the sort; a heap gives $O(N \log k)$.

**Testing it.** Generate well-separated blobs and check that each true centre has a found centre nearby and that cluster purity is near 1. Test duplicated points to force empty clusters. For k-NN, hold out some points, check accuracy, and write one hand-constructed tie.

</details>

**Follow-ups:**

- How do you choose $K$? *(The elbow in inertia against $K$, silhouette scores, or, most usefully, the downstream metric the clusters feed, such as recall of an IVF index.)*
- Your data has 100 million points. What changes? *(Mini-batch k-means, or sampling for training then assigning all points; parallel assignment; k-means++ is itself sequential, so use the scalable k-means|| variant.)*
- Where does k-means appear in retrieval systems? *(IVF coarse quantisers, product-quantisation codebooks and hierarchical semantic IDs; see [Chapter 7](./07_ann_search_and_vector_indexing.md) and [Chapter 9](./09_generative_retrieval.md).)*
- k-NN over a billion items at 10 ms latency? *(An approximate nearest-neighbour index such as HNSW or IVF-PQ, trading a little recall for orders-of-magnitude speed.)*

**Red flags:**

- Random initialisation with no awareness of k-means++ or of multiple restarts.
- Code that crashes or produces NaN on an empty cluster.
- Claiming k-means finds the global optimum.

#### Q38.13 — Matrix factorisation for recommendations with SGD
`Level: Senior` · `Type: Coding` · `Time: ~30 min`

**Ask:** You are given `(user, item, rating)` triples. In plain Python, implement biased matrix factorisation, predicting $\hat r_{ui} = \mu + b_u + b_i + p_u^\top q_i$, trained with stochastic gradient descent and L2 regularisation. Split the data into training and test sets, report RMSE on both, and compare against a global-mean baseline.

**Listen for:**

- The model written down first, with every term explained (global mean, user bias, item bias, interaction).
- Correct SGD updates, including using the *old* $p_u$ when updating $q_i$.
- Regularisation and a held-out evaluation, with awareness of the train-test gap.
- A sensible view of implicit feedback, which is what most production systems actually have.

<details markdown="1">
<summary>Model answer</summary>

**Approach.** Matrix factorisation explains each rating with a few additive parts:

$$
\hat r_{ui} = \mu + b_u + b_i + p_u^\top q_i
$$

Here $\mu$ is the global average rating, $b_u$ captures how generous user $u$ is compared with average, $b_i$ how well liked item $i$ is, and $p_u, q_i \in \mathbb{R}^k$ are $k$-dimensional vectors for the user's tastes and the item's characteristics. Their dot product models the user-specific interaction. Training minimises squared error on observed ratings plus an L2 penalty that keeps parameters small:

$$
L = \sum_{(u,i) \in \text{train}} \tfrac12 \left(r_{ui} - \hat r_{ui}\right)^2 + \tfrac{\lambda}{2}\left(b_u^2 + b_i^2 + \lVert p_u\rVert^2 + \lVert q_i\rVert^2\right)
$$

For one observed rating with error $e = r_{ui} - \hat r_{ui}$, the gradient steps with learning rate $\eta$ are:

$$
b_u \leftarrow b_u + \eta (e - \lambda b_u), \quad p_u \leftarrow p_u + \eta (e\, q_i - \lambda p_u), \quad q_i \leftarrow q_i + \eta (e\, p_u - \lambda q_i)
$$

and likewise for $b_i$. Both vector updates must use the values from *before* this step, which is why the code copies `pf` and `qf` first.

```python
import math
import random


class MatrixFactorization:
    """Biased matrix factorisation: r_hat = mu + b_u + b_i + p_u . q_i, trained by SGD."""

    def __init__(self, n_users, n_items, k=8, lr=0.01, reg=0.05, seed=0):
        rng = random.Random(seed)
        self.k, self.lr, self.reg = k, lr, reg
        self.mu = 0.0
        self.bu = [0.0] * n_users
        self.bi = [0.0] * n_items
        self.P = [[rng.gauss(0, 0.1) for _ in range(k)] for _ in range(n_users)]
        self.Q = [[rng.gauss(0, 0.1) for _ in range(k)] for _ in range(n_items)]
        self.rng = rng

    def predict(self, u, i):
        return self.mu + self.bu[u] + self.bi[i] + sum(a * b for a, b in zip(self.P[u], self.Q[i]))

    def fit(self, triples, epochs=30):
        self.mu = sum(r for _, _, r in triples) / len(triples)
        data = list(triples)
        for _ in range(epochs):
            self.rng.shuffle(data)
            for u, i, r in data:
                err = r - self.predict(u, i)
                # Gradient steps on 0.5 * err^2 + 0.5 * reg * (||p_u||^2 + ||q_i||^2 + b_u^2 + b_i^2).
                self.bu[u] += self.lr * (err - self.reg * self.bu[u])
                self.bi[i] += self.lr * (err - self.reg * self.bi[i])
                pu, qi = self.P[u], self.Q[i]
                for f in range(self.k):
                    pf, qf = pu[f], qi[f]  # use the old values for both updates
                    pu[f] += self.lr * (err * qf - self.reg * pf)
                    qi[f] += self.lr * (err * pf - self.reg * qf)
        return self

    def rmse(self, triples):
        return math.sqrt(sum((r - self.predict(u, i)) ** 2 for u, i, r in triples) / len(triples))


def make_synthetic(n_users=200, n_items=150, k=4, density=0.15, seed=42):
    rng = random.Random(seed)
    U = [[rng.gauss(0, 1) for _ in range(k)] for _ in range(n_users)]
    V = [[rng.gauss(0, 1) for _ in range(k)] for _ in range(n_items)]
    bu = [rng.gauss(0, 0.5) for _ in range(n_users)]
    bi = [rng.gauss(0, 0.5) for _ in range(n_items)]
    triples = []
    for u in range(n_users):
        for i in range(n_items):
            if rng.random() < density:
                r = 3.0 + bu[u] + bi[i] + 0.5 * sum(a * b for a, b in zip(U[u], V[i])) + rng.gauss(0, 0.3)
                triples.append((u, i, r))
    rng.shuffle(triples)
    return triples


if __name__ == "__main__":
    triples = make_synthetic()
    split = int(0.8 * len(triples))
    train, test = triples[:split], triples[split:]

    mu = sum(r for _, _, r in train) / len(train)
    baseline = math.sqrt(sum((r - mu) ** 2 for _, _, r in test) / len(test))

    model = MatrixFactorization(n_users=200, n_items=150, k=4, lr=0.02, reg=0.05).fit(train, epochs=60)
    train_rmse, test_rmse = model.rmse(train), model.rmse(test)
    print(f"global-mean RMSE {baseline:.3f}, MF train RMSE {train_rmse:.3f}, test RMSE {test_rmse:.3f}")
    assert test_rmse < 0.5 * baseline
    assert train_rmse <= test_rmse + 1e-9
    print("matrix factorisation: all tests passed")
```

**Why it works / walkthrough.**

- Initialising $\mu$ to the training mean and the biases to zero means the model starts as the global-mean baseline and only has to learn deviations from it.
- Factor vectors start as small random numbers. If they all started at zero, every gradient $e\, q_i$ would be zero and the interaction term would never learn.
- Shuffling the training triples every epoch stops SGD from seeing all of one user's ratings in a row, which would bias the updates.
- On this synthetic data (true rank 4, noise standard deviation 0.3), the global-mean baseline has a test RMSE of about 1.28, while the model reaches about 0.29 on training data and 0.52 on held-out data. The gap between training and test error is the overfitting that $\lambda$ controls; tuning $k$, $\lambda$ and $\eta$ on a validation split, not the test set, is the right next step.

**Complexity.** Each epoch costs $O(|R|\,k)$ for $|R|$ observed ratings, and the model stores $O((U + I)\,k)$ numbers. Prediction for one pair costs $O(k)$; scoring every item for one user costs $O(I\,k)$, which is why large catalogues use approximate nearest-neighbour search over the item vectors.

**Testing it.** Compare against the global-mean baseline on held-out data, check that training error decreases across epochs, and check that error approaches the known noise level on synthetic data generated from a low-rank model.

</details>

**Follow-ups:**

- Most real data is implicit: clicks and plays, no ratings. How does the model change? *(Treat interactions as positives and sample unobserved items as negatives, or use weighted ALS with confidence weights; optimise a ranking loss such as BPR; see [Chapter 2](./02_linear_algebra_optimization_and_information_theory.md) and [Chapter 14](./14_recommender_systems_end_to_end.md).)*
- Negatives are sampled uniformly. What bias does that create? *(Most sampled items are easy and irrelevant; popularity-aware or hard-negative sampling, with a correction for the sampling distribution, trains a sharper model.)*
- A new user has no ratings. What do you predict? *(The global mean plus item bias at first; then fold in content features, which is the step from matrix factorisation to a two-tower model.)*
- How would you train this on a billion ratings? *(ALS parallelises naturally across users and items; SGD can be distributed with sharded embedding tables, as in [Chapter 35](./35_recsys_training_infrastructure.md).)*

**Red flags:**

- Updating $q_i$ with the already-updated $p_u$ without noticing.
- Reporting only training RMSE.
- Initialising every factor to zero.

### Staff

#### Q38.14 — A tiny scalar autograd engine and MLP
`Level: Staff` · `Type: Coding` · `Time: ~45 min`

**Ask:** Implement a scalar reverse-mode autodiff engine in pure Python (no NumPy). Write a class `Value(data)` that holds a float `data` and a float `grad`. It should support `+`, `*`, `-`, `/` (with plain numbers on either side), `** k` for a constant `k`, and the methods `exp()`, `log()`, `tanh()` and `relu()`. Calling `loss.backward()` must fill `x.grad` with $\partial \text{loss} / \partial x$ for every `Value` `x` that `loss` depends on. Then build a small MLP (`MLP(n_in, hidden_sizes, n_out=1)`) from `Value`s, train it with plain gradient descent on 4 points, and show that your gradients match finite differences.

**Listen for:**

- Each op stores a local backward rule (a closure) and its inputs; `backward()` runs those rules in reverse topological order.
- Gradients are accumulated with `+=`, because one node can feed several others (`x * x`).
- Grads are reset to zero before each backward pass, or the candidate zeroes them in the training loop.
- Derived ops (`-`, `/`, reflected ops) reuse core ops rather than adding new derivative rules.
- A central finite-difference check on both a mixed expression and the MLP parameters.

<details markdown="1">
<summary>Model answer</summary>

**Approach.** Every arithmetic operation creates a new `Value` node that remembers its inputs (`_prev`) and a small function `_backward` that knows the *local* derivative of that op. For an output $o = f(a, b)$, the chain rule says the gradient that flows back to an input is the upstream gradient times the local derivative:

$$
\frac{\partial L}{\partial a} \mathrel{+}= \frac{\partial L}{\partial o} \cdot \frac{\partial o}{\partial a}
$$

Here $L$ is the final scalar (the loss), $o$ is this node's output and $a$ is one of its inputs. The `+=` matters: if $a$ feeds several nodes, its total gradient is the sum over every path (the multivariate chain rule).

To run the rules in a valid order, `backward()` first does a depth-first search from the loss and records nodes in post-order, so every node appears *after* all its inputs. Walking that list in reverse visits each node only after every node that uses it has already pushed its gradient into it. We seed $\partial L / \partial L = 1$ and call each `_backward` once. I use an explicit stack instead of recursion so a long chain (thousands of nodes) does not hit Python's recursion limit.

Only six ops need derivative rules: $+$ (local derivative 1, 1), $\times$ ($b$, $a$), $x^k$ ($k x^{k-1}$), $e^x$ ($e^x$), $\log x$ ($1/x$), $\tanh x$ ($1 - \tanh^2 x$) and ReLU ($1$ if $x > 0$ else $0$). Negation is $x \cdot (-1)$, subtraction is $a + (-b)$ and division is $a \cdot b^{-1}$, so they get correct gradients for free. The MLP is just neurons computing $\tanh(\sum_i w_i x_i + b)$ in hidden layers and a linear output.

```python
import math
import random


class Value:
    """A scalar that remembers how it was computed, so it can backpropagate."""

    def __init__(self, data, _children=(), _op=""):
        self.data = float(data)
        self.grad = 0.0
        self._backward = lambda: None   # pushes self.grad into the children
        self._prev = set(_children)
        self._op = _op

    # ---- core ops: each defines a local derivative rule ----
    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():
            self.grad += out.grad          # d(a+b)/da = 1
            other.grad += out.grad         # d(a+b)/db = 1
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():
            self.grad += other.data * out.grad   # d(ab)/da = b
            other.grad += self.data * out.grad   # d(ab)/db = a
        out._backward = _backward
        return out

    def __pow__(self, k):
        assert isinstance(k, (int, float)), "only constant exponents"
        out = Value(self.data ** k, (self,), f"**{k}")

        def _backward():
            self.grad += k * self.data ** (k - 1) * out.grad
        out._backward = _backward
        return out

    def exp(self):
        e = math.exp(self.data)
        out = Value(e, (self,), "exp")

        def _backward():
            self.grad += e * out.grad            # d(e^x)/dx = e^x
        out._backward = _backward
        return out

    def log(self):
        assert self.data > 0, "log of non-positive value"
        out = Value(math.log(self.data), (self,), "log")

        def _backward():
            self.grad += (1.0 / self.data) * out.grad
        out._backward = _backward
        return out

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")

        def _backward():
            self.grad += (1.0 - t * t) * out.grad
        out._backward = _backward
        return out

    def relu(self):
        out = Value(self.data if self.data > 0 else 0.0, (self,), "relu")

        def _backward():
            self.grad += (1.0 if self.data > 0 else 0.0) * out.grad
        out._backward = _backward
        return out

    # ---- derived ops: built from the core ones, so no new backward rules ----
    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def __truediv__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return self * other ** -1

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def __rsub__(self, other):
        return Value(other) - self

    def __rtruediv__(self, other):
        return Value(other) / self

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"

    # ---- reverse-mode autodiff ----
    def backward(self):
        topo, visited = [], set()
        stack = [(self, False)]
        while stack:                       # iterative DFS: no recursion limit
            node, children_done = stack.pop()
            if children_done:
                topo.append(node)          # post-order: after all its inputs
                continue
            if node in visited:
                continue
            visited.add(node)
            stack.append((node, True))
            for child in node._prev:
                if child not in visited:
                    stack.append((child, False))
        for node in topo:
            node.grad = 0.0
        self.grad = 1.0                    # dL/dL = 1
        for node in reversed(topo):        # outputs before inputs
            node._backward()


# ---------------- a tiny MLP on top of Value ----------------
class Neuron:
    def __init__(self, n_in, act="tanh"):
        self.w = [Value(random.uniform(-1, 1)) for _ in range(n_in)]
        self.b = Value(0.0)
        self.act = act

    def __call__(self, x):
        z = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        if self.act == "tanh":
            return z.tanh()
        if self.act == "relu":
            return z.relu()
        return z                            # linear output

    def parameters(self):
        return self.w + [self.b]


class Layer:
    def __init__(self, n_in, n_out, act):
        self.neurons = [Neuron(n_in, act) for _ in range(n_out)]

    def __call__(self, x):
        out = [n(x) for n in self.neurons]
        return out[0] if len(out) == 1 else out

    def parameters(self):
        return [p for n in self.neurons for p in n.parameters()]


class MLP:
    def __init__(self, n_in, hidden, n_out=1):
        sizes = [n_in] + hidden + [n_out]
        self.layers = [
            Layer(sizes[i], sizes[i + 1],
                  "tanh" if i < len(hidden) else "linear")
            for i in range(len(sizes) - 1)
        ]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
            x = x if isinstance(x, list) else [x]
        return x[0] if len(x) == 1 else x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]


def mse_loss(model, xs, ys):
    preds = [model(x) for x in xs]
    return sum(((p - y) ** 2 for p, y in zip(preds, ys)), Value(0.0)) / len(ys)


def train(model, xs, ys, steps=200, lr=0.1):
    for _ in range(steps):
        loss = mse_loss(model, xs, ys)
        loss.backward()                     # zeroes grads, then fills them
        for p in model.parameters():
            p.data -= lr * p.grad
    return mse_loss(model, xs, ys).data


# ---------------- self-test ----------------
if __name__ == "__main__":
    random.seed(0)

    def numeric_grad(f, xs, i, h=1e-6):
        up, dn = list(xs), list(xs)
        up[i] += h
        dn[i] -= h
        return (f(*up) - f(*dn)) / (2 * h)

    # 1) every op against central finite differences
    def expr(a, b, c):
        return ((a * b + c ** 3) / (a - c) - (b.exp() + c.relu())
                + (a * a + 1).log() * b.tanh() + 2 / b)

    def expr_float(a, b, c):
        return expr(Value(a), Value(b), Value(c)).data

    point = [0.7, -1.3, 2.1]
    vals = [Value(v) for v in point]
    out = expr(*vals)
    out.backward()
    for i, v in enumerate(vals):
        num = numeric_grad(expr_float, point, i)
        assert abs(v.grad - num) < 1e-5 * max(1.0, abs(num)), (i, v.grad, num)

    # 2) a node used twice must accumulate gradient: d(x*x)/dx = 2x
    x = Value(3.0)
    y = x * x + x
    y.backward()
    assert abs(x.grad - 7.0) < 1e-12

    # 3) calling backward twice gives the same grads (no stale accumulation)
    y.backward()
    assert abs(x.grad - 7.0) < 1e-12

    # 4) MLP: analytic grads vs finite differences on every parameter
    xs = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5], [0.5, 1.0, 1.0], [1.0, 1.0, -1.0]]
    ys = [1.0, -1.0, -1.0, 1.0]
    model = MLP(3, [4, 4], 1)
    loss = mse_loss(model, xs, ys)
    loss.backward()
    for p in model.parameters():
        analytic, old = p.grad, p.data
        p.data = old + 1e-6
        up = mse_loss(model, xs, ys).data
        p.data = old - 1e-6
        dn = mse_loss(model, xs, ys).data
        p.data = old
        num = (up - dn) / 2e-6
        assert abs(analytic - num) < 1e-5, (analytic, num)

    # 5) training drives the loss down
    start = mse_loss(model, xs, ys).data
    final = train(model, xs, ys, steps=300, lr=0.05)
    assert final < 0.01 < start, (start, final)

    # 6) deep chain does not hit the recursion limit
    z = Value(0.5)
    w = z
    for _ in range(5000):
        w = w * 1.0 + 0.0
    w.backward()
    assert abs(z.grad - 1.0) < 1e-9

    print(f"all tests passed (loss {start:.3f} -> {final:.5f})")
```

**Why it works / walkthrough.**

- **Closures capture `out`.** Each `_backward` reads `out.grad` when it *runs*, not when it is defined. By the time it runs, reverse topological order guarantees `out.grad` is final.
- **`+=` everywhere.** In `x * x` both `self` and `other` are the same object, so the multiply rule adds $x$ twice, giving $2x$. Test 2 checks this ($x^2 + x$ at $x = 3$ gives 7).
- **Zeroing inside `backward()`.** Resetting every node in the graph before seeding makes repeated calls idempotent (test 3). PyTorch instead accumulates across calls and asks you to call `zero_grad()`. Either choice is fine if the candidate states it.
- **`tanh` and `exp` reuse the forward value.** The derivative $1 - t^2$ uses the cached $t$, so there is no second `tanh` call. This is the same "save activations for backward" trade-off real frameworks make.
- **`sum(..., self.b)`.** Starting the sum from a `Value` keeps the whole sum inside the graph. `__radd__` also handles the `0 + Value` case if someone uses the default start.

**Complexity.** For a graph with $N$ nodes and $E$ edges, the forward pass and `backward()` both run in $O(N + E)$ time, and backward is a small constant times the cost of forward. Memory is $O(N)$ because every intermediate scalar is kept until backward finishes. For an MLP with $P$ parameters and $B$ examples that is $O(BP)$ nodes, with a large Python constant per node. That constant is why real frameworks work on tensors, not scalars.

**Testing it.** Use the central difference $\big(f(x+h) - f(x-h)\big) / 2h$ with $h = 10^{-6}$, which has $O(h^2)$ error. Compare it with the analytic gradient on (1) one expression that uses every op, with relative tolerance, and (2) every MLP parameter. Add edge cases: a node reused twice, calling backward twice, a chain 5,000 deep, and a training run where the loss falls from about 0.89 to below 0.01. Note that ReLU and `log` have kinks or domain limits, so pick test points away from $0$.

</details>

**Follow-ups:**

- How would you make this work on tensors? *(Each node holds an array; the backward rules become VJPs such as `dA = dOut @ B.T`; broadcasting in forward means summing gradients over the broadcast axes in backward.)*
- How would you get second derivatives (Hessian-vector products)? *(Make the backward rules build `Value` graphs themselves, i.e. differentiate the backward pass; or run forward-mode over reverse-mode.)*
- Memory blows up for a deep network. What can you do? *(Activation checkpointing: store only some activations and recompute the rest during backward, trading about one extra forward pass for $O(\sqrt{N})$ memory; free each node's saved tensors once its backward has run.)*
- At Principal level: how do PyTorch and JAX differ in design here? *(PyTorch uses a dynamic tape built at run time with eager execution; JAX traces pure functions into a static graph, applies `grad` as a function transform and compiles with XLA. Discuss control flow, compilation and debugging trade-offs.)*

**Red flags:**

- Uses `=` instead of `+=` for gradients, which breaks as soon as a value is reused.
- Calls `_backward` in creation order or any order other than reverse topological order.
- Cannot explain how to check the gradients, or uses a one-sided difference with a huge `h` and accepts large errors.

#### Q38.15 — Train and apply a BPE tokenizer
`Level: Staff` · `Type: Coding` · `Time: ~40 min`

**Ask:** Implement byte-pair encoding (BPE) in pure Python at the character level, with an end-of-word marker `</w>`.

- `train_bpe(corpus: str, num_merges: int) -> list[tuple[str, str]]` splits the corpus on whitespace and returns the learned merges in rank order. Merge 0 is the most frequent adjacent pair in the original corpus. Each later merge is the most frequent pair after all earlier merges have been applied.
- `encode(text: str, merges) -> list[str]` tokenizes new text by applying the merges in rank order.
- `decode(tokens) -> str` inverts `encode`, up to whitespace normalisation.

Break ties deterministically. Do not recount every pair in the corpus after each merge: update the pair counts incrementally. Then state the time complexity of training and encoding.

**Listen for:**

- Works on the *word-frequency table*, not the raw token stream, so each distinct word is processed once and weighted by its count.
- Incremental update: an inverted index from pair to the words that contain it, and only those words are touched after a merge.
- Encoding applies merges by **rank** (lowest rank first), not by frequency in the new text and not greedily by longest match.
- Handles overlapping pairs (`a a a`) and unseen characters, and has a round-trip test.
- Mentions byte-level BPE, which removes out-of-vocabulary characters.

<details markdown="1">
<summary>Model answer</summary>

**Approach.** Training starts from a word-frequency table. Each distinct word becomes a tuple of characters plus `</w>`. For example, `low` becomes `(l, o, w, </w>)`. The marker lets the tokenizer learn that `est` at the end of a word is a different unit from `est` inside one, and it makes decoding easy. At each step we count every adjacent pair $(a, b)$, weighted by word frequency:

$$
\text{count}(a, b) = \sum_{w} f_w \cdot n_w(a, b)
$$

Here $f_w$ is how often word $w$ appears in the corpus and $n_w(a, b)$ is how many times the pair appears in $w$'s current symbol sequence. We pick the most frequent pair, record it as the next merge, and replace it with the new symbol $ab$ in every word.

**The incremental update.** Recounting after every merge costs $O(\text{total symbols})$ per merge. But a merge of $(a, b)$ only changes words that contain $(a, b)$. So I keep two structures: `pair_counts` (pair to weighted count) and `where` (pair to the set of word ids that contain it). For each affected word, I subtract the weighted counts of all its *old* pairs, apply the merge and add the counts of its *new* pairs. This is exact. It correctly handles the new neighbour pairs such as $(x, ab)$ and $(ab, y)$, and repeated or overlapping occurrences inside one word. Later merges touch fewer and fewer words, so this is much faster than recounting.

**Encoding** a new word starts from its characters plus `</w>`. We repeatedly find the adjacent pair with the *lowest merge rank* and merge it, until no adjacent pair is in the merge table. This reproduces the order of training, so the same text always gets the same tokens. Characters never seen in training stay as single-character tokens. **Decoding** concatenates the tokens and turns `</w>` back into a space.

```python
from collections import Counter, defaultdict

EOW = "</w>"   # end-of-word marker: lets "er" at the end of a word differ from "er" inside one


def word_pairs(symbols):
    """Counter of adjacent symbol pairs inside one word."""
    return Counter(zip(symbols, symbols[1:]))


def merge_word(symbols, pair, new_symbol):
    """Replace every non-overlapping occurrence of `pair`, scanning left to right."""
    out, i = [], 0
    while i < len(symbols):
        if i + 1 < len(symbols) and (symbols[i], symbols[i + 1]) == pair:
            out.append(new_symbol)
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return tuple(out)


def train_bpe(corpus, num_merges):
    """Learn up to `num_merges` merges. Returns a list of pairs in rank order."""
    word_freq = Counter(corpus.split())
    words = [tuple(w) + (EOW,) for w in word_freq]     # word id -> symbols
    freqs = [word_freq[w] for w in word_freq]          # word id -> count

    pair_counts = Counter()              # pair -> weighted count over corpus
    where = defaultdict(set)             # pair -> ids of words containing it
    for wid, syms in enumerate(words):
        for p, c in word_pairs(syms).items():
            pair_counts[p] += c * freqs[wid]
            where[p].add(wid)

    merges = []
    for _ in range(num_merges):
        if not pair_counts:
            break
        # most frequent pair; ties broken by the pair itself for determinism
        best = max(pair_counts, key=lambda p: (pair_counts[p], p))
        if pair_counts[best] < 1:
            break
        merges.append(best)
        new_sym = best[0] + best[1]
        # incremental update: only words that contain `best` change
        for wid in list(where[best]):
            old, f = words[wid], freqs[wid]
            new = merge_word(old, best, new_sym)
            for p, c in word_pairs(old).items():
                pair_counts[p] -= c * f
                if pair_counts[p] <= 0:
                    del pair_counts[p]
                where[p].discard(wid)
            for p, c in word_pairs(new).items():
                pair_counts[p] += c * f
                where[p].add(wid)
            words[wid] = new
        where.pop(best, None)
    return merges


def encode(text, merges):
    """Split each word into characters + EOW, then apply merges by rank."""
    rank = {p: r for r, p in enumerate(merges)}
    tokens = []
    for word in text.split():
        syms = tuple(word) + (EOW,)
        while len(syms) > 1:
            # the adjacent pair learned earliest is applied first
            best = min(zip(syms, syms[1:]),
                       key=lambda p: rank.get(p, float("inf")))
            if best not in rank:
                break
            syms = merge_word(syms, best, best[0] + best[1])
        tokens.extend(syms)
    return tokens


def decode(tokens):
    return "".join(tokens).replace(EOW, " ").rstrip()


# ---------------- self-test ----------------
if __name__ == "__main__":
    def train_bpe_naive(corpus, num_merges):
        """Reference: recount every pair from scratch after each merge."""
        word_freq = Counter(corpus.split())
        words = {tuple(w) + (EOW,): f for w, f in word_freq.items()}
        merges = []
        for _ in range(num_merges):
            counts = Counter()
            for syms, f in words.items():
                for p, c in word_pairs(syms).items():
                    counts[p] += c * f
            if not counts:
                break
            best = max(counts, key=lambda p: (counts[p], p))
            merges.append(best)
            words = {merge_word(s, best, best[0] + best[1]): f
                     for s, f in words.items()}
        return merges

    corpus = ("low low low low low lower lower newest newest newest "
              "newest newest newest widest widest widest aaaa aaa")

    merges = train_bpe(corpus, 10)
    # "es", "st" and "t</w>" all occur 9 times; the tie-break picks the
    # largest pair, so the suffix "est</w>" is built right to left
    assert merges[:3] == [("t", EOW), ("s", "t" + EOW), ("e", "st" + EOW)], merges

    # incremental pair counts give exactly the same merges as recounting
    for n in (1, 5, 20, 200):
        assert train_bpe(corpus, n) == train_bpe_naive(corpus, n), n

    # merge_word handles overlapping runs left to right
    assert merge_word(("a", "a", "a"), ("a", "a"), "aa") == ("aa", "a")

    # encoding new text: known suffix "est</w>" is reused on an unseen word
    toks = encode("lowest", merges)
    assert toks[-1] == "est" + EOW, toks
    # unseen characters fall back to single characters (char-level OOV)
    assert encode("xyz", merges) == ["x", "y", "z", EOW]

    # round trip (whitespace normalised to single spaces)
    for text in ["low lower newest", "  widest   lowest  ", "zebra quiz", ""]:
        assert decode(encode(text, merges)) == " ".join(text.split()), text

    # more merges never increases token count on the training corpus
    lens = [len(encode(corpus, train_bpe(corpus, n))) for n in (0, 5, 10, 30)]
    assert lens == sorted(lens, reverse=True), lens
    assert len(encode("newest", train_bpe(corpus, 200))) == 1

    print("all tests passed", merges[:5])
```

**Why it works / walkthrough.**

- **Ties.** In the test corpus, `es`, `st` and `t</w>` all appear 9 times. Using `(count, pair)` as the `max` key makes the choice deterministic. Here it picks `('t', '</w>')`, so `est</w>` is built from right to left. Without a fixed tie-break, two training runs could produce different vocabularies.
- **Subtract-all-then-add-all.** Removing every old pair of an affected word and adding every new pair avoids fiddly bookkeeping of the left and right neighbours. The cost is proportional to the word length, which is small.
- **`merge_word` scans left to right** and skips past a match. So `a a a` with pair `(a, a)` becomes `(aa, a)`, and the pair counter for `aaa` counts `(a, a)` twice before the merge but the merge consumes only one. The incremental and naive trainers agree on this (tested).
- **Encoding by rank.** `min` over the adjacent pairs with `rank.get(p, inf)` finds the earliest-learned merge that can apply. If the best rank is `inf`, nothing more can merge.

**Complexity.** Let $W$ be the number of distinct words, $L$ the maximum word length, $V$ the number of distinct pairs and $M$ the number of merges. Building the table costs $O(\text{corpus length})$. The naive trainer costs $O(M \cdot W L)$. With the index, merge $m$ costs $O(V)$ for the `max` plus $O(|\text{where}[best]| \cdot L)$ for the update. Replacing the `max` scan with a max-heap and lazy deletion (push the new count, skip stale entries when you pop) makes selection $O(\log V)$. This is how fast implementations such as Hugging Face `tokenizers` work. Encoding a word of length $n$ as written is $O(n^2)$, because each merge rescans the pairs. A heap over positions with a linked list of symbols brings it to $O(n \log n)$. Caching encoded words also helps a lot, because word frequencies follow a Zipf distribution.

**Testing it.** (1) Check that the incremental trainer and a naive recount trainer produce *identical* merge lists for several values of `num_merges`. (2) Check round trips through `decode(encode(x))`, including extra whitespace and the empty string. (3) Check that unseen characters fall back to single characters. (4) Check that more merges never increase the token count on the training text.

</details>

**Follow-ups:**

- How does byte-level BPE (GPT-2 style) change this? *(Start from the 256 byte values, so there is no unknown token; GPT-2 pre-tokenizes with a regex so merges do not cross word or punctuation boundaries, and maps bytes to printable characters so vocab files are readable.)*
- How would you train on 100 GB of text? *(Pre-tokenize and count words in a map-reduce job; the word-count table is much smaller than the corpus; drop rare words; merge counts from shards; training then runs on one machine.)*
- How do BPE, WordPiece and Unigram LM differ? *(WordPiece picks the merge that most increases likelihood, roughly count(ab) divided by count(a)·count(b); Unigram starts with a large vocab and prunes it, and can sample several segmentations, which helps as regularisation.)*
- At Staff level: what goes wrong for retrieval or recsys when you change the tokenizer? *(Embeddings and the vocab are coupled, so you must retrain or remap; tokens per item change, which shifts context-length budgets and latency; multilingual fairness, since some scripts need 3-4 times more tokens.)*

**Red flags:**

- Encodes new text by re-running frequency counts on it, or by greedy longest match, instead of applying merges in rank order.
- Recounts all pairs over the raw token stream after every merge and cannot say how to make it incremental.
- No end-of-word marker or pre-tokenization, so merges cross word boundaries and decoding is ambiguous.

#### Q38.16 — Self-attention forward and backward in NumPy
`Level: Staff` · `Type: Coding` · `Time: ~40 min`

**Ask:** Implement single-head scaled dot-product self-attention in NumPy, both the forward pass and a hand-written backward pass. Do not use autograd.

- `attention_forward(X, Wq, Wk, Wv, causal=False) -> (O, cache)`, where `X` has shape `(n, d)`, `Wq` and `Wk` have shape `(d, d_k)`, `Wv` has shape `(d, d_v)` and the output `O` has shape `(n, d_v)`. With `causal=True`, position $i$ may only attend to positions $j \le i$.
- `attention_backward(dO, cache) -> (dX, dWq, dWk, dWv)`, where `dO` $= \partial L / \partial O$ and each returned gradient has the same shape as its input.

Implement the softmax backward as a Jacobian-vector product, without building the full Jacobian. Include a finite-difference gradient check.

**Listen for:**

- Numerically stable softmax (subtract the row max) and masking with $-\infty$ *before* the softmax.
- The softmax VJP $p \odot (g - \langle g, p \rangle)$ computed with `keepdims=True`, not an $n \times n$ Jacobian per row.
- Transposes in the right places: `dV = P.T @ dO`, `dK = dS.T @ Q`, and the $1/\sqrt{d_k}$ scale carried into `dS`.
- `dX` sums three paths, because `X` feeds `Q`, `K` and `V`.
- A gradient check in float64 on every parameter, for both the masked and unmasked cases.

<details markdown="1">
<summary>Model answer</summary>

**Approach (forward).** Project the inputs: $Q = XW_q$, $K = XW_k$, $V = XW_v$. Here $Q$ and $K$ have shape $(n, d_k)$ and $V$ has shape $(n, d_v)$. Score every query against every key, then normalise each row:

$$
S = \frac{QK^\top}{\sqrt{d_k}}, \qquad P = \operatorname{softmax}_{\text{row}}(S), \qquad O = PV
$$

$S$ and $P$ have shape $(n, n)$. Row $i$ of $P$ is a probability distribution saying how much token $i$ reads from each token $j$. Dividing by $\sqrt{d_k}$ keeps the score variance near 1 when $Q$ and $K$ have unit-variance entries, so the softmax does not saturate. For causal attention, set $S_{ij} = -\infty$ for $j > i$. Then $e^{-\infty} = 0$, so those weights are exactly 0.

**Approach (backward).** Go through the forward steps in reverse, using the matrix rule: if $Y = AB$, then $\partial L/\partial A = (\partial L/\partial Y) B^\top$ and $\partial L/\partial B = A^\top (\partial L/\partial Y)$. Write $dZ$ for $\partial L / \partial Z$.

- From $O = PV$: $dV = P^\top dO$ and $dP = dO\, V^\top$.
- Softmax, one row at a time. Let $p$ be a row of $P$ and $g$ the matching row of $dP$. The Jacobian is $J = \operatorname{diag}(p) - pp^\top$, and it is symmetric, so the vector-Jacobian product is $J^\top g = p \odot \big(g - (g \cdot p)\,\mathbf{1}\big)$. In NumPy this is `P * (dP - (dP * P).sum(-1, keepdims=True))`. It costs $O(n)$ per row instead of $O(n^2)$ for building $J$.
- From the scaling and $S = QK^\top$: $dS$ includes the factor $1/\sqrt{d_k}$, then $dQ = dS\,K$ and $dK = dS^\top Q$.
- From the projections: $dW_q = X^\top dQ$ (and the same for $W_k$, $W_v$), and $dX = dQ\,W_q^\top + dK\,W_k^\top + dV\,W_v^\top$.

Masked positions need no special handling in backward. There $P_{ij} = 0$, so the VJP gives $dS_{ij} = 0$ automatically.

```python
import numpy as np


def softmax(S, axis=-1):
    S = S - S.max(axis=axis, keepdims=True)      # stability: largest logit -> 0
    E = np.exp(S)                                # exp(-inf) = 0 for masked slots
    return E / E.sum(axis=axis, keepdims=True)


def softmax_backward(P, dP):
    """Vector-Jacobian product of row-wise softmax.

    For one row p with upstream gradient g: J = diag(p) - p p^T, so
    J^T g = p * (g - <g, p>). Never builds the (n, n) Jacobian per row.
    """
    return P * (dP - (dP * P).sum(axis=-1, keepdims=True))


def attention_forward(X, Wq, Wk, Wv, causal=False):
    """X: (n, d), Wq/Wk: (d, d_k), Wv: (d, d_v) -> O: (n, d_v)."""
    n = X.shape[0]
    d_k = Wq.shape[1]
    Q, K, V = X @ Wq, X @ Wk, X @ Wv             # (n, d_k), (n, d_k), (n, d_v)
    S = (Q @ K.T) / np.sqrt(d_k)                 # (n, n) scores
    if causal:
        future = np.triu(np.ones((n, n), dtype=bool), k=1)   # j > i
        S = np.where(future, -np.inf, S)
    P = softmax(S, axis=-1)                      # (n, n), rows sum to 1
    O = P @ V                                    # (n, d_v)
    cache = (X, Wq, Wk, Wv, Q, K, V, P, d_k)
    return O, cache


def attention_backward(dO, cache):
    """dO: (n, d_v) = dL/dO. Returns dX, dWq, dWk, dWv (same shapes as inputs)."""
    X, Wq, Wk, Wv, Q, K, V, P, d_k = cache
    dV = P.T @ dO                                # (n, d_v)
    dP = dO @ V.T                                # (n, n)
    dS = softmax_backward(P, dP) / np.sqrt(d_k)  # (n, n); masked entries are 0
    dQ = dS @ K                                  # (n, d_k)
    dK = dS.T @ Q                                # (n, d_k)
    dWq, dWk, dWv = X.T @ dQ, X.T @ dK, X.T @ dV
    dX = dQ @ Wq.T + dK @ Wk.T + dV @ Wv.T       # X feeds Q, K and V
    return dX, dWq, dWk, dWv


# ---------------- self-test ----------------
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    n, d, d_k, d_v = 5, 4, 3, 2

    for causal in (False, True):
        X = rng.standard_normal((n, d))
        Wq = rng.standard_normal((d, d_k))
        Wk = rng.standard_normal((d, d_k))
        Wv = rng.standard_normal((d, d_v))
        R = rng.standard_normal((n, d_v))        # loss = sum(O * R) => dO = R
        params = [X, Wq, Wk, Wv]

        def loss():
            return float((attention_forward(*params, causal=causal)[0] * R).sum())

        O, cache = attention_forward(*params, causal=causal)
        assert O.shape == (n, d_v)
        P = cache[7]
        assert np.allclose(P.sum(axis=-1), 1.0)
        if causal:
            assert np.all(P[np.triu_indices(n, k=1)] == 0.0)

        grads = attention_backward(R, cache)
        for M, G in zip(params, grads):
            assert G.shape == M.shape
            num = np.zeros_like(M)
            for idx in np.ndindex(M.shape):      # central finite differences
                old = M[idx]
                M[idx] = old + 1e-6
                up = loss()
                M[idx] = old - 1e-6
                dn = loss()
                M[idx] = old
                num[idx] = (up - dn) / 2e-6
            assert np.allclose(num, G, rtol=1e-5, atol=1e-7), np.abs(num - G).max()

    # causal: perturbing the last token leaves earlier outputs unchanged
    X = rng.standard_normal((n, d))
    O1, _ = attention_forward(X, Wq, Wk, Wv, causal=True)
    X2 = X.copy()
    X2[-1] += 5.0
    O2, _ = attention_forward(X2, Wq, Wk, Wv, causal=True)
    assert np.allclose(O1[:-1], O2[:-1])

    # softmax VJP equals the explicit Jacobian product
    p = softmax(np.array([[0.3, -1.2, 2.0, 0.1]]))[0]
    g = np.array([0.5, -0.4, 1.3, 0.2])
    J = np.diag(p) - np.outer(p, p)
    assert np.allclose(J.T @ g, softmax_backward(p[None], g[None])[0])

    # large logits do not overflow
    big = softmax(np.array([[1000.0, 999.0, -1000.0]]))
    assert np.isfinite(big).all() and np.isclose(big.sum(), 1.0)
    print("all tests passed")
```

**Why it works / walkthrough.**

- **Max subtraction.** Softmax does not change if you add the same constant to every logit in a row. Subtracting the row max makes the largest exponent $e^0 = 1$, so nothing overflows even for logits around 1000 (tested). Every row has at least one unmasked entry (the diagonal), so the max is finite and we never get `-inf - -inf = nan`.
- **The softmax VJP.** $\partial p_i / \partial s_j = p_i(\delta_{ij} - p_j)$. So $\sum_i g_i\, \partial p_i / \partial s_j = p_j (g_j - \sum_i g_i p_i)$. The term $\sum_i g_i p_i$ is one number per row, which is why `keepdims=True` is needed to broadcast it back across the columns.
- **Why `dS.T @ Q` for keys.** $S_{ij} = q_i \cdot k_j$, so key $j$ collects gradient from every query that looked at it. That is a sum down column $j$ of $dS$, which is exactly row $j$ of $dS^\top$.
- **The cache** keeps $P$ (shape $n \times n$), not $S$. The backward only needs $P$. Real kernels such as FlashAttention do not store $P$ at all. They save the per-row log-sum-exp and recompute $P$ block by block.

**Complexity.** Forward and backward both take $O(n^2 (d_k + d_v) + n d (d_k + d_v))$ time. Memory is $O(n^2)$ for $P$ plus $O(n(d_k + d_v))$ for $Q$, $K$ and $V$. The $n^2$ term dominates for long sequences.

**Testing it.** Use central differences in float64 with $h = 10^{-6}$ on *every* entry of `X`, `Wq`, `Wk` and `Wv`, with loss $L = \sum O \odot R$ for a random $R$, so $dO = R$. Run it with and without the causal mask. Also check that rows of $P$ sum to 1, that causal $P$ is zero above the diagonal, that changing the last token leaves earlier outputs unchanged, that the VJP matches the explicit `diag(p) - outer(p, p)` Jacobian, and that large logits stay finite. A further check is to compare against `torch.autograd` on the same inputs.

</details>

**Follow-ups:**

- Extend this to batches and multiple heads. *(Reshape to `(B, h, n, d_head)`, use `swapaxes(-1, -2)` instead of `.T`, and sum the weight gradients over the batch; the per-head maths is unchanged.)*
- Add a padding mask where some keys are invalid. What edge case appears? *(A query row where every key is masked gives `nan`; guard with a finite large negative number or zero out those rows; with left padding plus a causal mask, the first real token must still see itself.)*
- The sequence is 32k tokens. What breaks, and how does FlashAttention fix it? *(The $n^2$ matrix $P$ will not fit in memory; tile $Q$, $K$, $V$ into SRAM-sized blocks, use online softmax with a running max and running sum, store only the log-sum-exp, and recompute $P$ in backward. FLOPs stay the same but HBM traffic falls sharply.)*
- At Staff level: why is softmax attention unstable in bf16 at scale, and what do people do? *(Logit growth makes the softmax saturate; use QK-LayerNorm or logit soft-capping, run the softmax in fp32, and keep the $1/\sqrt{d_k}$ scale or a learned temperature.)*

**Red flags:**

- Builds the full $n \times n$ Jacobian for every row, or forgets the $-\langle g, p\rangle$ term in the softmax backward.
- Forgets that `X` contributes to the gradient through all three projections, or drops the $1/\sqrt{d_k}$ in backward.
- Applies the mask after the softmax (by multiplying by 0), so rows no longer sum to 1.

#### Q38.17 — A correct PyTorch training loop
`Level: Staff` · `Type: Coding` · `Time: ~35 min`

**Ask:** Write a production-quality PyTorch training loop for a classifier. It must include: train and validation `DataLoader`s, correct switching between `model.train()` and `model.eval()`, the right order of `zero_grad`, `backward` and `step`, gradient clipping, evaluation under `torch.no_grad()`, mixed precision with `torch.autocast` (and a `GradScaler` when using float16), a warmup-then-cosine learning-rate schedule, checkpoint save and resume (including optimiser, scheduler, scaler, step counter and random-number-generator state), and early stopping. Then list the classic bugs your loop avoids.

**Listen for:**

- The step order: zero gradients, forward, loss, backward, (unscale, clip), optimiser step, scheduler step.
- `model.eval()` and `torch.no_grad()` together for evaluation, and knowing what each one does.
- Unscaling gradients before clipping when a `GradScaler` is used, and knowing that bf16 needs no scaler.
- Checkpoints that contain everything needed to resume exactly, written atomically.
- A habit of guarding against silent failures: non-finite loss checks, logits not passed through softmax.

<details markdown="1">
<summary>Model answer</summary>

**Approach.** A training loop is a small amount of code with many ways to be silently wrong. It helps to separate it into four pieces: data loading, one optimisation step, evaluation, and checkpointing.

One optimisation step always runs in this order:

```mermaid
flowchart LR
    A[zero_grad] --> B[Forward under autocast]
    B --> C[Loss]
    C --> D[Backward on scaled loss]
    D --> E[Unscale gradients]
    E --> F[Clip gradient norm]
    F --> G[Optimizer step via scaler]
    G --> H[Scaler update]
    H --> I[Scheduler step]
```

**Mixed precision** runs most matrix multiplications in 16-bit floats for speed and memory, while PyTorch keeps sensitive operations in float32. With **float16**, small gradients can underflow to zero, so a `GradScaler` multiplies the loss by a large factor before the backward pass and divides the gradients back afterwards; if any gradient overflows, it skips that step and lowers the scale. With **bfloat16**, which has the same exponent range as float32, no scaling is needed.

A checkpoint must hold everything that changes during training, not just the weights: the optimiser's moment estimates (Adam's averages), the scheduler's position, the scaler's current scale, the step counter and the random-number-generator states. Without them, a resumed run behaves differently from an uninterrupted one.

The solution below targets PyTorch 2.3 or later (for `torch.amp.GradScaler("cuda", ...)`). It runs on a CPU, where mixed precision is simply disabled.

```python
import math
import os
import random

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def seed_everything(seed):
    random.seed(seed)
    torch.manual_seed(seed)  # also seeds CUDA generators on all devices


def make_loaders(x, y, batch_size, seed):
    n_val = len(x) // 5
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(x), generator=g)
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    train_ds = TensorDataset(x[train_idx], y[train_idx])
    val_ds = TensorDataset(x[val_idx], y[val_idx])
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True,
                              generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False)
    return train_loader, val_loader


def warmup_cosine(step, total_steps, warmup_steps):
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


@torch.no_grad()
def evaluate(model, loader, loss_fn, device):
    model.eval()  # dropout off, batch norm uses running statistics
    total_loss, correct, count = 0.0, 0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
        logits = model(xb)
        total_loss += loss_fn(logits, yb).item() * len(yb)
        correct += (logits.argmax(dim=1) == yb).sum().item()
        count += len(yb)
    model.train()
    return total_loss / count, correct / count


def save_checkpoint(path, model, optimizer, scheduler, scaler, step, epoch, best_val):
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "step": step,
        "epoch": epoch,
        "best_val": best_val,
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "python_rng": random.getstate(),
    }
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)  # atomic: a crash never leaves a half-written checkpoint


def load_checkpoint(path, model, optimizer, scheduler, scaler, device):
    # weights_only=False because the file also stores RNG and Python objects we wrote ourselves.
    state = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    scaler.load_state_dict(state["scaler"])
    torch.set_rng_state(state["torch_rng"])
    if state["cuda_rng"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    random.setstate(state["python_rng"])
    return state["step"], state["epoch"], state["best_val"]


def train(model, train_loader, val_loader, *, epochs=20, lr=3e-3, weight_decay=0.01,
          warmup_frac=0.05, max_grad_norm=1.0, patience=3, ckpt_path="ckpt.pt", device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    loss_fn = nn.CrossEntropyLoss()  # expects raw logits, not probabilities
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = epochs * len(train_loader)
    warmup_steps = max(1, int(warmup_frac * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: warmup_cosine(s, total_steps, warmup_steps))

    # fp16 needs loss scaling; bf16 has float32's exponent range and does not.
    use_cuda = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda and amp_dtype == torch.float16)

    step, start_epoch, best_val, bad_epochs = 0, 0, float("inf"), 0
    if os.path.exists(ckpt_path):
        step, start_epoch, best_val = load_checkpoint(ckpt_path, model, optimizer, scheduler, scaler, device)
        start_epoch += 1  # the saved epoch was completed

    model.train()
    for epoch in range(start_epoch, epochs):
        for xb, yb in train_loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_cuda):
                logits = model(xb)
                loss = loss_fn(logits, yb)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss {loss.item()} at step {step}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)  # clip the true gradients, not the scaled ones
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)  # skips the step if gradients overflowed
            scaler.update()
            scheduler.step()  # after optimizer.step()
            step += 1

        val_loss, val_acc = evaluate(model, val_loader, loss_fn, device)
        print(f"epoch {epoch} step {step} val_loss {val_loss:.4f} val_acc {val_acc:.3f}")
        if val_loss < best_val - 1e-4:
            best_val, bad_epochs = val_loss, 0
            torch.save(model.state_dict(), ckpt_path + ".best")
        else:
            bad_epochs += 1
        save_checkpoint(ckpt_path, model, optimizer, scheduler, scaler, step, epoch, best_val)
        if bad_epochs >= patience:
            print("early stopping")
            break
    return best_val


if __name__ == "__main__":
    seed_everything(0)
    n, d, classes = 2000, 20, 3
    x = torch.randn(n, d)
    true_w = torch.randn(d, classes)
    y = (x @ true_w + 0.1 * torch.randn(n, classes)).argmax(dim=1)

    model = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, classes))
    train_loader, val_loader = make_loaders(x, y, batch_size=64, seed=0)
    ckpt = "toy_ckpt.pt"
    for f in (ckpt, ckpt + ".best"):
        if os.path.exists(f):
            os.remove(f)
    best = train(model, train_loader, val_loader, epochs=15, ckpt_path=ckpt)
    _, acc = evaluate(model, val_loader, nn.CrossEntropyLoss(), next(model.parameters()).device)
    assert acc > 0.85, acc
    print("training loop: all tests passed")
```

**Why it works / walkthrough.**

- **`zero_grad(set_to_none=True)` first.** PyTorch *accumulates* gradients into `.grad`. Forgetting to clear them adds every previous step's gradient to the current one. Setting them to `None` instead of zero also saves a memory write.
- **Raw logits into `CrossEntropyLoss`.** It applies `log_softmax` internally; passing probabilities applies softmax twice and badly weakens the gradients.
- **`scaler.unscale_` before clipping.** With float16 the gradients are multiplied by the loss scale, so clipping them without unscaling would clip against a meaningless threshold. With bf16 or on CPU, the scaler is disabled and these calls do nothing.
- **`scaler.step(optimizer)`** skips the update if any gradient is infinite or NaN, which happens occasionally while the scaler searches for a good scale.
- **`scheduler.step()` after `optimizer.step()`**, once per batch here because the schedule is defined in steps.
- **Evaluation** uses `model.eval()` so dropout is off and batch normalisation uses running statistics, and `torch.no_grad()` so no graph is recorded, saving memory and time. `evaluate` restores `model.train()` before returning.
- **Atomic checkpoints.** Writing to a temporary file and then calling `os.replace` means a crash mid-write never corrupts the last good checkpoint.
- **Seeds and generators.** The DataLoader gets its own seeded generator, so the shuffle order is reproducible, and the RNG states are saved in the checkpoint so a resumed run continues the same random sequence.
- **Non-finite loss check.** Failing loudly at the first NaN is far easier to debug than discovering a NaN model hours later.

**Classic bugs this loop avoids.**

| Bug | Symptom |
| --- | --- |
| No `zero_grad` | Erratic, slowly diverging loss |
| Softmax before `CrossEntropyLoss` | Training stalls with a high loss |
| No `model.eval()` at evaluation | Metrics change between runs of the same checkpoint |
| No `torch.no_grad()` at evaluation | Memory grows during evaluation |
| Clipping scaled gradients | Clipping has no effect or always triggers |
| Scheduler stepped per epoch when defined per step | Warmup lasts thousands of times too long |
| Checkpoint with weights only | Loss spike after resume, as Adam restarts from zero moments |
| `loss` accumulated as a tensor for logging | Memory leak through the retained graph; use `.item()` |

**Complexity.** The loop adds negligible overhead to the model's own compute. Checkpoints are about three times the model size with Adam, because of the two moment estimates.

**Testing it.** Overfit a single batch to near-zero loss; evaluate the same checkpoint twice and require identical metrics; kill training mid-epoch, resume, and compare the loss curve with an uninterrupted run.

</details>

**Follow-ups:**

- The model no longer fits in one GPU's memory with this batch size. What are your options? *(Gradient accumulation over micro-batches, dividing the loss by the number of accumulation steps; activation checkpointing; mixed precision; then FSDP or ZeRO sharding.)*
- How do you make this distributed with DDP? *(Wrap the model in `DistributedDataParallel`, use a `DistributedSampler` and call its `set_epoch` each epoch, save checkpoints from rank 0 only, and average metrics across ranks.)*
- Resuming mid-epoch replays some batches. Does it matter? *(For large datasets usually not; for exact reproducibility, save the sampler position or count batches and skip ahead.)*
- After early stopping, which weights do you ship? *(The best validation checkpoint saved as `ckpt.pt.best`, not the last weights; then confirm on a held-out test set that was never used for early stopping.)*

**Red flags:**

- Calling `optimizer.step()` before `loss.backward()`, or never clearing gradients.
- Evaluating in training mode, or computing evaluation inside the autograd graph.
- Saving only `model.state_dict()` and expecting an identical resumed run.

### Principal

#### Q38.18 — A LoRA layer and adapting an existing model
`Level: Principal` · `Type: Coding` · `Time: ~35 min`

**Ask:** Implement `LoRALinear`, a PyTorch module that wraps an existing `nn.Linear`, freezes its weights and adds a trainable low-rank update $\Delta W = \frac{\alpha}{r} B A$, with $A \in \mathbb{R}^{r \times d_{\text{in}}}$ and $B \in \mathbb{R}^{d_{\text{out}} \times r}$. Include dropout on the adapter input, `merge()` and `unmerge()` for inference, and a function that wraps the `q_proj` and `v_proj` layers of an existing model and reports how many parameters are trainable. Then discuss how you would choose the rank and serve many adapters.

**Listen for:**

- $B$ initialised to zero so the adapted model starts identical to the base model.
- Computing the update as two thin matrix multiplications, never forming the full $\Delta W$ during training.
- The $\alpha / r$ scaling and why it decouples the learning rate from the rank.
- Correct freezing, and module replacement that does not mutate a module tree while iterating over it.
- Principal-level judgement: when LoRA is the right tool, how to choose targets and rank, and how serving changes.

<details markdown="1">
<summary>Model answer</summary>

**Approach.** Full fine-tuning updates every weight. LoRA (low-rank adaptation) instead keeps the pretrained weight $W$ frozen and learns a small update that is the product of two thin matrices:

$$
y = W x + \frac{\alpha}{r} B A x
$$

Here $x$ is the input vector, $r$ is the rank (typically 4 to 64), and $\alpha$ is a constant. For a $4096 \times 4096$ projection, full fine-tuning trains about 16.8 million parameters; LoRA with $r = 8$ trains $8 \times 4096 \times 2 \approx 65{,}500$, about 0.4%. Optimiser state shrinks by the same factor, which is where most of the memory saving comes from.

Three details matter:

- **Initialisation.** $A$ starts random and $B$ starts at zero, so $BA = 0$ and the model's output is unchanged at step 0. Training starts exactly from the pretrained behaviour.
- **Scaling by $\alpha / r$.** The size of the update would otherwise grow with $r$. Dividing by $r$ keeps its scale roughly constant, so the same learning rate works across ranks.
- **Merging.** After training, $\frac{\alpha}{r} BA$ can be added into $W$ once. The merged model has exactly the original architecture and no extra inference cost.

The code below targets PyTorch 2.x.

```python
import math

import torch
from torch import nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """y = x W^T + b + (alpha / r) * dropout(x) A^T B^T, with W and b frozen."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0, dropout: float = 0.0):
        super().__init__()
        if r <= 0:
            raise ValueError("rank r must be positive")
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.r = r
        self.scaling = alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features))   # (r, in)
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))  # (out, r), zero init
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))  # same scheme as nn.Linear
        self.dropout = nn.Dropout(dropout)
        self.merged = False

    def delta_weight(self) -> torch.Tensor:
        return (self.lora_B @ self.lora_A) * self.scaling  # (out, in)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if self.merged:
            return y
        # Two thin matmuls, (.., in) -> (.., r) -> (.., out); never form the (out, in) update.
        return y + F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B) * self.scaling

    @torch.no_grad()
    def merge(self):
        """Fold the adapter into W for inference: zero extra latency."""
        if not self.merged:
            self.base.weight += self.delta_weight().to(self.base.weight.dtype)
            self.merged = True

    @torch.no_grad()
    def unmerge(self):
        if self.merged:
            self.base.weight -= self.delta_weight().to(self.base.weight.dtype)
            self.merged = False


def apply_lora(model: nn.Module, target_names=("q_proj", "v_proj"), r=8, alpha=16.0, dropout=0.05):
    """Freeze every parameter, then replace matching nn.Linear children with LoRALinear."""
    for p in model.parameters():
        p.requires_grad_(False)
    targets = []
    for parent_name, parent in model.named_modules():
        for child_name, child in parent.named_children():
            if child_name in target_names and isinstance(child, nn.Linear):
                targets.append((parent, child_name, child))
    for parent, child_name, child in targets:  # replace after iterating, never during
        setattr(parent, child_name, LoRALinear(child, r=r, alpha=alpha, dropout=dropout))
    return model


def count_parameters(model: nn.Module):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


class ToyAttention(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.q_proj = nn.Linear(d, d)
        self.k_proj = nn.Linear(d, d)
        self.v_proj = nn.Linear(d, d)
        self.o_proj = nn.Linear(d, d)

    def forward(self, x):
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        att = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1]), dim=-1)
        return self.o_proj(att @ v)


if __name__ == "__main__":
    torch.manual_seed(0)
    d, layers, r = 64, 2, 4
    model = nn.Sequential(*[ToyAttention(d) for _ in range(layers)])
    x = torch.randn(3, 10, d)
    with torch.no_grad():
        before = model(x)

    apply_lora(model, r=r, alpha=8.0, dropout=0.0)
    trainable, total = count_parameters(model)
    # Two adapted projections per layer, each with A (r x d) and B (d x r).
    assert trainable == layers * 2 * (r * d + d * r), trainable
    with torch.no_grad():
        assert torch.allclose(model(x), before, atol=1e-6)  # B = 0: exact no-op at start

    # Give the adapters non-zero weights, then check merge and unmerge are exact.
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, LoRALinear):
                m.lora_B.normal_(std=0.02)
        unmerged = model(x)
        for m in model.modules():
            if isinstance(m, LoRALinear):
                m.merge()
        assert torch.allclose(model(x), unmerged, atol=1e-5)
        for m in model.modules():
            if isinstance(m, LoRALinear):
                m.unmerge()
        assert torch.allclose(model(x), unmerged, atol=1e-5)

    # Only the adapters receive gradients.
    model(x).sum().backward()
    for name, p in model.named_parameters():
        assert (p.grad is not None) == ("lora_" in name), name
    print(f"trainable {trainable} of {total} parameters ({100 * trainable / total:.2f}%)")
    print("LoRA: all tests passed")
```

**Why it works / walkthrough.**

- `F.linear(F.linear(x, A), B)` computes $x A^\top B^\top$ through an $r$-dimensional bottleneck: $O(r (d_{\text{in}} + d_{\text{out}}))$ per token instead of $O(d_{\text{in}} d_{\text{out}})$ for forming $\Delta W$.
- `apply_lora` first freezes *everything*, so the only trainable parameters are the new adapter matrices. It collects the targets first and replaces them afterwards, because calling `setattr` while iterating `named_modules()` changes the tree being traversed.
- `merge()` and `unmerge()` run under `torch.no_grad()` and modify the frozen weight in place. The test checks that merged and unmerged models produce the same outputs, and that the untrained adapter is an exact no-op.
- The final test checks that gradients reach only parameters whose names contain `lora_`.

**Complexity.** Trainable parameters per adapted layer are $r (d_{\text{in}} + d_{\text{out}})$. Extra compute per token is the same order, typically under 1% of the layer's cost for small $r$; after merging it is zero.

**Testing it.** The three checks above: exact no-op at initialisation, exact merge and unmerge, and gradients only on adapter parameters. On a real model, also confirm that the optimiser receives only the trainable parameters and that a short fine-tune reduces the task loss.

</details>

**Follow-ups:**

- How do you choose the rank and which layers to adapt? *(Start with all attention and MLP projections at a small rank such as 8 or 16, then sweep; spreading a fixed parameter budget across more layers usually beats a high rank on few layers.)*
- You need to serve 500 customer-specific adapters on one base model. What changes? *(Do not merge: keep one base model in memory and apply each request's adapter on the fly, batching requests with different adapters using kernels designed for this, as in S-LoRA or Punica; adapters are megabytes each, so they can be swapped between host and GPU memory.)*
- What is QLoRA? *(The frozen base weights are stored in 4-bit NF4 quantisation and dequantised on the fly, while the adapters train in higher precision; it fits much larger models on one GPU, with some speed cost.)*
- When does LoRA underperform full fine-tuning? *(When the task needs large changes in what the model knows or does, such as continued pretraining on a new domain or language, or substantial changes to reasoning; low rank limits how far the model can move.)*

**Red flags:**

- Initialising both $A$ and $B$ randomly, so the model changes before any training.
- Forming the full $d_{\text{out}} \times d_{\text{in}}$ update matrix in every forward pass.
- Forgetting to freeze the base weights, so the whole model trains and none of the memory saving materialises.

#### Q38.19 — A two-tower retrieval model with in-batch negatives
`Level: Principal` · `Type: Coding` · `Time: ~40 min`

**Ask:** In PyTorch, build a two-tower retrieval model. The user tower combines a user ID embedding with the mean of the embeddings of the user's watch history (variable length, so use `nn.EmbeddingBag` with offsets). The item tower combines item ID and category embeddings. Both towers output L2-normalised vectors. Train with an in-batch softmax loss with a temperature and a logQ correction, mask accidental hits, write one training step, and export all item embeddings for an approximate nearest-neighbour index. Then discuss how you would take this to production.

**Listen for:**

- Normalised outputs, a temperature, and an explanation of why both matter.
- The logQ correction applied to every column, with a clear account of what bias it removes.
- Masking duplicate items in the batch so they are not treated as negatives.
- `EmbeddingBag` with offsets instead of padding for variable-length histories.
- Export done under `eval()` and `no_grad()`, with a version tag, and a production plan that covers index refresh, negatives and serving.

<details markdown="1">
<summary>Model answer</summary>

**Approach.** A two-tower model scores a user-item pair by the dot product of two separately computed vectors, $s(u, i) = \langle f(u), g(i) \rangle$. Because item vectors do not depend on the user, all of them can be computed offline and placed in a nearest-neighbour index; serving then needs only one user-tower pass and an index lookup. [Chapter 6](./06_bi_encoders_and_contrastive_learning.md) covers the theory in depth.

**In-batch softmax.** For a batch of $B$ (user, positive item) pairs, every other row's item acts as a negative. With unit vectors and temperature $\tau$, the logits form a $B \times B$ matrix $S_{bj} = \langle f(u_b), g(i_j) \rangle / \tau$, and the loss is cross-entropy with the diagonal as the correct class. The temperature matters because cosine scores lie in $[-1, 1]$; dividing by a small $\tau$ such as 0.05 spreads them enough for softmax to make sharp distinctions.

**logQ correction.** In-batch negatives are drawn in proportion to how often items appear in training data, so popular items appear as negatives far more often than in a uniform sample, and the model learns to push them down too far. Subtracting the log of each item's sampling probability $Q(j)$ from its column corrects this:

$$
S_{bj} \leftarrow \frac{\langle f(u_b), g(i_j) \rangle}{\tau} - \log Q(i_j)
$$

**Accidental hits.** When the same item is the positive for two rows of a batch, it appears as a "negative" for each of those rows even though it is correct. Setting those entries to $-\infty$ removes them from the softmax.

The code below targets PyTorch 2.x.

```python
import torch
from torch import nn
import torch.nn.functional as F


class UserTower(nn.Module):
    def __init__(self, n_users, n_items, dim=64, out_dim=32):
        super().__init__()
        self.user_emb = nn.Embedding(n_users, dim)
        # Variable-length watch history -> one vector, without padding.
        self.history = nn.EmbeddingBag(n_items, dim, mode="mean")
        self.mlp = nn.Sequential(nn.Linear(2 * dim, 128), nn.ReLU(), nn.Linear(128, out_dim))

    def forward(self, user_ids, hist_ids, hist_offsets):
        h = torch.cat([self.user_emb(user_ids), self.history(hist_ids, hist_offsets)], dim=-1)
        return F.normalize(self.mlp(h), dim=-1)  # unit length: score = cosine


class ItemTower(nn.Module):
    def __init__(self, n_items, n_categories, dim=64, out_dim=32):
        super().__init__()
        self.item_emb = nn.Embedding(n_items, dim)
        self.cat_emb = nn.Embedding(n_categories, dim)
        self.mlp = nn.Sequential(nn.Linear(2 * dim, 128), nn.ReLU(), nn.Linear(128, out_dim))

    def forward(self, item_ids, cat_ids):
        h = torch.cat([self.item_emb(item_ids), self.cat_emb(cat_ids)], dim=-1)
        return F.normalize(self.mlp(h), dim=-1)


class TwoTower(nn.Module):
    def __init__(self, n_users, n_items, n_categories, out_dim=32, temperature=0.05):
        super().__init__()
        self.user_tower = UserTower(n_users, n_items, out_dim=out_dim)
        self.item_tower = ItemTower(n_items, n_categories, out_dim=out_dim)
        self.temperature = temperature


def in_batch_softmax_loss(user_vecs, item_vecs, item_ids, log_q, temperature):
    """Sampled softmax over the batch's items, with logQ correction and accidental-hit masking.

    user_vecs, item_vecs: (B, D) unit vectors; row b's positive is item b.
    log_q: (B,) log sampling probability of each batch item (its frequency in training data).
    """
    logits = user_vecs @ item_vecs.T / temperature           # (B, B)
    logits = logits - log_q.unsqueeze(0)                     # correct column j by log Q(item_j)
    # The same item can be the positive for several rows; those duplicates are not negatives.
    same_item = item_ids.unsqueeze(0) == item_ids.unsqueeze(1)
    eye = torch.eye(len(item_ids), dtype=torch.bool, device=logits.device)
    logits = logits.masked_fill(same_item & ~eye, float("-inf"))
    labels = torch.arange(len(item_ids), device=logits.device)
    return F.cross_entropy(logits, labels)


def train_step(model, optimizer, batch, log_q_table):
    model.train()
    u = model.user_tower(batch["user_ids"], batch["hist_ids"], batch["hist_offsets"])
    v = model.item_tower(batch["item_ids"], batch["cat_ids"])
    loss = in_batch_softmax_loss(u, v, batch["item_ids"], log_q_table[batch["item_ids"]],
                                 model.temperature)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return loss.item()


@torch.no_grad()
def export_item_embeddings(model, item_cats, batch_size=4096, version="v1"):
    """Embed the whole catalogue for an ANN index. Returns a dict ready to save."""
    model.eval()
    n_items = len(item_cats)
    chunks = []
    for start in range(0, n_items, batch_size):
        ids = torch.arange(start, min(start + batch_size, n_items))
        chunks.append(model.item_tower(ids, item_cats[ids]).to(torch.float16))
    return {"version": version, "item_ids": torch.arange(n_items), "embeddings": torch.cat(chunks)}


def make_batch(user_ids, histories, item_ids, item_cats):
    flat = [i for h in histories for i in h]
    lengths = [len(h) for h in histories]
    offsets = [0]
    for n in lengths[:-1]:
        offsets.append(offsets[-1] + n)
    return {
        "user_ids": torch.tensor(user_ids),
        "hist_ids": torch.tensor(flat),
        "hist_offsets": torch.tensor(offsets),
        "item_ids": torch.tensor(item_ids),
        "cat_ids": item_cats[torch.tensor(item_ids)],
    }


if __name__ == "__main__":
    torch.manual_seed(0)
    n_users, n_items, n_cats, batch = 200, 500, 10, 64
    item_cats = torch.randint(0, n_cats, (n_items,))
    # Popularity follows a Zipf-like law; each user prefers one category.
    popularity = 1.0 / torch.arange(1, n_items + 1, dtype=torch.float)
    user_pref = torch.randint(0, n_cats, (n_users,))

    def sample_positive(u):
        weights = popularity * (item_cats == user_pref[u]).float() + 1e-3 * popularity
        return int(torch.multinomial(weights, 1))

    log_q_table = torch.log(popularity / popularity.sum())  # in practice: streaming frequency estimates
    model = TwoTower(n_users, n_items, n_cats)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)

    losses = []
    for step in range(300):
        users = torch.randint(0, n_users, (batch,)).tolist()
        hists = [[sample_positive(u) for _ in range(int(torch.randint(1, 6, (1,))))] for u in users]
        items = [sample_positive(u) for u in users]
        losses.append(train_step(model, opt, make_batch(users, hists, items, item_cats), log_q_table))
    assert sum(losses[-20:]) / 20 < sum(losses[:20]) / 20, "loss should decrease"

    export = export_item_embeddings(model, item_cats)
    norms = export["embeddings"].float().norm(dim=-1)
    assert export["embeddings"].shape == (n_items, 32)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-2)
    print(f"loss {sum(losses[:20]) / 20:.3f} -> {sum(losses[-20:]) / 20:.3f}")
    print("two-tower: all tests passed")
```

**Why it works / walkthrough.**

- **`nn.EmbeddingBag(..., mode="mean")`** takes a flat tensor of all history IDs in the batch and an `offsets` tensor marking where each user's history starts. It averages each user's embeddings in one fused operation, with no padding and no wasted compute.
- **`F.normalize`** makes every output unit length, so dot products are cosine similarities. This removes the vector length as a free parameter that the model would otherwise use to encode popularity.
- **`log_q` is subtracted from columns** (`unsqueeze(0)` broadcasts it across rows), because the correction belongs to the *item* that was sampled, whichever user it is scored against. In production, $Q$ comes from a streaming frequency estimate rather than a fixed table.
- **The mask** keeps the diagonal (the true positive) and removes only the off-diagonal duplicates.
- **Export** runs the item tower over the whole catalogue in chunks, stores float16 vectors to halve index memory, and attaches a version tag. Queries must always be embedded with the same model version as the index.

**Complexity.** The loss costs $O(B^2 D)$ per batch for the score matrix, which is negligible next to the towers for typical batch sizes. Export costs one item-tower pass per item; at 100 million items that is a large but embarrassingly parallel batch job.

**Testing it.** Check that the loss decreases on synthetic data with a known structure; that exported embeddings have unit norm and the expected shape; that duplicated positives in a batch are masked; and offline, that recall@K against held-out interactions beats a popularity baseline.

</details>

**Follow-ups:**

- In-batch negatives are mostly easy. How do you add hard negatives? *(Mine them from the current ANN index, excluding known positives; mix them with in-batch and uniformly sampled negatives; watch for false negatives, which hurt most when they are hardest.)*
- Why mix in uniformly sampled negatives? *(In-batch negatives under-represent the long tail; a uniform sample, with its own logQ term, teaches the model about tail items it would otherwise never see as negatives.)*
- You retrain the item tower weekly. What happens to the index and to cached user vectors? *(New item vectors live in a different space; rebuild the index and switch queries and index atomically by version, or train with a backward-compatibility loss; see [Chapter 22](./22_production_ml_systems.md).)*
- The user tower must run within 10 ms. What do you change? *(Precompute the slow-moving parts offline, keep only session features online, shrink the MLP, and cache user vectors with a short time-to-live.)*

**Red flags:**

- Unnormalised vectors with no temperature, or a temperature with no explanation.
- Applying logQ to rows instead of columns, or not knowing which bias it corrects.
- Exporting embeddings in training mode, or without a version that ties index to model.

## Case study / design exercise

**Prompt (45-minute pair-programming round).** "Here is a 60-line PyTorch script that trains a small text classifier. Validation accuracy is stuck at chance, training loss decreases slowly, and evaluation results change from run to run even with the same checkpoint. Find and fix the bugs, then add the minimum set of tests that would have caught them."

The interviewer shares a script with five planted bugs:

1. `optimizer.zero_grad()` is never called, so gradients accumulate across steps.
2. The loss uses `nn.CrossEntropyLoss` on logits that already went through `softmax`.
3. Evaluation runs without `model.eval()`, so dropout stays active and results vary.
4. Evaluation runs without `torch.no_grad()`, so memory grows over the loop.
5. Labels are shuffled independently of inputs by a buggy custom `collate_fn`.

**Expected phases.**

1. **Read before running (5 min):** skim the whole script and state hypotheses.
2. **Reproduce and isolate (15 min):** overfit a single batch. A correct model and loop must drive training loss near zero on 32 examples; failing that points to the loop, loss or data, not the model's capacity.
3. **Fix (15 min):** fix each bug with a one-line explanation of its symptom.
4. **Prevent (10 min):** add tests and guards.

**Rubric.**

| Area | Meets bar (Staff) | Exceeds bar (Principal) |
| --- | --- | --- |
| Diagnosis | Finds at least four bugs and explains each symptom | Finds all five quickly by forming hypotheses from symptoms before reading line by line |
| Method | Uses the single-batch overfit test | Adds assertions on shapes, label distributions and gradient norms as permanent guards |
| Testing | Writes a test that compares evaluation output across two runs | Proposes a small CI suite: overfit test, determinism test, data-pipeline test |
| Communication | Explains fixes clearly | Generalises into a checklist for the team's training code |

<details markdown="1">
<summary>Reference solution sketch</summary>

**Symptom to bug mapping.**

- *Loss decreases slowly and erratically* matches missing `zero_grad`: each step applies the sum of all past gradients, an ever-growing effective learning rate in a stale direction.
- *Validation accuracy at chance* matches shuffled labels (the model cannot learn a relationship that was destroyed) and, to a lesser extent, double softmax.
- *Evaluation varies between runs of the same checkpoint* matches missing `model.eval()`: dropout is active at evaluation.
- *Memory grows during evaluation* matches missing `torch.no_grad()`: autograd keeps every evaluation graph alive while their outputs are stored.

**Why double softmax hurts.** `CrossEntropyLoss` applies `log_softmax` internally. Feeding it probabilities squashes the input range to $[0, 1]$, so the second softmax produces nearly uniform outputs and tiny gradients; the model learns slowly and the loss plateaus far above zero.

**The single-batch overfit test.** Take one batch of 32 examples and train for 200 steps. With the bugs present, the loss fails to approach zero because the labels are permuted relative to the inputs and the gradients accumulate. After the fixes, the loss falls below 0.01. This test runs in seconds and catches most loop, loss and data bugs.

**Permanent guards.**

- An assertion that a batch's labels match a reference mapping on a fixed sample (catches the `collate_fn` bug).
- A determinism test: evaluate the same checkpoint twice and require identical metrics (catches missing `eval()`).
- A check that the model's final layer returns raw logits (no softmax module) when used with `CrossEntropyLoss`.
- A memory check: peak memory during evaluation stays flat across batches (catches missing `no_grad`).

</details>

## Rapid-fire round

1. What is the gradient of softmax cross-entropy with respect to the logits?
2. Why subtract the maximum before computing softmax?
3. What does `keepdims=True` change, and why does it matter?
4. What is the gradient of a bias that was broadcast across a batch?
5. What relative error indicates a correct gradient in a float64 gradient check?
6. Why does inverted dropout divide by $1 - p$ during training?
7. What is the He initialisation variance for a ReLU layer with fan-in $n$?
8. Why does AdamW differ from Adam with L2 regularisation?
9. Why is BatchNorm awkward for transformers and variable-length sequences?
10. Why is $B$ initialised to zero in a LoRA layer?
11. What are the three calls in a PyTorch training step, in order?
12. What does `torch.no_grad()` save during evaluation?
13. How does k-means++ choose initial centroids?
14. In BPE, what determines the order in which merges are applied when encoding?

<details markdown="1">
<summary>Answers</summary>

1. $(p - y)$ for each example, divided by $N$ when the loss is averaged over the batch.
2. Softmax is unchanged by adding a constant to all logits, and subtracting the maximum keeps every exponent at or below 0, preventing overflow.
3. The reduced axis is kept with size 1, so the result broadcasts back against the original array along the right axis.
4. The sum of the upstream gradient over the broadcast axis, for example `dout.sum(axis=0)`.
5. Below about $10^{-7}$; errors around $10^{-2}$ or larger indicate a bug.
6. So the expected value of each activation is the same in training and evaluation, which means no rescaling is needed at evaluation time.
7. $2/n$, so the variance of activations is preserved through ReLU layers.
8. AdamW applies weight decay directly to the weights; with Adam plus L2 the penalty's gradient is divided by the adaptive denominator, so heavily updated weights are regularised less.
9. It normalises across the batch, so it depends on batch size and padding and behaves differently between training and inference; LayerNorm normalises each token independently.
10. So the adapter starts as an exact no-op and fine-tuning begins from the pretrained model's behaviour.
11. `optimizer.zero_grad()`, `loss.backward()`, `optimizer.step()`.
12. It stops autograd from recording the graph, saving the memory of stored activations and the compute of graph bookkeeping.
13. The first centroid is chosen uniformly; each next centroid is sampled with probability proportional to the squared distance to the nearest centroid already chosen.
14. The rank of each merge in the learned merge list: at each step, apply the earliest-learned merge that appears in the current sequence.

</details>

## Preparation notes for candidates

Practise each exercise in this chapter from a blank file with a timer, aiming for 20-30 minutes, then compare against the model answer. Write the shapes and equations first, out loud. Always finish with a test: a gradient check for anything with a backward pass, a comparison against a simple reference for anything else.

The common traps are small: a missing `keepdims`, a transpose in the wrong place, forgetting to divide by the batch size, dropout left on at evaluation, the bias gradient not summed over the batch. Keep a personal checklist of the ones you hit and run through it before saying "done".

Finally, practise explaining what changes in production. One sentence about precision, memory or fused kernels at the end of each exercise is often what moves an assessment from Senior to Staff.

## Further reading

- Goodfellow, Bengio and Courville, 2016, *Deep Learning* — chapters 6-8 cover backpropagation, regularisation and optimisation in depth.
- Karpathy, *CS231n: Convolutional Neural Networks for Visual Recognition* course notes (Stanford) — the classic treatment of gradient checking, backpropagation by hand and numerical stability.
- Karpathy, *micrograd* and *Neural Networks: Zero to Hero* — a tiny autograd engine and a from-scratch path to transformers.
- Ioffe and Szegedy, 2015, *Batch Normalization*; Ba, Kiros and Hinton, 2016, *Layer Normalization* — the original normalisation papers.
- Kingma and Ba, 2015, *Adam: A Method for Stochastic Optimization*; Loshchilov and Hutter, 2019, *Decoupled Weight Decay Regularization* — Adam and AdamW.
- Sennrich, Haddow and Birch, 2016, *Neural Machine Translation of Rare Words with Subword Units* — byte-pair encoding for tokenisation.
- Hu et al., 2022, *LoRA: Low-Rank Adaptation of Large Language Models* — the LoRA method.
- Arthur and Vassilvitskii, 2007, *k-means++: The Advantages of Careful Seeding* — the initialisation used in the k-means exercise.
- Koren, Bell and Volinsky, 2009, *Matrix Factorization Techniques for Recommender Systems* — the matrix factorisation exercise.
- The PyTorch documentation on automatic mixed precision and on saving and loading checkpoints — the reference for the training-loop exercise.
