# PPO vs DPO as **gradient updates**

This is the cleanest way to see the difference.

---

## First: what gradients _mean_ here

When we say _“take a gradient step”_ in LLM training, we mean:

> Change model parameters so that **some sequences become more likely** and **others become less likely**

The only difference between PPO and DPO is **which sequences get pushed, and why**.

---

## PPO: gradient update (exact meaning)

### What PPO has available per update

For each rollout sample:

```
(prompt x, sampled answer y, reward r)
```

Plus:

- old log‑prob: `log π_old(y | x)`
- reference log‑prob: `log π_ref(y | x)`
- value prediction: `V(x)`

---

### PPO objective (simplified but faithful)

The **policy loss** PPO optimizes is:  
LPPO=−E[min⁡(ρA, clip(ρ,1−ϵ,1+ϵ)A)]LPPO​=−E[min(ρA, clip(ρ,1−ϵ,1+ϵ)A)]

Where:  
ρ=πθ(y∣x)πold(y∣x),A=r−V(x)ρ=πold​(y∣x)πθ​(y∣x)​,A=r−V(x)

---

### What gradient descent _actually does_

Let’s ignore clipping for a moment and look at the **core gradient**.

The policy gradient term is proportional to:  
∇θlog⁡πθ(y∣x) ⋅ A∇θ​logπθ​(y∣x) ⋅ A

So:

- If **A > 0**  
    → **increase** probability of _this exact sampled sequence_ y
    
- If **A < 0**  
    → **decrease** probability of y
    

Critically:

- PPO **only sees y**
- There is **no explicit “bad alternative”**
- The update is **self‑referential** (model judges its own samples)

---

### Add back the KL constraint

The reward already includes:  
r=rRM−β(log⁡πθ(y∣x)−log⁡πref(y∣x))r=rRM​−β(logπθ​(y∣x)−logπref​(y∣x))

So PPO gradients implicitly balance:

- increase probability for high‑reward samples
- decrease probability if drifting too far from reference

---

### Summary: PPO gradient update in words

> “For each answer I sampled, if it scored higher than expected, increase its probability a bit; if it scored worse, decrease it — but never too aggressively, and never too far from the reference model.”

---

## DPO: gradient update (exact meaning)

Now compare this with DPO.

---

### What DPO has available per update

For each training example:

```
(prompt x, preferred answer y⁺, rejected answer y⁻)
```

Plus:

- log‑probs under **policy**
- log‑probs under **reference**

No sampling. No reward. No value model.

---

### DPO loss

  
LDPO=−log⁡σ(β[(log⁡πθ(y+∣x)−log⁡πθ(y−∣x))−(log⁡πref(y+∣x)−log⁡πref(y−∣x))])LDPO​=−logσ(β[(logπθ​(y+∣x)−logπθ​(y−∣x))−(logπref​(y+∣x)−logπref​(y−∣x))])

---

### Gradient structure (key insight)

Take the gradient with respect to θ:  
∇θLDPO∝−β(∇log⁡πθ(y+∣x)−∇log⁡πθ(y−∣x))⋅(1−σ(Δ))∇θ​LDPO​∝−β(∇logπθ​(y+∣x)−∇logπθ​(y−∣x))⋅(1−σ(Δ))

This means:

- **Always increase probability of y⁺**
- **Always decrease probability of y⁻**
- Magnitude depends on how wrong the ordering is

There is:

- no baseline
- no sampling
- no self‑evaluation

---

### Summary: DPO gradient update in words

> “For this prompt, move probability mass from the rejected answer to the preferred answer, but only relative to how much the reference already prefers them.”

---

## PPO vs DPO — gradient comparison table

  

|Aspect|PPO|DPO|
|---|---|---|
|Aspect|PPO|DPO|
|---|---|---|
|What gradients act on|Sampled answer only|Explicit y⁺ and y⁻|
|Signal source|Scalar reward − baseline|Pairwise preference|
|Stochasticity|High (sampling)|None (offline data)|
|Uses value model|✅ Yes|❌ No|
|Update type|Self‑reinforcement|Contrastive reweighting|
|Failure mode|Reward hacking|Dataset bias|
|Stability|Needs clipping + KL|Stable by construction|

---

## Key takeaway (gradient view)

> **PPO pushes up or down whatever it samples;  
> DPO explicitly pushes probability from worse answers to better ones.**

That single difference explains **everything else**.

  

## Why PPO had to exist before DPO

Now the historical question.

This is not accidental — **DPO literally could not have existed earlier**.

---

Constraint #1: No large‑scale preference datasets

Constraint #2: RL theory precedes preference learning theory

Constraint #3: Counterfactual reasoning wasn’t explicit

Constraint #4: PPO solved a real, urgent problem