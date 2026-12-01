Great question — they _do_ both use preference data, but they solve **different problems and operate at different levels**. Let’s break it down clearly.

---

# ✅ Core Difference (one-line intuition)

- **DPO (Direct Preference Optimization):** learns a **generative model** that produces better responses directly from preferences
- **Ranking algorithm:** learns a **scoring function** that ranks given candidates (does _not_ generate new text)

---

# 🧠 Conceptual View

## 1. Ranking Algorithm (Reward Model / Ranker)

### What it does

- Takes **multiple candidate outputs**
- Learns to assign a **score** so that:
    - preferred output > less preferred output
- Trained using pairwise comparisons like:
    
    ```
    (x, y_good, y_bad)
    ```
    

### Objective (simplified)

- Learn a function:
    
    ```
    r(x, y)
    ```
    
- Such that:
    
    ```
    r(x, y_good) > r(x, y_bad)
    ```
    

### Key properties

- ❌ Doesn’t generate text
- ✅ Only evaluates / compares outputs
- ✅ Often used as:
    - Reward model in RLHF
    - Re-ranking step in pipelines

---

## 2. DPO (Direct Preference Optimization)

### What it does

- Directly **updates the language model itself**
- Uses preference data to make the model:
    - assign higher probability to preferred outputs
    - lower probability to rejected ones

### Objective (intuition)

Instead of learning a separate reward model:

```
maximize log σ(β * (log πθ(y_good|x) - log πθ(y_bad|x)))
```

So it pushes:

```
πθ(y_good | x) ↑
πθ(y_bad  | x) ↓
```

### Key properties

- ✅ Updates the **generative model**
- ❌ No separate reward model needed
- ✅ No RL loop required
- ✅ Simple supervised-style training

---

# 🔍 Side-by-side comparison

|Aspect|Ranking Algorithm|DPO|
|---|---|---|
|Output|Score|Updated model|
|Role|Evaluates outputs|Generates outputs|
|Learns|Reward function r(x,y)|Policy π(y|
|Needs candidates at inference?|Yes|No|
|Used in generation?|Indirect (via reranking)|Directly|
|Training style|Supervised ranking|Preference-based likelihood optimization|
|RL required?|Often used in RLHF|No RL needed|

---

# 🧩 Pipeline Perspective

## Traditional RLHF pipeline:

```
1. Train base LM
2. Train reward model (ranking)
3. Do RL to optimize LM using reward
```

## DPO pipeline:

```
1. Train base LM
2. Directly optimize LM via preference pairs (DPO)
```

👉 DPO **removes the reward model + RL loop**

---

# 🧪 Why not just use ranking?

Because ranking alone:

- Can only say: “A is better than B”
- Cannot produce new outputs unless paired with:
    - sampling + reranking, or
    - RL optimization

---

# 🎯 Key Insight

Even though **both use preference data**, they model _different things_:

### Ranking:

> "Given outputs, which is better?"

### DPO:

> "Modify the model so it _naturally produces_ better outputs."

---

# 🧠 Analogy

Think of an essay grading system:

- **Ranking model** = teacher who grades essays
- **DPO** = training the student to _write better essays directly_

Both use feedback, but:

- one evaluates
- the other improves generation

---

# ⚡ When to use what?

### Use Ranking when:

- You want evaluation or re-ranking
- You need a reward signal for RL
- You already have candidate outputs

### Use DPO when:

- You want to fine-tune a generative model
- You want simpler training (no RL)
- You have pairwise preference data

---

# ✅ Final takeaway

> Preference data ≠ identical learning paradigm

- **Ranking models** learn a **comparison function**
- **DPO** learns a **better generator**

---

If you want, I can also show how DPO mathematically connects to reward models (there’s a neat equivalence via implicit rewards).