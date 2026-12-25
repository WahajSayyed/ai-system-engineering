# Chapter 3: From PPO to GRPO

**Part 1: Foundations | Level: Beginner | Estimated time: 60-75 minutes**

---

## Learning objectives

By the end of this chapter you will be able to:

1. Explain how PPO works at a high level and why it became the standard for RL on language models.
2. Describe the cost PPO pays for its value model (critic), and why that cost hurts for LLMs.
3. Explain what GRPO changes: it replaces the learned critic with the average of a *group* of rollouts.
4. Compute group-relative advantages by hand, including the standard-deviation normalization.
5. Explain how group size affects noise, cost and the number of groups that produce no learning signal.
6. Understand how a single trajectory-level advantage is applied to a multi-step agent.

Prerequisite: Chapter 2 (advantage, baseline, policy gradient).

---

## 1. Where we are

Chapter 2 ended with the idea that a policy gradient pushes up the probability of actions with a **positive advantage** and pushes down those with a **negative advantage**, where

```
advantage = reward − baseline
```

and the choice of baseline is what separates the algorithms. This chapter covers the two you need to know:

- **PPO** (Proximal Policy Optimization): the classic. It *learns* a baseline with a separate neural network.
- **GRPO** (Group Relative Policy Optimization): the one ART uses. It *computes* a baseline from a group of rollouts, with no extra network.

---

## 2. PPO in one page

PPO (Schulman et al., 2017) was the workhorse of RLHF, the process used to align chat models with human preferences. A PPO training setup for an LLM involves several models:

| Model | Role |
|---|---|
| **Policy** (actor) | The LLM being trained |
| **Reference model** | A frozen copy of the starting model, used to keep the policy from drifting too far |
| **Reward model** (or reward function) | Scores outputs |
| **Value model** (critic) | Predicts the expected reward from a given state; this is PPO's learned baseline |

### The value model and GAE

The critic estimates "how good is this situation, on average?" Subtracting that estimate from the actual outcome gives the advantage: *did this turn out better or worse than the critic expected?* PPO typically combines the critic with **Generalized Advantage Estimation (GAE)** to get a smooth per-token advantage.

### The clipped objective

The second key idea in PPO is a safety rail on how far one update can move the policy. For each action, compute the **probability ratio**:

```
ratio = π_new(action | state) / π_old(action | state)
```

A ratio of 1.0 means "no change", 1.2 means "20% more likely than before". PPO maximizes:

```
min( ratio × A ,  clip(ratio, 1−ε, 1+ε) × A )
```

with a small ε (commonly 0.2). In words: *improve the policy, but don't reward moves that push the ratio outside [0.8, 1.2].* Here is how it behaves (ε = 0.2, values computed with the code in Section 9):

| Advantage | Ratio | Objective | What happens |
|---|---|---|---|
| +1 | 0.7 | +0.700 | Still increasing the ratio is encouraged (gradient flows) |
| +1 | 1.0 | +1.000 | Starting point |
| +1 | 1.1 | +1.100 | Gradient flows |
| +1 | 1.3 | +1.200 | **Clipped**: no more credit for pushing higher, so no gradient |
| −1 | 1.3 | −1.300 | Not clipped: a bad action that became *more* likely is still penalized |
| −1 | 0.9 | −0.900 | Gradient flows |
| −1 | 0.7 | −0.800 | **Clipped**: it has already been pushed down enough, so no gradient |

The effect: each update takes a bounded step. Large, destabilizing jumps are discouraged. This "trust region" idea is what GRPO inherits from PPO.

### The KL penalty

Many setups also add a **KL divergence penalty** that measures how far the policy has moved from the reference model and subtracts a scaled version from the objective. It acts as a leash that keeps the model near its starting behavior. Whether and how strongly a given trainer applies it is a configuration choice (we'll look at ART's settings in Chapter 9).

---

## 3. The problem with the critic

For language models, the value model is expensive and awkward:

1. **It's as big as the policy.** The critic is typically initialized from a model of similar size. You're now training and holding two large networks.
2. **More memory and compute.** That matters a lot on a single GPU, and it is exactly the setting ART targets.
3. **It's hard to train well.** In many LLM tasks the reward arrives only at the very end of a long sequence. The critic must learn to predict, at every earlier token, what the final reward will be. That's a difficult regression problem, and a poorly trained critic produces a poor baseline and unstable training.
4. **More moving parts to tune.** Critic learning rate, GAE parameters, and so on.

This pushed researchers to ask: *can we get a baseline without training a second network?*

---

## 4. The GRPO idea

GRPO (introduced in the DeepSeekMath paper, Shao et al., 2024, and used in DeepSeek-R1) answers yes:

> **For each prompt, sample a group of G outputs. Use the group's own statistics as the baseline.**

For a group with rewards `r_1, ..., r_G`, the advantage of output `i` is:

```
A_i = (r_i − mean(r)) / std(r)
```

That's it. No value model. The "expected performance" is estimated empirically from the siblings, the other attempts at the same task.

The remaining machinery is borrowed from PPO: a clipped probability ratio and, optionally, a KL term. Written out, the objective for one prompt is roughly:

```
J = average over the G outputs and their tokens of
        min( ratio × A_i ,  clip(ratio, 1−ε, 1+ε) × A_i )
    − β × KL(policy ‖ reference)
```

Don't worry about memorizing it. The takeaway is **PPO's trust region plus a group-based baseline instead of a critic.**

### What this means for memory

| | PPO | GRPO |
|---|---|---|
| Policy model | Yes | Yes |
| Reference model | Yes (usually) | Optional, depending on KL use |
| Value model (critic) | **Yes**, same size as policy | **No** |
| Where the baseline comes from | A learned network | Average of the group's rewards |

Dropping the critic is a large part of why RL on LLMs became practical on modest hardware, and why ART can focus on a single model plus a LoRA adapter.

---

## 5. Worked examples: computing group advantages

All numbers below are produced by the code in Section 9. We show two versions: **mean-only** (`r − mean`, as in Chapter 2) and **mean/std** (full GRPO normalization).

### Example A: a clean split

Rewards: `[1, 0, 0, 1]`

| | Rollout 1 | Rollout 2 | Rollout 3 | Rollout 4 |
|---|---|---|---|---|
| Reward | 1 | 0 | 0 | 1 |
| Mean-only advantage | +0.5 | −0.5 | −0.5 | +0.5 |
| Mean/std advantage | +1.0 | −1.0 | −1.0 | +1.0 |

Rollouts 1 and 4 get pushed up, 2 and 3 pushed down, equally.

### Example B: graded rewards

Rewards: `[0.9, 0.7, 0.2, 0.4]`

| | Rollout 1 | Rollout 2 | Rollout 3 | Rollout 4 |
|---|---|---|---|---|
| Reward | 0.9 | 0.7 | 0.2 | 0.4 |
| Mean-only advantage | +0.35 | +0.15 | −0.35 | −0.15 |
| Mean/std advantage | +1.30 | +0.557 | −1.30 | −0.557 |

With graded rewards, the push is **proportional**: the best rollout is pushed up more than the second-best, and the worst is pushed down most. Partial credit gives the model a richer signal than pass/fail. This is exactly the kind of output RULER produces: scores that rank the rollouts within a group.

### Example C: everyone the same

Rewards: `[1, 1, 1, 1]`

All advantages are **0**, with or without normalization. The group teaches nothing. (This is the "zero signal" case from Chapter 2.)

### Example D: one rare success

Rewards: `[1, 0, 0, 0, 0, 0, 0, 0]`

| | Success | Each failure |
|---|---|---|
| Mean-only advantage | +0.875 | −0.125 |
| Mean/std advantage | +2.646 | −0.378 |

When success is rare, the one success is strongly reinforced and each failure is nudged down a little. Normalizing by the standard deviation amplifies this further. A rare success is very informative.

### Why divide by the standard deviation?

Dividing by `std` rescales every group to a similar spread, so that groups with small reward differences (e.g. all scores between 0.80 and 0.85) still produce meaningful advantages, and groups with large differences don't dominate. Whether to normalize by std is a design choice; Section 8 notes that some implementations vary on it.

Note: Python's `np.std` uses the population formula (divide by G), which is what the numbers here use. Some libraries use the sample formula (divide by G−1) and differ slightly.

---

## 6. Why group-relative works

Three reasons the group baseline is a good idea.

**1. It controls for task difficulty.** Every rollout in a group is for the *same* task. If the task is hard, all rewards are low, but the baseline is low too, so the better attempts still stand out. A learned critic has to figure out difficulty on its own. The group gets it for free.

**2. It only needs comparisons.** GRPO doesn't care about the absolute scale of your reward. It only uses *which attempts did better than their siblings, and by how much.* That's why a ranking-based reward like RULER fits so naturally: you don't need a perfectly calibrated score, just a good ordering within each group. (Chapter 14 builds on this.)

**3. It's simple and cheap.** No second model to train, no GAE to tune.

The trade-off is that the baseline is **estimated from only G samples**, so it is noisy. That brings us to group size.

---

## 7. Group size: the key knob

How many rollouts per task, `G`? Two effects pull in opposite directions.

### Effect 1: a noisier baseline with fewer samples

The group mean is an estimate of the model's true average performance on the task. Suppose the true success rate is 50% and rewards are 0/1. The standard deviation of the group-mean estimate, measured over 20,000 simulated groups, is:

| Group size G | Std of the baseline estimate |
|---|---|
| 2 | 0.352 |
| 4 | 0.249 |
| 8 | 0.178 |
| 16 | 0.124 |
| 32 | 0.089 |

It falls with roughly `1/√G`. Going from 8 to 32 rollouts only cuts the baseline noise by half, because of the square root.

### Effect 2: wasted groups when every rollout scores the same

If all rollouts in a group score identically, advantages are zero and the group is wasted. The chance of that, for G = 8 and 0/1 rewards with success rate `p`:

| Success rate p | P(all 8 identical) |
|---|---|
| 0.05 | 66.3% |
| 0.20 | 16.8% |
| 0.50 | 0.8% |
| 0.80 | 16.8% |
| 0.95 | 66.3% |

Tasks the model almost always fails or almost always solves produce mostly dead groups. The best learning happens on tasks of **intermediate difficulty**, where some rollouts succeed and some fail. Larger `G` helps by making an all-identical group less likely.

### The cost side

More rollouts per task means more inference, which is usually the dominant cost in agent RL, since each rollout may involve many model calls and tool executions. So:

- **Bigger G:** less noise, fewer dead groups, higher cost per step.
- **Smaller G:** cheaper, noisier, more dead groups.

There's no universal best value. We'll discuss practical ranges and ART's defaults in Chapter 9. Treat the tables above as intuition, not as settings to copy.

---

## 8. Variants and caveats

GRPO is an active research area, so you will see variations in papers and codebases. Without going deep, be aware that:

- **Std normalization is debated.** Dividing by std can over-weight groups with tiny reward differences and very easy or very hard tasks. Some follow-up work (for example "Dr. GRPO") proposes dropping it, and other variants change how the loss is averaged over tokens, since averaging per sequence can bias the model toward long or short outputs.
- **KL penalty:** some recent setups remove it entirely, others keep it.
- **Token-level vs sequence-level weighting** differs between implementations.
- **ART's exact choices** (normalization, KL handling, clipping settings) may differ from the textbook form above and may change between versions. This chapter teaches the *concept*. Chapter 9 covers the configurable parameters, and Chapter 26 reads the actual source.

> **Practical rule:** understand the idea (group baseline plus clipped, bounded updates), then check the docs or source of the version you're using for the specifics.

---

## 9. Code: computing group advantages

This is the script used to generate every number in this chapter. It uses only NumPy.

```python
import numpy as np

# 1. Group-relative advantages
def grpo_adv(r, normalize_std=True, eps=1e-8):
    r = np.asarray(r, dtype=float)
    a = r - r.mean()
    if normalize_std:
        a = a / (r.std() + eps)
    return a

for name, r in [("A", [1, 0, 0, 1]),
                ("B", [0.9, 0.7, 0.2, 0.4]),
                ("C", [1, 1, 1, 1]),
                ("D", [1, 0, 0, 0, 0, 0, 0, 0])]:
    print(name, r)
    print("  mean-only :", np.round(grpo_adv(r, False), 3))
    print("  mean/std  :", np.round(grpo_adv(r, True), 3))

# 2. PPO-style clipped objective for one sample
def clipped(ratio, adv, eps=0.2):
    return min(ratio * adv, np.clip(ratio, 1 - eps, 1 + eps) * adv)

print("\nclipped objective (eps=0.2)")
for adv in (+1.0, -1.0):
    for ratio in (0.7, 0.9, 1.0, 1.1, 1.3):
        print(f"  adv={adv:+.1f} ratio={ratio:.1f} -> {clipped(ratio, adv):+.3f}")

# 3. Group size vs baseline noise: true success rate p = 0.5
rng = np.random.default_rng(0)
print("\nstd of group-mean reward estimate (p=0.5, Bernoulli rewards)")
for G in (2, 4, 8, 16, 32):
    means = rng.binomial(G, 0.5, size=20000) / G
    print(f"  G={G:2d}  std={means.std():.3f}  (theory {np.sqrt(0.25/G):.3f})")

# 4. Fraction of groups with zero signal vs success rate, G = 8
print("\nP(all rewards identical) for G=8")
for p in (0.05, 0.2, 0.5, 0.8, 0.95):
    G = 8
    print(f"  p={p:.2f}  {p**G + (1-p)**G:.3f}")
```

Part of the output:

```
A [1, 0, 0, 1]
  mean-only : [ 0.5 -0.5 -0.5  0.5]
  mean/std  : [ 1. -1. -1.  1.]
B [0.9, 0.7, 0.2, 0.4]
  mean-only : [ 0.35  0.15 -0.35 -0.15]
  mean/std  : [ 1.3    0.557 -1.3   -0.557]
C [1, 1, 1, 1]
  mean-only : [0. 0. 0. 0.]
  mean/std  : [0. 0. 0. 0.]
D [1, 0, 0, 0, 0, 0, 0, 0]
  mean-only : [ 0.875 -0.125 -0.125 -0.125 -0.125 -0.125 -0.125 -0.125]
  mean/std  : [ 2.646 -0.378 -0.378 -0.378 -0.378 -0.378 -0.378 -0.378]
```

---

## 10. GRPO for multi-step agents

How does this apply when each rollout is a long agent run with many turns and tool calls?

1. **One reward, one advantage per trajectory.** The whole trajectory gets a single reward (your function's, or RULER's), and therefore a single advantage after comparison with the other trajectories in its group.
2. **That advantage is applied to the model's own outputs in the trajectory.** Every assistant message in a positive-advantage trajectory is made more likely; every assistant message in a negative-advantage trajectory is made less likely. Typically only tokens the model itself generated receive a training signal. Tool results and user messages are context, not something the model should learn to produce. (Chapter 7 shows how ART tracks this.)
3. **Credit assignment is statistical**, as in Chapter 2. A good search query in step 2 gets reinforced because, across many groups, trajectories containing that kind of query tend to land above their group average.

This is why a **trajectory group** is the unit ART works with: the group is the thing that supplies the baseline.

---

## 11. Common misconceptions

**"GRPO doesn't need a reward."**
It absolutely does. It just doesn't need a *value model*. The reward still has to come from somewhere (your function, a verifier, or RULER).

**"Group-relative means the absolute reward doesn't matter at all."**
Within a group, only differences matter. But across your whole training run the rewards still need to be *meaningful*: if your reward ranks bad behavior above good behavior, GRPO will faithfully learn the bad behavior.

**"More rollouts per group is always better."**
It reduces noise but costs more inference and shows diminishing returns (the 1/√G effect). The right size depends on task difficulty and budget.

**"A group with identical rewards is harmless."**
It's harmless but useless: it consumes compute and produces zero gradient signal. Too many such groups means your tasks are too easy, too hard, or your reward isn't discriminating.

**"GRPO is a single fixed formula."**
There are several variants, and implementations differ in normalization, KL use and loss averaging. Check the version you use.

---

## 12. Exercises

**Exercise 1: Advantages by hand.**
A group of 4 rollouts scores `[0.8, 0.6, 0.6, 0.2]`. Compute the mean-only advantages and the mean/std advantages (use the population std).

<details>
<summary>Answer</summary>
Mean = 0.55. Mean-only: `[+0.25, +0.05, +0.05, −0.35]`. Population std = √0.0475 ≈ 0.2179. Mean/std: `[+1.147, +0.229, +0.229, −1.606]`.
</details>

**Exercise 2: Dead groups.**
With G = 16 and a task the model solves with probability 0.9 on each rollout (0/1 reward), what is the chance that the whole group is identical? What does that tell you about training on this task?

<details>
<summary>Answer</summary>
P(all succeed) = 0.9¹⁶ ≈ 0.185, and P(all fail) = 0.1¹⁶ is negligible, so about 18.5% of groups are dead. The task is fairly easy for the current model; as it improves, the share of dead groups grows and the task becomes less useful, so you'd want harder tasks over time.
</details>

**Exercise 3: Clipping.**
With ε = 0.2, compute the clipped objective for (a) advantage +2 and ratio 1.5, and (b) advantage −2 and ratio 1.5. In which case does the gradient vanish?

<details>
<summary>Answer</summary>
(a) min(1.5 × 2, 1.2 × 2) = min(3.0, 2.4) = 2.4. The clipped term is chosen, so the gradient is zero: the action is already 50% more likely and a positive advantage gets no further credit. (b) min(1.5 × −2, 1.2 × −2) = min(−3.0, −2.4) = −3.0. The unclipped term is chosen, so the gradient flows: an action with a negative advantage that has become more likely is still penalized.
</details>

**Exercise 4: PPO vs GRPO.**
In two or three sentences, explain to a colleague what GRPO removes compared with PPO, and what it uses in its place.

<details>
<summary>Suggested answer</summary>
GRPO removes the learned value model (critic). In its place it uses the average (and spread) of the rewards of several rollouts for the same prompt as the baseline, so each rollout's advantage is how much better or worse it did than its siblings.
</details>

**Exercise 5: Experiment.**
Modify the script from Section 9:

a. Change the group-size loop to `(3, 5, 10, 50)` and check the noise against `√(0.25/G)`.
b. Compute P(all identical) for G = 4, 8 and 16 at p = 0.9. How quickly does larger G help?
c. Write a function that takes a list of rewards and returns `True` if the group has any learning signal (not all rewards equal). Use it on groups A to D.

**Exercise 6: Your project.**
Look at the agent task from Chapter 1, Exercise 4. Roughly how often would you expect the current model to succeed? Would your groups be mostly mixed, mostly all-fail or mostly all-succeed? What would you do if most were all-fail?

---

## 13. Chapter recap

- **PPO** improves a policy with a clipped probability ratio (a bounded step) and a learned **value model** that supplies the baseline.
- For LLMs, the critic is large, memory-hungry and hard to train, especially when rewards arrive only at the end.
- **GRPO** drops the critic. For each prompt it samples a **group** of rollouts and uses the group's mean (and std) as the baseline: `A_i = (r_i − mean) / std`.
- The group baseline automatically accounts for task difficulty, only needs *relative* comparisons, and is cheap, which is why it pairs well with a ranking-based reward like RULER.
- **Group size** trades noise (falls as 1/√G) and dead groups against inference cost. Tasks of intermediate difficulty give the most signal.
- For agents, each **trajectory** gets one advantage, applied to the model's own generated messages. The **trajectory group** is the unit of comparison.
- Implementations of GRPO vary; check the details of the version you run.

## Key terms

| Term | Meaning |
|---|---|
| PPO | Proximal Policy Optimization: policy gradient with a clipped update and a learned critic |
| Value model / critic | A network that predicts expected reward, used as PPO's baseline |
| GAE | Generalized Advantage Estimation: smooths per-token advantages from a critic |
| Probability ratio | New policy probability divided by old policy probability for an action |
| Clipping (ε) | Limit on how far the ratio can move before an action stops earning credit |
| KL penalty | Cost for drifting away from the reference model |
| GRPO | Group Relative Policy Optimization: PPO-style updates with a group-average baseline and no critic |
| Group size (G) | Number of rollouts sampled per task |
| Dead group | A group where all rewards are equal, giving zero advantage everywhere |
| Std normalization | Dividing advantages by the group's reward standard deviation |

## Further reading

- Schulman et al., *Proximal Policy Optimization Algorithms* (2017), arXiv:1707.06347
- Shao et al., *DeepSeekMath* (2024), arXiv:2402.03300, where GRPO is introduced
- DeepSeek-AI, *DeepSeek-R1* (2025), for GRPO at scale
- Liu et al., *Understanding R1-Zero-Like Training* (2025), for the "Dr. GRPO" critique of normalization and length bias
- ART documentation: https://art.openpipe.ai

---

**Next:** [Chapter 4: The ART Mental Model](chapter-04-the-art-mental-model.md) puts the vocabulary together: client and server, trajectories and trajectory groups, LoRA checkpoints and vLLM.
