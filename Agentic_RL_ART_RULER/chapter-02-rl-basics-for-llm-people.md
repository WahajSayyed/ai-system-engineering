# Chapter 2: RL Basics for LLM People

**Part 1: Foundations | Level: Beginner | Estimated time: 60-75 minutes**

---

## Learning objectives

By the end of this chapter you will be able to:

1. Define the core RL vocabulary (agent, environment, state, action, reward, policy, episode, return) in terms an LLM engineer already knows.
2. Map each term onto an LLM agent: what the "state", "action" and "policy" are when the agent is a language model calling tools.
3. Explain why multi-step agents are harder to train than single-turn chat (sparse rewards and credit assignment).
4. Describe the policy-gradient idea in plain language: make good attempts more likely, bad attempts less likely.
5. Explain what an advantage is and why we subtract an average.
6. Run a tiny working example that shows a policy learning from rewards.

Prerequisite: Chapter 1. You should be comfortable with Python and basic probability. No RL background is assumed.

---

## 1. The RL loop in one picture

Reinforcement learning has two actors and one repeating exchange:

```
            action
   ┌──────────────────────┐
   │                      ▼
 AGENT                ENVIRONMENT
   ▲                      │
   └──────────────────────┘
      new state + reward
```

1. The **agent** looks at the current situation (the **state**).
2. It picks an **action**.
3. The **environment** responds with a new state and a **reward** (a number saying how that went).
4. Repeat until the task ends.

One full run from start to finish is an **episode**. In ART's vocabulary, an episode is a **rollout**, and the recorded messages plus the final reward form a **trajectory** (Chapter 1).

---

## 2. The vocabulary, mapped to LLM agents

| RL term | General meaning | In an LLM agent |
|---|---|---|
| **Agent** | The decision-maker | The language model plus the code that calls it |
| **Environment** | Everything the agent interacts with | Your tools, databases, simulators, the user |
| **State** | What the agent can see right now | The conversation so far: system prompt, user message, earlier tool calls and tool results |
| **Action** | A choice the agent makes | The assistant's next message: text and/or a tool call |
| **Reward** | Feedback number for how things went | A score for the attempt, e.g. correct answer = 1, wrong = 0 |
| **Policy** | The rule that maps state to action | The model itself: given the conversation, it produces a distribution over next outputs |
| **Episode** | One run from start to finish | One complete attempt at a task (a rollout) |
| **Return** | Total reward over an episode | The final score of the attempt |

### The policy is the LLM

This is the key mapping. A **policy** is a function that, given a state, gives a probability for each possible action. An LLM does exactly this:

- Input (state): the messages so far.
- Output: a probability distribution over the next token, and by sampling token after token, over the whole next message.

So "training the policy" means "changing the model's weights so that, in situations like these, it is more likely to produce the kinds of outputs that led to good outcomes." With ART, the weights that change are a small LoRA adapter.

### What counts as an action?

There are two reasonable views:

- **Token level:** every generated token is an action. This is how the math is usually written, because the model's probabilities are over tokens.
- **Message or turn level:** each assistant message (including a tool call) is an action. This is how you *think* about an agent when designing it.

Both views are consistent. A message is just a sequence of token-level actions, and its probability is the product of the token probabilities. You can keep the turn-level picture in your head and trust the token-level math underneath.

### Stochastic policies and sampling

LLMs are **stochastic**: with a non-zero temperature, the same state can produce different outputs. For RL this is a feature, not a bug. Variation between attempts is what gives the learning algorithm something to compare. If every rollout of a task were identical, there would be nothing to learn from.

This is why ART runs *several* rollouts per task and groups them (Chapter 3): the differences between them carry the signal.

---

## 3. Reward, return and discounting

### Reward

A **reward** is a number the environment (or you) assigns. Examples:

- 2048: +1 if the agent reaches the target tile, 0 otherwise (or a score based on the highest tile)
- Email agent: +1 for a correct, grounded answer, 0 for a wrong one
- Support agent: points for resolving the issue, minus points for unnecessary steps

Rewards can arrive after every step or only at the end.

### Return

The **return** is the total reward from some point onward. If rewards at each step are `r_1, r_2, ..., r_T`, the plain return is their sum.

Often a **discount factor** `γ` (gamma, between 0 and 1) is used so that nearer rewards count more than distant ones:

```
G = r_1 + γ·r_2 + γ²·r_3 + ... + γ^(T-1)·r_T
```

Small example: four steps, reward 0, 0, 0, then 1 at the end, with γ = 0.9.
The return from the start is 0.9³ × 1 = **0.729**. A reward received three steps later is worth 72.9% of one received immediately.

For most LLM-agent training (including ART's default usage), you assign **one reward to the whole trajectory** and don't discount within it. Think of it as "how did this whole attempt go?" The discounting idea still matters because it explains why *when* feedback arrives affects how hard learning is.

---

## 4. Why multi-step agents are harder than chat

A single-turn chat answer is a one-step problem: one state, one action, one reward. A multi-step agent is a long chain, and two difficulties appear.

### Sparse rewards

Often you only know at the *end* whether the task worked. Nothing tells the agent that step 3 went well or step 7 went badly. If most attempts fail, most of the signal is "0", and there is little to learn from.

### Credit assignment

Suppose an email agent ran 8 steps and gave a wrong answer. Which step was the mistake?

- Step 2: a poor search query?
- Step 5: it opened the wrong email?
- Step 8: it misread the right email?

The final reward doesn't say. This is the **credit assignment problem**: spreading credit or blame across the many actions that led to one outcome.

### How RL deals with it (the short version)

You don't need to solve credit assignment exactly. You rely on **statistics over many attempts**. If attempts that used a certain kind of search query succeed more often than those that didn't, then across hundreds of rollouts the model's probability of producing that kind of query goes up, even though no single rollout said *why* it worked.

That's the engine of everything that follows: **many attempts, compare outcomes, shift probability toward what worked.**

### Two practical consequences for you

1. **Rollout count matters.** With few attempts per task, the comparison is noisy. (Group size is a training setting you'll tune in Chapter 9.)
2. **Reward design matters.** A reward that only says pass/fail gives less information than one with partial credit. (Chapters 11-13.)

---

## 5. Policy gradients: the core idea

Policy-gradient methods are the family of algorithms behind LLM RL, including GRPO (Chapter 3). The idea fits in one sentence:

> **Increase the probability of actions that led to above-average outcomes, and decrease the probability of actions that led to below-average outcomes.**

### The update, in words

For each rollout:

- Look at how well it did compared with what you'd typically expect.
- If it did **better** than expected, nudge the model so that the choices in this rollout become **more likely**.
- If it did **worse** than expected, nudge so they become **less likely**.
- The size of the nudge is proportional to how much better or worse it was.

### The update, in a formula (optional)

For one rollout with actions `a_1 ... a_T` and an advantage `A`, the gradient used to improve the policy `π` with parameters `θ` is:

```
∇θ J  ≈  A · Σ_t ∇θ log π_θ(a_t | s_t)
```

Reading it:

- `log π_θ(a_t | s_t)` is how likely the model found its own choice at step `t`.
- `∇θ log π` points in the direction of weight changes that make that choice more likely.
- Multiplying by `A` flips the direction if `A` is negative (make it *less* likely) and scales it by how good or bad the outcome was.

You don't need to derive this. You need the intuition: **weight the "make this more likely" direction by how good the outcome was.**

### Advantage: why subtract an average?

Raw rewards are a poor learning signal on their own. Suppose every attempt gets a reward between 0.8 and 0.9. If you push up the probability of *all* of them, you learn little, because they're all roughly equally good.

What matters is how an attempt compares with the others. So we compute an **advantage**:

```
advantage = reward − baseline
```

where the **baseline** is a reference level, such as the average reward. Then:

- Reward above the baseline → positive advantage → make it more likely.
- Reward below the baseline → negative advantage → make it less likely.
- Reward at the baseline → near-zero advantage → leave it alone.

Using a baseline also reduces **variance** (the noisiness) of the learning signal, which makes training steadier.

The question "what baseline?" is where different algorithms differ. PPO learns a separate value model to predict it. **GRPO simply uses the average reward of the group of rollouts for the same task.** That is Chapter 3.

---

## 6. A tiny working example

Let's watch a policy learn, with code you can run on any laptop. No LLM, no GPU, just NumPy.

**The setup.** An agent faces a task and can choose one of 3 strategies. The environment secretly rewards them with different success rates:

| Strategy | Hidden success rate |
|---|---|
| 0 | 20% |
| 1 | 50% |
| 2 | 80% |

The agent doesn't know these. It starts out choosing uniformly at random and learns from experience. Each step it runs a **group of 8 attempts**, scores them (1 = success, 0 = failure), computes advantages as `reward − group mean`, and nudges its policy.

```python
import numpy as np

rng = np.random.default_rng(0)
true_success = np.array([0.2, 0.5, 0.8])   # hidden success rate of 3 strategies
logits = np.zeros(3)                        # the "policy" parameters
lr, group_size = 0.5, 8

def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()

for step in range(0, 201):
    probs = softmax(logits)
    if step in (0, 10, 50, 100, 200):
        print(f"step {step:3d}  probs = {np.round(probs, 3)}")

    # 1. Sample a group of attempts from the current policy
    actions = rng.choice(3, size=group_size, p=probs)

    # 2. Score each attempt (1 = success, 0 = failure)
    rewards = (rng.random(group_size) < true_success[actions]).astype(float)

    # 3. Advantage = reward minus the group average
    advantages = rewards - rewards.mean()

    # 4. Policy-gradient update: weight d log pi(a) by the advantage
    grad = np.zeros(3)
    for a, adv in zip(actions, advantages):
        g = -probs.copy()
        g[a] += 1.0                         # d log pi(a) / d logits
        grad += adv * g
    logits += lr * grad / group_size
```

**Output** (from running this exact script):

```
step   0  probs = [0.333 0.333 0.333]
step  10  probs = [0.194 0.327 0.479]
step  50  probs = [0.051 0.109 0.841]
step 100  probs = [0.012 0.033 0.955]
step 200  probs = [0.007 0.016 0.976]
```

### What to notice

- The policy starts uniform (33% each) and, by step 50, picks the best strategy (index 2) about 84% of the time. It never saw the success rates; it only saw rewards.
- This is the whole RL loop in miniature: **sample a group, score, compute advantages against the group average, shift probabilities.**
- Even in this toy, results are noisy. Different random seeds give different curves, which is why real training tracks averages over many rollouts.
- It's also close to what GRPO does, with the "policy" being an LLM's output distribution instead of three numbers.

### Mapping the toy to a real agent

| Toy example | Real ART training |
|---|---|
| 3 strategies | All possible token sequences the LLM could generate |
| `logits` | The LoRA weights of the model |
| `softmax(logits)` | The LLM's output probabilities |
| Group of 8 attempts | A group of rollouts for the same task |
| `rewards` | Your reward function, or RULER's scores |
| `rewards - rewards.mean()` | GRPO's group-relative advantage |
| The `grad` update | The GRPO weight update on the server |

---

## 7. Exploration vs exploitation

One more concept you'll meet constantly.

- **Exploitation:** using what you already know works.
- **Exploration:** trying other things in case something is better.

In the toy example, if the policy collapsed onto strategy 1 (50%) too early, it might never try strategy 2 enough to discover that it's better. The policy needs to keep some randomness while it is still learning.

For LLM agents this shows up as:

- **Sampling temperature:** too low, and all rollouts in a group look alike, so there's nothing to compare; too high, and outputs become incoherent.
- **Diversity within a group:** if every rollout gets the same reward, the advantages are all zero and that task teaches nothing on that step.
- **Entropy collapse:** over training, the policy can become overly deterministic and stop exploring. Monitoring this is part of observability (Chapter 10).

---

## 8. Putting it together: one ART iteration, in RL terms

Revisiting the loop from Chapter 1 with this chapter's vocabulary:

1. **Sample a task** from your dataset. This sets the initial **state** (system prompt and user request).
2. **Roll out the policy** several times. At each step the LLM (policy) sees the **state** (conversation so far) and emits an **action** (a message or tool call). The **environment** (your tools) returns a result that is appended to the state. This continues until the episode ends.
3. **Assign a reward** to each rollout (your function, or RULER).
4. **Compute advantages** by comparing each reward with the group's average.
5. **Update the policy** so that high-advantage rollouts become more likely and low-advantage ones less likely.
6. **Repeat** with the updated policy.

---

## 9. Common misconceptions

**"The reward tells the agent what to do."**
No. The reward only says *how well* an attempt went. The agent must discover *what to do* by trying things. This is why reward design matters so much: the agent will find whatever behavior scores well, intended or not.

**"One bad rollout teaches the model what not to do."**
Not reliably. A single rollout is noisy. Learning comes from patterns across many rollouts.

**"Advantage is just the reward."**
No. It is the reward *relative to a baseline*. The same reward of 0.8 is a positive signal when the group averages 0.5, and a negative one when the group averages 0.95.

**"RL requires the agent to know the rules."**
No. In the toy example the agent never knew the success rates, only the rewards it received.

**"If all rollouts in a group score the same, that's fine."**
It means that task gave no learning signal on that step: all advantages are zero. Tasks that are too easy or too hard for the current model contribute little. Chapter 9 returns to this.

---

## 10. Exercises

**Exercise 1: Return calculation.**
An agent receives rewards `[0, 0, 1, 0, 2]` over five steps. Compute the return with γ = 1 (no discounting), and with γ = 0.9.

<details>
<summary>Answer</summary>
γ = 1: 0 + 0 + 1 + 0 + 2 = 3.
γ = 0.9: 0 + 0 + 0.9² × 1 + 0 + 0.9⁴ × 2 = 0.81 + 1.3122 = 2.1222.
</details>

**Exercise 2: Map the vocabulary.**
For a customer-support agent that looks up orders and issues refunds, write down what the state, action, environment, reward and episode are.

<details>
<summary>Suggested answer</summary>
State: the conversation so far (customer message, earlier tool calls and results, policy text). Action: the assistant's next message or tool call (e.g. `lookup_order(id=...)`). Environment: the order database, refund API and the customer. Reward: e.g. 1 if the customer's issue was resolved correctly under policy, minus a small penalty for extra steps. Episode: one full support conversation.
</details>

**Exercise 3: Advantages by hand.**
A group of 4 rollouts for the same task gets rewards `[1.0, 0.0, 0.0, 1.0]`. Compute the advantage of each, using the group mean as the baseline. Which rollouts get pushed up and which pushed down?

<details>
<summary>Answer</summary>
Mean = 0.5. Advantages: `[+0.5, -0.5, -0.5, +0.5]`. The first and last rollouts are made more likely; the second and third less likely.
</details>

**Exercise 4: Zero signal.**
A group of 4 rollouts gets rewards `[1, 1, 1, 1]`. What are the advantages, and what does the model learn from this group?

<details>
<summary>Answer</summary>
Mean = 1, so every advantage is 0. The model learns nothing from this group. The task was too easy for the current policy, or the reward can't tell the attempts apart.
</details>

**Exercise 5: Experiment with the toy example.**
Copy the code from Section 6 and try each change, one at a time. Predict the effect before running.

a. Change `group_size` from 8 to 2.
b. Change `lr` from 0.5 to 5.0.
c. Change the hidden success rates to `[0.5, 0.5, 0.5]`.
d. Run with five different seeds (`default_rng(0)` through `default_rng(4)`) and note how much the policy at step 50 varies.

<details>
<summary>What you should see</summary>
(a) Noisier learning: with only 2 attempts the group average is a poor baseline. (b) Faster but unstable, and it may lock onto a worse strategy. (c) No consistent improvement: with no strategy better than another, probabilities just drift randomly. (d) Noticeable variation between seeds, which is why real RL runs are judged by averages and trends, not one run.
</details>

**Exercise 6: Your project.**
Return to the agent task you wrote down in Chapter 1, Exercise 4. List its state, actions, environment and a first guess at a reward. Is the reward sparse (only at the end) or can you imagine partial credit along the way?

---

## 11. Chapter recap

- RL is a loop: the **agent** picks an **action** in a **state**, the **environment** returns a new state and a **reward**, and one full run is an **episode** (a **rollout** in ART).
- For an LLM agent: the **policy is the model**, the **state is the conversation so far**, an **action is the next message or tool call**, and the **environment is your tools**.
- The **return** is the total reward of an attempt. In ART you typically assign one reward per trajectory.
- Multi-step tasks bring **sparse rewards** and **credit assignment** problems. RL copes by using statistics across many attempts instead of tracing blame to a single step.
- **Policy gradients** make above-average attempts more likely and below-average attempts less likely. The **advantage** (reward minus a baseline) provides the "above or below average" signal and reduces noise.
- **GRPO** uses the group's average reward as the baseline. That's Chapter 3.
- Variation between rollouts is essential. If every attempt looks the same, there's nothing to learn from.

## Key terms

| Term | Meaning |
|---|---|
| State | What the agent sees now (the conversation so far) |
| Action | The agent's choice (next message or tool call; at the math level, tokens) |
| Policy | The mapping from state to action probabilities; here, the LLM |
| Episode | One complete run of a task |
| Return | Total (optionally discounted) reward of an episode |
| Discount factor (γ) | Weight that makes later rewards count less |
| Sparse reward | Feedback that arrives only rarely, often only at the end |
| Credit assignment | Deciding which actions deserve credit or blame for an outcome |
| Policy gradient | A method that adjusts the policy to make good actions more likely |
| Advantage | Reward minus a baseline; positive means better than expected |
| Baseline | The reference level subtracted from the reward |
| Exploration / exploitation | Trying new things vs using what's known to work |

## Further reading

- Sutton and Barto, *Reinforcement Learning: An Introduction* (free online), Chapters 1 and 13 for the foundations and policy gradients.
- OpenAI Spinning Up, "Introduction to RL" and "Policy Optimization" pages, for a concise practical overview.
- ART documentation: https://art.openpipe.ai

---

**Next:** [Chapter 3: From PPO to GRPO](chapter-03-from-ppo-to-grpo.md) explains how the advantage is computed in practice, why GRPO needs no value model, and how group size changes learning.
