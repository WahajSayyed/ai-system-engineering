# Chapter 23: Non-Agentic Models and Multi-Turn Environments

**Part 5: Real-world agents | Level: Intermediate | Estimated time: 2-3 hours**

---

## Learning objectives

By the end of this chapter you will be able to:

1. Explain what a **non-agentic** (single-turn) task looks like in ART and what the FAQ says about it.
2. Describe how a **multi-turn** rollout becomes one trajectory with one reward.
3. Explain why longer episodes are harder to learn from a single end-of-episode reward, using success probability and dead-group arithmetic.
4. Describe ways to give the learner more signal (shaped rewards, shorter horizons, SFT warm-up) and their risks.
5. Describe what `additional_histories` is for (sub-agents, context compaction, thinking tokens) and its documented RULER limitation.
6. Read a toy experiment on horizon length and a token-accounting demo of compaction, and say what each does and does not show.

Prerequisites: Chapters 3 (advantages, dead groups), 7 (trajectories), 12 (hand-written rewards), 15 (`ruler_score_group`) and 22 (SFT warm-up).

> **Sources and verification.** On 16 October 2026 I read four ART docs pages through a fetch tool that returns summaries (so I quote only short fragments): the **FAQ**, the **ART client** page, the **Additional Histories** page and the **glossary**. I tried to re-read the README's notebooks table, but the request needed a permission approval that went unanswered, so I did not retry it. Those pages give **no benchmark results** for multi-turn or single-turn training and say nothing about how credit is assigned to individual turns. I **ran nothing against ART.** The lab is an **offline toy I wrote**: a table-lookup policy and a token-counting simulation, to make the arithmetic concrete.

---

## 1. Non-agentic models: single-turn tasks

ART's name says "agent", but the FAQ answers the question directly. In its words, ART works for "any LLM task for which you can define a quantifiable reward signal", using GRPO, a general-purpose RL method. The same FAQ also says ART's focus includes "agentic multi-turn support", so both are in scope.

A **non-agentic**, or single-turn, task has no loop: the model gets a prompt and produces **one** completion, which is scored. The ART client page's example rollout works this way: one completion call, then a reward assigned to the trajectory. In ART's terms nothing changes except the trajectory is short: a prompt and one assistant message.

Examples, in the course's own terms: summarizing a complaint in one short sentence (Chapter 21's toy), classifying a message, extracting fields into JSON (Chapter 22's distillation example), rewriting text in a style. What you need is the same as ever: **scenarios** (inputs), a **reward** (verifier, hand-coded, or RULER, Chapters 12-16), and groups of rollouts per scenario.

Single-turn is the easy case for training, for a reason the next sections quantify: a **short horizon** means the one reward is directly about the one thing the model did.

The FAQ also gives three conditions for whether ART will help, which apply to single-turn tasks too:

- Open-source models already complete the task "at least 30% of the time".
- Success can be verified with a consistent, quantifiable reward.
- The agent can run many times without affecting the real world.

The first is a rule of thumb from the docs, not a measured threshold. It is the same worry as dead groups in Chapter 3, and Part A below shows the arithmetic behind it.

---

## 2. Multi-turn: one trajectory, one reward

In a multi-turn task, the model acts, the environment responds, and this repeats: a game (Chapters 6 and 12), a tool-using assistant (Chapter 20), a conversation with a simulated user. ART records the whole episode as **one trajectory** (the glossary: "the system, user, and assistant messages the agent produces in a single rollout"), and the reward is assigned to the trajectory: "assigned to each Trajectory that the rollout function returns", per the client page. Rollouts for the same scenario form a **trajectory group**, and the reward differences within the group drive training (Chapter 3).

Two points to hold on to:

1. **There is one number per trajectory.** The docs pages I read do not describe a per-turn reward or per-turn credit assignment. In standard GRPO, the trajectory's advantage applies to all of its sampled tokens. *(That is the general method; I did not find ART's pages stating it for multi-turn, so take it as the standard description, not a quote.)*
2. **Therefore a turn is rewarded or punished by how the whole episode ended.** A good move in a lost game gets the loss's advantage. With enough rollouts that averages out; with few rollouts or long games it is noisy. That is the problem the next section measures.

---

## 3. The horizon problem

### Part A: success probability and dead groups

If each of K turns is right with probability p (and the episode succeeds only when all are), the episode succeeds with probability **p^K**. A group of 8 rollouts is **dead** when all 8 get the same binary reward (all fail or all succeed), so it teaches nothing (Chapter 3).

```
group size 8. Cells: episode success s = p^K, then P(group is dead)
 per-turn accuracy p              K=1              K=3              K=5             K=10
                0.95     0.950, 0.663     0.857, 0.292     0.774, 0.129     0.599, 0.017
                0.90     0.900, 0.430     0.729, 0.080     0.590, 0.016     0.349, 0.033
                0.80     0.800, 0.168     0.512, 0.008     0.328, 0.042     0.107, 0.403
                0.50     0.500, 0.008     0.125, 0.344     0.031, 0.776     0.001, 0.992
```

Each cell is `episode success, P(group is dead)`:

- **Long episodes starve the learner.** At p = 0.5, a 5-turn episode succeeds 3% of the time and **78%** of groups are dead; at 10 turns, **99%**.
- **Dead has two ends.** At p = 0.95 and K = 1 the dead share is 66%, because most groups are **all-success** (Chapter 22). For p of 0.8 and 0.9 the dead share first falls and then rises as K grows, a U shape.
- **Per-turn accuracy compounds.** p = 0.8 per turn sounds good, but over 10 turns it is 11% success and 40% dead groups.

This is why the FAQ asks that models already succeed some of the time, and why SFT warm-up (Chapter 22) pairs with RL.

### Part B: toy RL on K-turn episodes

A table-lookup policy: for each turn, a softmax over 3 actions, one of which is right. The episode succeeds if every turn is right. Same group-normalized update as earlier chapters (group size 8, learning rate 0.5, not tuned). Two rewards, both **one number per trajectory**:

- **outcome only:** 1 if all turns are right, else 0.
- **fraction right:** the share of turns that were right (partial credit).

For each K: the share of 40 seeds that reached 0.5 success (and 0.9) within 4000 steps, and the median step at which they reached 0.5.

```
3 actions per turn, group size 8, learning rate 0.5, up to 4000 steps, 40 seeds; one reward per trajectory
turns K  start success | reward          reached 0.5  median step  reached 0.9
      1         0.3333 | outcome only           1.00            3         1.00
      1         0.3333 | fraction right         1.00            3         1.00
      2         0.1111 | outcome only           1.00            9         1.00
      2         0.1111 | fraction right         1.00            7         1.00
      4         0.0123 | outcome only           1.00           46         1.00
      4         0.0123 | fraction right         1.00           16         1.00
      6         0.0014 | outcome only           1.00          219         1.00
      6         0.0014 | fraction right         1.00           24         1.00
      8         0.0002 | outcome only           1.00         1298         1.00
      8         0.0002 | fraction right         1.00           32         1.00
     10         0.0000 | outcome only           0.07        >4000         0.07
     10         0.0000 | fraction right         1.00           40         1.00
```

- **Outcome-only slows sharply with horizon:** median steps to 0.5 go 3, 9, 46, 219, 1298 for K = 1, 2, 4, 6, 8, and at **K = 10 only 7% of seeds (3 of 40) got there in 4000 steps**. The start success at K = 10 is under 0.00002.
- **Fraction-right grows gently:** 3, 7, 16, 24, 32, 40 steps, close to linear in K, and every seed reached 0.9 at every K.
- **The two are equal at K = 1**, as they should be: with one turn they are the same reward.

What this shows is the **direction**: signal that is the AND of many steps dilutes with horizon, and partial credit restores it. What it does not show: the exact numbers (they depend on the learning rate, group size and 3 actions per turn, none of which I tuned), or anything about **state**. Here each turn is independent. Real multi-turn tasks have later situations that depend on earlier moves, which makes credit assignment harder, not easier.

---

## 4. Giving the learner more signal

1. **Shaped (partial-credit) rewards.** As in Part B's fraction-right reward. Still **one number per trajectory**, but it carries information about which parts went well. The cost is **reward hacking** (Chapter 12): if partial credit can be earned without doing the task, the policy finds it. Chapter 19's toy showed partial credit for using turns teaching padding. Check that the shaped reward's best case is the true goal.
2. **Verifiable checkpoints.** If a task has natural milestones you can check cheaply (the right tool was called, a field was extracted), reward them with small terms next to the main reward (Chapter 20's invalid-call penalty is the same idea).
3. **Shorter horizons first.** Start with short or easy versions of the task so groups have spread, and lengthen later. *(My suggestion from Part A, not something I found in ART's docs.)*
4. **SFT warm-up** (Chapter 22): get the success rate off the floor, then use RL to improve.
5. **More rollouts per group.** More rollouts raise the chance of at least one success (Part A's arithmetic), at a cost in compute and, with RULER, judge input (Chapter 17).
6. **RULER for relative ranking** (Chapters 14-16): when "all turns right" can't be checked, a judge can still rank trajectories by progress. RULER does not currently support `additional_histories` (next section).

---

## 5. `additional_histories`: when a trajectory isn't one conversation

The **Additional Histories** page describes a way for one trajectory to hold **several separate conversation histories** next to its main one, "non-linear conversation flows". The cases it gives:

1. **Sub-agents.** Each sub-agent's conversation can be its own history, separate from the orchestrator's.
2. **Context compaction or summarization.** When older messages are replaced by a summary in the active context, the earlier segments can be stored as additional histories.
3. **Preserving thinking tokens.** With some models, such as Qwen 3, chat templates can strip `<think>` content from earlier turns. Splitting turns into separate histories can keep it in training. The page adds that ART's inference and SFT paths preserve prior-turn thinking by default when the template supports it, and that `chat_template_kwargs={"preserve_thinking": False}` overrides this, so histories matter mostly for custom or externally managed templates.

**The data structure** (per the page): a `LegacyHistory` has `messages_and_choices` (required) and an optional `tools`; a `Trajectory` has `messages_and_choices`, optional `tools`, `additional_histories` (a list, default empty), an optional `reward` and a `metrics` dict. A shape sketch (from the page's example; not run):

```python
# SHAPE ONLY, from the docs page's example. I have not run this.
from art.trajectories import LegacyHistory, Trajectory

trajectory = Trajectory(
    messages_and_choices=[...],                      # main conversation
    additional_histories=[
        LegacyHistory(messages_and_choices=[...]),   # e.g. a sub-agent, or an earlier segment
        LegacyHistory(messages_and_choices=[...]),
    ],
    reward=0.8,                                      # one reward for the whole trajectory
    metrics={"task_completed": True},
)
```

**How training treats them** (per the page): the main history is tokenized first, each additional history separately, "the training weight is distributed across all tokenized results", and each history keeps its own context and token boundaries. The page attaches one `reward` to the trajectory and does not explain how it is applied to the individual histories beyond that. It recommends `Choice` objects for assistant messages you want trained, as in its example notebooks.

**The caveat to remember: RULER does not currently support trajectories with `additional_histories`; using them together raises an error** (support is described as planned). In Chapter 15 I read the same limit in the source: it raises a `ValueError` that `swallow_exceptions` does not cover. So if you use histories, you need a reward that does not go through `ruler_score_group`, or a plan for scoring *(for example, a hand-coded or verifiable reward, or judging the main conversation yourself; I have not tested either)*.

### Part C: why compaction needs separate histories (token accounting)

Suppose an agent's context is compacted when it passes 300 tokens: the system prompt, a 40-token summary and the last two turns are kept, and the rest is dropped. A recorder that simply **appends every message** into one linear history would show later turns a context the model never had. The table below counts tokens, with made-up round numbers (50-token system prompt, 30-token user messages, 20-token replies):

```
window 400, compact when context passes 300, keep last 2 turns, summary 40; tokens are made-up round numbers
assistant turn  segment  context the model saw  naive linear history  matches?
             0        0                     80                    80       yes
             1        0                    130                   130       yes
             2        0                    180                   180       yes
             3        0                    230                   230       yes
             4        0                    280                   280       yes
             5        0                    330                   330       yes
             6        1                    220                   380        NO
             7        1                    270                   430        NO
             8        1                    320                   480        NO
             9        2                    220                   530        NO
            10        2                    270                   580        NO
            11        2                    320                   630        NO
            12        3                    220                   680        NO
            13        3                    270                   730        NO

naive linear history: 8 of 14 turns are trained on a context different from the one the model saw; 7 of them exceed the 400-token window (a context the model could never have had)
one history per segment (4 histories): each turn's training context is the context it saw, so mismatches = 0 by construction
```

- Through turn 5 the linear record matches what the model saw. After the first compaction (turn 6), it does **not**: 8 of 14 turns would be trained on a context different from the one used at rollout time, and 7 of those are longer than the 400-token window, so the model could not have seen them.
- Recording **one history per segment** (4 histories here, a main one plus 3 additional) gives each turn the context it actually had. That is true by construction in my simulation. It is the same reasoning as the docs' compaction use case, and I do not know ART's internals beyond the page summary.

The "naive recorder" here is my strawman to show the mismatch, not a claim about what ART users do. The tokens are invented, not ART's tokenizer.

---

## 6. Designing a multi-turn environment

Beyond Chapter 20's tool checklist:

1. **Bound the episode** with a maximum number of turns and score unfinished runs as failures.
2. **Make state explicit** and reproducible: seed any randomness, so that rollouts in a group face the same scenario (Chapter 7).
3. **Define invalid actions** and what they cost: end the episode, or return an error the agent can read (Chapter 20).
4. **Simulated opponents or users** (a game opponent, a user simulator) are part of the environment: if they are too weak or too predictable, the policy overfits to them. *(Chapter 12's games used scripted opponents.)*
5. **Log per-turn metrics** (turns used, invalid actions, which turn failed) even though the reward is one number (Chapter 10), so you can see where episodes die.
6. **Keep a held-out set of scenarios** and, where possible, a different opponent or user for evaluation (Chapter 18).
7. **Know your horizon.** Estimate per-turn accuracy and apply Part A: if dead groups dominate, shorten the task, add checkpoints or warm up with SFT before blaming RL.

---

## 7. Common mistakes

1. **Assuming ART is only for agents.** The FAQ says any task with a quantifiable reward.
2. **Training a long-horizon task from a model that almost never succeeds,** with an outcome-only reward.
3. **Assuming per-turn credit assignment exists.** The docs I read describe one reward per trajectory.
4. **A shaped reward with a hackable shortcut** (Chapters 12 and 19).
5. **Recording a compacted conversation as one linear history.**
6. **Using `additional_histories` with RULER.** It raises an error today.
7. **Reading the toy's thresholds as laws:** they depend on learning rate, group size and the toy's independence.
8. **Judging only reward,** and missing which turn fails.

---

## 8. Exercises

1. **Dead-group table.** Reproduce Part A for group sizes 4 and 16. At p = 0.8 and K = 10, how large must G be for fewer than 10% dead groups?
2. **Where is the U?** For p = 0.9, find the K at which P(dead) is lowest at G = 8. Explain the shape.
3. **Change the actions.** Rerun Part B with 2 actions per turn and with 5. How do the start success and medians change?
4. **Group size in the toy.** Rerun Part B at G = 4 and G = 16 for K = 8. Does a larger group close the gap to fraction-right?
5. **A hackable partial credit.** Add a reward that pays 0.3 for correct turn 1 and 0.7 for all-correct, then a variant where an action at turn 1 gives the 0.3 but makes later turns impossible. What does the policy learn?
6. **State.** Make the correct action at turn t depend on the action at turn t-1. How does learning change?
7. **Compaction.** Change `COMPACT_AT` and `KEEP` in Part C. When does the mismatch start, and how many histories do you get?
8. **Design.** Take a multi-turn task you care about. Estimate its per-turn accuracy and horizon, apply Part A, and decide what you'd do (shorter horizon, shaping, SFT warm-up).

---

## 9. Chapter recap

- ART's FAQ says it works for any LLM task with a quantifiable reward; **non-agentic (single-turn)** tasks are short trajectories with one completion.
- A **multi-turn** episode is one trajectory with **one reward**. The pages I read describe no per-turn credit assignment.
- **Horizon matters:** episode success is p^K, so long episodes make most groups dead (99% at p = 0.5, K = 10, G = 8). The FAQ's "at least 30%" rule of thumb points at the same thing.
- In my toy, outcome-only learning slowed sharply with K (median 3 steps at K=1, 1298 at K=8, and 7% of seeds at K=10 in 4000 steps), while a fraction-right reward stayed close to linear (3 to 40 steps). The toy has independent turns and untuned settings, so read the direction, not the numbers.
- More signal: shaped rewards (watch for hacking), checkpoints, shorter horizons, SFT warm-up, more rollouts, RULER.
- **`additional_histories`** stores sub-agent conversations, compacted segments and other non-linear flows in one trajectory. **RULER does not currently support it** and raises an error.
- In my token accounting, a linear record of a compacted conversation mismatched the model's context on 8 of 14 turns. The numbers are made up; the reasoning is the docs' compaction use case.
- I read four docs pages through summaries and ran nothing against ART.

---

## Key terms

- **Non-agentic (single-turn) task:** one prompt, one completion, one reward.
- **Multi-turn environment:** a loop of model actions and environment responses within one rollout.
- **Horizon (K):** the number of turns in an episode.
- **Credit assignment:** deciding which actions deserve the credit or blame for an outcome.
- **Shaped reward:** a reward with partial credit, designed to give more signal than success or failure.
- **Dead group:** a group whose rollouts all score alike, giving no learning signal (all-fail or all-pass).
- **`additional_histories`:** extra conversation histories held in one `Trajectory`.
- **`LegacyHistory`:** the type of those histories: `messages_and_choices` plus optional `tools`.
- **Context compaction:** replacing older messages with a summary to fit the context window.

---

## Further reading

- ART's FAQ (`https://art.openpipe.ai/getting-started/faq`) for the "any LLM task" answer and the three suitability conditions.
- ART's Additional Histories page (`https://art.openpipe.ai/features/additional-histories/`).
- ART's glossary (`https://art.openpipe.ai/resources/glossary`).
- Chapters 3, 12, 15, 19, 20 and 22 of this course.

---

## The code

```python
"""Chapter 23 lab: why long episodes are harder to learn with one reward per trajectory, and what context compaction does to a
trajectory. Offline, synthetic, no ART, no LLM. Names are mine.

Part A: arithmetic. If each turn is right with probability p, a K-turn episode succeeds with p^K; how often is a group dead?
Part B: toy RL on a K-turn episode (table-lookup policy, 3 actions per turn) with an outcome-only reward vs a fraction-correct reward.
Part C: token accounting for a conversation that gets compacted, comparing three ways of recording it.
"""
import sys
import numpy as np

V = 3          # actions per turn; action 0 is the correct one at every turn (WLOG: the uniform start is symmetric)


# ---------------- Part A ----------------
def dead_prob(s, G):
    """P(all G rollouts get the same binary reward) when each succeeds with probability s."""
    return (1 - s) ** G + s ** G

def part_a():
    G = 8
    Ks = (1, 3, 5, 10)
    print(f"group size {G}. Cells: episode success s = p^K, then P(group is dead)")
    print(f"{'per-turn accuracy p':>20s} " + " ".join(f"{'K=' + str(k):>16s}" for k in Ks))
    for p in (0.95, 0.9, 0.8, 0.5):
        cells = [f"{p**k:5.3f}, {dead_prob(p**k, G):5.3f}" for k in Ks]
        print(f"{p:20.2f} " + " ".join(f"{c:>16s}" for c in cells))


# ---------------- Part B ----------------
def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True)); return e / e.sum(axis=-1, keepdims=True)

def success_prob(z):
    return float(np.prod(softmax(z)[:, 0]))

def run(K, reward_kind, seed, G=8, lr=0.5, budget=1500):
    rng = np.random.default_rng(seed)
    z = np.zeros((K, V))
    reached = {0.5: None, 0.9: None}
    for step in range(budget + 1):
        s = success_prob(z)
        for th in reached:
            if reached[th] is None and s >= th:
                reached[th] = step
        if reached[0.9] is not None:
            break
        P = softmax(z)
        u = rng.random((G, K))
        acts = (u[:, :, None] > np.cumsum(P, axis=1)[None, :, :]).sum(axis=2).clip(0, V - 1)
        correct = (acts == 0)
        r = correct.all(axis=1).astype(float) if reward_kind == "outcome only" else correct.mean(axis=1)
        if r.std() == 0:
            continue
        adv = (r - r.mean()) / (r.std() + 1e-8)
        grad = np.zeros((K, V))
        for t in range(K):
            np.add.at(grad[t], acts[:, t], adv)              # sum_g A_g * onehot(action_t); the -P term cancels as sum(A)=0
        z += lr * grad / G
    return reached, success_prob(z)

def part_b(seeds=40, budget=4000):
    print(f"{V} actions per turn, group size 8, learning rate 0.5, up to {budget} steps, {seeds} seeds; one reward per trajectory")
    print(f"{'turns K':>7s} {'start success':>14s} | {'reward':14s} {'reached 0.5':>12s} {'median step':>12s} {'reached 0.9':>12s}")
    for K in (1, 2, 4, 6, 8, 10):
        for kind in ("outcome only", "fraction right"):
            res = [run(K, kind, s, budget=budget) for s in range(seeds)]
            r5 = [r[0][0.5] for r in res if r[0][0.5] is not None]
            r9 = [r[0][0.9] for r in res if r[0][0.9] is not None]
            med = f"{int(np.median(r5)):d}" if len(r5) >= seeds / 2 else f">{budget}"
            print(f"{K:7d} {V ** -K:14.4f} | {kind:14s} {len(r5) / seeds:12.2f} {med:>12s} {len(r9) / seeds:12.2f}")


# ---------------- Part C: compaction and what a trajectory records ----------------
SYS, USER, ASSIST, SUMMARY = 50, 30, 20, 40       # token counts of each kind of message
WINDOW, COMPACT_AT, KEEP = 400, 300, 2            # context limit; compact when context exceeds COMPACT_AT; keep last KEEP turns

def simulate(turns=14):
    """Returns, per assistant turn: the context length the model actually saw, the segment it belongs to,
    and the length of the context a naive single linear history would show for that turn."""
    ctx = [("system", SYS)]
    full = [("system", SYS)]                         # what a naive recorder that appends every message would hold
    seg = 0
    rows = []
    kept_turns = []                                   # list of (user, assistant) pairs currently in context
    summary_tokens = 0
    for t in range(turns):
        ctx.append(("user", USER)); full.append(("user", USER))
        seen = sum(n for _, n in ctx)
        naive = sum(n for _, n in full)
        rows.append({"turn": t, "seen": seen, "naive_linear": naive, "segment": seg})
        ctx.append(("assistant", ASSIST)); full.append(("assistant", ASSIST))
        if sum(n for _, n in ctx) > COMPACT_AT:
            # compaction: system prompt + a summary of older turns + the last KEEP turns
            tail = ctx[-2 * KEEP:]
            ctx = [("system", SYS), ("summary", SUMMARY)] + tail
            seg += 1
    return rows

def part_c():
    rows = simulate()
    print(f"window {WINDOW}, compact when context passes {COMPACT_AT}, keep last {KEEP} turns, summary {SUMMARY}; tokens are made-up round numbers")
    print(f"{'assistant turn':>14s} {'segment':>8s} {'context the model saw':>22s} {'naive linear history':>21s} {'matches?':>9s}")
    for r in rows:
        print(f"{r['turn']:14d} {r['segment']:8d} {r['seen']:22d} {r['naive_linear']:21d} {'yes' if r['seen'] == r['naive_linear'] else 'NO':>9s}")
    bad = sum(r['seen'] != r['naive_linear'] for r in rows)
    over = sum(r['naive_linear'] > WINDOW for r in rows)
    print(f"\nnaive linear history: {bad} of {len(rows)} turns are trained on a context different from the one the model saw; "
          f"{over} of them exceed the {WINDOW}-token window (a context the model could never have had)")
    segs = sorted({r['segment'] for r in rows})
    print(f"one history per segment ({len(segs)} histories): each turn's training context is the context it saw, so mismatches = 0 by construction")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "a"):
        print("== A. horizon, episode success and dead groups =="); part_a()
    if which in ("all", "b"):
        print("\n== B. toy RL on K-turn episodes =="); part_b()
    if which in ("all", "c"):
        print("\n== C. compaction and trajectory recording =="); part_c()
```

Run with `python ch23_multiturn_lab.py` (about 12 seconds); pass `a`, `b` or `c` to run one part. Names are mine.

**What I changed while building it.** My first sweep stopped at K = 6 and 1500 steps, where both rewards reached 0.9 in every seed, which hid the difference; I extended it to K = 10 with a 4000-step budget (and dropped the K = 3 row to keep the table short). Nothing else was tuned.

**Next: Chapter 24: Scaling and Cost Control.** What a training run costs, where the cost goes, and how to reduce it.
