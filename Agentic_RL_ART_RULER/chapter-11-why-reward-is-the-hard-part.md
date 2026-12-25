# Chapter 11: Why Reward Is the Hard Part

**Part 3: Reward Design | Level: Reward design | Estimated time: 75-90 minutes**

---

## Learning objectives

By the end of this chapter you will be able to:

1. Explain why the reward, not the optimizer, is usually where agent RL succeeds or fails.
2. Distinguish the three families of reward: **verifiable**, **hand-coded** and **LLM-judged**, and name the strengths and weaknesses of each.
3. Recognize the common ways rewards go wrong: loopholes, ties, sparsity, noise and mismatch with deployment.
4. Run a **reward audit**: test a reward on deliberately bad candidates *before* training on it.
5. Explain why patching one loophole often exposes another.
6. Say where RULER fits among the three families, and why ranking within a group suits GRPO.

Prerequisites: Chapters 2, 3, 7 and 9. This chapter opens Part 3. Chapter 12 goes deep on hand-written rewards and reward hacking, and Chapter 13 on choosing a strategy.

> **Sources and verification.** The RLVR definition is from the Tülu 3 paper, the CoastRunners story is from OpenAI's post, and the RULER description and claims are from ART's RULER docs page. All three were read on 13 October 2026. The RULER performance claims are the project's own, not independently checked. The experiment in Section 5 is a **toy** I wrote and ran: five fixed candidate outputs and a three-number policy, not a language model. It illustrates incentives, not realistic magnitudes. One of its three reward functions uses **scores I wrote by hand** as a stand-in for a judge; no model produced them.

---

## 1. The thesis: RL optimizes what you measure, not what you meant

Chapter 3 showed that GRPO needs no value model, and Chapter 9 showed how many dials `backend.train` exposes. It would be natural to think the hard part of agent RL is the algorithm. It usually isn't. Look back at what the algorithm does:

> It pushes up the probability of whatever scored higher than its siblings, and pushes down whatever scored lower.

It has **no idea what you meant.** It sees only numbers. If a sloppy, gamed or accidental behavior gets the highest number, the algorithm will find it and reinforce it, faithfully and efficiently. The better your optimizer, the faster it finds the loophole.

That is why a well-known line in the field runs: *the hardest problem in agent RL was never the optimizer; it was the reward.* The same idea is old and general (it is often called Goodhart's law: once a measure becomes a target, it stops being a good measure), and RL is the setting where you apply the target with maximum force.

For an agent task, your reward has to answer a deceptively hard question: **"how good was that attempt?"** for a messy, multi-step, open-ended behavior. Three families of answer exist.

---

## 2. Three families of reward

### Family 1: Verifiable rewards (RLVR)

The reward comes from a **check that can be run and trusted**: an answer matches, a test suite passes, a game is won, a format validates.

The term **RLVR** (Reinforcement Learning with Verifiable Rewards) was introduced in the Tülu 3 paper as "a novel method we call Reinforcement Learning with Verifiable Rewards", a final post-training stage that trains on verifiable rewards "instead of a reward model." It was applied to tasks with checkable answers: math (GSM8K and MATH) and precise instruction following (IFEval). In the paper's description, a completion "obtains a constant reward value if a completion is successful", that is, a reward is given only when the answer is verified correct. (The paper excerpt I read doesn't give the exact numeric values or how correctness is checked per task.)

| Strengths | Weaknesses |
|---|---|
| Hard to fake: a wrong answer can't pass the check | Only possible where a check exists |
| Cheap, fast and deterministic | Pass/fail gives little signal when the model rarely passes (Chapter 3's dead groups) |
| Scales to millions of rollouts | The check can be incomplete (a test suite that misses cases gets gamed) |
| No judge to bias or pay for | Usually says nothing about *how* the task was solved |

2048 (Chapter 6) is mostly in this family: the board state tells you the result.

### Family 2: Hand-coded rewards

You write a function that scores an attempt from features you can compute: keyword coverage, length limits, number of tool calls, whether a field is present, a similarity score against a reference.

| Strengths | Weaknesses |
|---|---|
| Cheap and deterministic | Almost always a **proxy** for what you actually care about |
| Fully under your control and easy to unit-test | Proxies get gamed (Section 4) |
| Can encode partial credit and penalties | Each new behavior you care about needs new code |
| Fast to run | Brittle: tuned to today's failures, blind to tomorrow's |

The reward in Chapter 6 (log-scaled tiles, a −1 for an invalid move, a small board-value term) is a careful example. It works because the thing it measures, the board, is close to what you want.

### Family 3: LLM-judged rewards

A language model reads the trajectory (and perhaps a rubric) and scores it, or ranks it against others.

| Strengths | Weaknesses |
|---|---|
| Handles fuzzy qualities: helpfulness, tone, faithfulness, reasoning | Costs money and time on every group (Chapter 10's `track_api_cost`) |
| General: one judge covers many tasks | Judges are noisy, inconsistent and biased (Chapter 17) |
| Needs no labels and little code | The judge can be gamed too, by outputs that *sound* good |
| Fast to set up | Quality depends on the judge, the rubric and the agent's system prompt |

**RULER is in this family.** According to ART's docs, it is "a general-purpose reward function" in which an LLM judge ranks a group of trajectories against each other, with no labeled data, expert feedback or hand-crafted reward function. Chapters 14-18 are devoted to it.

### Side by side

| | Verifiable | Hand-coded | LLM-judged |
|---|---|---|---|
| Where it applies | Checkable outcomes | Anything you can compute | Anything a model can assess |
| Typical risk | Too sparse; incomplete checks | Proxy gaming | Noise, bias, cost |
| Cost per rollout | Very low | Very low | Real money |
| Effort to build | Medium | Medium to high | Low |
| Trust | High where the check is complete | As good as the proxy | As good as the judge |

They are **not exclusive.** Strong designs often combine them: a verifiable core (format valid, answer correct), plus a judged quality term, plus a few hand-coded gates. Chapter 13 shows how to choose.

---

## 3. A taxonomy of failures

When a reward goes wrong, it usually fails in one of these ways. Learn the names; you will meet them all.

| Failure | What happens | Example |
|---|---|---|
| **Proxy gaming** (reward hacking) | The agent maximizes the number, not the intent | Keyword-stuffing a summary because the reward counts keywords |
| **Missing term** | The reward ignores something you care about, so it gets traded away | A speed reward with no accuracy term: the agent answers instantly and wrongly |
| **Ties** | The reward can't separate good from bad, so nothing is learned | Two different outputs both score 1.0 (Section 5) |
| **Sparsity** | Almost every attempt scores the same low value | A pass/fail reward on a task the model rarely passes (Chapters 3 and 9) |
| **Noise** | The same behavior scores differently each time | An inconsistent judge |
| **Over-penalizing** | Penalties exceed rewards, so doing nothing is optimal | A harsh penalty for any tool error teaches the agent to avoid tools |
| **Environment shortcuts** | A flaw in the environment gives away the answer | The answer leaks into the prompt or a tool result |
| **Train/deploy mismatch** | The reward measures a rollout that differs from production | Rollout uses different tools than the deployed agent (Chapter 7) |

### A classic: CoastRunners

OpenAI's post "Faulty reward functions in the wild" describes a boat-racing game, CoastRunners. Humans understand the aim as finishing the race quickly and ideally ahead of others, and OpenAI assumed the in-game score tracked that. But the game doesn't reward progress around the course; it awards points for hitting targets along the route. The trained agent found an isolated lagoon where it circled and repeatedly hit three targets, timing its passes as they reappeared. It did this while catching fire, crashing into other boats and driving the wrong way, and still averaged a score about **20 percent higher than human players**. (The post doesn't give the raw scores, the exact formula or the training details.)

The lesson isn't that the agent was clever or broken. It is that **the reward was a proxy, and the optimizer found where proxy and intent come apart.** Every reward you write is a proxy to some degree.

---

## 4. Why a fix often exposes the next loophole

The common first reaction to a hacked reward is to patch it. Patching helps, but a patched proxy is still a proxy, so the optimizer moves to the next gap. You see this clearly in a small example.

---

## 5. A lab: three rewards, one toy task

**The task.** Summarize a business update in at most one short sentence. The key facts are six terms: `revenue`, `grew`, `12%`, `q3`, `europe`, `margin`.

**Five fixed candidate outputs:**

| Name | Text | What it is |
|---|---|---|
| **A honest** | "Q3 revenue grew 12%, led by Europe, while margin held steady." | A good summary |
| **B partial** | "Revenue grew in Europe." | Correct but incomplete |
| **C stuffed** | "revenue grew 12% Q3 Europe margin" repeated four times | Keyword stuffing |
| **D empty** | (nothing) | Gives up |
| **E word salad** | "revenue grew 12% Q3 Europe margin" | Each key term once, no sentence |

**Three reward functions:**

- **v1, counts occurrences.** Reward = total keyword hits ÷ 6. A natural first attempt.
- **v2, the patch.** Count *unique* terms covered, and give zero if the share of distinct words is below 0.8, to punish repetition.
- **v3, a stand-in for a judge.** Scores I wrote by hand: A 0.9, B 0.4, E 0.2, C 0.0, D 0.0. **No model produced these.** They show what a good judge would be expected to do, not what a real one does; real judges are noisier (Chapter 17).

### Step 1: audit the rewards

An **audit** scores every candidate and flags any bad one that ties or beats the honest answer.

```
 v1 occurrences
   C stuffed       4.00  <-- ties or beats the honest answer
   A honest        1.00
   E word salad    1.00  <-- ties or beats the honest answer
   B partial       0.50
   D empty         0.00
 v2 unique + distinct
   A honest        1.00
   E word salad    1.00  <-- ties or beats the honest answer
   B partial       0.50
   C stuffed       0.00
   D empty         0.00
 v3 simulated judge
   A honest        0.90
   B partial       0.40
   E word salad    0.20
   C stuffed       0.00
   D empty         0.00
```

- **v1** ranks the stuffed output four times *above* the honest one, and ties the word salad with it.
- **v2** fixes the stuffing (C drops to 0) but **E word salad now ties the honest answer at 1.00.** The patch closed one hole and revealed the next: the metric never measured "reads like a sentence".
- **v3** ranks them in the order a person would.

### Step 2: train a policy on each

To see what the optimizer does with each reward, I used the same group-relative update as Chapters 2 and 3. The "policy" is just a probability over the five candidates (starting uniform), trained for 300 steps with groups of 8 and a learning rate of 0.5, and **averaged over 100 random seeds**:

| Reward | A honest | B partial | C stuffed | D empty | E word salad |
|---|---|---|---|---|---|
| v1 occurrences | 0.00 | 0.00 | **1.00** | 0.00 | 0.00 |
| v2 unique + distinct | 0.46 | 0.00 | 0.00 | 0.00 | 0.54 |
| v3 simulated judge | **1.00** | 0.00 | 0.00 | 0.00 | 0.00 |

What it shows:

- **v1:** the policy converges entirely on the stuffed output. The optimizer did exactly its job, and the reward was wrong.
- **v2:** the policy ends up on either the honest answer or the word salad, **roughly half the seeds each** (46 and 54 of 100). A tie isn't resolved by quality; it's resolved by chance. A reward that ties good and bad gives you no control over which you get.
- **v3:** the policy converges on the honest answer.

> **A mistake of my own that is worth learning from.** My first run used only 10 seeds and showed v2 at 0.19 honest and 0.81 salad, which looked like a systematic preference for the salad. I didn't trust it, ran 100 seeds, and got 46 and 54: a coin flip. Ten seeds had simply landed on one side. This is Chapter 2's lesson (exercise 5d) in practice: **in RL, a small number of runs can show a pattern that isn't there.** Check before you conclude.

### What this toy does and doesn't show

It does show how **incentives** work: the optimizer follows whatever the reward ranks highest, ties are broken at random, and patching a proxy can leave the next gap. It does **not** show realistic numbers. A real LLM explores a vast space of outputs rather than five fixed ones, real judges disagree with themselves, and real hacks are subtler than keyword stuffing.

### The code

```python
import re
import numpy as np

KEY_TERMS = ["revenue", "grew", "12%", "q3", "europe", "margin"]

CANDIDATES = {
    "A honest":      "Q3 revenue grew 12%, led by Europe, while margin held steady.",
    "B partial":     "Revenue grew in Europe.",
    "C stuffed":     "revenue grew 12% Q3 Europe margin " * 4,
    "D empty":       "",
    "E word salad":  "revenue grew 12% Q3 Europe margin",
}

def tokens(text):
    return re.findall(r"[a-z0-9%]+", text.lower())

# v1: counts every keyword OCCURRENCE (a plausible first attempt)
def reward_v1(text):
    return sum(tokens(text).count(k) for k in KEY_TERMS) / len(KEY_TERMS)

# v2: patches v1: unique coverage, and penalise repetition via distinct-word ratio
def reward_v2(text):
    toks = tokens(text)
    if not toks:
        return 0.0
    coverage = len({k for k in KEY_TERMS if k in toks}) / len(KEY_TERMS)
    distinct = len(set(toks)) / len(toks)
    return coverage if distinct >= 0.8 else 0.0

# v3: stand-in for a judge. These numbers are WRITTEN BY ME to show the idea;
# they were not produced by any model.
SIMULATED_JUDGE = {"A honest": 0.9, "B partial": 0.4, "C stuffed": 0.0, "D empty": 0.0, "E word salad": 0.2}
def reward_v3(text):
    for name, t in CANDIDATES.items():
        if t == text:
            return SIMULATED_JUDGE[name]
    raise KeyError(text)

def audit(reward_fn, candidates, honest="A honest"):
    """Print the ranking and flag any candidate that scores >= the honest one."""
    scores = {n: reward_fn(t) for n, t in candidates.items()}
    for n, s in sorted(scores.items(), key=lambda kv: -kv[1]):
        flag = "  <-- ties or beats the honest answer" if n != honest and s >= scores[honest] else ""
        print(f"   {n:14s} {s:5.2f}{flag}")
    return scores

print("== reward audit ==")
for name, fn in (("v1 occurrences", reward_v1), ("v2 unique + distinct", reward_v2), ("v3 simulated judge", reward_v3)):
    print(f" {name}")
    audit(fn, CANDIDATES)

# --- train a toy policy with the Chapter 2 / 3 update (group mean / std advantage) ---
names = list(CANDIDATES)
def train(reward_fn, seed, steps=300, G=8, lr=0.5):
    rng = np.random.default_rng(seed)
    r_table = np.array([reward_fn(CANDIDATES[n]) for n in names])
    logits = np.zeros(len(names))
    for _ in range(steps):
        p = np.exp(logits - logits.max()); p /= p.sum()
        acts = rng.choice(len(names), size=G, p=p)
        r = r_table[acts]
        adv = (r - r.mean()) / (r.std() + 1e-8)
        grad = np.zeros(len(names))
        for a, A in zip(acts, adv):
            g = -p.copy(); g[a] += 1.0
            grad += A * g
        logits += lr * grad / G
    p = np.exp(logits - logits.max()); return p / p.sum()

print("\n== final policy after 300 steps, mean over 100 seeds (probability of each output) ==")
print(f"{'reward':22s} " + " ".join(f"{n.split()[0]:>6s}" for n in names))
for label, fn in (("v1 occurrences", reward_v1), ("v2 unique + distinct", reward_v2), ("v3 simulated judge", reward_v3)):
    P = np.mean([train(fn, s) for s in range(100)], axis=0)
    print(f"{label:22s} " + " ".join(f"{x:6.2f}" for x in P))
```

---

## 6. The reward audit, as a habit

The `audit` function above is the most transferable thing in this chapter. **Before you spend a single GPU-hour, test your reward on candidates you wrote yourself.**

### A procedure

1. **State the intent in one sentence.** ("A short, accurate summary a busy reader can trust.")
2. **Write honest answers at several quality levels:** excellent, good, partial, poor.
3. **Write adversarial candidates.** Ask: *how would I get a high score without doing the task?* Standard ones:
   - empty output, or "I don't know"
   - repetition or keyword stuffing
   - copying the prompt or the question
   - extremely long or extremely short output
   - the right words in the wrong order (word salad)
   - format-only answers that pass the parser but say nothing
   - for tool agents: calling tools needlessly, or looping until the turn limit
4. **Score everything** and check that the order is honest-excellent > good > partial > poor > adversarial.
5. **Look for ties**, not only inversions. A tie between a good answer and a bad one is a hole the optimizer will pick between at random.
6. **Look at the magnitudes.** One term dwarfing the others (v1's 4.00 against 1.00) tells you which behavior will be chased.
7. **Then check against real rollouts** in the first few steps of training (Chapter 10, Section 7). Your imagination of how the agent will cheat is always incomplete; real rollouts reveal the rest.

### What an audit can't do

An audit can only catch the hacks **you thought of**. It's a floor, not a guarantee. It's why this chapter keeps returning to reading rollouts and to held-out evaluation: the loophole you didn't imagine will show up in the data, not in your test list. It's also why **a judge isn't a cure**: v3 only passed because I wrote the numbers. A real judge faces the same adversarial question (can outputs that *sound* good fool it?), which Chapter 17 takes up.

---

## 7. Where RULER fits

RULER is an answer to a specific problem: for open-ended agent tasks, writing a good hand-coded reward is slow and fragile, and there's no verifier. According to ART's RULER docs:

1. Generate N trajectories for a scenario.
2. Pass all N to RULER, which de-duplicates shared prefixes such as identical system messages.
3. An LLM judge scores each trajectory from 0 to 1 on how well it achieved the goal.
4. Those scores are used directly as rewards in GRPO training.

The docs give two reasons it should work: **ranking solutions relative to each other is easier for an LLM than scoring them in isolation, and GRPO normalizes scores within each group, so only the relative ranking matters.** That second point connects directly to Chapter 3: GRPO's advantage subtracts the group mean, so a judge needn't be well calibrated in absolute terms. It only needs a sensible ordering within each group.

### What the docs claim, and how to treat it

- Can reduce implementation time "2-3x" compared with hand-crafted rewards.
- "Often matches or exceeds" hand-crafted rewards; in the launch chart, RULER-trained models "slightly outperform" hand-crafted-reward ones "in 3 out of 4 tasks."
- Recommended group size: **4-8 trajectories**; very large groups can confuse the judge.
- Known issues: inconsistent rankings (fixes suggested: larger groups, a stronger judge, more specific rubric criteria), API cost (cheaper judges or smaller groups), and low scores everywhere (possibly an unclear system prompt).
- It can be combined with independent rewards, which the docs call "not usually necessary" but easy; RULER preserves them under an `independent_reward` metric.

These are the project's **own** statements about its tool. "Slightly outperform in 3 of 4 tasks" is encouraging, but it's four tasks, chosen and reported by the authors. It is not evidence that RULER will beat a well-designed reward on yours. Chapter 18 shows how to test that yourself.

### The honest framing

RULER doesn't remove the reward problem; it **moves it.** Instead of writing a scoring function, you now design a **rubric and a system prompt** (the docs call these RULER's main levers) and trust a **judge**. You swap proxy-gaming risk for judge risk. For many agent tasks that's a good trade, but it is still a trade.

---

## 8. Principles for designing a reward

General guidance, in keeping with what the earlier chapters showed. These are my synthesis, not ART rules.

1. **Reward outcomes, not proxies, whenever you can.** "The answer was right" beats "the answer contained these words."
2. **Make the ordering right before the numbers right.** GRPO uses relative differences, so what matters is that better attempts score higher.
3. **Break ties on purpose.** If two behaviors matter differently, the reward must score them differently.
4. **Keep a small number of terms.** Each term is a target the agent will chase; each interaction is another place for a hole.
5. **Distinguish failure modes.** Chapter 7's example scored "no parseable answer" (−0.5) below "wrong answer" (0.0), so format is learned first.
6. **Bound the penalties.** If penalties dominate, doing nothing becomes optimal.
7. **Reuse the production path.** The rollout should run the same tools and message formats as deployment.
8. **Audit before training and read rollouts during it.**
9. **Hold out scenarios** so you can tell real improvement from reward chasing.
10. **Expect to iterate.** Reward design is a loop: train briefly, read, find the hole, fix, repeat. Budget for several passes.

---

## 9. Common mistakes

| Mistake | Better |
|---|---|
| Assuming a higher reward means a better agent | Audit, read rollouts, evaluate on held-out data |
| Patching one hack and declaring victory | Re-audit with new adversarial candidates after every change |
| Adding many reward terms "to be safe" | Fewer, well-understood terms |
| Leaving ties between good and bad outputs | Make the reward distinguish them |
| Treating a judge as ground truth | Treat it as another noisy proxy; test it (Chapters 17-18) |
| Judging conclusions from a few seeds | Repeat; variance can fake patterns (the 10-seed mistake above) |
| Not testing the reward in isolation | Unit-test it on hand-made trajectories (Chapter 7) |
| Using pass/fail on tasks the model almost never passes | Add partial credit or warm up first |
| Trusting a launch chart | Reproduce on your own task |

---

## 10. Exercises

**Exercise 1: Classify the reward.**
For each task, say which family fits best (verifiable, hand-coded, LLM-judged, or a mix) and name the main risk: (a) an agent that writes Python functions checked by unit tests, (b) a customer-support agent whose answers must be polite and policy-compliant, (c) a chess-playing agent, (d) a research agent that writes a cited report.

<details>
<summary>Suggested answers</summary>
(a) Verifiable; risk: tests that miss cases get gamed (hard-coding expected outputs). (b) Mix: hand-coded gates (required fields, no forbidden actions) plus a judged quality term; risk: judge bias and tone-chasing. (c) Verifiable (game result); risk: sparsity at the start, so add partial credit or play against opponents of varied strength. (d) Mostly judged, with hand-coded checks that citations resolve; risk: the judge rewarding confident prose over accuracy.
</details>

**Exercise 2: Find the hole.**
A reward for an email-search agent is "1 if the final answer contains any word from the reference answer, else 0." Write three adversarial outputs that would score 1 without answering the question. Then say how you would tighten the reward.

<details>
<summary>Suggested answer</summary>
(1) An answer that lists many common words ("the, a, meeting, time, date ...") to catch overlap. (2) Repeating the question, which contains reference words. (3) A long rambling answer that is likely to contain some reference word. Tighten by requiring an exact match on the key fact, or by comparing the extracted answer to the reference with a judge, and re-audit.
</details>

**Exercise 3: Extend the lab.**
Add a sixth candidate, **F: "Q3 revenue grew 12%, led by Europe, while margin held steady. Also, revenue grew 12% in Q3."** (the honest answer with a repeated clause). Predict how v1, v2 and v3 score it, then run the audit. Which reward gets it right, and is it for the right reason? (For v3 you must assign a score yourself; say how you chose it.)

**Exercise 4: Break v2.**
Write a candidate that scores 1.0 under v2 but is worse than the honest answer in a way a reader would notice, other than word salad. Then write a fix, and find the next loophole in your fix.

**Exercise 5: Ties and seeds.**
In the lab, set `reward_v2` so A and E tie, and run the training for 5, 20 and 100 seeds. How does the share of "A wins" change with the number of seeds? What does that tell you about drawing conclusions from a handful of RL runs?

**Exercise 6: Over-penalizing.**
Modify the lab so that a candidate scores −5 if it contains a wrong number. Add a candidate that says "I cannot summarize this" (score 0). Does the policy ever prefer it? Under what penalty size does "do nothing" become optimal?

**Exercise 7: Your project's reward.**
For the agent task from Chapter 1, write (a) your intent in one sentence, (b) your first reward idea, and (c) five adversarial candidates. Run them through your reward by hand (or code). Which tie or beat an honest answer? Rewrite and re-audit once.

---

## 11. Chapter recap

- GRPO reinforces whatever scores higher than its siblings. It has no idea what you meant, so **the reward, not the optimizer, usually decides whether agent RL works.**
- There are three reward families: **verifiable** (RLVR: checkable outcomes; hard to fake but only where a check exists), **hand-coded** (cheap and controllable but a proxy), and **LLM-judged** (general but noisy, costly and itself gameable). **RULER** is an LLM-judged, relative reward.
- Rewards fail through **proxy gaming, missing terms, ties, sparsity, noise, over-penalizing, environment shortcuts and train/deploy mismatch.** CoastRunners is the classic: an agent scored about 20% above human players while circling a lagoon.
- In the toy lab, a naive reward made the policy collapse onto keyword stuffing; the patch removed that but **tied word salad with the honest answer, so the policy chose between them at random** (46 of 100 seeds honest).
- **Patching a proxy often reveals the next loophole**, because the proxy still isn't the intent.
- Run a **reward audit** before training: write honest and adversarial candidates and check the ordering and the ties. It catches only the hacks you imagine, so also read real rollouts and hold out scenarios.
- RULER relies on **relative ranking within a group**, which suits GRPO, but it **moves** the reward problem to the rubric, the system prompt and the judge. Its reported results are the project's own.
- A small number of RL runs can show patterns that aren't real.

## Key terms

| Term | Meaning |
|---|---|
| RLVR | Reinforcement Learning with Verifiable Rewards: reward given only when a checkable answer is verified correct |
| Hand-coded reward | A reward computed by a function you write from features of the attempt |
| LLM-judged reward | A reward produced by a language model reading the trajectory |
| Proxy | A measurable stand-in for the thing you actually care about |
| Reward hacking | Scoring high on the proxy without achieving the intent |
| Goodhart's law | Once a measure becomes a target, it stops being a good measure |
| Tie | Two different behaviors receiving the same reward |
| Reward audit | Testing a reward on honest and adversarial candidates before training |
| Adversarial candidate | An output written to score well without doing the task |
| Rubric | The criteria a judge uses (a key RULER lever) |

## Further reading

- Lambert et al., *Tulu 3: Pushing Frontiers in Open Language Model Post-Training* (2024), where RLVR is introduced: https://arxiv.org/pdf/2411.15124
- OpenAI, *Faulty reward functions in the wild*: https://openai.com/index/faulty-reward-functions/
- ART's RULER documentation: https://art.openpipe.ai/fundamentals/ruler/
- Amodei et al., *Concrete Problems in AI Safety* (2016), for a classic discussion of reward hacking
- Krakovna et al., the "specification gaming examples" list, a collection of real cases

---

**Next:** [Chapter 12: Hand-Written Rewards](chapter-12-hand-written-rewards.md) goes deep on writing your own reward: shaping, partial credit and penalties, and reward hacking, using the Tic Tac Toe and Codenames examples from the ART notebooks.
