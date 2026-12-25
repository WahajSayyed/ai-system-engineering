# Chapter 14: RULER Concepts

**Part 4: RULER | Level: RULER | Estimated time: 75-90 minutes**

---

## Learning objectives

By the end of this chapter you will be able to:

1. Say what RULER stands for and what problem it solves.
2. Explain the three ideas inside it: **judge the whole group at once**, **no labels or reward code**, and **GRPO only needs relative scores**.
3. Trace what `ruler_score_group` does to a trajectory group, step by step, from the group going in to rewards coming out.
4. Explain what the shared-prefix step is for, and what happens to a group of identical trajectories.
5. Predict how judge scores turn into advantages, including why near-ties are dangerous.
6. State what RULER does *not* promise.

Prerequisites: Chapters 3 (advantages), 9 (`scale_rewards`), 11 and 13 (reward families, verifiable vs not). Chapter 15 is the hands-on follow-up.

> **Sources and verification.** I read these on 14 October 2026: ART's RULER docs page, and the source of `src/art/rewards/ruler.py` in the ART repository. The fetch tool I used returns **summaries, not raw files**, so statements about the source are my reading of a summary and the small functions below are **my reconstructions**, not copied code. I could **not** read OpenPipe's launch announcement (the blog URL now shows only a migration notice), so the performance claims quoted here come from the docs page and are the project's own, unverified. The experiments in Section 6 are **toy programs I wrote and ran**; no judge model was called. One of them rests on an **assumption** (a judge has a per-call calibration drift) that I state where it appears.

---

## 1. The problem RULER solves

Chapter 13 ended with tasks that have no automatic check: helpfulness, a good answer from an inbox, a tidy report. Your options were a hand-coded proxy (gameable), human labels (slow, costly) or an **LLM judge**.

An LLM judge sounds simple: ask a strong model "rate this attempt from 0 to 10" and use the number. In practice, scoring one attempt at a time on an absolute scale runs into trouble. What does a 7 mean? Is it the same 7 for every task and every call? **RULER** is ART's answer to doing LLM judging in a way that fits GRPO.

The name: **Relative Universal LLM-Elicited Rewards**.

- **Relative**: the judge sees several attempts at the same task together, and scores them against each other.
- **Universal**: the same method applies to many tasks without task-specific reward code.
- **LLM-Elicited**: the rewards come from asking a language model.

---

## 2. Three ideas

### Idea 1: judge the group together

Generate N rollouts for the same scenario (you already do this for GRPO), pass them **all to the judge in one call**, and get a score between 0 and 1 for each. The docs summarize the motivation as "Relative scoring is easier than absolute scoring." That is the project's claim; the intuition is that picking the better of two answers is easier than deciding what an answer is worth in isolation. Section 6 shows one mechanism by which a shared call could help, under an assumption I flag.

### Idea 2: no labels, no reward function

The docs say RULER "requires no labeled data, expert feedback, or hand-crafted reward functions." What replaces them is the **agent's system prompt**: the judge is told the trajectories share a goal, and the docs say the system prompt should state that goal clearly because RULER uses it to understand the task. You can also pass a custom `rubric` (Chapter 16).

### Idea 3: GRPO only needs relative scores

Chapter 3: GRPO subtracts the group mean and (by default) divides by the group's standard deviation. The *absolute* value of a reward drops out. All that survives is how each rollout compares with its siblings. A judge that produces good *relative* scores is therefore exactly what the algorithm consumes. The docs make the same point.

Put together:

> Ask a judge to rank-and-score the whole group; use its scores as rewards; let GRPO turn them into advantages.

---

## 3. What `ruler_score_group` does

This is my reading of the source, step by step.

**Signature (as I read it):**

```python
ruler_score_group(group, judge_model="openai/o3", extra_litellm_params=None,
                  rubric=DEFAULT_RUBRIC, *, swallow_exceptions=False, debug=False)
    -> art.TrajectoryGroup | None
```

There is also a lower-level `ruler(message_lists, judge_model=..., ..., tools=None, debug=False)` that takes raw chat-message lists and returns a list of scores.

**Steps:**

1. **Copy.** The function deep-copies the group's trajectories. Your original group is not modified; it returns a new `TrajectoryGroup`.
2. **Keep your own reward.** Each trajectory's existing `reward` is saved in `metrics["independent_reward"]`.
3. **Find the shared prefix.** Messages are compared index by index across all trajectories. The leading messages that are identical everywhere (usually the system prompt and the user's question) are written once inside a `<context>` block.
4. **Serialize what differs.** Each trajectory's remaining messages go inside `<trajectory id="N">` tags. If you supply `tools`, they appear in an `<available_tools>` block.
5. **Ask the judge.** The system message says all trajectories share the same goal and asks for a 0-1 score for each, followed by "Grading standards:" and the rubric. The call goes through LiteLLM with a structured response format, and caching is off.
6. **Parse.** The response is a list of items, each with `trajectory_id`, `explanation` and `score`. The number of scores must match the number of trajectories, or a `ValueError` is raised.
7. **Write back.** Scores are matched to trajectories **by position** (the `trajectory_id` values are not checked). Each trajectory gets `metrics["ruler_score"]`, its `reward` is **replaced** by the score, and the judge's explanation is logged on it.
8. **Cost.** If an ART metrics builder is active, the judge's cost is recorded under `judge/ruler`.

**The default rubric** is a short four-bullet string. Three fragments I could see: "should always get a significantly higher score", "avoiding unproductive detours", "You may give some partial credit".

**Defaults worth remembering:** `judge_model="openai/o3"`, `swallow_exceptions=False` (a judge failure raises), `debug=False` (set it to see the judge's raw JSON).

### Edge cases from the source

| Situation | What happens (as I read it) |
|---|---|
| Empty group | Returns an empty group |
| A single trajectory, or every trajectory identical | Treated as one trajectory: scored **on its own**, and that one score is **copied to all**. No relative comparison happens, and (for a single trajectory) no warning |
| A trajectory with `additional_histories` | Raises `ValueError`, **before** the `try` block, so `swallow_exceptions=True` does not cover it |
| Judge returns a score outside 0-1 | The 0-1 range is requested in the prompt; I saw **no validator** that enforces it |
| Judge failure with `swallow_exceptions=True` | Prints a message and returns `None` instead of a group |

The identical-trajectories case matters: every copy of the same score means every advantage is zero, a dead group (Chapter 3). The lab below shows it.

---

## 4. Why a shared prefix?

Look at a group of 6 rollouts for "When is the Q3 review?". All six start with the same system prompt and question. Sending that six times would waste tokens and bury what the judge should look at, which is the *differences*. So RULER writes the shared part once and lists only the divergent parts under each trajectory ID.

A consequence: the judge is told to compare, and what it compares is what the agent *did* after the shared setup.

---

## 5. What RULER does not promise

- **It is not a trained reward model.** Nothing is trained; a general LLM is prompted each time.
- **Scores are only comparable inside one group.** A 0.6 in one group and a 0.6 in another group mean nothing across groups. GRPO only compares within a group, so this is fine for training, but don't plot an average RULER score as if it were an accuracy.
- **The judge sees only what is in the trajectories** (plus tools and rubric). Facts it cannot see in the transcript, such as whether an email address was actually correct, it cannot check.
- **It is still a reward you must audit** (Chapter 11). Judges have biases; Chapter 17 covers failure modes.
- **It does not remove the need for an evaluation metric.** Judge-scored training reward and real success are different numbers (Chapters 12 and 13).

---

## 6. Lab: the mechanics, offline

No judge model is called in these experiments. They test mechanics, using small programs I wrote.

### Part A: the shared prefix and the dead-group case

A reconstruction of the prefix step, tested on a 3-trajectory group:

```
shared prefix messages: 2  (system + user)
suffix lengths: [1, 2, 1]
mode: relative: suffixes compared side by side
identical group -> single/identical: scored on its own, score copied to all
one trajectory  -> single/identical: scored on its own, score copied to all
```

### Part B: from scores to advantages

Chapter 3's advantage, `(r - mean) / std`, applied to judge-style scores:

```
spread                             scores [0.9, 0.6, 0.6, 0.2] -> advantages [1.31, 0.1, 0.1, -1.51]
same offset +0.3 on every score    scores [1.2, 0.9, 0.9, 0.5] -> advantages [1.31, 0.1, 0.1, -1.51]
all identical                      scores [0.7, 0.7, 0.7, 0.7] -> advantages [0.0, 0.0, 0.0, 0.0]
judge nearly ties                  scores [0.71, 0.7, 0.7, 0.69] -> advantages [1.41, 0.0, 0.0, -1.41]
```

Three observations:

1. **Adding the same offset to every score changes nothing** (rows 1 and 2 have identical advantages). A judge that scores everything 0.3 higher gives the same training signal. That is Idea 3 in action.
2. **Identical scores give zero advantage everywhere** (row 3): a dead group.
3. **A near-tie becomes a strong signal** (row 4). Scores of 0.71, 0.70, 0.70 and 0.69 differ by 0.02 at most, yet the advantages are plus and minus 1.41. With `scale_rewards=True` (the default I documented for `LocalBackend` in Chapter 9), dividing by the group's standard deviation inflates tiny differences. If the judge's tiny gaps are noise, you have just amplified noise to full strength. Watch `train/reward_std_dev` (Chapter 10): a very small value alongside learning that looks active is a warning sign.

### Part C: judging alone vs judging together

**The toy.** Each rollout has a hidden quality drawn from a normal distribution (mean 0.5, standard deviation 0.15). A judge's score is that quality plus a small per-score noise (standard deviation 0.05). I compare two ways of calling the judge:

- **Alone:** each rollout is judged in its own call. Each call has its own **calibration drift** (a random shift added to that call's scores).
- **Together:** the whole group of 6 is judged in one call, so all six scores share **one** drift.

I measure **pairwise ordering accuracy**: the share of rollout pairs whose scores order them correctly (0.5 is a coin flip), over 3,000 groups, for different drift sizes.

**The assumption.** The toy *assumes* a judge's calibration wobbles from call to call. I did not measure that for any real judge. If the drift is zero, there is no advantage to judging together, and the table shows that.

```
drift sd   alone  together   (pairwise ordering accuracy; 0.5 = coin flip)
     0.00   0.895     0.898
     0.05   0.858     0.898
     0.10   0.798     0.898
     0.20   0.703     0.898
     0.40   0.617     0.898
```

**Reading it.**

- With **no drift**, alone and together are equal (0.895 vs 0.898; the gap is sampling noise).
- As drift grows, judging **alone** gets worse (down to 0.617 at drift 0.40), while judging **together** stays at 0.898. A drift shared by the whole group shifts every score equally, and Part B showed that a common shift cancels.
- So the toy shows a *mechanism*: **if** calibration drifts between calls, a single shared call removes it. Whether real judges drift enough for this to matter is an empirical question. The docs' "3 out of 4 tasks" result (below) is the project's evidence, not mine.

### The code

```python
"""Chapter 14 lab: the mechanics behind RULER, offline (no judge model is called anywhere).

Part A: shared-prefix handling, RECONSTRUCTED from my reading of ART's ruler.py (as summarized by a fetch tool).
Part B: from judge scores to GRPO advantages, including the 'all identical' dead-group case.
Part C: toy simulation: judging each rollout alone vs judging the whole group in one call.
        The toy ASSUMES a judge has a per-call calibration drift. That assumption is the premise, not a finding.
"""
import numpy as np

# ---------- Part A: common prefix ----------
def common_prefix_len(message_lists):
    """Compare messages index by index across all lists; return how many leading messages are identical."""
    if not message_lists:
        return 0
    n = min(len(m) for m in message_lists)
    k = 0
    while k < n and all(m[k] == message_lists[0][k] for m in message_lists):
        k += 1
    return k

def build_judge_input(message_lists):
    """Return (shared_context, per_trajectory_suffixes, mode). Mirrors the behaviour I read about."""
    k = common_prefix_len(message_lists)
    if all(len(m) == k for m in message_lists):          # every trajectory equals the shared prefix (or only one given)
        return None, [message_lists[0]], "single/identical: scored on its own, score copied to all"
    return message_lists[0][:k], [m[k:] for m in message_lists], "relative: suffixes compared side by side"

def part_a():
    sys_msg = {"role": "system", "content": "You are an email agent."}
    user = {"role": "user", "content": "When is the Q3 review?"}
    g = [
        [sys_msg, user, {"role": "assistant", "content": "Friday."}],
        [sys_msg, user, {"role": "assistant", "content": "Let me search first."}, {"role": "tool", "content": "..."}],
        [sys_msg, user, {"role": "assistant", "content": "I don't know."}],
    ]
    ctx, suff, mode = build_judge_input(g)
    print(f"shared prefix messages: {len(ctx)}  (system + user)")
    print("suffix lengths:", [len(s) for s in suff])
    print("mode:", mode)
    same = [[sys_msg, user, {"role": "assistant", "content": "Friday."}]] * 3
    print("identical group ->", build_judge_input(same)[2])
    print("one trajectory  ->", build_judge_input(same[:1])[2])

# ---------- Part B: scores -> advantages ----------
def advantages(scores):
    r = np.array(scores, dtype=float)
    return (r - r.mean()) / (r.std() + 1e-8)

def part_b():
    for name, s in [("spread", [0.9, 0.6, 0.6, 0.2]),
                    ("same offset +0.3 on every score", [1.2, 0.9, 0.9, 0.5]),
                    ("all identical", [0.7, 0.7, 0.7, 0.7]),
                    ("judge nearly ties", [0.71, 0.70, 0.70, 0.69])]:
        print(f"{name:34s} scores {s} -> advantages {np.round(advantages(s), 2).tolist()}")

# ---------- Part C: alone vs together ----------
def pair_acc(q, s):
    """Fraction of pairs ordered correctly by scores s relative to latent quality q (ties count half)."""
    ok = tot = 0.0
    for i in range(len(q)):
        for j in range(i + 1, len(q)):
            if q[i] == q[j]:
                continue
            tot += 1
            d = (q[i] - q[j]) * (s[i] - s[j])
            ok += 1.0 if d > 0 else 0.5 if d == 0 else 0.0
    return ok / tot

def simulate(drift, n=6, groups=3000, q_sd=0.15, eps_sd=0.05, seed=0):
    rng = np.random.default_rng(seed)
    alone, together = [], []
    for _ in range(groups):
        q = rng.normal(0.5, q_sd, n)                       # latent quality of each rollout
        s_alone = q + rng.normal(0, drift, n) + rng.normal(0, eps_sd, n)       # a fresh drift for every call
        s_group = q + rng.normal(0, drift) + rng.normal(0, eps_sd, n)          # ONE drift shared by the whole call
        alone.append(pair_acc(q, s_alone)); together.append(pair_acc(q, s_group))
    return np.mean(alone), np.mean(together)

def part_c():
    print(f"{'drift sd':>9s} {'alone':>7s} {'together':>9s}   (pairwise ordering accuracy; 0.5 = coin flip)")
    for d in (0.0, 0.05, 0.1, 0.2, 0.4):
        a, t = simulate(d)
        print(f"{d:9.2f} {a:7.3f} {t:9.3f}")

if __name__ == "__main__":
    print("== A. shared prefix =="); part_a()
    print("\n== B. scores -> advantages =="); part_b()
    print("\n== C. judge alone vs together =="); part_c()
```

Run with `python ch14_ruler_concepts.py`.

---

## 7. How to think about the claims

From the docs page, with my caveats:

| Claim | Status |
|---|---|
| Needs no labeled data or hand-crafted reward functions | A design property, visible in the source: only trajectories, tools and a rubric go to the judge |
| "Can reduce implementation time by 2-3x compared to hand-crafted rewards" | Project's claim; unverified |
| "In 3 out of 4 tasks, models trained with RULER slightly outperform those trained with hand-crafted reward functions" | Project's claim; "slightly" and "3 of 4" mean small samples; I could not read the announcement for details |
| Use 4-8 trajectories per group; very large groups "can confuse the judge" | A recommendation; Chapter 17 tests the reasoning |
| Cheaper judges such as Qwen3 32B "often work well" | Project's claim; unverified |

A reasonable stance: RULER is a strong default **when no check exists**, and one to test against a hand-written reward when you can afford the comparison (Chapter 18).

---

## 8. Common mistakes

1. **Treating RULER scores as absolute quality.** They are only comparable within a group.
2. **Judging a group of identical trajectories.** The score is copied to all and the group learns nothing.
3. **Huge groups.** The docs say they can confuse the judge, and cost grows too.
4. **Leaving the system prompt vague.** RULER uses it to learn the goal.
5. **Using trajectories with `additional_histories`.** The source raises an error and `swallow_exceptions` won't catch it.
6. **Ignoring near-tie groups.** With std scaling, a judge's tiny differences become large advantages.

---

## 9. Exercises

1. **Explain.** In two sentences, why can a judge's "everything is 0.3 higher" habit not hurt GRPO training, while a judge's near-ties can?
2. **Compute.** Scores `[0.8, 0.5, 0.5, 0.2]`: compute the advantages by hand, then check with `advantages` in the lab.
3. **Prefix.** For which group would `common_prefix_len` return 0? Construct one, and say what the judge would then receive.
4. **Drift.** Change `simulate` so the group size is 4 and then 8. Does the "together" advantage grow or shrink? Predict first.
5. **No drift?** Find, by running the toy, the smallest drift where "alone" falls more than 0.05 below "together". Why is this number not a fact about real judges?
6. **Design.** Name a task where all rollouts in a group would look identical to the judge, and say how you would make the group more varied.

---

## 10. Chapter recap

- **RULER** = Relative Universal LLM-Elicited Rewards: an LLM judge scores all rollouts of a scenario together, from 0 to 1, using the agent's system prompt and an optional rubric.
- It works because **GRPO only needs relative scores**, and scores are only meaningful inside a group.
- `ruler_score_group` copies the group, saves your reward as `independent_reward`, writes the shared prefix once, asks the judge for scores and explanations, and replaces each reward by position.
- Identical trajectories (or a single one) are scored once and copied: a dead group.
- A common offset cancels in the advantage; near-ties are amplified by std scaling.
- In my toy, judging together removed a per-call drift that hurt judging alone; the drift is an assumption, not a measurement.
- The performance claims are the project's own.

---

## Key terms

- **RULER**: Relative Universal LLM-Elicited Rewards.
- **Judge**: the LLM that scores a group's trajectories.
- **Rubric**: the grading standards text passed to the judge.
- **Shared prefix / context**: the leading messages identical across a group, written once.
- **`independent_reward`**: the metric where RULER stores your original reward before overwriting it.
- **Calibration drift**: (my toy's term) a call-level shift in a judge's scores.
- **Pairwise ordering accuracy**: the share of rollout pairs a scoring method orders correctly.

---

## Further reading

- ART's RULER page: `https://art.openpipe.ai/fundamentals/ruler`
- The source, `src/art/rewards/ruler.py` in the ART repository. Read it directly; I only saw a summary.
- Chapter 3 for advantages, Chapter 9 for `scale_rewards`, Chapter 13 for when to use a judge.

**Next: Chapter 15: Using `ruler_score_group`.** Inputs and outputs, choosing a judge model, and reading the judge's explanations.
