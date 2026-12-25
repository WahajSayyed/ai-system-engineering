# Chapter 15: Using `ruler_score_group`

**Part 4: RULER | Level: RULER | Estimated time: 90-120 minutes**

---

## Learning objectives

By the end of this chapter you will be able to:

1. Call `ruler_score_group` correctly and know what it returns.
2. Choose where in your training loop to call it, and what `swallow_exceptions` changes.
3. Pick a judge model string, pass extra LiteLLM parameters, and know what the docs and notebooks actually show.
4. Read the output: the new `reward`, the `ruler_score` and `independent_reward` metrics, and the judge's explanation.
5. Estimate the judge's input size and the number of judge calls per training step.
6. Guard against the failure paths: a judge that returns garbage, the wrong number of scores, a score outside 0-1, and trajectories with `additional_histories`.

Prerequisites: Chapters 7 (rollouts and `gather_trajectory_groups`) and 14 (what RULER is). Chapter 16 covers custom rubrics and prompts.

> **Sources and verification.** On 14-15 October 2026 I read ART's RULER docs page (`ruler.md`), the ART•E notebook source (`examples/art-e.ipynb` in `OpenPipe/art-notebooks`), and, in Chapter 14, `ruler.py`. The fetch tool I used returns **summaries, not raw files**, so the quotes are short fragments and any code I show for ART's own behavior is **my reconstruction**. I did **not** run `ruler_score_group` against a real judge: I could not install ART or call a judge from this environment. What I *did* run is an **offline stand-in with a fake judge** (Section 7). It checks my understanding of the pipeline and the failure paths; it says nothing about how good any real judge is. Where the sources disagree with each other, or with earlier chapters, I flag it.

---

## 1. The call, in its smallest form

From the docs page:

```python
from art.rewards import ruler_score_group

judged_group = await ruler_score_group(group, "openai/o3", debug=True)

if judged_group:  # judging can fail; the result is then falsy
    for traj in judged_group.trajectories:
        print(f"Reward: {traj.reward}")
        print(f"RULER explanation: {traj.logs[-1]}")
```

What goes in: an `art.TrajectoryGroup` of rollouts for **one scenario** (Chapter 14: 4-8 per group is the docs' recommendation). What comes out: a **new** group, with each trajectory's `reward` replaced by the judge's score. Your original group is not modified.

Parameters (as I read them): `group`, `judge_model` (a string; the source's default is `"openai/o3"`), `extra_litellm_params`, `rubric`, and keyword-only `swallow_exceptions` (default `False`) and `debug` (default `False`).

There is also the lower-level `ruler(message_lists, judge_model, ...)`, which takes raw chat-message lists and returns a list of items with `trajectory_id`, `explanation` and `score`. Use it when your data is not in `art.Trajectory` objects.

---

## 2. Where to call it

### Pattern A: `after_each` (the docs)

```python
groups = await art.gather_trajectory_groups(
    (
        art.TrajectoryGroup(rollout(model, scenario) for _ in range(4))
        for scenario in batch_scenarios
    ),
    after_each=lambda group: ruler_score_group(
        group, "openai/o3", swallow_exceptions=True
    ),
)
await model.train(groups)
```

`after_each` runs on each group as soon as that group finishes, so judging one group can overlap with rollouts of the others. With `swallow_exceptions=True`, a judge failure returns `None` and **that group is dropped** instead of crashing the step. The docs recommend this for production.

> **Doc/earlier-chapter mismatch.** The docs snippet ends with `await model.train(groups)`. Throughout this course (Chapters 6-9) training was `backend.train(model, groups, ...)`. I did not check which is current. If one fails for you, try the other and check the version you installed.

### Pattern B: after gathering (the ART•E notebook)

As the summary describes it, the ART•E notebook gathers each batch's groups first, and **then** calls `ruler_score_group(group, "openai/gpt-5.4", debug=True)` on each group. It also has a sanity-check cell that calls it on three hand-written trajectories.

### Which to use

| | `after_each` | After gathering |
|---|---|---|
| Overlaps judging with rollouts | Yes | No |
| Easy to inspect groups before judging | Harder | Easy |
| Failed judge | Dropped group if `swallow_exceptions=True` | You handle it in your loop |

Start with pattern B while you are learning (you can print the groups, judge them, print the result). Move to `after_each` when the loop works. One caution from Chapter 7: `gather_trajectory_groups` has no built-in concurrency limit, so judge calls from many groups can arrive together. Whether your provider's rate limits will bite is something I could not check.

---

## 3. Choosing a judge

### The model string

The judge is any model LiteLLM can call. The docs show:

```python
await ruler_score_group(group, "openai/o4-mini")
await ruler_score_group(group, "anthropic/claude-sonnet-4-20250514")
await ruler_score_group(group, "ollama/qwen3:32b")
```

and extra parameters passed through to LiteLLM:

```python
await ruler_score_group(group, "openai/o3",
    extra_litellm_params={"temperature": 0.7, "max_tokens": 1000})
await ruler_score_group(group, "openai/gpt-4",
    extra_litellm_params={"api_base": "http://localhost:8000"})
```

**API keys.** The docs page does not name any key variables. The ART•E notebook, as summarized, requires `OPENAI_API_KEY` for its OpenAI judges. For other providers, LiteLLM normally reads the provider's usual environment variable; I did not verify that here, so check LiteLLM's docs for yours.

**Model names go stale.** The docs examples name `o3`, `o4-mini` and a dated Claude model; the ART•E notebook (as summarized) uses `openai/gpt-5.4` for RULER and `openai/gpt-5.4-mini` for a separate correctness judge. I cannot confirm any of these are currently available to you. Treat names as examples and check your provider.

### What the docs say about cost and quality

- Cheaper judges such as Qwen3 32B "often work well" (project's claim, not verified by me).
- If rankings are **inconsistent**: use a larger group, a more capable judge, or a more specific rubric.
- If **cost** is high: use a cheaper judge, or reduce group size.

### A practical way to choose

Don't pick by reputation. Run a small check:

1. Collect 10 groups of real rollouts.
2. Rank each group yourself, quickly, best to worst.
3. Run each candidate judge on the same groups.
4. Compare: how often does each judge order pairs the way you did?
5. Compare cost per group.

Take the cheapest judge that agrees with you well enough. Chapter 18 turns this into a proper evaluation.

---

## 4. Reading the output

After `ruler_score_group` returns a group:

| Field | Meaning |
|---|---|
| `traj.reward` | The judge's score (0-1 requested). This is what GRPO will see |
| `traj.metrics["ruler_score"]` | The same score, kept as a metric |
| `traj.metrics["independent_reward"]` | Whatever reward your rollout had set before judging |
| `traj.logs[-1]` | The judge's explanation for this trajectory |

Add `debug=True` while developing: it prints the judge's raw JSON.

### Reading explanations well

Explanations are where you find out whether the judge is doing what you hoped. Read a handful per group and ask:

1. **Does it cite a real difference between the rollouts?** "Found the answer in two searches" is good. "Seems helpful" is vague.
2. **Does it mention things not in the transcript?** The judge sees only the trajectories (plus tools and rubric). A claim about a fact it cannot see is a guess.
3. **Does the ordering match your own reading?** If not, who is right?
4. **Are scores bunched?** Scores of 0.71, 0.70, 0.70 and 0.69 are a near-tie, and Chapter 14 showed std scaling turns a near-tie into large advantages.
5. **Are all scores low?** The docs list this as a symptom of an unclear system prompt, or of trajectories that do not attempt the task.

### Combining with your own reward

The docs show adding your own reward after judging:

```python
judged_group = await ruler_score_group(group, "openai/o3", debug=True)
for traj in judged_group.trajectories:
    traj.reward += traj.metrics["independent_reward"]
```

Mind the scales (Chapter 12): the judge's score is 0-1, so an independent reward of 10 would swamp it. The docs say combining is "not usually necessary".

---

## 5. Cost and call count

### Input size

Chapter 14: the shared prefix is written once. With a prefix of P tokens, N rollouts and S tokens in each rollout's divergent part, judge input is about:

- with prefix sharing: `P + N x S`
- without: `N x (P + S)`

For P = 800 and S = 600:

| N | Shared once | Repeated | Saved |
|---|---|---|---|
| 4 | 3,200 | 5,600 | 43% |
| 6 | 4,400 | 8,400 | 48% |
| 8 | 5,600 | 11,200 | 50% |
| 16 | 10,400 | 22,400 | 54% |

These are made-up sizes to show the shape. The saving grows with N, but `P + N x S` also grows linearly with N, which is one more reason the docs advise against very large groups. The prompt wrapper, the rubric and the judge's own explanations add tokens on top.

### Calls per step

One `ruler_score_group` call judges one group, so judge calls per step = groups per step. In the ART•E notebook (per the summary): 12 groups per step, 4 trajectories per group, 60 maximum steps. That is 12 judge calls per step and up to 720 over the run. Multiply by your input size and your provider's price (prices change; I give none). The notebook also runs a second judge for correctness, which adds its own calls.

The docs also say the judge's response cost is recorded under `judge/ruler` when an ART metrics builder is active (Chapter 10): watch it from the first step.

---

## 6. Failure paths and guards

| Failure | What happens (as I read it) | What to do |
|---|---|---|
| Judge call errors or returns empty content | Raises, or with `swallow_exceptions=True` returns `None` | Use `swallow_exceptions=True` in training; count how many groups are dropped |
| Judge returns the wrong number of scores | `ValueError` | Same; if frequent, use a more capable judge or smaller groups |
| Score outside 0-1 | The range is requested in the prompt; I saw no validator | Add your own range check |
| Trajectory with `additional_histories` | `ValueError`, raised before the `try`, so `swallow_exceptions` does **not** catch it | Don't pass such trajectories (the docs/source say RULER doesn't support them) |
| Every trajectory identical, or one trajectory | One score, copied to all | Dead group: give your rollouts more variety, or skip judging |
| `trajectory_id` mismatch | Scores are matched **by position**; ids aren't checked | Nothing needed, but know it when debugging |

Two habits to build:

- **Log the drop rate.** If `swallow_exceptions=True` silently discards 30% of groups, training is learning from a biased 70%. Count the `None`s.
- **Check the range.** `check_scores` in the lab below is a four-line guard.

---

## 7. Lab: the pipeline, offline, with a fake judge

This runs without ART, without a network and without a model. The judge is a **fake**: it scores by how close a trajectory's word count is to 6, which has nothing to do with quality. It is there to let every step and failure path run.

What it demonstrates:

```
== 1. normal group: rewards replaced, independent_reward kept, explanation logged ==
   reward 0.80 (was 0.5)  RULER explanation: 4 words in the divergent part
   reward 0.50 (was 0.5)  RULER explanation: 11 words in the divergent part
   reward 0.90 (was 0.5)  RULER explanation: 7 words in the divergent part
   reward 0.40 (was 0.5)  RULER explanation: 12 words in the divergent part
   original group untouched: [0.5, 0.5, 0.5, 0.5]

== 2. judge failure, swallowed vs not ==
   [swallowed] KeyError: 'scores'
   swallow_exceptions=True -> None
   swallow_exceptions=False -> raised KeyError: KeyError('scores')

== 3. wrong number of scores ==
   ValueError: judge returned 1 scores for 3 trajectories

== 4. additional_histories is NOT covered by swallow_exceptions ==
   ValueError even with swallow_exceptions=True: additional_histories not supported

== 5. identical group: every reward the same ==
   rewards: [0.0, 0.0, 0.0, 0.0] -> all equal, so every advantage is zero

== 6. gather with after_each: failed groups are dropped ==
   [swallowed] KeyError: 'scores'
   3 groups in, 2 kept

== 7. combine with your own reward after judging ==
   judge + independent: [1.0, 0.7]

== 8. range guard ==
   ValueError: 1 score(s) outside [0.0, 1.0]: [1.4]

== 9. judge input size, prefix 800 tokens, each divergent part 600 tokens ==
  N  shared once   repeated   saved
  4         3200       5600     43%
  6         4400       8400     48%
  8         5600      11200     50%
 16        10400      22400     54%
```

Reading it:

1. **Rewards are replaced; your reward survives.** The original rewards (0.5) became the judge's scores, `independent_reward` kept 0.5, an explanation was logged, and the original group was untouched.
2. **Swallowed vs raised.** An empty judge response became `None` with `swallow_exceptions=True` and a raised error otherwise.
3. **The wrong score count** raises `ValueError`.
4. **`additional_histories`** raises even with `swallow_exceptions=True`.
5. **An identical group** produces equal rewards: zero advantages.
6. **`after_each` plus a flaky judge:** 3 groups in, 2 kept. The dropped group is simply gone.
7. **Adding an independent reward after judging.**
8. **The range guard** catches a score of 1.4.
9. **Input size:** the table from Section 5.

### The code

```python
"""Chapter 15 lab: a stand-in for the ruler_score_group pipeline, with a FAKE judge. Nothing here calls ART or any model.

The stand-in follows my reading of ART's docs and ruler.py (via summaries). It exists so you can see every step,
and the failure paths, before spending judge money. Names ending in `_like` are mine, not ART's.
"""
import asyncio
import copy
import json
from dataclasses import dataclass, field


@dataclass
class Traj:
    messages: list
    reward: float = 0.0
    metrics: dict = field(default_factory=dict)
    logs: list = field(default_factory=list)
    additional_histories: list = field(default_factory=list)


# ---------- building the judge input ----------
def common_prefix_len(lists):
    n = min(len(m) for m in lists)
    k = 0
    while k < n and all(m[k] == lists[0][k] for m in lists):
        k += 1
    return k


def build_prompt(lists, rubric):
    """Return (system, user, identical). If every trajectory equals the shared prefix (or only one is given),
    send ONE full trajectory and no context, as I read the real code doing."""
    k = common_prefix_len(lists)
    system = ("All trajectories share the same goal. Score each from 0 to 1.\n"
              f"Grading standards:\n{rubric}")
    identical = all(len(m) == k for m in lists)
    if identical:
        user = "Trajectories:\n" + f'<trajectory id="1">{json.dumps(lists[0])}</trajectory>'
        return system, user, True
    user = f"<context>{json.dumps(lists[0][:k])}</context>\n" if k else ""
    user += "Trajectories:\n" + "\n".join(
        f'<trajectory id="{i + 1}">{json.dumps(m[k:])}</trajectory>' for i, m in enumerate(lists))
    return system, user, False


# ---------- the scoring function ----------
async def ruler_like(lists, judge_fn, rubric="- better progress toward the goal scores higher"):
    """judge_fn(system, user) -> JSON string like {"scores":[{"trajectory_id":"1","explanation":"..","score":0.8}, ...]}"""
    if not lists:
        return []
    system, user, identical = build_prompt(lists, rubric)
    raw = await judge_fn(system, user)
    data = json.loads(raw or "{}")
    scores = data["scores"]                       # KeyError if the judge returned {}
    expected = 1 if identical else len(lists)
    if len(scores) != expected:
        raise ValueError(f"judge returned {len(scores)} scores for {expected} trajectories")
    if identical:
        return [scores[0]] * len(lists)            # one score copied to all
    return scores                                  # matched to trajectories BY POSITION


async def ruler_score_group_like(group, judge_fn, *, swallow_exceptions=False, rubric="- better progress scores higher"):
    if not group:
        return []
    if any(t.additional_histories for t in group):
        raise ValueError("additional_histories not supported")   # raised BEFORE the try, like in the source I read
    new = copy.deepcopy(group)
    for t in new:
        t.metrics["independent_reward"] = t.reward
    try:
        scores = await ruler_like([t.messages for t in new], judge_fn, rubric)
    except Exception as e:
        if swallow_exceptions:
            print(f"   [swallowed] {type(e).__name__}: {e}")
            return None
        raise
    for t, s in zip(new, scores):
        t.metrics["ruler_score"] = s["score"]
        t.reward = s["score"]
        t.logs.append(f"RULER explanation: {s['explanation']}")
    return new


async def gather_like(groups, after_each=None):
    """Stand-in for gather_trajectory_groups: run after_each on each group, drop groups that come back None."""
    out = []
    for g in groups:
        g2 = await after_each(g) if after_each else g
        if g2:
            out.append(g2)
    return out


# ---------- a FAKE judge: scores by answer length closeness to 6 words, purely for demonstration ----------
async def fake_judge(system, user):
    import re
    items = re.findall(r'<trajectory id="(\d+)">(.*?)</trajectory>', user, flags=re.S)
    out = []
    for tid, body in items:
        words = len(re.findall(r"[A-Za-z]+", body))
        out.append({"trajectory_id": tid, "explanation": f"{words} words in the divergent part",
                    "score": round(max(0.0, 1 - abs(words - 6) / 10), 2)})
    return json.dumps({"scores": out})


def make_group(texts, reward=0.0):
    sys_m = {"role": "system", "content": "You are an email agent."}
    u = {"role": "user", "content": "When is the Q3 review?"}
    return [Traj([sys_m, u, {"role": "assistant", "content": t}], reward=reward) for t in texts]


def check_scores(scores, lo=0.0, hi=1.0):
    """Guard I would add myself: the 0-1 range is only requested of the judge, so verify it."""
    bad = [s for s in scores if not (lo <= s["score"] <= hi)]
    if bad:
        raise ValueError(f"{len(bad)} score(s) outside [{lo}, {hi}]: {[s['score'] for s in bad]}")
    return scores


# ---------- token cost arithmetic (no prices: they change) ----------
def judge_input_tokens(n, prefix, suffix, dedup=True):
    return prefix + n * suffix if dedup else n * (prefix + suffix)


async def demo():
    print("== 1. normal group: rewards replaced, independent_reward kept, explanation logged ==")
    g = make_group(["Friday.", "The Q3 review is on Friday at ten.", "I don't know.", "Let me search the inbox for that meeting now."], reward=0.5)
    judged = await ruler_score_group_like(g, fake_judge)
    for t in judged:
        print(f"   reward {t.reward:.2f} (was {t.metrics['independent_reward']})  {t.logs[-1]}")
    print(f"   original group untouched: {[t.reward for t in g]}")

    print("\n== 2. judge failure, swallowed vs not ==")
    async def broken(system, user): return ""
    print("   swallow_exceptions=True ->", await ruler_score_group_like(make_group(["a", "b"]), broken, swallow_exceptions=True))
    try:
        await ruler_score_group_like(make_group(["a", "b"]), broken)
    except Exception as e:
        print(f"   swallow_exceptions=False -> raised {type(e).__name__}: {e!r}")

    print("\n== 3. wrong number of scores ==")
    async def short(system, user): return json.dumps({"scores": [{"trajectory_id": "1", "explanation": "x", "score": 0.5}]})
    try:
        await ruler_score_group_like(make_group(["a", "b", "c"]), short)
    except ValueError as e:
        print("   ValueError:", e)

    print("\n== 4. additional_histories is NOT covered by swallow_exceptions ==")
    g2 = make_group(["a", "b"]); g2[0].additional_histories = [object()]
    try:
        await ruler_score_group_like(g2, fake_judge, swallow_exceptions=True)
    except ValueError as e:
        print("   ValueError even with swallow_exceptions=True:", e)

    print("\n== 5. identical group: every reward the same ==")
    ident = await ruler_score_group_like(make_group(["Friday."] * 4), fake_judge)
    print("   rewards:", [t.reward for t in ident], "-> all equal, so every advantage is zero")

    print("\n== 6. gather with after_each: failed groups are dropped ==")
    calls = {"n": 0}
    async def flaky(system, user):
        calls["n"] += 1
        return "" if calls["n"] == 2 else await fake_judge(system, user)
    groups = [make_group(["Friday.", "Friday at ten, I think."]) for _ in range(3)]
    kept = await gather_like(groups, after_each=lambda grp: ruler_score_group_like(grp, flaky, swallow_exceptions=True))
    print(f"   {len(groups)} groups in, {len(kept)} kept")

    print("\n== 7. combine with your own reward after judging ==")
    gg = make_group(["Friday.", "The Q3 review is on Friday at ten."], reward=0.2)
    jj = await ruler_score_group_like(gg, fake_judge)
    for t in jj:
        t.reward += t.metrics["independent_reward"]
    print("   judge + independent:", [round(t.reward, 2) for t in jj])

    print("\n== 8. range guard ==")
    try:
        check_scores([{"score": 0.7}, {"score": 1.4}])
    except ValueError as e:
        print("   ValueError:", e)

    print("\n== 9. judge input size, prefix 800 tokens, each divergent part 600 tokens ==")
    print(f"{'N':>3s} {'shared once':>12s} {'repeated':>10s} {'saved':>7s}")
    for n in (4, 6, 8, 16):
        a, b = judge_input_tokens(n, 800, 600), judge_input_tokens(n, 800, 600, dedup=False)
        print(f"{n:3d} {a:12d} {b:10d} {1 - a / b:7.0%}")


if __name__ == "__main__":
    asyncio.run(demo())
```

Run with `python ch15_ruler_pipeline.py`. Names ending in `_like` are mine, not ART's.

**One thing I corrected while building it.** My first version of the identical-group case sent an empty message list to the judge instead of one full trajectory, which is not what I had read in the source. I fixed the stand-in to send a single trajectory and copy its score.

---

## 8. Common mistakes

1. **Calling the judge without a clear system prompt.** RULER uses it to learn the goal (Chapter 14).
2. **Using `swallow_exceptions=True` and never counting the drops.**
3. **Judging huge groups.** Cost and confusion both grow.
4. **Trusting model names from a tutorial.** They change; check your provider.
5. **Averaging RULER scores over groups as if they were accuracy.** They only mean something within a group.
6. **Passing trajectories with `additional_histories`.**
7. **Skipping the explanations.** They are the cheapest audit you have.

---

## 9. Exercises

1. **Read.** In the lab output, why did the trajectory with 7 words score higher than the one with 4? What does this tell you about the fake judge, and what would be the equivalent question for a real judge?
2. **Count.** A run has 10 groups per step, 6 rollouts per group, 100 steps. How many judge calls? If `swallow_exceptions=True` drops 5% of groups, how many groups reach training?
3. **Input size.** With P = 1,200 and S = 900, compute judge input for N = 4 and N = 8, with and without prefix sharing.
4. **Break it.** Make `fake_judge` return a score of `-0.2` for one trajectory. Does anything in the stand-in pipeline catch it on its own? What happens if you never call `check_scores`?
5. **Choose.** Write the five-step judge-selection check from Section 3 as a script skeleton, with your own ranking in a JSON file.
6. **Order.** Call the stand-in on a group whose rollouts differ only in the last word. What do you expect the scores to look like, and what would std scaling do to them?

---

## 10. Chapter recap

- `ruler_score_group(group, judge_model, ...)` returns a **new** group whose rewards are the judge's 0-1 scores; your original reward is kept in `independent_reward`, the score in `ruler_score`, and the explanation in the last log entry.
- Call it **after gathering** while learning, or via **`after_each`** in a finished loop, with `swallow_exceptions=True` for production and a count of dropped groups.
- The judge is any LiteLLM model string; model names in docs and notebooks go stale, and the docs don't name API key variables.
- Judge calls per step equal groups per step; input size is about `P + N x S` with prefix sharing.
- Guard the failure paths: empty responses, wrong counts, out-of-range scores, and `additional_histories` (which `swallow_exceptions` does not cover).
- Read explanations: they tell you whether the judge sees real differences.
- I tested only an offline stand-in with a fake judge, not ART itself.

---

## Key terms

- **`ruler_score_group`**: ART's function that judges a trajectory group and returns a new group with judged rewards.
- **`after_each`**: a hook of `gather_trajectory_groups` run on each finished group.
- **`swallow_exceptions`**: return `None` on judge errors instead of raising.
- **Judge model string**: a LiteLLM model name such as `openai/o3`.
- **`independent_reward`**: the reward your rollout had before judging.
- **Explanation**: the judge's per-trajectory reasoning, logged on the trajectory.
- **Range guard**: your own check that scores lie in 0-1.

---

## Further reading

- ART's RULER page: `https://art.openpipe.ai/fundamentals/ruler`
- The ART•E notebook: `examples/art-e.ipynb` in `OpenPipe/art-notebooks`. Read the real judge setup and group sizes; I saw a summary, and the summary shows inconsistencies (a comment saying 10 steps against a setting of 60).
- LiteLLM's provider documentation, for model strings and environment variables.
- Chapter 7 on gathering, Chapter 10 on cost metrics, Chapter 14 for the concepts.

**Next: Chapter 16: Custom Rubrics and Prompt Design.** When to customize the rubric, and why the agent's system prompt often matters more.
