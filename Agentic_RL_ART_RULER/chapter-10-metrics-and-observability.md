# Chapter 10: Metrics and Observability

**Part 2: ART Core | Level: Core | Estimated time: 75-90 minutes**

---

## Learning objectives

By the end of this chapter you will be able to:

1. Explain how ART records metrics (`model.log`, `history.jsonl`, W&B) and what each tool is for.
2. Name the families of metrics ART logs automatically and say what question each one answers.
3. Add your own metrics at three levels: per trajectory, per group and per step.
4. Read a reward curve without being fooled by noise, plateaus or collapse.
5. Diagnose a stalled run with a fixed checklist, and run a script that automates the first pass.
6. Build the habit of reading real rollouts, not only numbers.

Prerequisites: Chapters 6, 7 and 9.

> **Sources and verification.** The metric names, the `history.jsonl` behavior and the custom-metric APIs come from ART's *Tracking Metrics* docs page. The glossary terms come from the ART glossary page. I could **not** read ART's `metrics.py` source (the request needed an approval that wasn't answered), so I can't tell you how each metric is computed. Where the docs don't define a metric, I say what its name suggests and mark it as such. **I also could not confirm how to enable Langfuse**, and my only source for the OpenPipe logging variable is a third-party summary (Section 6). The analysis script was tested on **synthetic** logs I generated, not on real ART output, and it assumes a log layout you must check (Section 8).

---

## 1. Why a reward curve is not enough

In supervised learning, a falling loss curve is usually good news. In RL, **a rising reward curve can mean three different things**:

1. The agent is genuinely getting better.
2. The agent found a loophole in your reward ("reward hacking", Chapter 12).
3. The tasks happened to get easier, or the noise happened to go your way.

And a flat reward curve can mean the learning rate is too low, the groups carry no signal, the reward can't tell good from bad, or something is silently failing. You can't tell these apart from one line on one chart.

Observability in RL therefore has three layers, and you need all of them:

| Layer | Question | Tool |
|---|---|---|
| **Numbers** | Is it learning, and is the pipeline healthy? | Metrics: `model.log`, W&B charts, `history.jsonl` |
| **Traces** | What did the agent actually do? | Weave traces, or any rollout logging |
| **Held-out evaluation** | Is it better on tasks it didn't train on? | A validation split (Chapters 18 and 25) |

Numbers tell you *that* something changed. Traces tell you *why*. Held-out evaluation tells you whether you can believe it.

---

## 2. How ART records metrics

Per the docs, ART records metrics each time you call `model.log(...)`:

```python
await model.log(train_groups, metrics=result.metrics, step=result.step, split="train")
```

- Each call writes **one metrics row to `history.jsonl`** in the run directory.
- **If W&B logging is enabled, the same values go to W&B.** (The page says only that; it doesn't describe how the metrics are organized or displayed there.)
- Remember from Chapter 9 that `backend.train` itself **does not log**: you call `model.log` yourself, so if you skip it you get no metrics.
- The `result.metrics` you pass in is what `train` returned (loss, gradient norm and similar). The trajectory groups you pass in are what produce reward metrics.

`history.jsonl` is worth knowing about because it is a plain file you can read without any dashboard, which makes it the most reliable record when W&B isn't available (Section 8 reads it with a script).

---

## 3. The automatic metrics

When you call `model.log(train_groups, split="train")`, the docs say ART logs these families. **What the docs define is the name; for several of them the exact computation isn't given**, so the "What it tells you" column is my interpretation.

### Reward

| Metric | What it tells you |
|---|---|
| `train/reward` | The mean reward this step. The headline number |
| `train/reward_std_dev` | The spread of rewards. Near zero means rollouts look alike or the reward can't discriminate (Chapter 3's dead groups) |
| `train/exception_rate` | Share of rollouts that raised (Chapter 7). Should stay near zero |
| `val/reward` | Reward on validation scenarios. Also what `delete_checkpoints` ranks by by default (Chapter 8) |

### Loss and optimization

| Metric | What it tells you |
|---|---|
| `loss/train` | The training loss. In RL, **don't expect it to decline smoothly** the way supervised loss does |
| `loss/entropy` | By its name, the uncertainty of the model's token distribution. A steady, steep fall can mean the policy is becoming too deterministic and exploring less |
| `loss/kl_div` | By its name, a KL divergence. **The page doesn't say what it is measured against**, so don't assume. Growing sharply can mean the policy is drifting |
| `loss/grad_norm` | The gradient norm. Spikes often precede instability |
| `loss/learning_rate` | The learning rate in effect, useful to confirm your setting was applied |

### Data

| Metric | What it tells you |
|---|---|
| `data/step_num_scenarios` | Scenarios in this step |
| `data/step_num_trajectories` | Trajectories in this step |
| `data/step_num_groups_submitted` | Groups you sent for training |
| `data/step_num_groups_trainable` | Groups judged usable for training. Chapter 9 showed that `LocalBackend` skips training when there is no usable data, for example when all rewards in a group are equal, so a low value here is the clearest sign of **steps that advanced without learning**. I did not read the exact definition |

### Time and cost

| Metric | What it tells you |
|---|---|
| `time/wall_clock_sec`, `time/step_wall_s` | Elapsed time overall and for the step |
| `time/step_trainer_s` | Time in the trainer for this step |
| `costs/gpu` | GPU cost on `LocalBackend` when pricing is known |

Plus **derived** metrics when ART has the inputs: cumulative values (such as `time/cum/trainer_s`), cost rollups (`costs/train`, `costs/eval`, `costs/all`) and throughput (such as `throughput/avg_trainer_tok_per_s`).

### Naming conventions

Keys carry a **category prefix**: `train/` or `val/` for rewards and rollout metrics, then `loss/`, `data/`, `time/`, `costs/`, `throughput/`. Cumulative values insert `cum/` after the prefix (for example `data/cum/num_unique_scenarios`). Knowing the prefixes lets you filter a busy dashboard quickly.

### One more place rewards show up: the progress bar

From ART's `gather.py` source: while `gather_trajectory_groups` runs, its progress bar shows **running averages of `reward` and your custom metrics**, and records `completion_tokens` when it can. The docs page doesn't list `completion_tokens` as an automatic metric, so don't count on seeing it in W&B. In a notebook, the progress bar is your first live signal that rollouts are scoring sensibly, before any training happens.

---

## 4. Adding your own metrics

The automatic metrics tell you about training. **Your own metrics tell you about your agent.** The docs describe three levels.

### Level 1: per trajectory (the one you'll use most)

Put numeric (or bool) values in `trajectory.metrics`. ART **averages them on train steps and logs them under `train/`**:

```python
async def rollout(model: art.Model, scenario: Scenario) -> art.Trajectory:
    trajectory = art.Trajectory(
        messages_and_choices=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": scenario.prompt},
        ],
        metadata={"scenario_id": scenario.id},
    )
    completion = await model.openai_client().chat.completions.create(
        model=model.get_inference_name(),
        messages=trajectory.messages(),
    )
    trajectory.messages_and_choices.append(completion.choices[0])
    trajectory.reward = score_reward(trajectory)
    trajectory.metrics["correct"] = float(is_correct(trajectory))
    trajectory.metrics["tool_calls"] = float(count_tool_calls(trajectory))
    return trajectory
```

These appear as `train/correct` and `train/tool_calls`. Chapter 7's example added `answered`, `tool_calls` and `tool_errors` the same way.

**What makes a good custom metric:** it explains the reward. If reward goes up, which behavior changed? Good candidates are the pieces of your reward (format valid, answer correct), counts (turns, tool calls, tool errors), and failure flags (gave up, hit the turn limit, no parseable answer).

### Level 2: per group

Pass `metrics={...}` when you build the `TrajectoryGroup`. ART logs these **once per group**, for example as `train/group_difficulty`. Use this for properties of the *scenario*, such as difficulty, length or category.

### Level 3: per step

For values that aren't about any one trajectory, the docs show `model.metrics_builder()`:

```python
builder = model.metrics_builder()
with builder.measure("time/step_actor_s"):
    result = await run_rollouts()
builder.add_data(
    step_num_scenarios=result.num_scenarios,
    step_actor_tokens=result.actor_tokens,
    scenario_ids=result.scenario_ids,
)
builder.add_idle_times(step_actor_idle_s=result.actor_idle_s)
await model.log(result.train_groups, split="train", step=result.step)
```

Builder metrics are written on the **next** `model.log(...)` call. Per the docs, logging `scenario_ids` enables `data/cum/num_unique_scenarios`, and logging both `data/step_actor_tokens` and `time/step_actor_s` enables actor throughput.

### Judge and API costs (you will need this for RULER)

When part of your pipeline calls an outside model, such as an LLM judge, you pay for it, and it's easy to forget. The docs provide a decorator so these costs show up in your metrics:

```python
from art.metrics import track_api_cost

@track_api_cost(
    source="llm_judge/correctness",
    provider="openai",
    model_name="openai/gpt-4.1",
)
async def run_judge(client, messages):
    return await client.chat.completions.create(
        model="gpt-4.1",
        messages=messages,
    )

with model.metrics_builder("train").activate_context():
    await run_judge(judge_client, train_messages)

with model.metrics_builder("eval").activate_context():
    await run_judge(judge_client, eval_messages)
```

This produces keys such as `costs/train/llm_judge/correctness`, so you can separate training spend from evaluation spend. For models whose price isn't known to ART, register pricing with `builder.register_model_pricing(...)`. Keep this in mind for Part 4: a RULER judge runs for every group, and its cost can rival your GPU cost.

---

## 5. Reading reward curves

### What a healthy curve looks like

In a typical healthy run (a general description, not an ART-specific guarantee): reward trends upward over many steps, noisily, then flattens as the agent approaches what the task and reward allow. The 2048 quick start says to expect visible progress within the first 20-30 steps. A curve that jumps up and down by a lot from step to step is normal when each step has only a few groups.

### Four shapes to recognize

| Shape | What it often means | First things to check |
|---|---|---|
| **Rising then flattening** | Learning, then hitting a ceiling | Held-out performance; is the ceiling the task's or the reward's? |
| **Flat from the start** | No usable signal, or too small an update | `groups_trainable`, `reward_std_dev`, learning rate |
| **Rising then falling** | Instability or collapse | Learning rate, gradient-norm spikes, entropy and KL |
| **Rising fast while real quality doesn't** | Reward hacking | Read rollouts; check held-out results (Chapter 12) |

### Smoothing and noise

- Compare **averages over windows** (for example the first third and last third of the run), not adjacent points. The analysis script below does this.
- A single step with a high reward means nothing. A trend over 10 steps starts to mean something.
- RL results vary by random seed (Chapter 2's toy example). If a decision depends on a small difference, repeat the run.

### Reward and metrics together

Always read `train/reward` **next to your own metrics**. If reward rises while `train/tool_errors` falls and `train/correct` rises, you can explain the improvement. If reward rises but `train/correct` is flat, your reward is rewarding something other than correctness, and you should find out what.

---

## 6. The tools: W&B, Weave, Langfuse

### Weights & Biases

The quick start lists four W&B services used with serverless training: **Training** (the GPUs), **Models** (metric logging such as reward), **Weave** (recording traces of model calls) and **Artifacts** (checkpoint storage). For observability, two matter:

- **Models** shows your metric charts. Everything in Sections 3 and 4 appears here when W&B logging is enabled.
- **Weave** records traces. The 2048 notebook decorates its rollout with `@weave.op` and initializes Weave with log-probabilities stripped from what it records. A third-party summary of the docs says that decorating rollout functions this way logs inputs, outputs, token usage and latency for each call. That is how you can open an individual game or conversation later.

### Langfuse and OpenPipe logging

The ART README lists integrations with **W&B, Langfuse and OpenPipe** for debugging and monitoring. Here are the limits of what I verified:

- **Langfuse:** it is listed as an integration, but I **could not find how to enable it** in the pages I could read, and I won't invent a setup. Look at the ART docs' experiment-tracking material, or ask on Discord.
- **OpenPipe logging:** a third-party summary says it is enabled through an `OPENPIPE_API_KEY` environment variable. I could not confirm that. Also, a page I fetched from OpenPipe's own site says **"The OpenPipe platform has migrated to Weights & Biases and CoreWeave"**, so hosted OpenPipe logging may no longer be available. Don't build on it without checking.

The practical advice: **W&B (Models plus Weave) is the path the docs and notebooks actually use.** Treat the rest as optional until you've verified it works for you.

### A tool-independent fallback

Whatever dashboard you use, keep `history.jsonl` and your own rollout logs on disk. Dashboards go down, accounts change, and a plain file is still there.

---

## 7. Read real rollouts

Numbers can't tell you what the agent *did*. This habit is the single best use of ten minutes in agent RL.

### A routine

1. Pick a **step early** in training and one **late**.
2. In each, pick several groups, and within each group the **lowest-reward, median and highest-reward** trajectories. Comparing the best and worst for the *same scenario* shows you what the reward is actually separating.
3. For each, ask:
   - Did it follow the output format?
   - Did it use the tools sensibly, or loop, or skip them?
   - Did it give up early, or run into the turn limit?
   - Did the highest-reward one deserve its reward? Did the lowest-reward one deserve its?
   - Is anything in the highest-reward trajectories you wouldn't want (a shortcut, a trick, a style tic)?
4. Write down what you find. If the best trajectories do something undesirable, you have found a reward problem before it became a model problem.

### A helper

This function picks those three trajectories from each group, skipping groups with no reward spread (nothing to compare). I ran it on stub groups; it assumes a `TrajectoryGroup` exposes its trajectories as `.trajectories`, which I did **not** verify against ART's source, so check the attribute name on your version.

```python
def pick_for_review(groups):
    """For each group, return (lowest, median, highest)-reward trajectories, skipping groups with no spread."""
    picks = []
    for g in groups:
        trajs = sorted((t for t in g.trajectories if t.reward is not None), key=lambda t: t.reward)
        if len(trajs) < 3 or trajs[0].reward == trajs[-1].reward:
            continue                      # nothing to compare in this group
        picks.append((trajs[0], trajs[len(trajs) // 2], trajs[-1]))
    return picks
```

On three stub groups (one with spread, one all-equal, one too small), it reviewed 1 of 3 and returned rewards `0.0, 0.5, 1.0`.

### Validation: the third layer

The docs list a `val/reward` metric and use validation scenarios in their glossary ("the scenarios that the agent is evaluated on", which "determine whether the agent has improved"). The glossary also notes that adding training scenarios where the agent underperforms helps correct its behavior. I read `val/reward` listed in the docs, but I did not see a code example for logging validation groups. By symmetry with `split="train"` it is natural to expect `split="val"`, but **confirm that in the docs before relying on it.** Chapters 18 and 25 build evaluation properly.

> **A terminology trap.** The ART glossary defines **batch size** as "the number of training scenarios that are run in a single training step", meaning scenarios (groups) per step, not the usual machine-learning meaning of examples per gradient update. Chapter 9's "scenarios per step" is the same thing.

---

## 8. Automating the first pass: an analysis script

When a run looks wrong, you ask the same questions every time. This script asks them for you, reading a JSON-lines metrics log and flagging common problems.

**Three honest caveats before you use it.**

1. **It assumes a log layout.** It expects each line to be a JSON object with flat keys such as `"train/reward"`. The docs say rows are written to `history.jsonl` but don't show the layout, so open your file and adjust `METRIC_KEYS` if it differs.
2. **The thresholds are rules of thumb** (for example "fewer than half the groups trainable", "entropy fell by more than half"). They aren't ART's rules. Tune them to your task.
3. **I tested it only on synthetic logs** that I generated, which prove the logic works, not that it matches real ART output.

```python
"""Read an ART-style metrics log (JSON lines, one row per step) and flag common problems.

ASSUMED FORMAT: each line is a JSON object whose keys are flat metric names such as
"train/reward" and "data/step_num_groups_trainable", plus an optional "step".
Check your own history.jsonl and adjust METRIC_KEYS if its layout differs.
Thresholds are rules of thumb, not ART rules: tune them.
"""
import json
import statistics as st
import sys

METRIC_KEYS = {
    "reward": "train/reward",
    "reward_std": "train/reward_std_dev",
    "exceptions": "train/exception_rate",
    "submitted": "data/step_num_groups_submitted",
    "trainable": "data/step_num_groups_trainable",
    "entropy": "loss/entropy",
    "kl": "loss/kl_div",
    "grad_norm": "loss/grad_norm",
    "wall": "time/step_wall_s",
    "trainer": "time/step_trainer_s",
}


def load(path_or_lines):
    lines = open(path_or_lines).read().splitlines() if isinstance(path_or_lines, str) else path_or_lines
    return [json.loads(l) for l in lines if l.strip()]


def series(rows, key):
    return [r[METRIC_KEYS[key]] for r in rows if METRIC_KEYS[key] in r and r[METRIC_KEYS[key]] is not None]


def thirds(xs):
    n = max(1, len(xs) // 3)
    return xs[:n], xs[-n:]


def moving_avg(xs, w=5):
    return [st.mean(xs[max(0, i - w + 1): i + 1]) for i in range(len(xs))]


def analyze(rows):
    findings, facts = [], {}
    reward = series(rows, "reward")
    if len(reward) >= 6:
        first, last = thirds(reward)
        facts["reward first third -> last third"] = f"{st.mean(first):.3f} -> {st.mean(last):.3f}"
        delta = st.mean(last) - st.mean(first)
        if delta < -0.02:
            findings.append("reward is lower in the last third than in the first third: training is making things worse")
        elif delta < 0.02:
            findings.append("reward is flat: no clear improvement between the first and last third")
        smooth = moving_avg(reward)
        if max(smooth) - smooth[-1] > 0.25 * max(abs(max(smooth)), 1e-9):
            findings.append("reward peaked earlier and has since dropped by more than 25% of the peak: possible collapse or too-high learning rate")
    sub, tra = series(rows, "submitted"), series(rows, "trainable")
    if sub and tra and len(sub) == len(tra):
        ratios = [t / s for t, s in zip(tra, sub) if s]
        zero_steps = sum(1 for t in tra if t == 0)
        facts["mean trainable share of groups"] = f"{st.mean(ratios):.2f}"
        facts["steps with zero trainable groups"] = f"{zero_steps} of {len(tra)}"
        if st.mean(ratios) < 0.5:
            findings.append("fewer than half the submitted groups are trainable: tasks too easy/hard or reward not discriminating (steps may advance without learning)")
        if zero_steps:
            findings.append(f"{zero_steps} step(s) had no trainable groups: those steps learned nothing")
    rs = series(rows, "reward_std")
    if rs:
        facts["median reward std dev"] = f"{st.median(rs):.3f}"
        if st.median(rs) < 0.05:
            findings.append("reward std dev is near zero: rollouts in a group look alike or the reward cannot tell them apart")
    ex = series(rows, "exceptions")
    if ex:
        facts["mean exception rate"] = f"{st.mean(ex):.3f}"
        if st.mean(ex) > 0.05:
            findings.append("exception rate above 5%: check infrastructure and tools before trusting rewards")
    ent = series(rows, "entropy")
    if len(ent) >= 6:
        f, l = thirds(ent)
        facts["entropy first -> last third"] = f"{st.mean(f):.3f} -> {st.mean(l):.3f}"
        if st.mean(l) < 0.5 * st.mean(f):
            findings.append("entropy fell by more than half: the policy may be becoming too deterministic (less exploration)")
    kl = series(rows, "kl")
    if len(kl) >= 6:
        f, l = thirds(kl)
        facts["kl first -> last third"] = f"{st.mean(f):.4f} -> {st.mean(l):.4f}"
        if st.mean(f) > 0 and st.mean(l) > 5 * st.mean(f):
            findings.append("KL grew more than 5x: the policy is drifting from its reference; watch for odd behavior")
    gn = series(rows, "grad_norm")
    if len(gn) >= 6 and st.median(gn) > 0 and max(gn) > 5 * st.median(gn):
        findings.append(f"gradient-norm spike: max {max(gn):.2f} vs median {st.median(gn):.2f}: consider a lower learning rate")
    wall, trn = series(rows, "wall"), series(rows, "trainer")
    if wall and trn and len(wall) == len(trn):
        facts["share of step time in the trainer"] = f"{st.mean([t / w for t, w in zip(trn, wall) if w]):.2f}"
    return facts, findings


def report(name, rows):
    facts, findings = analyze(rows)
    print(f"== {name} ({len(rows)} steps)")
    for k, v in facts.items():
        print(f"  {k}: {v}")
    print("  findings:" if findings else "  findings: none")
    for f in findings:
        print(f"   - {f}")
    print()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        report(sys.argv[1], load(sys.argv[1]))
```

Run it with `python analyze_history.py path/to/history.jsonl`.

### What it reports, on three synthetic runs

I generated three 40-step logs: a healthy run, a stalled run (80% of steps have no usable groups) and a run that collapses after step 25 (reward falls, entropy drops, KL jumps, two gradient spikes). These are **invented** numbers, shown only to illustrate how the findings read.

**Healthy:**

```
== healthy.jsonl (40 steps)
  reward first third -> last third: 0.380 -> 0.677
  mean trainable share of groups: 0.96
  steps with zero trainable groups: 0 of 40
  median reward std dev: 0.212
  mean exception rate: 0.000
  entropy first -> last third: 1.132 -> 0.869
  kl first -> last third: 0.0026 -> 0.0053
  share of step time in the trainer: 0.34
  findings: none
```

**Stalled:**

```
== stalled.jsonl (40 steps)
  reward first third -> last third: 0.050 -> 0.050
  mean trainable share of groups: 0.04
  steps with zero trainable groups: 28 of 40
  median reward std dev: 0.000
  ...
  findings:
   - reward is flat: no clear improvement between the first and last third
   - fewer than half the submitted groups are trainable: tasks too easy/hard or reward not discriminating (steps may advance without learning)
   - 28 step(s) had no trainable groups: those steps learned nothing
   - reward std dev is near zero: rollouts in a group look alike or the reward cannot tell them apart
```

**Collapsed:**

```
== collapsed.jsonl (40 steps)
  reward first third -> last third: 0.372 -> 0.338
  entropy first -> last third: 1.141 -> 0.348
  kl first -> last third: 0.0026 -> 0.0636
  ...
  findings:
   - reward is lower in the last third than in the first third: training is making things worse
   - reward peaked earlier and has since dropped by more than 25% of the peak: possible collapse or too-high learning rate
   - entropy fell by more than half: the policy may be becoming too deterministic (less exploration)
   - KL grew more than 5x: the policy is drifting from its reference; watch for odd behavior
   - gradient-norm spike: max 9.00 vs median 0.79: consider a lower learning rate
```

Notice the stalled run: its step counter advances all 40 steps, its exception rate is only 1%, and nothing errors. Without the trainable-groups metric it would look like a slow run, not a dead one. (My first version of the script labeled the collapsed run "reward is flat" even though reward had fallen; testing on synthetic data is how I caught that. Test your own checks the same way.)

> **The share of time in the trainer** (0.34 for the healthy run) is computed from `time/step_trainer_s` over `time/step_wall_s`. The docs don't define those two metrics precisely, so read it as a rough guide to whether your time goes to training or to rollouts. If it's small, speeding up the trainer won't help; speed up rollouts (concurrency, tools, shorter outputs).

---

## 9. Debugging a stalled run: a checklist

Work through these **in order**. Each step is cheap, and most problems are found in the first three.

1. **Are rollouts failing?** Check `train/exception_rate`. If it's above a few percent, fix infrastructure first (Chapter 7, Section 5). Rewards from broken runs are meaningless.
2. **Are groups usable?** Check `data/step_num_groups_trainable` against `..._submitted` and `train/reward_std_dev`. If most groups are dead, the reward isn't separating attempts. Measure the untrained model's success rate; consider easier tasks, partial-credit rewards or an SFT warm-up (Chapter 22).
3. **Read rollouts** (Section 7). Does the best one deserve its reward? Does the worst one deserve its? A reward bug shows up here faster than anywhere.
4. **Unit-test the reward.** Run your reward function on hand-made trajectories whose scores you know (Chapter 7's offline test). A reward that returns the same value for everything produces exactly the symptoms in step 2.
5. **Check the trajectories are trainable.** Chapter 9: if training stops for lack of log-probabilities, assistant turns were probably appended as plain dicts instead of `Choice` objects.
6. **Then touch the learning rate**, one change at a time. Look at gradient norm: spikes suggest too high, a flat zero suggests dead groups (step 2) rather than too low.
7. **Check entropy and KL** for collapse or drift (Section 5). If they move sharply, lower the learning rate or consider a KL penalty (Chapter 9).
8. **Check the data.** Are the scenarios representative and varied? Is the group size reasonable for the task's success rate (Chapter 9)?
9. **Check held-out performance.** Even a healthy-looking run is only done when held-out scenarios improve too.

The order reflects cost and likelihood. People often start at step 6 (fiddling with the learning rate) when the problem is step 2 or 4.

---

## 10. Common mistakes

| Mistake | Better |
|---|---|
| Watching only `train/reward` | Read it with your own metrics and held-out results |
| Treating the step counter as progress | Watch `groups_trainable` (Chapter 9) |
| Never opening a single trajectory | Read lowest, median and highest rollouts per group |
| Adding metrics that don't explain the reward | Add the components of your reward and your failure flags |
| Forgetting to call `model.log(...)` | No call, no metrics |
| Reading one noisy step as a trend | Compare window averages |
| Ignoring judge and API costs | Use `track_api_cost` and watch `costs/...` |
| Relying on an unverified integration (Langfuse, OpenPipe logging) | Check it works first; keep `history.jsonl` and your own logs |
| Trusting a rising reward alone | Check for reward hacking and held-out gains |
| Trusting a debugging script's thresholds as law | Tune them; they're rules of thumb |

---

## 11. Exercises

**Exercise 1: Match metric to question.**
For each question, name the metric: (a) Are my rollouts crashing? (b) Did this step have usable groups? (c) Are rewards varying within groups? (d) Is the policy drifting from its reference? (e) How much did my LLM judge cost this step?

<details>
<summary>Answer</summary>
(a) `train/exception_rate`. (b) `data/step_num_groups_trainable` against `..._submitted`. (c) `train/reward_std_dev`. (d) `loss/kl_div` (noting the docs don't say what it's measured against). (e) A key like `costs/train/llm_judge/...`, produced via `track_api_cost`.
</details>

**Exercise 2: Design three custom metrics.**
For your project from Chapter 1, define three `trajectory.metrics` entries that would explain *why* the reward moved. For each, say what a bad and a good trend would mean.

**Exercise 3: Run the script.**
Run `analyze_history.py` on the three synthetic logs (regenerate them yourself, or write your own). Then edit one log by hand so that exactly one new finding appears, and confirm.

**Exercise 4: Break the script.**
Find a case where the script gives a misleading answer. For instance, what happens with a task whose reward is always between 0 and 1 but where improvement is tiny? What if a log has only five steps? Fix one of them.

<details>
<summary>Hint</summary>
Five steps: the script skips the reward check because it needs at least six values. A tiny but real improvement under 0.02 will be reported as flat. Either might be wrong for your task, which is why the thresholds need tuning.
</details>

**Exercise 5: Compare two rollouts.**
Take two trajectories from the same group, one high-reward and one low-reward (from Chapter 7's offline test, or your own agent). Write a short paragraph on what the reward is actually separating. Would you want the model to learn that difference?

**Exercise 6: Judge-cost estimate.**
Your RULER-style judge is called once per group, each call reads about 6,000 tokens, and you run 16 groups per step for 50 steps. How many judge tokens is that? If a model costs a given price per million input tokens, what is the judge bill? (Use any price; the point is the arithmetic.)

<details>
<summary>Answer</summary>
16 × 50 = 800 calls; 800 × 6,000 = 4.8 million input tokens. At, say, $2 per million tokens that is $9.60. The price is a made-up example; use your judge's real one.
</details>

**Exercise 7: Write your debugging runbook.**
Rewrite the Section 9 checklist for your project: for each step, write the exact metric or command you'll check and the threshold at which you'd act.

---

## 12. Chapter recap

- RL needs **three layers** of observability: metrics (is it learning?), traces (what did it do?) and held-out evaluation (can I believe it?).
- **`model.log(...)`** writes a row to **`history.jsonl`** and, if enabled, to W&B. `train` doesn't log; you do.
- Automatic metrics fall into **reward, loss, data, time and cost** families with prefixes such as `train/`, `loss/`, `data/`, `time/`, `costs/`. The docs name them but don't define every one.
- Add **your own metrics** per trajectory (`trajectory.metrics`), per group (`TrajectoryGroup(metrics=...)`) and per step (`model.metrics_builder()`), and track **judge and API costs** with `track_api_cost`.
- **`data/step_num_groups_trainable`** and **`train/reward_std_dev`** reveal dead steps that a reward curve and step counter hide.
- Learn four curve shapes: rising then flattening, flat, rising then falling, and rising without real quality gains.
- **Read lowest, median and highest-reward rollouts** for the same scenario.
- W&B (Models plus Weave) is the verified path; **Langfuse and OpenPipe logging were not verified here**.
- Debug in order: exceptions, usable groups, real rollouts, reward unit tests, trainability, then learning rate, entropy and KL, data, held-out results.

## Key terms

| Term | Meaning |
|---|---|
| `history.jsonl` | The file in the run directory where each `model.log` call writes a metrics row |
| `model.log` | The call that records trajectories and metrics for a step |
| `trajectory.metrics` | Per-trajectory diagnostics, averaged and logged under `train/` |
| `metrics_builder` | Helper for step-level metrics, timings and cost tracking |
| `track_api_cost` | Decorator that records spend on outside model calls (such as a judge) |
| Trainable group | A group usable for a gradient update (see Chapter 9) |
| Entropy | By its name, the uncertainty of the model's token choices |
| KL divergence | A measure of how far the policy has moved from a reference |
| Gradient norm | The size of the update direction; spikes can signal instability |
| Weave | W&B's tracing tool; records the inputs and outputs of decorated calls |
| Reward hacking | The agent scoring well in ways you didn't intend |
| Validation scenarios | Scenarios used only to evaluate, not train |

## Further reading

- Tracking metrics: https://art.openpipe.ai/features/tracking-metrics
- ART glossary: https://art.openpipe.ai/resources/glossary/
- Quick start (lists the four W&B services): https://art.openpipe.ai/getting-started/quick-start
- ART source, for how metrics are computed (I couldn't read it): `src/art/metrics.py` at https://github.com/OpenPipe/ART
- W&B Weave documentation, for tracing details

---

**Next:** [Chapter 11: Why Reward Is the Hard Part](chapter-11-why-reward-is-the-hard-part.md) opens Part 3. It compares verifiable rewards (RLVR), hand-coded rewards and LLM-judged rewards, and shows why the reward, not the optimizer, is usually where agent RL succeeds or fails.
