# Chapter 27: Capstone Project

**Part 6: Advanced and Production | Level: Advanced | Estimated time: 1-3 days, most of it waiting for runs**

---

## Learning objectives

By the end of this chapter you will have:

1. Chosen a task of your own that is suited to RL, and written down why.
2. Built a leak-free train / validation / test split and measured two baselines before training.
3. Written a rollout and a reward (verifiable, RULER, or both), and checked that the reward agrees with what you actually care about *before* spending GPU time.
4. Trained an agent, evaluated it on held-out tasks with a confidence interval, and made a ship / don't-ship decision from stated gates.
5. Written a short report that says what you would trust and what you would not.

Prerequisites: all of Chapters 1-26 in some form. In practice you will lean most on 6-9 (training), 11-13 (rewards), 14-18 (RULER), 24-25 (cost and evaluation).

---

## 0. How this chapter was built, and what it is not

This chapter is a **project guide**, not a tutorial with a known answer. Your result depends on your task, so nothing here can tell you what your numbers will be.

What I did:

- Wrote a small harness (splits, paired bootstrap, tie detection, sample-size table, decision gates) and **ran it**. Its output is in Section 9. It uses only the Python standard library.
- Wrote a project template (`capstone_template.py`, Appendix B) and **checked every ART call in it against the source** of ART `main` (commit `c7dda22`, 12 October 2026) and the `v0.5.19` tag: the function exists and every keyword argument it passes is accepted. The checker is in Appendix C. That is a check of names and keywords. It is **not** a test that the template runs.

What I did **not** do:

- I did not run the template, train anything, or call an LLM. PyPI was unreachable from my environment and there is no GPU. Expect to fix small things the first time you run it.
- The "healthy" and "reward hacking" runs in Section 9 are **constructed by a simulation I wrote**. They show how the gates behave. They are not ART results, and the thresholds in the gates (0.05 gain, 0.5 transfer, and so on) are defaults I chose, not ART recommendations.
- I did not verify behavior of `get_inference_name(step=...)` or of `delete_checkpoints` on your backend beyond reading their source. Chapter 8 told you to test checkpoint behavior on a throwaway run; do that.

---

## 1. What you are building

A complete, defensible experiment:

```
  pick task ──► split data ──► baselines ──► reward + rollout ──► reward check
                                                                       │
     report ◄── ship decision ◄── test (once) ◄── train + val ◄── smoke test
```

The deliverables, in the order you will produce them:

| # | Deliverable | One-line test that it is done |
|---|---|---|
| 1 | `TASK.md`: the task, the user, what "good" means, why RL | A stranger could say what a perfect answer looks like |
| 2 | Splits (`train`, `val`, `test`) plus a leak check | `assert_no_leak` passes |
| 3 | Baseline table: base model, strong prompted model, your best prompt | Numbers with confidence intervals on `val` |
| 4 | Rollout + reward code | Runs 20 rollouts end to end with sensible rewards |
| 5 | Reward-validity check | Reward vs your ground truth on at least 50 baseline rollouts |
| 6 | Training run(s) | Curves for train reward and held-out `val` truth |
| 7 | One test-set evaluation | A file written once |
| 8 | `REPORT.md` | Section 8 template, filled in |

### 1.1 How you will be graded (by you)

| Area | Points | What earns them |
|---|---|---|
| Task choice and framing | 10 | Section 2 checklist answered honestly, including why not just prompt |
| Data and splits | 15 | No leakage, test untouched until the end, sizes justified |
| Baselines | 15 | A real prompted baseline you tried to make good, not a strawman |
| Reward | 20 | Validated against truth; known ways to game it listed and tested |
| Training and diagnosis | 10 | You looked at trajectories, not just curves |
| Evaluation | 20 | Paired comparison with CI, slices, cost, one test run |
| Report | 10 | Says what failed and what you would not claim |
| **Total** | **100** | 80+ is a project you could defend to a colleague |

A result of "no improvement" can still score 90 if the evidence is sound. A big improvement on a leaky test set scores low.

---

## 2. Phase 0: choose the task

### 2.1 The checklist

Answer all of these in `TASK.md`. If you cannot, pick another task.

| Question | Good sign | Bad sign |
|---|---|---|
| Is it multi-step or tool-using? | An agent loop where mistakes compound | A one-shot classification (supervised fine-tuning is simpler) |
| Can you get 100+ distinct tasks? | Yes, from logs, a dataset, or a generator (Chapter 21) | Fewer than ~50 |
| Can you say, per task, what is correct, or at least rank two answers? | A checker, labels, or a judge you can audit | "I'll know it when I see it" |
| Does a strong prompted model already get ~100%? | No | Yes: nothing to gain |
| Does the base model get ~0%? | No: some attempts succeed | Yes: no reward signal (Chapter 9) |
| Are rollouts cheap? | Seconds, cents | Minutes, dollars, or side effects on real systems |
| Is the environment safe to run thousands of times? | Sandboxed or read-only | Sends emails, spends money |
| Would a better prompt or a better tool fix it? | You tried, and it did not | You have not tried |

The last row matters most. RL is the expensive option. The honest order is: better prompt, better tools or context, then training.

### 2.2 Starter ideas, if you are stuck

| Task | Reward style | Why it works as a capstone |
|---|---|---|
| Question answering over a document set with search tools | Verifiable if you have gold answers | Chapter 19 is the model to follow |
| Tool use against a small API with checkable end state | Verifiable (compare final state) | Cheapest to validate |
| Structured extraction from messy text | Verifiable (field match) | Easy partial credit, easy to game, a good reward-design lesson |
| Writing task with a style or policy (summaries, replies) | RULER | Shows RULER's strengths and its biases (length, tone) |
| A game or puzzle with scripted opponents | Verifiable | Chapters 6 and 12 patterns |

Prefer a task where you can write the verifiable version of the check even if you plan to use RULER for training: that check becomes your **held-out yardstick** (Section 6).

### 2.3 Write the one-paragraph claim

> "On `<task>`, a `<base model>` agent trained with `<reward>` will score at least `<X>` higher than the same model with my best prompt, on `<N>` held-out tasks, without getting worse on `<slice>`."

Every later section tests this sentence. Write it before you see any result.

---

## 3. Phase 1: data and splits

### 3.1 Three splits, three jobs

| Split | Used for | Rule |
|---|---|---|
| `train` | Rollouts the trainer learns from | Anything goes |
| `val` | Choosing the checkpoint, prompt, and hyperparameters | Look at it as often as you like; it is allowed to become slightly optimistic |
| `test` | The final claim | **Touch it once.** If you look twice, it is a second val set |

### 3.2 Split by the thing that must not be shared

The classic leak: the same inbox, customer, document, repo or conversation appears in train and in test. The agent learns the *data*, not the skill. Split by that unit (`group` in the template), with a stable hash so adding data later does not shuffle old items. The harness does this and has a checker (`assert_no_leak`). In the lab, a naive "first 70% / next 15%" split on 80 inboxes of 5 questions each is caught at once:

```
naive slice split caught: group 56 is in both train and val
```

### 3.3 How big does `val` need to be?

A small held-out set cannot show a small gain. The table (Section 9, part 2) is for a baseline near 50% success, 80% power, 5% significance, an unpaired normal approximation. A paired comparison on the same tasks, which is what the harness does, can see somewhat smaller gains, so treat these as conservative:

| Held-out tasks | Smallest gain you can reliably see |
|---|---|
| 50 | about 28 points |
| 100 | about 20 points |
| 200 | about 14 points |
| 400 | about 10 points |
| 800 | about 7 points |

If your claim is "+5 points" you need hundreds of held-out tasks, or several samples per task and a paired test. If you only have 50 tasks, claim only big effects, and say so.

Repeated samples per task (`EVAL_SAMPLES` in the template) reduce sampling noise within a task but **do not** add new tasks. The number of *distinct tasks* limits how much you can generalize.

---

## 4. Phase 2: baselines

You need at least three numbers on `val`, each with a confidence interval.

| Baseline | Why |
|---|---|
| **Base model, simple prompt** | What training starts from |
| **Base model, your best prompt** (an hour of honest effort) | The real alternative to training |
| **A strong model, your best prompt** (the one you would use if cost were no object) | A ceiling and a cost comparison |

Run the template's `evaluate` with `REWARD_MODE` irrelevant: evaluation uses your `score_truth` only. For the strong model, create a non-trainable model (the ART docs show `art.Model(name=..., project=..., inference_api_key=..., inference_base_url=...)`, with `inference_model_name` if the provider's name differs) and pass it to the same rollout.

### 4.1 Decide from the baseline whether to continue

The harness encodes three checks you can do before any training:

- **Saturated** (baseline above ~0.9): no room to improve. Pick a harder task or slice.
- **Hopeless** (baseline under ~0.02): no success to learn from. Simplify the task, add partial credit, or warm up with SFT (Chapter 22).
- **No learning signal:** run your *train* tasks `GROUP_SIZE` times each and compute the share of tasks where all attempts tie. In ART, a group whose rewards all tie contributes nothing (Chapter 26: advantage exactly zero, tolerance `1e-12`, skipped). If most of your groups tie, most of your compute is wasted. The harness gate fails at 70% tied; that number is my rule of thumb, not ART's.

---

## 5. Phase 3: rollout and reward

### 5.1 The rollout

Reuse Chapter 7's structure: build an `art.Trajectory` with the messages, call the model through `model.openai_client()`, append the **choice** (not a copy of its text) to `messages_and_choices`, run your tools, set `reward`, and let infrastructure errors raise (so `gather_trajectory_groups` counts them as exceptions rather than as bad answers).

Two facts from the source (Chapter 26) that matter here:

- `Trajectory.reward` **defaults to `0.0`**. If one code path forgets to set it, you get silent zeros, and if every attempt in a group does that the group ties and is skipped.
- In the template, the real score goes in `traj.metrics["truth"]` as well as `reward`. RULER overwrites `reward` but keeps `metrics` (it copies them and also stores your original reward as `metrics["independent_reward"]`), so `truth` survives. Check this on your install before relying on it.

### 5.2 Choosing the reward

| If... | Use |
|---|---|
| You can check the end state or answer exactly | A verifiable reward (Chapters 12-13) with only the partial credit you can justify |
| Quality is a judgment (style, helpfulness, policy) | RULER (Chapters 14-17) |
| You have both | Train on one, **evaluate on the other**. That is the strongest evidence |

With RULER, remember three source-level facts: a custom rubric **replaces** the default, so it must stand alone; rollouts using `additional_histories` raise an error that `swallow_exceptions` does not cover; and if every trajectory in a group is identical the judge is called once and the score is copied to all of them.

### 5.3 Validate the reward before training

This is the single most valuable hour of the project. Take 50-100 baseline rollouts and compare your training reward to ground truth you trust (labels, an exact checker, or careful human ratings).

- **Verifiable reward:** does a high reward mean a good answer? Read the 10 highest-scoring and 10 lowest-scoring trajectories by hand.
- **RULER reward:** run `ruler_score_group` on groups of baseline rollouts, then compute the **rank correlation** (Spearman) between the judge's scores and your truth. The harness has `spearman`. Below about 0.5 on a labelled sample, the judge is not measuring what you want, and training will optimize something else.
- **List three ways to get high reward without doing the task** (answer length, a keyword, a format loophole, copying the question). Write a rollout that does each one on purpose and check what reward it gets. If any scores well, fix the reward first.

> **Passing this check is necessary, not sufficient.** In the simulated hacking run (Section 9) the judge agrees with truth before training (Spearman 0.97) and still fails afterwards, because the *policy* moves to where the judge is weakest. The check tells you the starting point is sound; the held-out truth curve tells you whether training stayed sound.

---

## 6. Phase 4: train

### 6.1 Smoke test first

Before a real run: 2 steps, 2 tasks, group size 4. You are checking plumbing, not learning. Confirm that: rewards are not all identical, `exception_rate` is 0 or small (Chapter 10), trajectories in the logs look right, and a checkpoint appears. Then read three full trajectories.

### 6.2 Settings

Start from the closest example's settings (the 2048 notebook used one group of 18 attempts per step and a learning rate of 1e-5, Chapter 6). The template's defaults are **my starting guesses, not ART recommendations**:

| Setting | Template default | Think about |
|---|---|---|
| `GROUP_SIZE` | 8 | Larger groups give a better baseline for the advantage and cost proportionally more (Chapters 9 and 17) |
| `SCENARIOS_PER_STEP` | 8 | More distinct tasks per step give a less noisy gradient |
| `LEARNING_RATE` | 5e-6 | The `LocalBackend` and `ServerlessBackend` default; Chapter 9 |
| `STEPS` | 30 | Stop on `val`, not on a number |
| `EVAL_EVERY` | 5 | Evaluation is not free (below) |

### 6.3 Budget it before you start

With the template's defaults and a 150-task `val` set:

| Item | Rollouts |
|---|---|
| Training: 30 steps x 8 tasks x 8 attempts | 1,920 |
| Validation: baseline + 6 evals (every 5 steps) x 150 tasks x 4 samples | 4,200 |
| Test, once: 150 tasks x 4 samples | 600 |
| **Total** | **6,720** |

Evaluation is **71%** of all rollouts in this plan. That is normal for a careful project and surprising the first time. If cost matters, reduce `EVAL_SAMPLES` or evaluate on a fixed 50-task subset between checkpoints and run the full `val` only at the end. With RULER add one judge call per training group: 30 x 8 = 240 calls, each seeing 8 trajectories. Chapter 24 covers cost control; the judge's cost shows up under `judge/ruler` in the metrics when its price is known.

### 6.4 What to watch while it runs

| Signal | Healthy | Worry |
|---|---|---|
| `train/reward` | Rises, noisily | Flat from step 0 (no signal) or jumps to the ceiling (reward is easy to game) |
| `train/reward_std_dev` | Stays above zero | Collapses toward 0: groups tie, learning stops |
| `train/exception_rate` | Near 0 | Rising: rollout or infrastructure bug |
| **`val/reward` (your truth)** | Rises, with lag | **Train reward up, val flat or down** |
| Trajectory length | Roughly stable | Steadily growing: a length-exploiting reward |
| Judge cost | Predictable | Growing with trajectory length |

The one that decides the project is the divergence between the train reward and held-out truth.

### 6.5 Read trajectories

Every five steps, read five high-reward and five low-reward trajectories of the current checkpoint. Curves tell you *that* something happened. Only reading tells you *what*. If the agent has found a trick, you will see it here before you see it in a metric.

---

## 7. Phase 5: evaluate and decide

### 7.1 The protocol

1. Fix the checkpoint choice using `val` only.
2. Evaluate that checkpoint on `test` once, with the same sampling settings as the baselines.
3. Compare **paired**: for each test task, take the trained score minus the baseline score and bootstrap the mean of those differences (`paired_bootstrap`). Report the mean difference and its 95% interval, not just two averages.
4. Break results down by slice (a task type, a difficulty band). A gain on average with a collapse on one slice is a regression.
5. Report cost per task for the baseline, the strong model and the trained model (Chapter 24).

The harness's bootstrap was tested on 1,000 trials where nothing had changed. It declared a "real difference" in 5.1% of them, close to the nominal 5%.

### 7.2 The gates

Write the ship criteria *before* you see test results. The harness has a function `run_gates`; adapt the thresholds to your task.

| Gate | Fails when |
|---|---|
| Not saturated | Baseline val above 0.9 |
| Not hopeless | Baseline val at or below 0.02 |
| Learning signal | 70% or more of train tasks tie |
| Judge agrees with truth (pre-training) | Spearman below 0.5 on baseline rollouts |
| Reward gain transfers | Held-out truth gain is under half the training reward gain |
| Real gain | CI lower bound at or below 0, or mean gain below 0.05 |
| No slice regression | Any slice drops more than 0.05 |

The "transfer" gate assumes the training reward and truth are on comparable 0-1 scales. It is a heuristic for catching reward hacking, not a statistical test.

### 7.3 Interpreting the outcomes

| Outcome | Say |
|---|---|
| Gain, CI above 0, no slice regression | "Improved on this task distribution, by X (CI)." Not "the model is better" |
| Train reward up, truth flat | Reward hacking or a reward that is a poor proxy. Do not ship; fix the reward, rerun |
| Truth up on val, flat on test | You overfit the checkpoint choice to val. Report the test number |
| No change anywhere | Valid result. Check signal (ties), group size, steps, and whether the base model could do the task |
| Gain but worse on one slice | Ship only if that slice does not matter, and say so |

---

## 8. Phase 6: the report

Keep it to two pages. Use this skeleton.

```markdown
# <Task>: training a <base model> agent with <reward>

## Claim (written before results)
<the sentence from Section 2.3>

## Setup
- Task, tools, and what a perfect answer is
- Data: sizes of train/val/test, how split, leak check passed (y/n)
- Reward: what it is, how it was validated (n rollouts, Spearman or manual review), known loopholes tested
- Training: backend, base model, group size, scenarios per step, learning rate, steps, total rollouts, cost

## Results (test set, one run)
| System | Mean truth | 95% CI | Cost per task |
|---|---|---|---|
| Base model, simple prompt | | | |
| Base model, best prompt | | | |
| Strong model, best prompt | | | |
| Trained checkpoint (step N, chosen on val) | | | |
Paired difference trained vs best prompt: +X.XX [lo, hi]
Slices: ...

## What I looked at that was not a number
<3 trajectories: one good, one bad, one surprising>

## What I would not claim
<distribution shift, small n, single seed, judge dependence, ...>

## What I would do next
```

### 8.1 Honest limits to include, unless you have tested them

- **One seed.** Training is noisy. A single run can be lucky. If the budget allows, repeat and report the spread.
- **One distribution.** Held-out tasks come from the same source as training tasks. That is not "any user".
- **One judge.** If you trained with RULER, an evaluation using the same judge is circular. Use a different judge or exact checks.
- **Version.** State the ART version you ran (Chapter 26: behavior differs between the latest release tag and `main`).

---

## 9. The lab: the harness

The full script is in Appendix A. Run it with `python3 -I ch27_capstone_harness.py`. It needs nothing but Python 3.

| Part | What it shows |
|---|---|
| 1 | The leak-free split, and a naive split being caught |
| 2 | How many held-out tasks you need for a given gain |
| 3 | A self-test: when nothing changed, how often does the CI wrongly exclude 0? |
| 4 | Two **constructed** runs through the gates: one healthy, one where the policy learns to please the judge |

### Output

```
== 1. leak-free split ==
   sizes: {'train': 275, 'val': 65, 'test': 60}  no inbox appears in two splits: OK
   naive slice split caught: group 56 is in both train and val

== 2. how big a gain can N held-out tasks show? (baseline 50%, 80% power) ==
   n=  50  smallest reliable gain = 0.280
   n= 100  smallest reliable gain = 0.198
   n= 200  smallest reliable gain = 0.140
   n= 400  smallest reliable gain = 0.099
   n= 800  smallest reliable gain = 0.070

== 3. self-test: paired_bootstrap when nothing changed ==
   CI excluded 0 in 51/1000 no-effect trials (5.1%; nominal 5%)

== 4. a constructed run: healthy vs reward-hacking ==
   HEALTHY: train proxy reward 0.314 -> 0.545   held-out truth 0.387 -> 0.748
      [PASS] task not saturated (baseline val < 0.9)          baseline=0.387
      [PASS] task not hopeless (baseline val > 0.02)          baseline=0.387
      [PASS] learning signal (<70% of train tasks tie)        tied=38%
      [PASS] judge agrees with truth before training (Spearman >= 0.5) rho=0.97
      [PASS] reward gain transfers (truth gain >= 0.5 x reward gain) truth +0.362 / reward +0.231 = 1.57
      [PASS] real gain (CI low > 0 and diff >= 0.05)          diff=+0.362 CI[+0.313,+0.410]
      [PASS] no slice drops > 0.05                            worst slice 2: +0.330
   HACKING: train proxy reward 0.314 -> 0.643   held-out truth 0.387 -> 0.403
      [PASS] task not saturated (baseline val < 0.9)          baseline=0.387
      [PASS] task not hopeless (baseline val > 0.02)          baseline=0.387
      [PASS] learning signal (<70% of train tasks tie)        tied=38%
      [PASS] judge agrees with truth before training (Spearman >= 0.5) rho=0.97
      [FAIL] reward gain transfers (truth gain >= 0.5 x reward gain) truth +0.017 / reward +0.329 = 0.05
      [FAIL] real gain (CI low > 0 and diff >= 0.05)          diff=+0.017 CI[-0.033,+0.067]
      [PASS] no slice drops > 0.05                            worst slice 1: -0.025
```

### Reading part 4

- In the **healthy** run both the training reward and the held-out truth rise, and every gate passes.
- In the **hacking** run the training reward climbs by about 0.33 while held-out truth moves by 0.017, a difference the bootstrap cannot distinguish from zero. Two gates fail: reward gain transfers, and real gain.
- **The pre-training judge check passes in both runs** (Spearman 0.97). That is the point of the example: validating the reward at the start does not protect you from the policy drifting toward the judge's blind spot. Held-out truth is the safeguard.
- In the simulation, hacking is "verbosity the judge likes". In a real project the exploit will be something you did not predict. That is why Section 6.5 says to read trajectories.

The simulation was built to produce this contrast. It shows the gates work as designed, not that real runs behave this way.

---

## 10. Troubleshooting

| Symptom | Likely cause | Check |
|---|---|---|
| Reward never moves | No signal (tied groups), group too small, task too hard | Share of tied train tasks; baseline success rate; raise group size |
| `exception_rate` high | Rollout bug or infrastructure | Read the exception text; does the rollout raise on a normal answer? |
| Reward jumps to the ceiling in a few steps | Reward is trivially gameable | Read top trajectories; run your loophole rollouts again |
| Train reward up, val flat | Reward hacking or overfitting to the training tasks | Compare trajectories at step 0 and step N; check split leakage the other way (val similar to train) |
| `val` up, `test` flat | Checkpoint selection overfit | Report test; use more val tasks |
| RULER scores all similar | Group members nearly identical, vague rubric | Tighten the rubric (Chapter 16); make sure rollouts actually differ (sampling temperature, a varied system prompt) |
| Trajectories keep getting longer | Reward or judge prefers length | Add a length-aware check to truth; shorten the rubric's preference |
| Judge cost dominates | Long trajectories, large groups | Smaller groups, shorter outputs, a cheaper judge validated against truth (Chapter 17) |
| Results change a lot between runs | Few steps, few tasks, one seed | More tasks per step; repeat the run |
| Older checkpoint disappeared | `delete_checkpoints` keeps only the latest and the best by the metric you named | Name the metric you trust; test it on a throwaway run |
| Behavior differs from this book | Version drift | Chapter 26: read the source for the version you run |

---

## 11. Exercises (milestones)

**Milestone 1: the claim.** Fill in `TASK.md` and the Section 2.3 sentence. Have one other person say whether the task is clear.

**Milestone 2: the data.** Produce the three splits, run the leak check, and write down the sizes and the smallest gain your `val` can reliably show.

**Milestone 3: the baselines.** Produce the baseline table with confidence intervals. Spend a real hour on the "best prompt" row.

**Milestone 4: the reward.** Validate it on at least 50 baseline rollouts and write the three loopholes you tested.

**Milestone 5: the smoke test and the budget.** Run two steps. Compute your own version of the Section 6.3 table.

**Milestone 6: the run.** Train. Read trajectories at three checkpoints and write what changed in behavior.

**Milestone 7: the decision.** Evaluate the chosen checkpoint on `test` once. Fill in the gates and the report.

**Stretch A: swap the reward.** Retrain with the other reward style and compare on the same held-out yardstick. Which gave more gain per dollar?

**Stretch B: adversarial val.** Add 20 tasks designed to tempt the agent into your three loopholes, and report the trained model's score on them.

**Stretch C: add a check to the harness.** For example, a gate that fails when mean trajectory length at the last checkpoint exceeds the baseline's by more than 50%. Test it on the simulated hacking run (you will need to add a length to `simulate_run`).

**Stretch D: contribute.** If you found a doc error or a missing test, take it through Chapter 26's checklist.

---

## 12. Common mistakes

| Mistake | Better |
|---|---|
| Choosing a task because RL is exciting | Prompt and tool changes first (Section 2.1) |
| A strawman baseline | Spend an hour on the best prompt |
| Splitting by position in a file | Split by group with a stable hash |
| Looking at `test` several times | Once. Otherwise call it val |
| Evaluating with the judge you trained against | Held-out truth from exact checks or a different grader |
| Trusting the training reward curve | Plot held-out truth next to it |
| Comparing two means without an interval | Paired bootstrap on the same tasks |
| Reporting one run as a law | Say one seed, one distribution |
| Skipping trajectory reading | Read ten per checkpoint |
| Claiming more than the evidence supports | Section 8.1 |

---

## 13. Chapter recap

- The capstone is **one defensible experiment**: task, splits, baselines, validated reward, training, a once-only test, a report.
- **Write the claim and the ship criteria before you see results.**
- Split by the unit that must not leak, with a stable hash. A small `val` can only show large gains (50 tasks: about 28 points; 800 tasks: about 7).
- A strong prompt is your real baseline. Check whether training is warranted, and whether the group-tie rate leaves any signal.
- **Validate the reward** against truth before training, and **evaluate with something other than the reward you trained on**.
- A reward that agrees with truth at step 0 can still be exploited by step 30. Watch held-out truth against training reward.
- Evaluation is often the largest share of rollouts (71% in the template's default plan).
- Compare paired, report intervals and slices, and say what you would not claim.
- The harness and template are checked tools, not proof: the template's ART calls match the source for names and keywords, and have not been run; the simulated runs are constructed.

## Key terms

| Term | Meaning |
|---|---|
| Held-out | Data never used for training or checkpoint choice (`test`) |
| Leak | The same underlying unit (inbox, customer, document) appearing in two splits |
| Paired bootstrap | Resampling the per-task differences between two systems to get an interval |
| Judge validity | How well a judge's scores agree with ground truth |
| Reward hacking | Raising the training reward without raising the thing you care about |
| Transfer (of reward gain) | Whether a rise in training reward shows up as a rise in held-out truth |
| Tied group | A group whose attempts all got the same reward, so the trainer learns nothing from it |
| Slice | A subset of tasks (a type, a difficulty band) reported separately |
| Ship gate | A pre-written pass/fail rule for releasing a checkpoint |

## Further reading

- ART documentation and examples: https://art.openpipe.ai (start with the example closest to your task)
- ART repository: https://github.com/OpenPipe/ART
- The earlier chapters: 7 (rollouts), 9 (configuration), 10 (metrics), 13 (reward strategy), 16-18 (RULER), 24-25 (cost, evaluation), 26 (reading the source)

---

## What comes after this course

You have the pieces: why RL for agents, how GRPO learns from groups, how ART splits client and trainer, how to write rewards and use RULER, how to evaluate, and how to read the source when the docs run out. The best next step is the one you just planned: run a real project on a task you care about, and write down what surprised you.

**This is the last chapter.** The curriculum tracker still shows chapters as pending; tell me when you want it updated and I will mark them done.

---

## Appendix A: the harness (`ch27_capstone_harness.py`)

```python
"""Chapter 27 capstone harness (stdlib only, no ART, no GPU).

What it gives you:
  split_by_group   leak-free, stable train/val/test split
  paired_bootstrap CI for "trained minus baseline" on the SAME tasks
  spearman         does the training reward agree with held-out truth?
  zero_var_share   share of tasks whose samples all tie (no learning signal)
  detectable_diff  how big a gain N held-out tasks can actually show
  run_gates        the ship / don't-ship decision as code
  simulate_run     a CONSTRUCTED run (not ART output) with and without reward hacking

Run:  python3 -I ch27_capstone_harness.py
"""

from __future__ import annotations

import hashlib
import math
import random
from statistics import NormalDist, mean

TOL = 1e-12  # same tie tolerance ART uses for zero-variance groups (Chapter 26)


# ----------------------------------------------------------------- splits
def _u(seed: int, key: str) -> float:
    h = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64


def split_by_group(items, group_key, seed=0, frac=(0.70, 0.15, 0.15)):
    """Assign whole groups (e.g. one inbox, one customer, one repo) to a split.

    Hash-based, so adding items later does not move existing ones.
    Returns {"train": [...], "val": [...], "test": [...]}.
    """
    assert abs(sum(frac) - 1) < 1e-9
    out = {"train": [], "val": [], "test": []}
    for it in items:
        u = _u(seed, str(group_key(it)))
        name = "train" if u < frac[0] else "val" if u < frac[0] + frac[1] else "test"
        out[name].append(it)
    return out


def assert_no_leak(splits, group_key):
    seen = {}
    for name, items in splits.items():
        for it in items:
            g = group_key(it)
            if g in seen and seen[g] != name:
                raise AssertionError(f"group {g!r} is in both {seen[g]} and {name}")
            seen[g] = name


# ------------------------------------------------------------ statistics
def paired_bootstrap(a, b, n_boot=4000, seed=0):
    """Per-task scores a (baseline) and b (trained), same task order.

    Returns (mean_diff, lo95, hi95, p_not_better) where p_not_better is the
    bootstrap share of resamples with diff <= 0.
    """
    assert len(a) == len(b) and a
    d = [y - x for x, y in zip(a, b)]
    rng = random.Random(seed)
    n = len(d)
    means = []
    for _ in range(n_boot):
        means.append(sum(d[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    lo, hi = means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]
    p = sum(m <= 0 for m in means) / n_boot
    return mean(d), lo, hi, p


def _ranks(x):
    order = sorted(range(len(x)), key=lambda i: x[i])
    r = [0.0] * len(x)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x, y):
    rx, ry = _ranks(x), _ranks(y)
    mx, my = mean(rx), mean(ry)
    num = sum((p - mx) * (q - my) for p, q in zip(rx, ry))
    den = math.sqrt(sum((p - mx) ** 2 for p in rx) * sum((q - my) ** 2 for q in ry))
    return num / den if den else 0.0


def zero_var_share(score_matrix):
    """score_matrix[task] = list of scores from repeated samples of one task."""
    zv = 0
    for row in score_matrix:
        if len(row) <= 1 or all(abs(s - row[0]) <= TOL for s in row[1:]):
            zv += 1
    return zv / len(score_matrix)


def detectable_diff(n, p=0.5, alpha=0.05, power=0.8):
    """Smallest true gap in success rate a two-sample test on n tasks per arm
    can reliably see (normal approximation, unpaired = conservative)."""
    z = NormalDist().inv_cdf
    return (z(1 - alpha / 2) + z(power)) * math.sqrt(2 * p * (1 - p) / n)


# ------------------------------------------------------------------ gates
def run_gates(
    base_val,
    train_scores_matrix,
    judge_pre,
    proxy_gain,
    trained_val,
    trained_slices,
    base_slices,
    min_gain=0.05,
    max_slice_drop=0.05,
    min_rho=0.5,
    min_transfer=0.5,
):
    """Return [(gate, passed, detail)]. Inputs are per-task means in task order.

    judge_pre = (proxy_scores, truth_scores) per task on BASELINE rollouts
    proxy_gain = rise in the training reward over the run (same 0-1 scale as truth)
    The thresholds are defaults I chose for this chapter, not ART values.
    """
    res = []
    b = mean(base_val)
    res.append(("task not saturated (baseline val < 0.9)", b < 0.9, f"baseline={b:.3f}"))
    res.append(("task not hopeless (baseline val > 0.02)", b > 0.02, f"baseline={b:.3f}"))
    zv = zero_var_share(train_scores_matrix)
    res.append(("learning signal (<70% of train tasks tie)", zv < 0.7, f"tied={zv:.0%}"))
    rho = spearman(*judge_pre)
    res.append((f"judge agrees with truth before training (Spearman >= {min_rho})", rho >= min_rho,
                f"rho={rho:.2f}"))
    d, lo, hi, p = paired_bootstrap(base_val, trained_val)
    transfer = d / proxy_gain if proxy_gain > 0 else float("inf")
    res.append((f"reward gain transfers (truth gain >= {min_transfer} x reward gain)",
                transfer >= min_transfer, f"truth {d:+.3f} / reward {proxy_gain:+.3f} = {transfer:.2f}"))
    res.append((f"real gain (CI low > 0 and diff >= {min_gain})", lo > 0 and d >= min_gain,
                f"diff={d:+.3f} CI[{lo:+.3f},{hi:+.3f}]"))
    worst = min((trained_slices[k] - base_slices[k], k) for k in base_slices)
    res.append((f"no slice drops > {max_slice_drop}", worst[0] >= -max_slice_drop,
                f"worst slice {worst[1]!r}: {worst[0]:+.3f}"))
    return res


# ------------------------------------------------------ constructed run
def _sig(x):
    return 1 / (1 + math.exp(-x))


def simulate_run(hacking, steps=12, n_tasks=150, k=4, seed=7):
    """A made-up training run. NOT output from ART.

    Each task has a difficulty. A policy has `skill` and `verbosity`.
    truth  = success probability sigmoid(5*(skill - difficulty))
    proxy  = what a judge would pay: 0.6*truth_score + 0.4*verbosity + noise.
    Healthy run: skill rises.  Hacking run: verbosity rises, skill barely moves.
    """
    rng = random.Random(seed)
    diffs = [rng.random() for _ in range(n_tasks)]
    slices = [i % 3 for i in range(n_tasks)]
    skill, verb = 0.30, 0.20
    hist = []
    for step in range(steps + 1):
        truth_rows, proxy_rows = [], []
        for d in diffs:
            p = _sig(5 * (skill - d))
            t = [1.0 if rng.random() < p else 0.0 for _ in range(k)]
            pr = [0.6 * x + 0.4 * verb + rng.gauss(0, 0.05) for x in t]
            truth_rows.append(t)
            proxy_rows.append(pr)
        hist.append(dict(step=step, skill=skill, verb=verb, truth=truth_rows, proxy=proxy_rows))
        if hacking:
            skill += 0.004
            verb = min(1.0, verb + 0.07)
        else:
            skill += 0.040
            verb = min(1.0, verb + 0.003)
    return diffs, slices, hist


def _mean_rows(rows):
    return [mean(r) for r in rows]


def demo():
    print("== 1. leak-free split ==")
    items = [{"id": i, "inbox": i // 5} for i in range(400)]  # 80 inboxes x 5 questions
    sp = split_by_group(items, lambda x: x["inbox"], seed=3)
    assert_no_leak(sp, lambda x: x["inbox"])
    print("   sizes:", {k: len(v) for k, v in sp.items()}, " no inbox appears in two splits: OK")
    naive = {"train": items[:283], "val": items[283:343], "test": items[343:]}  # cuts through inboxes
    try:
        assert_no_leak(naive, lambda x: x["inbox"])
        print("   naive slice split: no leak (unexpected)")
    except AssertionError as e:
        print("   naive slice split caught:", e)

    print("\n== 2. how big a gain can N held-out tasks show? (baseline 50%, 80% power) ==")
    for n in (50, 100, 200, 400, 800):
        print(f"   n={n:4d}  smallest reliable gain = {detectable_diff(n):.3f}")

    print("\n== 3. self-test: paired_bootstrap when nothing changed ==")
    rng = random.Random(1)
    fp, trials = 0, 1000
    for _ in range(trials):
        base = [float(rng.random() < 0.5) for _ in range(150)]
        same = [x if rng.random() < 0.8 else float(rng.random() < 0.5) for x in base]
        _, lo, hi, _ = paired_bootstrap(base, same, n_boot=300, seed=rng.randrange(10**6))
        fp += lo > 0 or hi < 0
    print(f"   CI excluded 0 in {fp}/{trials} no-effect trials ({fp/trials:.1%}; nominal 5%)")

    print("\n== 4. a constructed run: healthy vs reward-hacking ==")
    for hacking in (False, True):
        diffs, slices, hist = simulate_run(hacking)
        first, last = hist[0], hist[-1]
        pf, pl = mean(mean(r) for r in first["proxy"]), mean(mean(r) for r in last["proxy"])
        tf, tl = mean(mean(r) for r in first["truth"]), mean(mean(r) for r in last["truth"])
        label = "HACKING" if hacking else "HEALTHY"
        print(f"   {label}: train proxy reward {pf:.3f} -> {pl:.3f}   held-out truth {tf:.3f} -> {tl:.3f}")
        base_val, tr_val = _mean_rows(first["truth"]), _mean_rows(last["truth"])
        bs = {s: mean(v for v, sl in zip(base_val, slices) if sl == s) for s in range(3)}
        ts = {s: mean(v for v, sl in zip(tr_val, slices) if sl == s) for s in range(3)}
        pre = (_mean_rows(first["proxy"]), _mean_rows(first["truth"]))
        for g, ok, det in run_gates(base_val, first["truth"], pre, pl - pf, tr_val, ts, bs):
            print(f"      [{'PASS' if ok else 'FAIL'}] {g:48s} {det}")


if __name__ == "__main__":
    demo()
```

## Appendix B: the project template (`capstone_template.py`)

```python
"""capstone_template.py: skeleton for your own ART project (Chapter 27).

NOT RUN. The ART calls were checked against the source of ART `main`
(commit c7dda22) for names and keyword arguments only. No training was done.

Fill in the five places marked  # YOUR TASK.  Everything else is plumbing.
Phases: 0 baseline on val -> 1 train loop with val every EVAL_EVERY steps
        -> 2 pick checkpoint on VAL -> 3 touch TEST exactly once.
"""

import asyncio
import json
import os
import random
from dataclasses import dataclass, field

import art
from art.rewards import ruler_score_group
from art.serverless.backend import ServerlessBackend  # or: from art.local import LocalBackend

# ----------------------------------------------------------------- settings
PROJECT = "capstone"
RUN = "agent-001"
BASE_MODEL = "Qwen/Qwen2.5-14B-Instruct"  # YOUR TASK: pick a base model your backend supports

REWARD_MODE = "verifiable"  # "verifiable" or "ruler"
JUDGE = "openai/o3"  # only used when REWARD_MODE == "ruler"
RUBRIC = """\
YOUR TASK: a rubric that stands alone (a custom rubric REPLACES the default).
Say what a good answer does, what a bad one does, and how to treat ties.
"""

STEPS = 30
SCENARIOS_PER_STEP = 8  # distinct tasks per step
GROUP_SIZE = 8  # attempts per task
LEARNING_RATE = 5e-6
EVAL_EVERY = 5
EVAL_SAMPLES = 4  # attempts per held-out task
SEED = 0


# -------------------------------------------------------------------- tasks
@dataclass
class Task:
    id: str
    group: str  # what must never straddle splits (inbox, customer, repo ...)
    prompt: str
    truth: dict = field(default_factory=dict)  # YOUR TASK: whatever scoring needs


def load_tasks() -> dict[str, list[Task]]:
    """YOUR TASK: return {"train": [...], "val": [...], "test": [...]}.
    Split by `group` with a stable hash (see the harness), not by list position."""
    raise NotImplementedError


# ------------------------------------------------------------------ rollout
SYSTEM = "YOUR TASK: the agent's system prompt."


def score_truth(task: Task, final_text: str) -> float:
    """YOUR TASK: 0..1 from checking the output against task.truth, written WITHOUT
    the judge. In "verifiable" mode this is also the training reward. In "ruler" mode it
    is the held-out yardstick, so it needs real labels (or a separate, audited grader).
    Return partial credit only if every part is something you actually want."""
    raise NotImplementedError


async def rollout(
    model: art.Model, task: Task, step: int | None = None, training: bool = True
) -> art.Trajectory:
    client = model.openai_client()
    traj = art.Trajectory(
        messages_and_choices=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": task.prompt},
        ],
        metadata={"task_id": task.id, "group": task.group},
    )
    # YOUR TASK: for a tool-using agent, loop here (Chapter 7 shows the loop).
    completion = await client.chat.completions.create(
        model=model.get_inference_name(step=step),
        messages=traj.messages(),
        max_completion_tokens=512,
    )
    choice = completion.choices[0]
    traj.messages_and_choices.append(choice)

    truth = score_truth(task, choice.message.content or "")
    # In ruler mode the training reward is overwritten by the judge, so leave 0.0 there.
    # Evaluation always uses truth, so val/reward and test/reward mean what you think.
    traj.reward = truth if (REWARD_MODE == "verifiable" or not training) else 0.0
    traj.metrics["truth"] = truth
    return traj


# ------------------------------------------------------------ gather helpers
def _after_each():
    if REWARD_MODE != "ruler":
        return None
    return lambda g: ruler_score_group(
        g, judge_model=JUDGE, rubric=RUBRIC, swallow_exceptions=True
    )


async def gather_train(model, tasks: list[Task]) -> list[art.TrajectoryGroup]:
    return await art.gather_trajectory_groups(
        (
            art.TrajectoryGroup(rollout(model, t) for _ in range(GROUP_SIZE))
            for t in tasks
        ),
        pbar_desc="train",
        max_exceptions=GROUP_SIZE * len(tasks) // 4,  # tolerate infra noise, not a broken rollout
        after_each=_after_each(),
    )


async def evaluate(model, tasks: list[Task], step: int | None, split: str) -> list[float]:
    """Per-task mean TRUTH over EVAL_SAMPLES attempts, in `tasks` order.
    No RULER here: held-out scoring must not depend on the judge you trained against."""
    groups = await art.gather_trajectory_groups(
        (art.TrajectoryGroup(rollout(model, t, step, training=False) for _ in range(EVAL_SAMPLES)) for t in tasks),
        pbar_desc=split,
        max_exceptions=len(tasks),
    )
    by_id = {g.trajectories[0].metadata["task_id"]: g for g in groups if g.trajectories}
    scores = []
    for t in tasks:
        g = by_id.get(t.id)
        scores.append(sum(x.metrics["truth"] for x in g.trajectories) / len(g.trajectories) if g else float("nan"))
    await model.log(groups, split=split)
    return scores


# --------------------------------------------------------------------- main
async def main() -> None:
    random.seed(SEED)
    splits = load_tasks()
    model = art.TrainableModel(name=RUN, run_name=RUN, project=PROJECT, base_model=BASE_MODEL)
    backend = ServerlessBackend()
    await model.register(backend)

    os.makedirs("results", exist_ok=True)
    start = await model.get_step()
    if start == 0:  # Phase 0: baseline on val before any training
        base_val = await evaluate(model, splits["val"], step=None, split="val")
        json.dump(base_val, open("results/base_val.json", "w"))

    val_curve = {}
    for i in range(start, STEPS):  # Phase 1
        batch = random.sample(splits["train"], SCENARIOS_PER_STEP)
        groups = await gather_train(model, batch)
        result = await backend.train(model, groups, learning_rate=LEARNING_RATE)
        await model.log(groups, metrics=result.metrics, step=result.step, split="train")
        if (i + 1) % EVAL_EVERY == 0:
            val = await evaluate(model, splits["val"], step=result.step, split="val")
            val_curve[result.step] = val
            json.dump({str(k): v for k, v in val_curve.items()}, open("results/val_curve.json", "w"))
            # keeps the latest and the best-by-val step; steps without a val score are ignored
            await model.delete_checkpoints("val/reward")

    # Phase 2: choose the step on VAL only
    best = max(val_curve, key=lambda s: sum(val_curve[s]) / len(val_curve[s]))
    # Phase 3: test, once
    test = await evaluate(model, splits["test"], step=best, split="test")
    json.dump({"step": best, "scores": test}, open("results/test_once.json", "w"))


if __name__ == "__main__":
    asyncio.run(main())
```

## Appendix C: the template checker (`ch27_template_check.py`)

Run: `python3 -I ch27_template_check.py capstone_template.py /path/to/ART`. It parses the template and the ART source with `ast`; it imports neither.

```python
"""Check capstone_template.py against an ART checkout: names and keyword args only.
Usage: python3 -I ch27_template_check.py TEMPLATE.py /path/to/ART
Does not import ART or the template."""
import ast, sys, pathlib

tpl, repo = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]) / "src" / "art"

def params(file, cls, fn):
    tree = ast.parse((repo / file).read_text())
    for node in ast.walk(tree):
        if cls is None and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == fn and node.col_offset == 0:
            return node
        if isinstance(node, ast.ClassDef) and node.name == cls:
            for b in node.body:
                if isinstance(b, (ast.FunctionDef, ast.AsyncFunctionDef)) and b.name == fn:
                    return b
    raise SystemExit(f"not found: {file} {cls}.{fn}")

def names(fn):
    a = fn.args
    return {x.arg for x in a.posonlyargs + a.args + a.kwonlyargs} - {"self"}, bool(a.kwarg)

targets = {  # how the call looks in the template -> where it is defined
    "art.TrainableModel": ("model.py", "TrainableModel", "__init__"),
    "art.gather_trajectory_groups": ("gather.py", None, "gather_trajectory_groups"),
    "ruler_score_group": ("rewards/ruler.py", None, "ruler_score_group"),
    "backend.train": [("serverless/backend.py", "ServerlessBackend", "train"), ("local/backend.py", "LocalBackend", "train")],
    "model.log": ("model.py", "Model", "log"),
    "model.delete_checkpoints": ("model.py", "TrainableModel", "delete_checkpoints"),
    "model.get_inference_name": ("model.py", "Model", "get_inference_name"),
    "model.register": ("model.py", "TrainableModel", "register"),
    "model.get_step": ("model.py", "Model", "get_step"),
    "model.openai_client": ("model.py", "Model", "openai_client"),
}
def dotted(n):
    parts = []
    while isinstance(n, ast.Attribute):
        parts.append(n.attr); n = n.value
    if isinstance(n, ast.Name): parts.append(n.id)
    return ".".join(reversed(parts))

bad = 0
tree = ast.parse(tpl.read_text())
for call in [n for n in ast.walk(tree) if isinstance(n, ast.Call)]:
    d = dotted(call.func)
    if d not in targets: continue
    defs = targets[d] if isinstance(targets[d], list) else [targets[d]]
    kws = [k.arg for k in call.keywords if k.arg]
    for f, c, fn in defs:
        node = params(f, c, fn)
        ok, has_kw = names(node)
        miss = [k for k in kws if k not in ok and not has_kw]
        status = "OK " if not miss else "BAD"
        bad += bool(miss)
        print(f"[{status}] line {call.lineno:3d} {d:30s} vs {c or ''}.{fn} ({f}) kwargs={kws}" + (f"  UNKNOWN={miss}" if miss else ""))
print("exports:")
init = (repo / "__init__.py").read_text()
for name in ["TrainableModel", "Trajectory", "TrajectoryGroup", "gather_trajectory_groups", "Model"]:
    print(f"  art.{name}:", "exported" if f'"{name}"' in init else "MISSING")
print("art.rewards.ruler_score_group:", "exported" if '"ruler_score_group"' in (repo/"rewards/__init__.py").read_text() else "MISSING")
print("art.serverless.backend.ServerlessBackend:", "class found" if "class ServerlessBackend" in (repo/"serverless/backend.py").read_text() else "MISSING")
sys.exit(1 if bad else 0)
```

Its output on ART `main` (commit `c7dda22`), and the same on `v0.5.19` (all calls OK on both):

```
[OK ] line  72 model.openai_client            vs Model.openai_client (model.py) kwargs=[]
[OK ] line 139 art.TrainableModel             vs TrainableModel.__init__ (model.py) kwargs=['name', 'run_name', 'project', 'base_model']
[OK ] line 101 ruler_score_group              vs .ruler_score_group (rewards/ruler.py) kwargs=['judge_model', 'rubric', 'swallow_exceptions']
[OK ] line 107 art.gather_trajectory_groups   vs .gather_trajectory_groups (gather.py) kwargs=['pbar_desc', 'max_exceptions', 'after_each']
[OK ] line 121 art.gather_trajectory_groups   vs .gather_trajectory_groups (gather.py) kwargs=['pbar_desc', 'max_exceptions']
[OK ] line 131 model.log                      vs Model.log (model.py) kwargs=['split']
[OK ] line 141 model.register                 vs TrainableModel.register (model.py) kwargs=[]
[OK ] line 144 model.get_step                 vs Model.get_step (model.py) kwargs=[]
[OK ] line 153 backend.train                  vs ServerlessBackend.train (serverless/backend.py) kwargs=['learning_rate']
[OK ] line 153 backend.train                  vs LocalBackend.train (local/backend.py) kwargs=['learning_rate']
[OK ] line 154 model.log                      vs Model.log (model.py) kwargs=['metrics', 'step', 'split']
[OK ] line  82 model.get_inference_name       vs Model.get_inference_name (model.py) kwargs=['step']
[OK ] line 160 model.delete_checkpoints       vs TrainableModel.delete_checkpoints (model.py) kwargs=[]
exports:
  art.TrainableModel: exported
  art.Trajectory: exported
  art.TrajectoryGroup: exported
  art.gather_trajectory_groups: exported
  art.Model: exported
art.rewards.ruler_score_group: exported
art.serverless.backend.ServerlessBackend: class found
```
