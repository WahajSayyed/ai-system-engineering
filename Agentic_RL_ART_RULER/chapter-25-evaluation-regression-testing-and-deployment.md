# Chapter 25: Evaluation, Regression Testing and Deployment

**Part 6: Advanced and production | Level: Advanced | Estimated time: 2-3 hours**

---

## Learning objectives

By the end of this chapter you will be able to:

1. Say what ART logs for evaluation (`val/` metrics, costs, per-trajectory metrics) and what it leaves to you.
2. Explain why picking the "best" checkpoint by a noisy validation score gives an optimistic number, and how to avoid it.
3. Compare two checkpoints with a paired test on the same tasks, and explain when pairing helps.
4. Design a regression gate that checks slices of your task set and not only the overall average.
5. Describe what the docs say about shipping a LoRA checkpoint (Serverless inference, local vLLM, versions, rollback) and what they don't.
6. Size a canary and plan how production failures feed back into training.

Prerequisites: Chapters 10 (reading runs), 13 (verifiers), 17-18 (judge bias and evaluating RULER), 20 (tool metrics), 22 (checkpoints and SFT) and 24 (checkpoint deletion and forking).

> **Sources and verification.** On 16 October 2026 I read these through a fetch tool that returns summaries (so I quote only short fragments): ART's **Tracking Metrics**, **ART Backend**, **Notebooks** and **Quick Start** pages, ART's **Summarizer tutorial**, and W&B's page on **serving and calling a LoRA on Serverless Inference**. W&B's "use your trained models" page redirected to a login page, and I did not follow it. The ART pages I read do **not** describe how to serve a trained checkpoint outside the training loop. The lab is an **offline simulation with synthetic data that I wrote**; it is about the *statistics* of evaluation. I ran nothing against ART, W&B or any inference server.

---

## 1. What ART gives you for evaluation

**Logging (Tracking Metrics page).** Each `model.log(...)` call writes a row to `history.jsonl` in the run directory, and to W&B if enabled. Training metrics come from `model.log(train_groups, split="train")`. Anything you put in `trajectory.metrics` (a correctness flag, a tool-call count, Chapter 20's invalid-call count) is averaged per step and logged under `train/`. A value passed once per trajectory group (`metrics={...}` when the group is built) is logged once per group.

**Other metric families.** Prefixes name the category: `train/`, `val/`, `loss/`, `data/`, `time/`, `costs/`, `throughput/`; `cum/` marks cumulative values. `model.metrics_builder()` covers timing, token counts and idle time. Costs split into `costs/train` and `costs/eval`, with a rollup `costs/all`. `@track_api_cost(...)` wraps a function that returns a provider response with token usage; ART prices OpenAI and Anthropic usage automatically and `register_model_pricing(...)` takes per-million rates for other models. `LocalBackend` logs `costs/gpu` on train steps, and the page says it auto-detects H200 pricing at $3 per hour per GPU, with `gpu_cost_per_hour_usd` to override it.

**What the page leaves out.** It lists `val/reward` but "does not describe how validation logging is invoked", and it does not say how the best checkpoint is chosen. (The Deleting Checkpoints page, Chapter 24, says `delete_checkpoints` ranks by `val/reward` by default.) I believe validation uses the same `model.log` call with a different split, but I did not confirm it.

**Benchmarks in the notebooks.** The Notebooks page links accuracy or win-rate charts and benchmark notebooks for ART•E, 2048, Tic Tac Toe and Codenames; the others (ART•E LangGraph, MCP•RL, Temporal Clue, AutoRL) show "coming soon". No notebook mentions deployment. These are vendor results I did not open.

**An evaluation design to copy: the Summarizer tutorial.** The tutorial's goal is a summarizer that beats larger models. Its score is the percentage of questions that **Gemini 2.5 Flash** answers correctly using only the model's summary, over a validation set; `benchmark_models.py` runs the trained model against gpt-4o, gpt-4.1, o4-mini and gemini-2.5-pro-preview through OpenRouter. The page reports the trained model going from **37% to 70%** and outperforming the others by step 40 of that run, at about **4 hours and roughly $22**. Three things to notice as design, and one caution: (1) a fixed scorer, (2) validation documents separate from training, (3) baselines run through the same scorer, and the caution that I could not see the validation set's size, any confidence interval or the reward used in training, and the title's mention of Sonnet 4 is not backed by any benchmark listed on the page. Read the numbers as the vendor's.

---

## 2. Choosing a checkpoint: the winner's curse

Training produces a checkpoint per step (Chapter 24). A natural move is to log validation reward and keep the highest one, which is also what `delete_checkpoints` does by default. But the highest validation score is partly luck, and **the score you report for the selected checkpoint is biased upward.**

### Part A: simulation

20 checkpoints whose true quality rises to a plateau, with a little real checkpoint-to-checkpoint variation. Each is scored on `n_val` tasks, and we select the best validation score.

```
20 checkpoints. True quality = 0.70 + 0.05 x (1 - exp(-step/4)) + N(0, 0.01) checkpoint-to-checkpoint variation.
Validation score = success rate on n_val tasks. 'Selected' = the checkpoint with the highest validation score.
 n_val | true quality: best possible  selected   last |  val score of selected  optimism
    50 |                       0.765     0.746  0.750 |                  0.854    +0.109
   200 |                       0.765     0.751  0.749 |                  0.803    +0.052
  1000 |                       0.765     0.758  0.750 |                  0.777    +0.019
  5000 |                       0.765     0.762  0.750 |                  0.768    +0.005
```

- **Optimism:** with 50 validation tasks, the selected checkpoint's validation score is 0.854 but its true quality is 0.746, an inflation of **+0.109**. At 1,000 tasks it is +0.019, at 5,000 +0.005.
- **Selection can be worse than not selecting.** At 50 tasks the "best-by-validation" checkpoint has true quality 0.746, slightly below just taking the **last** one (0.750). At 200 it breaks even (0.751 vs 0.749), and from 1,000 tasks up, selection pays (0.758, 0.762 vs the best possible 0.765).
- **Remedy:** choose with a validation set, then **report from a separate test set** that selection never touched. And if the validation set is small, prefer a rule that doesn't chase noise, such as the last checkpoint after the curve has plateaued, or averaging a few neighbours *(my suggestion)*.

**Caveats.** The quality curve and the 0.01 checkpoint variation are my assumptions. And I drew independent validation noise for every checkpoint, whereas a real validation set is the **same fixed tasks** for every checkpoint, which makes their errors partly shared. So the real inflation is probably smaller than these numbers; the direction should hold. Sampling noise (temperature) still differs per checkpoint.

---

## 3. Comparing two checkpoints: paired tests

To decide whether a new checkpoint beats the current one, run both on the **same tasks** and compare per task. Tasks differ in difficulty, and the same tasks are easy or hard for both models, so most of the variation between tasks cancels in a paired comparison.

### Part B: paired versus unpaired

Latent task ability a; the old checkpoint's success probability is sigmoid(scale x a + 0.5) and the new one's is the same plus a fixed shift. A large **ability scale** means tasks are consistently easy or consistently hard. One run per task per checkpoint; each cell is the share of 1,500 comparisons where a two-sided 5% test calls the checkpoints different:

```
share of comparisons where |z| > 1.96 (two-sided 5% test). One run per task per checkpoint.
ability scale  true gain  n tasks |  unpaired  paired
          0.5      0.000      200 |      0.05    0.06
          0.5      0.000     1000 |      0.04    0.04
          0.5      0.065      200 |      0.26    0.27
          0.5      0.065     1000 |      0.87    0.88
          1.5      0.000      200 |      0.02    0.06
          1.5      0.000     1000 |      0.02    0.05
          1.5      0.051      200 |      0.13    0.23
          1.5      0.051     1000 |      0.67    0.77
          4.0      0.000      200 |      0.00    0.05
          4.0      0.000     1000 |      0.00    0.05
          4.0      0.027      200 |      0.01    0.15
          4.0      0.027     1000 |      0.12    0.53
```

How to read it (compare **unpaired and paired within a row**; the true gain differs between scales because I held the logit shift fixed):

- **With no true gain (rows 0.000), the paired test stays near its 5% false-alarm rate** (0.04 to 0.06). The unpaired test is **too conservative when tasks are consistent**: 0.02 at scale 1.5 and 0.00 at scale 4.0. That means it also *loses power*, not that it is safer.
- **Pairing helps most when tasks are consistent.** At scale 4.0 with a true gain of 0.027 and 1,000 tasks, the paired test detects it 53% of the time and the unpaired test 12%. At scale 0.5 (tasks are close to coin flips) pairing barely matters (0.88 vs 0.87).
- **Sample size still matters.** At scale 1.5 a 5-point gain on 200 tasks is detected only 13% (unpaired) or 23% (paired) of the time. Small evaluation sets can't see gains this size (Chapter 18's power argument, again).

I assumed one run per task. With sampling noise you also want several runs per task, which Chapter 18 covers.

---

## 4. Regression gates

A **regression gate** is a check a new checkpoint must pass before it replaces the old one. A useful default:

1. **Not worse than the current model by more than a margin** on the overall score (non-inferiority), measured with a paired comparison on a test set the selection never touched.
2. **Not worse on any important slice** (Part C).
3. **No new failure classes:** invalid tool calls, unfinished runs, format errors (Chapter 20), and any hard safety or policy checks you need.
4. **Cost and latency within bounds** (Chapter 24): a checkpoint that wins by 1 point and doubles tokens per task may not be a win.
5. **A fixed scorer.** Don't evaluate with the same judge you trained against (Chapter 17), and don't change the judge or its rubric between the old and new checkpoint's evaluation.

### Part C: an improvement that hides a regression

Slice A (85% of tasks) improves by 6 points; slice B (15% of tasks) gets 15 points worse; overall the new checkpoint is truly **+2.85 points better**. Each cell is the share of 4,000 simulated evaluations:

```
slice A (85% of tasks): +0.06; slice B (15%): -0.15; true overall change +0.0285
each cell: share of 4000 simulated evaluations (new vs old, independent runs, one-sided 5% z-tests)
 n tasks  tasks in B |  overall says BETTER  slice B says WORSE  ships: overall-only gate  ships: + slice-B gate
     300          45 |                 0.19                0.44                      0.19                   0.15
    1000         150 |                 0.37                0.82                      0.37                   0.11
    3000         450 |                 0.73                1.00                      0.73                   0.00
```

- At **1,000 tasks** (150 in slice B), an overall-only gate ships the checkpoint in **37%** of evaluations, and every one of those ships a model that is truly worse for slice B. A slice-B check flags the regression 82% of the time, and the **combined gate** ships it only 11% of the time.
- At **300 tasks** (45 in slice B), the slice check flags it only 44% of the time. A small slice can't be tested with a small test set.
- At **3,000 tasks** the overall test calls the checkpoint better 73% of the time, and the slice check flags the regression every time (100%), so the combined gate never ships it.

So slice checks *help but need slice sample sizes*: 15% of a small test set is a small test set. Choose slices that matter (task types, languages, user segments, hard cases) and give them enough tasks. Several slice tests also raise false alarms; with many slices, set margins to your risk tolerance *(my caution)*.

---

## 5. Shipping a LoRA checkpoint

What the docs I read say:

- **ServerlessBackend:** checkpoints are saved as LoRA checkpoints in W&B Artifacts and "deployed on W&B Inference" (ART Backend page).
- **Calling it** (W&B's serving page): use the OpenAI-compatible base URL `https://api.inference.wandb.ai/v1` with your W&B API key and `project="{team}/{project}"`. The model name is a W&B artifact URI, `wandb-artifact:///{team}/{project}/{artifact_name}:{version}`, and the page's example uses `:latest`.
- **Your own adapter:** a `lora`-type artifact with `wandb.base_model` in its metadata (the exact model ID string), the adapter in **PEFT format**, `storage_region="coreweave-us"` for low latency, and a **maximum LoRA rank of 16**.
- **Base models** the page lists for serving: Gemma-4-26B-A4B-it, Llama-3.1-70B-Instruct, Llama-3.1-8B-Instruct, OpenPipe/Qwen3-14B-Instruct, Qwen3.8-27B, Qwen3.6-35B-A3B, Qwen3.6-27B and Qwen3-30B-A3B-Instruct-2507. This list differs from the **two** models the ART Models page gives for *Serverless training* (Chapter 24); the serving page may cover uploaded adapters, and I did not resolve the difference.
- **Versions:** artifact versioning shows which version is live, and you update a model by swapping in a new small LoRA file rather than full weights.
- **Pricing:** LoRA storage plus inference at standard inference rates, "no always-on server charges" (Chapter 24).
- **LocalBackend:** runs a vLLM server (with Unsloth or torchtune for training) on your machine, and checkpoints are in the local `path` directory. **The pages I read do not describe serving a checkpoint outside training**; in `PipelineTrainer`'s dedicated mode, a new checkpoint becomes the default inference target only after its LoRA reloads into vLLM, and requests in flight keep the adapter they started with. The Summarizer tutorial mentions optionally uploading the final checkpoint to **S3** and downloading one at the start of a run.
- General knowledge, **not from ART's docs**: vLLM can serve a LoRA adapter on top of its base model; check vLLM's documentation for your version before relying on it.

**Practical rules** *(mine, from the above and Chapter 24)*:

1. **Pin an explicit version in production,** such as `:v7`, not `:latest`. `:latest` moves under you the next time training saves a checkpoint, which would turn a training run into a deployment.
2. **Rollback = point back to the previous version.** That only works if the previous version still exists. `delete_checkpoints` keeps only the latest and the best (by `val/reward`, which Part A says is a noisy pick), and deletions generally can't be recovered. **Before deleting, copy off any checkpoint you might need to roll back to** (an S3 backup, as in the Summarizer tutorial).
3. **Keep the base model and chat template fixed** between training, evaluation and serving. A LoRA only fits the base model it was trained on, and the page requires the exact model ID.
4. **Re-run the regression suite whenever the base model, tools, prompts or scorer change,** not only when the checkpoint does.
5. **Record what shipped:** checkpoint version, base model, training data version, evaluation results, who approved it.

---

## 6. Canaries and the feedback loop

After the offline gate, send a **small share of real traffic** to the new checkpoint and compare it with the current one on a success proxy you can compute (a verifier, a user signal, a spot-check). How many requests do you need?

### Part D: canary sizes

```
requests per arm to detect a DROP of d in success rate (one-sided 5% test, 80% power), normal approximation
baseline p    d=0.02    d=0.05     d=0.1
      0.50      7727      1233       305
      0.70      6614      1084       280
      0.90      3027       540       157

check by simulation: p=0.7, d=0.05, n=1084 per arm -> simulated power 0.81 (target 0.80)
check by simulation: p=0.9, d=0.02, n=3027 per arm -> simulated power 0.80 (target 0.80)
```

- To see a **5-point drop** from a 70% baseline with 80% power you need about **1,084 requests per arm**; a **2-point drop** from 90% needs about **3,027**; a 10-point drop from 50% needs about 305. Small drops need big canaries.
- I checked the formula by simulation: 0.81 and 0.80 simulated power for two cells (target 0.80).
- It assumes independent requests and a fixed success rate. Real traffic has drifting mixes and repeat users; treat the table as a floor.

**The loop back into training.** The FAQ says fixing a production issue involves adding a similar training example, and the glossary says adding the edge cases the agent underperforms on helps correct its behavior. Do it, but keep **a clean test set that production failures never enter**, or your gate will measure what you trained on (Chapter 18). Put failures into the training scenarios and a *separate* copy of representative ones into a regression suite.

---

## 7. Release checklist

1. Validation set chosen **before** training; a separate **test set** untouched by selection (Part A).
2. A baseline: the base model and the current production checkpoint, scored by the same scorer.
3. **Paired** comparison on the test set, with a margin for acceptable loss and an interval, not just a point difference (Part B).
4. **Slice checks** with enough tasks per slice, plus format, invalid-call and cost checks (Part C, Chapters 20 and 24).
5. A scorer that is **not** the training judge, and not changed between runs.
6. Checkpoint **pinned** by version, a rollback target that is **not** deleted, and the record of what shipped.
7. A canary sized for the drop you care about (Part D), with a stop rule.
8. A path for failures back into training, with the test set kept clean.

---

## 8. Common mistakes

1. **Reporting the best validation score as the model's quality** (+0.109 in the toy at 50 tasks).
2. **Selecting and testing on the same set.**
3. **Unpaired comparisons** on tasks of very different difficulty.
4. **Reading "no significant difference" as "no difference"** on a small test set.
5. **Overall-only gates** that ship a slice regression.
6. **Evaluating with the training judge,** or changing the scorer between checkpoints.
7. **Deploying `:latest`.**
8. **Deleting the only checkpoint you can roll back to.**
9. **A canary too small to see the drop you fear.**
10. **Training on the test set** through the production feedback loop.

---

## 9. Exercises

1. **Selection bias.** Rerun Part A with 40 checkpoints and with a flat true quality (no rise). What does selection do then?
2. **Fixed tasks.** Change Part A so every checkpoint is scored on the *same* fixed tasks (shared difficulty) plus independent run noise. How much smaller is the optimism?
3. **Pairing.** In Part B, add a second run per task and average them. How does the power of each test change?
4. **Non-inferiority.** Write the gate "ship if the lower end of the paired 95% interval for the change is above -2 points". How often does it ship a truly equal checkpoint at 200 and at 1,000 tasks?
5. **Slices.** In Part C, vary the size of slice B (5%, 15%, 30%). How large a test set does the slice check need to flag the regression 80% of the time?
6. **Canary.** Use Part D to plan a canary for your task: baseline success, smallest drop you care about, daily traffic. How many days does it take?
7. **Rollback plan.** For a 100-step run, decide which checkpoints you'd keep, back up and delete, and what you'd rank "best" by.
8. **Evaluation design.** Write a one-page evaluation plan for a task you care about: validation set, test set, baselines, scorer, slices, margins.

---

## 10. Chapter recap

- ART logs `train/`, `val/`, `costs/` and other metric families through `model.log`; the docs I read don't say how validation logging is invoked or how the best checkpoint is chosen, and describe no serving outside training.
- The Summarizer tutorial's design (fixed scorer, held-out documents, baselines through the same scorer) is worth copying; its 37% to 70% result is the vendor's, with no sizes or intervals visible to me.
- **Selection bias:** in my toy, the best-by-validation checkpoint at 50 tasks reported 0.854 against a true 0.746 and was no better than the last checkpoint. Use a separate test set.
- **Paired tests** help most when tasks are consistently easy or hard: 53% vs 12% power in one toy case, and the unpaired test lost power rather than gaining safety.
- **Slice gates** catch what overall averages hide, but a small slice needs a large test set: at 1,000 tasks the combined gate shipped a regression 11% of the time against 37% for an overall-only gate.
- **Serving (W&B pages):** an OpenAI-compatible endpoint, models named by artifact URI with a version, PEFT-format adapters, max rank 16, a list of supported bases that differs from the Serverless training list. Pin versions, keep a rollback target, and back up before `delete_checkpoints`.
- **Canaries:** detecting a 5-point drop from 70% takes about 1,084 requests per arm. Failures go back into training; the test set stays clean.
- The numbers are from synthetic data with assumptions stated above, and I ran nothing against ART or W&B.

---

## Key terms

- **Validation set:** tasks used to choose between checkpoints during training.
- **Test set:** tasks never used for selection, used to report quality.
- **Winner's curse (selection bias):** the best of several noisy scores is biased upward.
- **Paired comparison:** comparing two models task by task on the same tasks.
- **Non-inferiority margin:** the largest loss you will accept for a new model.
- **Regression gate:** a check a new checkpoint must pass to replace the current one.
- **Slice:** a subset of tasks (a type, language or segment) evaluated separately.
- **Canary:** a small share of live traffic sent to a new model.
- **PEFT format:** the standard saved format for LoRA adapters.
- **Artifact version:** a numbered, immutable saved copy of a checkpoint in W&B Artifacts.

---

## Further reading

- ART's Tracking Metrics and ART Backend pages, and the Summarizer tutorial, on `art.openpipe.ai`.
- W&B's page on serving and calling a LoRA on Serverless Inference (`docs.wandb.ai/inference/lora`), and its "use your trained models" page (which I did not read).
- Chapters 10, 13, 17, 18, 20, 22 and 24 of this course.

---

## The code

```python
"""Chapter 25 lab: evaluating checkpoints and gating a release, offline. ALL DATA IS SYNTHETIC, generated here. Names are mine.

Part A: choosing the 'best' checkpoint by a noisy validation score gives an optimistic number (selection bias).
Part B: paired vs unpaired comparison of two checkpoints on the same tasks (power and false alarms).
Part C: an overall improvement can hide a regression on a slice of tasks.
Part D: how many canary requests are needed to see a drop in success rate.
"""
import sys
from math import sqrt
import numpy as np


# ---------------- Part A: selection bias ----------------
def part_a(sims=3000, S=20):
    print(f"{S} checkpoints. True quality = 0.70 + 0.05 x (1 - exp(-step/4)) + N(0, 0.01) checkpoint-to-checkpoint variation.")
    print("Validation score = success rate on n_val tasks. 'Selected' = the checkpoint with the highest validation score.")
    print(f"{'n_val':>6s} | {'true quality: best possible':>27s} {'selected':>9s} {'last':>6s} | {'val score of selected':>22s} {'optimism':>9s}")
    steps = np.arange(1, S + 1)
    for n in (50, 200, 1000, 5000):
        rng = np.random.default_rng(0)
        best, sel, last, val_sel = [], [], [], []
        for _ in range(sims):
            q = 0.70 + 0.05 * (1 - np.exp(-steps / 4)) + rng.normal(0, 0.01, S)
            v = rng.binomial(n, q) / n
            k = int(np.argmax(v))
            best.append(q.max()); sel.append(q[k]); last.append(q[-1]); val_sel.append(v[k])
        print(f"{n:6d} | {np.mean(best):27.3f} {np.mean(sel):9.3f} {np.mean(last):6.3f} | {np.mean(val_sel):22.3f} {np.mean(val_sel) - np.mean(sel):+9.3f}")


# ---------------- Part B: paired vs unpaired ----------------
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def simulate_pair(rng, n, scale, delta, c0=0.5):
    """n tasks with latent ability a ~ N(0,1). Success prob = sigmoid(scale*a + c0) for the old checkpoint,
    sigmoid(scale*a + c0 + delta) for the new one. Large 'scale' = tasks are consistently easy or consistently hard."""
    a = rng.normal(0, 1, n)
    p_old, p_new = sigmoid(scale * a + c0), sigmoid(scale * a + c0 + delta)
    return (rng.random(n) < p_old).astype(float), (rng.random(n) < p_new).astype(float)

def z_unpaired(y0, y1):
    n = len(y0)
    se = sqrt(y0.var(ddof=1) / n + y1.var(ddof=1) / n)
    return (y1.mean() - y0.mean()) / se if se > 0 else 0.0

def z_paired(y0, y1):
    d = y1 - y0
    se = d.std(ddof=1) / sqrt(len(d))
    return d.mean() / se if se > 0 else 0.0

def true_diff(scale, delta, c0=0.5):
    a = np.random.default_rng(99).normal(0, 1, 400000)
    return float((sigmoid(scale * a + c0 + delta) - sigmoid(scale * a + c0)).mean())

def part_b(reps=1500):
    print("share of comparisons where |z| > 1.96 (two-sided 5% test). One run per task per checkpoint.")
    print(f"{'ability scale':>13s} {'true gain':>10s} {'n tasks':>8s} | {'unpaired':>9s} {'paired':>7s}")
    for scale in (0.5, 1.5, 4.0):
        for delta in (0.0, 0.3):
            td = true_diff(scale, delta)
            for n in (200, 1000):
                rng = np.random.default_rng(1)
                un = pa = 0
                for _ in range(reps):
                    y0, y1 = simulate_pair(rng, n, scale, delta)
                    un += abs(z_unpaired(y0, y1)) > 1.96
                    pa += abs(z_paired(y0, y1)) > 1.96
                print(f"{scale:13.1f} {td:10.3f} {n:8d} | {un / reps:9.2f} {pa / reps:7.2f}")


# ---------------- Part C: slice regression ----------------
def part_c(reps=4000):
    pA, pB = 0.60, 0.60                         # old checkpoint success rate on each slice
    gA, gB = +0.06, -0.15                       # true change on each slice
    share_B = 0.15
    overall = (1 - share_B) * gA + share_B * gB
    print(f"slice A ({1 - share_B:.0%} of tasks): {gA:+.2f}; slice B ({share_B:.0%}): {gB:+.2f}; true overall change {overall:+.4f}")
    print("each cell: share of 4000 simulated evaluations (new vs old, independent runs, one-sided 5% z-tests)")
    print(f"{'n tasks':>8s} {'tasks in B':>11s} | {'overall says BETTER':>20s} {'slice B says WORSE':>19s} {'ships: overall-only gate':>25s} {'ships: + slice-B gate':>22s}")
    for n in (300, 1000, 3000):
        rng = np.random.default_rng(2)
        nB = int(n * share_B); nA = n - nB
        better = worse_B = ship_both = 0
        for _ in range(reps):
            a0 = rng.binomial(nA, pA); a1 = rng.binomial(nA, pA + gA)
            b0 = rng.binomial(nB, pB); b1 = rng.binomial(nB, pB + gB)
            o0, o1 = (a0 + b0) / n, (a1 + b1) / n
            se = sqrt((o0 * (1 - o0) + o1 * (1 - o1)) / n)
            zo = (o1 - o0) / se
            q0, q1 = b0 / nB, b1 / nB
            seB = sqrt(max(q0 * (1 - q0) + q1 * (1 - q1), 1e-9) / nB)
            zb = (q1 - q0) / seB
            better += zo > 1.645
            worse_B += zb < -1.645
            ship_both += (zo > 1.645) and not (zb < -1.645)
        print(f"{n:8d} {nB:11d} | {better / reps:20.2f} {worse_B / reps:19.2f} {better / reps:25.2f} {ship_both / reps:22.2f}")


# ---------------- Part D: canary sample size ----------------
def n_per_arm(p, d, z_a=1.645, z_b=0.842):
    p2 = p - d
    pbar = (p + p2) / 2
    return ((z_a * sqrt(2 * pbar * (1 - pbar)) + z_b * sqrt(p * (1 - p) + p2 * (1 - p2))) / d) ** 2

def mc_power(p, d, n, reps=6000):
    rng = np.random.default_rng(3)
    hits = 0
    for _ in range(reps):
        x0, x1 = rng.binomial(n, p), rng.binomial(n, p - d)
        q0, q1 = x0 / n, x1 / n
        se = sqrt(max(q0 * (1 - q0) + q1 * (1 - q1), 1e-9) / n)
        hits += (q1 - q0) / se < -1.645
    return hits / reps

def part_d():
    print("requests per arm to detect a DROP of d in success rate (one-sided 5% test, 80% power), normal approximation")
    print(f"{'baseline p':>10s} " + " ".join(f"{'d=' + str(d):>9s}" for d in (0.02, 0.05, 0.10)))
    for p in (0.5, 0.7, 0.9):
        print(f"{p:10.2f} " + " ".join(f"{n_per_arm(p, d):9.0f}" for d in (0.02, 0.05, 0.10)))
    n = int(round(n_per_arm(0.7, 0.05)))
    print(f"\ncheck by simulation: p=0.7, d=0.05, n={n} per arm -> simulated power {mc_power(0.7, 0.05, n):.2f} (target 0.80)")
    n = int(round(n_per_arm(0.9, 0.02)))
    print(f"check by simulation: p=0.9, d=0.02, n={n} per arm -> simulated power {mc_power(0.9, 0.02, n):.2f} (target 0.80)")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "a"):
        print("== A. best-checkpoint selection bias =="); part_a()
    if which in ("all", "b"):
        print("\n== B. paired vs unpaired comparison =="); part_b()
    if which in ("all", "c"):
        print("\n== C. a regression hidden inside an improvement =="); part_c()
    if which in ("all", "d"):
        print("\n== D. canary sample sizes =="); part_d()
```

Run with `python ch25_eval_lab.py` (about 3 seconds); pass `a`, `b`, `c` or `d` for one part. Names are mine.

**What I changed while building it.** My first Part C printed an "overall-only gate ships it" column that was identical to the "overall says better" column, which told the reader nothing. I replaced it with a column for the combined gate (overall plus slice B). Nothing else was tuned.

**Next: Chapter 26: Reading the Source.** What is inside `src/art`, and how the Unsloth, vLLM and trl lineage fits together.
