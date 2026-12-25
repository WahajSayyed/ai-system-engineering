# Chapter 9: Training Configuration

**Part 2: ART Core | Level: Core | Estimated time: 75-90 minutes**

---

## Learning objectives

By the end of this chapter you will be able to:

1. Separate the settings that live in **your loop** (group size, scenarios per step, number of steps) from the ones passed to **`backend.train(...)`** (learning rate, loss, KL, clipping).
2. Name the main arguments of `backend.train`, their defaults, and what each does.
3. Explain what ART's default loss, **CISPO**, does differently from PPO-style clipping.
4. Predict how group size changes the share of groups that give any learning signal.
5. Recognize that a training step can advance **without learning anything**.
6. Tune one setting at a time, using the metrics from Chapter 7 to judge the effect.

Prerequisites: Chapters 3, 4, 6 and 7.

> **Sources and verification.** The argument lists and defaults come from ART's source on the `main` branch (`src/art/types.py`, `src/art/dev/train.py`, `src/art/local/backend.py`, `src/art/serverless/backend.py`), read on 13 October 2026. ART changes quickly, so check your installed version. **The docs I read give no recommended group size, scenarios per step, or number of steps.** The values in the examples come from the docs' own snippets and the 2048 notebook, and everything about *how to tune* is general RL practice that I'm describing, not rules from ART. I ran the arithmetic and the small validator in this chapter, but I did **not** run any training.

---

## 1. Two places where settings live

When people say "training configuration", they usually mean two different things.

**A. In your loop (you decide, ART just follows):**

| Setting | Where it appears | Example in the docs and notebooks |
|---|---|---|
| **Group size** (rollouts per scenario) | `art.TrajectoryGroup(rollout(...) for _ in range(G))` | 8 in the client docs, 18 in the 2048 notebook |
| **Scenarios per step** (groups per step) | How many `TrajectoryGroup` objects you pass to `gather_trajectory_groups` | 2 in the client docs, 1 in the 2048 notebook |
| **Number of steps** | `for i in range(await model.get_step(), N)` | 50 in the client docs, 20 in the 2048 notebook |
| **Rollout behavior** | Inside `rollout`: turn limit, max tokens, sampling settings | 128 completion tokens in the 2048 notebook |

**B. Passed to `backend.train(...)` (ART's algorithm settings):** learning rate, loss function, KL penalty, clipping and so on. This is the subject of Sections 3-7.

The distinction matters because the first set decides **what data the algorithm sees**, and the second decides **how it learns from it**. When a run misbehaves, you want to know which half to blame.

---

## 2. The shape of a training step

```
 scenarios_per_step × group_size   =   trajectories per step
         │
         ▼
   gather_trajectory_groups  ──►  groups with rewards
         │
         ▼
   backend.train(model, groups, learning_rate=..., ...)     ──►  new LoRA, step + 1
         │
         ▼
   model.log(groups, metrics=result.metrics, step=result.step, split="train")
```

Two details from the source docstrings that are easy to miss:

- **`train` does not log anything.** Both backends' docstrings say the method does *not* log trajectories or metrics automatically, so you call `model.log(...)` yourself before or after training. The loops in Chapters 4 and 6 do exactly this.
- **It returns a result** with the new `step` and a `metrics` dictionary (loss, gradient norms and similar). `LocalTrainResult` also carries `checkpoint_path`; `ServerlessTrainResult` carries `artifact_name`, the W&B artifact for the checkpoint.

---

## 3. What `backend.train` accepts

The base `Backend.train` is deliberately declared as taking any arguments (`Callable[..., ...]`), with a comment that backends *intentionally expose backend-specific optional training arguments*. So the real list is on each backend. Here are the arguments of `LocalBackend.train`, grouped by purpose, with defaults from the source. (`model` and `trajectory_groups` come first.)

### Core

| Argument | Default | What it does |
|---|---|---|
| `learning_rate` | `5e-6` | Step size of the weight update |
| `loss_fn` | `"cispo"` | The RL loss: `"cispo"` or `"ppo"` |
| `normalize_advantages` | `True` | Backward-compatible alias for reward std scaling. When `False`, rewards are centered but not divided by the group's standard deviation (and `scale_rewards` is forced off) |
| `scale_rewards` | `True` | Divide rewards by their standard deviation (Chapter 3's mean/std advantage) |
| `advantage_balance` | `0.0` | Balance between negative and positive advantages, in `[-1.0, 1.0]`; `0.0` is balanced |
| `loss_fn_config`, `adam_params` | `None` | **Must be `None`**; both backends raise an error otherwise |

### KL penalty (a leash on drift)

| Argument | Default | What it does |
|---|---|---|
| `kl_penalty_coef` | `0.0` | Strength of the KL-penalized advantage adjustment; `0.0` turns it off |
| `kl_penalty_reference_step` | `None` | Use the checkpoint at this step of the training model as the reference |
| `kl_ref_adapter_path` | `None` | Use a LoRA checkpoint at this filesystem path as the reference |
| `kl_penalty_source` | `"current_learner"` | Whose log-probabilities are compared with the reference: the current learner's, or the rollout policy's (`"sample"`) |

If neither a reference step nor an adapter path is given, the **base model with the LoRA disabled** is the reference. (The serverless signature also has `kl_penalty_step_lag`, a moving reference that is mutually exclusive with `kl_penalty_reference_step`.)

### Clipping and importance sampling

| Argument | Default | What it does |
|---|---|---|
| `epsilon`, `epsilon_high` | `None` | Importance-sampling clip bounds. Per the source, `epsilon`'s default depends on `loss_fn`, and `epsilon_high` defaults to `epsilon`. I did not read the actual default values |
| `importance_sampling_level` | `"token"` | Level at which importance weights are computed: `"token"`, `"sequence"`, `"average"` or `"geometric_average"` |
| `max_negative_advantage_importance_sampling_weight`, `mask_prob_ratio`, `truncated_importance_sampling` | `None` / `False` / `None` | Caps and masks on importance weights |

### Data handling and checkpoints

| Argument | Default | What it does |
|---|---|---|
| `allow_training_without_logprobs` | `False` | If `False`, training **stops** when there are no assistant log-probabilities |
| `packed_sequence_length` | `None` | If unset, the sequence length is the longest sample rounded up to a multiple of 2048, capped at the model's maximum |
| `logprob_calculation_chunk_size` | `1024` | Chunk size for log-prob computation; must divide evenly into `packed_sequence_length` if that is set |
| `save_checkpoint` | `True` | Save a checkpoint after training |
| `optimizer_save_interval` | `5` | Interval for saving optimizer state |
| `grad_accumulation_sequences`, `final_training_step` | `None` | Gradient accumulation and final step control (not described in the docstring) |
| `verbose` | `False` | Print statements and a progress bar |

### Experimental or debugging

`kimi_k2_tau`, `precalculate_logprobs`, `plot_tensors`, `scale_learning_rate_by_reward_std_dev` (default `False`) and `num_trajectories_learning_rate_multiplier_power` (default `0.0`) are marked as experimental or are debugging aids in the source. **Leave them alone** until you have a specific reason and have read the code.

### What differs on serverless

The `ServerlessBackend.train` signature mostly mirrors the one above, with these differences:

- `loss_fn` defaults to `None` there ("if unset, the legacy `ppo` flag decides"). I did not read how an unset value resolves, so **don't assume the serverless default loss is the same as the local default.**
- `kl_penalty_source` defaults to `"sample"` when `kl_penalty_coef > 0`, otherwise `"current_learner"`.
- `save_checkpoint` is accepted for `PipelineTrainer` compatibility, but **serverless always saves a checkpoint** for the next inference step.
- `optimizer_save_interval` is **accepted and ignored**, because the service controls optimizer checkpoint cadence.
- `loss_fn_config` and `adam_params` must be `None`.
- It validates a few things: `loss_fn` must be `"cispo"` or `"ppo"`; passing both `loss_fn` and a conflicting `ppo` raises `ValueError`; `kl_penalty_reference_step` must be at least 0; `kl_penalty_step_lag` must be at least 1 and cannot be combined with `kl_penalty_reference_step`. `advantage_balance` is documented as `[-1, 1]` but **not checked** in code.

> **A separate, smaller config exists too.** `art.types.TrainConfig` (a pydantic model) currently has just `learning_rate=5e-6`, `kl_penalty_coef=0.0`, `kl_penalty_source="current_learner"`, `grad_accumulation_sequences=None` and `optimizer_save_interval=5`. The much longer list above comes from the developer-level config and the backends' `train` signatures. If you read different parts of the source, you will see different lists. That is not a contradiction; it is the public config and the internal one.

---

## 4. The default loss: CISPO

Chapter 3 taught the PPO-style clipped objective as the thing GRPO inherits, and warned that ART's exact choices might differ. Now we know: **`LocalBackend.train` defaults to `loss_fn="cispo"`**, and `"ppo"` is the alternative. The group-relative advantage from Chapter 3 is unchanged (rewards are centered and, by default, divided by the group's standard deviation). What changes is **how that advantage is turned into a gradient.**

### What CISPO is

CISPO (Clipped IS-weight Policy Optimization) was proposed in the MiniMax-M1 paper. The description below comes from a third-party explanation (the ms-swift documentation), not from ART's docs, which I read as giving no definition of it:

- Let `r` be the **importance ratio** for a token: new-policy probability divided by old-policy probability.
- **PPO/GRPO-style clipping** takes the minimum of `r × A` and `clip(r, 1−ε, 1+ε) × A`. When `r` moves outside the clip range *in the direction the advantage favors*, the clipped term is constant, so **that token gets no gradient**.
- **CISPO instead caps the weight `r` at `ε_high` and detaches it**, so it acts as a constant multiplier. The gradient still flows through `log π`, so **every token keeps contributing a gradient**, just scaled by the capped weight.

The explanation gives the motivation: in long reasoning chains, rare but important tokens have low probability under the old policy, so raising them produces a large ratio, and PPO-style clipping would discard them. CISPO keeps them in training.

### A numerical comparison

To see the difference, here is the gradient multiplier on `log π` for a single token with advantage `A = +1` and `A = −1`. I computed this with a short script. The clip values are **illustrative** (ε = 0.2 for PPO, ε_high = 5.0 for CISPO; the ms-swift page cites 5.0 from another paper), not ART's defaults, which I did not read.

| Ratio `r` | PPO, A = +1 | CISPO, A = +1 | PPO, A = −1 | CISPO, A = −1 |
|---|---|---|---|---|
| 0.5 | 0.50 | 0.50 | **0.00** | −0.50 |
| 0.8 | 0.80 | 0.80 | −0.80 | −0.80 |
| 1.0 | 1.00 | 1.00 | −1.00 | −1.00 |
| 1.2 | 1.20 | 1.20 | −1.20 | −1.20 |
| 1.5 | **0.00** | 1.50 | −1.50 | −1.50 |
| 3.0 | **0.00** | 3.00 | −3.00 | −3.00 |
| 8.0 | **0.00** | 5.00 | −8.00 | −5.00 |

Read it like this:

- A good token (`A = +1`) that has already become much more likely (`r ≥ 1.5`) gets **zero** gradient under PPO clipping, but still gets pushed under CISPO.
- A bad token (`A = −1`) that has become much *less* likely (`r = 0.5`) is clipped to zero under PPO; CISPO still pushes it down.
- At very large ratios (`r = 8`), CISPO **caps** the multiplier at `ε_high`, so one token can't dominate the update. PPO's unclipped branch (for `A = −1`) would give −8.

**Why you care:** if you switch `loss_fn`, learning dynamics change, so change it deliberately, alone, and compare. Otherwise, leave the default.

---

## 5. The settings you will actually tune

Of the long list, a beginner should touch very few. In rough order of importance:

### 1. Learning rate

- **Default `5e-6`.** The docs' client example and the 2048 notebook both pass `1e-5`, twice the default.
- Too high: rewards oscillate, the model forgets or collapses into repetitive behavior. Too low: rewards barely move.
- This is the first thing to adjust, and the most important thing to adjust *only once* per experiment.

### 2. Group size

- Larger groups give a less noisy baseline and fewer groups with all-identical rewards (Chapter 3); they cost proportionally more inference.
- The table below shows the share of groups that give **any** signal when rewards are binary (0/1) and the model's success rate is `p`. It comes from `1 − p^G − (1−p)^G`, computed with a script.

| Success rate `p` | G = 4 | G = 8 | G = 16 | G = 18 | G = 32 |
|---|---|---|---|---|---|
| 0.05 | 18.5% | 33.7% | 56.0% | 60.3% | 80.6% |
| 0.10 | 34.4% | 57.0% | 81.5% | 85.0% | 96.6% |
| 0.30 | 75.2% | 94.2% | 99.7% | 99.8% | 100.0% |
| 0.50 | 87.5% | 99.2% | 100.0% | 100.0% | 100.0% |
| 0.80 | 58.9% | 83.2% | 97.2% | 98.2% | 99.9% |
| 0.95 | 18.5% | 33.7% | 56.0% | 60.3% | 80.6% |

Two lessons. First, **task difficulty beats group size**: at `p = 0.05`, even G = 32 leaves about one group in five dead, whereas at `p = 0.3` even G = 8 gives 94% usable groups. That agrees with the ART FAQ's advice that the model should already succeed on the task about **30%** of the time. Second, **graded rewards change this picture**: with partial credit (as in the 2048 reward), almost any group has some variation, so the table is a worst case for pass/fail rewards.

### 3. Scenarios per step

- More scenarios per step means more *diverse* data in each update, so the update is less dominated by the quirks of one task. The 2048 notebook uses a single group per step, which suits a game with a random start but would be thin for an agent that must generalize across many questions.
- The cost scales with `scenarios × group_size`:

| Scenarios | Group size | Trajectories per step | Avg. turns | Approx. model calls per step |
|---|---|---|---|---|
| 1 | 18 | 18 | 30 | 540 |
| 6 | 8 | 48 | 5 | 240 |
| 16 | 8 | 128 | 6 | 768 |
| 32 | 16 | 512 | 6 | 3,072 |

(The turn counts are made-up examples; use your own agent's numbers.)

### 4. Number of steps

The docs give no recommended number. The docs' client example uses 50 and the 2048 notebook uses 20, and the quick start says to expect visible progress in the first 20-30 steps. Treat the number of steps as **"until the held-out metric flattens"** (Chapter 25), not as a fixed budget.

### 5. KL penalty (`kl_penalty_coef`)

Off by default (`0.0`). Turn it on if training drifts into odd behavior and you want to keep the model closer to a reference. Per the docstring, it works by **giving tokens that diverge more from the reference smaller advantages**, which is a different mechanism from adding a KL term to the loss, so don't assume textbook intuition transfers exactly. Start small and change nothing else.

### 6. Everything else

Leave `epsilon`, `importance_sampling_level`, `advantage_balance` and the rest at their defaults until you have evidence that you need them. If you do change them, change one, run, and read the metrics.

---

## 6. A step can advance without learning

This is the most important practical detail in this chapter, and it comes from `LocalBackend._train_model`:

> If there is no usable data (for example, **all rewards in a group are equal**), it **skips training**, but still **advances the step** by copying the current checkpoint to the next step number, then yields zeroed metrics.

Consequences:

- **The step counter is not a progress measure.** Step 40 might include several steps where nothing was learned.
- A run full of dead groups can look healthy in the logs (steps ticking up, no errors) while the model never changes.
- The metric that exposes this is **`data/step_num_groups_trainable`** from Chapter 7: it should be close to the number of groups you submitted. If it is often zero or far below `data/step_num_groups_submitted`, your tasks are too hard, too easy, or your reward isn't discriminating.
- Another useful check is **`train/reward_std_dev`**: values near zero point the same way.

This is also a good reason to measure `p` for your task *before* spending GPU time: run your untrained model for a few dozen rollouts and see how often it succeeds.

### A related trap: missing log-probabilities

By default (`allow_training_without_logprobs=False`), training **stops** if there are no assistant log-probabilities. This agrees with Chapter 7's advice to append the model's `Choice` objects. If you rebuild assistant messages as plain dictionaries, the log-probabilities are lost. That is my inference about the likeliest cause, not something the docstring states, but if you hit this error, check that first, before enabling the flag.

---

## 7. A checking helper

Because the constraints above are scattered across docstrings, here is a small validator that encodes the ones I read. It checks the arguments **before** you spend a rollout phase on them. I ran it against a handful of cases; it has **not** been tested against a real ART install, and it encodes only what the source said on the day I read it.

```python
def check_train_kwargs(kwargs: dict, backend: str = "local") -> list[str]:
    """Return problems found in kwargs for backend.train(), per the constraints in ART's source."""
    problems = []
    loss = kwargs.get("loss_fn")
    if loss is not None and loss not in ("cispo", "ppo"):
        problems.append(f"loss_fn must be 'cispo' or 'ppo', got {loss!r}")
    for name in ("loss_fn_config", "adam_params"):
        if kwargs.get(name) is not None:
            problems.append(f"{name} must be None (both backends raise otherwise)")
    ref, lag = kwargs.get("kl_penalty_reference_step"), kwargs.get("kl_penalty_step_lag")
    if ref is not None and ref < 0:
        problems.append("kl_penalty_reference_step must be >= 0")
    if lag is not None and lag < 1:
        problems.append("kl_penalty_step_lag must be >= 1")
    if ref is not None and lag is not None:
        problems.append("kl_penalty_step_lag and kl_penalty_reference_step are mutually exclusive")
    bal = kwargs.get("advantage_balance", 0.0)
    if not -1.0 <= bal <= 1.0:
        problems.append("advantage_balance is documented as [-1, 1] (the code does not enforce it)")
    if kwargs.get("learning_rate", 5e-6) <= 0:
        problems.append("learning_rate must be positive")
    if backend == "serverless" and "optimizer_save_interval" in kwargs:
        problems.append("optimizer_save_interval is accepted but ignored on serverless")
    return problems
```

Output on six test cases:

```
ok                   -> no problems
bad loss             -> ["loss_fn must be 'cispo' or 'ppo', got 'grpo'"]
both kl refs         -> ['kl_penalty_step_lag and kl_penalty_reference_step are mutually exclusive']
bad balance          -> ['advantage_balance is documented as [-1, 1] (the code does not enforce it)']
serverless ignored   -> ['optimizer_save_interval is accepted but ignored on serverless']
adam params          -> ['adam_params must be None (both backends raise otherwise)']
```

Note the "bad loss" case: `"grpo"` is **not** a valid `loss_fn` even though ART is described as a GRPO trainer. The name of the algorithm family and the name of the loss argument are different things.

---

## 8. How to tune without fooling yourself

Reinforcement learning runs are noisy, so a sloppy tuning process produces confident wrong conclusions. This section is general RL practice, not ART documentation.

1. **Fix a baseline first.** Run the defaults (or the notebook's values) and keep its curves.
2. **Change one thing at a time.** If you change learning rate and group size together, you can't say which one mattered.
3. **Use more than one seed or run when a decision depends on it.** The toy example in Chapter 2 showed how much variation seeds introduce.
4. **Judge on a held-out set**, not only on training reward (Chapters 18 and 25).
5. **Read actual rollouts** before and after a change.
6. **Write down every run**: date, ART version, base model, loop settings, `train` arguments, and the curves. Chapter 5's setup log is the right place.

### Symptoms and first guesses

These are starting hypotheses to test, not rules.

| Symptom | First things to check |
|---|---|
| Reward flat, `groups_trainable` low | Success rate too low or too high (easier or harder tasks); reward not discriminating; larger group |
| Reward flat, `groups_trainable` healthy | Learning rate too low; too few steps; reward not tied to the behavior you want |
| Reward rises, then collapses | Learning rate too high; consider a smaller one or a KL penalty |
| Reward very noisy step to step | Small group or few scenarios per step; check the reward's own noise |
| Reward rises but real quality doesn't | Reward hacking (Chapter 12); inspect rollouts and held-out results |
| Training stops with a log-probability error | Assistant messages appended as dicts instead of `Choice` objects (Section 6) |
| Memory errors on a local GPU | Long sequences (see `packed_sequence_length`), too many concurrent rollouts, model too large (Chapter 8) |

---

## 9. Common mistakes

| Mistake | Better |
|---|---|
| Treating the step counter as progress | Watch `groups_trainable` and reward trends |
| Changing several settings at once | One change per run |
| Assuming serverless and local defaults match | Check each backend's signature |
| Passing `loss_fn="grpo"` | Use `"cispo"` or `"ppo"` |
| Passing `loss_fn_config` or `adam_params` | They must be `None` |
| Switching on experimental flags "to see what happens" | Read the source first; leave them off |
| Copying 2048's group of 18 for a very different task | Choose group size from your task's success rate and budget |
| Never measuring the untrained model's success rate | Do it before the first training step |
| Tuning to training reward only | Hold out scenarios for evaluation |

---

## 10. Exercises

**Exercise 1: Classify the knobs.**
For each, say whether it lives in your loop or in `backend.train`: group size, learning rate, number of steps, `kl_penalty_coef`, max tokens per completion, scenarios per step, `loss_fn`.

<details>
<summary>Answer</summary>
Loop: group size, number of steps, max tokens per completion (inside your rollout), scenarios per step. `backend.train`: learning rate, `kl_penalty_coef`, `loss_fn`.
</details>

**Exercise 2: Usable groups.**
Your untrained model solves a task about 10% of the time with pass/fail rewards. Using the table in Section 5, what share of groups are usable at G = 8? At G = 16? What would you change first?

<details>
<summary>Answer</summary>
About 57% at G = 8 and about 81.5% at G = 16. Doubling the group size helps but doubles inference cost per scenario; the cheaper first move is often a warm-up (Chapter 22) or an easier task mix that raises `p`, or partial-credit rewards so groups have variation.
</details>

**Exercise 3: Predict the gradient.**
For a token with `A = −1` and `r = 3.0`, what gradient multiplier do PPO (ε = 0.2) and CISPO (ε_high = 5.0) give? What about `r = 8.0`?

<details>
<summary>Answer</summary>
`r = 3.0`: PPO −3.00, CISPO −3.00. `r = 8.0`: PPO −8.00 (unclipped branch), CISPO −5.00 (capped at ε_high).
</details>

**Exercise 4: Spot the dead run.**
A run's logs show the step counter going from 10 to 30 and no errors, but `train/reward` is flat and `data/step_num_groups_trainable` is 0 on most steps. What is happening, and what do you do?

<details>
<summary>Answer</summary>
Most groups have identical rewards, so `LocalBackend` skips training but still advances the step (copying the checkpoint). Measure the model's success rate on the task and adjust the task mix, the reward (partial credit) or the group size; consider an SFT warm-up.
</details>

**Exercise 5: Validate your own config.**
Add three more rules to `check_train_kwargs` (for example: `kl_penalty_coef` must not be negative; warn if `learning_rate` is above `1e-4`; warn if `scale_rewards` is `False` while `normalize_advantages` is `True`). Test each with a failing and a passing case. Note which of your rules come from the source and which are your own judgment.

**Exercise 6: One-variable experiment plan.**
Using your project from Chapter 1, write a plan for three runs that change only the learning rate (for example, `5e-6`, `1e-5`, `2e-5`). State what you'll record, how many steps each gets, and what result would make you pick one.

**Exercise 7: Budget it.**
For your project, choose scenarios per step, group size and average turns, and compute trajectories and model calls per step. If one model call costs a fraction of a second on your backend, what is the wall-clock time of the rollout phase if everything ran sequentially, and what would you need in order for concurrency to bring it down?

---

## 11. Chapter recap

- Settings live in two places: **your loop** (group size, scenarios per step, number of steps, rollout behavior) and **`backend.train(...)`** (learning rate, loss, KL, clipping).
- `train` does not log; **you call `model.log(...)`**.
- `LocalBackend.train` defaults to **`learning_rate=5e-6`**, **`loss_fn="cispo"`**, **`scale_rewards=True`** (group-std scaling), **`kl_penalty_coef=0.0`** and **`save_checkpoint=True`**. Valid `loss_fn` values are `"cispo"` and `"ppo"`; `loss_fn_config` and `adam_params` must be `None`.
- **CISPO** caps and detaches the importance weight so that every token keeps a gradient, where PPO-style clipping zeroes it outside the clip range. Don't change `loss_fn` casually.
- **Serverless differs**: `loss_fn` defaults to `None`, `optimizer_save_interval` is ignored, and a checkpoint is always saved.
- For pass/fail rewards, usable groups depend far more on the success rate than on group size. The docs' own rule of thumb is that the model should already succeed about **30%** of the time.
- **A step can advance with no learning** when every group has identical rewards. Check `data/step_num_groups_trainable` and `train/reward_std_dev`.
- Tune **one thing at a time**, judge on held-out data, and read real rollouts.

## Key terms

| Term | Meaning |
|---|---|
| Group size | Rollouts per scenario in a `TrajectoryGroup` |
| Scenarios per step | Number of groups gathered before each `backend.train` call |
| `loss_fn` | The RL loss: `"cispo"` (default locally) or `"ppo"` |
| CISPO | Loss that caps and detaches the importance weight instead of clipping tokens out |
| Importance ratio | New-policy probability divided by old-policy probability for a token |
| `scale_rewards` | Divide rewards by their group standard deviation |
| `advantage_balance` | Weight between negative and positive advantages, in `[-1, 1]` |
| `kl_penalty_coef` | Strength of the KL-based advantage adjustment (0 = off) |
| Reference model | What KL is measured against: base model by default, or a chosen step or adapter |
| Trainable group | A group with enough reward variation to produce a gradient |
| `TrainResult` | What `train` returns: the new step and metrics, plus a checkpoint path or artifact name |

## Further reading

- ART source (read these directly): `src/art/types.py`, `src/art/dev/train.py`, `src/art/local/backend.py`, `src/art/serverless/backend.py` at https://github.com/OpenPipe/ART
- Tracking metrics: https://art.openpipe.ai/features/tracking-metrics
- CISPO (third-party explanation): https://swift.readthedocs.io/en/v4.4/Instruction/GRPO/AdvancedResearch/CISPO.html
- MiniMax-M1 paper, where CISPO is proposed: https://arxiv.org/pdf/2506.13585
- ART FAQ (cost and feasibility): https://art.openpipe.ai/getting-started/faq/

---

**Next:** [Chapter 10: Metrics and Observability](chapter-10-metrics-and-observability.md) covers the logged metrics in detail (reward, loss, entropy, KL, gradient norm, timing and cost), W&B and Langfuse, reading reward curves, and a checklist for debugging stalled runs.
