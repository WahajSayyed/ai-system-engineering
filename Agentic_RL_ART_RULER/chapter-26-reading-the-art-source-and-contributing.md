# Chapter 26: Reading the ART Source and Contributing

**Part 6: Production | Level: Advanced | Estimated time: 120-150 minutes**

---

## Learning objectives

By the end of this chapter you will be able to:

1. Find your way around the ART repository and say which ~10% of it the rest of this course has been using.
2. Trace one `backend.train(...)` call from your script to the LoRA that vLLM serves next, naming the file and function at each hop.
3. Read ART's real advantage computation and loss, and say where they differ from the textbook versions in Chapters 3 and 9.
4. Read a bug-fix commit and its tests as a specification, using the zero-variance fix (#1118) as the worked case.
5. Check a claim about ART against the source mechanically (with `ast`, `git` and `grep`) instead of trusting a docs page, a blog post or this course.
6. Set up, check and submit a small contribution the way the repository asks for it.

Prerequisites: Chapters 3, 4, 7, 8 and 9. You do not need a GPU. You do need `git` and Python 3.

---

## 0. How this chapter was built, and what it is not

Most of this course was written from docs pages and notebook summaries, and each chapter said so. **This chapter is different: I cloned the repository and read the source.**

| | |
|---|---|
| Repository | `github.com/OpenPipe/ART`, `main` at commit `c7dda22` (12 October 2026) |
| Version string | `pyproject.toml` says `0.5.20`. The newest release tag I could list was **`v0.5.19`** (13 August 2026). I also checked that tag out and compared |
| History | 223 commits, 13 August to 12 October 2026, fetched with `git fetch --depth` |
| What I read | The path a training step takes (Sections 3-4): `local/backend.py`, `_backend_training.py`, `preprocessing/tokenize.py` and `pack.py`, `loss.py`, `unsloth/service.py` (all of it) and `unsloth/train.py` (its outline only), `rewards/ruler.py`, `gather.py`, the `Trajectory` class, `model.py`'s `delete_checkpoints`, the signature of `ServerlessBackend.train`, `CONTRIBUTING.md`, `CLAUDE.md`, the CI config, and one test file in full |
| What I did **not** read | The Megatron code (about 46% of `src/art`), `trainer_rank`, `distributed`, the Tinker backends, `unsloth/train.py`'s training loop body, `ServerlessBackend`'s `_train_model`, how the vLLM runtime package gets installed, and the GitHub issue tracker (the session had no API access to the repository's issues, and I did not request it) |
| What I did **not** do | Install ART, run its tests, run any training, or open a pull request. PyPI was unreachable from the environment I work in, and there is no GPU |

Everything labelled "lab" below is static analysis of source files using only the Python standard library. Nothing from the repository is imported or executed. The one place the lab *replays* arithmetic (Part F, Sections 3.3 and 5) says so.

> **Two limits to keep in mind.** First, this is one snapshot of a project that merged about 3.7 commits a day over those two months. Second, "I found no reader of X" means my searches found none, not that none exists. Where a conclusion depends on that, I say how I searched.

---

## 1. Why read the source, and which source

The docs tell you what the authors intend. The source tells you what happens. In this course the two disagreed often enough (Chapters 4, 8 and 9 each flagged drift) that reading the source is a normal skill, not an exotic one.

A rule that matters more than any technique here: **read the version you run.** Section 6 shows a bug that existed in the `v0.5.19` release and was fixed on `main` seven weeks later. If you read `main` while running a release, you will "see" behavior your install does not have, and the reverse.

```bash
# What you have installed, and where it came from:
pip show openpipe-art            # version, location
git clone https://github.com/OpenPipe/ART.git && cd ART
git tag --sort=-v:refname | head # releases you can check out
git checkout v0.5.19             # or whichever tag matches your install
```

If your installed version has no matching tag (this happens: I could not tell whether `0.5.20` has been released), read the installed files directly in `site-packages/art/` instead. They are the ground truth for your run.

---

## 2. A map of the repository

```
ART/
├── src/
│   ├── art/                 the library (about 157,000 lines of Python)
│   ├── art_inference/       small dependency-free inference helpers, shipped in the same wheel
│   └── mp_actors/           moves an object into a child process (used for the model service)
├── vllm_runtime/            a separate package that runs vLLM (Section 2.2)
├── megatron_runtime/        a separate environment for the Megatron backend
├── docs/                    Mintlify site source (.mdx files, docs.json sidebar)
├── examples/  dev/          example projects, and the maintainers' experiments and benchmarks
├── tests/                   unit/ (157 files at this commit), integration/, acceptance/
├── docker/  scripts/  .github/workflows/   images, CI and release automation
└── CONTRIBUTING.md  CLAUDE.md  AGENT.md    how to work on the repo (Section 8)
```

### 2.1 Inside `src/art`: where the lines are

The lab (Section 7, Part A) counted lines per subpackage:

| Subpackage | Lines | Share | What it is |
|---|---|---|---|
| `megatron/` | 72,620 | 46% | The Megatron backend: distributed training for large and mixture-of-experts models |
| `trainer_rank/` | 21,704 | 14% | Planning and memory/cost modeling for that distributed trainer |
| `trajectories/` | 17,457 | 11% | The `Trajectory` / `TrajectoryGroup` classes, history, tokenization, capture |
| `distributed/` | 10,302 | 7% | Multi-process runtime and data plane |
| top-level modules | 7,431 | 5% | `model.py`, `loss.py`, `gather.py`, `metrics.py`, ... |
| `utils/`, `pipeline_trainer/`, `preprocessing/`, `local/`, `pipeline_tuner/` | 5,966 / 3,564 / 3,257 / 2,553 / 2,343 | 1-4% each | |

The path this course has used (top-level modules, `local/`, `unsloth/`, `preprocessing/`, `serverless/`) is about **16,400 lines, 10% of the package.** The rest serves larger models and larger clusters. That is why the repository looks intimidating and why you can ignore most of it.

### 2.2 Three architecture facts that surprised me

**`import art` does not import the GPU stack.** The lab walked every import that runs when `art/__init__.py` loads (51 modules). Among the heavy packages, `transformers` is imported inside a `try/except`, and `unsloth` only if the environment variable `IMPORT_UNSLOTH` is `1`. `torch` is not reached eagerly at all. That is the mechanical reason the serverless install is "just `pip install openpipe-art`" (Chapter 5): the client really is light. `LocalBackend._get_service` sets `IMPORT_UNSLOTH=1` before it starts the model service, so the heavy import happens in the process that needs it.

**The local trainer runs in a child process.** In `_get_service`, unless you are in dedicated mode or passed `in_process=True`, the service object is wrapped by `move_to_child_process` (from `src/mp_actors`). This is the reason `LocalBackend(in_process=False)` can outlive a notebook cell, and why `close()` is a real operation (Chapter 4).

**vLLM is not a Python dependency of ART.** It does not appear in any extra in `pyproject.toml`. `vllm_runtime.py` defines constants such as `RUNTIME_PACKAGE = "art-vllm-runtime"` and `RUNTIME_SERVER = "art-vllm-runtime-server"`, and `UnslothService._start_vllm_subprocess` launches it as a managed subprocess, talking to it over HTTP. The `vllm_runtime/` folder holds that package. I did not read how it is installed on first use (`hatch_build.py`, `setup.sh`), so treat the mechanism as unexamined.

---

## 3. One training step, traced through the source

Here is the whole path for `await backend.train(model, groups, learning_rate=...)` on `LocalBackend` with the default Unsloth service. Function names are exact. Line numbers are approximate and will drift.

```
your script
  │  groups = await art.gather_trajectory_groups(...)          gather.py
  │  result = await backend.train(model, groups, ...)
  ▼
LocalBackend.train                                              local/backend.py  ~L1283
  │  validate: loss_fn in {"cispo","ppo"}; loss_fn_config/adam_params must be None
  │  normalize_advantages=False  ->  scale_rewards=False
  │  kl_penalty_reference_step -> checkpoint dir path
  │  build_rl_train_configs(...)                                _backend_training.py
  │      -> TrainConfig (small, public)  +  dev TrainConfig (dict of the rest)
  ▼
LocalBackend._train_model                                       local/backend.py  ~L1576
  │  service = await self._get_service(model)                   (UnslothService, usually in a child process)
  │  batch = await self._prepare_training_batch(...)
  │      └─ _get_packed_tensors
  │            tokenize_trajectory_groups   -> advantages       preprocessing/tokenize.py
  │            packed_tensors_from_tokenized_results            preprocessing/pack.py
  │  batch is None?  -> "Skipping tuning ...": copy checkpoint to step+1, yield zeroed metrics
  ▼
LocalBackend._stream_prepared_training
  │  packed_tensors_to_dir(...)   tensors written under <model dir>/tensors
  │  service.train(disk_tensors, config, dev_config)
  ▼
UnslothService.train -> _train_shared  or  _train_dedicated     unsloth/service.py  ~L590
  │  shared:    sleep vLLM -> trainer to GPU -> run_unsloth_rl_training
  │             -> save_checkpoint -> trainer to CPU -> wake vLLM
  │  dedicated: run_unsloth_rl_training -> save_checkpoint        (vLLM never sleeps)
  │  then:      _load_rollout_lora_for_step(new_checkpoint, new_step)
  ▼
run_unsloth_rl_training  ->  compute_loss  ->  loss.loss_fn     unsloth/train.py, loss.py
  ▼
back in LocalBackend.train:
     aggregate_rl_training_metrics(...)  ->  LocalTrainResult(step, metrics, checkpoint_path)
```

Four of these hops deserve a closer look.

### 3.1 `LocalBackend.train`: what it validates and what it silently reshapes

It is mostly argument handling. Three details are easy to miss.

```python
if loss_fn_config is not None:
    raise ValueError("LocalBackend requires loss_fn_config=None.")
if not normalize_advantages:
    scale_rewards = False
if adam_params is not None:
    raise ValueError("LocalBackend requires adam_params=None.")
```

- `loss_fn_config` and `adam_params` exist in the signature so the local and serverless backends share a shape, but the local backend refuses any value (Chapter 9, Section 3).
- `normalize_advantages=False` is just another way to write `scale_rewards=False`.
- `kl_penalty_reference_step` is turned into a checkpoint path before the trainer ever sees it.

It also returns `LocalTrainResult(step=..., metrics=..., checkpoint_path=...)`, where `checkpoint_path` is `None` if the directory does not exist after training.

### 3.2 `tokenize_trajectory_groups`: where advantages are born

This is the real group-relative advantage, from `preprocessing/tokenize.py` on `main`:

```python
zero_variance = rewards_have_zero_variance([t.reward for t in group])
reward_mean = sum(t.reward for t in group) / len(group)
reward_std = 0.0
if not zero_variance:
    reward_std = math.sqrt(
        sum((t.reward - reward_mean) ** 2 for t in group) / len(group)
    )
for trajectory in group:
    advantage = 0.0 if zero_variance else trajectory.reward - reward_mean
    if scale_rewards:
        advantage /= reward_std + 1e-6
    if advantage == 0 and drop_zero_advantage_trajectories:
        continue
```

Compared with Chapter 3's `grpo_adv`:

| | Chapter 3 | The source |
|---|---|---|
| Std | population (divide by G) | **population (divide by `len(group)`)**, same |
| Epsilon | `1e-8` | **`1e-6`**, added to the std |
| All-equal group | advantages come out 0 | explicitly forced to `0.0` using a tolerance of `1e-12` (`utils/grpo.py`) |
| A trajectory exactly at the mean | kept, with advantage 0 | **dropped** (`drop_zero_advantage_trajectories=True`); it contributes nothing to training |

The third and fourth rows matter in practice. A trajectory whose reward equals the group mean is not "neutral training data"; it is removed. That is harmless statistically, but it explains why the number of trajectories that reach the trainer can be smaller than `scenarios x group_size` even with no failures.

### 3.3 `pack.py`: a second normalization you will not find in Chapter 3 or 9

After tokenizing, `prefix_tree_pack` turns the results into tensors. Besides packing sequences (sharing common prompt prefixes in a tree so the same tokens are not computed twice, which the metrics report as `prefix_tree/compression_ratio`), it does this to the advantages:

```python
# optional skew between positive and negative advantages
if advantage_balance > 0.0:
    advantages = where(adv > 0, adv, adv * (1 - advantage_balance))
elif advantage_balance < 0.0:
    advantages = where(adv < 0, adv, adv * (1 + advantage_balance))
# then: rescale so the mean weighted |advantage| over assistant tokens is 1
advantages_mean = (advantages[mask].abs() * weights[mask]).mean()
if advantages_mean > 0:
    advantages[mask] /= advantages_mean
```

(Simplified from tensor code; the real code is in `prefix_tree_pack`.) In words: **the advantages of the whole packed batch are divided by their own mean absolute value**, token-weighted. The weights themselves are first normalized to mean 1.

This has consequences, each of which the lab replays (Section 6):

- **The overall scale of your reward does not matter.** Multiply every reward by 10 with `scale_rewards=False` and the advantages the loss sees are identical.
- **`scale_rewards` decides who gets the weight, not how big the step is.** With `False`, a group with a wide reward spread gets more of the fixed "advantage budget" than a group with a narrow spread; with `True`, every group with any spread counts equally. In the lab: wide-spread group at ±1.67 against narrow-spread group at ±0.33 without scaling, both ±1.0 with it.
- **Trajectories left in the batch with near-zero advantage dilute the others**, because they count in that mean. This is exactly what the #1118 bug did (Section 6).

> **Reading caveat.** This is my reading of the code with token weights and sequence lengths simplified. I did not run the packer. Treat "the overall scale of your reward does not matter" as a conclusion from the source that you can test with a one-line change and the metric `train/reward_std_dev` unchanged but the loss behavior identical.

### 3.4 `UnslothService`: how a new checkpoint reaches inference

The two training modes are short enough to read whole. Shared mode, from `unsloth/service.py`:

```python
async def _train_shared(self, disk_packed_tensors, config, _config, verbose=False):
    await self._sleep_runtime()          # put vLLM to sleep, freeing GPU memory
    gc_and_empty_cuda_cache()
    self._state.reload_to_gpu()          # bring the trainer's weights onto the GPU
    async for result in run_unsloth_rl_training(...):
        yield result
    checkpoint_dir = save_checkpoint(trainer=self._state.trainer, ...)
    self._state.offload_to_cpu()
    gc_and_empty_cuda_cache()
    await asyncio.sleep(0.5)
    await self._wake_runtime()           # wake vLLM
    new_step = int(os.path.basename(checkpoint_dir))
    await self._load_rollout_lora_for_step(checkpoint_dir, new_step)
    self._latest_step = new_step
```

Chapter 8's description of shared mode ("inference pauses during training; the backend switches GPU memory") is exactly this: **vLLM is put to sleep, the trainer's weights move onto the GPU, training runs, the weights move back to CPU, vLLM wakes, and the new LoRA is loaded.** `_train_dedicated` is the same without the sleep/wake and offload steps, because vLLM stays on its own GPU.

The final hop is an HTTP call. `_reload_adapter` posts to the vLLM runtime's `/v1/load_lora_adapter` endpoint with a `lora_name` of `<model name>@<step>` and the checkpoint path, adding `"load_inplace": True` when the server reports that capability. `_latest_step` and the set of loaded steps are bookkeeping on the Python side.

Two more details:

- `save_checkpoint` first deletes any extra PEFT adapters that were attached for KL or reference log-probability computation, so only the active adapter is saved. It then writes to the *next* step's directory under `checkpoints/`.
- The service also has `acquire_exact_adapter` / `release_exact_adapter` and a `rollout_weight_update_mode` of `"step_lora"` or `"in_flight_lora"`. I read their signatures but not their use, so Chapter 8's "in-flight requests keep their adapter" statement is consistent with what I saw but is not something I traced.

### 3.5 `loss_fn`: PPO and CISPO, with the real defaults

`loss.py` is 418 lines and worth reading end to end. The core, from `loss_fn`:

```python
if ppo:
    epsilon_default = 0.2
    epsilon_high_default = None
else:
    epsilon_default = 1.0
    epsilon_high_default = 4.0
...
if ppo:
    policy_loss = -torch.min(
        prob_ratio * advantages,
        torch.clip(prob_ratio, 1 - epsilon, 1 + epsilon_high) * advantages,
    )
else:
    # Modified REINFORCE or Clipped IS-weight Policy Optimization (CISPO)
    policy_loss = -(
        torch.clip(prob_ratio.detach(), 1 - epsilon, 1 + epsilon_high)
        * advantages
        * new_logprobs
    )
```

This settles two things Chapter 9 left open:

- **The CISPO defaults are `epsilon=1.0` and `epsilon_high=4.0`**, so the importance weight is clipped to **[0, 5]**. The lower bound is 0, and a ratio is never negative, so in practice only the *upper* cap at 5 ever bites. Chapter 9's table used an illustrative `epsilon_high = 5.0` and treated it as the cap itself; the real parameter is 4.0 and the cap is `1 + 4.0 = 5`. The cap value, and so Chapter 9's numbers, stand; only the parameter's meaning was slightly off (it is added to 1, not the cap).
- **The PPO branch is the textbook `min(...)` with epsilon 0.2.**

Other things visible in the same function: the log-ratio is clamped before exponentiation (`±20`, or `±10` in fp16), "missing or non-finite old logprobs" are treated as if sampled under the current policy, and the KL penalty is an **advantage adjustment**, `advantages + coef * (avg_kl - kl_per_token)`, not a term added to the loss. That matches the docstring Chapter 9 quoted.

---

## 4. The rest of the client: what else you can verify

### 4.1 `Trajectory` has changed shape

Chapter 7's field list came from a docs snippet. The class on `main` (in `trajectories/__init__.py`, 2,023 lines) is a pydantic model, and the lab found a mismatch:

```python
class Trajectory(_CompactModel):
    exchanges: TrajectoryExchanges = ...
    messages_and_choices: MessagesAndChoices = ...
    tools: Tools | None = None
    additional_histories: list[LegacyHistory] = ...
    reward: float = 0.0                        # <- Chapter 7 said `float | None = None`
    initial_policy_version: int | None = None
    final_policy_version: int | None = None
    metrics: dict[str, float | int | bool] = ...
    metadata: dict[str, MetadataValue] = ...
    logs: list[str] = ...
```

**Correction to Chapter 7:** `reward` defaults to **`0.0`**, not `None`. A rollout that forgets to set a reward on some code path does not fail; it silently reports 0. If every trajectory in a group does that, the group has zero variance and is skipped (Chapter 9, Section 6). That is a quiet failure, so unit-test that every return path sets `reward` (Chapter 7, Section 8). The same check fails on the `v0.5.19` tag, so this was never true of the versions I looked at; the docs snippet was wrong or stale.

New in this checkout, and not covered by this course:

- `exchanges`: an alternative representation of a run as recorded API exchanges (chat completions, completions, responses, messages). A validator forbids using `exchanges` together with `messages_and_choices`, `tools` or `additional_histories`.
- `art.trajectory(...)`, `art.trajectory_group(...)`, `art.current_trajectory()`, `art.no_capture()` and `art.yield_trajectory(...)` are exported from `art/__init__.py`. Their names suggest capturing a trajectory from calls made inside a scope, but **I did not read `_scope.py`**, so I cannot tell you how they behave. If you plan to use them, read it first.
- `Trajectory.log(message)` appends to `logs`. RULER uses this for its explanation (Section 4.2).

### 4.2 RULER, read at last

Chapters 14-17 described RULER from its docs page, and several statements were marked unverified. `rewards/ruler.py` is 433 lines. The lab checks these mechanically (Section 7, Part E):

| Earlier statement | What the source shows |
|---|---|
| "A custom rubric probably *replaces* the default" (Ch. 16, unverified) | **Confirmed.** `DEFAULT_RUBRIC` is referenced only as a default parameter value (three places). The judge prompt interpolates `{rubric}` once, so if you pass your own, the default text is gone. Write a rubric that stands alone |
| RULER shares the common prefix to save tokens | The longest prefix of *identical messages* common to **all** trajectories is serialized once in `<context>`; each trajectory then follows as `<trajectory id="N">` with its own tail |
| Identical trajectories | If every trajectory is the same, only one is sent, and the score is copied to all (the code prints a warning about "absolute scoring") |
| The judge sees the tools | `ruler_score_group` passes the first history's `tools` to `ruler`, which includes them in an `<available_tools>` block |
| `additional_histories` raises, and `swallow_exceptions` does not cover it | **Confirmed.** The `ValueError("Additional histories are not supported by RULER yet.")` is raised at line 377, *before* the `try:` that starts at line 401 |
| Rewards are replaced by position | `zip(new_trajectories, scores)` sets `traj.reward = score.score`, stores the old reward in `metrics["independent_reward"]`, the new one in `metrics["ruler_score"]`, and appends the judge's explanation with `traj.log(...)` |
| (new on `main`) | The judge is asked again, once, if its answer has missing, duplicate or unexpected trajectory ids (`_STRUCTURAL_ATTEMPTS = 2`). **This is not in `v0.5.19`.** Beyond that, a bad structure raises |

Two more things you can read there: the judge is called through LiteLLM with `response_format=Response` (a pydantic schema) and `caching=False`, and `_record_ruler_cost` records the judge's cost under the key `judge/ruler` in the active `MetricsBuilder`, when the judge's provider and pricing are known (it silently does nothing for custom or local models without pricing). That is the judge-cost accounting Chapter 10 asked you to watch.

### 4.3 Small things worth knowing

- **`delete_checkpoints`** (in `model.py`) ranks steps by the *mean* of the chosen metric per step and keeps the step with the **highest** value, plus the latest. If you pass a lower-is-better metric (a loss, an error rate) it keeps the *worst* checkpoint. If `history.jsonl` is missing or the column does not exist, it prints a message and keeps only the latest.
- **A stale comment.** `_train_model`'s skip path says "Still advance the step by renaming the checkpoint directory", but the code copies it (`shutil.copytree` in `_advance_skipped_step`, with rollback if registering the copy fails). The same comment and a copy exist in `v0.5.19`. Comments are the first thing to drift; trust the code.
- **Same argument, different default.** The lab compared the shared keyword arguments of `LocalBackend.train`, `ServerlessBackend.train` and `PipelineTrainer.__init__`: `learning_rate` is `5e-6`, `5e-6` and **`1e-5`**; `loss_fn` is `"cispo"`, **`None`** and `"cispo"`; `kl_penalty_source` is `"current_learner"` locally and `None` on serverless. Chapter 9 warned that the backends differ; here is a list you can regenerate.
- **Arguments that nothing on the Unsloth path reads.** The lab searched for each `LocalBackend.train` argument across the Unsloth path, `loss.py`, `preprocessing/` and the rest of `local/backend.py`. Seven found no reader: `loss_fn_config` and `adam_params` (they only raise), `normalize_advantages` (aliased to `scale_rewards`), `kl_penalty_reference_step` (turned into a path), and three that only the Megatron code reads: **`scale_learning_rate_by_reward_std_dev`, `optimizer_save_interval` and `final_training_step`**. I confirmed the last three with a plain `grep`: they are stored in the config and read in `megatron/`. So on the default local backend, setting them appears to have no effect. This is a finding about *this checkout*; check yours before relying on it.

---

## 5. Reading a bug fix: the zero-variance commit

The best way to learn how a system really works is to read the commits that repaired it. Here is the method, applied to one commit.

```bash
git log --oneline -S"rewards_have_zero_variance"   # which commits added or removed this name
git show 9ff5329 --stat                            # what changed, and where
git show 9ff5329 -- src/art/preprocessing/pack.py  # read the diff
sed -n 1,160p tests/unit/test_grpo_zero_variance.py  # the tests state the intended behavior
```

**Commit #1118, "fix: skip zero-variance GRPO updates" (10 October 2026).** The commit message has no body, so the intent has to come from the diff and its tests:

- A new 8-line module, `utils/grpo.py`, defines "zero variance" as: one trajectory or fewer, or every reward within `1e-12` of the first.
- `tokenize.py` uses it to force every advantage to exactly `0.0`.
- `pack.py` stops dividing by a mean that can be zero: both the weight normalization and the advantage normalization now guard with `if ... > 0`. Before, they divided unconditionally.
- `LocalBackend._get_packed_tensors` returns `None` (skip the step) when no token has a non-zero weighted advantage.
- 397 lines of tests (`tests/unit/test_grpo_zero_variance.py`), including these cases: `[0.1]*3`, `[7e199]*5`, `[0.1, 0.1+5e-13, 0.1-5e-13]` (all "zero variance"), `[0.0, 2e-12, -2e-12]` (a real, tiny variance that must *not* be zeroed), and a test named `test_zero_weight_denominators_are_finite`.

The test list is the specification: **ties within 1e-12 are ties; tiny but real differences are not.**

### What the old code would have done: a replay

I inferred the problem from the diff and replayed the old arithmetic. The old `tokenize` computed `advantage = reward - mean` and divided by `std + 1e-6`; the old `pack` divided the advantages by their weighted mean absolute value with no guard. Python's floating point does this for a group of three trajectories that all score 0.1:

```
old advantages  [-1.388e-11, -1.388e-11, -1.388e-11]    dropped by `advantage == 0`? False
after pack.py rescale (mean|A| -> 1): [-1.0, -1.0, -1.0]
new advantages  [0.0, 0.0, 0.0]                         dropped? True
```

`0.1 + 0.1 + 0.1` is `0.30000000000000004`, so the mean is not exactly `0.1`, so every advantage is a tiny non-zero number, so none is dropped, and the unguarded rescale then blows them up to magnitude 1: **a group where the reward could not tell attempts apart pushed all of them down at full strength.** And that is the *good* case; mixed into a batch with real groups, the near-zero trajectories also dilute the average, inflating everyone else's advantages (the lab shows ×1.75 for one real group of 8 plus a tied group of 6).

How often can this happen? Only when the mean is inexact, which depends on **group size**. For constant rewards 0.01 to 0.99:

| Group size | Constant rewards with a non-zero advantage (old code) |
|---|---|
| 2, 4, 8, 16, 32 | **0%** (division by a power of two is exact) |
| 3, 5, 10 | 21%, 18%, 18% |
| 6, 12, 24 | 21% |
| 18 | 15% |

This is a replay of formulas I read, not a run of ART, and it makes assumptions: equal-length trajectories, and a reward that is identical *and* not exactly representable in binary. Binary rewards (0 and 1) are safe at any group size. A hand-coded reward that gives every rollout the same partial score (say 0.3 for "format valid, answer missing") at a group size of 6 or 18 would have been exposed on a release without this fix. Whether it ever happened in a real run is something the commit does not say.

The lesson is general. **When a codebase fixes a numerical edge case, find out which side of the fix your install is on.** `v0.5.19` has the old behavior; `main` after 10 October has the new one. I could not tell which one your pip-installed `0.5.20` has.

---

## 6. The lab: check the course against the code

The script in the appendix reads a checkout and prints seven reports. Run it on your own clone:

```bash
python3 -I ch26_source_lab.py /path/to/ART
```

(`-I` isolates Python from the current directory and environment. The repository is data here, never imported.)

| Part | Question | Method |
|---|---|---|
| A | Where do the lines live? | Line counts per subpackage |
| B | What does `import art` pull in at import time? | `ast` walk of the eager-import closure, ignoring imports inside functions, `TYPE_CHECKING`, `try` and `if` |
| C | Which code reads each `LocalBackend.train` argument? | Identifier search (docstrings excluded) by code path |
| D | Same argument, different default? | Compare keyword defaults across three entry points |
| E | Do earlier chapters' claims hold? | 17 mechanical checks (`ast`, text, line positions) |
| F | What did the zero-variance fix change? | Replay of the old and new formulas; reward-scale demo |
| G | What do commits look like? | `git log` |

### Output on `main` (commit `c7dda22`)

```
== A. Where the code lives (src/art, lines of Python)
   total 157,461 lines; 24 top-level modules
   megatron                 72,620   46.1%
   trainer_rank             21,704   13.8%
   trajectories             17,457   11.1%
   distributed              10,302    6.5%
   (top-level modules)       7,431    4.7%
   utils                     5,966    3.8%
   pipeline_trainer          3,564    2.3%
   preprocessing             3,257    2.1%
   local                     2,553    1.6%
   pipeline_tuner            2,343    1.5%
   path used by the book's examples (top-level + local + unsloth + preprocessing + serverless): 16,415 lines = 10.4%

== B. What `import art` pulls in at import time (static closure)
   modules reached eagerly from art/__init__.py: 51
   third-party imports reached eagerly (unguarded):
     anthropic      declared               first seen in art/trajectories/__init__.py
     dotenv         NOT directly declared  first seen in art/__init__.py
     httpx          NOT directly declared  first seen in art/serverless/client.py
     numpy          declared               first seen in art/preprocessing/moe_routing.py
     openai         declared               first seen in art/gather.py
     polars         declared               first seen in art/model.py
     pydantic       declared               first seen in art/adapter_leases.py
     tqdm           NOT directly declared  first seen in art/batches.py
     typing_extensions declared               first seen in art/dev/engine.py
   heavy packages imported only under try/except or an `if`: ['transformers', 'unsloth']
   heavy packages imported eagerly and unconditionally:     none

== C. Which code reads each LocalBackend.train() argument? (identifier search, docstrings excluded)
   argument                                             unsloth/loss/pack other LocalBackend methods  megatron
   learning_rate                                        preprocessing/inputs.py                        yes       yes
   loss_fn                                               unsloth/train.py                          -       yes
   loss_fn_config                                                       -                          -         -
   normalize_advantages                                                 -                          -       yes
   adam_params                                                          -                          -         -
   kl_penalty_coef                                                loss.py                          -       yes
   kl_penalty_reference_step                                            -                          -       yes
   kl_ref_adapter_path                                   unsloth/train.py                          -       yes
   kl_penalty_source                                              loss.py                          -       yes
   epsilon                                                        loss.py                          -       yes
   epsilon_high                                                   loss.py                          -       yes
   advantage_balance                                    preprocessing/pack.py                        yes       yes
   scale_rewards                                        preprocessing/tokenize.py                        yes       yes
   importance_sampling_level                                      loss.py                          -       yes
   max_negative_advantage_importance_sampling_weight              loss.py                          -       yes
   mask_prob_ratio                                                loss.py                          -       yes
   kimi_k2_tau                                                    loss.py                          -       yes
   precalculate_logprobs                                 unsloth/train.py                          -       yes
   allow_training_without_logprobs                      preprocessing/tokenize.py                        yes       yes
   plot_tensors                                                         -                        yes       yes
   truncated_importance_sampling                                  loss.py                          -       yes
   scale_learning_rate_by_reward_std_dev                                -                          -       yes
   logprob_calculation_chunk_size                        unsloth/train.py                        yes       yes
   packed_sequence_length                                               -                        yes       yes
   num_trajectories_learning_rate_multiplier_power       unsloth/train.py                          -       yes
   save_checkpoint                                      unsloth/service.py                          -       yes
   optimizer_save_interval                                              -                          -       yes
   final_training_step                                                  -                          -       yes
   grad_accumulation_sequences                          unsloth/service.py                        yes       yes
   verbose                                                       model.py                        yes       yes
   not read by the Unsloth path or by any other LocalBackend method: ['loss_fn_config', 'normalize_advantages', 'adam_params', 'kl_penalty_reference_step', 'scale_learning_rate_by_reward_std_dev', 'optimizer_save_interval', 'final_training_step']
   (some of these are consumed inside train() itself, e.g. aliased or turned into a path; read the body to be sure)

== D. Same argument name, different defaults across entry points
   kl_penalty_source                  local='current_learner'  serverless=None
   learning_rate                      local=5e-06  serverless=5e-06  pipeline=1e-05
   loss_fn                            local='cispo'  serverless=None  pipeline='cispo'
   3 of 29 shared argument names have differing defaults

== E. Claims from earlier chapters, checked against this checkout
   [PASS] Ch9: LocalBackend.train learning_rate default is 5e-6  (5e-06)
   [PASS] Ch9: LocalBackend.train loss_fn default is 'cispo'  ('cispo')
   [PASS] Ch9: ServerlessBackend.train loss_fn default is None  (None)
   [PASS] Ch9 (was unread): clip defaults PPO eps=0.2; CISPO eps=1.0, eps_high=4.0 -> ratio clipped to [0, 5]
   [PASS] Ch3: population std (divide by len(group)) and +1e-6 in the denominator
   [PASS] Ch3 (new): trajectories with advantage == 0 are dropped by default
   [PASS] Ch7: gather_trajectory_groups has no built-in concurrency limit (no Semaphore/limit)
   [FAIL] Ch7: Trajectory.reward is `float | None = None`  (source says: reward: float = 0.0)
   [PASS] Ch9: a skipped step copies the checkpoint forward (shutil.copytree)
   [PASS]       ... while a comment in _train_model still says 'renaming'
   [PASS] Ch8: delete_checkpoints default metric is val/reward
   [PASS]       ... and 'best' means highest mean value per step (sort ascending, take last)
   [PASS] Ch16 (was unverified): a custom rubric REPLACES the default (DEFAULT_RUBRIC appears only as a default argument)  (DEFAULT_RUBRIC referenced at lines [40, 93, 332])
   [PASS] Ch16: the rubric is interpolated into the judge's system prompt
   [PASS] Ch7/15: the additional_histories ValueError is NOT covered by swallow_exceptions  (raise at line 377, try block starts at line 401)
   [PASS] Ch15 (new): RULER re-asks the judge once if its ids are missing/duplicated (_STRUCTURAL_ATTEMPTS = 2)
   [PASS] Ch14: identical trajectories are judged once and the score copied
   16 of 17 checks passed

== F. Replaying the zero-variance fix (#1118): why a tie can look like a signal
   one group of three trajectories, all with reward 0.1:
     old advantages  ['-1.388e-11', '-1.388e-11', '-1.388e-11']   dropped by `advantage == 0`? False
     after pack.py rescale (mean|A| -> 1): [-1.0, -1.0, -1.0]   (mean|A| before = 1.39e-11)
     new advantages  [0.0, 0.0, 0.0]   dropped? True

   how often does a constant-reward group produce non-zero 'old' advantages?
   (constant reward v drawn from 0.01..0.99 in steps of 0.01; exact floats, no model involved)
   group size   old: nonzero adv   new: nonzero adv
            2      0 of 99 ( 0.0%)      0 of 99
            3     21 of 99 (21.2%)      0 of 99
            4      0 of 99 ( 0.0%)      0 of 99
            5     18 of 99 (18.2%)      0 of 99
            6     21 of 99 (21.2%)      0 of 99
            8      0 of 99 ( 0.0%)      0 of 99
           10     18 of 99 (18.2%)      0 of 99
           12     21 of 99 (21.2%)      0 of 99
           16      0 of 99 ( 0.0%)      0 of 99
           18     15 of 99 (15.2%)      0 of 99
           24     21 of 99 (21.2%)      0 of 99
           32      0 of 99 ( 0.0%)      0 of 99

   whole-batch effect: one real group of 8 + one tied group of 6 at reward 0.1 (old code)
     tied-group advantages (old, before rescale): -1.39e-11 each
     real group alone, after rescale:      [-1.0, 1.0, -1.0, 1.0] ...
     real + tied batch, after rescale:     [-1.75, 1.75, -1.75, 1.75] ... tied: [-0.0, -0.0, -0.0] ...
     (assumes every trajectory has the same number of assistant tokens, so weights are all 1)
     main code, same batch: tied-group advantages = [0.0, 0.0, 0.0] (group is skipped)
   (this replays arithmetic from the source text; it does not run ART)

   what the batch-wide rescale in pack.py does to reward scale (replay, equal-length trajectories):
     scale_rewards=False  group 1 (wide spread) -> [-1.67, 1.67, -1.67, 1.67]   group 2 (narrow spread) -> [-0.33, 0.33, -0.33, 0.33]
     scale_rewards=True   group 1 (wide spread) -> [-1.0, 1.0, -1.0, 1.0]   group 2 (narrow spread) -> [-1.0, 1.0, -1.0, 1.0]
     multiply every reward by 10 (scale_rewards=False): identical after rescale? True

== G. Commit conventions in the fetched history
   223 commits fetched, 2026-08-13 to 2026-10-12; 222 end with a PR number like (#1118)
   since 2026-10-01    57 commits: fix 37, (plain sentence) 6, perf 4, feat 4, test 2
   before 2026-10-01  166 commits: (plain sentence) 140, fix 15, feat 7, perf 2, chore 2
   unit test files in tests/unit: 157
```

### The same lab on the `v0.5.19` tag

Parts A-E and G change (G only because the worktree has one commit); Part F replays formulas written into the script rather than reading the checkout, so it is identical:

```
== A. Where the code lives (src/art, lines of Python)
   total 100,920 lines; 21 top-level modules
   megatron                 51,726   51.3%
   trajectories             11,344   11.2%
   (top-level modules)       6,163    6.1%
   utils                     5,531    5.5%
   trainer_rank              5,355    5.3%
   preprocessing             3,031    3.0%
   pipeline_trainer          2,944    2.9%
   local                     2,346    2.3%
   unsloth                   1,968    2.0%
   pipeline_tuner            1,722    1.7%
   path used by the book's examples (top-level + local + unsloth + preprocessing + serverless): 14,966 lines = 14.8%

== B. What `import art` pulls in at import time (static closure)
   modules reached eagerly from art/__init__.py: 46
   third-party imports reached eagerly (unguarded):
     anthropic      declared               first seen in art/trajectories/__init__.py
     dotenv         NOT directly declared  first seen in art/__init__.py
     httpx          NOT directly declared  first seen in art/model.py
     openai         declared               first seen in art/gather.py
     polars         declared               first seen in art/model.py
     pydantic       declared               first seen in art/adapter_leases.py
     tqdm           NOT directly declared  first seen in art/batches.py
     typing_extensions declared               first seen in art/dev/engine.py
   heavy packages imported only under try/except or an `if`: ['transformers', 'unsloth']
   heavy packages imported eagerly and unconditionally:     none

== C. Which code reads each LocalBackend.train() argument? (identifier search, docstrings excluded)
   argument                                             unsloth/loss/pack other LocalBackend methods  megatron
   learning_rate                                        preprocessing/inputs.py                        yes       yes
   loss_fn                                               unsloth/train.py                          -       yes
   loss_fn_config                                                       -                          -         -
   normalize_advantages                                                 -                          -         -
   adam_params                                                          -                          -         -
   kl_penalty_coef                                                loss.py                          -       yes
   kl_penalty_reference_step                                            -                          -         -
   kl_ref_adapter_path                                   unsloth/train.py                          -       yes
   kl_penalty_source                                              loss.py                          -         -
   epsilon                                                        loss.py                          -         -
   epsilon_high                                                   loss.py                          -         -
   advantage_balance                                    preprocessing/pack.py                        yes         -
   scale_rewards                                        preprocessing/tokenize.py                        yes         -
   importance_sampling_level                                      loss.py                          -         -
   max_negative_advantage_importance_sampling_weight              loss.py                          -         -
   mask_prob_ratio                                                loss.py                          -         -
   kimi_k2_tau                                                    loss.py                          -         -
   precalculate_logprobs                                 unsloth/train.py                          -         -
   allow_training_without_logprobs                      preprocessing/tokenize.py                        yes         -
   plot_tensors                                                         -                        yes         -
   truncated_importance_sampling                                  loss.py                          -         -
   scale_learning_rate_by_reward_std_dev                                -                          -         -
   logprob_calculation_chunk_size                        unsloth/train.py                        yes         -
   packed_sequence_length                                               -                        yes       yes
   num_trajectories_learning_rate_multiplier_power       unsloth/train.py                          -         -
   save_checkpoint                                      unsloth/service.py                          -         -
   optimizer_save_interval                                              -                          -       yes
   verbose                                                       model.py                        yes       yes
   not read by the Unsloth path or by any other LocalBackend method: ['loss_fn_config', 'normalize_advantages', 'adam_params', 'kl_penalty_reference_step', 'scale_learning_rate_by_reward_std_dev', 'optimizer_save_interval']
   (some of these are consumed inside train() itself, e.g. aliased or turned into a path; read the body to be sure)

== D. Same argument name, different defaults across entry points
   kl_penalty_source                  local='current_learner'  serverless=None
   learning_rate                      local=5e-06  serverless=5e-06  pipeline=1e-05
   loss_fn                            local='cispo'  serverless=None  pipeline='cispo'
   3 of 28 shared argument names have differing defaults

== E. Claims from earlier chapters, checked against this checkout
   [PASS] Ch9: LocalBackend.train learning_rate default is 5e-6  (5e-06)
   [PASS] Ch9: LocalBackend.train loss_fn default is 'cispo'  ('cispo')
   [PASS] Ch9: ServerlessBackend.train loss_fn default is None  (None)
   [PASS] Ch9 (was unread): clip defaults PPO eps=0.2; CISPO eps=1.0, eps_high=4.0 -> ratio clipped to [0, 5]
   [PASS] Ch3: population std (divide by len(group)) and +1e-6 in the denominator
   [PASS] Ch3 (new): trajectories with advantage == 0 are dropped by default
   [PASS] Ch7: gather_trajectory_groups has no built-in concurrency limit (no Semaphore/limit)
   [FAIL] Ch7: Trajectory.reward is `float | None = None`  (source says: reward: float = 0.0)
   [PASS] Ch9: a skipped step copies the checkpoint forward (shutil.copytree)
   [PASS]       ... while a comment in _train_model still says 'renaming'
   [PASS] Ch8: delete_checkpoints default metric is val/reward
   [PASS]       ... and 'best' means highest mean value per step (sort ascending, take last)
   [PASS] Ch16 (was unverified): a custom rubric REPLACES the default (DEFAULT_RUBRIC appears only as a default argument)  (DEFAULT_RUBRIC referenced at lines [40, 90, 270])
   [PASS] Ch16: the rubric is interpolated into the judge's system prompt
   [PASS] Ch7/15: the additional_histories ValueError is NOT covered by swallow_exceptions  (raise at line 315, try block starts at line 339)
   [FAIL] Ch15 (new): RULER re-asks the judge once if its ids are missing/duplicated (_STRUCTURAL_ATTEMPTS = 2)
   [PASS] Ch14: identical trajectories are judged once and the score copied
   15 of 17 checks passed

== F. Replaying the zero-variance fix (#1118): why a tie can look like a signal
   one group of three trajectories, all with reward 0.1:
     old advantages  ['-1.388e-11', '-1.388e-11', '-1.388e-11']   dropped by `advantage == 0`? False
     after pack.py rescale (mean|A| -> 1): [-1.0, -1.0, -1.0]   (mean|A| before = 1.39e-11)
     new advantages  [0.0, 0.0, 0.0]   dropped? True

   how often does a constant-reward group produce non-zero 'old' advantages?
   (constant reward v drawn from 0.01..0.99 in steps of 0.01; exact floats, no model involved)
   group size   old: nonzero adv   new: nonzero adv
            2      0 of 99 ( 0.0%)      0 of 99
            3     21 of 99 (21.2%)      0 of 99
            4      0 of 99 ( 0.0%)      0 of 99
            5     18 of 99 (18.2%)      0 of 99
            6     21 of 99 (21.2%)      0 of 99
            8      0 of 99 ( 0.0%)      0 of 99
           10     18 of 99 (18.2%)      0 of 99
           12     21 of 99 (21.2%)      0 of 99
           16      0 of 99 ( 0.0%)      0 of 99
           18     15 of 99 (15.2%)      0 of 99
           24     21 of 99 (21.2%)      0 of 99
           32      0 of 99 ( 0.0%)      0 of 99

   whole-batch effect: one real group of 8 + one tied group of 6 at reward 0.1 (old code)
     tied-group advantages (old, before rescale): -1.39e-11 each
     real group alone, after rescale:      [-1.0, 1.0, -1.0, 1.0] ...
     real + tied batch, after rescale:     [-1.75, 1.75, -1.75, 1.75] ... tied: [-0.0, -0.0, -0.0] ...
     (assumes every trajectory has the same number of assistant tokens, so weights are all 1)
     main code, same batch: tied-group advantages = [0.0, 0.0, 0.0] (group is skipped)
   (this replays arithmetic from the source text; it does not run ART)

   what the batch-wide rescale in pack.py does to reward scale (replay, equal-length trajectories):
     scale_rewards=False  group 1 (wide spread) -> [-1.67, 1.67, -1.67, 1.67]   group 2 (narrow spread) -> [-0.33, 0.33, -0.33, 0.33]
     scale_rewards=True   group 1 (wide spread) -> [-1.0, 1.0, -1.0, 1.0]   group 2 (narrow spread) -> [-1.0, 1.0, -1.0, 1.0]
     multiply every reward by 10 (scale_rewards=False): identical after rescale? True

== G. Commit conventions in the fetched history
   1 commits fetched, 2026-08-13 to 2026-08-13; 1 end with a PR number like (#1118)
   since 2026-10-01     0 commits: 
   before 2026-10-01    1 commits: chore 1
   unit test files in tests/unit: 51
```

The one failure on `main` and the one extra failure on the tag tell you what the lab is for:

- **`Ch7: Trajectory.reward ...` fails on both.** The claim in this course was wrong, and the lab caught it. (Chapter 7 shows `reward: float | None = None`.)
- **`Ch15 (new): RULER re-asks the judge...` fails on the tag.** The behavior was added after that release.
- **Other Part A-D differences on the tag are just growth:** the package was about 100,900 lines on `v0.5.19` against 157,500 on `main`, and 3 of 28 shared defaults differ there against 3 of 29. Several `train()` arguments (`kl_penalty_source`, `epsilon`, the importance-sampling options) are read by no Megatron code on the tag, and by Megatron code on `main`; Part G sees only one commit on the tag checkout because it was a worktree of a shallow fetch.
- **Part B counts `unsloth` and `transformers` as conditional**, because the script treats anything under an `if` or `try` as not eager. That is deliberately conservative: it can undercount what an import triggers, never overcount.

> **What went wrong while writing the lab, so you can avoid it.** My first run flagged `unsloth` as an eager unguarded import. It sits under `if os.environ.get("IMPORT_UNSLOTH") ...`, and my script only knew about `try` and `TYPE_CHECKING`. My first Part F table said the zero-variance bug *never* triggers, because I had tested only power-of-two group sizes, where the arithmetic is exact. And Part C first listed nine "unread" arguments, six of which are read in other `local/backend.py` methods. Each time, the output looked plausible and was wrong. Static analysis finds what you ask it to find: read its output the way you read a reward curve.

---

## 7. How to read a large codebase (the method)

1. **Start from the public surface.** `art/__init__.py` lists what the authors consider API. Everything you import in your scripts is there.
2. **Pick one call and follow it down.** Section 3 is that trace. Resist reading modules in directory order.
3. **Get an outline before reading bodies.** `grep -nE "^(class |def |async def )|^    (async )?def " file.py` shows a file's structure in seconds.
4. **Read the types and defaults first.** The signature of `LocalBackend.train` told me more about the system than its body.
5. **Read tests as specifications.** A test name like `test_zero_weight_denominators_are_finite` states a requirement. `tests/unit/` has 157 files at this commit.
6. **Use history.** `git log -S"name"` finds the commit that introduced or removed a symbol; `git show` reads it; `git blame` finds who changed a line and when.
7. **Check which version you are reading** (Section 1), then check whether comments agree with code (Section 4.3).
8. **Verify claims mechanically when it is cheap.** The lab turns "I think X" into a script you can rerun after an upgrade.
9. **Never import what starts with an underscore.** `_internal_config`, `_experimental_fork_checkpoint` and `_train_model` are not API (Chapter 8). Reading them is fine; depending on them is a decision with a cost.

### Where to start if you want the 10%

| File | Lines | Why |
|---|---|---|
| `art/__init__.py` | ~120 | The public API |
| `art/gather.py` | 289 | Concurrency, `max_exceptions`, `after_each` (Chapter 7) |
| `art/rewards/ruler.py` | 433 | RULER, the whole thing |
| `art/preprocessing/tokenize.py` | 1,106 | Advantages (the first 150 lines of `tokenize_trajectory_groups`) |
| `art/preprocessing/pack.py` | 1,003 | Packing and the advantage rescale (`prefix_tree_pack`) |
| `art/loss.py` | 418 | PPO and CISPO |
| `art/local/backend.py` | 2,386 | `train`, `_train_model`, `_get_packed_tensors` |
| `art/unsloth/service.py` | 774 | Shared and dedicated mode, vLLM handoff |
| `art/model.py` | 1,797 | `log`, `delete_checkpoints`, `openai_client` |
| `art/trajectories/__init__.py` | 2,023 | `Trajectory`, `TrajectoryGroup` (read the first 700 lines) |

---

## 8. Contributing

### 8.1 What the repository asks (from `CONTRIBUTING.md`, `CLAUDE.md`, CI config)

| Step | What the files say |
|---|---|
| Set up | `git clone` the repo; `uv sync --group dev`. The project uses the `uv` package manager (`pyproject.toml` pins `uv>=0.11.7` in its dependency groups) |
| Local checks | `uv run prek install` (optional hooks); `uv run prek run --all-files` runs ruff, ruff-format, a type check, a lock-file check and (manual stage) unit tests. `CLAUDE.md` (guidance for coding assistants) also says to run `uv run prek run --all-files` before committing |
| Unit tests | `uv run pytest --nbval --current-env --tb=short tests/unit` (the `pytest` hook runs in the manual stage; CI runs it too). The one test file I read imports `torch` and `transformers`, so expect to need the dev environment |
| CI | `prek.yml` (lint, format, type check, lock check, unit tests), `package-install.yml`, `build-gpu-image.yml`, `trainer-rank-gpu.yml` (GPU validation for `trainer_rank` changes, two H200s per `CONTRIBUTING.md`), `create-draft-release.yml`, `release.yml` |
| GPU work | `CONTRIBUTING.md`: at least one H100 or A100-80GB recommended; the 2048 example was tested with `Qwen/Qwen2.5-14B-Instruct` on one H100 |
| Docs | Mintlify. Add a `.mdx` page under `docs/`, add it to the sidebar in `docs/docs.json`, preview with `npx mintlify dev`. Convert PNGs to WebP before adding |
| Releases | Maintainers run the "create draft release" workflow with `patch`, `minor` or `major`; not something a contributor does |
| Review ownership | `.github/CODEOWNERS` assigns only `src/art/trainer_rank/**` to a named maintainer |
| License | Apache-2.0 (`LICENSE`) |

I found **no pull request template or issue templates** in `.github/`, and I did not read the issue tracker, so I cannot tell you which issues are open or labelled for newcomers. Look there before choosing work.

### 8.2 Conventions visible in the history

From the lab (Part G), over the 223 commits I fetched:

- **222 end with a PR number**, like `(#1118)`: changes land through pull requests.
- **Since 1 October, commits use conventional prefixes**: of 57 commits, 37 are `fix`, 4 `perf`, 4 `feat`, 2 `test`, and a handful are plain sentences. Before October, 140 of 166 are plain imperative sentences ("Fix length-stop assistant provenance (#830)"). The newer style is the safer one to follow.
- Scopes appear in parentheses: `fix(trainer-rank): ...`, `fix(ci): ...`.
- Bug fixes arrive with tests. #1118 added 397 lines of tests to an 8-line module.

### 8.3 Discrepancies I found that could be small first contributions

These are things I noticed while reading. **I have not opened any of them as issues or PRs, and the maintainers may already know or disagree.** Check the tracker first.

| Where | What I saw |
|---|---|
| `CONTRIBUTING.md` lines 18 and 33 | Says the hooks include **pyright** and shows `uv run prek run pyright`. `.pre-commit-config.yaml` and CI use **`ty`** (`prek run ty`). The documented command probably does not exist |
| `docs/fundamentals/art-backend.mdx` line 70 | The `LocalBackend` example still reads `in_process: False,` (a colon, not valid call syntax), the typo Chapter 4 noted |
| `local/backend.py`, `_train_model` | Comment says "renaming the checkpoint directory"; the code copies it |

### 8.4 A sensible ladder

1. **Reproduce.** Run an example, read a metric, rerun this lab. A contribution starts as something you understood.
2. **Docs and comments.** Lowest risk, and reading the source for this chapter produced several candidates.
3. **Tests.** The repository has 157 unit-test files; behavior that nothing tests is a good target. #1118's test list is a good model for how thorough they like to be.
4. **Small fixes** in the 10% path. Anything under `megatron/`, `trainer_rank/` or `distributed/` needs GPU validation and specialist review; start elsewhere.
5. **Features** only after you have talked to the maintainers (the community Discord, from Chapter 5, or an issue).

### 8.5 A pull request checklist

- [ ] Branch from current `main`; read recent commits touching the files you change
- [ ] `uv run prek run --all-files` passes locally
- [ ] You added or changed a test that fails without your change
- [ ] Title follows the recent style, e.g. `fix: ...` or `docs: ...` (scope in parentheses if useful)
- [ ] Description says what, why, and how you checked it (the #1118 commit has no description; do better)
- [ ] You checked whether the change differs between the release your users run and `main`
- [ ] Docs updated and linked in `docs/docs.json` if you added a page

---

## 9. Common mistakes

| Mistake | Better |
|---|---|
| Reading `main` and assuming your pip install behaves the same | Read the tag or the installed files (Section 1) |
| Trusting comments and docstrings | Trust code, then tests, then comments |
| Importing underscore-prefixed internals into your agent code | Treat them as read-only references |
| Concluding "this is dead code" from a failed search | Say what you searched, and check the other backends and call paths |
| Assuming a setting does something because it is accepted | Find its reader (Section 4.3: three accepted arguments had none on the default path) |
| Reading the Megatron tree to understand the default path | It is about 46% of the package and not the path you are on |
| Opening a PR for a change you did not test | Run the checks, add a test |
| Treating one reading of a codebase as permanent | The project merged about 3.7 commits a day in the period I read; re-run the lab after upgrades |

---

## 10. Exercises

**Exercise 1: Run the lab on your install.**
Run it on the version you actually use (a tag checkout or a copy of `site-packages/art` laid out the same way; the script expects `src/art`, so you may need to adapt the paths). Which Part E checks differ from the output above?

**Exercise 2: Trace one argument.**
Pick `advantage_balance` and trace it from `LocalBackend.train` to the line that uses it, naming every file and function on the way. Then do the same for `kl_penalty_coef`. (Hint: one goes through `dev_config` and `pack.py`, the other reaches `loss.py`.)

<details>
<summary>Answer sketch</summary>
`advantage_balance`: `train` -> `build_rl_train_configs` (`dev_config["advantage_balance"]`) -> `_prepare_training_batch` reads it -> `_get_packed_tensors(advantage_balance=...)` -> `packed_tensors_from_tokenized_results` -> `prefix_tree_pack`, which scales positive or negative advantages. `kl_penalty_coef`: `train` -> `build_rl_train_configs` (both `TrainConfig` and the dev dict) -> the service -> `loss_fn`, which adds `kl_penalty_coef * (avg_kl - kl_per_token)` to the advantages when a reference log-probability is available.
</details>

**Exercise 3: Predict the clip.**
With the defaults, what is the gradient multiplier on `log pi` for a token with advantage `+1` and importance ratio `7.0`? With `ppo=True` and the same inputs?

<details>
<summary>Answer</summary>
CISPO: the weight is `clip(7.0, 0, 5) = 5.0`, so 5.0 times the advantage, so `+5.0`. PPO with epsilon 0.2: `min(7.0 * 1, clip(7.0, 0.8, 1.2) * 1) = min(7.0, 1.2) = 1.2`, and because the clipped branch is selected, the gradient is zero.
</details>

**Exercise 4: Break the replay.**
In the lab's Part F, change the constant reward `0.1` to `0.5` and to `1/3`. Predict which gives non-zero old advantages for a group of 3 and a group of 6, then run it. What is special about `0.5`?

<details>
<summary>Hint</summary>
`0.5` is exactly representable in binary, so sums and means of it are exact. `1/3` is not.
</details>

**Exercise 5: Write the missing test.**
Following `test_grpo_zero_variance.py`, write a test (as a function, no pytest needed) that asserts `rewards_have_zero_variance` returns `False` for `[0.0, 2e-12]` and `True` for `[0.0, 5e-13]`. Then decide whether the `1e-12` tolerance is a good choice for rewards that are in the range 0 to 1, and for rewards in the range 0 to 1,000,000. What would break?

**Exercise 6: Add one more check.**
Add a Part E check for a claim from an earlier chapter that this chapter did not test. Candidates: "the default `val/reward` metric name appears in the docs", "`gather_trajectory_groups` accepts `max_exceptions` as an int or a fraction" (read `GatherContext`), or "the serverless `kl_penalty_step_lag` and `kl_penalty_reference_step` are mutually exclusive".

**Exercise 7: A docs fix.**
Choose one of the discrepancies in Section 8.3. Clone the repo, make the smallest change that fixes it, run `uv run prek run --all-files` (or explain why you could not), and draft a PR description following the checklist in Section 8.5. Do not submit it until you have read the issue tracker.

**Exercise 8: Your project.**
Which single file in the repository would you read first to understand the behavior you care most about for your Chapter 1 project (for example how a reward is turned into a gradient, how a tool-call is tokenized, or how a checkpoint is loaded)? Trace it, write down three things that surprised you, and mark which of them you would test before relying on.

---

## 11. Chapter recap

- This chapter was written from a **clone of the repository** (`main` at `c7dda22`, 12 October 2026; latest tag seen `v0.5.19`), not from docs. I read the training path, RULER, the loss and the contribution files; I did **not** run ART, read the Megatron code, or read the issue tracker.
- The repository is about **157,000 lines of Python**; the path this course used is roughly **10%** of it. Nearly half is Megatron.
- `import art` does not import the GPU stack; vLLM runs as a **managed subprocess runtime**, not a Python dependency; the local model service runs in a **child process**.
- A training step is: `gather` -> `LocalBackend.train` -> `tokenize_trajectory_groups` (advantages) -> `prefix_tree_pack` (packing and a batch-wide advantage rescale) -> `UnslothService.train` (sleep vLLM, train, save LoRA, wake vLLM, load adapter over HTTP) -> `loss_fn`.
- **Corrections to earlier chapters:** advantages use a population std plus `1e-6`, and trajectories with advantage exactly 0 are dropped (Ch. 3); the CISPO default clip is `[0, 5]` (Ch. 9); `Trajectory.reward` defaults to `0.0`, not `None` (Ch. 7); a custom RULER rubric replaces the default (Ch. 16, now confirmed); the `additional_histories` error is outside `swallow_exceptions` (confirmed).
- **New facts:** advantages are renormalized across the whole packed batch, so overall reward scale does not matter and `scale_rewards` decides how groups share the weight; three `train()` arguments are read only by the Megatron code; `delete_checkpoints` keeps the *highest*-valued step.
- **Commit #1118** is a worked example of reading a fix: a float-rounding edge case that could turn a tied group into a full-strength push, for group sizes that are not powers of two. It exists in `v0.5.19` and is fixed on `main`.
- To contribute: `uv sync --group dev`, `uv run prek run --all-files`, tests for every fix, PRs with prefixed titles, docs registered in `docs/docs.json`. I found small discrepancies you could start from, and I have opened none of them.
- Read the version you run. Verify claims mechanically. Test your own checks.

## Key terms

| Term | Meaning |
|---|---|
| `src/art` | The library package; `src/art_inference` and `src/mp_actors` ship in the same wheel |
| Eager import | An import that runs when a module loads, as opposed to inside a function or behind a condition |
| `ModelService` | The protocol the local backend uses to talk to its trainer (`UnslothService`, `TinkerService`) |
| `tokenize_trajectory_groups` | Turns trajectory groups into tokenized results, computing each trajectory's advantage |
| Prefix-tree packing | Packing sequences so shared prompt prefixes are stored and computed once |
| CISPO | The default loss: clipped, detached importance weight times advantage times log-probability |
| `rewards_have_zero_variance` | The 8-line helper that treats rewards within `1e-12` of each other as tied |
| `prek` | The pre-commit runner the project uses for lint, format, type check and tests |
| `ty` | The type checker the hooks and CI run (documentation still says pyright) |
| Conventional commit prefix | `fix:`, `feat:`, `perf:`, `ci:`, `test:` at the start of a commit title |
| CODEOWNERS | The file that assigns review responsibility for parts of the repository |

## Further reading

- ART repository: https://github.com/OpenPipe/ART (start with `CONTRIBUTING.md` and `src/art/__init__.py`)
- ART documentation: https://art.openpipe.ai
- Commit #1118 and its tests: `tests/unit/test_grpo_zero_variance.py` in the repository
- MiniMax-M1 paper (CISPO): https://arxiv.org/pdf/2506.13585
- `git log -S`, `git show`, `git blame`: the Pro Git book, free online

---

## Appendix: the full lab script

```python
"""Chapter 26 lab: read the ART source as data, with the standard library only.

Usage:  python3 -I ch26_source_lab.py /path/to/ART-clone

Nothing from the clone is imported or executed. Every check parses files with `ast`,
`tomllib` or plain text search, or runs `git log`. Run it on any checkout and compare.
"""
import ast
import collections
import math
import pathlib
import random
import re
import subprocess
import sys
import tomllib

ROOT = pathlib.Path(sys.argv[1]).resolve()
SRC = ROOT / "src"
ART = SRC / "art"
HEAVY = {"torch", "transformers", "unsloth", "vllm", "trl", "peft", "bitsandbytes",
         "accelerate", "megatron", "torchao", "wandb", "tinker", "langgraph"}


def parse(path):
    return ast.parse(path.read_text(encoding="utf-8"))


def line_count(path):
    return sum(1 for _ in path.open(encoding="utf-8", errors="replace"))


# ----------------------------------------------------------------------------
# Part A: where the code lives
# ----------------------------------------------------------------------------
def part_a():
    print("== A. Where the code lives (src/art, lines of Python)")
    per = collections.Counter()
    top_files = 0
    for p in ART.rglob("*.py"):
        rel = p.relative_to(ART)
        key = rel.parts[0] if len(rel.parts) > 1 else "(top-level modules)"
        per[key] += line_count(p)
        if len(rel.parts) == 1:
            top_files += 1
    total = sum(per.values())
    print(f"   total {total:,} lines; {top_files} top-level modules")
    for k, v in per.most_common(10):
        print(f"   {k:22s} {v:8,d}  {100 * v / total:5.1f}%")
    core = per["(top-level modules)"] + per["local"] + per["unsloth"] + per["preprocessing"] + per["serverless"]
    print(f"   path used by the book's examples (top-level + local + unsloth + preprocessing + serverless): "
          f"{core:,} lines = {100 * core / total:.1f}%")
    print()


# ----------------------------------------------------------------------------
# Part B: what does `import art` pull in eagerly?
# ----------------------------------------------------------------------------
def eager_imports(tree):
    """Imports that run when the module is imported: not in functions, not under
    `if TYPE_CHECKING`, and not inside try/except (reported separately as guarded)."""
    eager, guarded = [], []

    def visit(nodes, in_guard):  # in_guard: False | True (try/except) | "if" (conditional)
        for n in nodes:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue  # lazy (class bodies run at import, but ART imports there are rare; ignored)
            if isinstance(n, ast.If):
                test = ast.unparse(n.test)
                if "TYPE_CHECKING" in test:
                    continue
                visit(n.body, in_guard or "if")
                visit(n.orelse, in_guard or "if")
            elif isinstance(n, ast.Try):
                visit(n.body, True)
                for h in n.handlers:
                    visit(h.body, True)
                visit(n.orelse, in_guard)
                visit(n.finalbody, in_guard)
            elif isinstance(n, (ast.Import, ast.ImportFrom)):
                (guarded if in_guard else eager).append(n)
            elif isinstance(n, (ast.With, ast.For, ast.While)):
                visit(n.body, in_guard)

    visit(tree.body, False)
    return eager, guarded


def resolve_relative(modpath, node):
    """Return a dotted module name inside the `art` package for a relative import, else None."""
    pkg = list(modpath.relative_to(SRC).with_suffix("").parts)
    if pkg[-1] == "__init__":
        pkg = pkg[:-1]
    else:
        pkg = pkg[:-1]
    up = node.level - 1
    base = pkg[: len(pkg) - up] if up else pkg
    return ".".join(base + ([node.module] if node.module else []))


def module_file(dotted):
    parts = dotted.split(".")
    f = SRC.joinpath(*parts).with_suffix(".py")
    if f.exists():
        return f
    i = SRC.joinpath(*parts) / "__init__.py"
    return i if i.exists() else None


def part_b():
    print("== B. What `import art` pulls in at import time (static closure)")
    start = ART / "__init__.py"
    seen, queue = set(), [start]
    third_eager, third_guarded = collections.defaultdict(set), collections.defaultdict(set)
    while queue:
        f = queue.pop()
        if f in seen:
            continue
        seen.add(f)
        eager, guarded = eager_imports(parse(f))
        rel = f.relative_to(SRC).as_posix()
        for node in eager + guarded:
            bucket = third_eager if node in eager else third_guarded
            if isinstance(node, ast.Import):
                targets = [(a.name, None) for a in node.names]
            else:
                targets = [(node.module or "", node)]
            for name, nd in targets:
                if nd is not None and nd.level:
                    dotted = resolve_relative(f, nd)
                    # `from . import x` / `from .pkg import x`: follow package and submodule
                    cands = [dotted] + [f"{dotted}.{a.name}" for a in nd.names]
                    if node in eager:
                        for c in cands:
                            mf = module_file(c)
                            if mf and mf not in seen:
                                queue.append(mf)
                    continue
                top = name.split(".")[0]
                if top in ("art_inference", "mp_actors"):
                    continue  # shipped in the same wheel (pyproject: packages = art, art_inference, mp_actors)
                if top == "art":
                    if node in eager:
                        mf = module_file(name)
                        if mf and mf not in seen:
                            queue.append(mf)
                    continue
                if top and top not in sys.stdlib_module_names:
                    bucket[top].add(rel)
    deps = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["dependencies"]
    declared = {re.split(r"[<>=!~\[; ]", d.strip())[0].lower().replace("-", "_") for d in deps}
    alias = {"dotenv": "python_dotenv", "yaml": "pyyaml"}
    print(f"   modules reached eagerly from art/__init__.py: {len(seen)}")
    print("   third-party imports reached eagerly (unguarded):")
    for t in sorted(third_eager):
        nm = alias.get(t, t).lower().replace("-", "_")
        status = "declared" if nm in declared else "NOT directly declared"
        flag = "  <-- heavy GPU stack" if t in HEAVY else ""
        print(f"     {t:14s} {status:22s} first seen in {sorted(third_eager[t])[0]}{flag}")
    heavy_guarded = sorted(t for t in third_guarded if t in HEAVY)
    print(f"   heavy packages imported only under try/except or an `if`: {heavy_guarded or 'none'}")
    heavy_eager = sorted(t for t in third_eager if t in HEAVY)
    print(f"   heavy packages imported eagerly and unconditionally:     {heavy_eager or 'none'}")
    print()


# ----------------------------------------------------------------------------
# Part C: follow a train() argument to the code that uses it
# ----------------------------------------------------------------------------
def function_node(path, qualname):
    tree = parse(path)
    cls, _, fn = qualname.partition(".")
    for n in ast.walk(tree):
        if isinstance(n, ast.ClassDef) and n.name == cls:
            for m in n.body:
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and m.name == fn:
                    return m
    raise KeyError(qualname)


def kw_defaults(fn):
    a = fn.args
    out = {}
    for arg, d in zip(a.kwonlyargs, a.kw_defaults):
        out[arg.arg] = ast.unparse(d) if d is not None else "<required>"
    pos = a.args[-len(a.defaults):] if a.defaults else []
    for arg, d in zip(pos, a.defaults):
        out[arg.arg] = ast.unparse(d)
    return out


def identifiers(path):
    """Names, attributes, keyword names and string constants, excluding docstrings."""
    tree = parse(path)
    doc_nodes = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if n.body and isinstance(n.body[0], ast.Expr) and isinstance(getattr(n.body[0], "value", None), ast.Constant) \
                    and isinstance(n.body[0].value.value, str):
                doc_nodes.add(id(n.body[0].value))
    ids = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            ids.add(n.id)
        elif isinstance(n, ast.Attribute):
            ids.add(n.attr)
        elif isinstance(n, ast.keyword) and n.arg:
            ids.add(n.arg)
        elif isinstance(n, ast.arg):
            ids.add(n.arg)
        elif isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in doc_nodes:
            ids.add(n.value)
    return ids


def identifiers_outside(path, qualname):
    """Identifiers in a file with one method removed (to ask: is this name used anywhere else in the class?)."""
    tree = parse(path)
    cls, _, fn = qualname.partition(".")
    for n in ast.walk(tree):
        if isinstance(n, ast.ClassDef) and n.name == cls:
            n.body = [m for m in n.body if not (isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and m.name == fn)]
    ids = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            ids.add(n.id)
        elif isinstance(n, ast.Attribute):
            ids.add(n.attr)
        elif isinstance(n, ast.keyword) and n.arg:
            ids.add(n.arg)
        elif isinstance(n, ast.Constant) and isinstance(n.value, str):
            ids.add(n.value)
    return ids


def part_c():
    print("== C. Which code reads each LocalBackend.train() argument? (identifier search, docstrings excluded)")
    fn = function_node(ART / "local" / "backend.py", "LocalBackend.train")
    args = [a for a in kw_defaults(fn) if a not in ("model", "trajectory_groups")]
    unsloth_path = lambda r: r in ("loss.py", "model.py") or r.startswith(("preprocessing/", "unsloth/"))
    index = {}
    for p in ART.rglob("*.py"):
        rel = p.relative_to(ART).as_posix()
        index[rel] = identifiers(p)
    lb_other = identifiers_outside(ART / "local" / "backend.py", "LocalBackend.train")
    print(f"   {'argument':52s} {'unsloth/loss/pack':>17s} {'other LocalBackend methods':>26s} {'megatron':>9s}")
    unread = []
    for a in args:
        u = sorted(r for r, ids in index.items() if a in ids and unsloth_path(r))
        m = any(a in ids for r, ids in index.items() if r.startswith("megatron/"))
        o = a in lb_other
        print(f"   {a:52s} {u[0] if u else '-':>17s} {'yes' if o else '-':>26s} {'yes' if m else '-':>9s}")
        if not u and not o:
            unread.append(a)
    print(f"   not read by the Unsloth path or by any other LocalBackend method: {unread}")
    print("   (some of these are consumed inside train() itself, e.g. aliased or turned into a path; read the body to be sure)")
    print()


# ----------------------------------------------------------------------------
# Part D: same argument, different default
# ----------------------------------------------------------------------------
def part_d():
    print("== D. Same argument name, different defaults across entry points")
    local = kw_defaults(function_node(ART / "local" / "backend.py", "LocalBackend.train"))
    serverless = kw_defaults(function_node(ART / "serverless" / "backend.py", "ServerlessBackend.train"))
    pipe = kw_defaults(function_node(ART / "pipeline_trainer" / "trainer.py", "PipelineTrainer.__init__"))
    names = sorted(set(local) & (set(serverless) | set(pipe)))
    diffs = 0
    for n in names:
        vals = {"local": local.get(n), "serverless": serverless.get(n), "pipeline": pipe.get(n)}
        present = {k: v for k, v in vals.items() if v is not None}
        if len(set(present.values())) > 1:
            diffs += 1
            print(f"   {n:34s} " + "  ".join(f"{k}={v}" for k, v in present.items()))
    print(f"   {diffs} of {len(names)} shared argument names have differing defaults")
    print()


# ----------------------------------------------------------------------------
# Part E: check claims made in earlier chapters against the source
# ----------------------------------------------------------------------------
def text(p):
    return (ART / p).read_text(encoding="utf-8")


def part_e():
    print("== E. Claims from earlier chapters, checked against this checkout")
    results = []

    def check(label, ok, detail=""):
        results.append(ok)
        print(f"   [{'PASS' if ok else 'FAIL'}] {label}" + (f"  ({detail})" if detail else ""))

    # Ch9: defaults
    loc = kw_defaults(function_node(ART / "local" / "backend.py", "LocalBackend.train"))
    check("Ch9: LocalBackend.train learning_rate default is 5e-6", loc["learning_rate"] == "5e-06" or loc["learning_rate"] == "5e-6", loc["learning_rate"])
    check("Ch9: LocalBackend.train loss_fn default is 'cispo'", loc["loss_fn"] == "'cispo'", loc["loss_fn"])
    srv = kw_defaults(function_node(ART / "serverless" / "backend.py", "ServerlessBackend.train"))
    check("Ch9: ServerlessBackend.train loss_fn default is None", srv["loss_fn"] == "None", srv["loss_fn"])
    # Ch9: loss defaults
    lt = text("loss.py")
    ok = all(s in lt for s in ("epsilon_default = 0.2", "epsilon_default = 1.0", "epsilon_high_default = 4.0"))
    check("Ch9 (was unread): clip defaults PPO eps=0.2; CISPO eps=1.0, eps_high=4.0 -> ratio clipped to [0, 5]", ok)
    # Ch3: group advantage
    tk = text("preprocessing/tokenize.py")
    check("Ch3: population std (divide by len(group)) and +1e-6 in the denominator",
          "/ len(group)" in tk and "reward_std + 1e-6" in tk)
    check("Ch3 (new): trajectories with advantage == 0 are dropped by default",
          "drop_zero_advantage_trajectories: bool = True" in tk)
    # Ch7: gather has no concurrency limit
    g = text("gather.py")
    check("Ch7: gather_trajectory_groups has no built-in concurrency limit (no Semaphore/limit)",
          "Semaphore" not in g and "limit" not in g.lower())
    # Ch7: Trajectory.reward default
    tr = text("trajectories/__init__.py")
    m = re.search(r"class Trajectory\(.*?\n    reward: ([^\n]+)", tr, re.S)
    check("Ch7: Trajectory.reward is `float | None = None`", bool(m) and "None" in m.group(1), f"source says: reward: {m.group(1) if m else '?'}")
    # Ch8/9: skipped step
    bt = text("local/backend.py")
    check("Ch9: a skipped step copies the checkpoint forward (shutil.copytree)", "shutil.copytree(" in bt)
    check("      ... while a comment in _train_model still says 'renaming'", "by renaming the checkpoint directory" in bt)
    # Ch8: delete_checkpoints ranking
    md = text("model.py")
    check("Ch8: delete_checkpoints default metric is val/reward", 'best_checkpoint_metric: str = "val/reward"' in md)
    check("      ... and 'best' means highest mean value per step (sort ascending, take last)",
          ".sort(best_checkpoint_metric)" in md and "pl.col(\"step\").last()" in md)
    # RULER (Ch14-17)
    rtxt = text("rewards/ruler.py")
    rt = ast.parse(rtxt)
    uses_default = [n.lineno for n in ast.walk(rt) if isinstance(n, ast.Name) and n.id == "DEFAULT_RUBRIC"]
    check("Ch16 (was unverified): a custom rubric REPLACES the default (DEFAULT_RUBRIC appears only as a default argument)",
          len(uses_default) == 3, f"DEFAULT_RUBRIC referenced at lines {uses_default}")
    check("Ch16: the rubric is interpolated into the judge's system prompt", "Grading standards:\n        {rubric}" in rtxt)
    # additional histories raise outside try
    fn = next(n for n in ast.walk(rt) if isinstance(n, ast.AsyncFunctionDef) and n.name == "ruler_score_group")
    raise_line = next(n.lineno for n in ast.walk(fn) if isinstance(n, ast.Raise) and "Additional histories" in ast.unparse(n))
    try_line = next(n.lineno for n in ast.walk(fn) if isinstance(n, ast.Try))
    in_try = any(isinstance(n, ast.Try) and any(raise_line in range(c.lineno, c.end_lineno + 1) for c in n.body)
                 for n in ast.walk(fn))
    check("Ch7/15: the additional_histories ValueError is NOT covered by swallow_exceptions", not in_try,
          f"raise at line {raise_line}, try block starts at line {try_line}")
    check("Ch15 (new): RULER re-asks the judge once if its ids are missing/duplicated (_STRUCTURAL_ATTEMPTS = 2)",
          "_STRUCTURAL_ATTEMPTS = 2" in rtxt)
    check("Ch14: identical trajectories are judged once and the score copied", "all_identical" in rtxt and "model_copy(update={\"trajectory_id\"" in rtxt)
    n_ok = sum(results)
    print(f"   {n_ok} of {len(results)} checks passed")
    print()


# ----------------------------------------------------------------------------
# Part F: replay the zero-variance fix (reconstruction from the source text)
# ----------------------------------------------------------------------------
def adv_old(rewards, scale=True):
    """Advantage code as written in release v0.5.19 (before #1118)."""
    mean = sum(rewards) / len(rewards)
    std = math.sqrt(sum((r - mean) ** 2 for r in rewards) / len(rewards))
    out = []
    for r in rewards:
        a = r - mean
        if scale:
            a /= std + 1e-6
        out.append(a)
    return out


def zero_var(rewards):
    if len(rewards) <= 1:
        return True
    return all(abs(r - rewards[0]) <= 1e-12 for r in rewards[1:])


def adv_new(rewards, scale=True):
    """Advantage code on main after #1118."""
    zv = zero_var(rewards)
    mean = sum(rewards) / len(rewards)
    std = 0.0 if zv else math.sqrt(sum((r - mean) ** 2 for r in rewards) / len(rewards))
    out = []
    for r in rewards:
        a = 0.0 if zv else r - mean
        if scale:
            a /= std + 1e-6
        out.append(a)
    return out


def pack_rescale(adv, weights=None):
    """pack.py: divide by the mean of |advantage| * weight over assistant tokens (old: unguarded)."""
    w = weights or [1.0] * len(adv)
    m = sum(abs(a) * x for a, x in zip(adv, w)) / len(adv)
    return [a / m for a in adv] if m > 0 else adv, m


def part_f():
    print("== F. Replaying the zero-variance fix (#1118): why a tie can look like a signal")
    print("   one group of three trajectories, all with reward 0.1:")
    r = [0.1] * 3
    old, new = adv_old(r), adv_new(r)
    print(f"     old advantages  {[f'{a:.3e}' for a in old]}   dropped by `advantage == 0`? {all(a == 0 for a in old)}")
    scaled, m = pack_rescale(old)
    print(f"     after pack.py rescale (mean|A| -> 1): {[round(a, 3) for a in scaled]}   (mean|A| before = {m:.2e})")
    print(f"     new advantages  {new}   dropped? {all(a == 0 for a in new)}")
    print()
    random.seed(0)
    print("   how often does a constant-reward group produce non-zero 'old' advantages?")
    print("   (constant reward v drawn from 0.01..0.99 in steps of 0.01; exact floats, no model involved)")
    print(f"   {'group size':>10s}  {'old: nonzero adv':>17s}  {'new: nonzero adv':>17s}")
    for G in (2, 3, 4, 5, 6, 8, 10, 12, 16, 18, 24, 32):
        trials = 0
        bad_old = bad_new = 0
        for k in range(1, 100):
            v = k / 100
            trials += 1
            bad_old += any(a != 0 for a in adv_old([v] * G))
            bad_new += any(a != 0 for a in adv_new([v] * G))
        print(f"   {G:10d}  {bad_old:5d} of {trials} ({100 * bad_old / trials:4.1f}%)  {bad_new:5d} of {trials}")
    print()
    print("   whole-batch effect: one real group of 8 + one tied group of 6 at reward 0.1 (old code)")
    real = adv_old([0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0])
    tied = adv_old([0.1] * 6)
    both, _ = pack_rescale(real + tied)
    alone, _ = pack_rescale(real)
    print(f"     tied-group advantages (old, before rescale): {tied[0]:.2e} each")
    print(f"     real group alone, after rescale:      {[round(a, 2) for a in alone[:4]]} ...")
    print(f"     real + tied batch, after rescale:     {[round(a, 2) for a in both[:4]]} ... tied: {[round(a, 2) for a in both[8:11]]} ...")
    print("     (assumes every trajectory has the same number of assistant tokens, so weights are all 1)")
    print(f"     main code, same batch: tied-group advantages = {adv_new([0.1] * 6)[:3]} (group is skipped)")
    print("   (this replays arithmetic from the source text; it does not run ART)")
    print()
    print("   what the batch-wide rescale in pack.py does to reward scale (replay, equal-length trajectories):")
    g1, g2 = [0.0, 1.0, 0.0, 1.0], [0.4, 0.6, 0.4, 0.6]
    for scale in (False, True):
        adv = adv_new(g1, scale) + adv_new(g2, scale)
        out, _ = pack_rescale(adv)
        print(f"     scale_rewards={str(scale):5s}  group 1 (wide spread) -> {[round(a, 2) for a in out[:4]]}   group 2 (narrow spread) -> {[round(a, 2) for a in out[4:]]}")
    base, _ = pack_rescale(adv_new(g1, False) + adv_new(g2, False))
    ten, _ = pack_rescale(adv_new([10 * r for r in g1], False) + adv_new([10 * r for r in g2], False))
    print(f"     multiply every reward by 10 (scale_rewards=False): identical after rescale? {all(abs(a - b) < 1e-9 for a, b in zip(base, ten))}")
    print()


# ----------------------------------------------------------------------------
# Part G: how the project's history reads
# ----------------------------------------------------------------------------
def part_g():
    print("== G. Commit conventions in the fetched history")
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "log", "--format=%ad|%s", "--date=short"], capture_output=True, text=True, check=True).stdout.splitlines()
    except Exception as e:  # noqa: BLE001
        print(f"   git log failed: {e}")
        return
    rows = [l.split("|", 1) for l in out]
    print(f"   {len(rows)} commits fetched, {rows[-1][0]} to {rows[0][0]}; "
          f"{sum(bool(re.search(r'\(#\d+\)$', s)) for _, s in rows)} end with a PR number like (#1118)")
    for label, chunk in (("since 2026-10-01", [r for r in rows if r[0] >= "2026-10-01"]),
                         ("before 2026-10-01", [r for r in rows if r[0] < "2026-10-01"])):
        kinds = collections.Counter()
        for _, s in chunk:
            m = re.match(r"^([a-z]+)(\([^)]*\))?!?:", s)
            kinds[m.group(1) if m else "(plain sentence)"] += 1
        top = ", ".join(f"{k} {v}" for k, v in kinds.most_common(5))
        print(f"   {label:18s} {len(chunk):3d} commits: {top}")
    tests = sum(1 for _ in (ROOT / "tests" / "unit").glob("test_*.py"))
    print(f"   unit test files in tests/unit: {tests}")
    print()


if __name__ == "__main__":
    part_a()
    part_b()
    part_c()
    part_d()
    part_e()
    part_f()
    part_g()
```

---

**Next:** [Chapter 27: Capstone Project](chapter-27-capstone-project.md) brings everything together: choose a task of your own, build the rollout and reward, train with RULER or a verifiable reward, evaluate on held-out tasks with the practices from Chapter 25, and write up what you would trust and what you would not.
