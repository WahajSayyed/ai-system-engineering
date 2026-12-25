# Chapter 8: Backends

**Part 2: ART Core | Level: Core | Estimated time: 60-75 minutes**

---

## Learning objectives

By the end of this chapter you will be able to:

1. Explain what a backend does and which parts of your code it does *not* touch.
2. Compare `ServerlessBackend` and `LocalBackend` on hardware, cost, control, checkpoints and models.
3. Describe **shared mode** and **dedicated mode** on a local GPU setup, and why dedicated mode exists.
4. Estimate roughly whether a base model's weights will fit on your GPU.
5. Manage checkpoints: what is saved, what `delete_checkpoints` keeps, and what forking is for.
6. Choose a backend for a given project, and write code that can switch between them.

Prerequisites: Chapters 4-7.

> **Sources, and a warning about drift.** This chapter draws on the ART docs (the Backend, Models, FAQ, Checkpoint Deletion and Checkpoint Forking pages), the ART README, and the serverless training page now hosted in CoreWeave's docs, all read on 13 October 2026. These sources **disagree with each other in a few places** (model names, product names, an out-of-date FAQ line). I point out each one as it comes up. I could not run anything against a real backend, so nothing here has been tested end to end. The only code I executed is the small switching helper's error path (Section 9) and the arithmetic in Sections 5 and 7.

---

## 1. What a backend is (and isn't)

From Chapter 4: the **client** is your code (scenarios, rollouts, rewards), and the **backend** does the heavy lifting. According to the docs, the backend:

1. **generates tokens** at inference time (via vLLM),
2. **updates the agent's weights** from past performance (the GRPO step), and
3. **manages GPU memory** as it switches between inference and training.

Everything in Chapters 6-7 (the rollout, trajectories, rewards, `gather_trajectory_groups`) runs on the client side and is **identical whichever backend you choose.** That is the main reason to learn both: you pick the backend based on your hardware and budget, not on how you wrote your agent.

---

## 2. The two backends at a glance

| | **`ServerlessBackend`** | **`LocalBackend`** |
|---|---|---|
| Where training and inference run | Remote autoscaling GPUs, managed for you | On the same machine as your agent |
| Do you need a GPU? | No | Yes, a capable one |
| What you need | A W&B API key | CUDA drivers, the `[backend]` extra, enough GPU memory |
| Inference engine | Managed | vLLM on your machine |
| Trainer | Managed | Unsloth or torchtune on your machine |
| Checkpoint storage | W&B Artifacts | A local directory (`./.art` by default) |
| Serving checkpoints | Hosted automatically for inference | You serve them (Chapter 25) |
| Models you can train | A **short, fixed list** | Most vLLM/Hugging Face-compatible models, within your memory |
| Control and inspectability | Lower | Higher |
| Best for | First runs, laptops, production servers without GPUs | Owning the stack, privacy, custom models, unusual configs |

The docs' own advice is simple: use serverless when your agent runs on a machine without an advanced GPU (most personal computers and production servers), and use local when your agent already runs on a machine with a capable GPU.

---

## 3. `ServerlessBackend`

### Setup

```python
from art.serverless.backend import ServerlessBackend

backend = ServerlessBackend()            # reads WANDB_API_KEY from the environment
# or: ServerlessBackend(api_key="...")
await model.register(backend)
```

This is the same four-line setup you saw in the 2048 notebook.

### What the managed service does

The serverless training page describes how it works: the workflow is split into inference and training phases, and **multiplexed across jobs to raise GPU utilization**. Training produces LoRA adapters. Weights & Biases tracks the metrics, **Artifacts** stores and versions the LoRAs, and **Weave** (optional) shows model responses at each step. Every checkpoint is **hosted automatically for inference**, so you can query a model as soon as a training step finishes. The ART README advertises the benefits as lower cost, faster training and no infrastructure work; those figures (it quotes 40% lower cost and 28% faster training) are the vendor's own claims, so treat them as marketing until you measure your own workload.

### Three things to know before you rely on it

**1. The product has changed names.** The ART docs and README call it *W&B Training* and *W&B Inference*. The serverless page that W&B's old docs URL now redirects to is hosted under CoreWeave's docs and calls it *Serverless Training* (part of *Forge*) with *Serverless Inference*. It's the same family of services under shifting branding. If you search for docs and find a different name, that is why.

**2. It was a public preview.** That page describes the service as **in public preview**, with these billing terms *during the preview*: you pay for **inference usage and artifact storage**, and **adapter training is free**. No price figures are given, and the page does not say when the preview ends. Don't plan a budget around preview terms; check the current pricing before you scale up.

**3. The model list is short.** The ART Models page says serverless training "currently only support[s]":

- OpenPipe Qwen 3 14B Instruct (recommended for people new to RL)
- Qwen 3 30B A3B Instruct

> **A discrepancy to be aware of.** The notebooks I read (the 2048 notebook and the repository README's serverless examples) name **27B** Qwen models, not the two above. Docs pages and notebooks are updated at different times. When your notebook and the Models page disagree, trust the notebook for what runs *today* and the Models page for the intended policy, and ask on Discord (or the support address the Models page gives for serverless requests) if something fails.

### What the serverless pages don't say

The pages I read give **no figures for concurrency limits, context length or step limits**, and say LoRA rank is set per base model. If your project depends on any of those, find out before you commit.

---

## 4. `LocalBackend`

### Setup

```python
from art.local import LocalBackend

backend = LocalBackend(
    in_process=False,    # True: shut the backend down when your client process ends
    path="./.art",       # where trajectory logs and model weights are stored
)
await model.register(backend)
```

(As in Chapter 4: the docs page prints `in_process: False` with a colon, which isn't valid call syntax. Use `=`.)

### What runs on your machine

| Component | Job |
|---|---|
| **vLLM server** | Serves the current model for rollouts |
| **Unsloth or torchtune** | Performs the GRPO training update (the docs name both and don't say how to choose) |
| **`./.art` directory** | Stores trajectory logs and model weights, one checkpoint per step |

Install it with the `[backend]` extra (Chapter 5).

### Models

The Models page lists, as **recommended local models**, Qwen2.5 7B Instruct and Qwen2.5 32B Instruct. It also lists models "tested and found to work well with ART": Llama 3.1 8B Instruct, Llama 3.2 1B and 3B Instruct, Llama 3.3 70B Instruct, Qwen2.5 72B Instruct, and the Qwen 3 family (well supported for single-turn workflows). The page adds three cautions worth remembering:

- "Not all models support all features." A model whose chat template lacks tool-call support can't use tools natively.
- Models whose architecture has no LoRA layer support are incompatible with the LoRA-based backend (the page says they may work with a full-fine-tuning backend).
- **Qwen 3 multi-turn**: its chat template removes `<think>` tokens from earlier turns, which complicates training. The page suggests splitting each turn into a separate history with `additional_histories` (Chapter 7, Section 7).

The README also notes that Gemma 3 does not appear to be supported for now.

---

## 5. Will it fit? A rough memory check

The ART docs give **no minimum GPU memory**, so you have to estimate. A useful first filter is the size of the frozen base model's weights alone:

```
weights memory (GB)  =  parameters (billions)  ×  bytes per parameter
```

Computed with a short script:

| Model | bf16 (2 bytes) | 8-bit (1 byte) | 4-bit (0.5 byte) |
|---|---|---|---|
| 0.6B | 1.2 GB | 0.6 GB | 0.3 GB |
| 3B | 6.0 GB | 3.0 GB | 1.5 GB |
| 7B | 14.0 GB | 7.0 GB | 3.5 GB |
| 14B | 28.0 GB | 14.0 GB | 7.0 GB |
| 27B | 54.0 GB | 27.0 GB | 13.5 GB |
| 32B | 64.0 GB | 32.0 GB | 16.0 GB |
| 70B | 140.0 GB | 70.0 GB | 35.0 GB |

**These numbers are a lower bound, not a requirement.** They leave out vLLM's KV cache (which grows with context length and with how many rollouts run at once), activation memory during training, the LoRA adapter's gradients and optimizer state, and CUDA overhead. I don't know which precision ART uses for a given model, and the docs don't say, so don't read the 4-bit column as "this will run in 4-bit".

How to use the table: if the **bf16 weights alone already exceed your GPU's memory**, that setup will not work without quantization or more GPUs. If they fit with room to spare, start with a small model, run a few steps and watch memory. This is why Chapter 5 suggested a 0.6B model for your first local test.

---

## 6. Shared mode and dedicated mode

On a local setup you have a decision about **how inference and training share your GPUs.**

### Shared mode (one set of GPUs does both)

- The backend **switches GPU memory** between inference and training.
- **Inference pauses during training.** All rollouts for a step finish, then training runs, then the new LoRA is loaded and the next step starts. This is the loop you've seen so far, and it matches the 2048 notebook's note that inference is blocked during training.
- Pro: works on a single GPU. Con: the GPU is idle for one phase while it does the other.

### Dedicated mode (separate GPUs for each job)

- **Training and inference run on separate GPUs.** The docs' example:

```python
from art import TrainableModel
from art.dev import InternalModelConfig
from art.local import LocalBackend

backend = LocalBackend(path="./.art")

model = TrainableModel(
    name="pipeline-localbackend",
    project="my-project",
    base_model="Qwen/Qwen3-0.6B",
    _internal_config=InternalModelConfig(
        trainer_gpu_ids=[0],
        inference_gpu_ids=[1],
    ),
)
```

- `trainer_gpu_ids=[0]` gives GPU 0 to training and `inference_gpu_ids=[1]` gives GPU 1 to inference. The page doesn't explain these settings further.
- The leading underscore in `_internal_config` and the `art.dev` import path signal that this is an **internal, less stable interface**. Expect it to change.

### Why dedicated mode exists: `PipelineTrainer`

The docs say that with **`PipelineTrainer`**, `LocalBackend` supports **only dedicated mode**, and that ART *rejects* shared mode for it, because shared mode pauses inference during training and the point of a pipeline is to avoid pausing. The page doesn't describe `PipelineTrainer` itself. The idea suggested by its name and this restriction is **overlapping the work**: rollouts for the next step keep running on the inference GPUs while the training GPUs update the model. I'm inferring that from the restriction, not quoting it, so treat the details as unconfirmed. Chapter 24 returns to it when we talk about scaling.

### What happens to in-flight requests

The docs describe the handover precisely, and it is worth knowing:

- In dedicated mode, a new checkpoint becomes the default inference target **only after its LoRA has been reloaded into vLLM.**
- **Requests already in flight keep the adapter they started with.** Only later requests route to the newest step.

A consequence: when inference and training overlap, a single rollout is generated by one adapter version, but different rollouts in the same step could come from different versions. (This is my reading of the described behavior, not something the page spells out.)

### Choosing a mode

| Situation | Lean towards |
|---|---|
| One GPU | Shared |
| Two or more GPUs and you want to keep inference busy during training | Dedicated |
| You plan to use `PipelineTrainer` | Dedicated (required) |
| You're just learning the loop | Shared, the simplest |

---

## 7. Checkpoints

### What gets saved

Each training step saves a **LoRA checkpoint**, which the docs say is typically **80-150 MB**. `model.get_step()` tells you the current step, and a restarted run resumes from it. Where the checkpoint lives depends on the backend: W&B Artifacts for serverless, your `path` directory for local. The docs warn that checkpoint behavior is backend-specific, so **`save_checkpoint` doesn't behave identically across backends**.

### Deleting checkpoints

Left alone, checkpoints pile up. The docs estimate about **6 GB for 50 steps** without deletion and about **240 MB** with per-step deletion. Those figures are consistent with 120 MB per checkpoint (my check: 50 × 120 MB = 6.0 GB, and 2 × 120 MB = 240 MB). At the docs' range of 80-150 MB, 50 checkpoints come to 4.0-7.5 GB, and keeping two comes to 160-300 MB.

```python
await model.register(backend)

# Default: keep the most recent checkpoint and the one with the highest val/reward
await model.delete_checkpoints()

# Rank by a metric of your choice, e.g. inside the training loop after model.log(...)
await model.delete_checkpoints(best_checkpoint_metric="train/reward")
```

What it does, per the docs:

- By default it ranks checkpoints by **`val/reward`** and **keeps the best one plus the most recent one**, deleting the rest.
- `best_checkpoint_metric` lets you rank by any metric you pass. The 2048 notebook uses `"train/reward"`, because it has no validation split.
- With the default, **validation must log a `val/reward` metric**, or there is nothing to rank by (this is the ART skill guidance's wording).
- The docs say the example works with both backends.
- **Deleted checkpoints generally can't be recovered.** Be careful about deleting while you are still deciding which one is best.

### Checkpoint forking (experimental)

Forking starts a **new** training run from an **existing** model's checkpoint. The docs list three reasons: training went off track and you want to restart from a known-good point, you want to try different hyperparameters from a specific step, or you want to branch several experiments from the same checkpoint.

```python
new_model = art.TrainableModel(name="my-model-v2", project="my-project", base_model="...")

await backend._experimental_fork_checkpoint(
    new_model,
    from_model="my-model-v1",
    not_after_step=500,      # use the latest checkpoint at or before step 500
    verbose=True,
)
await new_model.register(backend)
```

Check this against the docs before using it. I read the page's argument list (`from_model` is required; `from_project`, `from_s3_bucket`, `not_after_step` and `verbose` are optional) but not the exact signature, including whether the new model is passed first as written above. The underscore in `_experimental_fork_checkpoint` and the page's own "experimental" label mean the API may change. Only checkpoint files are copied; training logs and trajectories are not. The page only shows forking with `LocalBackend`, and I can't tell you whether serverless supports it. (The page's own example also has a variable-name slip, creating `low_lr_model` and then registering `model`; register the new model.)

---

## 8. Cost: what the docs actually say

Cost is where you should be most careful with what you read:

- The ART FAQ says RL "can often be more expensive than other training methods like SFT for a given dataset size", and that in ART's own experiments, **training runs often cost between $15 and $200 in GPU time.** That is a broad, self-reported range from the maintainers' experiments, not a quote for your task.
- The serverless page describes **preview terms** (free adapter training, paid inference and storage) with no prices. See Section 3.
- On a local GPU, cost is the GPU time you pay for (a purchase, or a cloud rental by the hour) plus your own time managing it. A hypothetical example, with an **illustrative** rate that is *not* a quoted price: 8 GPU-hours at $2.50 per hour is $20.

The same FAQ gives a useful feasibility rule: **open-source models should already complete the task at least 30% of the time** before you use ART. A task far outside the model's current ability is unlikely to train efficiently, which is Chapter 3's "dead group" problem again: if almost every rollout scores the same low value, there is little to learn from.

> **Stale FAQ line.** The same FAQ says "the initial release assumes that the frontend and backend are running on the same machine with a GPU available." That predates the serverless backend and is no longer true. It is a good reminder that individual docs pages age at different rates.

---

## 9. Code that works with either backend

Because the client code is identical, you can choose the backend with one setting. This helper picks by argument or by an environment variable; I executed only its error path (an unknown name raises a clear `ValueError`), and the real imports are lazy, so it was **not** run against an ART install.

```python
import os


def make_backend(kind: str | None = None):
    """Return an ART backend chosen by name or by the ART_BACKEND env var."""
    kind = (kind or os.environ.get("ART_BACKEND", "serverless")).lower()
    if kind == "serverless":
        from art.serverless.backend import ServerlessBackend
        return ServerlessBackend()            # reads WANDB_API_KEY from the environment
    if kind == "local":
        from art.local import LocalBackend
        return LocalBackend(path=os.environ.get("ART_PATH", "./.art"))
    raise ValueError(f"unknown backend {kind!r}; use 'serverless' or 'local'")
```

Usage:

```python
backend = make_backend()                      # ART_BACKEND=local python train.py
model = art.TrainableModel(name="agent-001", project="my-task", base_model="...")
await model.register(backend)
```

**Remember that `base_model` must suit the backend**: a 14B model that is valid on serverless may be too big for your local GPU, and a model you train locally may not be on the serverless list. Keep the model name in configuration alongside the backend choice.

### What changes when you switch

| Thing | What to re-check |
|---|---|
| Base model | Serverless list vs your GPU memory |
| Checkpoint location | W&B Artifacts vs `./.art` |
| `delete_checkpoints`, forking | Behavior and support may differ by backend |
| Throughput and rollout concurrency | Serverless scales for you; locally you are limited by one GPU's inference speed |
| Debugging | Local gives you files and logs on disk; serverless gives you W&B traces |
| Cost model | Preview billing vs your own GPU cost |

---

## 10. Choosing a backend: a decision guide

Work down the questions in order:

1. **Do you have a capable NVIDIA GPU available?** If no, use serverless.
2. **Is your preferred base model on the serverless list?** If not, and your GPU can hold it, go local.
3. **Must data stay on your own infrastructure?** I did not read any data-handling terms for the serverless service (the page I read doesn't state them), so if this is a requirement, **check the provider's terms yourself**. Local is the safe default.
4. **Do you want to modify or inspect the training stack?** Local.
5. **Do you want the fastest path to a first result with no setup?** Serverless.
6. **Is this a long-running production workload?** Price both carefully with current numbers before deciding.

**A sensible course path:** serverless for Chapters 6, 10 and the RULER chapters (you want the lesson, not the infrastructure), then local once you want to learn the memory and mode decisions in this chapter hands-on.

---

## 11. Common mistakes

| Mistake | What to do instead |
|---|---|
| Treating the Models page and the notebooks as the same source of truth | Check both; ask on Discord when they differ |
| Budgeting from preview pricing | Re-check pricing before scaling |
| Assuming a local GPU "has enough memory" without arithmetic | Do the weights-only estimate first, then test with a small model |
| Using dedicated-mode settings (`_internal_config`) as if they were stable | Treat them as internal; re-read the docs after upgrades |
| Deleting checkpoints before you've chosen the best one | Keep a validation metric, and delete only after you're sure |
| Switching backends but keeping a base model that isn't valid there | Keep `base_model` in config next to the backend choice |
| Expecting `delete_checkpoints` or forking to work identically everywhere | Test on your backend with a throwaway run |
| Training on a task the model almost never completes | Use the FAQ's rule of thumb (at least about 30% success), or add an SFT warm-up (Chapter 22) |

---

## 12. Exercises

**Exercise 1: Compare, don't recite.**
Without looking back, fill in this table for your own situation: GPU available (Y/N), base model you'd like, whether it is on the serverless list, and which backend you'd choose. Then justify the choice in two sentences.

**Exercise 2: Memory arithmetic.**
You have a single 24 GB GPU and want to train a 14B model. (a) What are the bf16 weights alone? (b) What does that tell you? (c) What would you try first?

<details>
<summary>Answer</summary>
(a) 14 × 2 = 28 GB, which is already more than 24 GB before the KV cache, activations or optimizer state. (b) It cannot fit in bf16 on that GPU. (c) Use serverless, or a smaller model such as a 7B (14 GB of weights, which leaves headroom), or a quantized setup if ART supports it for your model; check the docs, since this chapter did not confirm quantization support.
</details>

**Exercise 3: Checkpoint budget.**
A run saves a 120 MB checkpoint at each of 200 steps. How much storage do you use (a) with no deletion, and (b) if you call `delete_checkpoints` after every step to keep two?

<details>
<summary>Answer</summary>
(a) 200 × 120 MB = 24 GB. (b) 2 × 120 MB = 240 MB.
</details>

**Exercise 4: Reading the in-flight rule.**
A dedicated-mode run has just finished training step 7, and vLLM is still reloading the step 7 adapter. A rollout started a moment earlier is still generating. Which adapter does it use? Which adapter would a rollout that starts after the reload finishes use?

<details>
<summary>Answer</summary>
The in-flight rollout keeps the adapter it started with (step 6). A rollout started after the reload completes uses the newest (step 7).
</details>

**Exercise 5: Spot the drift.**
Find at least three places in this chapter's sources where two documents disagree or where one looks out of date (hint: model names, product names, the FAQ, a code typo). For each, write down which source you'd trust and why.

**Exercise 6: Make the helper yours.**
Extend `make_backend` so that `"local"` also accepts a `dedicated` option that reads two lists of GPU ids from environment variables and returns the matching `_internal_config` for the model. Think about what you would have to change in model creation, since the setting lives on the *model*, not the backend.

**Exercise 7: Your project.**
For your project from Chapter 1, decide on a backend using the Section 10 guide. Write down the base model, the reason, and the first thing you'd check if it didn't work.

---

## 13. Chapter recap

- The backend **serves the model (vLLM), trains it (GRPO) and manages GPU memory**. Your rollouts, rewards and loop are identical on either backend.
- **`ServerlessBackend`** needs no GPU, stores checkpoints as W&B Artifacts and hosts them for inference. It supports a **short list of models**, was described as a **public preview** with free adapter training and paid inference and storage, and is branded differently across docs.
- **`LocalBackend`** runs vLLM plus Unsloth or torchtune on your GPU, stores weights and logs in `path`, and supports many more models, within your memory.
- Estimate fit with **weights memory = parameters × bytes per parameter**, and remember it is only a lower bound.
- **Shared mode** pauses inference during training; **dedicated mode** gives training and inference separate GPUs, and is required for `PipelineTrainer`. In-flight requests keep their starting adapter until a reload completes.
- **Checkpoints** are 80-150 MB each. `delete_checkpoints` keeps the best (by `val/reward` or your chosen metric) and the latest; **forking** is experimental.
- ART's FAQ says training runs often cost **$15-$200** in GPU time, and suggests the model should **already succeed at least about 30% of the time**.
- Docs, notebooks and the README **drift apart**. Cross-check, and verify anything you depend on.

## Key terms

| Term | Meaning |
|---|---|
| Backend | The component that runs vLLM inference and GRPO training |
| `ServerlessBackend` | Managed remote training and inference through W&B (also branded under CoreWeave) |
| `LocalBackend` | Training and inference on your own GPU machine |
| Shared mode | Inference and training take turns on the same GPUs; inference pauses during training |
| Dedicated mode | Training and inference run on separate GPUs |
| `PipelineTrainer` | A trainer that, in `LocalBackend`, requires dedicated mode |
| `_internal_config` | An internal model option, where GPU assignments are set for dedicated mode |
| Checkpoint | The LoRA saved at a training step (typically 80-150 MB) |
| `delete_checkpoints` | Removes old checkpoints, keeping the best and the latest |
| Checkpoint forking | Starting a new run from an existing model's checkpoint (experimental) |
| Public preview | A service stage whose billing and limits may change |

## Further reading

- ART Backend: https://art.openpipe.ai/fundamentals/art-backend/
- Supported models: https://art.openpipe.ai/resources/models/
- Deleting checkpoints: https://art.openpipe.ai/features/checkpoint-deletion/
- Checkpoint forking: https://art.openpipe.ai/features/checkpoint-forking/
- FAQ: https://art.openpipe.ai/getting-started/faq/
- Multi-node deployment: https://art.openpipe.ai/getting-started/multi-node/
- Serverless training (hosted on CoreWeave docs): https://docs.coreweave.com/products/post-training/serverless-training.md

---

**Next:** [Chapter 9: Training Configuration](chapter-09-training-configuration.md) covers the settings that shape a run: learning rate, group size, how many scenarios per step, batch sizing, and what ART's defaults do.
