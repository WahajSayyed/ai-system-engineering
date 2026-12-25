# Chapter 5: Environment Setup

**Part 1: Foundations | Level: Beginner | Estimated time: 45-60 minutes (plus install time)**

---

## Learning objectives

By the end of this chapter you will be able to:

1. Choose a setup path (Colab with serverless, your own machine with serverless, or a local GPU) that suits your hardware and goals.
2. Create the accounts and keys you need (a Weights & Biases API key for the serverless path).
3. Install `openpipe-art` correctly, including the right extra for a local GPU.
4. Run a short script that confirms your environment is ready.
5. Find your way around the ART repository, the docs and the example notebooks.
6. Recognize and fix the most common setup problems.

> **Version note.** This chapter follows the ART documentation and the repository's `pyproject.toml` at the time of writing (package `openpipe-art`, version 0.5.20). Package versions, extras and CUDA builds change often, so if a command here fails, check the install page at art.openpipe.ai first.
>
> **What was and wasn't tested.** The commands below come from the ART docs and `pyproject.toml`. The helper scripts were syntax-checked, but I could not run the installation itself in the environment used to write this course (it had no route to PyPI). Treat the first install on your machine as the real test, and use the troubleshooting table in Section 9 if something differs.

---

## 1. Pick your path

There are three ways to get started. Choose by asking "do I have a strong NVIDIA GPU?" and "do I want to learn the loop first or manage infrastructure first?"

| Path | Where your agent code runs | Where training runs | Needs a GPU yourself? | Best for |
|---|---|---|---|---|
| **A. Colab + serverless** | Google Colab | W&B Training (managed, autoscaling GPUs) | No | Your first run; zero install |
| **B. Your machine + serverless** | Your laptop or server | W&B Training | No | Building your own agent project |
| **C. Local GPU** | Your GPU machine | Same machine (vLLM + Unsloth or torchtune) | **Yes** | Full control, no external training service |

**Recommendation for this course:** start with **Path A** for Chapter 6 (it's the officially documented quickstart), then use **Path B** for your own experiments. Move to **Path C** when you want to learn the local backend in Chapter 8, or if you already have the hardware.

Recall from Chapter 4 that the choice is only about the **backend**. Your agent code looks the same on all three paths.

---

## 2. What you need

| Requirement | Path A | Path B | Path C |
|---|---|---|---|
| Google account (for Colab) | Yes | No | No |
| Weights & Biases (W&B) account and API key | Yes | Yes | Optional (for logging) |
| Python 3.12 or newer | Handled by Colab | Yes | Yes |
| NVIDIA GPU and drivers | No | No | Yes |
| Terminal and package manager | No | Yes | Yes |

About Python: `pyproject.toml` lists `requires-python` as 3.12 or later, so make sure your interpreter is at least that.

---

## 3. Path A: Colab with serverless (the quickstart)

This is the fastest route to a working training run. The docs' quick start trains a model to play **2048** and lists, at the time of writing: a training time of about 2 hours, a reading time of about 15 minutes, and a cost of "free". It says the W&B free tier covers the services used, and no credit card is required.

### Step 1: Get a W&B API key

1. Create a free account at wandb.ai.
2. Copy your API key from your account settings (the "authorize" page shows it).
3. Keep it private. Anyone with the key can use your account.

### Step 2: Understand what W&B provides here

The quickstart uses four W&B services, and it helps to know why:

| W&B service | Its job in ART |
|---|---|
| **Training** | Autoscaling GPUs for both inference and training (this is `ServerlessBackend`) |
| **Models** | Logs metrics such as reward over time |
| **Weave** | Records traces of your model's calls, so you can read individual rollouts |
| **Artifacts** | Stores your LoRA checkpoints |

### Step 3: Open the notebook and run it

1. Open the 2048 notebook in Colab:
   `https://colab.research.google.com/github/openpipe/art-notebooks/blob/main/examples/2048/2048.ipynb`
2. Paste your key into the notebook's **Environment Variables** cell.
3. Press **Run all**.
4. Open your W&B workspace to watch traces and metrics. The docs say to expect visible progress within the first **20-30 steps**.

You don't need to understand every cell yet. Chapter 6 walks through the notebook line by line.

> The docs' quickstart describes training Qwen3 14B Instruct, while the repository README currently lists a Qwen 3.6 27B serverless version of the same notebook. Notebooks get updated, so the exact model you see may differ from this text. That's expected.

---

## 4. Path B: your own machine with serverless

Use this when you want to write your own agent code locally but still train on managed GPUs.

### Step 1: Create an isolated environment

Always use a virtual environment so ART's dependencies don't collide with other projects. With the standard library:

```bash
python3.12 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python --version                 # should print 3.12 or newer
```

If you use `uv`, an equivalent is `uv venv --python 3.12` followed by `source .venv/bin/activate`.

### Step 2: Install the client

For the serverless backend, the docs say you need no extras:

```bash
pip install openpipe-art
```

### Step 3: Set your key

```bash
export WANDB_API_KEY="your_key_here"      # Windows PowerShell: $env:WANDB_API_KEY="your_key_here"
```

The docs for `ServerlessBackend` say you can pass the key as an argument or set `WANDB_API_KEY` in the environment. The environment variable is safer, because it keeps the key out of your source code and out of version control.

### Step 4: Run the sanity check

Save this as `check_setup.py`:

```python
# check_setup.py: confirm the ART client environment is ready
import os
import sys
import importlib.metadata as md

print("Python:", sys.version.split()[0])
assert sys.version_info >= (3, 12), "ART's pyproject requires Python 3.12 or newer"

print("openpipe-art:", md.version("openpipe-art"))

import art
print("art imported from:", art.__file__)

from art.serverless.backend import ServerlessBackend  # noqa: F401
print("ServerlessBackend import: OK")

print("WANDB_API_KEY set:", bool(os.environ.get("WANDB_API_KEY")))
```

Run it with `python check_setup.py`. You want to see your Python version, the installed `openpipe-art` version, "ServerlessBackend import: OK" and `WANDB_API_KEY set: True`.

This script only checks the install and the key. It does not contact W&B or start training; you'll do that in Chapter 6.

---

## 5. Path C: a local GPU

Use this if you have an NVIDIA GPU machine and want training to stay on it. The docs describe **CUDA 12** and **CUDA 13** builds.

### Step 1: Check your GPU stack

```bash
nvidia-smi          # shows your driver version, GPU and the highest CUDA version it supports
```

If `nvidia-smi` fails, fix your NVIDIA driver before anything else; nothing below will work without it.

### Step 2: Install with the backend extra

For CUDA 12 (the docs' command, pointing at PyTorch's cu128 wheel index):

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cu128 "openpipe-art[backend]"
```

For CUDA 13, the docs say to use the `backend-cu130` extra with the PyTorch `cu130` index:

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cu130 "openpipe-art[backend-cu130]"
```

(The CUDA 13 line is assembled from the docs' description of the extra and index. If it errors, copy the exact command from the install page.)

The `[backend]` extra pulls in the GPU training stack: Unsloth, PEFT, TRL, bitsandbytes, torchao, accelerate, Weights & Biases, transformers and related tools. That is a large download, so expect it to take a while.

### Step 3: Check that PyTorch sees the GPU

Save as `check_gpu.py`:

```python
# check_gpu.py: confirm PyTorch can use your GPU
import torch

print("torch:", torch.__version__)
print("built for CUDA:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU 0:", torch.cuda.get_device_name(0))
    props = torch.cuda.get_device_properties(0)
    print("GPU 0 memory (GB):", round(props.total_memory / 1e9, 1))
```

If `CUDA available` is `False`, you most likely have a driver, CUDA-version or wheel mismatch (see Section 9).

### Step 4: Use the local backend

```python
import art
from art.local import LocalBackend

backend = LocalBackend(path="./.art")     # logs and weights are stored here
model = art.TrainableModel(
    name="agent-001",
    project="my-first-project",
    base_model="Qwen/Qwen3-0.6B",         # a small model is a good first test
)
await model.register(backend)             # run inside an async function or notebook
```

The install page also shows importing `LocalBackend` from `art.local.backend`. Chapter 4 used `art.local`. If one import path fails on your version, try the other.

> **How much GPU memory do you need?** The docs don't give a single minimum, because it depends on the base model, context length, rollouts running in parallel, and whether training and inference share one GPU. Start with a small model (such as the 0.6B model above) to validate your pipeline, then scale up. Chapters 8 and 24 cover memory planning.

---

## 6. Extras: what the install options mean

ART's `pyproject.toml` defines several optional "extras". You choose at most one that matches your situation, because **several extras conflict with each other** (for example `backend` and `megatron`) and cannot be installed together.

| Install | What it's for |
|---|---|
| `openpipe-art` | The client; also all you need for the **serverless** backend |
| `openpipe-art[backend]` | Local GPU training and inference, CUDA 12.8 |
| `openpipe-art[backend-cu130]` | Same, built for CUDA 13.0 |
| `openpipe-art[plotting]` | Adds matplotlib and seaborn for charts |
| `openpipe-art[langgraph]` | LangGraph integration (Chapter 20) |
| `openpipe-art[tinker]` | Tinker integration |
| `openpipe-art[megatron]` / `[megatron-cu130]` | Megatron-style distributed training; advanced, and the docs say it requires Python 3.12 and a CUDA toolkit supplied by the image |
| `openpipe-art[distributed]` / `[distributed-cu130]` | Distributed training stack |

For this course you will mostly use the bare package (serverless) or `[backend]` (local). We'll touch `[langgraph]` in Chapter 20 and the distributed options in Chapter 24.

---

## 7. Tour of the repository and docs

### The main repository: `github.com/OpenPipe/ART`

| Folder | What's in it |
|---|---|
| `src/` | The library source (`art` package): what you'll read in Chapter 26 |
| `docs/` | Source of the documentation site |
| `examples/` | Example projects, including 2048 and Tic Tac Toe |
| `dev/` | Development projects such as `art-e` (the email agent from Chapter 19) |
| `docker/`, `vllm_runtime/`, `skypilot-config.yaml` | Infrastructure: containers, vLLM runtime and cloud launch configuration |
| `tests/`, `scripts/` | Tests and helper scripts |
| `pyproject.toml` | Package metadata, Python requirement and extras |
| `CONTRIBUTING.md` | How to contribute |

### The notebooks: `github.com/OpenPipe/art-notebooks`

The Colab notebooks live in a separate repository, with one per example. The README lists them with descriptions. These are the ones we'll use:

| Notebook | Used in |
|---|---|
| 2048 | Chapter 6 |
| Tic Tac Toe, Codenames | Chapter 12 |
| ART•E (email agent, RULER) | Chapters 15 and 19 |
| MCP•RL | Chapter 20 |
| ART•E with LangGraph | Chapter 20 |
| AutoRL (RULER) | Chapter 21 |
| Distillation, SFT+RL (Summarizer) | Chapter 22 |

### The docs: `art.openpipe.ai`

The pages you'll use most:

- **Getting started:** About, Installation & Setup, Quick Start
- **Fundamentals:** The ART client, the ART backend, and RULER (`/fundamentals/ruler`)
- **Integrations:** for example LangGraph
- **Metrics:** the page on tracking metrics that the quickstart links to

### Community

The README links a **Discord** server for questions and bug reports. Open issues and PRs are on GitHub.

---

## 8. Keep your keys safe and your projects tidy

A few habits that will save you pain later:

- **Never commit keys.** Put `WANDB_API_KEY` in your environment, a `.env` file listed in `.gitignore`, or Colab's secrets, not in notebooks you share. The ART repo ships a `.env.example`, which is a good template to copy.
- **One virtual environment per project.** ART's dependency pins (for example `openai` below 3.0 and `litellm` in a bounded range) can conflict with other packages.
- **Pin your versions.** Once something works, record it: `pip freeze > requirements.lock.txt`. ART moves quickly and a pinned, working setup is valuable.
- **Keep a project name constant** per task (`project=` in `TrainableModel`, from Chapter 4) so metrics from different runs line up in W&B.
- **Keep a setup log.** Note the date, ART version, Python version, GPU and what worked. You'll thank yourself when something breaks after an upgrade.

---

## 9. Troubleshooting

| Symptom | Likely cause | What to try |
|---|---|---|
| `No matching distribution found for openpipe-art` | Python older than 3.12, or no network access to PyPI | Check `python --version`; create the venv with Python 3.12+; check proxy and firewall settings |
| `ModuleNotFoundError` for `art.local` internals or `unsloth`, `vllm` | Installed without the `[backend]` extra | Reinstall with the backend extra and the right PyTorch index (Section 5) |
| `pip` error saying extras conflict or dependency resolution fails | Mixed incompatible extras (e.g. `backend` plus `megatron`) | Use a fresh virtual environment with one extra only |
| `torch.cuda.is_available()` is `False` | Driver missing or too old, or a CPU-only PyTorch wheel was installed | Run `nvidia-smi`; reinstall with the matching CUDA index URL; use a fresh environment |
| Wrong CUDA build (e.g. you have CUDA 13 but installed `[backend]`) | The extra and the CUDA toolkit target different versions | Use `[backend-cu130]` with the cu130 index, or the reverse |
| Authentication error from `ServerlessBackend` | `WANDB_API_KEY` missing, mistyped or expired | Re-export the key and rerun the check script; regenerate the key in W&B |
| Colab run stops or loses progress | Session timed out or disconnected | Reconnect and rerun; the docs say `model.get_step()` lets a run resume from the latest step |
| Out-of-memory error on a local GPU | Model too large for your GPU, or too many concurrent rollouts | Switch to a smaller base model; reduce concurrency (Chapters 9 and 24) |
| Import path error for `LocalBackend` | Different version uses a different module path | Try `from art.local import LocalBackend` and `from art.local.backend import LocalBackend` |
| Anything strange right after a fresh install | Version drift, since ART updates frequently | Check the docs and GitHub issues; ask on Discord with your versions and the full error text |

When asking for help, always include: your OS, Python version, `openpipe-art` version, GPU and driver (for local runs), and the **full** error text.

---

## 10. Exercises

**Exercise 1: Choose your path.**
Write two or three sentences stating which path you'll use for Chapter 6 and why, based on your hardware and goals.

**Exercise 2: Install and verify.**
Complete the setup for your chosen path. For Paths B and C, run `check_setup.py` (and `check_gpu.py` for Path C). Record the output in your setup log. For Path A, run the 2048 notebook's first cells (installation and environment variables) and confirm they complete without error.

**Exercise 3: Extras puzzle.**
A teammate wants LangGraph integration and local GPU training on CUDA 12. Based on Section 6, can they install `[langgraph]` and `[backend]` as separate extras? What would you advise them to check?

<details>
<summary>Answer</summary>
The docs say several extras conflict (for example `backend` and `megatron`), but `langgraph` is a lightweight addition (langchain-core, langgraph, langchain-openai) and is not listed as conflicting with `backend`. So requesting both in one command, `"openpipe-art[backend,langgraph]"`, is the natural thing to try, but this course has not verified that combination. Do it in a fresh environment and read the resolver output carefully, since extras and pins change between versions.
</details>

**Exercise 4: Repo scavenger hunt.**
In the ART repo, find (a) the `.env.example` file, (b) the folder containing the `art-e` email agent, (c) the folder that holds the 2048 example, (d) the declared Python requirement in `pyproject.toml`. Note each location.

**Exercise 5: Read the quickstart.**
Open the Quick Start page and write down (a) the four W&B services it lists, (b) the model it trains, (c) the expected training time, (d) the point at which you should see visible progress.

<details>
<summary>Answer</summary>
(a) Training, Models, Weave, Artifacts. (b) Qwen3 14B Instruct (at the time of writing; notebooks update). (c) About 2 hours. (d) Within the first 20-30 steps.
</details>

**Exercise 6: Break it on purpose (safely).**
In a throwaway environment, unset `WANDB_API_KEY` and rerun `check_setup.py`. What do you see? Then set it again. Knowing what a missing key looks like makes it much easier to diagnose later.

---

## 11. Chapter recap

- There are three setup paths: **Colab + serverless** (zero install, best first run), **your machine + serverless** (no GPU needed), and **local GPU** (full control, needs NVIDIA hardware).
- The serverless path needs only `pip install openpipe-art` and a **W&B API key**; the local path needs the `[backend]` extra (or `[backend-cu130]`) with the matching PyTorch CUDA index.
- ART requires **Python 3.12+** per its `pyproject.toml`. Some extras conflict, so use a fresh virtual environment and one extra at a time.
- The W&B services used by the quickstart are **Training, Models, Weave and Artifacts**.
- Two small scripts, `check_setup.py` and `check_gpu.py`, confirm your environment before you spend time or money on training.
- The repo holds the library (`src/`), examples (`examples/`, `dev/`) and infrastructure; the notebooks live in `art-notebooks`; the docs are at `art.openpipe.ai`; Discord is the place to ask for help.
- Guard your keys, pin your versions and keep a setup log.

## Key terms

| Term | Meaning |
|---|---|
| `openpipe-art` | The PyPI package name for ART |
| Extra | An optional install group, written like `openpipe-art[backend]` |
| W&B | Weights & Biases: provides the serverless training, logging and checkpoint storage |
| `WANDB_API_KEY` | The environment variable holding your W&B key |
| CUDA | NVIDIA's GPU computing platform; ART's local extras target specific CUDA builds |
| Virtual environment | An isolated Python environment for one project |
| Colab | Google's hosted notebook service, used for the quickstart |

## Further reading

- Installation and setup: https://art.openpipe.ai/getting-started/installation-setup
- Quick start (2048): https://art.openpipe.ai/getting-started/quick-start
- ART repository: https://github.com/OpenPipe/ART
- Example notebooks: https://github.com/OpenPipe/art-notebooks
- PyTorch install selector (for matching CUDA builds): https://pytorch.org/get-started/locally/

---

**Next:** [Chapter 6: Your First Training Run (2048)](chapter-06-your-first-training-run-2048.md) opens the 2048 notebook and walks through it line by line: the game environment, the rollout, the reward and the training loop, so you know exactly what each cell is doing.
