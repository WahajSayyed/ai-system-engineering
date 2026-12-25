# Chapter 4: The ART Mental Model

**Part 1: Foundations | Level: Beginner | Estimated time: 60-75 minutes**

---

## Learning objectives

By the end of this chapter you will be able to:

1. Name the main objects in ART (`TrainableModel`, `Trajectory`, `TrajectoryGroup`, backend) and say what each one is for.
2. Explain the split between the **client** (your code) and the **backend** (GPU work), and what runs where.
3. Describe what a LoRA checkpoint is and how new checkpoints reach the inference engine.
4. Explain why ART's client is OpenAI-compatible, and why that makes it easy to add to an existing agent.
5. Read ART's canonical training loop and say what each line does.
6. Choose between `LocalBackend` and `ServerlessBackend` at a conceptual level.

Prerequisites: Chapters 1-3. You do not need a GPU or an ART install yet; Chapter 5 sets that up. The code here is for reading, not running.

> **Version note.** The class names and snippets in this chapter follow the ART documentation at the time of writing (art.openpipe.ai, repo v0.5.x). ART is under active development, so arguments can change. When something doesn't match your installed version, the docs are the authority.

---

## 1. The big picture in one table

Everything in ART is built from a handful of objects. Here they are, with the vocabulary from earlier chapters.

| Object | What it is | RL term from Chapters 2-3 |
|---|---|---|
| **Scenario** | One task your agent should solve (your own data class) | The initial state / prompt |
| **Rollout function** | Your code that runs the agent once on a scenario and returns a `Trajectory` | Episode |
| **`art.Trajectory`** | The messages of one run plus its `reward` | A trajectory with its return |
| **`art.TrajectoryGroup`** | Several trajectories for the **same** scenario | The group GRPO compares |
| **`art.TrainableModel`** | The client-side handle for the model being trained | The policy |
| **Backend** | The component that runs vLLM inference and does the GRPO update | The learning algorithm and the compute |

If you remember only one sentence from this chapter, make it this one:

> **You write scenarios, a rollout function and a reward. ART turns groups of trajectories into a better model.**

---

## 2. Client and backend

ART splits the work into two parts.

**The client** is the part that lives in your code. Per the docs, it is a lightweight object for running inference and training against a local or remote backend. Its stated goal is to *integrate RL into existing codebases*. It is where your agent runs, where your tools execute and where your reward is computed. It doesn't need a GPU.

**The backend** does the heavy lifting. According to the docs, it generates tokens at inference time, updates the agent's weights from past performance, and manages GPU memory as it switches between inference and training.

```
┌───────────────────────── YOUR MACHINE (no GPU needed) ─────────────────────────┐
│                                                                                │
│   scenarios ──► rollout() ──► Trajectory (+ reward) ──► TrajectoryGroup        │
│                    │   ▲                                      │                │
│                    │   │ completions                          │ groups         │
│                    ▼   │                                      ▼                │
│              model.openai_client()                       backend.train(...)    │
└────────────────────┬───▲──────────────────────────────────────┬────────────────┘
                     │   │                                      │
        chat requests│   │tokens                                │ trajectories
                     ▼   │                                      ▼
┌──────────────────────── BACKEND (GPU) ─────────────────────────────────────────┐
│                                                                                │
│        vLLM inference server  ◄──── loads newest LoRA ◄──── GRPO training      │
│        (serves current LoRA)                                (updates LoRA)     │
│                                                                                │
└────────────────────────────────────────────────────────────────────────────────┘
```

A terminology note: the README and earlier chapters say "client and server". The docs now call the second part the **backend**, "rather than a separate server". Same idea, and you'll see both words. This course uses *backend* from here on.

### Why the split is useful

- **Your agent code stays where it is.** You don't have to move your tools, databases or business logic onto a GPU box.
- **You can train from a laptop.** The client runs anywhere that runs Python; the backend can be a managed service or a rented GPU.
- **You can swap backends** without changing the agent code (Section 8).

---

## 3. `TrainableModel`: the handle for what you're training

`art.TrainableModel` creates the client-side object for your model. From the docs:

```python
import art

model = art.TrainableModel(
    name="agent-001",             # how it shows up in W&B and other tools
    project="my-agentic-task",    # keep constant across all models for one task
    base_model="OpenPipe/Qwen3-14B-Instruct",   # the model you start from
)
```

Three fields to understand:

- **`base_model`**: the pretrained model that training starts from. It stays frozen; ART trains a LoRA adapter on top of it (Section 7).
- **`name`**: the identity of this particular training run or model version. Think `agent-001`, `agent-002`.
- **`project`**: groups related runs so their metrics are comparable.

Then you attach it to a backend:

```python
backend = LocalBackend()          # or ServerlessBackend()
await model.register(backend)
```

`register` is the moment the client connects to the backend and "wires up" inference and training for this model.

**Starting from an SFT adapter.** The docs note that you can pass the local directory of an SFT LoRA adapter as `base_model`, and ART will load it as the initial checkpoint. This helps small models that get near-zero reward at the start of RL, because rollouts with all-zero rewards give no learning signal (recall dead groups from Chapter 3). Chapter 22 covers SFT warm-ups.

---

## 4. Inference through an OpenAI-compatible client

Your agent needs to call the model. ART gives you a standard OpenAI-style client:

```python
openai_client = model.openai_client()

chat_completion = await openai_client.chat.completions.create(
    messages=messages,
    model=model.get_inference_name(),
    max_tokens=100,
    timeout=100,
    tools=[...],
)
```

Two things matter here.

**1. It's the same API you already use.** If your agent already calls `chat.completions.create` with messages and tools, you swap in `model.openai_client()` and `model.get_inference_name()`. That is a large part of why ART says it integrates into *existing* code.

**2. It always hits the latest checkpoint.** `model.openai_client()` routes requests to the vLLM server on your registered backend. As training updates the weights, new LoRA versions load onto the backend automatically, so your requests reach the newest model without any code change on your side.

---

## 5. Scenarios, rollouts and trajectories

### Scenario

A **scenario** is one task instance. ART doesn't prescribe its shape; it's your own class (the docs use a simple class with a couple of fields). For an email agent it might hold a question and the ID of the inbox it applies to. The docs suggest having at least about 10 representative scenarios.

### Rollout function

A **rollout function** takes the model and one scenario, runs the agent once, and returns a `Trajectory`. Here is the shape from the docs:

```python
async def rollout(model: art.Model, scenario: Scenario) -> art.Trajectory:
    openai_client = model.openai_client()

    trajectory = art.Trajectory(
        messages_and_choices=[
            {"role": "system", "content": "..."},
            {"role": "user",   "content": "..."},
        ]
    )

    # generate a completion using the client
    chat_completion = await openai_client.chat.completions.create(
        messages=trajectory.messages(),
        model=model.get_inference_name(),
    )
    choice = chat_completion.choices[0]
    trajectory.messages_and_choices.append(choice)

    # determine how well the agent did during this particular run
    agent_performance_score: float = ...
    trajectory.reward = agent_performance_score

    return trajectory
```

Reading it line by line:

1. Create a `Trajectory` seeded with the system and user messages (the **initial state**).
2. Call the model through the ART client to get a completion (an **action**).
3. Append the model's `choice` to the trajectory. For a real agent, you'd loop here: run tools, append their results, call the model again, until the task ends.
4. Compute a score and store it in `trajectory.reward`. This is where your reward function, or RULER, plugs in.

### Trajectory

A `Trajectory` holds the conversation of one run plus its `reward`. Two details:

- Its field is called **`messages_and_choices`**. Messages you write (system, user, tool results) are plain dicts. The model's own outputs are appended as the `choice` objects returned by the client. Keeping the model's outputs distinct from everything else lets ART identify what the model generated, which is what the training update is applied to (Chapter 3, Section 10).
- `trajectory.messages()` gives you the plain message list to pass back into the next model call.

Higher-reward trajectories get their behavior reinforced; lower-reward ones get discouraged.

---

## 6. Trajectory groups and `gather_trajectory_groups`

A **`TrajectoryGroup`** is the set of trajectories produced from the **same scenario**. That is the GRPO group from Chapter 3: the unit that supplies the baseline.

The docs' example uses 8 rollouts per scenario. With 2 scenarios, one training step gathers:

| | Rollout 1 | Rollout 2 | ... | Rollout 8 |
|---|---|---|---|---|
| **Scenario A** (one group) | traj | traj | ... | traj |
| **Scenario B** (one group) | traj | traj | ... | traj |

That is 2 groups with 8 trajectories each, 16 trajectories in total. The docs confirm this with the printed output: `num train groups: 2` and `length of each train group: 8`.

**`art.gather_trajectory_groups`** is the helper that runs all these rollouts **concurrently** and returns the groups. Concurrency matters because rollouts spend most of their time waiting on model calls and tools; running them in parallel is what keeps training fast.

---

## 7. The training loop, annotated

Here is the loop from the docs. Read it as the code version of Chapter 1's "try, score, update, repeat".

```python
async def train():  # train for 50 steps
    for _ in range(await model.get_step(), 50):

        # 1. TRY: run 8 rollouts per scenario, concurrently,
        #    and bundle each scenario's rollouts into a group
        train_groups = await art.gather_trajectory_groups(
            (
                art.TrajectoryGroup(rollout(model, scenario) for _ in range(8))
                for scenario in scenarios
            ),
            pbar_desc="gather",
        )

        # 2. UPDATE: send the groups to the backend and wait for training
        result = await backend.train(model, train_groups, learning_rate=1e-5)

        # 3. LOG: record trajectories and metrics (e.g. to W&B)
        await model.log(
            train_groups, metrics=result.metrics, step=result.step, split="train"
        )

        # once backend.train finishes, the backend has loaded the new LoRA
        # into inference, and the loop continues with the improved model
```

Where is the "score" step? It's inside `rollout`, where `trajectory.reward` is set. So the loop is:

| Chapter 1 phrase | Where it happens |
|---|---|
| Try | `gather_trajectory_groups` calls your `rollout` many times |
| Score | Inside `rollout`, setting `trajectory.reward` |
| Update | `backend.train(...)` runs GRPO on the groups |
| Repeat | The `for` loop; `model.get_step()` lets a run resume from where it stopped |

Two small points:

- `model.get_step()` returns the model's current training step, so restarting the script continues from the last checkpoint instead of from zero.
- `learning_rate=1e-5` is passed per training call. Chapter 9 covers this and the other settings.

> **Pause during training?** In Chapter 1 we said inference pauses during training. That is true when training and inference share GPUs ("shared mode"): the backend switches memory between the two. The docs also describe a **dedicated mode** where training and inference run on separate GPUs, and a new checkpoint becomes the default for inference only after its LoRA is reloaded into vLLM; requests already in flight keep the adapter they started with. We return to this in Chapters 8 and 24.

---

## 8. The backend, in detail

ART provides two backend classes.

### `ServerlessBackend`

Trains remotely on autoscaling GPUs, through W&B Training. Use it when your agent runs on a machine without a strong GPU, which covers most laptops and production servers. It needs a W&B API key, passed as an argument or set as the `WANDB_API_KEY` environment variable.

```python
from art.serverless.backend import ServerlessBackend

backend = ServerlessBackend(api_key="my-api-key")   # or rely on WANDB_API_KEY
```

LoRA checkpoints are saved automatically as W&B Artifacts and can be deployed for inference on W&B Inference.

### `LocalBackend`

Runs on the same machine as your agent, so that machine needs a capable GPU. It runs a **vLLM** server plus either **Unsloth** or **torchtune** for training. It stores trajectory logs and model weights in a local directory:

```python
from art.local import LocalBackend

backend = LocalBackend(
    in_process=False,   # True: shut the backend down when your client process ends
    path="./.art",      # where logs and weights are stored
)
```

(The docs page writes `in_process: False` with a colon, which is not valid Python call syntax; the correct form is `in_process=False`.)

### Same code either way

Once created, both are used identically:

```python
model = art.TrainableModel(...)
await model.register(backend)
# ... same training code ...
```

That is why you can prototype on one and move to the other. Chapter 8 compares them in depth: cost, speed, control and when each makes sense.

### The pieces inside the backend

| Component | Job |
|---|---|
| **vLLM** | A high-throughput inference engine. Serves the current model and handles many concurrent requests, which is essential when you run groups of rollouts in parallel |
| **Trainer (Unsloth or torchtune)** | Performs the GRPO update, producing a new LoRA |
| **LoRA storage** | Holds each step's adapter so it can be loaded into vLLM and kept as a checkpoint |

---

## 9. LoRA: what actually gets trained

ART doesn't retrain all the weights of a 14B-parameter model. It trains a **LoRA adapter** (Low-Rank Adaptation).

The idea: for a large weight matrix `W` (say 4096 × 4096), keep `W` frozen and learn a small *update* expressed as the product of two thin matrices:

```
W_effective = W + B · A
              where A is (r × 4096) and B is (4096 × r), and r is small (the "rank")
```

A quick size comparison, as an illustration for one 4096 × 4096 matrix:

| | Trainable parameters | Share of the full matrix |
|---|---|---|
| Full matrix | 16,777,216 | 100% |
| LoRA, rank 16 | 2 × 4096 × 16 = 131,072 | about 0.78% |
| LoRA, rank 8 | 2 × 4096 × 8 = 65,536 | about 0.39% |

What that buys you, in an RL setting:

- **Memory:** far fewer trainable parameters means far less optimizer state and gradient memory.
- **Small checkpoints:** a step's adapter is small to save, store and ship.
- **Hot-swapping:** vLLM can load a new adapter onto the already-loaded base model without reloading the base weights, which is how "the newest LoRA is loaded after each step" works.
- **Easy rollback:** every step is a separate adapter, so you can go back to an earlier one.

In ART's vocabulary, the **checkpoint** is the LoRA at a given training step. `model.get_step()` tells you which one you're on.

---

## 10. Putting it all together: who owns what

| Concern | Lives in | Your responsibility? |
|---|---|---|
| Scenarios (the tasks) | Client | Yes |
| The agent logic and tools | Client | Yes |
| The reward (hand-written or RULER) | Client | Yes |
| Collecting rollouts concurrently | Client (`gather_trajectory_groups`) | Mostly ART |
| Serving the model (vLLM) | Backend | No |
| The GRPO update | Backend | No |
| Saving and loading LoRA checkpoints | Backend | No |
| Logging metrics (W&B, etc.) | Client (`model.log`) plus integrations | Light |

Notice the pattern: the parts specific to *your problem* sit on the client side, and the generic RL machinery sits in the backend. That is the design.

---

## 11. Common misconceptions

**"ART has to run on a GPU machine."**
Only the backend needs GPUs. With `ServerlessBackend` your agent can run on an ordinary laptop. With `LocalBackend` the machine needs a capable GPU.

**"ART replaces my agent framework."**
No. ART wraps your existing agent code with a training loop. You keep your tools and structure, and swap in ART's OpenAI-compatible client for model calls. (Chapter 20 covers framework integrations such as LangGraph.)

**"The whole model is being retrained."**
No. The base model is frozen. Only a small LoRA adapter changes.

**"A trajectory group is a batch of random rollouts."**
No. A group is the rollouts for the *same scenario*. That's what makes the within-group comparison meaningful.

**"The reward comes from ART."**
You supply it (or use RULER). ART trains on whatever reward you give it, which is why reward design is such a big topic later in the course.

**"I must write the training loop myself."**
The loop shown here is short, but ART handles everything that is hard about it. Newer versions also include a `PipelineTrainer` for overlapping inference and training; we'll meet it in Chapters 8 and 24. For now, the basic loop is the right mental model.

---

## 12. Exercises

**Exercise 1: Label the diagram.**
Without looking back, redraw the client/backend picture from Section 2. Mark where each of these lives: scenarios, `rollout`, reward computation, vLLM, the GRPO update, LoRA storage, `model.log`.

<details>
<summary>Answer</summary>
Client: scenarios, `rollout`, reward computation, `model.log`. Backend: vLLM, the GRPO update, LoRA storage.
</details>

**Exercise 2: Counting trajectories.**
A training step uses 6 scenarios with 8 rollouts each. (a) How many groups are there? (b) How many trajectories? (c) Each rollout makes about 5 model calls; roughly how many model calls does one step make?

<details>
<summary>Answer</summary>
(a) 6 groups. (b) 6 × 8 = 48 trajectories. (c) 48 × 5 = about 240 model calls per step, which is why concurrency and a fast inference engine matter.
</details>

**Exercise 3: LoRA arithmetic.**
For a 2048 × 2048 weight matrix, how many trainable parameters does a rank-16 LoRA add, and what fraction of the full matrix is that?

<details>
<summary>Answer</summary>
Full matrix: 2048 × 2048 = 4,194,304. LoRA: 2 × 2048 × 16 = 65,536, which is about 1.56% of the full matrix.
</details>

**Exercise 4: Pick the backend.**
For each case, say which backend you'd lean towards and why: (a) you're prototyping on a laptop without a GPU; (b) your agent already runs on a workstation with a large GPU and you want full control and no external service; (c) you want checkpoints stored and deployable without managing servers.

<details>
<summary>Suggested answers</summary>
(a) `ServerlessBackend`: training happens on remote GPUs. (b) `LocalBackend`: it runs vLLM and the trainer on that machine, with logs and weights in a local directory. (c) `ServerlessBackend`: checkpoints are saved automatically as W&B Artifacts and can be served through W&B Inference.
</details>

**Exercise 5: Spot the group.**
In the training loop of Section 7, which expression creates a `TrajectoryGroup`, and what guarantees that all trajectories inside it are for the same scenario?

<details>
<summary>Answer</summary>
`art.TrajectoryGroup(rollout(model, scenario) for _ in range(8))`. The generator calls `rollout` 8 times with the *same* `scenario`, so every trajectory in that group shares it.
</details>

**Exercise 6: Docs reading.**
Open the ART documentation (art.openpipe.ai) and find the pages for the client and backend fundamentals. Write down two settings or options mentioned there that this chapter did not cover. We'll come back to them in Chapters 8 and 9.

**Exercise 7: Sketch your own rollout.**
For the project from Chapter 1, Exercise 4, write pseudocode for your `rollout` function: what's in the scenario, what messages go in the initial trajectory, which tools the agent calls, and where the reward gets computed.

---

## 13. Chapter recap

- ART has a **client** (your code: scenarios, rollouts, rewards) and a **backend** (vLLM inference plus the GRPO trainer plus checkpoint storage).
- **`TrainableModel`** (`name`, `project`, `base_model`) is the client-side handle; **`model.register(backend)`** connects it to a backend.
- The **OpenAI-compatible client** (`model.openai_client()`) makes ART easy to add to existing agents and always reaches the latest LoRA.
- A **rollout** function runs the agent once and returns a **`Trajectory`** with a `reward`. Its `messages_and_choices` keep the model's own outputs distinct from other messages.
- A **`TrajectoryGroup`** holds the rollouts for the same scenario, the group GRPO compares. **`gather_trajectory_groups`** runs them concurrently.
- The training loop is: gather groups, `backend.train(...)`, log, repeat.
- **`ServerlessBackend`** trains on remote autoscaling GPUs; **`LocalBackend`** trains on your own GPU with vLLM plus Unsloth or torchtune.
- What changes during training is a small **LoRA adapter**; each step's adapter is a checkpoint that is loaded into vLLM.

## Key terms

| Term | Meaning |
|---|---|
| Client | The part of ART inside your code: runs the agent, computes rewards, sends data |
| Backend | The part that serves the model (vLLM) and trains it (GRPO) |
| `TrainableModel` | Client-side handle for the model being trained |
| Scenario | One task instance for the agent |
| Rollout function | Your function that runs the agent once and returns a `Trajectory` |
| `Trajectory` | Messages and choices of one run, plus its `reward` |
| `TrajectoryGroup` | The trajectories for one scenario, compared against each other |
| `gather_trajectory_groups` | Helper that runs rollouts concurrently and collects groups |
| `ServerlessBackend` | Managed remote training via W&B Training |
| `LocalBackend` | Training and inference on your own GPU |
| vLLM | High-throughput LLM inference engine used by the backend |
| LoRA | Small trainable adapter on top of a frozen base model |
| Checkpoint | The LoRA at a given training step |
| Shared vs dedicated mode | Training and inference sharing GPUs vs using separate GPUs |

## Further reading

- ART client documentation: https://art.openpipe.ai/fundamentals/art-client
- ART backend documentation: https://art.openpipe.ai/fundamentals/art-backend
- ART repository: https://github.com/OpenPipe/ART
- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models* (2021), arXiv:2106.09685
- vLLM project: https://github.com/vllm-project/vllm

---

**Next:** [Chapter 5: Environment Setup](chapter-05-environment-setup.md) installs `openpipe-art`, compares Colab, a local GPU and serverless, and tours the repo and docs so you're ready to run your first training job in Chapter 6.
