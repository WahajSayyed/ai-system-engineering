# Chapter 1: Why Train Agents with RL?

**Part 1: Foundations | Level: Beginner | Estimated time: 45-60 minutes**

---

## Learning objectives

By the end of this chapter you will be able to:

1. Explain why LLM agents are unreliable on multi-step tasks, and why that gets worse as tasks get longer.
2. Compare three ways to improve an agent: prompting/workflow engineering, supervised fine-tuning (SFT), and reinforcement learning (RL).
3. Describe the "on-the-job training" idea behind ART.
4. Sketch ART's training loop at a high level.
5. Say where RULER fits, in one sentence.
6. Decide whether RL is the right tool for a given problem.

No code needs to run in this chapter. There is one short preview snippet, and everything in it is explained properly later.

---

## 1. The problem: agents are unreliable

A chatbot answers one question. An **agent** works toward a goal over many steps: it reads a request, decides which tool to call, reads the result, decides what to do next, and eventually produces an answer or takes an action.

Examples:

- An email assistant that searches your inbox, opens relevant messages and answers "When is my flight to Berlin?"
- A support bot that looks up an order, checks the refund policy and issues a refund.
- A coding agent that edits files, runs tests and fixes failures.
- A game-playing agent that makes dozens of moves in a row.

Agents are powerful, but they have a reliability problem that comes from simple arithmetic.

### Errors compound

Suppose an agent does each step correctly 95% of the time. That sounds good. Over a 10-step task, the chance that every step is correct is:

```
0.95 ^ 10 ≈ 0.60
```

So the whole task succeeds only about 60% of the time. At 20 steps it drops to about 36%. A model that looks strong on single questions can still be frustrating as an agent.

The failures also tend to be of a particular kind:

- Calling the wrong tool, or the right tool with bad arguments
- Giving up too early, or looping without making progress
- Ignoring information that was already in the context
- Making things up when a search returned nothing
- Not knowing the quirks of *your* tools, data and policies

Most of these are not general intelligence problems. They are **"this model has never practiced this specific job"** problems.

---

## 2. Three ways to improve an agent

### 2.1 Prompting and workflow engineering

You write a better system prompt, add examples, restructure the workflow, add retries and validation steps, or break the task into smaller sub-agents.

**Strengths**

- Fast to start, with no training infrastructure
- Works with any hosted model
- Easy to inspect and edit

**Weaknesses**

- Brittle: a prompt tuned for today's failures can break on tomorrow's inputs
- Long prompts cost tokens and latency on every call
- You are limited by the base model's ability; a prompt can't teach a skill the model lacks
- It depends on you guessing what the model needs to be told

### 2.2 Supervised fine-tuning (SFT)

You collect examples of good behavior (input, ideal trajectory or output) and train the model to imitate them.

**Strengths**

- Reliable when you have lots of high-quality demonstrations
- Simple training objective and mature tooling
- Good for teaching format and style, and for distilling a big model into a small one

**Weaknesses**

- You need demonstrations, and for multi-step agents they are expensive to produce (a full, correct tool-use trajectory per example)
- The model can only imitate what it was shown; it never discovers a better strategy than the demonstrator's
- Imitation is *off-policy*: the model trains on situations a good demonstrator reaches, but at test time it makes its own mistakes and ends up in situations it was never trained on

### 2.3 Reinforcement learning (RL)

You let the model attempt the task many times, score each attempt, and update the model to make high-scoring behavior more likely.

**Strengths**

- Learns from **outcomes**, so you don't need a gold trajectory for each example, only a way to say how well an attempt went
- Trains on the model's **own** attempts, including its own mistakes and recoveries (*on-policy*)
- Can discover strategies the demonstrator didn't use
- Optimizes the thing you actually care about, such as task success

**Weaknesses**

- Needs a **reward signal**, which is often the hardest part (Chapters 11-13 and all of Part 4)
- Needs more compute and more moving parts than SFT
- Can be unstable, and the model can learn to exploit loopholes in the reward ("reward hacking")

### Side-by-side

| | Prompting | SFT | RL |
|---|---|---|---|
| What you supply | Instructions | Example trajectories | A way to score attempts |
| Model weights change? | No | Yes | Yes |
| Learns from its own mistakes? | No | No | Yes |
| Can exceed the demonstrator? | No | Rarely | Yes |
| Typical bottleneck | Prompt brittleness | Data collection | Reward design |
| Setup effort | Low | Medium | Higher |

These are not mutually exclusive. A common pattern is: good prompt, then optional SFT warm-up, then RL. ART supports SFT warm-ups too (Chapter 22).

---

## 3. What RL gives an agent: "on-the-job training"

OpenPipe describes ART's goal as giving your agents **on-the-job training**. The analogy is useful.

Imagine hiring a capable new employee. They are smart and well-read, but they don't know your systems. You can:

- **Hand them a thick manual** (prompting). Helpful, but they have to re-read it every day.
- **Show them recordings of experts doing the job** (SFT). Useful, but recordings are costly to make, and watching isn't the same as doing.
- **Let them do the real job, and tell them how each attempt went** (RL). Over time they learn which searches work in your inbox, which tool arguments your API expects and when to stop searching and answer.

RL is the third option. The agent practices the actual task in the actual environment, with your actual tools, and gets better.

> **Key idea:** RL turns "how well did this attempt go?" into a training signal, so the agent can improve from experience instead of only from instructions or imitation.

---

## 4. Where ART fits

Running RL on an agent by hand means solving several engineering problems at once: serving the model fast for many rollouts, collecting multi-step conversations, grouping them, computing the RL update, saving checkpoints and reloading them into the inference server.

**ART (Agent Reinforcement Trainer)** is an open-source framework (Apache-2.0) that handles this plumbing so you can focus on your agent, your environment and your reward. It uses **GRPO** (Group Relative Policy Optimization) for training. ART's stated aim is to let you add RL to *existing* Python applications without restructuring them.

### Client and server

ART splits into two parts:

- **Client:** an OpenAI-compatible client that lives inside your code. Your agent talks to it like any chat-completions API.
- **Server:** runs separately on a GPU machine. It serves the latest version of your model with vLLM and also does the training.

That separation means you can run your agent code on a laptop while the heavy GPU work happens elsewhere (a local GPU, a rented one, or a managed service).

### The training loop

```
        ┌────────────────────────────────────────────────────┐
        │                                                    │
        ▼                                                    │
 1. INFERENCE (rollouts)                                     │
    Your agent code runs many tasks in parallel,             │
    calling the model through the ART client.                │
    Every message is stored in a Trajectory.                 │
    When a rollout ends, you assign it a reward.             │
        │                                                    │
        ▼                                                    │
 2. TRAINING                                                 │
    Trajectories are grouped and sent to the server.         │
    The server runs a GRPO update on the model's LoRA.      │
    The new LoRA is saved and loaded into vLLM.              │
        │                                                    │
        └────────────────────────────────────────────────────┘
                     repeat for N iterations
```

In words:

1. **Inference:** your code runs the agent on a batch of tasks, several times each. Each run produces a **trajectory**: the full sequence of system, user and assistant messages (and tool calls). When a run finishes, your code assigns it a **reward**.
2. **Training:** the trajectories for the same task are bundled as a **group**. The server compares them against each other and updates the model to make the better ones more likely. While this happens, inference pauses.
3. The updated model (a **LoRA** adapter on top of the base model) is loaded back into the inference engine, and the loop repeats.

Chapters 3 and 4 cover each of these terms in depth. For now, remember the shape of the loop: **try, score, update, repeat.**

---

## 5. Where RULER fits

Step 1 above says "assign a reward". For a game of 2048 that's easy: the score or the highest tile is available directly. For an email assistant, a support agent or a research agent, there may be no simple formula for "how good was that attempt?"

You have two choices: write a scoring function by hand (often slow, subtle and error-prone) or use **RULER**.

> **RULER (Relative Universal LLM-Elicited Rewards)** uses an LLM as a judge. It looks at a *group* of trajectories for the same task and **ranks them against each other**, producing reward scores without a hand-written reward function.

Two ideas in the name matter:

- **Relative:** the judge compares attempts within a group instead of assigning absolute scores. GRPO is itself a relative method, so the two fit together naturally.
- **Zero-shot:** it works out of the box with no labeled data and no task-specific reward code, and you can customize the judge's rubric if you need to.

OpenPipe reports that RULER combined with GRPO outperforms prompted frontier models on several agent benchmarks, and beats hand-tuned rewards on most of them. These are the project's own reported results, so treat them as promising evidence, not a guarantee for your task. Part 4 covers how to test that on your own problem.

---

## 6. A worked example (conceptual): the email agent

OpenPipe's **ART•E** project trained an email-search agent. In their write-up, a fine-tuned Qwen 2.5 14B model beat OpenAI's o3 on this task. We'll study it fully in Chapter 19; here it just makes the ideas concrete.

**The task:** a user asks a question about their inbox (e.g. "When is the Q3 budget review?"). The agent has tools to search emails and read them, and must give a correct answer with sources.

**Why base models struggle:** they search with poor keywords, read too few or too many emails, give up early, or answer confidently without evidence.

**What RL does here:**

1. For each question, run the agent several times.
2. Score each run (was the answer right? how many steps did it take? did it hallucinate?).
3. Update the model toward the behaviors of the better runs.
4. Repeat across many questions.

After many iterations the agent learns *this inbox's* search habits, which tools to prefer, and when to stop. Nobody wrote those rules into a prompt, and nobody recorded demonstrations. The agent found them through practice.

---

## 7. A first look at the code (preview only)

You don't need to run this yet. It shows how small the surface area of ART is. These lines are adapted from the ART README at the time of writing; exact names and arguments can change between versions, so check the docs (art.openpipe.ai) when you reach Chapter 5.

```python
import art
from art.serverless.backend import ServerlessBackend

# 1. Describe the model you want to train
model = art.TrainableModel(
    project="voice-agent",
    name="agent-001",
    base_model="Qwen/Qwen3.6-27B",
)

# 2. Pick where training and inference run
backend = ServerlessBackend(api_key="your_wandb_api_key")
await model.register(backend)

# 3. Your own code defines a rollout (run the agent, return a trajectory with a reward)
# 4. ART gathers rollouts, trains with GRPO, and updates the model
```

Notice what is *not* here: no training loop written by hand, no GPU configuration, no vLLM setup. Your job is the rollout and the reward. ART handles the rest.

For running on your own GPU, ART also provides a local backend (installed with the `openpipe-art[backend]` extra). Chapter 8 compares the options.

---

## 8. When is RL the right tool?

RL is powerful but not always the first thing to reach for. Use this checklist.

**RL is a good fit when:**

- [ ] The task is multi-step and involves tools, an environment or interaction
- [ ] You can run the task many times cheaply (a simulator, a sandbox, a replayable dataset)
- [ ] You can define or elicit a reasonable signal for "better vs worse" (a verifier, a metric, or an LLM judge like RULER)
- [ ] Prompting has plateaued, or the prompt has grown too long and brittle
- [ ] You want a smaller, cheaper or private model to match a larger one on a *specific* job
- [ ] You don't have (or can't afford) a large set of gold demonstrations

**RL is probably not the right first step when:**

- [ ] A better prompt or a small workflow change hasn't been tried yet
- [ ] The task is single-turn and well served by SFT on existing labeled data
- [ ] You can't run attempts safely or cheaply (real-money transactions, irreversible actions)
- [ ] You have no way to judge outcomes, even approximately
- [ ] The task is changing so quickly that a trained model would go stale

**Rule of thumb:** start with prompting to establish a baseline, then reach for RL when you can describe success but can't easily write down the steps.

---

## 9. Common misconceptions

**"RL teaches the model new facts."**
Mostly no. RL changes *behavior* (how the agent searches, plans and uses tools), not the knowledge stored in the model. If the agent needs facts it doesn't have, give it tools or retrieval.

**"I need thousands of labeled examples."**
You need many *tasks* to practice on, but not gold answers or gold trajectories for each. With RULER you may need no labels at all (see AutoRL in Chapter 21).

**"RL means training from scratch."**
No. ART trains a lightweight LoRA adapter on top of an existing base model, so you start from a capable model and specialize it.

**"A bigger model will always beat a trained small one."**
Not on a narrow task. The ART•E result is an example where a smaller specialized model beat a larger general one. That doesn't hold everywhere, which is why you evaluate (Chapter 25).

**"If the reward goes up, the agent got better."**
Not necessarily. The agent may be exploiting a loophole in the reward ("reward hacking"). You always check behavior and held-out performance too (Chapters 12 and 18).

---

## 10. Exercises

**Exercise 1: Compounding errors.**
Compute the whole-task success rate for per-step accuracy of 90%, 95% and 99% over 5, 10 and 20 steps. What per-step accuracy do you need to reach 90% success over 20 steps?

<details>
<summary>Hint</summary>
Success = p^n. For 90% over 20 steps you need p = 0.9^(1/20) ≈ 0.9947, so roughly 99.5% per step.
</details>

**Exercise 2: Pick the method.**
For each scenario, say whether you'd start with prompting, SFT or RL, and why:

a. A model keeps formatting dates the wrong way in its JSON output; you have 5,000 correct examples.
b. A customer-support agent has to use six internal tools and often picks the wrong one; you have a sandbox but no demonstration data.
c. A one-off summarization of a single report.
d. An agent plays a board game against a simulator.

<details>
<summary>Suggested answers</summary>
a. SFT (lots of labeled examples; a formatting problem). b. Prompting first as a baseline, then RL, probably with an LLM-judge reward like RULER, since there's a sandbox but no demonstrations. c. Prompting. d. RL: a simulator provides cheap rollouts and a clear outcome.
</details>

**Exercise 3: Explore the project.**
Open the ART repository (https://github.com/OpenPipe/ART) and the docs (https://art.openpipe.ai). Find (a) the list of example notebooks, (b) the description of the training loop, (c) the RULER documentation page. Write one sentence on what each contains.

**Exercise 4: Pick your project.**
Write down one agent task from your own work or interests that you'd like to improve with RL. Answer: What are the steps? What tools does it use? How would you tell a good attempt from a bad one? Keep this note. We'll come back to it in Chapter 11 and use it for the capstone.

---

## 11. Chapter recap

- Agents fail more as tasks get longer, because per-step errors compound.
- Prompting is cheap but brittle; SFT needs demonstrations and only imitates; RL learns from outcomes on the model's own attempts.
- ART's idea is **on-the-job training**: the agent practices in its real environment and improves from how each attempt went.
- ART runs a loop of **inference (rollouts, trajectories, rewards)** and **training (GRPO update of a LoRA)**, split across a client (your code) and a server (the GPU).
- **RULER** supplies the reward by having an LLM judge rank a group of attempts relative to each other, removing the need for a hand-coded reward function.
- RL is a strong choice for multi-step, tool-using tasks where you can generate many attempts and judge the outcomes, and a poor first choice when a simple prompt change hasn't been tried.

## Key terms

| Term | Meaning |
|---|---|
| Agent | An LLM that acts over multiple steps, using tools, toward a goal |
| Rollout | One complete attempt at a task |
| Trajectory | The recorded messages and tool calls of a rollout, plus its reward |
| Reward | A number saying how well a rollout went |
| Group | Several rollouts of the same task, compared against each other |
| GRPO | The RL algorithm ART uses; it updates the model based on how each rollout compares to others in its group |
| LoRA | A small trainable adapter on top of a frozen base model |
| RULER | An LLM-as-judge reward that ranks trajectories within a group |
| On-policy | Training on the model's own current behavior |

## Further reading

- ART repository: https://github.com/OpenPipe/ART
- ART documentation: https://art.openpipe.ai
- ART•E: how an email research agent beat o3: https://openpipe.ai/blog/art-e-mail-agent
- RULER: easy mode for RL rewards: https://openpipe.ai/blog/ruler-easy-mode-for-rl-rewards
- ART trainer announcement: https://openpipe.ai/blog/art-trainer

---

**Next:** [Chapter 2: RL Basics for LLM People](chapter-02-rl-basics-for-llm-people.md) covers policy, rollout, reward and return, and why multi-step agents are harder than single-turn chat.
