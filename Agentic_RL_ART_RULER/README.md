# ART and RULER: A Beginner-to-Advanced Course

A 27-chapter, Markdown-based course on **ART** (Agent Reinforcement Trainer, by OpenPipe) and **RULER** (Relative Universal LLM-Elicited Rewards).

- **ART** is an open-source framework for training multi-step LLM agents with reinforcement learning (GRPO).
- **RULER** is a reward function that ships inside ART. It uses an LLM as a judge to rank a group of agent attempts, so you do not have to hand-code a reward.

The two are taught in one curriculum because RULER only makes sense once you understand trajectories, trajectory groups and GRPO. RULER still has its own part (Part 4), so you can return to it on its own.

---

## Who this is for

Developers and ML practitioners who can write Python and call an LLM API, and want to know how to train an agent that gets better at a specific job. No prior reinforcement learning is assumed; Chapters 2-3 build it from scratch.

You do **not** need a GPU to read the course. To run training you need one of: a Weights & Biases account (the serverless backend), a Colab GPU, or your own GPU (Chapter 5 compares them).

---

## What is in this folder

```
README.md                        this file
ART-RULER-Curriculum.md          the chapter list, levels and progress tracker
chapter-01-...md  ...  chapter-27-...md    one Markdown file per chapter
```

Chapters follow a common shape: learning objectives, a note on what was and was not verified, the concepts, code, a lab or worked example, common mistakes, exercises, a recap and key terms. Most end with a pointer to the next chapter; the capstone ends the course.

---

## How to read it

Read the chapters in order the first time. Each one assumes the ones before it.

| If you want... | Read |
|---|---|
| **The essentials of both tools** (short path) | Chapters 1-10, then 14-16 |
| **Everything** (full path) | Chapters 1-27 in order |
| **Reward design only** | 2-3 (background), 11-13, then 14-18 for RULER |
| **RULER only** | 2-4 first, then 11 and 14-18 |
| **To ship something** | 6-10, 19-20, 24-25, then the capstone |
| **To understand the internals** | 3, 8, 9, then 26 |

---

## Chapters

| # | Chapter | Part | Level |
|---|---|---|---|
| 1 | [Why train agents with RL?](chapter-01-why-train-agents-with-rl.md) | 1. Foundations | Beginner |
| 2 | [RL basics for LLM people](chapter-02-rl-basics-for-llm-people.md) | 1. Foundations | Beginner |
| 3 | [From PPO to GRPO](chapter-03-from-ppo-to-grpo.md) | 1. Foundations | Beginner |
| 4 | [The ART mental model](chapter-04-the-art-mental-model.md) | 1. Foundations | Beginner |
| 5 | [Environment setup](chapter-05-environment-setup.md) | 1. Foundations | Beginner |
| 6 | [Your first training run (2048)](chapter-06-your-first-training-run-2048.md) | 2. ART core | Core |
| 7 | [Anatomy of a rollout](chapter-07-anatomy-of-a-rollout.md) | 2. ART core | Core |
| 8 | [Backends: Local vs Serverless](chapter-08-backends.md) | 2. ART core | Core |
| 9 | [Training configuration](chapter-09-training-configuration.md) | 2. ART core | Core |
| 10 | [Metrics and observability](chapter-10-metrics-and-observability.md) | 2. ART core | Core |
| 11 | [Why reward is the hard part](chapter-11-why-reward-is-the-hard-part.md) | 3. Reward design | Reward design |
| 12 | [Hand-written rewards](chapter-12-hand-written-rewards.md) | 3. Reward design | Reward design |
| 13 | [Verifiable vs non-verifiable tasks](chapter-13-verifiable-vs-non-verifiable-tasks.md) | 3. Reward design | Reward design |
| 14 | [RULER concepts](chapter-14-ruler-concepts.md) | 4. RULER | RULER |
| 15 | [Using `ruler_score_group`](chapter-15-using-ruler-score-group.md) | 4. RULER | RULER |
| 16 | [Custom rubrics and prompt design](chapter-16-custom-rubrics-and-prompt-design.md) | 4. RULER | RULER |
| 17 | [RULER failure modes](chapter-17-ruler-failure-modes.md) | 4. RULER | RULER |
| 18 | [Evaluating RULER](chapter-18-evaluating-ruler.md) | 4. RULER | RULER |
| 19 | [Case study: ART•E email agent](chapter-19-case-study-art-e-email-agent.md) | 5. Real-world agents | Intermediate |
| 20 | [Tool-using agents: MCP•RL and LangGraph](chapter-20-tool-using-agents-mcp-rl-and-langgraph.md) | 5. Real-world agents | Intermediate |
| 21 | [AutoRL: zero-data training](chapter-21-autorl-zero-data-training.md) | 5. Real-world agents | Intermediate |
| 22 | [SFT and distillation with ART](chapter-22-sft-and-distillation-with-art.md) | 5. Real-world agents | Intermediate |
| 23 | [Non-agentic models and multi-turn environments](chapter-23-non-agentic-models-and-multi-turn-environments.md) | 5. Real-world agents | Intermediate |
| 24 | [Scaling and cost control](chapter-24-scaling-and-cost-control.md) | 6. Advanced and production | Advanced |
| 25 | [Evaluation, regression testing and deployment](chapter-25-evaluation-regression-testing-and-deployment.md) | 6. Advanced and production | Advanced |
| 26 | [Reading the ART source and contributing](chapter-26-reading-the-art-source-and-contributing.md) | 6. Advanced and production | Advanced |
| 27 | [Capstone project](chapter-27-capstone-project.md) | 6. Advanced and production | Advanced |

All 27 chapters are written. (The progress tracker inside `ART-RULER-Curriculum.md` has not yet been updated to show them as done.)

---

## What you will be able to do

- Explain why RL suits multi-step agents, and how GRPO learns from groups of attempts without a value model.
- Build a rollout, run a training loop on the local or serverless backend, and read the metrics.
- Design rewards (hand-written, verifiable, or LLM-judged with RULER) and recognise reward hacking.
- Evaluate a trained agent against a held-out set with confidence intervals, and decide whether to ship it.
- Read the ART source to check a claim, and take a small change through the contribution process.
- Run a complete project of your own (Chapter 27).

---

## Code in the course

Code blocks are of three kinds, and the chapters say which is which:

1. **Copied from the ART docs or notebooks**, as in Chapter 6's 2048 walkthrough.
2. **Offline labs** that use only the Python standard library and no GPU, such as scripted fake models, reward simulations and the Chapter 26-27 scripts. These were run, and their output is shown in the chapter.
3. **Templates** for your own project. The Chapter 27 template was checked against ART's source for names and keyword arguments, but **has not been run**.

The Chapter 26 and 27 scripts are included in full as appendices inside those chapters; copy them out to use them.

---

## Please read: how far to trust this course

- **Sources differ by chapter.** Most chapters were written from ART's public docs, notebooks and blog posts. Chapters 26 and 27 were written against a clone of the repository (`main` at commit `c7dda22`, 12 October 2026; latest release tag seen: `v0.5.19`). Each chapter opens with a note saying what it did and did not read or run.
- **ART changes quickly.** Class names, defaults and behavior differ between versions. Chapter 26 shows concrete differences between the release tag and `main`. When a sample does not match your install, trust your installed code.
- **Chapter 26 corrects earlier chapters.** Once the source was available, a few earlier statements were checked and found wrong or incomplete (for example, `Trajectory.reward` defaults to `0.0`, not `None`). Read Chapter 26's corrections table after the earlier chapters.
- **Check what was actually run.** Chapters 26 and 27 were written without installing or running ART, and the Chapter 27 simulated runs are constructed, not ART output. Earlier chapters state their own limits in their opening note; read it before relying on a number.
- **Thresholds in the capstone harness are defaults chosen for the course**, not ART recommendations.

---

## Key resources

- ART repository (Apache-2.0): https://github.com/OpenPipe/ART
- ART docs: https://art.openpipe.ai
- RULER docs: https://art.openpipe.ai/fundamentals/ruler
- ART•E blog post: https://openpipe.ai/blog/art-e-mail-agent
- RULER blog post: https://openpipe.ai/blog/ruler-easy-mode-for-rl-rewards
- ART trainer announcement: https://openpipe.ai/blog/art-trainer

---

## Status and licence

- **Status:** complete draft of all 27 chapters, written one at a time on request.
- **Licence:** none has been chosen for the course text. ART itself is Apache-2.0; that licence does not cover this material. Add a licence file before sharing the course publicly.
- **Not affiliated:** this is a learning resource, not an official OpenPipe or Weights & Biases publication.

---

## Where to start

Open [Chapter 1](chapter-01-why-train-agents-with-rl.md). If you are short on time, follow the short path in the table above.
