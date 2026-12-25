# Chapter 22: SFT and Distillation with ART

**Part 5: Real-world agents | Level: Intermediate | Estimated time: 2-3 hours**

---

## Learning objectives

By the end of this chapter you will be able to:

1. Explain what supervised fine-tuning (SFT) optimizes, how it differs from RL, and why loss masking matters.
2. Describe the three uses ART's docs give for SFT: distillation, teaching a style or format, and warming up a model before RL.
3. Describe ART's SFT interfaces: the JSONL file format, `train_sft_from_file`, `create_sft_dataset_iterator` and `train_sft`.
4. Explain why SFT warm-up helps RL when successes are rare, and why distillation is capped by its teacher.
5. Decide when to use SFT, RL, or SFT then RL, and what to check before and after.
6. Read a toy experiment that separates "copies the teacher" from "improves on the teacher", and say what it does and does not show.

Prerequisites: Chapters 3 (group-relative advantages and dead groups), 7 (trajectories), 8 (backends) and 13 (verifiers).

> **Sources and verification.** On 16 October 2026 I read ART's **SFT training** docs page (`fundamentals/sft-training`) through a fetch tool that returns summaries, so I quote only short fragments and cannot vouch for the exact code in its snippets. That page is my only source for ART's SFT interfaces. It reports **no benchmark numbers** and gives **no guidance on choosing learning rates, epochs or batch sizes**. A W&B docs page for serverless SFT redirected to another site and I did not follow it. I **ran nothing against ART**, no real SFT and no real model. The lab is an **offline toy I wrote**: a table-lookup policy, a scripted teacher, and the same group-normalized RL update as earlier chapters.

---

## 1. SFT versus RL, in one comparison

Everything so far was RL: the model tries things, a reward scores them, and training makes good tries more likely. **Supervised fine-tuning (SFT)** is different: you show the model **examples of the output you want** and train it to reproduce them, token by token, by minimizing cross-entropy.

| | SFT | RL (ART's usual loop) |
|---|---|---|
| Learns from | Example outputs someone already has | Its own attempts, scored by a reward |
| Needs | Good examples | A reward (verifier, RULER, hand-coded) and an environment |
| Strength | Fast, cheap, teaches format and style, works when success is rare | Can improve past its examples, optimizes what you measure |
| Weakness | Can't beat its examples, copies their errors | Slow or stuck when it almost never succeeds (dead groups, Chapter 3) |

They are **complements**. The docs page lists three uses for SFT in ART:

1. **Distillation:** train a smaller model on a larger teacher's outputs.
2. **Teaching a specific output style or format.**
3. **Warming up a model before RL.**

---

## 2. What ART's SFT docs describe

*(From the SFT docs page, 16 October 2026, via summaries. I did not run any of it.)*

**Backends.** SFT works on both `LocalBackend` (checkpoints saved as LoRA adapters under `.art/`) and `ServerlessBackend` (managed GPUs, checkpoints as W&B Artifacts, and an inference endpoint). Serverless needs a W&B API key in `WANDB_API_KEY`. `await model.register(backend)` must run before training.

**Data.** Two ways in:

- **A JSONL file.** Each line is a JSON object with a required `messages` list and an optional `tools` list. The **last message must be from the assistant**. Tool calls use `tool_calls` on assistant messages and a `tool` role for results, in the OpenAI chat format (the same shape as Chapter 20's trajectories).
- **In-memory trajectories.** For distillation you build `art.Trajectory` objects with `messages_and_choices` (Chapter 7).

**Loss masking.** Only the assistant's tokens contribute to the loss; system and user tokens are masked automatically. With `assistant_turns="last"`, only the **final** assistant message in each row is trained on, with earlier assistant turns kept as context.

**Functions named on the page:**

- `train_sft_from_file(model, file_path, epochs, batch_size, peak_lr, schedule_type, warmup_ratio, assistant_turns, verbose)`: handles batching and the learning-rate schedule. The page's example uses `epochs=3`, `batch_size=2`, `peak_lr=2e-4`, a cosine schedule and `warmup_ratio=0.1`.
- `create_sft_dataset_iterator(trajectories, peak_lr=2e-4)`: builds a warm-up-plus-decay schedule over the whole dataset and slices it into chunks, each passed to `model.train_sft(chunk.trajectories, chunk.config)`, for per-chunk metrics and finer loss curves.
- `model.train_sft(trajectories, config=art.TrainSFTConfig(learning_rate=5e-5))`: the serverless example. The page does not fully document `TrainSFTConfig`.

**Distillation example.** A teacher (`z-ai/glm-5`, reached through OpenRouter) produces structured-JSON extraction outputs, which are wrapped as trajectories and used to train a student (`Qwen/Qwen3-30B-A3B-Instruct-2507`). The stated motivation is that small models often produce malformed JSON. That is motivation, not a measured result.

**SFT then RL.** The recommended pattern: run `train_sft_from_file` (the example uses 3 epochs), then start the RL loop from `model.get_step()` using `art.gather_trajectory_groups`, `backend.train` and `model.log`. The page's reason it works: **SFT and RL train the same LoRA adapter**, so RL continues from the SFT-updated weights.

A sketch of the shape (reconstructed from the summary; **not run**, import locations and argument details unverified):

```python
# SHAPE ONLY. Values are the page's example values; I have not run this.
await model.register(backend)
await train_sft_from_file(model, "traces.jsonl", epochs=3, batch_size=2,
                          peak_lr=2e-4, schedule_type="cosine", warmup_ratio=0.1)
step = await model.get_step()
# ... then the RL loop from Chapters 7-9, starting at `step`:
#   groups = await art.gather_trajectory_groups(...)
#   await backend.train(model, groups)
```

**Notes on the docs (not resolved, flagged):**

- The page uses `model.train_sft(...)` for the serverless SFT call and `backend.train(...)` for RL, the same inconsistency of style that earlier chapters flagged for `model.train` versus `backend.train`.
- The SFT example's `peak_lr=2e-4` is **more than ten times** the RL learning rates quoted in Chapters 19 and 20 (1.2e-5 and 1e-5). The page gives no guidance, so do not assume SFT and RL learning rates are interchangeable.
- Model names here (`glm-5`, `Qwen3-30B-A3B-Instruct-2507`) differ from other ART pages. Read model names as "what this page says".

---

## 3. Why masking matters

SFT's loss counts tokens. If it counted **every** token in a chat example, much of the learning signal would go to the system prompt, tool definitions and user messages, which the model is never asked to produce. The docs say user and system tokens are masked automatically. The lab's Part A shows how little of a typical example is the assistant's:

```
what counts in the loss             tokens  share of the example
every token (no masking)                41                  1.00
assistant turns only                     9                  0.22
last assistant turn only                 4                  0.10
```

*(An illustration with whitespace-split words standing in for tokens; real tokenizers differ.)* In this made-up example, only **22%** of the example is assistant text, and the **last** turn alone is **10%**. Choosing between all assistant turns and the last one is a real decision: train on all turns when every turn is a good demonstration, on the last turn when earlier turns are context you don't want to imitate (for example, a conversation history where the assistant's earlier replies were weaker).

---

## 4. Distillation and its ceiling

**Distillation** here means: collect a teacher's outputs on your task, then SFT a smaller or cheaper student on them. What you get is the teacher's behaviour, **including its mistakes**. Three consequences:

1. **The student's ceiling is the teacher** (on unfiltered data). It can match the teacher's behaviour, not improve on it.
2. **Systematic teacher errors are copied faithfully.** Random slips average out; consistent habits do not.
3. **Filtering changes this,** if you can tell good outputs from bad: keep only the traces that pass a verifier (Chapter 13) or score well. That is selection, and it needs a reward signal anyway. *(The docs page I read does not describe filtering. This is my suggestion, and the lab tests it only in a toy.)*

---

## 5. Lab: SFT, filtering and warm-up in a toy

**The task.** Emit a 4-token sequence over a 6-token vocabulary; the reward is 1 only if it equals a hidden target. A random policy succeeds **1 time in 1296** (0.0008), so with groups of 8 rollouts almost every group has all-zero rewards: **dead**, no learning signal (Chapter 3).

**The policy** is a table of logits, one softmax per position. **SFT** = gradient steps on the cross-entropy of the teacher's tokens (200 full-batch steps, learning rate 0.5). **RL** = the group-normalized update from earlier chapters (group size 8, learning rate 0.5, one task, no tuning). **Teachers** are scripted: right at each position with some probability, otherwise a random wrong token.

- **Good teacher:** right 90% at every position, so it succeeds 0.9^4 = **0.656**.
- **Biased teacher:** right 90% except at position 3, where it is right only **40%** of the time; it succeeds **0.292**. This stands in for a teacher with a consistent weakness.

### Part B: SFT alone

```
random policy success: 0.0008

good teacher (right 90% per position): the teacher itself succeeds 0.656
  raw teacher traces |  student, all traces |  student, successes only  (avg kept)
                   5 |                0.580 |                    0.961         3.0
                  20 |                0.634 |                    0.966        13.0
                 100 |                0.653 |                    0.966        65.7
                1000 |                0.654 |                    0.966       654.3

biased teacher (position 3 right only 40%): the teacher itself succeeds 0.292
  raw teacher traces |  student, all traces |  student, successes only  (avg kept)
                   5 |                0.263 |                    0.807         1.4
                  20 |                0.282 |                    0.966         5.8
                 100 |                0.294 |                    0.966        29.6
                1000 |                0.291 |                    0.966       290.0
```

- **The student matches the teacher, not more.** Trained on all traces, the student's success converges to the teacher's: 0.654 vs 0.656 (good) and 0.291 vs 0.292 (biased) at 1000 traces. With only 5 raw traces it is a little worse (0.580, 0.263): too few examples to estimate the teacher's habits.
- **Filtering to successes beats the teacher** from the same traces: about **0.96-0.97** for both teachers once a few traces are kept. The biased teacher's weakness disappears because every kept trace has position 3 right.
- **Small numbers hurt filtering.** At 5 raw traces from the biased teacher, only **1.4** traces survive on average, and in **16.5%** of the 200 runs **none** survive (I counted): the student is left untrained at 0.0008, which drags the mean to 0.807. In the runs where at least one survives, the mean is 0.966.
- **0.966 is a training-budget limit, not a data limit.** It is the same for 20 and 1000 traces, because 200 SFT steps do not push a softmax all the way to certainty. More steps would raise it. I did not run that.

### Part C: RL alone versus SFT then RL

```
biased teacher (succeeds 0.292), 100 raw traces, RL 600 steps, group size 8, 100 seeds
start                             success at RL step: 0     100     300     600  first 100 steps: all-fail  all-pass
RL only (from random)                             0.001   0.001   0.220   0.831                       0.99      0.00
SFT on all traces, then RL                        0.290   0.970   0.991   0.996                       0.00      0.48
SFT on successes only, then RL                    0.966   0.984   0.993   0.996                       0.00      0.84

SFT only (no RL) for reference: all traces 0.290
```

The last two columns count the first 100 RL steps and split dead groups into **all-fail** (nothing to learn from) and **all-pass** (nothing left to learn).

- **RL alone** from the random start sits at 0.001 for the first 100 steps (99% of groups are all-fail), then takes off: 0.22 at step 300 and 0.83 at step 600. In this toy it **does** get there, slowly. I did not tune it, and a different learning rate would move the timing.
- **SFT on all traces, then RL** starts at the teacher's 0.290 and reaches **0.970 by step 100**. RL **improved on the teacher** (0.29 to 0.97): the SFT put the policy somewhere with successes in every group, and RL did the rest. No group was all-fail.
- **SFT on successes only, then RL** starts at 0.966 and reaches 0.996 by step 600. **84% of groups in the first 100 steps are all-pass**: the policy is so good that most groups have no spread and RL has little to do.
- **RL alone was still behind at step 600** (0.83, against 0.996 for both warm starts). I did not run longer, so I can't say whether it catches up; what the toy shows is that SFT changed **how fast** RL got there.

What this toy does **not** show, and real runs may:

- **Cost.** It counts steps, not GPU time. An RL step (rollouts, judging, training) costs far more than an SFT step.
- **Forgetting and over-fitting.** A table can't forget other skills or memorize a small dataset's quirks. A real model can.
- **Lost exploration.** A policy made near-deterministic by SFT may produce groups that all look alike (the all-pass column hints at it). I did not test whether that hurts on harder tasks.
- **A hard teacher.** Real teachers make correlated mistakes, drift by prompt, and are expensive. The biased teacher is only the simplest version.

### The code

```python
"""Chapter 22 lab: SFT on teacher traces, and SFT-then-RL, in a toy. Offline, synthetic, no ART, no LLM.

The 'task': emit a 4-token sequence over a 6-token vocabulary; success (reward 1) only if it equals a hidden target.
The 'policy' is a table of logits, one softmax per position. A random policy succeeds with probability (1/6)^4 = 1/1296,
so a group of 8 rollouts is almost always 'dead' (all rewards 0): the sparse-reward situation SFT warm-up is meant to help with.
"""
import numpy as np

L, V = 4, 6
TARGET = np.array([2, 0, 5, 3])


# ---------------- Part A: loss masking (illustration with whitespace 'tokens') ----------------
CHAT = [
    ("system", "You are a billing assistant. Always answer with JSON. Tools available: lookup_invoice(id), refund(id, amount)."),
    ("user", "Please look up invoice 4417 for me."),
    ("assistant", "calling lookup_invoice with id 4417"),
    ("tool", "invoice 4417 total 120 paid yes"),
    ("user", "Thanks. How much was it?"),
    ("assistant", "The total was 120."),
]

def part_a():
    n = {i: len(t.split()) for i, (r, t) in enumerate(CHAT)}
    total = sum(n.values())
    asst = [i for i, (r, t) in enumerate(CHAT) if r == "assistant"]
    all_asst = sum(n[i] for i in asst)
    last = n[asst[-1]]
    print(f"{'what counts in the loss':34s} {'tokens':>7s} {'share of the example':>21s}")
    print(f"{'every token (no masking)':34s} {total:7d} {1.0:21.2f}")
    print(f"{'assistant turns only':34s} {all_asst:7d} {all_asst / total:21.2f}")
    print(f"{'last assistant turn only':34s} {last:7d} {last / total:21.2f}")


# ---------------- policy utilities ----------------
def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True)); return e / e.sum(axis=-1, keepdims=True)

def success_prob(logits):
    P = softmax(logits)
    return float(np.prod(P[np.arange(L), TARGET]))

def teacher_traces(rng, c, n):
    """Teacher is right at position i with prob c[i], otherwise picks one of the other tokens uniformly."""
    out = np.empty((n, L), dtype=int)
    for k in range(n):
        for i in range(L):
            if rng.random() < c[i]:
                out[k, i] = TARGET[i]
            else:
                out[k, i] = rng.choice([t for t in range(V) if t != TARGET[i]])
    return out

def teacher_success(c):
    return float(np.prod(c))


# ---------------- SFT: cross-entropy on the teacher's tokens ----------------
def sft(logits, seqs, epochs=200, lr=0.5):
    """Full-batch gradient ascent on the mean log-likelihood of the traces (equivalently, descent on cross-entropy)."""
    if len(seqs) == 0:
        return logits.copy()
    z = logits.copy()
    counts = np.zeros((L, V))
    for s in seqs:
        counts[np.arange(L), s] += 1
    target_dist = counts / len(seqs)
    for _ in range(epochs):
        z += lr * (target_dist - softmax(z))
    return z


# ---------------- RL: the group-normalised toy from earlier chapters ----------------
def rl(logits, steps, rng, G=8, lr=0.5, record=(0, 100, 300, 600)):
    z = logits.copy()
    curve = {}
    fail100 = pass100 = 0
    for t in range(steps + 1):
        if t in record:
            curve[t] = success_prob(z)
        if t == steps:
            break
        P = softmax(z)
        seqs = np.array([[rng.choice(V, p=P[i]) for i in range(L)] for _ in range(G)])
        r = (seqs == TARGET).all(axis=1).astype(float)
        if r.std() == 0:
            if t < 100:
                if r[0] == 0:
                    fail100 += 1                            # all rollouts failed
                else:
                    pass100 += 1                            # all rollouts succeeded
            continue                                        # dead group: all advantages are 0
        adv = (r - r.mean()) / (r.std() + 1e-8)
        grad = np.zeros((L, V))
        for s, A in zip(seqs, adv):
            for i in range(L):
                g = -P[i].copy(); g[s[i]] += 1.0; grad[i] += A * g
        z += lr * grad / G
    n100 = min(100, steps)
    return z, curve, (fail100 / n100, pass100 / n100)


TEACHERS = {"good teacher (right 90% per position)": np.array([0.9, 0.9, 0.9, 0.9]),
            "biased teacher (position 3 right only 40%)": np.array([0.9, 0.9, 0.4, 0.9])}


# ---------------- Part B: SFT alone ----------------
def part_b(seeds=200):
    print(f"random policy success: {1 / V**L:.4f}")
    for name, c in TEACHERS.items():
        print(f"\n{name}: the teacher itself succeeds {teacher_success(c):.3f}")
        print(f"  {'raw teacher traces':>18s} | {'student, all traces':>20s} | {'student, successes only':>24s} {'(avg kept)':>11s}")
        for n in (5, 20, 100, 1000):
            a, b, kept = [], [], []
            for s in range(seeds):
                rng = np.random.default_rng(s)
                tr = teacher_traces(rng, c, n)
                ok = tr[(tr == TARGET).all(axis=1)]
                a.append(success_prob(sft(np.zeros((L, V)), tr)))
                b.append(success_prob(sft(np.zeros((L, V)), ok)))
                kept.append(len(ok))
            print(f"  {n:18d} | {np.mean(a):20.3f} | {np.mean(b):24.3f} {np.mean(kept):11.1f}")


# ---------------- Part C: RL alone vs SFT then RL ----------------
def part_c(seeds=100, n_raw=100, steps=600):
    c = TEACHERS["biased teacher (position 3 right only 40%)"]
    print(f"biased teacher (succeeds {teacher_success(c):.3f}), {n_raw} raw traces, RL {steps} steps, group size 8, {seeds} seeds")
    print(f"{'start':32s} {'success at RL step: 0':>22s} {'100':>7s} {'300':>7s} {'600':>7s} {'first 100 steps: all-fail':>26s} {'all-pass':>9s}")
    arms = ("RL only (from random)", "SFT on all traces, then RL", "SFT on successes only, then RL")
    for arm in arms:
        curves, fails, passes = [], [], []
        for s in range(seeds):
            rng = np.random.default_rng(1000 + s)
            tr = teacher_traces(rng, c, n_raw)
            ok = tr[(tr == TARGET).all(axis=1)]
            z0 = np.zeros((L, V))
            if arm.startswith("SFT on all"):
                z0 = sft(z0, tr)
            elif arm.startswith("SFT on successes"):
                z0 = sft(z0, ok)
            _, cv, d = rl(z0, steps, rng)
            curves.append([cv[k] for k in (0, 100, 300, 600)]); fails.append(d[0]); passes.append(d[1])
        m = np.mean(curves, axis=0)
        print(f"{arm:32s} {m[0]:22.3f} {m[1]:7.3f} {m[2]:7.3f} {m[3]:7.3f} {np.mean(fails):26.2f} {np.mean(passes):9.2f}")
    print("\nSFT only (no RL) for reference:", end=" ")
    a = np.mean([success_prob(sft(np.zeros((L, V)), teacher_traces(np.random.default_rng(1000 + s), c, n_raw))) for s in range(seeds)])
    print(f"all traces {a:.3f}")


if __name__ == "__main__":
    print("== A. which tokens count in the SFT loss =="); part_a()
    print("\n== B. SFT alone: teacher quality, filtering and number of traces =="); part_b()
    print("\n== C. RL from scratch vs SFT warm-up then RL =="); part_c()
```

Run with `python ch22_sft_lab.py` (about 70 seconds). Names are mine.

**What I changed while building it.** My first version reported a single "dead groups" share, and the warm-started runs showed 48% and 84%, which looked like a problem until I realized most of them were **all-pass** groups, not all-fail ones. I split the column into the two kinds. The numbers are otherwise the same as the first run.

---

## 6. Decision guide

| Situation | A reasonable first move |
|---|---|
| You have good demonstrations, and the task is mainly about **format or style** | SFT alone, then check it |
| The base model almost never succeeds, so RL groups are dead | Small SFT warm-up (from a teacher or hand-written traces), then RL |
| You have a strong teacher and want a cheaper model | Distill, **filtering** to good traces if you can verify them |
| You have a reward but no demonstrations | RL (with RULER, Chapters 14-16, if the reward is hard to code) |
| You want to beat your teacher | SFT then RL, with the reward doing the improving |
| The teacher's outputs can't be verified or you can't use them | RL only; be careful about training on unchecked outputs |

*(My decision table, built from the docs' three uses plus the lab. Not an ART recommendation beyond "SFT warm-up, then RL".)*

---

## 7. Checklist for an SFT or distillation run

1. **Read the traces.** At least 20, by eye, before training. Look for the teacher's consistent habits (Part B's biased teacher).
2. **Filter when you can verify** (Chapter 13) or rank (Chapter 14), and report how many traces survived.
3. **Keep the chat format identical to inference.** The `tools` list in the JSONL must match the tools the agent will see (Chapter 20).
4. **Choose which turns to train on** (`assistant_turns`): all of them or only the last.
5. **Don't borrow RL learning rates.** The page's SFT example is more than ten times the RL rates in earlier chapters, and gives no selection guidance. Start from its example values only as a starting point and watch the loss.
6. **Hold out data.** Keep some tasks or inputs out of SFT so you can tell learning from memorizing (Chapter 18). *(My advice.)*
7. **Check the teacher's terms.** Training on another model's outputs may be restricted by its terms of use. *(My advice, not from the docs; read the terms for your teacher.)*
8. **Evaluate before and after,** on the same held-out set, with the base model as a baseline.
9. **If RL follows, start RL from `model.get_step()`,** and log the reward and group spread from step 0 (Chapter 10). Check that groups are not dead in either direction.
10. **Mind the cost.** SFT is cheap per step; generating teacher traces and judging may not be.

---

## 8. Common mistakes

1. **Expecting a distilled student to beat its teacher** without filtering or RL.
2. **Copying the teacher's systematic errors** because nobody read the traces.
3. **Too few traces,** especially after filtering (1.4 survivors from 5).
4. **Training on system and user tokens** (or not knowing they're masked).
5. **Mismatched chat or tools format** between SFT and inference.
6. **Reusing an RL learning rate for SFT, or the reverse.**
7. **Judging SFT only by training loss.**
8. **Treating "RL got there anyway" as a reason to skip SFT:** the lab's RL-only run did reach 0.83, only slowly. Whether SFT is worth it depends on cost.
9. **Over-reading the toy.** It shows direction, not size.

---

## 9. Exercises

1. **A worse teacher.** Make position 3's teacher accuracy 0.1. What does the filtered student do at 20 raw traces? How many traces survive?
2. **Train longer.** Raise the SFT steps from 200 to 2000. Does the 0.966 ceiling move? What does that tell you about the docs' `epochs` parameter?
3. **Group size.** Rerun Part C with groups of 4 and 16. How does RL alone change, and why?
4. **RL learning rate.** Halve and double the RL learning rate. Does the gap between "RL only" and "SFT then RL" at step 100 change?
5. **Partial filtering.** Instead of keeping only exact successes, keep traces with at least 3 correct positions. What happens to the student, and what does that say about a partial-credit filter?
6. **Mask it.** Write a function that takes a list of `(role, text)` messages and returns the share of tokens under each of the three masking choices in Part A. Use a real tokenizer if you have one.
7. **Design.** For a task you care about, decide: SFT only, RL only, or SFT then RL? List what data, reward and held-out check each would need.

---

## 10. Chapter recap

- **SFT** trains on example outputs (cross-entropy on assistant tokens), **RL** on rewards for its own attempts. They complement each other.
- ART's docs list three uses: **distillation, style or format, and warm-up before RL**. SFT runs on both `LocalBackend` and `ServerlessBackend`.
- Data is JSONL with `messages` (and optional `tools`), last message from the assistant, or in-memory trajectories. Only assistant tokens count; `assistant_turns="last"` trains on the final turn only.
- Interfaces named: `train_sft_from_file`, `create_sft_dataset_iterator`, `model.train_sft`. SFT and RL train the **same LoRA adapter**, so RL can continue from the SFT weights (`model.get_step()`).
- The page gives **no results and no learning-rate guidance**; its SFT example rate is over ten times the RL rates in earlier chapters.
- In my toy: a student trained on all of a teacher's traces **matched** the teacher (0.654 vs 0.656; 0.291 vs 0.292), **filtering** to successes reached 0.966, and **SFT then RL** reached 0.97 by RL step 100 while RL alone was at 0.001 (and 0.83 at step 600), so SFT changed the speed. The toy ignores cost, forgetting and lost exploration.
- I read only one docs page, through summaries, and ran nothing against ART.

---

## Key terms

- **SFT (supervised fine-tuning):** training a model to reproduce example outputs by minimizing cross-entropy.
- **Distillation:** SFT of a student on a teacher model's outputs.
- **Warm-up (warm start):** a short SFT stage before RL so the model starts with non-trivial success.
- **Loss masking:** excluding non-assistant tokens from the loss.
- **`assistant_turns="last"`:** train only on the final assistant message of each example.
- **Filtering (selection):** keeping only teacher traces that pass a check or score well.
- **Teacher ceiling:** a student trained on unfiltered teacher outputs can at best match the teacher.
- **All-fail / all-pass group:** a group whose rollouts all fail, or all succeed, so it carries no learning signal (Chapter 3).
- **LoRA adapter:** the small set of trained weights that SFT and RL in ART both update.

---

## Further reading

- ART's SFT training docs page: `https://art.openpipe.ai/fundamentals/sft-training`
- ART's backend docs (for the local and serverless differences).
- Chapters 3, 7, 8, 13, 14, 18 and 20 of this course.

**Next: Chapter 23: Non-Agentic Models and Multi-Turn Environments.** Applying ART beyond single-run agents.
