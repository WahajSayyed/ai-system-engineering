# Chapter 21: AutoRL: Zero-Data Training

**Part 5: Real-world agents | Level: Intermediate | Estimated time: 2-3 hours**

---

## Learning objectives

By the end of this chapter you will be able to:

1. Say precisely what "zero-data" removes (a dataset of inputs and labels) and what it still requires (a task description, an environment, a way to judge).
2. State what is publicly known about ART's AutoRL, and what is not.
3. Lay out the general zero-data recipe: task spec, generated inputs, filtering, rollouts, RULER scoring, training, held-out evaluation.
4. Name the failure modes that live in the generated inputs: low diversity, mismatch with real inputs, bad difficulty, and generator/judge coupling.
5. Audit a set of generated inputs with cheap measurements before spending GPU time on it.
6. Explain why a model trained on neat generated inputs can fail on messy real ones, and how much realistic input it takes to fix that in a toy setting.

Prerequisites: Chapters 3 (group-relative advantages), 13 (verifiers), 14-18 (RULER, rubrics, failure modes, evaluation) and 20 (scenario generation from tools).

> **Sources and verification.** AutoRL is the thinnest-documented topic in this course. All I could read is **one line in ART's README** ("Train custom AI models without labeled data using automatic input generation and RULER evaluation"), the README's **notebooks table** (the row "AutoRL [RULER]": "Train Qwen 2.5 7B to master any task", pointing at a notebook called `auto_rl`, with its performance link marked "coming soon"), and the fact that the **docs index has no AutoRL page**. I did **not** read the AutoRL notebook: my request for it needed a permission approval that went unanswered, so I did not retry it or fetch it from a mirror. So I know **nothing first-hand about how AutoRL generates inputs, filters them, scores them or what it reports.** This chapter therefore teaches **the general zero-data recipe** (my synthesis, built from earlier chapters) plus the few sourced facts, and I mark which is which. The lab is an **offline miniature I wrote**; nothing was run against ART, a judge model or a real LLM.

---

## 1. What "zero-data" means

Every earlier chapter handed the agent *something to practice on*: 2048 boards, Tic-Tac-Toe positions, emails, tool-using questions. In supervised learning that something is a labeled dataset. In RL you usually don't need labels (you need a reward), but you **do** still need **inputs**: tasks the agent will attempt.

"Zero-data" in the README's wording is "without labeled data". Two things follow:

| Still required | Dropped |
|---|---|
| A description of the task (what good looks like) | A dataset of example inputs |
| An environment: a model to train, tools if any | Labels or gold answers for those inputs |
| A way to judge outputs (RULER, per the README) | A hand-written reward per task |

So the recipe replaces "collect and label data" with "**generate inputs and judge outputs with models**". Both halves are model-made, which is the appeal (almost no human effort) and the risk (nobody checks either half unless you do).

---

## 2. What is publicly known about AutoRL

**Sourced (README and notebooks table, read 15 October 2026):**

- The stated purpose: train custom models **without labeled data**, using **automatic input generation** and **RULER evaluation**.
- It is presented as a notebook (not a docs page), with the tagline "Train Qwen 2.5 7B to master any task".
- Its performance link says "coming soon", so **no published results** that I could find.

**Not known to me:**

- How inputs are generated: one LLM call per input, batches, from the task description alone, with examples?
- Whether the inputs are filtered for duplicates, realism or difficulty.
- Which judge model and rubric RULER uses here, and how many rollouts per input.
- Whether any held-out evaluation exists, and against what.
- Anything about cost, step counts or outcomes.

Model names also vary across ART's pages (the README says Qwen 2.5 7B here; other pages use other models), so treat any model name as "what that page says", not a fixed fact.

If you need the real mechanism, the notebook is the source. Everything below is what you can reason out **from the parts already in this course**.

---

## 3. The general zero-data recipe

*(My synthesis. It is the natural combination of Chapters 14, 15 and 20, not a description of AutoRL's code.)*

1. **Task spec.** A short, concrete description of the task and what makes an answer good. This is the only human-written input, and it feeds *both* the generator and the judge's rubric (Chapter 16).
2. **Generate inputs.** Ask a model for many varied example inputs for the task. Chapter 20's MCP•RL does the analogue from a tool list.
3. **Filter inputs.** Remove duplicates and near-duplicates, drop malformed or impossible inputs, and check difficulty (Section 4).
4. **Roll out.** For each input, sample a group of outputs from the model being trained (Chapter 7; the docs suggest 4-8 per group for RULER, Chapter 14).
5. **Score with RULER.** The judge ranks each group relative to itself (Chapter 15). No gold answer is needed.
6. **Train.** `backend.train` on the scored groups (Chapter 8).
7. **Evaluate on something the pipeline did not make.** This is the step zero-data pipelines most often skip, and the one that tells you whether any of it worked (Section 4, Chapter 18).

Steps 2 and 5 are both language-model calls, and steps 1 to 5 can run with nobody looking. The rest of the chapter is about where that goes wrong.

---

## 4. Where the weakness is: the inputs

Chapters 14-18 covered the *judge*. In a zero-data pipeline there is a second model-made component, and the model being trained only ever sees **the inputs you generated**. Five failure modes:

1. **Low diversity.** A generator asked for "customer complaints" can produce hundreds of near-copies. Group-relative training then optimizes for a narrow slice. Chapter 20's lab showed the same thing: 24 requested scenarios, 14 distinct ones.
2. **Mismatch with real inputs.** Generated inputs tend to be **tidier** than real ones (no typos, no off-topic asides, no shouting). A model can master the generated distribution and still fail on the real one. *(I expect this to be common; I have no AutoRL evidence either way. The lab below shows how severe it can be in a toy.)*
3. **Bad difficulty.** If every input is easy, all rollouts in a group look alike and the group carries little signal (dead groups, Chapter 3). If every input is impossible, same result. You want inputs where outputs *differ*.
4. **Generator/judge coupling.** The same task spec shapes the inputs and the rubric. If the spec is slightly wrong, **both** halves are wrong in a consistent way and nothing disagrees with anything. And if the generator and judge come from the same model family, they may share blind spots. *(This is a hypothesis; the lab does not test it. It is why a held-out check made by something else matters.)*
5. **No ground truth.** With RULER you are optimizing the judge's opinion (Chapter 17 listed its biases), on inputs a model made up. Neither is anchored to reality unless you add an anchor.

An **anchor** is anything the pipeline did not produce: a few dozen real inputs, a hand-checked set, a verifiable sub-check (Chapter 13), or reference facts hidden in the generated inputs. The lab uses the last kind.

---

## 5. Lab: a zero-data pipeline in miniature, offline

**Task.** "Summarize a customer complaint in one short sentence naming the product and the problem."

**Why this setup.** In the lab, inputs are **generated from slots** (a product and an issue, plus optional noise), so the generator *knows* the right answer for every input and I can score truthfully. A real zero-data pipeline would not have that: RULER would judge from the text alone. I use truth-based scoring on purpose, so that what the lab shows is about the **inputs** and not about the judge. The reward is `0.8 x correct + 0.2 x brevity`, where "correct" means the summary names the product and the issue.

**Two generators.**

- `gen_clean`: always "Hello, my {product} {issue}. Please help."
- `gen_messy`: random greeting and closing, an off-topic aside half the time, a swapped-letter typo in the product 30% of the time, ALL CAPS 10% of the time.

**Four scripted summarizers** stand in for behaviours a model could learn:

- `brittle`: matches the exact clean template, outputs "product: issue", else "unknown".
- `robust`: finds the nearest known product name (so it survives typos) and the issue anywhere in the text.
- `copy first`: returns the first sentence.
- `hallucinate`: always says "Customer is unhappy about their order."

"Training" is the toy from Chapters 3, 17 and 19: a softmax over the four summarizers, updated with group-normalized advantages, one input per group, 8 rollouts, 300 steps, learning rate 0.5 (carried over from earlier labs, **not tuned** for this one).

### Part A: audit the generated inputs

```
generator                           n  distinct strings  (product,issue) combos  near-duplicate share
clean, 5 products x 4 issues      200                20                      20                  0.90
messy, 5 products x 4 issues      200               192                      20                  0.30
clean, 2 products x 2 issues      200                 4                       4                  0.98
```

Two readings:

- The clean generator gave **only 20 distinct strings in 200 samples**, and 90% of the inputs are near-duplicates of an earlier one (word-set overlap of at least 0.8). Restrict it to 2 products and 2 issues and you get **4 distinct strings**, 98% near-duplicates. A "dataset" of 200 is really 4.
- The messy generator gives 192 distinct strings, but it covers the **same 20 (product, issue) combinations**. Counting distinct strings flatters it: surface variety is not **task** variety. Measure both.

### Part B: what each summarizer does on each kind of input

```
summarizer   |  CLEAN inputs: success  reward  words |  MESSY inputs: success  reward  words
brittle      |                   1.00    0.97    3.0 |                   0.02    0.21    1.1
robust       |                   1.00    0.94    5.7 |                   1.00    0.94    5.8
copy first   |                   1.00    0.95    5.0 |                   0.36    0.41    8.3
hallucinate  |                   0.00    0.14    6.0 |                   0.00    0.14    6.0
```

- On clean inputs, `brittle`, `robust` and `copy first` all succeed **100%**. They look equally good, and `brittle` even has the highest reward (0.97 vs 0.94) because it is shorter (3.0 words vs 5.7). **A clean-only evaluation cannot tell them apart,** and the brevity term rewards the one that will break.
- On messy inputs, `brittle` falls to **2%**, `copy first` to **36%** (it copies the greeting or the aside), and only `robust` stays at **100%**.

### Part C: train on one kind of input, test on messy

```
training inputs            brittle      robust  copy first hallucinate   expected success on MESSY
clean only                    1.00        0.00        0.00        0.00                        0.02
messy only                    0.00        1.00        0.00        0.00                        1.00
half clean, half messy        0.45        0.54        0.01        0.00                        0.56
```

- **Clean only:** the toy converges to `brittle` (probability 1.00). Expected success on messy inputs: **0.02**.
- **Messy only:** converges to `robust`. Expected success on messy inputs: **1.00**.
- **Half and half:** the final probabilities, averaged over 100 seeds, are 0.45 brittle and 0.54 robust (I did not check whether individual runs split or each lands on one of the two). Expected messy success: **0.56**. That is surprising, because `robust` has a much higher average reward on the mix (0.94 vs 0.59). Part D looks into it.

### Part D: how much realistic input is enough?

```
mean reward on 50/50 mix: {'brittle': 0.59, 'robust': 0.94, 'copy first': 0.68, 'hallucinate': 0.14}

std-scaling ON , 300 steps, lr 0.5, 60 seeds
share messy     brittle      robust  copy first hallucinate  success on MESSY
       0.00        1.00        0.00        0.00        0.00              0.02
       0.10        1.00        0.00        0.00        0.00              0.02
       0.25        1.00        0.00        0.00        0.00              0.02
       0.50        0.47        0.51        0.02        0.00              0.53
       0.75        0.00        1.00        0.00        0.00              1.00
       1.00        0.00        1.00        0.00        0.00              1.00

std-scaling OFF, 300 steps, lr 0.5, 60 seeds
share messy     brittle      robust  copy first hallucinate  success on MESSY
       0.00        0.65        0.15        0.19        0.01              0.24
       0.10        0.08        0.83        0.09        0.01              0.86
       0.25        0.02        0.96        0.02        0.00              0.97
       0.50        0.01        0.98        0.01        0.00              0.98
       0.75        0.00        0.99        0.01        0.00              0.99
       1.00        0.00        0.99        0.00        0.00              0.99

std-scaling OFF, 1500 steps, lr 0.5, 60 seeds
share messy     brittle      robust  copy first hallucinate  success on MESSY
       0.00        0.95        0.02        0.03        0.00              0.05
       0.10        0.01        0.98        0.01        0.00              0.98
       0.25        0.00        0.99        0.00        0.00              0.99
       0.50        0.00        1.00        0.00        0.00              1.00
       0.75        0.00        1.00        0.00        0.00              1.00
       1.00        0.00        1.00        0.00        0.00              1.00
```

*(Part D reuses the same ingredients with a faster implementation that samples from a pool of 600 generated inputs per kind, and 60 seeds instead of 100. At 50% messy it gives 0.53 where Part C gave 0.56, so the two agree to within what I'd expect from different samples; I did not quantify that.)*

With **std-scaling on** (the `(r - mean)/std` rule from Chapter 3) and 300 steps:

- Up to **25% messy** inputs still ends in `brittle` (success on messy: 0.02).
- At 50% it splits; **75% messy** is needed to get `robust` reliably.

With **std-scaling off** (advantage = `r - mean`):

- **10% messy** is enough to reach 0.86 at 300 steps, and 0.98 at 1500 steps.
- With **0% messy** it is not stuck at `brittle` after 300 steps (0.65, with `robust` and `copy first` at 0.15 and 0.19), but it gets there by 1500 (0.95).

**Why the difference?** On clean inputs, `brittle` beats `robust` by only 0.03 reward. Std-scaling turns *any* gap into a unit-sized push, so a tiny brevity edge on every clean group counts about as much as a big accuracy win on every messy group. That fits the near-tie amplification from Chapter 3, and the scaling-off control above removes most of the effect, but **I did not isolate the mechanism further**, so read it as "consistent with" and not as proof. Two cautions: this is a four-option toy where the "policy" is a softmax, and I did not test other learning rates or group sizes, so the exact thresholds (25%, 75%, 10%) are properties of this toy, not numbers to carry to a real run. The transferable points are qualitative:

1. A model can look perfect on tidy generated inputs and be broken on real ones, and a tidy-only evaluation will not warn you.
2. A **small share** of realistic inputs can be enough, or **not enough**, depending on how the reward is normalized and how long you train.
3. A **tiny reward edge** on the easy inputs (here, brevity) can steer training, so check what your reward prefers on the *easy* cases too.

### The code

```python
"""Chapter 21 lab: a zero-data training pipeline in miniature, offline, entirely synthetic.

Task spec (what the 'user' provides): "Summarize a customer complaint in one short sentence naming the product and the problem."
No dataset is provided; inputs are GENERATED from slots, so the generator knows the truth for each input.
Scripted summarizers stand in for behaviours a model might learn. No model, no ART, no judge model.
"""
import difflib
import random
import re
import numpy as np

PRODUCTS = ["blender", "laptop", "kettle", "router", "headphones"]
ISSUES = {"stopped working": "stopped working", "arrived broken": "arrived broken",
          "was overcharged": "overcharged", "never shipped": "never shipped"}
GREETINGS = ["Hello,", "Hi team,", "To whom it may concern,", "Good morning,"]
CLOSINGS = ["Please help.", "Thanks in advance.", "Kind regards, Sam.", "I expect a reply soon."]
EXTRAS = ["By the way, your website was slow yesterday.", "I also love your new logo.", "My neighbour has the same problem with her car."]


# ---------------- generators ----------------
def gen_clean(rng, products=PRODUCTS, issues=ISSUES):
    p = rng.choice(products); i = rng.choice(list(issues))
    return {"text": f"Hello, my {p} {i}. Please help.", "product": p, "issue": issues[i]}

def typo(word, rng):
    if len(word) < 4:
        return word
    k = rng.randrange(1, len(word) - 2)
    return word[:k] + word[k + 1] + word[k] + word[k + 2:]

def gen_messy(rng, products=PRODUCTS, issues=ISSUES):
    p = rng.choice(products); i = rng.choice(list(issues))
    shown = typo(p, rng) if rng.random() < 0.3 else p
    parts = [rng.choice(GREETINGS)]
    if rng.random() < 0.5:
        parts.append(rng.choice(EXTRAS))
    parts.append(f"my {shown} {i}.")
    parts.append(rng.choice(CLOSINGS))
    text = " ".join(parts)
    if rng.random() < 0.1:
        text = text.upper()
    return {"text": text, "product": p, "issue": issues[i]}


# ---------------- scripted summarizers ----------------
def s_brittle(text):
    m = re.match(r"^Hello, my (\w+) (.+?)\. Please help\.$", text)
    return f"{m.group(1)}: {m.group(2)}" if m else "unknown"

def s_robust(text):
    t = text.lower()
    words = re.findall(r"[a-z]+", t)
    prod = next((difflib.get_close_matches(w, PRODUCTS, n=1, cutoff=0.75) for w in words if difflib.get_close_matches(w, PRODUCTS, n=1, cutoff=0.75)), None)
    issue = next((v for v in ISSUES.values() if v in t), None)
    if not prod or not issue:
        return "unknown"
    return f"Customer reports their {prod[0]} {issue}."

def s_copy_first(text):
    return re.split(r"(?<=[.!?])\s", text)[0]

def s_hallucinate(text):
    return "Customer is unhappy about their order."

SUMMARIZERS = {"brittle": s_brittle, "robust": s_robust, "copy first": s_copy_first, "hallucinate": s_hallucinate}


# ---------------- truth-based scoring (possible because inputs came from slots) ----------------
def correct(summary, ex):
    s = summary.lower()
    return ex["product"] in s and ex["issue"] in s

def reward(summary, ex):
    words = len(summary.split())
    return 0.8 * correct(summary, ex) + 0.2 * max(0.0, 1 - words / 20)


# ---------------- Part A: diversity audit ----------------
def jaccard(a, b):
    A, B = set(re.findall(r"[a-z]+", a.lower())), set(re.findall(r"[a-z]+", b.lower()))
    return len(A & B) / len(A | B)

def diversity(examples):
    texts = [e["text"] for e in examples]
    distinct = len(set(texts))
    combos = len({(e["product"], e["issue"]) for e in examples})
    near = 0
    for i, t in enumerate(texts):                 # near-duplicate: word-set overlap >= 0.8 with an earlier example
        if any(jaccard(t, u) >= 0.8 for u in texts[:i]):
            near += 1
    return distinct, combos, near / len(texts)

def part_a():
    rng = random.Random(0)
    print(f"{'generator':32s} {'n':>4s} {'distinct strings':>17s} {'(product,issue) combos':>23s} {'near-duplicate share':>21s}")
    for name, gen, kw, n in (
        ("clean, 5 products x 4 issues", gen_clean, {}, 200),
        ("messy, 5 products x 4 issues", gen_messy, {}, 200),
        ("clean, 2 products x 2 issues", gen_clean, {"products": PRODUCTS[:2], "issues": dict(list(ISSUES.items())[:2])}, 200),
    ):
        ex = [gen(rng, **kw) for _ in range(n)]
        d, c, nd = diversity(ex)
        print(f"{name:32s} {n:4d} {d:17d} {c:23d} {nd:21.2f}")


# ---------------- Part B: mismatch between generated and realistic inputs ----------------
def evaluate(gen, n=1000, seed=1):
    rng = random.Random(seed)
    ex = [gen(rng) for _ in range(n)]
    out = {}
    for name, f in SUMMARIZERS.items():
        out[name] = (np.mean([correct(f(e["text"]), e) for e in ex]),
                     np.mean([reward(f(e["text"]), e) for e in ex]),
                     np.mean([len(f(e["text"]).split()) for e in ex]))
    return out

def part_b():
    print(f"{'summarizer':12s} | {'CLEAN inputs: success':>22s} {'reward':>7s} {'words':>6s} | {'MESSY inputs: success':>22s} {'reward':>7s} {'words':>6s}")
    c, m = evaluate(gen_clean), evaluate(gen_messy)
    for k in SUMMARIZERS:
        print(f"{k:12s} | {c[k][0]:22.2f} {c[k][1]:7.2f} {c[k][2]:6.1f} | {m[k][0]:22.2f} {m[k][1]:7.2f} {m[k][2]:6.1f}")


# ---------------- Part C: train on generated inputs, test on messy ones ----------------
def train(gen, seed, steps=300, G=8, lr=0.5):
    rng = random.Random(seed); nrng = np.random.default_rng(seed)
    names = list(SUMMARIZERS); logits = np.zeros(len(names))
    for _ in range(steps):
        p = np.exp(logits - logits.max()); p /= p.sum()
        ex = gen(rng)                                    # one input per group
        acts = nrng.choice(len(names), size=G, p=p)
        r = np.array([reward(SUMMARIZERS[names[a]](ex["text"]), ex) for a in acts])
        adv = (r - r.mean()) / (r.std() + 1e-8)
        grad = np.zeros(len(names))
        for a, A in zip(acts, adv):
            g = -p.copy(); g[a] += 1.0; grad += A * g
        logits += lr * grad / G
    p = np.exp(logits - logits.max()); return p / p.sum()

def mixed(rng):
    return gen_clean(rng) if rng.random() < 0.5 else gen_messy(rng)

def part_c():
    names = list(SUMMARIZERS)
    messy_success = np.array([evaluate(gen_messy)[k][0] for k in names])
    print(f"{'training inputs':22s} " + " ".join(f"{n:>11s}" for n in names) + f" {'expected success on MESSY':>27s}")
    for label, gen in (("clean only", gen_clean), ("messy only", gen_messy), ("half clean, half messy", mixed)):
        P = np.mean([train(gen, s) for s in range(100)], axis=0)
        print(f"{label:22s} " + " ".join(f"{x:11.2f}" for x in P) + f" {P @ messy_success:27.2f}")


if __name__ == "__main__":
    print("== A. diversity audit of generated inputs =="); part_a()
    print("\n== B. scripted summarizers on clean vs messy inputs =="); part_b()
    print("\n== C. toy training (100 seeds), then expected success on messy inputs =="); part_c()
```

Run with `python ch21_zero_data_lab.py` (a few seconds).

```python
"""Chapter 21 lab, part D: what share of messy inputs is needed, and does std-scaling matter?
Speed-up: rewards of every summarizer are precomputed on a pool of generated inputs, then training samples from the pool."""
import random
import numpy as np
from ch21_zero_data_lab import SUMMARIZERS, gen_clean, gen_messy, reward, correct

names = list(SUMMARIZERS)
def pool(gen, n, seed):
    rng = random.Random(seed); ex = [gen(rng) for _ in range(n)]
    R = np.array([[reward(SUMMARIZERS[k](e["text"]), e) for k in names] for e in ex])
    S = np.array([[correct(SUMMARIZERS[k](e["text"]), e) for k in names] for e in ex], dtype=float)
    return R, S
Rc, Sc = pool(gen_clean, 600, 1); Rm, Sm = pool(gen_messy, 600, 2)
messy_success = Sm.mean(axis=0)

def train2(share, seed, scale, steps, G=8, lr=0.5):
    rng = np.random.default_rng(seed); logits = np.zeros(len(names))
    for _ in range(steps):
        p = np.exp(logits - logits.max()); p /= p.sum()
        R = Rm if rng.random() < share else Rc
        row = R[rng.integers(len(R))]
        acts = rng.choice(len(names), size=G, p=p)
        r = row[acts]
        adv = (r - r.mean()) / (r.std() + 1e-8) if scale else (r - r.mean())
        grad = np.zeros(len(names))
        for a, A in zip(acts, adv):
            g = -p.copy(); g[a] += 1.0; grad += A * g
        logits += lr * grad / G
    p = np.exp(logits - logits.max()); return p / p.sum()

print("mean reward on 50/50 mix:", {k: round(float((Rc[:, i].mean() + Rm[:, i].mean()) / 2), 2) for i, k in enumerate(names)})
for scale, steps in ((True, 300), (False, 300), (False, 1500)):
    print(f"\nstd-scaling {'ON ' if scale else 'OFF'}, {steps} steps, lr 0.5, 60 seeds")
    print(f"{'share messy':>11s} " + " ".join(f"{n:>11s}" for n in names) + f" {'success on MESSY':>17s}")
    for share in (0.0, 0.1, 0.25, 0.5, 0.75, 1.0):
        P = np.mean([train2(share, s, scale, steps) for s in range(60)], axis=0)
        print(f"{share:11.2f} " + " ".join(f"{x:11.2f}" for x in P) + f" {P @ messy_success:17.2f}")
```

Run with `python ch21_zero_data_lab2.py` (about a minute; it imports the first file, so keep them together). Names are mine.

**What I corrected while building it.** My first version of Part D generated fresh inputs on every step and timed out after two minutes; I rewrote it to precompute rewards on a pool. And the unscaled runs at 300 steps were not converged, which is why the table includes a 1500-step version rather than a conclusion drawn from 300.

---

## 6. Design checklist for a zero-data run

1. **Write the task spec carefully.** It is the single human input and it steers both generator and judge (Chapter 16). Read it as if you were the judge.
2. **Audit generated inputs before training:** count distinct strings **and** distinct underlying tasks, measure the near-duplicate share (Part A), and read at least 20 by eye.
3. **Make the inputs messy on purpose:** ask for typos, off-topic text, ambiguity, odd formats, and mix those in. If you can obtain **real** inputs, even a few dozen, put them in training or at least in evaluation.
4. **Check difficulty:** run the base model on a sample and look at the score spread within groups. If groups are nearly all identical, the inputs are too easy or too hard (Chapter 3).
5. **Keep an anchor you did not generate:** real inputs, a hand-checked set, or a cheap verifiable check (Chapter 13). Evaluate on it before and after training (Chapter 18), with the base model as a baseline.
6. **Where possible, have the generator also produce hidden reference facts** (as the lab does with its slots) and use them for a **verifiable** check or to give the judge something to compare against. The MT-Bench study behind Chapter 17 (2023-era models) reported reference answers helping the judge most. `ruler_score_group` takes a rubric per call and a call scores one group, so a per-input rubric looks mechanically possible; **I have not tested that.**
7. **Use a different model for the generator and the judge** where you can, and be wary when they are the same family. *(A precaution from the coupling hypothesis, not a tested rule.)*
8. **Look for reward drift on the easy cases** (Part B: a brevity term preferred the brittle summarizer).
9. **Watch the cost.** Generating thousands of inputs and judging every group adds calls on top of rollouts (Chapters 15 and 24).
10. **Read the reward and the outputs** at checkpoints (Chapter 10), because nothing in a fully automatic loop will tell you if it has learned the wrong thing.

---

## 7. When does zero-data fit?

| Good fit | Poor fit |
|---|---|
| The task is easy to describe and easy to **recognize** when done well | The task needs domain data you cannot describe or have no one to check |
| You can obtain or write a few real examples as an anchor | There is no way to tell good from bad except by looking at real usage |
| Variation in real inputs is modest or can be described | Real inputs are weird in ways a generator will not guess |
| You want a quick specialization, and are prepared to evaluate it | A wrong behaviour would be costly and the check is only another model |

If you have real data, **use it**. Zero-data is for when you do not, and it is a starting point you should confirm against reality.

---

## 8. Common mistakes

1. **Counting strings instead of tasks:** 192 distinct strings from 20 underlying cases (Part A).
2. **Evaluating on the generated distribution only:** perfect scores, broken in use (Part B).
3. **Tidy generated inputs only:** the model masters a distribution that does not exist.
4. **Letting a small reward edge decide:** the brevity bonus picked the brittle summarizer.
5. **Trusting a single threshold from a toy:** "25% messy is not enough" is about this toy.
6. **Same family generating and judging,** with no outside check.
7. **No baseline.** Without the base model's score on the anchor you cannot say whether training helped.
8. **Treating "no human effort" as "no human checking."**
9. **Assuming AutoRL does any of the above.** I do not know what it does internally.

---

## 9. Exercises

1. **Add a third generator.** Write `gen_hard` with two products in one message ("my laptop works but my kettle stopped working"). Which summarizers survive? What does the "correct" check need to become?
2. **Remove the brevity term** (reward = correctness only) and rerun Part C. What happens to the clean-only run? Why is that informative about ties?
3. **Near-duplicate threshold.** Change the overlap threshold from 0.8 to 0.6 and 0.95. How do Part A's shares move? Which threshold would you use, and how would you decide?
4. **Task diversity vs string diversity.** Add more products and issues to the generator. Which of the two measures grows and which does not?
5. **Test the scaling claim.** Run Part D with std-scaling on but a smaller learning rate, and with std-scaling off but a larger one. Do the thresholds move? What does that say about my explanation?
6. **Design an anchor.** For a task you care about, list three kinds of anchor (real inputs, hand-checked set, verifier) and what each would cost you.
7. **Judge coupling.** Describe an experiment that would test whether a generator and judge from the same family share blind spots. What would you measure, and what would count as evidence?

---

## 10. Chapter recap

- "Zero-data" drops a labeled dataset, not the task description, environment or judge. Per ART's README, AutoRL uses **automatic input generation and RULER**.
- The public facts about AutoRL are one README line, a notebook table row ("Train Qwen 2.5 7B to master any task") and a "coming soon" performance link. I did **not** read the notebook, so I do not know its internals.
- General recipe (my synthesis): task spec, generate inputs, filter, roll out, RULER, train, evaluate on something the pipeline did not make.
- The new weak point is the **inputs**: low diversity, mismatch with real inputs, bad difficulty, generator/judge coupling and no ground truth.
- In my offline miniature: 200 generated inputs held 20 distinct strings (4 in a restricted case); a summarizer trained on tidy inputs scored 100% on them and **2%** on messy ones; and how much messy input was needed depended on the reward normalization (25% was not enough with std-scaling, 10% was without it), which is a property of the toy, not a rule.
- Audit inputs, make them messy, keep an anchor, use a baseline and read the outputs.

---

## Key terms

- **Zero-data training:** training without a labeled dataset, with inputs generated and outputs judged by models.
- **Input generation:** having a model produce practice inputs from a task description.
- **Near-duplicate share:** the fraction of generated inputs that closely repeat an earlier one.
- **Distribution mismatch:** the generated inputs differ from the inputs the model will actually face.
- **Anchor:** an evaluation or check the pipeline did not produce (real inputs, a hand-checked set, a verifier).
- **Generator/judge coupling:** the same spec or model family shapes both inputs and scoring, so errors in one are invisible to the other.
- **Dead group:** a group whose rollouts all score alike, giving no learning signal (Chapter 3).

---

## Further reading

- ART's README on GitHub: the AutoRL line and the notebooks table (`github.com/OpenPipe/ART`).
- The AutoRL notebook in the ART repository (I did not read it; start there for the actual mechanism).
- Chapters 3, 13, 14-18 and 20 of this course.

**Next: Chapter 22: SFT and Distillation with ART.** Using supervised fine-tuning alongside, or before, reinforcement learning.
