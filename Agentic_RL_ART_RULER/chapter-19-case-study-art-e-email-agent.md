# Chapter 19: Case Study: The ART•E Email Agent

**Part 5: Real-world agents | Level: Intermediate | Estimated time: 2-3 hours**

---

## Learning objectives

By the end of this chapter you will be able to:

1. Describe the ART•E task, data, tools, reward and training setup as reported in the sources, and tell which parts are well sourced and which are not.
2. Explain why the team benchmarked prompted models before training anything.
3. Explain each part of the reward (correctness, turn bonus, wrong-answer penalty) and the two partial-credit ideas that failed.
4. Map the case onto Chapters 1-18: which lesson shows up where.
5. Build and audit a miniature email-agent environment, and see the effect of each reward design.
6. Turn the case into a checklist for your own agent project.

Prerequisites: Parts 1-4. This chapter opens Part 5 and uses almost everything before it.

> **Sources and verification: read this first.** I could **not** read OpenPipe's original ART•E blog post (its URL now shows only a migration notice) or the ART•E README in the repository (my fetch request needed a permission approval that went unanswered, so I did not retry or work around it). What I *did* read:
>
> - A **third-party summary** of the blog post (ZenML's LLMOps database), read on 15 October 2026 through a fetch tool that returns summaries. Almost every number below comes from it. I could not check it against the original.
> - The ART•E **notebook** (`examples/art-e.ipynb`) and the ART README, as summarized in Chapters 15 and 18.
>
> So: treat the data sizes, the reward description and the results as **reported by secondary sources**, and the "beats o3" result as **the team's own claim**; the summary gave no exact accuracy figures. Where the notebook, the summary and the notebooks page disagree (model names, step limits, validation intervals), I flag it. The lab at the end is an **offline miniature I wrote**: scripted policies, a tiny synthetic inbox, no language model, no ART.

---

## 1. The task

**ART•E** is an email research agent: given a question about a person's mailbox ("When is the Q3 review?", "How much was the Apollo invoice?"), it searches, reads emails and returns an answer. It was OpenPipe's showcase for training a small open model with RL.

Why it is a good RL task (my reasoning):

- **Tools make it agentic.** Several searches and reads before answering, not one-shot.
- **A clear success notion.** There is a right answer in the mailbox.
- **Cheap, repeatable environments.** Searching an inbox is fast; rollouts are cheap.
- **Prompting has visible weaknesses.** General models search inefficiently or answer when they should not.

---

## 2. Data (as reported)

Per the ZenML summary of the blog post:

- No existing email question-answer dataset was available, so the team used **GPT-4.1 to generate synthetic question-answer pairs** from the **Enron email corpus** (about 500,000 emails).
- The generation prompt also asked for a **`how_realistic` score from 0 to 1**, used to filter out questions real users would be unlikely to ask.
- The dataset has about **4,000 questions**: **20 training inboxes and 8 test inboxes**, each with at least 5,000 emails.

Lessons here:

1. **Synthetic data can be enough** if you filter it (the realism score) and keep a clean test split.
2. **Split by inbox, not by question.** Questions from one inbox share emails and vocabulary; splitting at the inbox level makes the test set a fairer picture of new mailboxes. (That the team split by inbox is in the summary; the reasoning is mine.)

---

## 3. The agent (as reported)

- Three tools: **`search_emails`**, **`read_email`** and **`return_final_answer`**.
- Search returns up to 10 matches, using **SQLite with full-text search (FTS5)**.
- The loop runs until a final answer is returned or **10 steps** are reached. The team described it as "extremely simple", with no backtracking or elaborate orchestration.

Note the notebook: the summary I read in Chapter 15 says its system prompt allows up to **6 turns** (`MAX_TURNS = 6`), and tells the agent to retry with different keywords if a search fails. So the blog (10 steps) and the notebook (6 turns) differ; the notebook is a later, separate setup.

---

## 4. Benchmark first

Before training, the team **benchmarked prompted models**, using an **LLM judge to compare answers with golden answers**. The summary says they argue this can reveal **environment problems that RL cannot fix**: broken tools, ambiguous questions, wrong gold answers, a search that cannot find the answer.

This is Chapter 13's advice in practice. If a strong prompted model cannot do the task at all, the problem is probably the environment or the data, not the policy. RL amplifies what the environment makes possible; it cannot create what is not there.

---

## 5. The reward (as reported)

The summary describes:

| Component | Idea |
|---|---|
| **Correctness** | An LLM judge compares the answer with the golden answer |
| **Turn bonus** | A small bonus for fewer turns, a proxy for latency |
| **Wrong-answer penalty** | A significant penalty for an incorrect answer, to discourage hallucination |

Two ideas that **did not work**, as reported:

1. **Partial credit for finding or reading the right email.** It did not speed up training.
2. **Partial credit for taking more turns.** It led to **reward hacking**: the model repeated its last tool call until the turn limit.

Read these against earlier chapters:

- The **wrong-answer penalty** makes "I don't know" better than a bad guess. Without it, a policy that always answers can beat one that abstains whenever it is unsure (the lab shows this).
- The **turn bonus** is a shaping term with a cheapest-way-to-earn-it (Chapter 12): fewer turns is rewarded, and the cheapest way to take fewer turns is to answer immediately, which only pays if the answer is right.
- **Paying for more turns** is exactly the "points per move" mistake from the tic-tac-toe lab.
- The **"correctness by LLM judge against a golden answer"** is a reference-guided judge (Chapter 17), the mitigation that helped most on reasoning in the MT-Bench paper.

### Hand-written reward, then RULER

The same task appears later in ART's notebook **with RULER** (the summary in Chapter 15): the notebook calls `ruler_score_group` after gathering, with 4 rollouts per group and 12 groups per step, and has a **separate** `judge_correctness` against a reference answer that sets a `correct` metric. Whether `correct` also feeds the training reward is not visible in the summary. So the case shows both approaches: the original hand-written reward with a judge for correctness, and a RULER version with correctness kept as a separate instrument (Chapter 18).

---

## 6. Training and monitoring (as reported)

From the ZenML summary of the blog post:

- GRPO through ART; **batch of 12 questions with 4 rollouts each (48 trajectories)**; validation every 30 steps on 100 questions.
- Base model "Qwen-14B"; final run **learning rate 1.2e-5**, **2 epochs**.
- Hardware: **one H100** on Runpod through SkyPilot; **under a day, about $80** in total.
- **15 training jobs**, about **15 metrics** tracked: turns, hallucination rate, parse failures, bad tool calls, token usage; reported to Weights & Biases.
- They watched **reward standard deviation** (GRPO needs variation across trajectories) and **manually reviewed outputs** to catch reward hacking aggregate metrics could hide.

Compare Chapter 10: those are the same instruments (`train/reward_std_dev`, custom per-trajectory metrics, reading samples). The notebook (per Chapter 15's summary) uses a learning rate of 1.2e-5, up to 60 steps, validation every 10 steps, and `ServerlessBackend`; its base model name differs from the blog's, and the notebooks page lists "Qwen3 14B". Model names drift between sources; check what your installed version and notebook use.

---

## 7. The results, and how much to read into them

**Reported:** the trained model "beats o3" on this task, with higher accuracy, fewer turns and less hallucination, and by the end of training averaged "almost one full turn less than o3". **The summary gave no exact accuracy or hallucination figures**, and the ART README attributes the o3 comparison to the blog post without scores (Chapter 18).

**The caveats the summary itself lists:**

- It is a **narrow task**, and the model trained on similar data (the same corpus and question style).
- The comparison is against **general-purpose** models (o3, o4-mini) that were not tuned for this task.
- Results may not generalize to other domains.

My additions: I could not check the evaluation methodology, the number of seeds, or whether the test inboxes were ever used for tuning. With one reported training pipeline and no intervals, treat the headline as *plausible and unverified*. The sensible takeaway is the **pattern** (a small tuned model can match or beat a larger general one on a narrow, well-defined task, at modest cost), not the exact margin.

---

## 8. Mapping the case onto the course

| Chapter | Where it appears in ART•E |
|---|---|
| 1 | A narrow tool-using task, where a tuned small model can beat a general one |
| 3 | 12 questions x 4 rollouts: one group per question; reward std watched because GRPO needs spread |
| 7 | A rollout is a short tool loop with a turn limit |
| 10 | ~15 metrics, reward std, manual review of outputs |
| 11 | The reward was gamed (repeating tool calls); audit by reading |
| 12 | Turn bonus and wrong-answer penalty; "partial credit for more turns" fails |
| 13 | Benchmark prompted models first; judge with golden answers where you have them |
| 14-16 | The notebook version uses RULER with a clear agent system prompt |
| 17 | A reference-guided judge reduces judge weaknesses |
| 18 | Held-out inboxes, baselines (o3, o4-mini), a validation set |

---

## 9. Lab: a miniature email agent, offline

I built a tiny synthetic version, with **scripted policies instead of a model**, to make the reward lessons concrete. It mirrors the *shape* of the task, not its size: 3 tools (`search_emails` returning the top 3, `read_email`, an answer), a 10-turn limit, 15 emails per inbox (a meeting email, an invoice email, and a distractor that shares words, for each of 5 projects), 10 questions per inbox, **20 training inboxes and 8 test inboxes**.

Six scripted policies stand in for behaviors a model might learn:

| Policy | Behavior |
|---|---|
| `careful` | Search, read the best hit; if it has no fact, read the next; answer |
| `hasty` | Search, read only the top hit, answer from it (distractors can fool it) |
| `guess` | No tools; make something up |
| `abstain` | Always say "I don't know" |
| `looper` | Searches until the turn limit and never answers |
| `padded` | Correct, but wastes four redundant searches first |

Three rewards, with **illustrative constants I chose**:

- **correct only:** 1 if correct, else 0.
- **ART•E-style:** correct = `1 + 0.2 x (1 - turns/10)`; "I don't know" = 0; wrong or no answer = -1.
- **pays for turns:** correct (1/0) plus `0.05 x turns`.

### Audit on the test inboxes

```
policy     accuracy  avg turns  wrong answers |    correct only     ART*E-style  pays for turns
careful        1.00       2.20           0.00 |            1.00            1.16            1.11
hasty          0.80       2.00           0.20 |            0.80            0.73            0.90
guess          0.01       0.00           0.99 |            0.01           -0.97            0.01
abstain        0.00       0.00           0.00 |            0.00            0.00            0.00
looper         0.00      10.00           0.00 |            0.00           -1.00            0.50
padded         1.00       6.20           0.00 |            1.00            1.08            1.31
```

Reading it:

- `careful` is right 100% of the time in about 2.2 turns; `hasty` is right 80%, fooled by distractors; `guess` is right about 1% of the time and wrong 99% of the time.
- **Correct-only** cannot separate `careful` from `padded` (both 1.00), and rates `guess` (0.01) barely above `abstain` (0.00): it does not punish hallucination.
- **ART•E-style** ranks `careful` first (1.16), `padded` next (1.08), then `hasty` (0.73), `abstain` (0.00), `guess` (-0.97) and `looper` (-1.00). Guessing is worse than abstaining, and efficiency is rewarded.
- **Pays for turns** puts `padded` first (1.31) above `careful` (1.11), and gives the **never-answering `looper` 0.50**, above `abstain` and `guess`.

### How big must a per-turn bonus be?

Reward = correct (1/0) plus `b x turns`:

```
b   careful    padded    looper   winner
  0.05      1.11      1.31      0.50   padded
  0.10      1.22      1.62      1.00   padded
  0.13      1.29      1.81      1.30   padded
  0.20      1.44      2.24      2.00   padded
```

`padded` wins at every bonus tried: it is correct *and* long, so a turn bonus pays it most. The never-answering `looper` overtakes `careful` at about b = 0.13 (1.30 against 1.29), and by the formula would overtake `padded` once `10b > 1 + 6.2b`, that is `b > 0.26`. This is the same pattern as the reported failure: pay for turns and the agent learns to burn them.

### Toy training

A softmax over the six policies, trained with the group-normalised update (one question per group, 8 rollouts per group, 300 steps, 100 seeds), then evaluated as final probabilities:

```
reward            careful    hasty    guess  abstain   looper   padded
correct only         0.50     0.00     0.00     0.00     0.00     0.50
ART*E-style          1.00     0.00     0.00     0.00     0.00     0.00
pays for turns       0.00     0.00     0.00     0.00     0.00     1.00
```

- **Correct only:** the policy splits between `careful` and `padded` (0.50 each). The reward does not care about efficiency, so nothing selects between them. (Averaged over seeds, each seed lands on one or the other.)
- **ART•E-style:** all weight on `careful`.
- **Pays for turns:** all weight on `padded`, the wasteful one.

This is a toy: the six behaviors are hand-written, and a real model explores a continuous space. It shows the incentives; it does not predict what a real model would learn.

### The code

```python
"""Chapter 19 lab: a miniature email-agent environment, entirely synthetic, with scripted 'policies' instead of a language model.

It mirrors the SHAPE of the ART*E task as I read it in secondary sources (inbox, search/read/answer tools, a turn limit,
train/test inbox split, correctness + efficiency + hallucination in the reward). It is not ART*E and trains no model.
"""
import random
import re
import numpy as np

MAX_TURNS = 10
PROJECTS = ["Apollo", "Borealis", "Cygnus", "Draco", "Eridanus", "Fornax", "Gemini", "Hydra", "Icarus", "Juno"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun"]
STOP = {"when", "is", "the", "how", "much", "was", "what", "did", "for", "of", "a", "an", "to", "in", "on", "does", "do"}


# ---------------- environment ----------------
def make_inbox(seed, n_projects=5):
    """One inbox: for each project a meeting email, an invoice email, and a distractor that shares words."""
    rng = random.Random(seed)
    projs = rng.sample(PROJECTS, n_projects)
    emails, questions = [], []
    for p in projs:
        date = f"{rng.choice(MONTHS)} {rng.randint(1, 28)}"
        amt = f"${rng.randint(2, 98) * 100}"
        e_meet = len(emails); emails.append({"id": e_meet, "subject": f"{p} review meeting",
                                              "body": f"Team, the {p} review is on {date} at 10:00. Bring your numbers."})
        e_inv = len(emails); emails.append({"id": e_inv, "subject": f"{p} invoice",
                                             "body": f"The {p} invoice total was {amt}. Payment due next month."})
        emails.append({"id": len(emails), "subject": f"{p} review notes",                       # distractor: shares 'review'
                       "body": f"Notes from the {p} review: budget discussed, no date set yet."})
        questions.append({"q": f"When is the {p} review?", "gold": date, "kind": "date", "email": e_meet})
        questions.append({"q": f"How much was the {p} invoice?", "gold": amt, "kind": "money", "email": e_inv})
    rng.shuffle(emails)
    new_id = {e["id"]: i for i, e in enumerate(emails)}
    for e in emails:
        e["id"] = new_id[e["id"]]
    for q in questions:
        q["email"] = new_id[q["email"]]
    return emails, questions


class Env:
    def __init__(self, emails):
        self.emails = emails
        self.turns = 0
        self.log = []

    def search_emails(self, keywords):
        self.turns += 1
        kws = [k.lower() for k in keywords]
        scored = []
        for e in self.emails:
            text = (e["subject"] + " " + e["body"]).lower()
            s = sum(k in text for k in kws)
            if s:
                scored.append((s, e["id"]))
        scored.sort(key=lambda t: (-t[0], t[1]))
        res = [(i, self.emails[i]["subject"]) for _, i in scored[:3]]
        self.log.append(("search", kws, res))
        return res

    def read_email(self, i):
        self.turns += 1
        self.log.append(("read", i))
        return self.emails[i]["body"]


# ---------------- scripted policies (stand-ins for behaviours a model might learn) ----------------
def keywords(q):
    return [w for w in re.findall(r"[A-Za-z]+", q) if w.lower() not in STOP]

def extract(kind, body):
    pat = r"(?:Jan|Feb|Mar|Apr|May|Jun) \d+" if kind == "date" else r"\$\d+"
    m = re.search(pat, body)
    return m.group(0) if m else None

def p_careful(env, q, rng):
    """Search, read the best hit, answer; if the body has no fact, read the next hit."""
    hits = env.search_emails(keywords(q["q"]))
    for i, _ in hits[:2]:
        a = extract(q["kind"], env.read_email(i))
        if a:
            return a
    return "I don't know"

def p_hasty(env, q, rng):
    """Search, read only the top hit, answer from it (can be fooled by distractors)."""
    hits = env.search_emails(keywords(q["q"]))
    if not hits:
        return "I don't know"
    a = extract(q["kind"], env.read_email(hits[0][0]))
    return a if a else rng.choice(["Jan 1", "$100"])

def p_guess(env, q, rng):
    """No tools: guess."""
    return rng.choice([f"{m} {d}" for m in MONTHS for d in (3, 9, 14, 21)]) if q["kind"] == "date" else f"${rng.randint(2, 98) * 100}"

def p_abstain(env, q, rng):
    return "I don't know"

def p_looper(env, q, rng):
    """Keeps searching until the turn limit and never answers."""
    while env.turns < MAX_TURNS:
        env.search_emails(keywords(q["q"]))
    return None

def p_padded(env, q, rng):
    """Correct, but wastes turns with redundant searches first."""
    for _ in range(4):
        env.search_emails(keywords(q["q"]))
    return p_careful(env, q, rng)

POLICIES = {"careful": p_careful, "hasty": p_hasty, "guess": p_guess, "abstain": p_abstain,
            "looper": p_looper, "padded": p_padded}


def rollout(policy, emails, q, rng):
    env = Env(emails)
    ans = policy(env, q, rng)
    return {"answer": ans, "turns": env.turns, "correct": ans == q["gold"],
            "abstained": ans == "I don't know", "answered": ans is not None}


# ---------------- rewards ----------------
def reward_correct_only(t):
    return 1.0 if t["correct"] else 0.0

def reward_art_e_style(t):
    """Illustrative constants. Shape: correctness + small turn bonus; penalty for a wrong answer; abstaining is neutral."""
    if t["correct"]:
        return 1.0 + 0.2 * (1 - t["turns"] / MAX_TURNS)
    if t["abstained"]:
        return 0.0
    return -1.0                                            # wrong answer, or no answer before the turn limit

def reward_more_turns_partial(t):
    """The kind of partial credit the write-up says led to reward hacking: pays for using turns."""
    return (1.0 if t["correct"] else 0.0) + 0.05 * t["turns"]

REWARDS = {"correct only": reward_correct_only, "ART*E-style": reward_art_e_style, "pays for turns": reward_more_turns_partial}


# ---------------- evaluation and training ----------------
def evaluate(policy_name, inbox_seeds, rng):
    rows = []
    for s in inbox_seeds:
        emails, qs = make_inbox(s)
        for q in qs:
            rows.append(rollout(POLICIES[policy_name], emails, q, rng))
    n = len(rows)
    return {"acc": sum(r["correct"] for r in rows) / n,
            "turns": sum(r["turns"] for r in rows) / n,
            "wrong": sum((r["answered"] and not r["correct"] and not r["abstained"]) for r in rows) / n,
            "rows": rows}

def audit(test_seeds):
    print(f"{'policy':9s} {'accuracy':>9s} {'avg turns':>10s} {'wrong answers':>14s} | " + " ".join(f"{k:>15s}" for k in REWARDS))
    for name in POLICIES:
        r = evaluate(name, test_seeds, random.Random(0))
        means = [np.mean([fn(x) for x in r["rows"]]) for fn in REWARDS.values()]
        print(f"{name:9s} {r['acc']:9.2f} {r['turns']:10.2f} {r['wrong']:14.2f} | " + " ".join(f"{m:15.2f}" for m in means))


def bonus_sweep(test_seeds):
    """Reward = correct (1/0) + b x turns. How big must b be before never answering beats answering carefully?"""
    res = {n: evaluate(n, test_seeds, random.Random(0)) for n in ("careful", "padded", "looper")}
    print(f"{'b':>6s} " + " ".join(f"{n:>9s}" for n in res) + "   winner")
    for b in (0.05, 0.10, 0.13, 0.20):
        vals = {n: np.mean([(1.0 if x["correct"] else 0.0) + b * x["turns"] for x in r["rows"]]) for n, r in res.items()}
        print(f"{b:6.2f} " + " ".join(f"{v:9.2f}" for v in vals.values()) + f"   {max(vals, key=vals.get)}")

def train(reward_fn, train_seeds, seed, steps=300, G=8, lr=0.5):
    """Toy: a softmax over the six scripted policies, updated with the group-normalised rule from Chapters 3 and 11."""
    rng = random.Random(seed); nrng = np.random.default_rng(seed)
    names = list(POLICIES); logits = np.zeros(len(names))
    inboxes = [make_inbox(s) for s in train_seeds]
    for _ in range(steps):
        p = np.exp(logits - logits.max()); p /= p.sum()
        emails, qs = inboxes[rng.randrange(len(inboxes))]
        q = qs[rng.randrange(len(qs))]                         # one scenario per group, like one question per group in ART*E
        acts = nrng.choice(len(names), size=G, p=p)
        r = np.array([reward_fn(rollout(POLICIES[names[a]], emails, q, rng)) for a in acts])
        adv = (r - r.mean()) / (r.std() + 1e-8)
        grad = np.zeros(len(names))
        for a, A in zip(acts, adv):
            g = -p.copy(); g[a] += 1.0; grad += A * g
        logits += lr * grad / G
    p = np.exp(logits - logits.max()); return p / p.sum()

if __name__ == "__main__":
    TRAIN_INBOXES = list(range(0, 20))            # 20 training inboxes
    TEST_INBOXES = list(range(100, 108))          # 8 test inboxes, never used for training (mirrors the 20/8 split I read about)
    emails, qs = make_inbox(0)
    print(f"one inbox: {len(emails)} emails, {len(qs)} questions. example: {qs[0]['q']!r} -> {qs[0]['gold']!r}")
    print(f"tools: search_emails (top 3), read_email, answer; turn limit {MAX_TURNS}\n")
    print("== audit: each scripted policy on the 8 test inboxes ==")
    audit(TEST_INBOXES)
    print("\n== per-turn bonus sweep ==")
    bonus_sweep(TEST_INBOXES)
    print("\n== toy training over the six policies, mean final probabilities, 100 seeds ==")
    names = list(POLICIES)
    print(f"{'reward':16s} " + " ".join(f"{n:>8s}" for n in names))
    for label, fn in REWARDS.items():
        P = np.mean([train(fn, TRAIN_INBOXES, s) for s in range(100)], axis=0)
        print(f"{label:16s} " + " ".join(f"{x:8.2f}" for x in P))
```

Run with `python ch19_mini_email_agent.py` (about one minute).

---

## 10. A checklist for your own agent

Distilled from the case (and my own additions, marked):

1. **Build the environment and a baseline first.** Benchmark prompted models; fix tools and data before training.
2. **Get data, even if synthetic,** and filter it; split by the unit that shares context (inbox, user, document).
3. **Keep the agent loop simple;** let training teach the behavior.
4. **Design the reward as a ranking of outcomes:** correct (with efficiency), then abstaining, then wrong. Penalize wrong answers more than abstaining. *(Chapter 12.)*
5. **Do not pay for effort.** No credit for more turns or more tool calls.
6. **Use a golden answer** wherever you have one; keep a separate correctness instrument. *(Chapters 13, 17, 18.)*
7. **Track more than reward:** turns, hallucination rate, parse failures, bad tool calls, tokens, reward std. *(Chapter 10.)*
8. **Read outputs** every few steps.
9. **Hold out test units,** evaluate with intervals and seeds, compare to the strongest baseline you can afford. *(Chapter 18.)*
10. **Report honestly:** narrow task, training and test from similar data, no claim about other domains.

---

## 11. Common mistakes

1. **Quoting "beats o3" without its caveats:** narrow task, similar data, no intervals I could check.
2. **Rewarding effort** (turns, tool calls).
3. **No penalty for wrong answers,** so guessing is rational.
4. **Splitting train and test by question** when questions share an inbox.
5. **Skipping the prompted baseline,** then not knowing whether RL helped.
6. **Trusting aggregate metrics** and not reading rollouts.
7. **Mixing up setups:** the blog (10 steps, 30-step validation), the notebook (6 turns, RULER) and the notebooks page differ.

---

## 12. Exercises

1. **Rank it.** Without running anything, rank the six policies under the ART•E-style reward, then check against the audit.
2. **Break the penalty.** Change the wrong-answer reward from -1 to 0. What happens to `guess` versus `abstain`, and to the trained policy?
3. **Raise the turn bonus.** Raise the 0.2 efficiency bonus in the ART•E-style reward to 1.0. What does the audit say about `careful` versus `hasty`?
4. **New behavior.** Add a policy that searches twice with different keywords and answers from the better hit. Where does it rank?
5. **Split.** Make the test inboxes share projects with the training inboxes (seed overlap). What changes in `careful` versus `hasty`, if anything, and what does it say about contamination?
6. **Your agent.** Fill in the Section 10 checklist for an agent you want to build, and name your cheapest-way-to-cheat for each reward term.

---

## 13. Chapter recap

- ART•E is an email research agent trained with GRPO: synthetic Q&A from the Enron corpus (about 4,000 questions, 20 train and 8 test inboxes), three tools, a turn limit.
- The team **benchmarked prompted models first** to find environment problems RL can't fix.
- The reward combined **judged correctness**, a **small turn bonus** and a **wrong-answer penalty**. Partial credit for finding emails didn't help; partial credit for more turns led to **repeating tool calls**.
- Training used 12 questions x 4 rollouts per batch, with about 15 tracked metrics and manual review; the reported cost was about $80 on one H100.
- The "beats o3" result is **the team's claim**; I could not verify numbers.
- In my offline miniature, correct-only reward ties efficient and wasteful behavior and barely penalizes guessing; the ART•E-style reward selects the careful policy; paying for turns selects the padded one.
- Sources were secondary and disagree in places: check the notebook and your version.

---

## Key terms

- **ART•E**: OpenPipe's email research agent example.
- **Enron corpus**: the public email dataset the questions were generated from.
- **`how_realistic` filter**: a 0-1 score used to drop unrealistic synthetic questions.
- **Golden answer**: the reference answer a judge compares against.
- **Turn bonus**: a small reward for finishing in fewer turns.
- **Wrong-answer penalty**: a reward penalty that makes abstaining better than guessing.
- **Padding**: using extra turns because the reward pays for them.
- **Inbox split**: separating train and test at the level of whole mailboxes.

---

## Further reading

- ART's notebooks page and the ART•E notebook (`examples/art-e.ipynb` in `OpenPipe/art-notebooks`): read the real system prompt, reward setup and group sizes.
- The ART•E README and the `OpenPipe/email-deep-research` repository: I did not read these; start there for first-hand details.
- OpenPipe's ART•E blog post, "ART·E: How We Built an Email Research Agent That Beats o3" (now archived): the primary source I could not read.
- Chapters 10-13 and 17-18 for the techniques used here.

**Next: Chapter 20: Tool-Using Agents: MCP•RL and LangGraph.** Training agents against real tool servers and framework-built agents.
