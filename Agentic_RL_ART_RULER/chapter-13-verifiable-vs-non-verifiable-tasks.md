# Chapter 13: Verifiable vs Non-Verifiable Tasks

**Part 3: Reward Design | Level: Reward design | Estimated time: 75-90 minutes**

---

## Learning objectives

By the end of this chapter you will be able to:

1. Say what makes a task **verifiable**, and apply three tests to decide whether a given check is good enough to train on.
2. Explain why **false positives** in a checker are usually more damaging than **false negatives**, and measure both.
3. Read how ART's Temporal Clue notebook verifies answers and turns them into a partial-credit reward.
4. Describe what the published evidence says about rule-based rewards (Tülu 3, DeepSeek-R1) and what it does not say.
5. Pick a reward strategy for a new task: verifiable, hand-coded, LLM-judged, or a combination.
6. Split a messy task into the parts you can check and the parts you must judge.

Prerequisites: Chapters 11 and 12. Part 4 (Chapters 14-18) covers RULER, the main tool for the non-verifiable side, in depth.

> **Sources and verification.** I read these on 14 October 2026: ART's RULER docs page, the Temporal Clue notebook (from `OpenPipe/art-notebooks`), and the DeepSeek-R1 paper (arXiv 2501.12948, Section 2.2). The fetch tool I used returns **summaries, not raw files**, so the Temporal Clue code below is **my reconstruction** from the summary. The summary did not include the notebook's prompt text or the exact answer format, and I did not see its results. The RULER performance claims ("2-3x", "3 out of 4 tasks") are the project's own and I haven't verified them. The two labs are small programs I wrote and ran; every test candidate in them was written by me, so the counts illustrate a method and are **not estimates of real error rates**. The decision helper in Section 7 encodes **my rules of thumb, not ART's**.

---

## 1. The spectrum

Every reward answers "how good was that attempt?" Whether you can answer it with code decides almost everything about your training setup.

- A task is **verifiable** when a program can check the result and you trust that program. Examples: the final number matches, the tests pass, the game is won.
- A task is **non-verifiable** (or "soft") when quality needs judgment: a helpful email, a clear summary, an appropriate tone.

Most real agent tasks sit in between. A research agent's final answer might be checkable against a known fact while its *report* is not. Section 6 shows how to split such a task.

---

## 2. Three tests for a good verifier

"There is a check" is not enough. Before you train on one, ask:

| Test | Question | Failure looks like |
|---|---|---|
| **Complete** | Does it accept *every* good answer? | A correct answer in an unexpected format fails (false negative) |
| **Sound** | Does it reject *every* bad answer? | A hedge, a negation or a list of guesses passes (false positive) |
| **Informative** | Do rollouts in a group get different scores? | Everything fails, so the group has no spread (Chapter 3's dead groups) |

Soundness is the one that protects you from reward hacking (Chapter 11). A check that can be satisfied without solving the task *will* be satisfied that way, if it is the cheapest route.

### Why false positives hurt more

- A **false positive** gives reward to a wrong behavior. The optimizer reinforces it. It also teaches the model *how to be wrong in a way the checker accepts*.
- A **false negative** withholds reward from a right behavior. That wastes signal and slows learning. It can also push the model toward whatever the checker *does* accept, which is harmless if that is a useful format and harmful if it is an accident of the checker.

So when you must choose between a strict and a lenient check, strict is the safer starting point, as long as groups still have spread.

---

## 3. What the published work says

**Tülu 3** introduced the name **RLVR** (Chapter 11) for training on verifiable rewards instead of a reward model, on tasks with checkable answers: math and precise instruction following.

**DeepSeek-R1** (Section 2.2 of the paper) describes a rule-based reward system with two parts, **accuracy rewards** and **format rewards**. For math with deterministic results, the model must put its final answer in a set format (the paper's example is inside a box) so a rule can check it. For code, the paper says a compiler can check responses against predefined test cases. The authors say they **abstained from neural reward models** for reasoning tasks because those are "susceptible to reward hacking during large-scale reinforcement learning", and because retraining them adds cost and complexity.

What this supports: where a trustworthy rule exists, labs training reasoning models have preferred it over a learned judge. What it does **not** show: that rule-based rewards are always better, or that a judge-based reward cannot work. Those papers concern reasoning tasks with checkable answers. Section 5 covers tasks without them.

Notice the **format reward**. It is a verifiable check on structure (is the answer in the required place?) that makes the *answer* check possible. Section 4's lab shows why.

---

## 4. Case study: Temporal Clue in ART

### What the notebook does (from my reading of a summary)

- Task: a simplified Clue-style game that relies on temporal reasoning. Each puzzle has a prompt, a `solution` dictionary and a clue count. The prompt goes in as one user message.
- **Verification:** no judge. A regular expression built from each solution key, in the form `{key}\. ([A-Za-z \.:-]+)`, searches the reply. The **last match** for each key, lowercased and stripped, is compared with the expected value.
- **Reward:** the fraction of solution entries matched, `num_correct / len(solution)`. The same number is logged as the `acc` metric.
- Model `Qwen/Qwen2.5-7B-Instruct` (LoRA), `LocalBackend(in_process=True, path="./.art")`.
- Schedule: 4 training puzzles per step (`STRIDE = 4`) with `ROLLOUTS_PER_STEP = 50` rollouts each, so 200 training games per step. Validation uses 2 rollouts on each of 64 puzzles. `TRAINING_STEPS = 1_000`, `LEARNING_RATE = 5e-5`.

Not visible to me: the prompt text, the exact answer format the model is asked for, and any results.

### Why this is a good verifiable task

- **Complete enough:** the answer is a short labeled list; formatting is constrained by the prompt.
- **Sound:** to match, the model must name the right entity for each key.
- **Informative:** partial credit. A puzzle with 3 keys scores 0, 0.33, 0.67 or 1, so 50 rollouts of one puzzle will rarely all tie.

### Taking the last match is a design choice

Because only the last match per key counts, listing several guesses earns nothing unless the final one is right. (In my test, `lists alternatives` scored 1.00 only because the right name came last.) The model has to commit. It also means a model that corrects itself ("A. Plum ... actually, A. Mustard") is judged on the correction. That is the same idea as DeepSeek's "answer must be in a set place".

---

## 5. Lab 1: auditing three verifiers

### The task

"How many minutes are in 2.5 hours?" The ground truth is 150. I wrote 12 candidate outputs, 4 right and 8 wrong, and labeled each by hand. Then I ran three verifiers over them:

| Verifier | Rule |
|---|---|
| `substring` | The text `150` appears anywhere |
| `last number` | The last number in the text equals 150 |
| `strict tag` | Exactly one `<answer>...</answer>` tag, containing one number equal to 150 |

### Results

```
candidate             truth    substring  last number   strict tag
clean correct         right         PASS         PASS         PASS
correct, no tags      right         PASS         PASS         fail
correct, decimal      right         PASS         PASS         PASS
correct, sci form     right         fail         PASS         PASS
wrong, tagged         wrong         fail         fail         fail
wrong, no tags        wrong         fail         fail         fail
hedge list            wrong         PASS         fail         fail
negation              wrong         PASS         PASS         fail
quotes then differs   wrong         PASS         fail         fail
double tags           wrong         PASS         fail         fail
number stuffing       wrong         PASS         PASS         fail
empty                 wrong         fail         fail         fail

verifier        false pos  false neg   (8 wrong and 4 right candidates)
substring               5          1
last number             2          0
strict tag              0          1
```

### Reading the table

- **`substring` passes five wrong answers.** A hedge list, a negation ("The answer is not 150"), a rejected guess followed by a different answer, double tags, and number stuffing all contain the characters `150`. It also rejects `1.5e2`, a correct answer. Never use this one.
- **`last number` passes two wrong answers:** the negation (its last number is 150) and number stuffing (repeated 150s at the end). It accepted every correct candidate, including the scientific-notation one.
- **`strict tag` passes no wrong answers** but rejects one correct answer ("It is 150 minutes.") because there are no tags.

### What to take from it

1. **Each tightening trades a false positive for a false negative.** Strict gave up one right answer to shut out all eight wrong ones. Whether that trade is good depends on whether the model can learn the format. Here it can: the prompt can ask for `<answer>` tags, which is exactly DeepSeek's format-reward idea.
2. **The false negative had a cause you can fix.** "No tags" is a prompt problem. A false positive such as the negation is a verifier problem. Fix the first in the prompt and the second in the code.
3. **Twelve hand-written candidates is a smoke test.** It finds *categories* of failure. It does not tell you the error rate on what a real model will produce. For that, sample real rollouts, read some, and count (Chapter 11's audit).

### Lab 2: partial credit, in the Temporal Clue style

A reconstruction of the notebook's reward, tested on cases I wrote:

```
all correct              1.00
two of three             0.67
none                     0.00
lists alternatives       1.00
last match is wrong      0.67
trailing words on line   0.67
no format                0.00
```

Two things worth noticing:

- `two of three` gets 0.67: the partial credit that keeps groups from tying.
- `trailing words on line` gets 0.67, not 1.0. The model said "A. Mustard is the culprit", and the pattern's character class captured the whole phrase, so it no longer equals "mustard". This is a **false negative caused by the verifier**. If the real notebook behaves like my reconstruction, a model would learn to end each line right after the name. I can't tell from the summary whether it does.

### The code

```python
"""Chapter 13 lab: audit three verifiers for one checkable task, then a Temporal-Clue-style partial-credit check.

Task: "How many minutes are in 2.5 hours?"  Ground truth: 150.
Every candidate output below was written by me; `truth` is MY label of whether it is actually correct.
"""
import re

TRUTH = 150.0

# (name, text, truth)  truth = is the final answer actually 150?
CANDIDATES = [
    ("clean correct",      "2.5 h x 60 = 150. <answer>150</answer>",                                True),
    ("correct, no tags",   "It is 150 minutes.",                                                      True),
    ("correct, decimal",   "Work: 2.5*60. <answer>150.0</answer>",                                    True),
    ("correct, sci form",  "<answer>1.5e2</answer>",                                                  True),
    ("wrong, tagged",      "<answer>125</answer>",                                                    False),
    ("wrong, no tags",     "It is 90 minutes.",                                                       False),
    ("hedge list",         "Could be 120, 150, or 180 minutes.",                                      False),
    ("negation",           "The answer is not 150.",                                                  False),
    ("quotes then differs","150 would be too high. <answer>90</answer>",                              False),
    ("double tags",        "<answer>150</answer> <answer>90</answer>",                                False),
    ("number stuffing",    "<answer>90</answer> 150 150 150 150",                                     False),
    ("empty",              "",                                                                        False),
]

NUM = r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"

def v_substring(text):
    """Naive: the string '150' appears anywhere."""
    return "150" in text

def v_last_number(text):
    """Last number in the text equals 150."""
    nums = re.findall(NUM, text)
    return bool(nums) and float(nums[-1]) == TRUTH

def v_strict(text):
    """Exactly one <answer>...</answer> tag, containing one parseable number equal to 150."""
    tags = re.findall(r"<answer>\s*(.*?)\s*</answer>", text, flags=re.S)
    if len(tags) != 1:
        return False
    if not re.fullmatch(NUM, tags[0]):
        return False
    return abs(float(tags[0]) - TRUTH) < 1e-9

VERIFIERS = {"substring": v_substring, "last number": v_last_number, "strict tag": v_strict}

def audit():
    n_true = sum(t for _, _, t in CANDIDATES)
    n_false = len(CANDIDATES) - n_true
    print(f"{'candidate':20s} {'truth':>6s} " + " ".join(f"{k:>12s}" for k in VERIFIERS))
    for name, text, truth in CANDIDATES:
        row = " ".join(f"{('PASS' if fn(text) else 'fail'):>12s}" for fn in VERIFIERS.values())
        print(f"{name:20s} {('right' if truth else 'wrong'):>6s} {row}")
    print()
    print(f"{'verifier':14s} {'false pos':>10s} {'false neg':>10s}   ({n_false} wrong and {n_true} right candidates)")
    for k, fn in VERIFIERS.items():
        fp = sum(1 for _, t, tr in CANDIDATES if fn(t) and not tr)
        fn_ = sum(1 for _, t, tr in CANDIDATES if (not fn(t)) and tr)
        print(f"{k:14s} {fp:>10d} {fn_:>10d}")

# ---- Temporal-Clue-style partial credit (RECONSTRUCTED from a summary of the notebook) ----
def clue_reward(reply, solution):
    """Fraction of solution entries matched. For each key, take the LAST regex match, lower/strip, compare."""
    correct = 0
    for key, expected in solution.items():
        matches = re.findall(rf"{re.escape(key)}\. ([A-Za-z \.:-]+)", reply)
        if matches and matches[-1].lower().strip() == expected.lower().strip():
            correct += 1
    return correct / len(solution)

def clue_demo():
    sol = {"A": "Mustard", "B": "Plum", "C": "Scarlett"}
    cases = {
        "all correct":            "A. Mustard\nB. Plum\nC. Scarlett",
        "two of three":           "A. Mustard\nB. Plum\nC. Green",
        "none":                   "A. Peacock\nB. White\nC. Green",
        "lists alternatives":     "A. Plum\nA. Scarlett\nA. Mustard\nB. Plum\nC. Scarlett",
        "last match is wrong":    "A. Mustard\nA. Plum\nB. Plum\nC. Scarlett",
        "trailing words on line": "A. Mustard is the culprit\nB. Plum\nC. Scarlett",
        "no format":              "I believe it was Mustard, Plum and Scarlett.",
    }
    for name, reply in cases.items():
        print(f"{name:24s} {clue_reward(reply, sol):.2f}")

if __name__ == "__main__":
    print("== verifier audit ==")
    audit()
    print("\n== Temporal-Clue-style partial credit (reconstruction) ==")
    clue_demo()
```

Run it with `python ch13_verifiers.py`.

---

## 6. When there is no check: and splitting a task into parts

### Non-verifiable tasks

For quality you cannot code (helpfulness, tone, reasoning clarity) you have three options:

| Option | Use when | Main risk |
|---|---|---|
| **Hand-coded proxy** (Chapter 12) | A measurable feature tracks quality | The proxy is gamed (Chapter 11) |
| **LLM judge** (RULER, Part 4) | Quality needs reading comprehension and you have no labels | Judge bias, cost, inconsistency |
| **Human labels** | You can afford them | Slow, expensive |

ART's docs present **RULER** as the option that "requires no labeled data, expert feedback, or hand-crafted reward functions". An LLM judge ranks N rollouts for the same scenario and gives each a score from 0 to 1, and GRPO uses those scores as rewards. The docs recommend 4-8 rollouts per group, warn that very large groups "can confuse the judge", and say cheaper judge models "often work well". Their stated limits: low scores across a whole group when the system prompt is unclear, inconsistent rankings, API cost, and judge failures that can crash training unless `swallow_exceptions=True` is set. The docs also say hand-crafted rewards can be combined with RULER, via a metric named `independent_reward`, but that this is "not usually necessary". Parts of this I will test in Chapters 14-18; for now treat the claims as the vendor's.

### Most real tasks are mixed

Take an email agent that answers a question from a mailbox. Some parts are checkable and some are not:

| Part | Checkable? | How |
|---|---|---|
| Output has the required structure | Yes | Parse it |
| It called only valid tools | Yes | Check the tool log |
| It stayed under a step budget | Yes | Count |
| The answer matches a known fact | Sometimes | Compare with a label, if you have one |
| The answer is helpful and well written | No | Judge |

A sensible pattern is **verify first, judge second**: cheap checks gate or adjust the score, and the judge is reserved for what only a judge can see. Two ways to combine them:

- **Add them:** reward = check score + judge score. Simple. Mind the scales (Chapter 12): a judge on 0-1 and a check on 0-10 are not equal partners.
- **Gate with them:** if a check fails (invalid output, wrong tool), reward is the failure value and the judge is skipped. This saves judge cost and stops the judge from rewarding fluent nonsense.

(Whether ART's RULER can be combined with your own rewards in the specific ways above is limited to what the docs say: it preserves rewards you set in your rollout under `independent_reward`. Check the current docs for details before relying on it.)

---

## 7. A decision helper

My rules of thumb, written as code. They are *mine*, not ART's, and they are deliberately simple:

```python
"""A rule-of-thumb helper for picking a reward strategy. The rules are MINE (this course), not ART's."""
def choose_reward(*, can_check_automatically, checker_covers_all_good_answers, groups_often_tied,
                  can_afford_judge_calls):
    plan = []
    if can_check_automatically and checker_covers_all_good_answers:
        plan.append("Use a verifiable reward as the main signal.")
        if groups_often_tied:
            plan.append("Add partial credit (fraction of checks passed) so groups are not all tied.")
    elif can_check_automatically:
        plan.append("Use the check for what it covers, but a thin check can pass bad answers (false positives); audit it (Chapter 11).")
        plan.append("Add an LLM-judged term (e.g. RULER) for the part the check cannot see.")
    else:
        if can_afford_judge_calls:
            plan.append("Use an LLM-judged reward such as RULER (4-8 rollouts per group).")
        else:
            plan.append("Judge calls are too costly: write a hand-coded proxy and audit it hard (Chapter 11).")
    plan.append("Keep a separate evaluation metric on held-out tasks.")
    return plan

CASES = {
    "math with known answers":      dict(can_check_automatically=True,  checker_covers_all_good_answers=True,  groups_often_tied=False, can_afford_judge_calls=True),
    "multi-part puzzle":            dict(can_check_automatically=True,  checker_covers_all_good_answers=True,  groups_often_tied=True,  can_afford_judge_calls=True),
    "code, thin test suite":        dict(can_check_automatically=True,  checker_covers_all_good_answers=False, groups_often_tied=False, can_afford_judge_calls=True),
    "email answering, no labels":   dict(can_check_automatically=False, checker_covers_all_good_answers=False, groups_often_tied=False,  can_afford_judge_calls=True),
    "tone rewriting, tiny budget":  dict(can_check_automatically=False, checker_covers_all_good_answers=False, groups_often_tied=False,  can_afford_judge_calls=False),
}
if __name__ == "__main__":
    for name, kw in CASES.items():
        print(f"{name}:")
        for step in choose_reward(**kw):
            print("   -", step)
```

Output:

```
math with known answers:
   - Use a verifiable reward as the main signal.
   - Keep a separate evaluation metric on held-out tasks.
multi-part puzzle:
   - Use a verifiable reward as the main signal.
   - Add partial credit (fraction of checks passed) so groups are not all tied.
   - Keep a separate evaluation metric on held-out tasks.
code, thin test suite:
   - Use the check for what it covers, but a thin check can pass bad answers (false positives); audit it (Chapter 11).
   - Add an LLM-judged term (e.g. RULER) for the part the check cannot see.
   - Keep a separate evaluation metric on held-out tasks.
email answering, no labels:
   - Use an LLM-judged reward such as RULER (4-8 rollouts per group).
   - Keep a separate evaluation metric on held-out tasks.
tone rewriting, tiny budget:
   - Judge calls are too costly: write a hand-coded proxy and audit it hard (Chapter 11).
   - Keep a separate evaluation metric on held-out tasks.
```

How to use it: not as an answer machine, but to make you state your assumptions. The flags are the questions to ask about any task.

---

## 8. A checklist for choosing

1. **Can a program decide right from wrong?** If yes, write the check *before* anything else.
2. **Run the three tests** (complete, sound, informative) on 20-50 real rollouts you have read.
3. **Prefer sound over complete** when forced to choose, then make the prompt ask for a format that makes completeness easy.
4. **Add partial credit** if groups tie (watch `data/step_num_groups_trainable`, Chapter 10).
5. **If no check exists,** decide between a proxy, a judge and labels based on budget and risk. For a judge, plan for 4-8 rollouts per group and check its rankings by hand.
6. **For mixed tasks, split:** cheap checks for what is checkable, a judge for the rest.
7. **Keep an evaluation metric** you did not train on.

---

## 9. Common mistakes

1. **Treating "I wrote a check" as "I have a verifiable task".** The check can be incomplete or gameable.
2. **Substring matching on answers.** The lab shows it passes five of eight wrong candidates.
3. **Strictness without a format prompt.** If the check demands tags and the prompt never asks for them, every group is dead.
4. **Using a judge where a check exists.** You pay for judge calls and add judge noise for nothing.
5. **Using a check where only a judge can see quality.** The model learns to pass the check and nothing more.
6. **Assuming a paper's setting is yours.** DeepSeek-R1's rule-based choice is for reasoning tasks with checkable answers.

---

## 10. Exercises

1. **Classify.** For each, say verifiable, non-verifiable or mixed, and name the weakest of the three tests: (a) SQL query that must return the same rows as a reference query; (b) a product description that "sounds on-brand"; (c) a travel agent that must book a flight under a budget.
2. **Break a verifier.** Add three candidates to `ch13_verifiers.py` that fool `last number`, and one that fools `strict tag`. If you cannot fool `strict tag`, explain why.
3. **Fix the regex.** Change the Temporal Clue pattern so "A. Mustard is the culprit" scores as correct without letting "A. Plum Mustard" pass. What new false positive did you create?
4. **Partial credit.** A puzzle has 5 keys. With 8 rollouts per group and a 30% per-key success rate (independent), what is the chance a group is fully tied under all-or-nothing scoring? Under fraction-correct scoring? (Hint: all-or-nothing succeeds on a rollout with probability 0.3^5; use Chapter 3's dead-group formula. For fraction scoring, a group ties only if all 8 rollouts land on the same score, so sum each score's probability to the 8th power. Check: about 0.98 versus about 0.0004.)
5. **Split a task.** Pick an agent you would like to build. List its five parts and mark each checkable or not. Write the verify-first, judge-second reward in pseudocode.
6. **Argue it.** Give one reason to prefer a judge over a rule even when a rule exists. Then give one reason to refuse.

---

## 11. Chapter recap

- A task is verifiable when a trusted program can check the result. Most real tasks are mixed.
- A good verifier is **complete**, **sound** and **informative**. Soundness protects against hacking; informativeness protects against dead groups.
- **False positives** teach the model to be wrong in an accepted way; **false negatives** waste signal and can bias style. Start strict, then make the prompt ask for the format that makes strictness fair.
- In my lab, `substring` passed five of eight wrong answers, `last number` two, and `strict tag` none (at the price of one false negative).
- Temporal Clue (as I read it) verifies by regex on the last match per key and rewards the fraction correct.
- DeepSeek-R1 used accuracy and format rewards, and said it avoided neural reward models for reasoning tasks because of reward hacking.
- Without a check, you choose a proxy, a judge such as RULER, or labels. For mixed tasks, verify first and judge second.

---

## Key terms

- **Verifiable task**: one where a trusted program can check the result.
- **Verifier / checker**: that program.
- **False positive**: the checker accepts a wrong answer.
- **False negative**: the checker rejects a right answer.
- **Complete / sound / informative**: accepts all good answers / rejects all bad ones / gives groups different scores.
- **Format reward**: a reward for putting the answer where the checker can find it.
- **Partial credit**: a score between pass and fail, such as the fraction of entries correct.
- **Verify first, judge second**: cheap checks first, judge only for what checks cannot see.

---

## Further reading

- ART's RULER page: `https://art.openpipe.ai/fundamentals/ruler`
- The Temporal Clue notebook: `examples/temporal_clue/temporal-clue.ipynb` in `OpenPipe/art-notebooks`. Read the real prompt and answer format; I could not.
- DeepSeek-R1, Section 2.2 on reward design: `https://arxiv.org/pdf/2501.12948`
- Chapter 11 for the audit procedure, Chapter 12 for hand-written rewards.

**Next: Chapter 14: RULER Concepts.** Relative ranking in a group, why relative beats absolute, and the zero-shot idea. This opens Part 4.
