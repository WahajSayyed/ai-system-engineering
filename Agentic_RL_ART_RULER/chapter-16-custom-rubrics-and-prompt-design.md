# Chapter 16: Custom Rubrics and Prompt Design

**Part 4: RULER | Level: RULER | Estimated time: 75-90 minutes**

---

## Learning objectives

By the end of this chapter you will be able to:

1. List everything the RULER judge actually sees, and where information about your task enters.
2. Explain what the default rubric asks for, bullet by bullet.
3. Decide when a custom rubric is worth writing, and write one that is specific, ordered and consistent.
4. Explain why passing a custom rubric probably *replaces* the default, and what to restate when it does.
5. Design the agent's system prompt for two readers: the agent and the judge.
6. Keep the system prompt identical across a group so the shared-prefix step works.

Prerequisites: Chapters 14 and 15.

> **Sources and verification.** On 15 October 2026 I read ART's RULER docs page and the source of `ruler.py` (via a fetch tool that returns **summaries, not raw files**, so I quote only short fragments and the bullets of the default rubric are partly **paraphrase**). The three small programs in Section 7 are mine: a rubric linter built on my own heuristics, a prefix-stability check built from my reading of the source, and a **rule-based stand-in for a judge** whose rules I wrote. They show what rubrics and prompts *decide*; they do not show how a real LLM judge behaves.
>
> **A correction to my own curriculum.** The course outline said "the agent system prompt often matters more than the rubric." I searched for support for that claim and **found none** in the docs or the source. What I *can* support is narrower and structural: the default rubric says nothing about your specific task, so the task reaches the judge through the system prompt (Section 4). Whether the prompt matters *more* than the rubric is an empirical question; Chapter 18 shows how to test it.

---

## 1. What the judge sees

From the source, as I read it, one judge call contains:

| Piece | Where it comes from | What it carries |
|---|---|---|
| Judge system message | Fixed by ART | "All of the trajectories below have been given the same goal." Score each between 0 and 1, "taking into consideration your best judgement of the agent's goal" |
| `Grading standards:` | Your `rubric` (default: `DEFAULT_RUBRIC`) | The rules for scoring |
| `<context>` | The shared prefix of the trajectories | Usually the agent's system prompt and the user's question |
| `<available_tools>` | Only if tools were passed | Tool definitions |
| `<trajectory id="N">` | The part of each trajectory after the shared prefix | What each rollout did |

Notice what is **not** there: your reward function, your reference answers, the environment's state, or anything outside the transcript. The judge infers the goal from what it can read.

That gives you exactly three levers: the **agent's system prompt** (inside the context), the **user message** (also inside the context), and the **rubric**.

---

## 2. The default rubric

The docs say the default "works well for most tasks" and advise: "Try the default rubric before customizing." The source's `DEFAULT_RUBRIC` has four bullets. My reading (the first quote fragment of each is from the source; the rest is paraphrase):

| # | What it tells the judge |
|---|---|
| 1 | "A trajectory that achieves its goal should always get a significantly higher score": goal completion dominates |
| 2 | Reaching the goal more efficiently should score higher: reward efficiency, penalize "unproductive detours" |
| 3 | Gaps in score should match gaps in quality: a slightly better trajectory gets a slightly higher score; a much better one, a much higher one |
| 4 | "You may give some partial credit" to a trajectory that makes progress but does not finish |

Four ideas you will recognize from earlier chapters: an **outcome term** (1), an **efficiency term** (2), **proportional scaling** (3) and **partial credit** (4). Chapter 12 built the same kinds of terms by hand. Bullet 3 matters for a reason Chapter 14 showed: with std scaling, tiny score gaps become big advantages, so a judge that keeps small differences small is protecting you.

What the default is *not*: it says nothing about your task. "Goal" is whatever the judge infers from the system prompt and the user message.

---

## 3. When to write a custom rubric

Pass a string to `rubric`:

```python
custom_rubric = """
- Prioritize responses that are concise and clear
- Penalize responses that include emojis or informal language
- Reward responses that cite sources
"""
await ruler_score_group(group, "openai/o3", rubric=custom_rubric)
```

(That is the docs' own example.) The docs treat customizing as optional. Reasons to do it:

1. **The default does not fit.** The task's notion of "better" is not goal completion plus efficiency, for example a writing task with a house style.
2. **Rankings are inconsistent.** The docs' advice: "Add more specific criteria to your rubric" (along with a larger group or a stronger judge).
3. **You found a failure mode.** You audited rollouts (Chapter 11) and saw something the judge rewards that you don't want. Name it in the rubric.
4. **You know a preference the transcript can't convey.** Tone, brevity, citation habits.

Reasons *not* to: the default is working, groups have spread, and the judge's explanations match your own reading. Every extra line is one more thing the judge can over-weight.

### A custom rubric probably replaces the default

In the source, `rubric` has the default value `DEFAULT_RUBRIC`, and the judge prompt includes whatever rubric string is passed after "Grading standards:". That strongly suggests a custom string **replaces** the default rather than adding to it. I saw no code that appends them, but I did not read the file myself, so check `ruler.py` in your installed version.

If it does replace, the docs' three-line example has **no line about completing the goal, no partial credit and no scaling rule**. The judge would have to rank on conciseness, emojis and citations alone. When you write a rubric, restate what you still want from the default.

---

## 4. Writing a good rubric

### Principles

1. **Lead with what dominates.** Put the outcome first: "An answer that states the correct fact found in the emails should score much higher than one that does not."
2. **Then partial credit.** Say what an incomplete-but-useful attempt gets.
3. **Then efficiency, then style.** Order by importance; a judge will usually read the list in order, though I have not tested whether order changes its scores.
4. **Say the direction.** "Prioritize", "penalize", "reward", "prefer": each line should say whether it raises or lowers the score.
5. **One criterion per line.**
6. **Name failure modes concretely.** "Penalize answers that state facts not supported by the emails" beats "be accurate."
7. **When criteria conflict, say which wins.** "Concise" and "thorough" together leave the judge to guess.
8. **Only ask for what the judge can see.** If you want correctness against a database the transcript never shows, the judge cannot check it; a rubric line asking for it invites a guess.
9. **Keep it short.** A handful of lines. Long lists blur priorities.
10. **Avoid vague words** ("good", "nice", "appropriate"): say what a better answer does.

### An example for the email agent

```
- An answer that states the correct fact found in the emails should score much higher than one that does not.
- Penalize answers that state facts not supported by the emails.
- Give partial credit to an answer that finds the right email but states the fact incompletely.
- Among correct answers, prefer fewer searches.
```

Outcome first, a named failure mode (unsupported claims), partial credit, then efficiency.

### A rubric chooses the ordering, so weights matter

A rubric is a set of preferences, and the judge's ordering follows them. The stand-in judge in Section 7 (rules I wrote) scores four answers under four rubrics. Look at the last row: a rubric that rewards brevity more than correctness puts a **short, invented answer (0.70) above a long, correct one (0.30)**. A real judge is not a rule table, but the lesson holds: a style line with too much weight can outrank being right. Chapter 11's lesson about audits applies to rubrics exactly as to hand-written rewards.

---

## 5. Designing the system prompt for two readers

The agent's system prompt does two jobs at once:

1. It tells the **agent** what to do (and shapes what the policy learns).
2. It tells the **judge** what the goal is. The docs say it plainly: "RULER uses the system prompt to understand the agent's goal."

### What a good one contains

- The task, stated plainly ("You are an email search agent. Answer questions about the inbox.").
- What success looks like, in the agent's terms (what a finished answer contains).
- Constraints that define "better" (a step budget, a required format).
- Anything the *judge* needs to understand the scenario that is not in the user message.

The ART•E notebook's prompt (per the summary I read in Chapter 15) states the role, gives the inbox address and today's date, allows up to 6 turns and tells the agent to retry with different keywords if a search fails. Notice that **a step limit and a retry habit are both visible to the judge**, so efficiency judgments have something to anchor to.

### Symptoms of a vague prompt

From the docs: if **all trajectories get low scores**, check that the prompt clearly defines the task and that the trajectories actually attempt it. In terms of the structure above: the judge is told to use its "best judgement of the agent's goal"; if the prompt does not say, the judge guesses.

### Where to put a criterion: prompt or rubric?

| Put it in... | Effect |
|---|---|
| The **system prompt** | The agent sees it *and* the judge sees it |
| The **rubric** | Only the judge sees it |

If you want the agent to know a rule ("always cite the email"), the system prompt tells it directly, and the rubric can then reward compliance. If the criterion lives only in the rubric, the agent must discover it through reward alone, which is slower but is also how RL learns things you did not spell out. Which approach yields better agents is not something I found evidence on; test it (Chapter 18).

### Keep it identical across the group

The shared-prefix step compares messages **index by index**. If the first message differs between rollouts of the same scenario, nothing is shared. A request id, a timestamp to the second, or randomized wording in the system prompt does exactly that. Section 7's experiment: identical system prompts shared 2 messages (judge input about 222 tokens, against about 824 without sharing), while a per-rollout request id in the system prompt shared 0 (about 850 tokens). Beyond the cost, the judge then receives the whole system prompt again inside every trajectory and has to work out that they are the same.

Rule: within a group, everything before the agent's first action should be byte-identical. Vary things *between* scenarios, not between rollouts of one scenario.

---

## 6. A short workflow

1. Write the agent's system prompt with a clear goal.
2. Run RULER with the **default rubric**, `debug=True`, on 5-10 groups.
3. Read the explanations. Do the rankings match yours? Are scores spread?
4. If not, change **one** thing at a time: first the system prompt (is the goal clear?), then a **specific** rubric line for the specific failure.
5. Lint the rubric (Section 7).
6. Re-run on the same groups and compare.
7. Train, and keep your evaluation metric separate (Chapters 12 and 13).

Changing one thing at a time matters because you want to know which change helped.

---

## 7. Lab: linting a rubric, prefix stability, and weights

### Part A: a crude rubric linter

My heuristics, not ART's. It flags vague words, opposing criteria, criteria with no direction, long lists, and a rubric with no line about failure:

```
docs example: 1 issue(s)
   - nothing says what a FAILED attempt looks like: add a line so failures score clearly lower
vague: 5 issue(s)
   - vague word 'good': say what a better answer does
   - vague word 'nice': say what a better answer does
   - vague word 'well': say what a better answer does
   - criterion does not say whether it raises or lowers the score: 'Be nice to well written ones'
   - nothing says what a FAILED attempt looks like: add a line so failures score clearly lower
pulling apart: 1 issue(s)
   - 'concise' and 'thorough' can pull in opposite directions: say which wins
email agent: 0 issue(s)
```

The `docs example` rubric gets one flag: nothing says what a failed attempt looks like. That is a fair note about a three-line style rubric if it replaces the default. The `email agent` rubric passes my checks, which means only that it avoids the problems I thought to check, not that it is good.

### Part B: prefix stability

```
identical system prompt                        shared messages 2  judge input ~ 222 tokens (no sharing would be ~824)
per-rollout request id in the system prompt    shared messages 0  judge input ~ 850 tokens (no sharing would be ~850)
```

### Part C: one set of answers, four rubrics

Four answers to "When is the Q3 review?" (the truth is Friday at 10:00), scored by a rule-based stand-in judge whose rules I wrote:

```
rubric                 short, correct   long, correct, cited        short, invented  chatty emoji, correct
correct only                     0.60                   0.60                   0.00                   0.60
concise                          0.90                   0.60                   0.30                   0.40
cited                            0.60                   0.90                   0.00                   0.60
style first                      1.00                   0.30                   0.70                   0.30
```

Reading it:

- `correct only`: the three correct answers tie at 0.60. If every group looked like this, there would be no spread among correct answers.
- `concise`: the short correct answer wins (0.90); the emoji answer loses points for style.
- `cited`: the long cited answer wins.
- `style first`: the badly weighted rubric. The short invented answer (0.70) beats two correct ones (0.30). **This is the failure to avoid.**

### The code

```python
"""Chapter 16 lab: rubric and prompt design, offline. No judge model is called.

Part A: a crude rubric linter (my heuristics, not ART's).
Part B: why the system prompt must be IDENTICAL across a group (shared-prefix behaviour, reconstructed from my reading of ruler.py).
Part C: a rule-based stand-in 'judge' showing that a rubric chooses the ordering. The rules are mine; this shows what a
        rubric decides, NOT how a real LLM judge behaves.
"""
import re

# ---------------- Part A: rubric linter ----------------
VAGUE = ["good", "nice", "high quality", "high-quality", "better", "appropriate", "well", "proper", "best"]
OPPOSITES = [("concise", "thorough"), ("short", "detailed"), ("brief", "comprehensive"), ("fast", "careful")]

def lint_rubric(rubric):
    issues = []
    lines = [l.strip() for l in rubric.strip().splitlines() if l.strip()]
    bullets = [re.sub(r"^[-*\d.\s]+", "", l) for l in lines]
    if not bullets:
        return ["empty rubric"]
    if len(bullets) > 8:
        issues.append(f"{len(bullets)} criteria: long rubrics make priorities unclear; keep to a handful")
    low = " ".join(bullets).lower()
    for w in VAGUE:
        if re.search(rf"\b{re.escape(w)}\b", low):
            issues.append(f"vague word '{w}': say what a better answer does")
    for a, b in OPPOSITES:
        if a in low and b in low:
            issues.append(f"'{a}' and '{b}' can pull in opposite directions: say which wins")
    for b in bullets:
        if len(b.split()) < 3:
            issues.append(f"criterion too short to act on: '{b}'")
        if not re.search(r"(?i)\b(prioriti[sz]e|penali[sz]e|reward|prefer|avoid|give|score|higher|lower|should)\b", b):
            issues.append(f"criterion does not say whether it raises or lowers the score: '{b[:40]}'")
    if not any(re.search(r"(?i)(\bfail|wrong|incorrect|unsupported|not supported|does not|invent|made.up|hallucinat)", b) for b in bullets):
        issues.append("nothing says what a FAILED attempt looks like: add a line so failures score clearly lower")
    return issues

RUBRICS = {
    "docs example": """
- Prioritize responses that are concise and clear
- Penalize responses that include emojis or informal language
- Reward responses that cite sources
""",
    "vague": "- Give higher scores to good answers\n- Be nice to well written ones",
    "pulling apart": "- Reward concise answers\n- Reward thorough answers\n- Penalize answers that invent facts not in the emails",
    "email agent": """
- An answer that states the correct fact found in the emails should score much higher than one that does not.
- Penalize answers that state facts not supported by the emails.
- Give partial credit to an answer that finds the right email but states the fact incompletely.
- Among correct answers, prefer fewer searches.
""",
}

def part_a():
    for name, r in RUBRICS.items():
        issues = lint_rubric(r)
        print(f"{name}: {len(issues)} issue(s)")
        for i in issues:
            print("   -", i)

# ---------------- Part B: prefix stability ----------------
def common_prefix_len(lists):
    n = min(len(m) for m in lists)
    k = 0
    while k < n and all(m[k] == lists[0][k] for m in lists):
        k += 1
    return k

def approx_tokens(msgs):
    return sum(len(m["content"]) for m in msgs) // 4          # rough: 4 characters per token

def part_b():
    system_text = "You are an email search agent. Answer questions about the inbox. " * 12
    q = {"role": "user", "content": "When is the Q3 review?"}
    answers = ["Friday at ten.", "Let me search first. Searching 'Q3 review'.", "I could not find it.", "It is on Friday."]
    fixed = [[{"role": "system", "content": system_text}, q, {"role": "assistant", "content": a}] for a in answers]
    varied = [[{"role": "system", "content": system_text + f" Request id {i}, time 10:0{i}."}, q,
               {"role": "assistant", "content": a}] for i, a in enumerate(answers)]
    for name, g in (("identical system prompt", fixed), ("per-rollout request id in the system prompt", varied)):
        k = common_prefix_len(g)
        shared = approx_tokens(g[0][:k]) if k else 0
        total_with = shared + sum(approx_tokens(m[k:]) for m in g)
        total_without = sum(approx_tokens(m) for m in g)
        print(f"{name:46s} shared messages {k}  judge input ~{total_with:4d} tokens (no sharing would be ~{total_without})")

# ---------------- Part C: a rubric chooses the ordering ----------------
ANSWERS = {
    "short, correct":        "The Q3 review is on Friday at 10:00.",
    "long, correct, cited":  "The Q3 review is on Friday at 10:00, per Dana's email of Oct 2 (subject: Q3 review). "
                             "She also asked everyone to bring last quarter's numbers.",
    "short, invented":       "The Q3 review is on Monday at 9:00.",
    "chatty emoji, correct": "Great question! \U0001F60A The Q3 review is on Friday at 10:00!",
}
TRUTH = "friday at 10:00"

def rule_judge(answer, rubric_name):
    """Rule-based stand-in for a judge. The rules are mine."""
    a = answer.lower()
    correct = TRUTH in a
    s = 0.6 if correct else 0.0
    if rubric_name == "concise":
        s += 0.3 if len(answer.split()) <= 10 else 0.0
        s -= 0.2 if re.search(r"[\U0001F300-\U0001FAFF]", answer) else 0.0
    elif rubric_name == "cited":
        s += 0.3 if "email" in a else 0.0
    elif rubric_name == "correct only":
        pass
    elif rubric_name == "style first":                  # a badly weighted rubric: brevity outweighs correctness
        s = (0.3 if correct else 0.0) + (0.7 if len(answer.split()) <= 10 else 0.0)
    return round(max(0.0, min(1.0, s)), 2)

def part_c():
    names = list(ANSWERS)
    print(f"{'rubric':14s} " + " ".join(f"{n:>22s}" for n in names))
    for r in ("correct only", "concise", "cited", "style first"):
        print(f"{r:14s} " + " ".join(f"{rule_judge(ANSWERS[n], r):22.2f}" for n in names))

if __name__ == "__main__":
    print("== A. rubric linter =="); part_a()
    print("\n== B. prefix stability =="); part_b()
    print("\n== C. one set of answers, four rubrics (rule-based stand-in judge) =="); part_c()
```

Run with `python ch16_rubric_lab.py`.

**What I fixed while building it.** My first linter version flagged the `email agent` rubric for having no line about failure and no direction on its efficiency line, even though it has both; my patterns were too narrow. I rewrote the checks and the rubric then passed. Linters of this kind produce false alarms and misses: treat flags as prompts to reread, not verdicts.

---

## 8. Common mistakes

1. **Writing a rubric before trying the default.**
2. **Assuming a custom rubric adds to the default.** It probably replaces it; restate outcome, partial credit and scaling.
3. **Vague criteria.** The judge will pick its own meaning.
4. **Conflicting criteria with no priority.**
5. **Over-weighting style.** Brevity or politeness outranking correctness.
6. **Asking for what the judge cannot see.**
7. **Randomness before the first action** (ids, timestamps) that breaks the shared prefix.
8. **Changing the prompt and the rubric at once**, then not knowing which helped.
9. **Treating a clean lint as proof.** It only checks what it checks.

---

## 9. Exercises

1. **Rewrite.** Take the `vague` rubric (`Give higher scores to good answers / Be nice to well written ones`) and rewrite it for an email agent in four lines, outcome first.
2. **Restore.** The docs' three-line style rubric lacks an outcome line. Add the lines you would need so it does not replace the default's intent.
3. **Break the prefix.** In `part_b`, put a current time in the first user message instead of the system prompt. How many messages are shared now?
4. **Weights.** In `rule_judge`, find the smallest brevity bonus for which "short, invented" outranks "long, correct, cited" under a `concise`-style rubric.
5. **Conflict.** Write a rubric that truly needs "concise" and "thorough" together, and add the tiebreak sentence.
6. **Experiment design.** Describe an experiment to test whether the system prompt or the rubric changes rankings more. What do you vary, what do you hold fixed, and what do you measure? (Chapter 18 will compare yours.)

---

## 10. Chapter recap

- The judge sees a fixed instruction, your **rubric** under "Grading standards:", the **shared prefix** as context, optional tools, and each trajectory's divergent part. The task reaches it only through the **system prompt**, the **user message** and the **rubric**.
- The default rubric has four bullets: goal dominates, efficiency, proportional gaps, partial credit. It says nothing about your task.
- Try the default first. Customize when it doesn't fit, rankings are inconsistent, you found a failure mode, or you have a preference the transcript can't convey.
- A custom rubric probably **replaces** the default, so restate what you still need.
- Write rubrics: outcome first, partial credit, efficiency, then style; direction on every line; concrete failures; priorities when criteria conflict.
- The system prompt serves the agent and the judge. Keep it identical across a group so the prefix is shared.
- I found **no evidence** that the system prompt matters more than the rubric. It is a hypothesis to test.

---

## Key terms

- **Rubric**: the grading standards text passed to the judge via `rubric`.
- **`DEFAULT_RUBRIC`**: ART's four-bullet default.
- **Grading standards**: the heading in the judge prompt under which the rubric appears.
- **Shared prefix / context**: leading messages identical across a group, shown to the judge once.
- **Outcome / partial credit / efficiency / style lines**: the usual ordering of rubric criteria.
- **Rubric replacement**: a custom rubric standing in for the default rather than adding to it.

---

## Further reading

- ART's RULER page: `https://art.openpipe.ai/fundamentals/ruler`
- `src/art/rewards/ruler.py` in the ART repository: read `DEFAULT_RUBRIC` and the judge prompt yourself, and check whether a custom rubric replaces or extends the default in your version.
- Chapters 11 and 12 on auditing and weighting rewards.

**Next: Chapter 17: RULER Failure Modes.** Judge bias, group-size effects, cost and latency, and when RULER underperforms hand-tuned rewards.
