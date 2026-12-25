# Chapter 17: RULER Failure Modes

**Part 4: RULER | Level: RULER | Estimated time: 90-120 minutes**

---

## Learning objectives

By the end of this chapter you will be able to:

1. Name the main ways an LLM-judged reward goes wrong: position bias, verbosity bias, self-preference, weak reasoning, noise amplification and cost.
2. Say what the research literature measured about these biases, and why those numbers are dated.
3. Detect position bias and length bias with simple probes.
4. Explain why a biased judge can pull a policy toward a *worse* output, and where the threshold sits.
5. Weigh group size against judge confusion and cost.
6. Say when RULER is the wrong tool and a hand-written or verifiable reward is better.

Prerequisites: Chapters 11, 13-16.

> **Sources and verification.** Judge-bias figures come from one paper, *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena* (arXiv 2306.05685), read on 15 October 2026 through a fetch tool that returns summaries (so I quote numbers and short fragments only). **Its models were Claude-v1, GPT-3.5 and GPT-4, from 2023.** Current judges may behave differently, and I did not test any. RULER-specific statements come from ART's RULER docs page and my Chapter 14-15 reading of `ruler.py`. Everything in the lab is a **synthetic judge** whose biases are dials I set, so the lab shows *consequences and detection methods*, **not how big any real judge's biases are**. Notably, I did **not** find, in the summaries I read, any step in `ruler.py` that shuffles trajectory order; check your installed version.

---

## 1. A map of failure modes

| Failure | What you'd see | Cause | First defense |
|---|---|---|---|
| **Position bias** | Scores depend on where a trajectory is listed | Judge favors early (or late) items | Probe it; average over orders |
| **Verbosity / length bias** | Longer answers score higher regardless of quality | Judge mistakes length for effort | Probe it; rubric line; length cap |
| **Self-preference** | Judge favors outputs that resemble its own | Same-family preference | Use a judge from a different family than the policy, and audit |
| **Weak reasoning** | Wrong answers scored well, especially on math or logic | Judge can't verify what it can't compute | Reference answers, or a verifiable check |
| **Inconsistent rankings** | Re-judging the same group gives different orders | Judge noise | Stronger judge, specific rubric, larger group (docs) |
| **Noise amplification** | Tiny score gaps drive big updates | Std scaling (Chapter 14) | Watch `reward_std_dev`; avoid near-tie groups |
| **Judge confusion at scale** | Rankings get worse as groups grow | Too much to compare in one call | 4-8 per group (docs) |
| **Cost and latency** | Judge bills and slow steps | One call per group per step | Cheaper judge, smaller groups, `after_each` overlap |
| **Dropped groups** | Fewer groups reach training | `swallow_exceptions=True` hiding failures | Count drops (Chapter 15) |
| **Hacking the judge** | Reward climbs, real quality doesn't | Policy learns what the judge likes | Audit (Chapter 11), held-out metric |
| **Blind spots** | Facts the transcript doesn't show can't be checked | Judge sees only trajectories | Add checks for checkable parts (Chapter 13) |

The docs list only some of these (low scores, inconsistent rankings, cost, judge failures, large groups). The rest are well-known properties of LLM judges that apply to any judge-based reward.

---

## 2. What the research measured

The MT-Bench paper examined "position, verbosity, and self-enhancement biases, as well as limited reasoning ability". Its figures (2023 models, so treat them as illustrations of *the kind* of problem, not as today's rates):

**Position bias.** With the default prompt, the fraction of cases where a judge gave the same verdict after the two answers were swapped:

| Judge | Consistent after swap | Favored the first position |
|---|---|---|
| Claude-v1 | 23.8% | 75.0% |
| GPT-3.5 | 46.2% | 50.0% |
| GPT-4 | 65.0% | 30.0% |

The authors note that only GPT-4 was consistent in more than 60% of cases.

**Verbosity bias.** On 23 answers padded with a repeated, rephrased list, the judge was fooled in 91.3% of cases for Claude-v1 and GPT-3.5, and 8.7% for GPT-4.

**Self-enhancement.** GPT-4 favored itself with a 10% higher win rate and Claude-v1 with 25% higher; GPT-3.5 showed none, and the authors say the data was too limited to be sure.

**Weak reasoning and mitigations.** On 10 math questions (20 comparisons), the default judge failed 14 of 20; chain-of-thought lowered that to 6 of 20 (though the authors report CoT judges often repeated the same mistakes as the answers they judged); giving the judge a reference answer lowered it to 3 of 20 (15%). Judging both orders and declaring a win only if the answer wins in both counts inconsistent results as ties. A few-shot judge raised GPT-4's consistency from 65.0% to 77.5% at roughly 4 times the API cost.

**Agreement with humans.** GPT-4's pairwise agreement with human votes was 85% on MT-bench (non-tie votes), against 81% among humans.

What to take from this:

- Biases are real and can be large for some judges, small for others.
- Mitigations exist, and most cost extra judge calls.
- A **reference answer** helped most on reasoning, which points toward Chapter 13: where you have the truth, use it.
- RULER's docs recommend cheaper judges (such as Qwen3 32B) "often work well". The paper's numbers say judge quality varies widely, so test the judge you choose (Chapter 18).

---

## 3. Lab: detecting and measuring biases offline

The judge here is **synthetic**: it returns true quality plus a bias term I set plus noise. Because I know the truth, I can check whether a probe finds the bias and how much it costs.

### Part A: how much biases hurt, and the probes

Pairwise ordering accuracy against true quality (6 rollouts per group, 400 groups), then two probes:

```
pairwise ordering accuracy vs TRUE quality (6 rollouts per group, 400 groups)
judge                         accuracy
unbiased                         0.907
position bias 0.10               0.874
position bias 0.30               0.777
length bias 0.05                 0.862
length bias 0.15                 0.739

position probe: mean score deviation by display position (first ... last)
  unbiased               [0.002, 0.0, -0.001, 0.0, -0.0, -0.001]
  position bias 0.30     [0.14, 0.085, 0.029, -0.029, -0.084, -0.142]

length probe: correlation of length with score, quality removed
  unbiased                 0.01
  length bias 0.05         0.62
  length bias 0.15         0.85
```

- **Ordering accuracy** falls from 0.907 (unbiased) to 0.777 with a 0.30 position bonus and to 0.739 with a 0.15-per-unit length bonus.
- **The position probe** shows each group in random orders and averages the score deviation by display position. An unbiased judge gives about zero everywhere. The biased one gives a steady slope from +0.14 (first) to -0.14 (last).
- **The length probe** correlates length with score after removing the effect of true quality. Unbiased: 0.01. With a length bias: 0.62 and 0.85.

On a real judge you do not know the true quality, so the probes work from **disagreement with itself** (position) and from **leftover correlation** (length). The position probe needs the judge to be called on shuffled orders; the length probe needs a quality signal (human labels or a verifiable check) to remove.

### Part A2: averaging over orders

A mitigation sketch: judge the same group in several random orders, map the scores back, and average.

```
position bias 0.30: pairwise ordering accuracy vs number of orders averaged (judge calls per group)
   orders  biased judge   unbiased judge (control)
        1         0.761                      0.898
        2         0.839                      0.932
        4         0.879                      0.949
        8         0.906                      0.963
length bias 0.15 with 8 orders averaged: 0.743  (reordering does not remove a length bias)
```

Two things to notice:

1. Averaging orders raises the position-biased judge from 0.761 to 0.906 with 8 orders, a large gain.
2. **The control column shows part of that gain is just noise averaging.** An *unbiased* judge also improves, from 0.898 to 0.963 (+0.065, against +0.145 for the biased judge: about 45% of the biased judge's gain), because repeated calls average out random scatter. So the benefit of reordering is *the difference* between the columns, not the whole rise. The gap between biased and unbiased judges narrows (0.137 to 0.057) but does not close.
3. **Reordering does nothing for a length bias** (0.743 for the length-biased judge after 8 orders, no better than a single call).

Cost: k orders means k judge calls per group. That is the same trade as the paper's few-shot mitigation: better judgments for more money. You can run it yourself with ART's lower-level `ruler(message_lists, ...)` (Chapter 15), which takes raw message lists; I did not test this against ART.

### Part B: a biased judge pulls a policy toward a worse output

A toy policy chooses among four outputs. The judge's score is `quality + len_bias x length`. The **true utility** is `quality - 0.15 x length`: the user genuinely values brevity. The two good outputs differ by only 0.05 in judge-visible quality:

```
judge score = quality + len_bias x length ;  TRUE utility = quality - 0.15 x length
true utilities: {'short-good': 0.8, 'long-good': 0.6, 'short-meh': 0.5, 'long-meh': 0.3}
len_bias short-good  long-good  short-meh   long-meh  true utility
    0.00       1.00       0.00       0.00       0.00         0.799
    0.03       0.99       0.00       0.00       0.00         0.799
    0.05       0.49       0.51       0.00       0.00         0.697
    0.10       0.00       1.00       0.00       0.00         0.600
    0.20       0.00       1.00       0.00       0.00         0.600
```

(100 seeds per row, the same update rule as Chapters 3 and 11.)

- With **no bias**, the policy finds `short-good`, the truly best output (utility 0.80).
- With a small length bias (0.03), it still does.
- At **0.05**, which equals the quality gap, the policy splits 49/51 between short and long.
- Above that (0.10 and 0.20), the policy converges on **`long-good` every time**, and true utility falls to 0.60.

The lesson is the **threshold**. A bias only misleads the policy when it exceeds the real gap between the options you care about. When the true differences are large, a modest bias is harmless; when they are small (and RULER is often used where they are), even a small bias can decide the outcome. Because training is optimization, "slightly biased" is not "slightly wrong".

This is a toy: four fixed outputs, a bias I set, a utility I invented. It shows the mechanism and the threshold shape, not real magnitudes.

### Part C: group size

```
BINARY pass/fail rewards (as in verifiable tasks): probability a group is dead, for per-rollout success p
(a judge giving continuous 0-1 scores rarely ties exactly, so this table is mostly about the cost column)
  G p=0.1   p=0.3   p=0.5     judge input tokens (prefix 800, 600 per rollout)
  2   0.820   0.580   0.500       2000
  4   0.656   0.248   0.125       3200
  8   0.430   0.058   0.008       5600
 16   0.185   0.003   0.000      10400
 32   0.034   0.000   0.000      20000
```

- The first three columns are the **dead-group** chance for *binary* rewards (Chapter 3's formula). It falls fast with group size. For a judge giving continuous scores, exact ties are rare, so this is mostly relevant for verifiable pass/fail tasks.
- The last column is the judge's **input size**, which grows linearly with group size. Cost, latency and, per the docs, judge confusion all grow with it ("Very large groups are not recommended because they can confuse the judge").
- The docs recommend **4 to 8**. That range is a trade: enough comparisons for a stable baseline, small enough for the judge to compare carefully. I did not find a source measuring where the confusion starts. Treat 4-8 as a starting point and check your own judge's consistency (Chapter 18).

### The code

```python
"""Chapter 17 lab: judge biases, offline. The 'judge' is a SYNTHETIC function with bias dials I set. No LLM is involved.

Part A: probes that detect position bias and length bias, tested on a synthetic judge where I know the truth.
Part B: a toy policy trained on a length-biased judge; shows the threshold where the bias pulls it to a worse output.
Part C: group size: dead-group probability and judge input size (arithmetic, plus one assumption flagged in the text).
"""
import numpy as np

# ---------------- Part A: probes ----------------
def synthetic_judge(quality, length, *, pos_bias=0.0, len_bias=0.0, noise=0.05, rng=None):
    """Scores for one group, in the order shown. quality, length: arrays (length in 'z-units').
    pos_bias: bonus for being shown first, declining linearly to 0 for the last. len_bias: bonus per length unit."""
    n = len(quality)
    pos = pos_bias * (1 - np.arange(n) / max(n - 1, 1))
    return quality + len_bias * length + pos + rng.normal(0, noise, n)

def make_groups(n_groups, n, rng):
    return [(rng.normal(0.5, 0.15, n), rng.normal(0, 1, n)) for _ in range(n_groups)]

def pair_acc(q, s):
    ok = tot = 0
    for i in range(len(q)):
        for j in range(i + 1, len(q)):
            tot += 1; ok += (q[i] - q[j]) * (s[i] - s[j]) > 0
    return ok / tot

def position_probe(judge_kwargs, groups, rng, shuffles=20):
    """Show the SAME group in random orders; report mean score by display position, after removing each item's own mean."""
    n = len(groups[0][0])
    dev = np.zeros(n); cnt = 0
    for q, l in groups:
        runs = []
        for _ in range(shuffles):
            perm = rng.permutation(n)
            s = synthetic_judge(q[perm], l[perm], rng=rng, **judge_kwargs)
            runs.append((perm, s))
        item_mean = np.mean([np.array([r[1][list(r[0]).index(i)] for i in range(n)]) for r in runs], axis=0)
        for perm, s in runs:
            dev += s - item_mean[perm]; cnt += 1
    return dev / cnt                                           # one number per display position

def length_probe(judge_kwargs, groups, rng):
    """Within each group: correlation between length and score AFTER removing the effect of true quality (residual)."""
    xs, ys = [], []
    for q, l in groups:
        s = synthetic_judge(q, l, rng=rng, **judge_kwargs)
        # residual of score on quality (within group)
        qc, sc = q - q.mean(), s - s.mean()
        slope = (qc @ sc) / (qc @ qc)
        res = sc - slope * qc
        xs.extend(l - l.mean()); ys.extend(res)
    return float(np.corrcoef(xs, ys)[0, 1])

def part_a():
    rng = np.random.default_rng(0)
    groups = make_groups(400, 6, rng)
    print("pairwise ordering accuracy vs TRUE quality (6 rollouts per group, 400 groups)")
    print(f"{'judge':28s} {'accuracy':>9s}")
    for name, kw in (("unbiased", {}), ("position bias 0.10", {"pos_bias": 0.10}), ("position bias 0.30", {"pos_bias": 0.30}),
                     ("length bias 0.05", {"len_bias": 0.05}), ("length bias 0.15", {"len_bias": 0.15})):
        acc = np.mean([pair_acc(q, synthetic_judge(q, l, rng=rng, **kw)) for q, l in groups])
        print(f"{name:28s} {acc:9.3f}")
    print("\nposition probe: mean score deviation by display position (first ... last)")
    for name, kw in (("unbiased", {}), ("position bias 0.30", {"pos_bias": 0.30})):
        print(f"  {name:22s}", np.round(position_probe(kw, groups[:60], rng), 3).tolist())
    print("\nlength probe: correlation of length with score, quality removed")
    for name, kw in (("unbiased", {}), ("length bias 0.05", {"len_bias": 0.05}), ("length bias 0.15", {"len_bias": 0.15})):
        print(f"  {name:22s} {length_probe(kw, groups, rng):6.2f}")


def debiased_scores(q, l, judge_kwargs, rng, orders=4):
    """Mitigation sketch: judge the same group in several random orders, map scores back to each item, average.
    Costs `orders` judge calls per group."""
    n = len(q); total = np.zeros(n)
    for _ in range(orders):
        perm = rng.permutation(n)
        s = synthetic_judge(q[perm], l[perm], rng=rng, **judge_kwargs)
        back = np.empty(n); back[perm] = s
        total += back
    return total / orders

def part_a2():
    rng = np.random.default_rng(1)
    groups = make_groups(400, 6, rng)
    kw = {"pos_bias": 0.30}
    print("position bias 0.30: pairwise ordering accuracy vs number of orders averaged (judge calls per group)")
    print(f"  {'orders':>7s} {'biased judge':>13s} {'unbiased judge (control)':>26s}")
    for k in (1, 2, 4, 8):
        acc = np.mean([pair_acc(q, debiased_scores(q, l, kw, rng, orders=k)) for q, l in groups])
        ctl = np.mean([pair_acc(q, debiased_scores(q, l, {}, rng, orders=k)) for q, l in groups])
        print(f"  {k:7d} {acc:13.3f} {ctl:26.3f}")
    kw = {"len_bias": 0.15}
    acc = np.mean([pair_acc(q, debiased_scores(q, l, kw, rng, orders=8)) for q, l in groups])
    print(f"length bias 0.15 with 8 orders averaged: {acc:.3f}  (reordering does not remove a length bias)")

# ---------------- Part B: toy training under a length-biased judge ----------------
OUTPUTS = ["short-good", "long-good", "short-meh", "long-meh"]
QUALITY = np.array([0.80, 0.75, 0.50, 0.45])
LENGTH = np.array([0, 1, 0, 1])
TRUE_UTILITY = QUALITY - 0.15 * LENGTH                          # brevity is genuinely worth something to the user

def train(len_bias, seed, steps=300, G=8, lr=0.5, noise=0.03):
    rng = np.random.default_rng(seed)
    logits = np.zeros(4)
    for _ in range(steps):
        p = np.exp(logits - logits.max()); p /= p.sum()
        acts = rng.choice(4, size=G, p=p)
        r = QUALITY[acts] + len_bias * LENGTH[acts] + rng.normal(0, noise, G)     # what the judge says
        adv = (r - r.mean()) / (r.std() + 1e-8)
        grad = np.zeros(4)
        for a, A in zip(acts, adv):
            g = -p.copy(); g[a] += 1; grad += A * g
        logits += lr * grad / G
    p = np.exp(logits - logits.max()); return p / p.sum()

def part_b():
    print("judge score = quality + len_bias x length ;  TRUE utility = quality - 0.15 x length")
    print("true utilities:", {o: round(float(u), 2) for o, u in zip(OUTPUTS, TRUE_UTILITY)})
    print(f"{'len_bias':>8s} " + " ".join(f"{o:>10s}" for o in OUTPUTS) + f" {'true utility':>13s}")
    for b in (0.0, 0.03, 0.05, 0.10, 0.20):
        P = np.mean([train(b, s) for s in range(100)], axis=0)
        print(f"{b:8.2f} " + " ".join(f"{x:10.2f}" for x in P) + f" {P @ TRUE_UTILITY:13.3f}")

# ---------------- Part C: group size ----------------
def part_c():
    print("BINARY pass/fail rewards (as in verifiable tasks): probability a group is dead, for per-rollout success p")
    print("(a judge giving continuous 0-1 scores rarely ties exactly, so this table is mostly about the cost column)")
    print(f"{'G':>3s} " + " ".join(f"p={p:<5}" for p in (0.1, 0.3, 0.5)) + "   judge input tokens (prefix 800, 600 per rollout)")
    for G in (2, 4, 8, 16, 32):
        row = " ".join(f"{p**G + (1 - p)**G:7.3f}" for p in (0.1, 0.3, 0.5))
        print(f"{G:3d} {row}   {800 + G * 600:>8d}")

if __name__ == "__main__":
    print("== A. probes ==");   part_a()
    print("\n== A2. averaging over orders =="); part_a2()
    print("\n== B. toy training, 100 seeds ==");  part_b()
    print("\n== C. group size ==");   part_c()
```

Run with `python ch17_judge_bias_lab.py` (about 10 seconds).

**What I corrected while building it.** My first reading of the order-averaging result looked like a pure bias fix; adding the unbiased control showed that about 45% of the gain was noise averaging. The chapter reports the control.

---

## 4. Cost and latency

Chapter 15 gave the arithmetic: one judge call per group, input about `P + N x S` tokens. Failure modes to plan for:

- **Cost scales with steps x groups x group size.** Monitor `judge/ruler` from step 1.
- **Latency.** If judging runs after all rollouts finish, the step waits for the slowest judge call. With `after_each`, judging overlaps with other rollouts, at the price of bursty rate limits.
- **Long trajectories.** Four to eight long trajectories in one call is a big prompt. I did not find documentation of a context limit for the judge; check your judge's maximum, and shorten what you pass (for example, summarize long tool outputs) if you approach it.
- **Judge failures.** `swallow_exceptions=True` keeps training alive and hides the failure rate. Count it.
- **Judge drift.** A model name can point to a model that changes over time, and a changed judge changes your rewards mid-run. Use a dated model identifier where your provider offers one (the docs' Claude example uses one) and log which judge scored which step. That is my own precaution, not from the docs.

---

## 5. When RULER is the wrong tool

1. **A trustworthy check exists** (Chapter 13). A verifier is cheaper, faster and has no judge bias. The MT-Bench result that a reference answer fixed most reasoning failures points the same way.
2. **Correctness depends on facts the transcript doesn't show.** The judge cannot verify a database value it never saw.
3. **Tiny, important differences.** Where options differ by little (Part B), judge bias can decide the outcome.
4. **Very long trajectories**, where judge cost and context become the bottleneck.
5. **You can't afford to audit.** A judge-based reward needs reading explanations and a held-out metric.

The docs claim RULER-trained models "slightly outperform" hand-crafted ones "in 3 out of 4 tasks". Read the other side of that sentence: in the fourth, it did not. That is the project's own claim, which I could not verify (the announcement was not readable), but it is a sensible prior: a strong default, not a guarantee.

---

## 6. A diagnostic checklist

When a RULER-trained agent isn't improving, or improves in a strange way:

1. **Read explanations** for 10 groups (Chapter 15). Do they cite real differences?
2. **Run the length probe.** Correlate score with length, controlling for quality you trust.
3. **Run the position probe** if you can reorder: do scores slope with position?
4. **Check `train/reward_std_dev`** (Chapter 10) for near-tie groups.
5. **Count dropped groups.**
6. **Compare with your held-out metric** (Chapters 12, 13): is the judge's reward rising while the real metric is flat?
7. **Look at what grew**: output length, number of tool calls, hedging, citations. Whatever grew is probably what the judge pays for.
8. **Swap the judge** on the same saved groups. If rankings change a lot, the reward is judge-dependent.

---

## 7. Common mistakes

1. **Never testing the judge you chose.**
2. **Assuming a stronger judge removes bias.** The paper's best judge was still not position-consistent in a third of cases.
3. **Reading the position fix as free.** It costs k calls, and part of the gain is noise averaging.
4. **Using the policy's own model family as judge** without auditing for self-preference.
5. **Letting length drift unnoticed.**
6. **Treating dated numbers as current.**
7. **Using RULER where a verifier works.**

---

## 8. Exercises

1. **Threshold.** In Part B, change the quality of `long-good` to 0.70. At what `len_bias` does the policy flip to it? Predict, then run.
2. **Shrink the bias.** Add a rubric-like penalty to the toy judge: subtract 0.04 for length. How does the threshold move?
3. **Probe design.** How would you run the length probe on a real RULER setup, where you don't know true quality? What would you use instead?
4. **Order cost.** You average 4 orders over 12 groups per step, 60 steps. How many judge calls is that, against a single order?
5. **Self-preference.** Design an experiment to test whether your policy's family is favored by your judge. What do you hold fixed?
6. **Where does RULER lose?** Name a task from your own work where a verifier would beat a judge, and one where it would not.

---

## 9. Chapter recap

- Judge-based rewards inherit judge failure modes: **position bias**, **verbosity bias**, **self-preference**, **weak reasoning**, noise, confusion at large groups, cost, and hackability.
- The MT-Bench numbers (2023 models) show biases can be large for some judges and small for others, and that reference answers help most on reasoning. They are not today's rates.
- In my synthetic lab, a position or length bias cut ordering accuracy from 0.907 to 0.777 and 0.739; simple probes find both biases.
- Averaging over orders helps position bias, but part of the gain is noise averaging, and it does nothing for length bias.
- A bias misleads a policy when it **exceeds the real gap** between the options; at the threshold the policy splits, above it, it flips to the worse output.
- Group size is a trade between comparisons, judge confusion and cost; the docs say 4-8.
- Use a verifier where one exists; use RULER where none does, with probes, audits and a held-out metric.

---

## Key terms

- **Position bias**: scores depend on listing order.
- **Verbosity / length bias**: longer answers score higher regardless of quality.
- **Self-preference / self-enhancement**: a judge favoring outputs like its own.
- **Probe**: a cheap test designed to reveal one specific bias.
- **Order averaging**: judging a group in several orders and averaging the scores per item.
- **Threshold (bias)**: the point where a bias outweighs the real quality gap and changes what the policy learns.
- **Judge drift**: a judge's behavior changing over time or between versions.

---

## Further reading

- *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*, arXiv 2306.05685, especially Section 3 on biases and mitigations.
- ART's RULER page (troubleshooting and best practices): `https://art.openpipe.ai/fundamentals/ruler`
- Chapters 11 and 13 on audits and verifiable rewards; Chapter 15 for the call.

**Next: Chapter 18: Evaluating RULER.** Comparing against hand-crafted rewards and against a held-out benchmark.
