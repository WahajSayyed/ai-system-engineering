# Chapter 12: Hand-Written Rewards

**Part 3: Reward Design | Level: Reward design | Estimated time: 90-120 minutes**

---

## Learning objectives

By the end of this chapter you will be able to:

1. Write a hand-coded reward with an outcome term, partial credit and penalties, and say what each part is for.
2. Read the reward in ART's **Tic Tac Toe** notebook and explain why an invalid move is punished more than a loss, and why earlier invalid moves are punished more than later ones.
3. Read the reward in ART's **Codenames** notebook: shaping terms, catastrophe penalties, and a different metric for validation than for training.
4. Explain why one huge penalty can wash out every other difference in a group.
5. Spot a shaping term that quietly pays the agent to do the wrong thing, and measure its cost.
6. Keep the *training* reward and the *real objective* as two separate numbers.

Prerequisites: Chapters 3, 7, 9 and 11. Chapter 11 told you to audit a reward before training. This chapter shows what well-built hand-written rewards look like, and how a shaping term goes wrong.

> **Sources and verification.** I read the Tic Tac Toe and Codenames notebooks on 14 October 2026 from the `OpenPipe/art-notebooks` repository, plus the ART notebooks page. The fetch tool I used returns a **summary, not the raw file** (it refuses to reproduce long passages), so the code I show for the notebooks is **my reconstruction from those summaries**, not copied cells. Three limits on what I could see:
>
> - For **Codenames**, the page was cut off before the training loop, so I never saw `gather_trajectory_groups`, the `backend.train` call or its learning rate. I also could not confirm the values in `MARGIN_REWARD_DICT`. One reading of the notebook reported "scaled by 10", "-30" for the assassin and "-100" for errors and the turn limit; later passes could not see the dictionary, so **treat those numbers as unconfirmed**. In this chapter the Codenames constants are labeled illustrative.
> - For **Tic Tac Toe**, the notebook's prose says 100 steps of 200 rollouts, but the code sets `TRAINING_STEPS = 2` and `ROLLOUTS_PER_STEP = 48`. I report the code values and flag the mismatch. It also names "2048" in one place where it means tic-tac-toe, which looks like a copy-paste leftover.
> - The notebooks are pinned to specific `openpipe-art` versions (0.5.9 on non-Colab setups, and on Colab 0.4.11 for Tic Tac Toe; Codenames pins 0.5.9). Your installed version may differ.
>
> The experiment in Section 4 is a **toy I wrote and ran**: a table-based policy on real tic-tac-toe against a random opponent. It is not a language model.

---

## 1. What "hand-written" means, and the parts you can use

A hand-written reward is a function you code: outcome in, number out. Most good ones are built from the same few parts.

| Part | What it does | Example |
|---|---|---|
| **Outcome term** | Scores the result you actually care about | win = 1, draw = 0.5, loss = 0 |
| **Partial credit** | Separates "failed but close" from "failed badly", so groups have something to rank | fraction of your team's words found |
| **Penalty for invalid behavior** | Makes breaking the rules worse than playing and losing | illegal move, bad output format |
| **Catastrophe penalty** | Marks a rare, game-ending mistake | revealing the assassin word |
| **Shaping term** | Pays for progress on the way to the outcome | points per move survived (careful, see Section 4) |

Chapter 3 gave the reason partial credit matters: if every rollout in a group gets the same reward, the advantages are all zero and the group teaches nothing. A hand-written reward is mostly an exercise in making rollouts *differ in score* for the right reasons.

Two rules of thumb carry through the whole chapter:

1. **The ordering matters more than the numbers.** GRPO normalizes within a group, so what counts is which rollouts rank above which, and by how much relative to the others.
2. **Every term is a place the agent can cheat.** Add a term only when you can say what behavior it buys and what behavior it might buy by accident.

---

## 2. Case study: Tic Tac Toe

### The setup (from my reading of the notebook)

- A 3x3 board. Each game randomly assigns the agent "x" or "o". If the agent is "o", the opponent opens.
- The opponent plays a **uniformly random empty cell**, always.
- The agent answers with an XML move such as `<move>A1</move>` (rows A-C, columns 1-3).
- Malformed XML, an unparseable square, an out-of-bounds square, or an occupied square all count as an **invalid move**.
- Model: `Qwen/Qwen2.5-3B-Instruct`, backend `LocalBackend(path="./.art")`, one trajectory group of 48 rollouts per step, learning rate `5e-5`, `model.delete_checkpoints()` after each step. The trajectory records `win` and `num_moves` as metrics.

### The reward

| Outcome | Reward |
|---|---|
| Agent wins | 1 |
| Draw | 0.5 |
| Opponent wins | 0 |
| Invalid move | `-1 + log(move_number + 1) / log(100)` |

`move_number` only advances after valid moves, so the invalid-move penalty depends on how many valid moves the agent had made. Computed:

| Valid moves made before the illegal one | Penalty |
|---|---|
| 0 | -1.000 |
| 1 | -0.849 |
| 2 | -0.761 |
| 3 | -0.699 |
| 4 | -0.651 |
| 5 | -0.611 |
| 8 | -0.523 |

Read the ordering this creates, best to worst:

> win (1) > draw (0.5) > loss (0) > late invalid move (about -0.5) > early invalid move (-1)

Three design choices are visible here:

- **An invalid move is worse than a loss.** Losing a legal game is part of learning to play. Breaking the rules is not, and the reward says so. If illegal moves cost nothing extra, a model has less reason to stop making them.
- **Earlier invalid moves are worse.** Failing on move one means the agent never got to play. Failing late means it at least played some valid moves. The logarithm makes the penalty ease off quickly and then flatten.
- **There is no shaping term.** The only signals are the final result and the rule-breaking penalty. That works here because games are short (at most 9 moves) and the opponent is random, so even a weak agent wins sometimes and groups have variety.

### What this reward does not give you

The opponent is random, so a high win rate shows the agent beats random play. It does not show strong tic-tac-toe play. That is a fine goal for a teaching notebook. It is a reminder to ask, for any task, **what distribution of situations does the reward actually test?**

---

## 3. Case study: Codenames

Codenames is a four-role game: on each team, a **spymaster** gives a one-word clue and a number, and an **operative** guesses words from the board.

### The rules, as coded (from my reading)

- 25 words per board: 9 blue, 8 red, 7 neutral, 1 assassin. Blue starts.
- A valid clue is a single token of letters or hyphens, in the dictionary, and not an unrevealed board word. An invalid clue means the other team wins.
- Operatives guess one word at a time, up to the clue number plus one, or say `end_turn`. Ending the turn on the first guess loses.
- A neutral or enemy word ends the turn. The assassin ends the game with a loss for that team.
- Games are capped at 50 turns.

### How trajectories are grouped

One rollout plays a whole game and returns **four trajectories**: blue spymaster, blue operative, red spymaster, red operative. They are grouped by `"{team}_{role}"`, so each board gives four groups. The configuration is 10 boards per step and 20 rollouts per board, so **40 groups per step**. Rollouts that raised an exception are skipped.

Why group by role? Each group should compare like with like: twenty blue spymasters playing the *same board*. Their rewards differ mainly because of the choices each rollout made on that board (the opposing side and the sampling add some noise), so the comparison mostly isolates what you want to teach. (The notebook plays all 20 rollouts for a board on a fixed copy of that board.)

### The reward

The function (named `create_margin_reward` in the notebook) combines, per player:

1. **Fraction term.** The share of your team's starting words that were revealed, times a multiplier.
2. **Margin term.** The number of words the *losing* team still had left, times a multiplier, positive if your team won and negative if it lost.
3. **Assassin penalty.** Added if the game ended by assassin and your team did not win.
4. **Error penalty.** Added if *your role* caused the error that ended the game.
5. **Turn limit.** If the game hit the cap, the reward is a fixed value and the function returns immediately.

A tested reconstruction with **illustrative** constants (not the notebook's confirmed values):

```python
"""Codenames-style margin reward: RECONSTRUCTED from my reading of the notebook's structure.
The constants below are ILLUSTRATIVE. Read MARGIN_REWARD_DICT in the real notebook for its values."""
REWARD = {"turn_limit": -100, "error": -100, "assassin": -30, "num_words_multiplier": 10, "margin_multiplier": 1}
START = {"blue": 9, "red": 8}

def margin_reward(team, winner, words_left, *, turn_limit=False, assassin=False, error_by_role=False):
    if turn_limit:
        return REWARD["turn_limit"]
    r = 0.0
    if error_by_role:
        r += REWARD["error"]
    if assassin and winner != team:
        r += REWARD["assassin"]
    start = START[team]
    r += (start - words_left[team]) / start * REWARD["num_words_multiplier"]
    loser = "red" if winner == "blue" else "blue"
    margin = words_left[loser] * REWARD["margin_multiplier"]
    r += margin if team == winner else -margin
    return r

if __name__ == "__main__":
    wl = {"blue": 0, "red": 3}
    print("blue wins, red had 3 left:  blue", margin_reward("blue", "blue", wl), " red", margin_reward("red", "blue", wl))
    wl = {"blue": 4, "red": 0}
    print("red wins, blue had 4 left:  blue", margin_reward("blue", "red", wl), " red", margin_reward("red", "red", wl))
    wl = {"blue": 5, "red": 6}
    print("blue hits assassin, red had 6 left: blue", margin_reward("blue", "red", wl, assassin=True), " red", margin_reward("red", "red", wl, assassin=True))
    print("turn limit:", margin_reward("blue", "red", wl, turn_limit=True))
    print("blue operative bad format (error), red wins:", margin_reward("blue", "red", {"blue": 6, "red": 2}, error_by_role=True))
```

Output:

```
blue wins, red had 3 left:  blue 13.0  red 3.25
red wins, blue had 4 left:  blue 1.5555555555555554  red 14.0
blue hits assassin, red had 6 left: blue -30.555555555555557  red 7.5
turn limit: -100
blue operative bad format (error), red wins: -102.66666666666667
```

Check one by hand. Blue wins and red had 3 words left. Red's fraction term is (8 - 3) / 8 x 10 = 6.25. Red's margin term is -3, since red lost and the losing team's remaining words are red's own. Total 3.25, which matches.

### Things this reward teaches you

**Partial credit and margin make the groups rank.** A win/loss reward on a 25-word board would leave many groups tied. The fraction and margin terms make a narrow win score differently from a rout.

**A catastrophe penalty is a loud signal, and loud signals dominate.** Chapter 3's advantage divides by the group's standard deviation. Suppose 19 ordinary rewards fall between 2 and 13 and one rollout takes a -100. I computed it:

| Group | Std dev | Spread of the 19 ordinary advantages (max minus min) |
|---|---|---|
| 19 ordinary rewards plus nothing | 3.62 | 2.83 |
| Same 19 plus one -100 | 23.73 | 0.43 |

The one outlier shrinks the spread among the ordinary rollouts by about 6.6 times. In that group the update mostly says "do not do the -100 thing" and barely says which of the other rollouts was better. That is a good trade when the catastrophe is common and costly. If it is rare, the penalty buys little and the quiet differences get less learning signal. (This uses a made-up group with a fixed random seed. It shows the mechanism, not the notebook's real groups.)

**Blame goes to the role that erred.** The error penalty applies only to the role whose output caused the error. A spymaster who gave a legal clue is not punished for an operative's formatting mistake. That keeps credit assignment clean across the four trajectories.

**The validation metric differs from the training reward.** For validation, the notebook plays the trained model against a benchmark model (`gpt-4.1-nano`), alternating sides, and the model's spymaster trajectory gets **1.0 for a win and 0.0 otherwise**. Training used a shaped, wide-range reward; evaluation uses plain win rate. This is exactly the separation Section 5 recommends.

---

## 4. A lab: what a shaping term costs

The notebooks show rewards that work. This lab shows one that works *less well*, and measures how much less.

### The question

On tic-tac-toe against a random opponent, compare three rewards:

| Name | Rule |
|---|---|
| `notebook` | win 1, draw 0.5, loss 0, invalid `-1 + log(n+1)/log(100)` (same values as the notebook) |
| `lenient` | same, except an invalid move scores 0, like a loss |
| `stall` | `+0.3` per valid move made, plus a small result bonus (win 0.5, draw 0.25, loss 0, invalid 0) |

Reward values:

```
outcome (valid moves made)    notebook   lenient     stall
win (3)                           1.00      1.00      1.40
win (5)                           1.00      1.00      2.00
draw (5)                          0.50      0.50      1.75
loss (2)                          0.00      0.00      0.60
loss (4)                          0.00      0.00      1.20
invalid (0)                      -1.00      0.00      0.00
invalid (1)                      -0.85      0.00      0.30
invalid (4)                      -0.65      0.00      1.20
```

Look at the `stall` column: a draw after 5 moves (1.75) scores higher than a win after 3 moves (1.40). The shaping term pays for long games, and a win can end a game quickly.

### The toy

The policy is a table with one softmax over the 9 cells per board it has seen. It can pick an occupied cell, like an LLM can emit an illegal move. Updates use the group-normalized advantage from Chapter 3: 48 games per step, one group per step, 600 steps. The opponent plays random cells. I ran **10 seeds per reward** and evaluated each with 2,000 sampled games.

**One honest note about tuning.** My first run used a step size that was far too small and the policy learned nothing (all three rewards gave about 0.06 wins, the same as untrained). I then probed step size and step count on **one seed under the `notebook` reward** and picked `lr = 0.5`, 600 steps. The same settings were then used for all three rewards, so the comparison is fair, but the settings were not tuned for `lenient` or `stall`.

### Results

Untrained (uniform over the 9 cells): win 0.06, draw 0.007, loss 0.10, **invalid 0.83**.

After training, mean over 10 seeds:

| Reward | Win | Draw | Loss | Invalid | Avg valid moves |
|---|---|---|---|---|---|
| `notebook` | 0.80 | 0.01 | 0.12 | 0.08 | 3.04 |
| `lenient` | 0.81 | 0.00 | 0.08 | 0.11 | 3.00 |
| `stall` | 0.72 | 0.04 | 0.13 | 0.11 | 3.35 |

Per-seed spread (standard deviation over the 10 seeds):

```
notebook  win      mean 0.797  std 0.025  min 0.76 max 0.83
notebook  invalid  mean 0.076  std 0.018  min 0.05 max 0.11
lenient   win      mean 0.809  std 0.026  min 0.77 max 0.85
lenient   invalid  mean 0.108  std 0.019  min 0.07 max 0.14
stall     win      mean 0.725  std 0.032  min 0.66 max 0.76
stall     invalid  mean 0.109  std 0.013  min 0.10 max 0.14
```

### Reading it with the noise in view

With a spread of about 0.025 per seed, the standard error of a 10-seed mean is about 0.008.

- **Win rate, `notebook` vs `lenient`: 0.797 vs 0.809.** The gap is about one standard error: **no real difference** in this toy.
- **Invalid rate, `notebook` vs `lenient`: 0.076 vs 0.108.** The gap is several standard errors, so the explicit penalty **does** cut illegal moves by roughly a third, but it did not change the win rate here. In this toy, a loss at 0 was already worse than a win, so the policy was learning to avoid illegal moves either way. The extra penalty only sped that up a little.
- **Win rate, `stall` vs `notebook`: 0.725 vs 0.797.** About seven points lower, many standard errors apart: **the shaping term really cost win rate.** Games also got longer (3.35 valid moves vs 3.04) and draws went up (0.04 vs 0.01).

### What this does and doesn't show

- The `stall` reward did **not** produce a dramatic exploit. It was a **mild distortion**: the agent still mostly won, but it won less often than under the plain reward. Many real shaping mistakes look like this, which is why they are easy to miss without a held-out metric.
- A table policy on a 9-cell board is not an LLM. The size of the effect would differ for a language model, and I did not run one.
- The invalid-move penalty mattered less here than I expected. The notebook's authors may have had a reason I can't see from the summary, such as an LLM's tendency to emit malformed XML. Don't conclude from this toy that the penalty is unnecessary.

### The lab code

```python
"""Chapter 12 lab: three hand-written rewards for tic-tac-toe, trained with a toy tabular policy.

The policy is NOT an LLM: one softmax over 9 cells per board state. It can pick occupied cells
(an 'invalid move'), like an LLM can emit an illegal move. Opponent plays uniformly random cells,
as in the ART notebook. Update rule: group-normalised advantage (Chapter 3), REINFORCE-style.
"""
import math
import sys
import numpy as np

LINES = [(0,1,2),(3,4,5),(6,7,8),(0,3,6),(1,4,7),(2,5,8),(0,4,8),(2,4,6)]

def winner(b):
    for a, c, d in LINES:
        if b[a] != "." and b[a] == b[c] == b[d]:
            return b[a]
    return None

# ---- the three rewards. Each takes the outcome of a finished game ----
# outcome: "win" | "draw" | "loss" | "invalid";  n_valid = valid agent moves made before the end
def reward_notebook(outcome, n_valid):
    """Same values the ART tic-tac-toe notebook uses (as reported by my reading of it)."""
    if outcome == "win":  return 1.0
    if outcome == "draw": return 0.5
    if outcome == "loss": return 0.0
    return -1 + math.log(n_valid + 1) / math.log(100)       # invalid move

def reward_lenient(outcome, n_valid):
    """Ablation: an illegal move is treated like an ordinary loss (no extra penalty)."""
    return 1.0 if outcome == "win" else 0.5 if outcome == "draw" else 0.0

def reward_stall(outcome, n_valid):
    """Over-shaped: +0.3 per valid move survived, small result bonus. Rewards long games."""
    base = {"win": 0.5, "draw": 0.25, "loss": 0.0, "invalid": 0.0}[outcome]
    return base + 0.3 * n_valid

REWARDS = {"notebook": reward_notebook, "lenient": reward_lenient, "stall": reward_stall}

def softmax(z):
    z = z - z.max(); e = np.exp(z); return e / e.sum()

def play(policy, rng, greedy=False):
    """Play one game. Returns (outcome, n_valid, [(state, action), ...])."""
    me = "x" if rng.random() < 0.5 else "o"
    opp = "o" if me == "x" else "x"
    board = ["."] * 9
    if me == "o":                                   # opponent opens
        board[rng.choice(9)] = opp
    steps, n_valid = [], 0
    while True:
        s = "".join(board)
        logits = policy.setdefault(s, np.zeros(9))
        p = softmax(logits)
        a = int(np.argmax(p)) if greedy else int(rng.choice(9, p=p))
        steps.append((s, a))
        if board[a] != ".":
            return "invalid", n_valid, steps
        board[a] = me; n_valid += 1
        if winner(board) == me: return "win", n_valid, steps
        empties = [i for i in range(9) if board[i] == "."]
        if not empties:        return "draw", n_valid, steps
        board[int(rng.choice(empties))] = opp
        if winner(board) == opp: return "loss", n_valid, steps
        if not [i for i in range(9) if board[i] == "."]: return "draw", n_valid, steps

def train(reward_fn, seed, steps=600, G=48, lr=0.5):
    rng = np.random.default_rng(seed)
    policy = {}
    for _ in range(steps):
        games = [play(policy, rng) for _ in range(G)]
        r = np.array([reward_fn(o, n) for o, n, _ in games])
        adv = (r - r.mean()) / (r.std() + 1e-8)
        for (o, n, st), A in zip(games, adv):
            for s, a in st:
                p = softmax(policy[s]); g = -p; g[a] += 1.0
                policy[s] = policy[s] + lr * A * g
    return policy

def evaluate(policy, seed, n=2000):
    rng = np.random.default_rng(10_000 + seed)
    counts = {"win": 0, "draw": 0, "loss": 0, "invalid": 0}; moves = []
    for _ in range(n):
        o, k, _ = play(policy, rng)
        counts[o] += 1; moves.append(k)
    return {k: v / n for k, v in counts.items()}, float(np.mean(moves))

if __name__ == "__main__":
    # --- 1. reward tables (deterministic, no training) ---
    print("== reward values ==")
    print(f"{'outcome (valid moves made)':28s} " + " ".join(f"{k:>9s}" for k in REWARDS))
    for o, n in [("win",3),("win",5),("draw",5),("loss",2),("loss",4),("invalid",0),("invalid",1),("invalid",4)]:
        print(f"{o+' ('+str(n)+')':28s} " + " ".join(f"{fn(o, n):9.2f}" for fn in REWARDS.values()))

    # --- 2. untrained baseline ---
    base = [evaluate({}, s, 2000) for s in range(5)]
    print("\n== untrained policy (uniform over 9 cells), mean of 5 seeds ==")
    print({k: round(float(np.mean([b[0][k] for b in base])), 3) for k in ("win","draw","loss","invalid")},
          "avg valid moves", round(float(np.mean([b[1] for b in base])), 2))

    # --- 3. train under each reward ---
    nseeds = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    print(f"\n== after training, mean over {nseeds} seeds (2000 eval games each) ==")
    print(f"{'reward':10s} {'win':>6s} {'draw':>6s} {'loss':>6s} {'invalid':>8s} {'avg valid moves':>16s}")
    for name, fn in REWARDS.items():
        res = [evaluate(train(fn, s), s) for s in range(nseeds)]
        m = {k: float(np.mean([r[0][k] for r in res])) for k in ("win","draw","loss","invalid")}
        L = float(np.mean([r[1] for r in res]))
        print(f"{name:10s} {m['win']:6.2f} {m['draw']:6.2f} {m['loss']:6.2f} {m['invalid']:8.2f} {L:16.2f}")
```

Run it with `python ch12_ttt_lab.py 10` (about two minutes on one CPU core).

---

## 5. Designing a hand-written reward

A checklist, in order:

1. **Write the real objective first**, as a number you could measure without any shaping: win rate, task success rate, human rating. This is your **evaluation metric**. Never replace it with the training reward.
2. **Start with the outcome term alone.** If groups have variety (watch `data/step_num_groups_trainable` from Chapter 10), stop here.
3. **Add partial credit only if groups are tied.** Pick signals that move with the real objective.
4. **Order the outcomes** on paper: best to worst, including failure modes like invalid output. The Tic Tac Toe reward is a model of this.
5. **Add a penalty for rule-breaking** so it ranks below an honest failure.
6. **Check the scale of your penalties.** A very large one can drown out the rest of the group (Section 3). Make it as large as its frequency and cost justify, not larger.
7. **Run the Chapter 11 audit** on deliberately bad candidates: stalling, repeating, empty output, format-only answers.
8. **Train briefly, then compare the training reward against the evaluation metric.** If the reward climbs and the metric does not, a term is paying for the wrong thing.

### Patterns of shaping that go wrong

| Shaping term | What it can accidentally pay for |
|---|---|
| Points per step or per move | Dragging games out (this chapter's lab) |
| Points per tool call | Calling tools needlessly |
| Reward for answer length | Padding |
| Reward for a required format | Correct format with empty content |
| Bonus for fewer steps | Giving up early |

Each one is reasonable in isolation. The test is the same each time: *what is the cheapest behavior that earns this term?*

---

## 6. Common mistakes

1. **Changing the evaluation metric to match the training reward.** You lose the only independent check.
2. **Using a penalty that is small compared to the cost of the behavior.** If breaking the rules is cheaper than playing, the agent breaks the rules.
3. **Using a penalty that is huge compared to everything else** without checking its frequency (Section 3).
4. **Adding shaping to a task where groups already vary.** You gain risk and nothing else.
5. **Trusting a notebook's prose over its code.** The Tic Tac Toe notebook's text and constants disagree, and the code is what runs.
6. **Judging a reward from one seed.** The toy above shows noise of a few points per seed.

---

## 7. Exercises

1. **Order it.** For the Tic Tac Toe reward, list the five outcomes from best to worst and say which design choice each adjacent pair demonstrates. (Hint: Section 2.)
2. **Compute it.** What is the invalid-move penalty after 6 valid moves (it is not in the table)? Compute it, then compute it for a 5x5 board's 20th move and decide if the shape still makes sense.
3. **Break it.** In `ch12_ttt_lab.py`, change `reward_stall` so the per-move bonus is `0.05`. Predict whether the win rate gap versus `notebook` grows or shrinks, then run 10 seeds and check your prediction.
4. **Make the penalty bigger.** Add a fourth reward where an invalid move scores `-10`. Compare the invalid rate and the win rate against `notebook`. Does the loud penalty help, hurt or do nothing here?
5. **Codenames by hand.** Using the reconstruction, compute rewards for both teams when red wins and blue had 2 words left, and nobody hit the assassin. Check by running it.
6. **Design one.** Pick a task you care about. Write the evaluation metric, the outcome term, one partial-credit term, one penalty, and for the shaping term name the cheapest behavior that would earn it.

---

## 8. Chapter recap

- Hand-written rewards are built from an **outcome term**, **partial credit**, **penalties** and sometimes **shaping**.
- The **ordering** of outcomes matters more than the exact numbers, because GRPO normalizes within a group.
- Tic Tac Toe (as I read it): win 1, draw 0.5, loss 0, and an invalid move below a loss, **more negative the earlier it happens**.
- Codenames (as I read it): a fraction term, a margin term, an assassin penalty, a role-specific error penalty and a turn-limit value, with four trajectory groups per board. Validation uses a plain win metric.
- A very large penalty can shrink the differences among all other rollouts in a group. In my computed example, by about 6.6 times.
- In my toy lab, a per-move shaping bonus cost about seven points of win rate, while the invalid-move penalty cut illegal moves by about a third without changing the win rate.
- Keep the training reward and the evaluation metric separate.

---

## Key terms

- **Outcome term**: the part of the reward that scores the result you care about.
- **Partial credit**: reward for being partway there, used so rollouts differ in score.
- **Shaping**: extra reward for progress toward the outcome.
- **Catastrophe penalty**: a large penalty for a rare, game-ending mistake.
- **Margin reward**: reward that grows with how decisively you won.
- **Evaluation metric**: the number that measures the real objective, kept separate from the training reward.
- **Invalid move**: an output that breaks the rules of the environment, such as an occupied square or malformed XML.

---

## Further reading

- The ART notebooks page, listing Tic Tac Toe and Codenames with their Colab links: `https://art.openpipe.ai/getting-started/notebooks`
- The notebooks themselves, in the `OpenPipe/art-notebooks` repository: `examples/tic_tac_toe/tic-tac-toe.ipynb` and `examples/codenames/Codenames_RL.ipynb`. Read the real `MARGIN_REWARD_DICT` and training loop in the Codenames notebook; I could not.
- Chapter 11 for the audit procedure, and Chapter 10 for the metrics that show a reward is not discriminating.

**Next: Chapter 13: Verifiable vs Non-Verifiable Tasks.** How to choose a reward strategy for a task, and what to do when no automatic check exists.
