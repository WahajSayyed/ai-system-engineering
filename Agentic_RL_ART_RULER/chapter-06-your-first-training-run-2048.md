# Chapter 6: Your First Training Run (2048)

**Part 2: ART Core | Level: Core | Estimated time: 90 minutes reading, plus the training run (the docs list about 2 hours)**

---

## Learning objectives

By the end of this chapter you will be able to:

1. Run the 2048 notebook end to end on the serverless backend.
2. Explain what each cell of the notebook does, in the order it appears.
3. Identify the scenario, rollout, reward, trajectory group and training loop in real ART code.
4. Read the notebook's reward design and say why it is shaped the way it is.
5. Watch a run in W&B and judge whether the agent is improving.

Prerequisites: Chapters 1-5, with your Path A or Path B setup from Chapter 5 working and a W&B API key ready.

> **How this chapter was built, and what is verbatim.** The notebook lives at `github.com/OpenPipe/art-notebooks` (`examples/2048/2048.ipynb`). I could read two cells in full and quote them exactly: the **model and backend cell** (Section 4) and the **training loop cell** (Section 6). For the rest (install cell, game environment, rollout, evaluation) I only had a structured summary of what each cell does. Those sections give you the **structure and logic**, with short pseudocode or illustrations that I wrote myself and have marked as such. Open your own copy of the notebook alongside this chapter and compare. Notebooks are revised often, so details such as the model name may differ from what you see here.

---

## 0. What you're about to do

The agent plays **2048**, a sliding-tile game on a 4x4 board. Each turn the agent sees the board as text and must reply with one move. The game is multi-turn: one full game is one trajectory.

```
          one rollout = one full game = one trajectory
 ┌─────────────────────────────────────────────────────────────────┐
 │  system prompt ──► board ──► model move ──► apply move ──► board │
 │                      ▲                                    │      │
 │                      └────────────── repeat ──────────────┘      │
 │                                                                  │
 │  game ends (win / no moves / invalid move) ──► reward            │
 └─────────────────────────────────────────────────────────────────┘

 per training step:  18 rollouts  ──►  1 group  ──►  GRPO update
```

2048 is a good first environment because the reward is cheap and objective (it comes straight from the board), games are short, and you can see progress quickly. It requires no judge model, so there is no RULER here yet (that starts in Part 4).

---

## 1. Installing packages

The first code cell installs the packages the notebook needs. In the copy I read, it uses `uv pip install` for:

- `openpipe-art`, **pinned to a specific Git commit**, so the notebook keeps working even as the library changes
- `wandb`
- `python-dotenv`

Why pinning matters: ART moves quickly (Chapter 5). A notebook pinned to a known-good commit is a reproducible lesson. If you later copy the notebook into your own project, you'll want to pin a released version of `openpipe-art` yourself.

---

## 2. Environment variables

The next cell is where you paste your **W&B API key**. The cell sets `WANDB_API_KEY` and raises a `ValueError` if it is still empty, so a missing key fails immediately instead of halfway through training.

Why W&B appears here, recalling Chapter 5: the key powers the serverless backend, metric logging, Weave traces of every model call, and checkpoint storage.

> Never share a notebook with your key filled in. In Colab, prefer the secrets panel or paste the key just for the session.

---

## 3. The game environment

This is the largest cell. It defines the 2048 game and the helpers around it. Following the cell's structure:

| Piece | What it does |
|---|---|
| `WINNING_VALUE = 64` | The target tile. **Lowered from 2048 to 64**, per the notebook's own explanation, to speed up training |
| `TwentyFortyEightGame` | A typed dict holding an `id` and the `board` |
| `generate_game` | Creates a 4x4 board with two random starting tiles (90% chance of a 2, 10% chance of a 4) |
| `render_board` | Turns the board into text for the model |
| `condense_sequence`, `condense_board` | Slide and merge tiles in the four directions |
| `apply_agent_move` | Parses the model's `<move>` XML, rejects invalid input with a `ValueError`, applies the move and spawns a new tile |
| `max_cell_value`, `check_game_finished`, `total_board_value` | Read the state: biggest tile, is the game over, sum of tiles |
| `render_board_image`, `render_end_screen` | Draw pictures of the board, used later for the evaluation video |

### Why lower the target to 64?

This is a design decision worth understanding, and it connects directly to Chapter 3. GRPO learns from **differences between rollouts in a group**. If winning needs a 2048 tile, a small model would essentially never win, and the rewards would show little variation early on. Lowering the target to 64 makes success reachable, so a group contains a mix of better and worse games, and the learning signal exists from the start. **Choosing a task that is neither impossible nor trivial is part of environment design.**

### How sliding and merging works (illustration)

The notebook's `condense_sequence` slides tiles to one side and merges equal neighbors once. Here is my own small version, so you can see the mechanic. It is an illustration, not the notebook's code:

```python
def condense_sequence(row):
    tiles = [x for x in row if x]            # drop the empty cells
    out, i = [], 0
    while i < len(tiles):
        if i + 1 < len(tiles) and tiles[i] == tiles[i + 1]:
            out.append(tiles[i] * 2)         # merge a pair
            i += 2
        else:
            out.append(tiles[i])
            i += 1
    return out + [0] * (len(row) - len(out)) # pad with empties

for row in ([2, 2, 4, 0], [2, 0, 2, 2], [4, 4, 4, 4], [2, 4, 8, 16], [0, 0, 0, 2]):
    print(row, "->", condense_sequence(row))
```

Output:

```
[2, 2, 4, 0] -> [4, 4, 0, 0]
[2, 0, 2, 2] -> [4, 2, 0, 0]
[4, 4, 4, 4] -> [8, 8, 0, 0]
[2, 4, 8, 16] -> [2, 4, 8, 16]
[0, 0, 0, 2] -> [2, 0, 0, 0]
```

Notice `[2, 0, 2, 2] -> [4, 2, 0, 0]`: the first two 2s merge, but the third is not chained into the new 4 in the same move. Applying this to each row (or column) in the chosen direction is the heart of a move.

### The important part for ART

The environment is **ordinary Python**. ART doesn't know or care what a 2048 board is. All it needs from your environment is: something to show the model, a way to apply the model's action, and a way to tell how it went.

---

## 4. Creating the model and backend

This is the cell I could read exactly:

```python
from dotenv import load_dotenv

import art
from art.serverless.backend import ServerlessBackend

load_dotenv()

random.seed(42)

# Declare the model
model = art.TrainableModel(
    name="agent-qwen38-001",
    run_name="agent-qwen38-001",
    project="2048",
    base_model="Qwen/Qwen3.8-27B",
)

# Initialize the server
# Training and inference will run on Weights & Biases servers
backend = ServerlessBackend()

# Register the model with the Serverless Backend (sets up logging, inference, and training)
await model.register(backend)
```

> The model string above is what I read in the notebook. The repository README lists a different Qwen 27B version for its serverless notebooks, which shows that notebooks are updated independently of the docs. Use whatever your copy says.

Line by line, using Chapter 4's vocabulary:

- `load_dotenv()` loads variables from a `.env` file if you have one (such as `WANDB_API_KEY`).
- `random.seed(42)` makes the random parts of the environment reproducible across runs of the notebook.
- `art.TrainableModel(...)` creates the client-side handle:
  - `name` identifies the model; `project="2048"` groups all runs for this task; `base_model` is the model the LoRA is trained on top of.
  - `run_name` is an additional label for the run (the notebook describes it in a markdown cell; it names the run in your tracking).
- `ServerlessBackend()` takes no key argument here, so it reads `WANDB_API_KEY` from the environment. Training and inference both run on W&B's autoscaling GPUs.
- `await model.register(backend)` connects the model to the backend and sets up logging, inference and training. (The `await` at the top level works because notebooks run an event loop; in a plain script you'd wrap this in an `async def` and use `asyncio.run`.)

---

## 5. The rollout

A **rollout** is one episode: one complete game, producing one trajectory. The notebook explains that a reward is computed from the board when the game ends, and that many rollouts run in parallel during each training step.

### The structure

Here is what the rollout function does, step by step. This pseudocode is **my reconstruction of its structure**, not the notebook's source; open the notebook to read the real code.

```python
@weave.op                                   # record this call in Weave for tracing
@art.retry(exceptions=(requests.ReadTimeout,))   # retry if the model call times out
async def rollout(model, scenario: Scenario2048) -> art.Trajectory:
    game = generate_game()
    trajectory = art.Trajectory(messages_and_choices=[
        {"role": "system", "content": "...answer with a move as XML <move>..."},
    ], reward=0)

    while True:
        # show the current board
        trajectory.messages_and_choices.append(
            {"role": "user", "content": render_board(game)}
        )

        # ask the model for a move (capped at 128 completion tokens)
        completion = await client.chat.completions.create(
            model=model.get_inference_name(),
            messages=trajectory.messages(),
            max_completion_tokens=128,
        )
        choice = completion.choices[0]
        trajectory.messages_and_choices.append(choice)

        # apply it
        try:
            apply_agent_move(game, choice.message.content)
        except ValueError:                  # not a valid move
            trajectory.reward = -1
            break

        if check_game_finished(game):
            ...                             # compute the reward (next section)
            break

    return trajectory
```

Things to notice, all of which connect to earlier chapters:

- **`Scenario2048` has a single field, `step`.** For a game with a random start, the "scenario" carries almost no information. It mainly tells the rollout which training step it belongs to. Exercise 3 asks you to check how it is used.
- **Multi-turn.** Every turn appends the board as a *user* message, the model's reply as an *assistant choice*, and the loop continues. The whole game, many turns long, is **one trajectory with one reward**. This is exactly the sparse-reward, credit-assignment setting from Chapter 2.
- **`@art.retry`** retries on `requests.ReadTimeout`, so a flaky network call doesn't spoil a whole rollout.
- **`@weave.op`** logs the call to Weave (the notebook strips log-probabilities from what it records), which is how you can later read individual games in W&B.
- **`max_completion_tokens=128`** keeps replies short: the model only has to output a move.
- **The prompt asks the model to answer with an XML object whose only property is `move`.** A strict format makes parsing trivial and makes format errors measurable.

### Metrics

When the game ends, the rollout records three metrics: `max_value` (biggest tile), `board_value` (sum of tiles) and `move_number`. These show up in W&B, next to the reward, and are what you'll use to see *how* the agent is improving, not just that the reward moved.

---

## 6. The reward

The notebook's reward has three tiers, as I read from its description:

| Outcome | Reward |
|---|---|
| **Invalid move** | `-1`, and the game stops |
| **Game ends below the target tile (64)** | A score between 0 and about 1 from the **log-scaled max tile**, plus **0.2 × a log-scaled board-value term** |
| **Reaches the target tile (64)** | `2` |

I am summarizing the structure here. The exact scaling constants are in the notebook.

### Why shaped like this?

Three design choices, each worth stealing for your own agents:

1. **Win beats any partial progress.** The partial score stays well below 2, so the agent is always better off winning.
2. **Invalid moves are worst of all.** A malformed or illegal move gets -1, lower than any legitimate game. That teaches the format and the rules early.
3. **Partial credit, not just win/lose.** Without it, early training would see mostly "failed" games and little contrast between them. Chapter 3's "dead group" problem again.

### Why a log scale?

Each doubling of a tile is roughly the same amount of progress, and each is harder than the last. A log scale gives equal credit per doubling. As an illustration (my own, scaling by the 64 target, not necessarily the notebook's exact formula):

| Max tile | log₂(tile) / log₂(64) |
|---|---|
| 2 | 0.167 |
| 4 | 0.333 |
| 8 | 0.500 |
| 16 | 0.667 |
| 32 | 0.833 |
| 64 | 1.000 |

A linear scale would let a 32 count sixteen times more than a 2, which would drown out the early, easier gains.

### The secondary board-value term

The `0.2 × board value` term rewards games that build up more total tile value even if the biggest tile is the same. It breaks ties between games that look equal on max tile alone, which gives GRPO more to compare. The small weight (0.2) keeps it from overpowering the main goal.

---

## 7. The training loop

The second cell I could read exactly. This is the loop from Chapter 4, with real numbers:

```python
for i in range(await model.get_step(), 20):
    train_groups = await art.gather_trajectory_groups(
        (
            art.TrajectoryGroup(rollout(model, Scenario2048(step=i)) for _ in range(18))
            for _ in range(1)
        ),
        pbar_desc="gather",
        max_exceptions=18,
    )
    train_result = await backend.train(
        model,
        train_groups,
        learning_rate=1e-5,
    )

    await model.log(
        train_groups,
        metrics=train_result.metrics,
        step=train_result.step,
        split="train",
    )

    await model.delete_checkpoints("train/reward")
```

### Reading it

| Part | Meaning |
|---|---|
| `range(await model.get_step(), 20)` | Train for **20 steps**, resuming from the model's current step if you restart |
| `for _ in range(1)` | **One** group per step (the outer generator yields a single `TrajectoryGroup`) |
| `for _ in range(18)` | **18 rollouts** in that group |
| `Scenario2048(step=i)` | The scenario passed to every rollout in this step |
| `max_exceptions=18` | How many rollout exceptions `gather` tolerates; set equal to the group size here so a few failed games don't crash the step. See the docs for the exact semantics |
| `backend.train(..., learning_rate=1e-5)` | The GRPO update on the backend, using the 18 trajectories |
| `model.log(...)` | Sends the trajectories and metrics to W&B under the `train` split |
| `model.delete_checkpoints("train/reward")` | Prunes older checkpoints; the argument names the metric used to decide which to keep (check the docs for the exact behavior) |

### Chapter 3 meets real numbers

- **Group size G = 18.** The baseline noise from Chapter 3 is roughly `√(p(1−p)/G)` for pass/fail rewards. Here rewards are graded, which helps, but 18 is still a modest group.
- **One group per step.** Each step learns from a single group of 18 games. The notebook keeps training small and fast to be a tutorial.
- **Inference is blocked during training.** The notebook says so, matching the shared-mode behavior from Chapter 4: all 18 games finish first, then training runs, then the new LoRA goes into vLLM and the next step starts.
- **Checkpoints are pruned** to keep storage in check, since each step produces a new LoRA.

---

## 8. Using the trained model

After training, the notebook shows that the model is **deployed on W&B Inference**, so it can be called through an OpenAI-compatible client from outside ART. It then runs an **evaluation**:

- Gets the latest step and the deployed inference name.
- Starts a **separate W&B eval run**.
- Plays **one full game** through the inference endpoint, appending each board and the model's move to the conversation.
- Prints the board every 10 moves, then reports the result (won or lost), the final board, and the max and total values.
- Builds an end screen, encodes the frames into an **MP4**, and logs the video, a table of moves and the metrics `eval/moves`, `eval/max_value`, `eval/board_value` and `eval/won`.

This cell is a model for how you'd test any trained agent: the same environment, a **fresh game**, a deployed checkpoint, and logged results you can compare across steps. Chapter 25 develops this into a proper evaluation practice.

---

## 9. Watching the run in W&B

Open your W&B workspace while the notebook runs.

**What to expect.** The quickstart says to look for visible progress within the **first 20-30 steps**. The notebook version I read loops over 20 steps, so the two sources are slightly out of sync (docs and notebooks are revised separately). Don't be alarmed if your copy runs a different number of steps; just compare what you see to the curves below.

**What to look at:**

| Signal | What improvement looks like |
|---|---|
| **Reward** (`train/reward`) | Trending up over steps, though noisy |
| **`max_value`** | The biggest tile creeping up; more games reach 32 or 64 |
| **`board_value`** | Total tile value rising |
| **`move_number`** | Games lasting longer, as the agent survives more turns |
| **Share of invalid moves** (rewards of -1) | Falling quickly; format and rules are learned early |

**How to read noise.** 2048 has random tile spawns, so games vary even for the same policy. Judge the **trend over several steps**, not any single point. Chapter 10 covers metrics and debugging stalled runs properly.

**Read some games.** In Weave, open a few trajectories from an early step and a late step. Do early games show invalid output or aimless moves? Do later ones show consistent legal play and building toward larger tiles? Reading real rollouts is the best habit in agent RL.

---

## 10. Exercises

**Exercise 1: Run it.**
Run the notebook on Path A (or Path B). Record in your setup log: the date, ART version or commit, model name, the step count, the first and last reward values you see, and the wall-clock time.

**Exercise 2: Predict, then check.**
Before the run, write down what you expect for (a) the reward at step 0 and (b) the final step, and (c) whether invalid moves will be common at the start. After the run, compare.

**Exercise 3: A question for the source.**
Open the notebook and answer: (a) Where is `Scenario2048.step` used? (b) Does the game's random start depend on it, or is every game in a group different? (c) If every game in a group starts from a different random board, how does that affect the group's baseline compared with Chapter 3's "same task" assumption?

<details>
<summary>Guidance</summary>
If the games in a group have different starting boards, some of the reward variation comes from board luck, not from the agent's choices, so the group average is a noisier baseline. If they share a starting board (for example by seeding on the step), the comparison is cleaner. The point is to read the code and know which situation you're in. I did not verify this detail in the notebook.
</details>

**Exercise 4: Reward design.**
Suppose the reward were only `1` for reaching 64 and `0` otherwise. Using Chapter 3's dead-group analysis, explain why early training might stall. Then suppose the invalid-move penalty were `0` instead of `-1`. What behavior might the agent drift toward?

<details>
<summary>Answer</summary>
With win/lose only, if the model rarely reaches 64 early on, most groups have all-zero rewards: no signal. With no invalid-move penalty, an invalid move (reward 0 and the game stops) could score the same as a bad but legal game, so the agent gets less pressure to learn the output format and rules.
</details>

**Exercise 5: Change one thing.**
Make a copy of the notebook and change exactly one setting: (a) `WINNING_VALUE` from 64 to 128, or (b) the group size from 18 to 6, or (c) the learning rate. Predict the effect using Chapters 2-3, run it, and write down what happened. Change only one thing per run so you know what caused the difference.

**Exercise 6: Make your own `condense_sequence` handle more.**
Extend the illustration in Section 3 to a full `condense_board(board, direction)` that handles left, right, up and down on a 4x4 grid, and test it on a few hand-made boards. This is the part of the environment you would have to write for your own game.

---

## 11. Chapter recap

- The notebook trains an LLM to play **2048** (target tile lowered to **64**) through a multi-turn rollout where each game is one trajectory.
- The **environment is plain Python**; ART only needs something to show the model, a way to apply its action, and a reward.
- The **reward has three tiers**: -1 for an invalid move, a log-scaled partial score (max tile plus a small board-value term) for games that end short of the target, and 2 for reaching it. Partial credit and a lowered target keep the groups informative.
- The **training loop** runs 20 steps, each with **one group of 18 rollouts**, then `backend.train` with a learning rate of 1e-5, then logging and checkpoint pruning.
- The `TrainableModel` plus `ServerlessBackend` setup is four lines. W&B provides training, tracing, metrics and checkpoint storage.
- After training, the model is **deployed on W&B Inference** and evaluated on a fresh game, with the results logged as metrics and a video.
- Read **trends** across steps, and read **actual games**, instead of trusting a single number.

## Key terms

| Term | Meaning |
|---|---|
| Multi-turn rollout | One episode with many model calls, still producing one trajectory and one reward |
| `Scenario2048` | The notebook's scenario class, carrying the training step |
| `@weave.op` | Decorator that records a call in W&B Weave for tracing |
| `@art.retry` | Decorator that retries a rollout on specified exceptions, such as timeouts |
| `max_exceptions` | Limit on rollout exceptions tolerated while gathering a group |
| Reward shaping | Designing partial credit and penalties so learning has signal |
| Log scaling | Giving equal credit per doubling instead of per unit |
| W&B Inference | Hosted endpoint where trained checkpoints can be called |

## Further reading

- Quick start (2048): https://art.openpipe.ai/getting-started/quick-start
- The 2048 notebook: https://github.com/OpenPipe/art-notebooks (examples/2048)
- ART repository: https://github.com/OpenPipe/ART

---

**Next:** [Chapter 7: Anatomy of a Rollout](chapter-07-anatomy-of-a-rollout.md) zooms into the objects you just used: `art.Trajectory`, `messages_and_choices`, `TrainableModel`, `gather_trajectory_groups`, and how to build your own rollout function from scratch.
