# Chapter 7: Anatomy of a Rollout

**Part 2: ART Core | Level: Core | Estimated time: 75-90 minutes**

---

## Learning objectives

By the end of this chapter you will be able to:

1. State the contract of a rollout function: what goes in, what must come out.
2. Describe every field of an `art.Trajectory` and what it is used for.
3. Build a multi-turn, tool-using rollout with the right message formats.
4. Put the main score in `reward`, auxiliary signals in `metrics`, and identifiers in `metadata`.
5. Decide when to return a partial trajectory and when to raise an exception.
6. Use `gather_trajectory_groups` correctly, including `max_exceptions`, `after_each` and your own concurrency limit.
7. Test a rollout offline, without a GPU, W&B or a trained model.

Prerequisites: Chapters 1-6.

> **Sources and verification.** The `gather_trajectory_groups` signature and exception behavior come from ART's `gather.py` source. The `Trajectory` fields, additional histories, and automatic metrics come from the ART docs (the "additional histories" and "tracking metrics" pages) and an ART skill file describing rollout practice. I could not read the `trajectories.py` source itself, so field lists are from docs snippets, and **different docs pages show slightly different subsets of fields**. Check your installed version. The example rollout in Section 8 was run offline against a scripted fake model; it was **not** run against a real ART install or a real LLM.

---

## 1. The contract of a rollout function

A rollout function is the one piece of ART code that is entirely about *your* problem. Its contract is short:

```
async def rollout(model: art.Model, scenario: YourScenario) -> art.Trajectory
```

| | |
|---|---|
| **In** | The model handle (for inference) and one scenario (the task) |
| **Does** | Runs your agent from start to finish: model calls, tool calls, environment steps |
| **Out** | An `art.Trajectory` containing the conversation and a `reward` |

Three rules follow from everything so far:

1. **One call, one episode.** A rollout is a single attempt. Group-level repetition (8 or 18 attempts) is done by whoever calls it.
2. **Same scenario, same group.** All rollouts you want compared with each other must be built from the *same* scenario (Chapters 3 and 4).
3. **Always return a reward.** The reward is what GRPO compares. A trajectory without a meaningful score is wasted.

---

## 2. Anatomy of `art.Trajectory`

A trajectory is a record of one run. From the docs, its fields are:

```python
@dataclass
class Trajectory:
    messages_and_choices: list[dict[str, Any]]
    tools: list[Tool] | None = None
    additional_histories: list[LegacyHistory] = field(default_factory=list)
    reward: float | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    # also used in the docs' examples: metadata={...}
```

| Field | What it holds | Who writes it |
|---|---|---|
| **`messages_and_choices`** | The conversation: system, user, assistant and tool messages, in order | You, as the rollout proceeds |
| **`tools`** | The tool definitions the model was given (optional) | You, once, at construction |
| **`reward`** | The main score for this attempt, a float | You, at the end |
| **`metrics`** | Extra numeric (or bool) values about this attempt, such as `correct`, `tool_calls` | You, at the end |
| **`metadata`** | Identifiers and labels, such as `scenario_id`; not numbers to average | You |
| **`additional_histories`** | Extra separate conversations belonging to the same attempt (Section 7) | You, for special agent designs |

Helpers you will use:

- **`trajectory.messages()`** returns the conversation as plain messages, ready to pass to the next model call.
- A trajectory also supports a log of notes. In Chapter 15 you'll see RULER write its explanation into the trajectory's logs, but the details are for that chapter.

### Why the model's outputs are kept as `Choice` objects

`messages_and_choices` mixes two kinds of items:

- **Plain dicts** for everything you write: the system prompt, the user turn, tool results.
- **`Choice` objects** (the things returned in `completion.choices[0]`) for what the **model** generated.

The docs recommend `Choice` objects for assistant turns you want to train on. This keeps the model's own outputs distinguishable from everything else, which matters because only the model's outputs receive a training signal (Chapter 3, Section 10). A practical consequence:

> If you append the assistant's reply as a plain dict that you rebuilt yourself, you may lose the information ART needs to train on it. Append the `choice` you got from the client.

---

## 3. Messages and tool calls

If your agent uses tools, the conversation follows the standard OpenAI chat format, which ART's client mirrors:

1. The **assistant** message may contain `tool_calls`, each with an `id` and a function name plus JSON arguments.
2. For each call, you run the tool and append a message with `role: "tool"`, the matching **`tool_call_id`**, and the result as `content`.
3. You call the model again, with the tool results now in the conversation.
4. This repeats until the model replies without a tool call, or you hit a turn limit.

```python
messages_and_choices = [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "How many km is 26.2 miles?"},
    <Choice: assistant message with tool_calls=[convert(26.2, mile, km)]>,   # model output
    {"role": "tool", "tool_call_id": "c1", "content": "42.1649"},            # your tool's result
    <Choice: assistant message "<answer>42.1649</answer>">,                  # model output
]
```

Two notes:

- **`tool_call_id` must match** the id in the assistant's call. Mismatches confuse the model and break chat templates.
- The ART skill guidance says to **reuse your agent's real tool-execution path and message schema** in the rollout. If the rollout runs different code from production, you'll train an agent that behaves differently in deployment.

---

## 4. Where scores go: reward, metrics, metadata

| Use | Put it in | Example |
|---|---|---|
| The main score GRPO optimizes | `trajectory.reward` | `1.0` for a correct answer |
| Diagnostic signals you want to watch | `trajectory.metrics["name"]` | `correct`, `tool_calls`, `tool_errors`, `answered` |
| Labels to identify or filter | `trajectory.metadata` | `{"scenario_id": "marathon"}` |
| A value for a whole group | `metrics={...}` or `metadata={...}` when you build the `TrajectoryGroup` | `train/group_difficulty` |

How metrics behave, per the docs:

- Numeric (or bool) values you put in `trajectory.metrics` are **averaged on train steps and logged under `train/`**. A metric named `correct` appears as `train/correct`.
- ART automatically logs rewards and more when you call `model.log(...)`: among others `train/reward`, `train/reward_std_dev` and `train/exception_rate`.
- Group-level metrics, passed when constructing the `TrajectoryGroup`, are logged once per group.

### Reward versus metrics: a rule of thumb

- **Reward** is what you *want optimized*. Everything the agent will be pushed toward must be in it.
- **Metrics** are what you want to *observe*. They don't change training, but they tell you *why* the reward moved.
- The ART guidance is blunt: put the main score in the reward, keep auxiliary signals in metrics, and **don't invent weak heuristic rewards**. Every term you add to the reward is something the agent will try to maximize, intended or not (Chapter 12 on reward hacking).

---

## 5. Errors: return a partial trajectory, or raise?

A rollout can fail in two very different ways.

**The agent behaves badly.** It emits no parseable answer, calls a tool with bad arguments, or runs out of turns. This is **normal behavior of a model that is still learning.** Don't raise. Finish the trajectory and give it a low reward. It is training data: the model needs to see that this behavior is bad.

**The infrastructure fails.** The inference call times out, the network drops, your database is down. Nothing about the agent's choices caused this, so scoring it would teach the wrong lesson. Let it raise (after retries) so that `gather_trajectory_groups` counts it as an exception instead of treating it as a low-scoring game.

The ART skill guidance adds a middle case: when a *recoverable* inference or tool error happens after the trajectory has started, you can **return the partial trajectory with those error metrics** rather than failing outright.

| Situation | Do this |
|---|---|
| Model never produces a final answer | Return the trajectory with a low reward (e.g. -0.5) |
| Model calls a tool with bad arguments | Feed the error back as the tool message; count it in a `tool_errors` metric |
| Model call times out | Retry (the 2048 notebook decorates its rollout with `@art.retry` for `requests.ReadTimeout`), then raise if it still fails |
| Environment or database is broken | Raise; do not score it |

### How `gather_trajectory_groups` treats exceptions

From the source: each group runs under `asyncio.gather`, and failures are counted in an `exceptions` metric (this is what feeds `train/exception_rate`). The parameter **`max_exceptions`** controls how many are tolerated:

- Default **`0`**: the first failure is raised.
- An **integer**: up to that many failures are tolerated before an error is raised.
- A **fraction between 0 and 1**: tolerated up to that share of the total number of trajectories.

The ART guidance suggests scaling `max_exceptions` with the batch size (for instance, rollouts per group times the number of groups in the batch) rather than hard-coding a small number, unless you deliberately want a strict run. The 2048 notebook sets it equal to its single group's size of 18.

---

## 6. `gather_trajectory_groups` in detail

From ART's `gather.py`:

```python
gather_trajectory_groups(
    groups,                              # iterable of awaitables, each yielding a TrajectoryGroup
    pbar_desc="gather",                  # progress-bar label
    pbar_total_completion_tokens=False,  # deprecated: has no effect
    max_exceptions=0,                    # failures tolerated (int count or fraction)
    max_metrics=None,                    # how many metrics to show in the progress bar
    after_each=None,                     # optional async hook run on each finished group
)
# returns: list[TrajectoryGroup]
```

What it does:

1. Takes your `groups` (converted to a list up front) and runs **all of them concurrently** with `asyncio.gather`.
2. Updates a progress bar whose postfix shows running averages of `reward` and your metrics.
3. After each group finishes, calls **`after_each`** if you gave one. The hook can return a group, `None` (drop it) or a list of groups.
4. Returns the successful groups; `None` results are dropped and lists are flattened.

### Two things to design around

**1. There is no concurrency limit.** The source sets none. If you launch 8 rollouts for each of 6 scenarios, that's 48 episodes in flight at once, and each might call your tools or an external API many times. If a tool has rate limits, bound it yourself, for instance with an `asyncio.Semaphore` inside the rollout or the tool:

```python
sem = asyncio.Semaphore(3)

async def call_tool_limited(...):
    async with sem:
        return await call_tool(...)
```

In the offline test in Section 8, 20 tasks launched with `Semaphore(3)` peaked at exactly 3 running at once.

**2. Pass groups un-awaited.** Give `gather_trajectory_groups` the `art.TrajectoryGroup(...)` objects (built from coroutines), not their results, so they can run concurrently.

### `after_each`: a preview

`after_each` is where **RULER rescoring** plugs in. The ART guidance shows the pattern `after_each=lambda group: ruler_score_group(group, judge_model=...)`: when a group finishes, the judge scores it before it is sent for training. Chapter 15 covers this properly.

---

## 7. Additional histories (when one conversation isn't enough)

Some agents don't have a single linear conversation:

- A **main agent that calls sub-agents**, each with its own conversation.
- An agent that **compacts** its history by summarizing earlier turns.
- Chat templates that **strip earlier reasoning** (some templates drop `<think>` content from earlier turns).

For these, a trajectory can carry `additional_histories`: extra conversations, each with its own `messages_and_choices` and optional `tools`. Per the docs, the main history is tokenized first, then each additional history is tokenized independently, and the training weight is spread across them. `reward` and `metrics` belong to the whole trajectory, not to a single history.

Two caveats from the docs:

- The docs say ART's inference and SFT paths now preserve prior-turn reasoning by default when the template supports it, so additional histories matter most for **custom templates** and for sub-agent or compaction designs.
- **RULER does not currently support trajectories with additional histories** (using it raises an error; support is planned). Keep this in mind if you plan a RULER-trained multi-agent system (Chapters 14 and 20).

For a basic agent you don't need this. Know it exists for later.

---

## 8. A complete example, tested offline

Here is a small tool-using rollout. The task: answer unit-conversion questions using a `convert` tool, replying with `<answer>NUMBER</answer>`. The reward: **1.0** for a correct answer, **0.0** for a wrong one, **-0.5** if no parseable answer was produced. Metrics: `correct`, `answered`, `tool_calls`, `tool_errors`.

### Testing without ART, a GPU or a model

You don't need a GPU or a trained model to test rollout logic. Create a **fake model** that returns scripted answers, and run your rollout against it. This catches the bugs that cost you the most training time: parsing errors, wrong reward logic, mismatched tool ids, infinite loops. In the script below, a tiny stand-in for `art.Trajectory` and a scripted `FakeModel` let it run in plain Python 3 with no dependencies. With real ART installed, replace the stub line with `import art`.

```python
import asyncio
import json
import re
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

# ---------------------------------------------------------------------------
# Offline stand-in for art.Trajectory (only to test rollout logic without ART)
# ---------------------------------------------------------------------------
@dataclass
class StubTrajectory:
    messages_and_choices: list
    tools: list | None = None
    reward: float | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def messages(self):
        out = []
        for item in self.messages_and_choices:
            out.append(item if isinstance(item, dict) else {
                "role": "assistant",
                "content": item.message.content,
                "tool_calls": item.message.tool_calls,
            })
        return out

art = SimpleNamespace(Trajectory=StubTrajectory)   # with real ART: `import art`

# ---------------------------------------------------------------------------
# Scenario, tool and reward
# ---------------------------------------------------------------------------
@dataclass
class Scenario:
    id: str
    question: str
    expected: float
    tolerance: float = 0.01

TOOLS = [{
    "type": "function",
    "function": {
        "name": "convert",
        "description": "Convert a value between units (mile, km, kg, lb).",
        "parameters": {
            "type": "object",
            "properties": {
                "value": {"type": "number"},
                "from_unit": {"type": "string"},
                "to_unit": {"type": "string"},
            },
            "required": ["value", "from_unit", "to_unit"],
        },
    },
}]

FACTORS = {("mile", "km"): 1.609344, ("km", "mile"): 1 / 1.609344,
           ("kg", "lb"): 2.20462262, ("lb", "kg"): 1 / 2.20462262}

def run_tool(name, args):
    if name != "convert":
        raise ValueError(f"unknown tool {name}")
    factor = FACTORS[(args["from_unit"], args["to_unit"])]
    return round(args["value"] * factor, 4)

SYSTEM = ("Answer unit-conversion questions. Use the convert tool for the arithmetic, "
          "then reply with the final number as <answer>NUMBER</answer>.")

# ---------------------------------------------------------------------------
# The rollout
# ---------------------------------------------------------------------------
async def rollout(model, scenario, max_turns=4):
    client = model.openai_client()
    traj = art.Trajectory(
        messages_and_choices=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": scenario.question},
        ],
        tools=TOOLS,
        metadata={"scenario_id": scenario.id},
    )
    tool_calls = tool_errors = 0
    answered = correct = False

    for _ in range(max_turns):
        completion = await client.chat.completions.create(
            model=model.get_inference_name(),
            messages=traj.messages(),
            tools=TOOLS,
            max_completion_tokens=256,
        )
        choice = completion.choices[0]
        traj.messages_and_choices.append(choice)      # keep the model's own output
        message = choice.message

        if message.tool_calls:                         # the model asked for a tool
            for call in message.tool_calls:
                tool_calls += 1
                try:
                    result = run_tool(call.function.name, json.loads(call.function.arguments))
                except Exception as exc:               # a bad call is data, not a crash
                    tool_errors += 1
                    result = f"error: {exc}"
                traj.messages_and_choices.append(
                    {"role": "tool", "tool_call_id": call.id, "content": str(result)}
                )
            continue

        match = re.search(r"<answer>\s*([-\d.]+)\s*</answer>", message.content or "")
        if match:
            answered = True
            correct = abs(float(match.group(1)) - scenario.expected) <= scenario.tolerance * abs(scenario.expected)
        break

    if not answered:
        traj.reward = -0.5          # never produced a parseable answer
    else:
        traj.reward = 1.0 if correct else 0.0

    traj.metrics["correct"] = float(correct)
    traj.metrics["answered"] = float(answered)
    traj.metrics["tool_calls"] = float(tool_calls)
    traj.metrics["tool_errors"] = float(tool_errors)
    return traj

# ---------------------------------------------------------------------------
# Scripted fake model, to exercise the rollout offline
# ---------------------------------------------------------------------------
def make_choice(content=None, tool_calls=None):
    return SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=tool_calls))

def make_call(call_id, **args):
    return SimpleNamespace(id=call_id, function=SimpleNamespace(
        name="convert", arguments=json.dumps(args)))

class FakeModel:
    def __init__(self, script):
        self.script = list(script)
    def get_inference_name(self):
        return "fake"
    def openai_client(self):
        outer = self
        async def create(**kwargs):
            return SimpleNamespace(choices=[outer.script.pop(0)])
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

async def main():
    s = Scenario("marathon", "How many km is 26.2 miles?", expected=42.1649)

    cases = {
        "good: tool then right answer": [
            make_choice(tool_calls=[make_call("c1", value=26.2, from_unit="mile", to_unit="km")]),
            make_choice(content="<answer>42.1649</answer>")],
        "wrong answer, no tool": [make_choice(content="<answer>40</answer>")],
        "tool error then recovery": [
            make_choice(tool_calls=[make_call("c1", value=26.2, from_unit="miles", to_unit="km")]),
            make_choice(tool_calls=[make_call("c2", value=26.2, from_unit="mile", to_unit="km")]),
            make_choice(content="<answer>42.1649</answer>")],
        "never answers (loops on tools)": [
            make_choice(tool_calls=[make_call(f"c{i}", value=1, from_unit="mile", to_unit="km")])
            for i in range(4)],
        "no parseable answer": [make_choice(content="about forty-two km")],
    }
    for name, script in cases.items():
        t = await rollout(FakeModel(script), s)
        print(f"{name:34s} reward={t.reward:+.1f} metrics={t.metrics} msgs={len(t.messages_and_choices)}")

    # concurrency bound demo: gather has no built-in limit, so bound it yourself
    sem = asyncio.Semaphore(3)
    active = peak = 0
    async def limited():
        nonlocal active, peak
        async with sem:
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.01)
            active -= 1
    await asyncio.gather(*(limited() for _ in range(20)))
    print("peak concurrent with Semaphore(3):", peak)

asyncio.run(main())
```

Output of running this script:

```
good: tool then right answer       reward=+1.0 metrics={'correct': 1.0, 'answered': 1.0, 'tool_calls': 1.0, 'tool_errors': 0.0} msgs=5
wrong answer, no tool              reward=+0.0 metrics={'correct': 0.0, 'answered': 1.0, 'tool_calls': 0.0, 'tool_errors': 0.0} msgs=3
tool error then recovery           reward=+1.0 metrics={'correct': 1.0, 'answered': 1.0, 'tool_calls': 2.0, 'tool_errors': 1.0} msgs=7
never answers (loops on tools)     reward=-0.5 metrics={'correct': 0.0, 'answered': 0.0, 'tool_calls': 4.0, 'tool_errors': 0.0} msgs=10
no parseable answer                reward=-0.5 metrics={'correct': 0.0, 'answered': 0.0, 'tool_calls': 0.0, 'tool_errors': 0.0} msgs=3
peak concurrent with Semaphore(3): 3
```

### Walking through the design

- **The loop is bounded** (`max_turns=4`). The "never answers" case burns all 4 turns on tool calls and ends with -0.5 instead of hanging forever. An unbounded loop is one of the most expensive bugs in agent RL.
- **A bad tool call becomes data.** The "tool error then recovery" case sends `from_unit="miles"`, which isn't a known unit. The error is caught, fed back as the tool message and counted in `tool_errors`; the model retries correctly and still earns 1.0. That recovery behavior is exactly what RL can reinforce.
- **Failure modes are distinguished.** "Wrong answer" scores 0.0 and "no parseable answer" scores -0.5, so the model is pushed to get the *format* right first and the *number* right second.
- **The model's outputs are appended as choices** (`traj.messages_and_choices.append(choice)`), and tool results as plain dicts with a matching `tool_call_id`.
- **Metrics tell the story the reward can't.** If `train/reward` rises while `train/tool_errors` falls, you know the agent is learning to call the tool properly.

> **Limits of this test.** The stub imitates only the *shape* of `art.Trajectory` and the fake model returns scripted outputs. It proves your control flow, parsing and reward arithmetic. It cannot prove that real ART accepts every field exactly as written, or that a real model will behave sensibly. The first run against the real client is still the real test, so try a handful of rollouts and read them (Chapter 10).

---

## 9. What to watch once it's running

You don't have to build dashboards to start. Per the docs, `model.log(...)` automatically logs, among many others:

| Metric | What it tells you |
|---|---|
| `train/reward` | Mean reward of the step; the headline number |
| `train/reward_std_dev` | Spread of rewards; near zero suggests groups with little signal (Chapter 3's dead groups) |
| `train/exception_rate` | Share of rollouts that raised; should stay near zero |
| `data/step_num_trajectories`, `data/step_num_groups_submitted`, `data/step_num_groups_trainable` | How much data each step actually had; the "trainable" count suggests how many groups were usable, so check the docs for its exact definition |
| Your own `train/correct`, `train/tool_errors`, ... | The diagnostics you added through `trajectory.metrics` |

Chapter 10 goes through all of these, including loss, entropy and timing metrics.

---

## 10. Common mistakes

| Mistake | Why it hurts |
|---|---|
| Not appending the model's `choice` (or appending a rebuilt dict) | ART may not be able to train on that turn |
| Forgetting to set `reward` on some code path | A trajectory with no meaningful score is wasted or breaks the step |
| Raising on bad *agent* behavior | Turns learning signal into exceptions; the model never sees what not to do |
| Swallowing infrastructure errors and scoring them | Teaches the model that infrastructure failures are its fault |
| Different scenarios inside one group | The group baseline stops meaning anything |
| No turn limit | A confused agent can loop forever |
| Hand-built messages that differ from production | You train an agent that behaves differently when deployed |
| No concurrency control on tools | Hundreds of simultaneous rollouts overwhelm APIs and cause timeouts |
| Reward terms you didn't mean to optimize | The agent will find and exploit them (Chapter 12) |
| Putting a score in `metadata` | Metadata is for labels; numbers belong in `metrics` |

---

## 11. Exercises

**Exercise 1: Trace a conversation.**
For the "good: tool then right answer" case, list the roles and types in `messages_and_choices` in order, and say which items are model outputs.

<details>
<summary>Answer</summary>
(1) system (dict), (2) user (dict), (3) assistant Choice with a tool call, **model output**, (4) tool result (dict, with the matching `tool_call_id`), (5) assistant Choice with the final answer, **model output**. That is 5 items, matching `msgs=5` in the output.
</details>

**Exercise 2: Predict, then run.**
Change the reward so a correct answer earns `1.0 - 0.1 * max(0, tool_calls - 1)`, i.e. a small penalty for each tool call beyond the first. Before running, predict the new reward for each of the five test cases, then run the script and check.

<details>
<summary>Expected</summary>
Good: 1.0. Wrong answer: 0.0 (only correct answers get the penalty term). Tool error then recovery: 1.0 - 0.1 = 0.9 (two calls). Never answers: -0.5. No parseable answer: -0.5.
</details>

**Exercise 3: Raise or return?**
For each situation, say whether the rollout should return a low-reward trajectory or raise, and why: (a) the model outputs gibberish, (b) your vector database returns a 500 error, (c) the model's tool arguments are missing a required field, (d) the model call hits a network timeout.

<details>
<summary>Answer</summary>
(a) Return, with a low reward: it's agent behavior. (b) Raise: infrastructure failure, not the agent's fault. (c) Return, feeding the error back as a tool message and counting it in a metric: agent behavior. (d) Retry, then raise if it still fails: infrastructure.
</details>

**Exercise 4: Exception budget.**
You gather 6 groups of 8 rollouts. What `max_exceptions` would you choose (as a count and as a fraction) if you're happy to tolerate up to about 10% failures? What happens with the default?

<details>
<summary>Answer</summary>
There are 48 trajectories. 10% is about 5 as a count, or `0.1` as a fraction. With the default of `0`, the first failure is raised and the step stops.
</details>

**Exercise 5: Add a second tool.**
Extend the example with a `lookup_constant` tool (for example, returning the number of meters in a mile). Update `TOOLS`, `run_tool`, and add two new test cases to the fake-model script: one where the model uses it correctly and one where it asks for a constant that doesn't exist.

**Exercise 6: Bound concurrency.**
Modify `run_tool` to `await asyncio.sleep(0.05)` (simulating a slow API), add a global semaphore of 4, launch 20 rollouts with `asyncio.gather`, and print the peak concurrency of tool calls. What happens to total time if you set the semaphore to 1?

**Exercise 7: Your project.**
For the agent task from Chapter 1, Exercise 4: write down your reward tiers (like the -0.5 / 0.0 / 1.0 above), your metrics, your scenario fields, your tools, and your turn limit. Then list which failures would be "return low reward" and which would be "raise".

---

## 12. Chapter recap

- A **rollout function** takes `(model, scenario)` and returns a `Trajectory` with a reward. It represents one episode.
- A **`Trajectory`** holds `messages_and_choices` (your messages as dicts, the model's outputs as `Choice` objects), optional `tools`, a `reward`, `metrics`, `metadata`, and optional `additional_histories`.
- Tool use follows the OpenAI chat format: assistant `tool_calls`, then `role: "tool"` messages with the matching `tool_call_id`.
- Put the **main score in `reward`**, diagnostics in **`metrics`** (logged as `train/...`), labels in **`metadata`**.
- **Bad agent behavior gets a low reward; infrastructure failures raise.** Always bound your loop with a turn limit.
- **`gather_trajectory_groups`** runs groups concurrently with no built-in limit, tolerates failures per `max_exceptions` (count or fraction; default 0), and offers an `after_each` hook where RULER scoring will plug in.
- **Additional histories** support sub-agents and compaction, but RULER doesn't support them yet.
- You can **test rollouts offline** with a scripted fake model before spending any GPU time.

## Key terms

| Term | Meaning |
|---|---|
| Rollout function | `async def rollout(model, scenario) -> Trajectory`; one episode |
| `messages_and_choices` | The conversation list, mixing your dict messages with the model's `Choice` outputs |
| `Choice` | The completion object the client returns; kept so ART can train on the model's output |
| `tool_call_id` | Id linking a tool result message to the assistant's tool call |
| `metrics` | Numeric or bool diagnostics on a trajectory, averaged and logged under `train/` |
| `metadata` | Labels and identifiers attached to a trajectory or group |
| `max_exceptions` | How many rollout failures a gather tolerates before raising |
| `after_each` | Async hook run on each finished group inside `gather_trajectory_groups` |
| Additional histories | Extra conversations attached to one trajectory (sub-agents, compaction) |
| Partial trajectory | A finished-early trajectory returned with error metrics instead of an exception |

## Further reading

- ART client documentation: https://art.openpipe.ai/fundamentals/art-client
- Additional histories: https://art.openpipe.ai/features/additional-histories/
- Tracking metrics: https://art.openpipe.ai/features/tracking-metrics
- ART repository (see `src/art/gather.py`, `src/art/trajectories.py`): https://github.com/OpenPipe/ART

---

**Next:** [Chapter 8: Backends](chapter-08-backends.md) compares `LocalBackend` and `ServerlessBackend` in depth: where each runs, what each costs, how checkpoints are handled, shared versus dedicated GPU mode, and how to choose.
