# Chapter 20: Tool-Using Agents: MCP•RL and LangGraph

**Part 5: Real-world agents | Level: Intermediate | Estimated time: 2-3 hours**

---

## Learning objectives

By the end of this chapter you will be able to:

1. Explain what changes in a rollout when the agent calls tools: tool schemas, tool results, errors, and the `tools` field on a trajectory.
2. Describe the MCP•RL workflow in ART: discover tools, generate scenarios, roll out, score with RULER, train.
3. Describe how ART's LangGraph integration records an agent built with a framework, and why a rollout that bypasses it records nothing.
4. Recognize the design choices that decide whether a tool agent can learn: tool descriptions, error messages, argument validation, limits and side effects.
5. Choose metrics that expose tool-use failures: invalid calls, wrong tools, turns, unfinished runs.
6. Spot soundness problems in a checker (a checker that accepts "1" inside "31C").

Prerequisites: Chapters 7 (rollouts), 15 (`ruler_score_group`) and 19 (ART•E).

> **Sources and verification.** On 15 October 2026 I read ART's **LangGraph integration** docs page and its **MCP•RL** docs page, plus a **third-party summary** of MCP•RL (MarkTechPost), all through a fetch tool that returns summaries, so I quote only short fragments. I did **not** read the **MCP•RL notebook** or the **ART•E LangGraph notebook**: my requests for them needed a permission approval that went unanswered, so I did not retry or work around it. Everything I say about those notebooks comes from the one-line descriptions on ART's notebooks page ("Qwen2.5 3B masters the NWS MCP server", "Qwen2.5 7B learns to search emails using LangGraph"). The docs' code snippets are incomplete by their own construction (undefined names, differing model names between snippets), so I do not claim any of that code runs as shown. I **ran nothing against ART, MCP or LangGraph.** The lab is an **offline miniature I wrote**: a tiny tool server, scripted policies and a recorder, to make the mechanics concrete.

---

## 1. What changes when the agent has tools

In Chapter 6's 2048 and Chapter 12's games, the agent's actions were moves. In a tool agent the action is **a call to a function**, with arguments the model must get right, and the environment's reply is **a tool result that may be an error**. Four consequences:

1. **The trajectory carries more.** Chapter 7's `art.Trajectory` has a `tools` field next to `messages_and_choices`: the tool definitions the model was shown, in the OpenAI format. The training data must show the model *the same tools* it saw during rollout.
2. **Format failures are a new failure class.** Missing arguments, wrong types and unknown tool names are things the agent can learn to avoid, and your reward and metrics should notice them.
3. **Errors are information.** A good error message ("missing required argument 'state'") lets the agent recover; a vague one does not. Part of the environment you design is its error text.
4. **The environment has side effects.** Training runs thousands of rollouts. Tools that write, spend or send are dangerous at that scale (Section 6).

---

## 2. MCP in one paragraph

The **Model Context Protocol (MCP)** is a standard for connecting AI assistants to tools and data. An MCP server exposes tools, each with a name, a description and an input schema. A client asks the server what tools exist (`list_tools()`) and calls them by name with arguments. For RL, the useful property is that **the tool list is machine-readable**: you can read schemas and generate practice tasks from them.

---

## 3. MCP•RL: train an agent on any MCP server

ART's docs describe MCP•RL as an application of ART "that trains language models to use MCP servers". The workflow on the docs page:

1. **Tool discovery:** `mcp_client.list_tools()`.
2. **Synthetic scenario generation:** `art.mcp.generate_scenarios(tools=..., resources=..., num_scenarios=..., show_preview=..., generator_model=..., generator_api_key=..., generator_base_url=...)` creates tasks "without human-written examples". The page says they cover single-tool use, multi-step workflows, edge cases and error handling, and tool combinations.
3. **Rollouts:** groups of trajectories via `gather_trajectory_groups`; the example uses **4 rollouts per scenario**.
4. **Reward scoring with RULER:** `art.rewards.ruler_score_group(group, judge_model=..., debug=..., swallow_exceptions=...)`. Per the page, the judging considers whether the task was accomplished, tool-use quality, efficiency and error handling.
5. **Training:** `backend.train(model, scored_groups, learning_rate=1e-5)` and `model.log(scored_groups, metrics=result.metrics, step=result.step, split="train")`.

Requirements named on the page: access to an MCP server, an **OpenRouter API key**, and ART installed. Models named: trainable `OpenPipe/Qwen3-14B-Instruct`; the scenario generator and judge appear as different models in different snippets (`openai/gpt-4.1-mini` or `gpt-4o-mini` for generation; `openai/o4-mini` or `gpt-4o-mini` for judging). Configuration values: 24 scenarios in one snippet and 100 in the full example. Use cases it lists: database, file-management, API-integration and development-tools agents.

### What the docs do and don't give you

- **No results.** The page reports no benchmark numbers. The third-party summary cites one: MCP•RL "matched or outperformed specialist agent baselines in 2/3 public benchmarks", without naming the benchmarks, metrics or margins, so I can't verify or interpret it.
- **Troubleshooting guidance.** Low RULER scores: check that the server responds correctly and that scenarios fit your use. Tool-selection errors: add scenarios that require careful tool choice. Parameter issues: add scenarios that demonstrate correct parameters.
- **Held-out scenarios.** The docs recommend them for validation but do not say how to build them (Chapter 18 applies: keep them separate and never tune on them).

### How the earlier chapters apply

| Step | Earlier chapter |
|---|---|
| Scenario generation | Chapter 19: synthetic data works if filtered, with a clean test split |
| RULER reward | Chapters 14-18: group size 4-8, a clear system prompt, probes and an audit |
| No labels | Chapter 13: a judge is the tool when there is no check; but a *verifiable* check on tool-call validity is cheap, so add it (Section 6) |
| Metrics | Chapter 10: reward std, drop rate, cost |

The unknown to keep in mind: **scenarios are generated by an LLM from the tool list, and then judged by an LLM.** Both ends are model-made. The structural risks are those of Chapters 11 and 17: the judge can reward what looks like success, and the scenario generator can produce tasks that are too easy, repetitive or unrealistic. Lab Part B shows one of these in miniature.

---

## 4. LangGraph: train an agent built with a framework

Many real agents are built with a framework, not a hand-written loop. ART's **LangGraph integration** lets you train one. From the docs page:

- **Install:** `uv pip install -U openpipe-art[backend,langgraph]>=0.4.9`. The `langgraph` extra holds the integration dependencies; `backend` the training components. (In Chapter 5 I left it unverified whether those extras can be combined; this docs page shows them combined.)
- **`init_chat_model(model_name, temperature=...)`** from `art.langgraph`: a "drop-in replacement for LangGraph's LLM initialization". The example calls it as `init_chat_model(model.get_inference_name(), temperature=1.0)`, so the agent's LLM calls go to the model being trained.
- **`wrap_rollout(model, rollout)`**: wraps a rollout function so agent interactions are captured for training; it is called as `wrap_rollout(model, rollout)(model, scenario)`. The page says it captures all agent interactions but does not show how.
- **Tools:** plain Python functions with LangChain's `@tool` decorator; the docstrings are what the LLM reads.
- **Agent:** `create_react_agent(chat_model, tools)` from `langgraph.prebuilt`, run with `await react_agent.ainvoke({"messages": [...]}, config=config)`, where `config` sets a `thread_id` and a `recursion_limit` (10 in the example).
- **Trajectory:** a subclass of `art.Trajectory` (the example adds a `final_answer` field); `reward`, `messages_and_choices` and `metadata` as usual; scores go in `traj.metrics`.
- **Training loop (condensed):** gather groups of wrapped rollouts, score with RULER, then `backend.train(model, judged_groups, learning_rate=1e-5)`.

**Limitations the page implies** (it has no limitations section): its snippets are incomplete (`os`, `ruler_score_group` and `acompletion` are used but not imported); the example search and read functions are mocks you must replace; scoring depends on external judge models; Weave tracing is optional and needs `WANDB_API_KEY`. And one that matters most:

> **Empty trajectories result if the rollout doesn't call the LLM through `init_chat_model()`.**

Why that is so, and what it looks like, is the next section's lab.

### Doc/earlier-chapter note

This page's example shows `backend.train(model, judged_groups, ...)`, matching Chapters 6-9. (Chapter 15's RULER docs snippet showed `model.train(groups)`; the docs are not consistent with themselves. Use whichever your installed version provides.)

---

## 5. Lab: a miniature tool agent, offline

A tool server with two tools, scripted policies standing in for models, scenario generation from the tool list, and a recorder. Everything is synthetic.

**The server.** `get_alerts(state)` (a two-letter code), `get_forecast(city)`; each tool has an input schema, and the server validates calls and returns error text.

### Part A: tool discovery and schema validation

```
tools discovered: ['get_alerts', 'get_forecast']
  get_alerts({"state": "CA"}) -> 2 alerts
  get_alerts({}) -> error: missing required argument 'state'
  get_alerts({"state": "ZZ"}) -> error: unknown state 'ZZ'
  get_forecast({"city": "Miami"}) -> 29C and humid
  get_forecast({"city": 5}) -> error: argument 'city' must be a string
  get_weather({"city": "Miami"}) -> error: unknown tool 'get_weather'
```

Each failure returns a distinct message: a missing argument, a wrong type, an unknown tool, and a *valid* call about something that doesn't exist (unknown state). The last kind is not a format error: it is a legitimate answer ("that state doesn't exist") the agent must report.

### Part B: scenarios from the tool list

```
asked for 24 scenarios, got 14 distinct ones (the tool and data surface limits diversity)
by kind: {'single_alerts': 3, 'error_city': 2, 'error_state': 3, 'multi': 3, 'single_forecast': 3}
  [single_alerts] How many weather alerts are active in TX?  (expect 0)
  [error_city] What is the weather in Gotham?  (expect unknown)
  [error_city] What is the weather in Atlantis?  (expect unknown)
  [error_state] How many weather alerts are active in XX?  (expect unknown)
with only get_alerts exposed, kinds: ['error_state', 'single_alerts']
```

I asked for 24 scenarios and got **14 distinct ones**. With two tools and three states or cities, there are only so many different tasks, and the generator de-duplicates. A real LLM generator has a bigger space but the same lesson: **diversity is bounded by the tool and data surface**, and repeated scenarios inflate your apparent dataset without adding learning signal. Expose fewer tools (the last line) and the scenario kinds shrink too.

### Part C: recording model calls

```
routed through the recorder : 5 entries, tools attached: 2
bypassing the recorder      : 0 entries (the agent still ran: finished=True, answer='0 alerts')
recorded roles: ['system', 'user', 'assistant', 'tool', 'assistant']
```

The recorder wraps a model call and appends each message and choice to the active trajectory. When the agent's model call goes **through** the recorder, the trajectory has 5 entries and the 2 tool definitions. When it **bypasses** the recorder, the agent runs perfectly well (it finishes and answers) but the trajectory has **0 entries**. That is the mechanism behind the docs' warning: the agent works, so nothing looks broken, but there is nothing to train on. My recorder is a stand-in; ART's actual mechanism is not shown on the docs page, so treat this as an illustration of the failure, not of ART's internals.

Check for it in a real run: after a rollout, assert that `messages_and_choices` is non-empty and that the number of assistant entries matches the number of model calls you expect.

### Part D: scripted policies

Four scripted behaviors on all 14 scenarios, with a lenient checker (every expected token appears in the answer) and a strict one (whole-word match):

```
14 scenarios
policy        success  strict  invalid-call rate  avg turns  finished
disciplined      1.00    1.00               0.00       2.21      1.00
sloppy args      1.00    1.00               0.26       3.00      1.00
wrong tool       0.14    0.07               0.00       2.00      1.00
stubborn         0.00    0.00               1.00      10.00      0.00

success by scenario kind, disciplined policy:
  single_alerts    n= 3 success 1.00
  single_forecast  n= 3 success 1.00
  multi            n= 3 success 1.00
  error_state      n= 3 success 1.00
  error_city       n= 2 success 1.00
```

Reading it:

- **`disciplined`** succeeds everywhere in about 2.2 turns with no invalid calls.
- **`sloppy args`** also succeeds on every scenario, but its **invalid-call rate is 0.26** and it uses more turns (3.0): it omits an argument, reads the error and recovers. Success-only would rank it equal to `disciplined`. **The invalid-call metric is what tells them apart**, and it is cheap to compute (a verifiable check, Chapter 13).
- **`wrong tool`** looks like it succeeds 14% of the time under the lenient checker. Under the strict one it is **7%**. The extra 7 points are a false positive: for the Florida question, the expected answer is `1`, and the wrong tool's output "31C and sunny" contains the character `1`. **That is Chapter 13's soundness failure, found in my own checker.** I had expected about 7% from the start and had to investigate to see why it was 14%.
- **`stubborn`** repeats the same invalid call until the turn limit: success 0, invalid-call rate 1.0, never finishes. A reward that ignores format would see it as a plain failure; a metric on invalid calls and unfinished runs names the problem.

### The code

```python
"""Chapter 20 lab: a miniature MCP-style tool server, schema-driven scenario generation, and trajectory recording, offline.

Everything is synthetic and scripted. No model, no ART, no MCP library, no network. The shapes mirror what I read in ART's docs
(MCP*RL: list tools -> generate scenarios -> roll out -> score -> train; LangGraph: capture every model call into the trajectory).
Names are mine.
"""
import contextvars
import json
import random

# ---------------- Part A: a tiny tool server with schemas ----------------
DB_ALERTS = {"CA": 2, "TX": 0, "FL": 1}
DB_CITIES = {"San Francisco": ("CA", "18C and foggy"), "Austin": ("TX", "31C and sunny"), "Miami": ("FL", "29C and humid")}

TOOLS = [
    {"name": "get_alerts", "description": "Number of active weather alerts for a two-letter US state code.",
     "input_schema": {"type": "object", "properties": {"state": {"type": "string", "pattern": "^[A-Z]{2}$"}}, "required": ["state"]}},
    {"name": "get_forecast", "description": "Current forecast for a city.",
     "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}},
]

class ToolServer:
    def list_tools(self):
        return TOOLS

    def validate(self, name, args):
        spec = next((t for t in TOOLS if t["name"] == name), None)
        if spec is None:
            return f"error: unknown tool '{name}'"
        sch = spec["input_schema"]
        for r in sch["required"]:
            if r not in args:
                return f"error: missing required argument '{r}'"
        for k, v in args.items():
            if k not in sch["properties"]:
                return f"error: unexpected argument '{k}'"
            if not isinstance(v, str):
                return f"error: argument '{k}' must be a string"
        return None

    def call_tool(self, name, args):
        err = self.validate(name, args)
        if err:
            return err
        if name == "get_alerts":
            s = args["state"]
            return f"{DB_ALERTS[s]} alerts" if s in DB_ALERTS else f"error: unknown state '{s}'"
        c = args["city"]
        return DB_CITIES[c][1] if c in DB_CITIES else f"error: unknown city '{c}'"


# ---------------- Part B: scenario generation from the tool list ----------------
def generate_scenarios(tools, n, seed=0):
    """Template stand-in for an LLM scenario generator. Categories: single-tool, multi-step, error handling.
    Scenarios are de-duplicated by task text, so you can get FEWER than n: the tool and data surface bounds diversity."""
    rng = random.Random(seed)
    names = {t["name"] for t in tools}
    pool = []
    if "get_alerts" in names:
        for st in DB_ALERTS:
            pool.append({"kind": "single_alerts", "task": f"How many weather alerts are active in {st}?", "expect": f"{DB_ALERTS[st]}", "state": st})
        for st in ("ZZ", "QQ", "XX"):
            pool.append({"kind": "error_state", "task": f"How many weather alerts are active in {st}?", "expect": "unknown", "state": st})
    if "get_forecast" in names:
        for c in DB_CITIES:
            pool.append({"kind": "single_forecast", "task": f"What is the weather in {c}?", "expect": DB_CITIES[c][1].split()[0], "city": c})
        for c in ("Atlantis", "Gotham"):
            pool.append({"kind": "error_city", "task": f"What is the weather in {c}?", "expect": "unknown", "city": c})
    if names >= {"get_alerts", "get_forecast"}:
        for c in DB_CITIES:
            st = DB_CITIES[c][0]
            pool.append({"kind": "multi", "task": f"For {c}: give the weather and the number of active alerts in its state.",
                         "expect": f"{DB_CITIES[c][1].split()[0]}|{DB_ALERTS[st]}", "city": c, "state": st})
    rng.shuffle(pool)
    return [dict(p, id=i) for i, p in enumerate(pool[:n])]


# ---------------- Part C: recording model calls (the LangGraph-style adapter idea) ----------------
CURRENT = contextvars.ContextVar("current_trajectory", default=None)

class Trajectory:
    def __init__(self, tools):
        self.messages_and_choices = []
        self.tools = tools
        self.metrics = {}

def recorded_model(policy):
    """Wrap a scripted 'model'. Every call made THROUGH this wrapper is appended to the active trajectory.
    A model call that bypasses the wrapper leaves no trace, which is why an un-routed LLM call gives an empty trajectory."""
    def call(messages, scenario):
        choice = policy(messages, scenario)
        t = CURRENT.get()
        if t is not None:
            if not t.messages_and_choices:
                t.messages_and_choices.extend(messages)          # initial prompt
            t.messages_and_choices.append({"role": "assistant", **choice})
        return choice
    return call

def agent_loop(model_call, server, scenario, record=True, limit=10):
    traj = Trajectory(server.list_tools())
    token = CURRENT.set(traj if record else None)
    try:
        messages = [{"role": "system", "content": "Use the tools to answer."}, {"role": "user", "content": scenario["task"]}]
        invalid = turns = 0
        for _ in range(limit):
            turns += 1
            choice = model_call(messages, scenario)
            messages.append({"role": "assistant", **choice})
            if "tool_call" not in choice:
                traj.metrics.update(answer=choice["content"], turns=turns, invalid_calls=invalid, finished=True)
                return traj
            tc = choice["tool_call"]
            result = server.call_tool(tc["name"], tc["arguments"])
            if result.startswith("error: missing") or result.startswith("error: unexpected") or result.startswith("error: unknown tool") or "must be a string" in result:
                invalid += 1
            msg = {"role": "tool", "name": tc["name"], "content": result}
            messages.append(msg)
            if record and traj.messages_and_choices:
                traj.messages_and_choices.append(msg)
        traj.metrics.update(answer=None, turns=turns, invalid_calls=invalid, finished=False)
        return traj
    finally:
        CURRENT.reset(token)


# ---------------- scripted policies ----------------
FORMAT_ERRORS = ("error: missing", "error: unexpected", "error: unknown tool", "error: argument")

def _useful_results(messages):
    """Tool results that are real answers (including 'unknown state'), not argument-format errors."""
    return [m["content"] for m in messages if m["role"] == "tool" and not m["content"].startswith(FORMAT_ERRORS)]

def pol_disciplined(messages, sc):
    res = _useful_results(messages)
    k = sc["kind"]
    if k in ("single_alerts", "error_state"):
        if not res:
            return {"content": "", "tool_call": {"name": "get_alerts", "arguments": {"state": sc["state"]}}}
        return {"content": "That is unknown to the service." if res[-1].startswith("error") else res[-1]}
    if k in ("single_forecast", "error_city"):
        if not res:
            return {"content": "", "tool_call": {"name": "get_forecast", "arguments": {"city": sc["city"]}}}
        return {"content": "That is unknown to the service." if res[-1].startswith("error") else res[-1]}
    if len(res) == 0:
        return {"content": "", "tool_call": {"name": "get_forecast", "arguments": {"city": sc["city"]}}}
    if len(res) == 1:
        return {"content": "", "tool_call": {"name": "get_alerts", "arguments": {"state": sc["state"]}}}
    return {"content": f"{res[0]}; {res[1]}"}

def pol_sloppy_args(messages, sc):
    """The first call omits the required argument; after the error message it recovers."""
    first = not [m for m in messages if m["role"] == "tool"]
    if first and sc["kind"] != "multi":
        name = "get_forecast" if sc["kind"] in ("single_forecast", "error_city") else "get_alerts"
        return {"content": "", "tool_call": {"name": name, "arguments": {}}}
    return pol_disciplined(messages, sc)

def pol_wrong_tool(messages, sc):
    res = [m["content"] for m in messages if m["role"] == "tool"]
    if not res:
        return {"content": "", "tool_call": {"name": "get_forecast", "arguments": {"city": "Austin"}}}
    return {"content": res[-1]}

def pol_stubborn(messages, sc):
    return {"content": "", "tool_call": {"name": "get_alerts", "arguments": {}}}       # never fixes the missing argument

POLICIES = {"disciplined": pol_disciplined, "sloppy args": pol_sloppy_args, "wrong tool": pol_wrong_tool, "stubborn": pol_stubborn}

def success(traj, sc, strict=False):
    """Does the final answer contain every expected token? strict=True matches whole words only."""
    import re
    a = traj.metrics.get("answer")
    if not a:
        return False
    a = a.lower()
    if strict:
        return all(re.search(rf"(?<![0-9a-z]){re.escape(tok.lower())}(?![0-9a-z])", a) for tok in sc["expect"].split("|"))
    return all(tok.lower() in a for tok in sc["expect"].split("|"))


def part_a(server):
    print("tools discovered:", [t["name"] for t in server.list_tools()])
    tests = [("get_alerts", {"state": "CA"}), ("get_alerts", {}), ("get_alerts", {"state": "ZZ"}),
             ("get_forecast", {"city": "Miami"}), ("get_forecast", {"city": 5}), ("get_weather", {"city": "Miami"})]
    for name, args in tests:
        print(f"  {name}({json.dumps(args)}) -> {server.call_tool(name, args)}")

def part_b(server):
    sc = generate_scenarios(server.list_tools(), 24)
    print(f"asked for 24 scenarios, got {len(sc)} distinct ones (the tool and data surface limits diversity)")
    counts = {}
    for s in sc:
        counts[s["kind"]] = counts.get(s["kind"], 0) + 1
    print("by kind:", counts)
    for s in sc[:4]:
        print(f"  [{s['kind']}] {s['task']}  (expect {s['expect']})")
    only_alerts = [t for t in server.list_tools() if t["name"] == "get_alerts"]
    sc2 = generate_scenarios(only_alerts, 24)
    print("with only get_alerts exposed, kinds:", sorted({s['kind'] for s in sc2}))

def part_c(server):
    sc = next(x for x in generate_scenarios(server.list_tools(), 24) if x['kind'] == 'single_alerts')
    t1 = agent_loop(recorded_model(pol_disciplined), server, sc)
    t2 = agent_loop(pol_disciplined, server, sc)                 # model call bypasses the recorder
    print(f"routed through the recorder : {len(t1.messages_and_choices)} entries, tools attached: {len(t1.tools)}")
    print(f"bypassing the recorder      : {len(t2.messages_and_choices)} entries (the agent still ran: finished={t2.metrics['finished']}, answer={t2.metrics['answer']!r})")
    print("recorded roles:", [m['role'] for m in t1.messages_and_choices])

def part_d(server):
    scs = generate_scenarios(server.list_tools(), 24, seed=1)
    print(f"{len(scs)} scenarios")
    print(f"{'policy':12s} {'success':>8s} {'strict':>7s} {'invalid-call rate':>18s} {'avg turns':>10s} {'finished':>9s}")
    for name, pol in POLICIES.items():
        ts = [agent_loop(recorded_model(pol), server, s) for s in scs]
        succ = sum(success(t, s) for t, s in zip(ts, scs)) / len(ts)
        inv = sum(t.metrics["invalid_calls"] for t in ts) / max(1, sum(t.metrics["turns"] for t in ts))
        strict = sum(success(t, s, strict=True) for t, s in zip(ts, scs)) / len(ts)
        print(f"{name:12s} {succ:8.2f} {strict:7.2f} {inv:18.2f} {sum(t.metrics['turns'] for t in ts) / len(ts):10.2f} {sum(t.metrics['finished'] for t in ts) / len(ts):9.2f}")
    print("\nsuccess by scenario kind, disciplined policy:")
    ts = [agent_loop(recorded_model(pol_disciplined), server, s) for s in scs]
    for k in ("single_alerts", "single_forecast", "multi", "error_state", "error_city"):
        sub = [(t, s) for t, s in zip(ts, scs) if s["kind"] == k]
        print(f"  {k:16s} n={len(sub):2d} success {sum(success(t, s) for t, s in sub) / len(sub):.2f}")


if __name__ == "__main__":
    srv = ToolServer()
    print("== A. tool server and schema validation =="); part_a(srv)
    print("\n== B. scenarios generated from the tool list =="); part_b(srv)
    print("\n== C. recording model calls =="); part_c(srv)
    print("\n== D. scripted policies on every generated scenario =="); part_d(srv)
```

Run with `python ch20_tool_agent_lab.py` (instant). Names are mine.

**Two things I corrected while building it.** The first scenario generator repeated itself (the same "ZZ" question several times); I added de-duplication and more error variety. And my first `sloppy args` policy never retried after an error, so its success looked like 0.45; the policy was wrong, not the idea, and I rewrote it to recover.

---

## 6. Design checklist for tool agents

1. **Write tool descriptions as if the model will read nothing else.** It reads the docstrings or schema descriptions (the docs say so for LangGraph tools).
2. **Make error messages specific** and, where possible, tell the agent how to fix the call.
3. **Validate arguments** on the server, and return errors as text the model can read, not as crashes.
4. **Bound the loop:** a turn or recursion limit (the LangGraph example uses 10), and count unfinished runs as failures.
5. **Log tool-use metrics per trajectory:** invalid-call rate, wrong-tool rate, turns, finished flag, tool-call count (Chapter 10). Add them to `trajectory.metrics`.
6. **Add cheap verifiable terms next to the judge:** penalize invalid calls and unfinished runs, and keep them small (Chapter 12).
7. **Mind side effects.** Training will call your tools thousands of times. Prefer read-only tools, a sandbox or a staging server; rate-limit; never point a first run at production data or at tools that write, spend or send. *(My advice, not from the docs.)*
8. **Mind concurrency.** `gather_trajectory_groups` has no built-in limit (Chapter 7); a real server or API can be overwhelmed or throttle you.
9. **Check the recording.** Assert non-empty trajectories (Part C).
10. **Audit generated scenarios:** read 20, check diversity and realism, and hold some out (Chapter 18).
11. **Keep a verifiable evaluation** where you can build one; the judge is for training, a checker or a reference answer is for measuring (Chapters 13, 17, 18).

---

## 7. MCP•RL or LangGraph?

| | MCP•RL (as documented) | LangGraph integration |
|---|---|---|
| Starting point | An MCP server | An agent you built with LangGraph |
| Tasks | Generated for you from the tool list | You provide scenarios |
| Reward | RULER | Your choice (the example uses RULER plus a correctness judge) |
| Control over the loop | Lower | Higher: your graph, your prompts |
| Use when | You want to specialize a model on a given server quickly | You already have an agent and want it to improve |

Both end in the same place: groups of trajectories with rewards, passed to `backend.train`.

---

## 8. Common mistakes

1. **Bypassing the recorder:** the agent works, the trajectory is empty.
2. **Judging only success** and missing invalid calls, wrong tools and wasted turns.
3. **Trusting generated scenarios** without reading them.
4. **A checker that accepts substrings** (the "1" in "31C").
5. **Training against tools with side effects.**
6. **Vague tool descriptions and error messages.**
7. **No turn limit,** or counting an unfinished run as neutral.
8. **Copying the docs' snippets as if they were complete.** They aren't.
9. **Quoting "2/3 public benchmarks"** without noting that no benchmark, metric or margin is named.

---

## 9. Exercises

1. **Add a tool.** Add `get_time(city)` to the server. How many distinct scenarios can the generator now produce? What new error kinds appear?
2. **Better errors.** Change the "unknown state" message to suggest valid states. Does the lab's policy set need to change? What would a real model gain?
3. **Penalize format.** Define a reward: 1 for success, minus 0.1 per invalid call, minus 0.5 for an unfinished run. Compute it for each policy. Does `sloppy args` now rank below `disciplined`? Is that what you want?
4. **Fix the checker.** Find another scenario where the lenient checker gives a false positive, and fix the matching rule.
5. **Recorder test.** Write the assertion that would catch an empty trajectory in a real rollout. Where in the loop does it go?
6. **Side effects.** List five tools you might expose to an agent, and mark each as safe to train against or not. What would you change to make the unsafe ones trainable?

---

## 10. Chapter recap

- Tool agents add schemas, tool results, errors and a `tools` field to the trajectory; format failures are a new failure class worth measuring.
- **MCP•RL** (docs): list tools, generate scenarios, roll out four per scenario, score with RULER, train. The docs give no results, and the one third-party benchmark claim names no benchmarks.
- **LangGraph integration** (docs): `init_chat_model` routes the agent's LLM calls to the model being trained, `wrap_rollout` captures interactions, and a rollout that doesn't go through `init_chat_model` produces an **empty trajectory**.
- In my miniature, scenario diversity was bounded by the tool surface (14 of 24 requested), a recorder-bypassing agent worked but left 0 entries, `sloppy args` was identical to `disciplined` on success but not on invalid calls, and a lenient checker inflated a failing policy from 7% to 14%.
- Add cheap verifiable terms (invalid calls, unfinished runs) next to the judge; protect against side effects; audit generated scenarios.
- I did not read the two notebooks and ran nothing against ART, MCP or LangGraph.

---

## Key terms

- **MCP (Model Context Protocol)**: a standard for exposing tools and data to AI assistants.
- **Tool schema**: the machine-readable description of a tool's name, purpose and arguments.
- **`list_tools()`**: the MCP call that returns the tools a server offers.
- **`generate_scenarios`**: ART's helper for generating training tasks from tools (per the docs).
- **`init_chat_model` / `wrap_rollout`**: ART's LangGraph helpers for routing and recording the agent's LLM calls.
- **`recursion_limit`**: LangGraph's cap on agent steps.
- **Invalid-call rate**: the share of tool calls that fail schema or format checks.
- **Empty trajectory**: a trajectory with no recorded messages, usually from an un-routed model call.

---

## Further reading

- ART's LangGraph integration page: `https://art.openpipe.ai/integrations/langgraph-integration/`
- ART's MCP•RL page: `https://art.openpipe.ai/features/mcp-rl`
- The MCP•RL notebook and the ART•E LangGraph notebook in `OpenPipe/art-notebooks` (I did not read them; start there for working code).
- The MCP specification at `modelcontextprotocol.io`.
- Chapters 7, 10, 13, 15 and 19.

**Next: Chapter 21: AutoRL, Zero-Data Training.** Training an agent for any task without a dataset, using generated inputs and RULER.
