# Agentic Loop Exercise — Messages API

A minimal, hand-written agentic loop over the Claude Messages API. Built to
demonstrate the core loop-control pattern the certification exam checks for:
branching on `response.stop_reason` (deterministic) instead of inspecting
content-block types or parsing text (unreliable).

## Files

| File | What it is |
|---|---|
| `tools.py` | Two tool definitions (`calculator`, `web_search` stub) + their implementations |
| `loop.py` | The agentic loop itself, plus a CLI entry point |
| `test_loop.py` | Unit tests for the tools, and mocked-client tests of the loop's control flow |
| `requirements.txt` | `anthropic`, `python-dotenv`, `pytest` |
| `.env.example` | Copy to `.env` and add your API key |

## How the loop works (`loop.py`)

```
messages = [user prompt]
loop:
    response = client.messages.create(model, tools=TOOLS, messages=messages)
    if response.stop_reason == "tool_use":
        run each tool_use block -> tool_result
        append assistant turn (response.content) to messages
        append user turn ([tool_result, ...]) to messages
        continue
    if response.stop_reason == "end_turn":
        return the text block
    else:
        log + stop  # unhandled stop_reason (max_tokens, refusal, ...)
```

`MAX_ITERATIONS = 20` is a safety net, not the loop's stopping mechanism — a
normal prompt should always exit via `end_turn` long before that. If the cap
ever fires in real use, that's a bug worth investigating (a tool that never
satisfies the model, or the model stuck in a loop), not an expected exit path.

## Setup

From this folder:

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then edit .env and paste in your ANTHROPIC_API_KEY
```

(The repo root also has an `anthropic` dependency for the other subprojects —
this folder's `requirements.txt` is self-contained so it works if you only
care about this exercise.)

## Test

Two kinds of tests, deliberately separated:

**1. No API key needed — run this first, every time you change something:**

```bash
pytest -v
```

This covers:
- `calculator` / `web_search_stub` as plain functions (unit tests)
- `run_agent()` with a **mocked** `Anthropic` client that scripts a fake
  `tool_use -> tool_use -> end_turn` sequence, so you can verify the loop's
  control flow (does it thread tool results back correctly? does it stop on
  `end_turn`? does the safety cap actually trigger?) without spending a
  single real API call or needing network access.

**2. Real API call — costs a fraction of a cent, needs `ANTHROPIC_API_KEY` set:**

```bash
python loop.py "What is 23 times 47?" -v
python loop.py "Search for the speed of light, then divide it by 1000" -v
```

The `-v` flag logs each iteration (`stop_reason`, which tool was called, what
it returned) so you can watch the loop step through multiple turns — this is
the live version of what test 5 in the exercise (multi-step tool chain) is
checking for. You should see at least two `tool_use` iterations before the
final `end_turn` on the second example.

## "Deploying" this

This is a certification exercise, not a service, so there's no server to
stand up — "deploy" here just means: it runs cleanly from a clean checkout,
with no leftover local state. Concretely:

- `pytest` passes with no `ANTHROPIC_API_KEY` set (mocked tests only).
- `python loop.py "<prompt>"` works from a fresh `venv` + `.env`, which is
  what the commands above already give you.
- If you do want to go further and actually host this as a callable service,
  the natural next step is wrapping `run_agent()` in a small FastAPI app
  (already a dependency at the repo root) with one `POST /ask` endpoint —
  ask if you want that scaffolded; it's a separate step from the exam
  exercise itself.

## Mapping back to the exercise steps

1. Two tools with `input_schema` → `tools.py::TOOLS`
2. Loop calling `messages.create()` + checking `stop_reason` → `loop.py::run_agent`
3. `tool_use` handling (extract, execute, append assistant + tool_result) → `loop.py::run_agent`, the `if response.stop_reason == "tool_use":` branch
4. `end_turn` handling → same function, the `if response.stop_reason == "end_turn":` branch
5. Multi-step tool chain test → `test_loop.py::test_multi_step_tool_chain_reaches_end_turn` (mocked) + the live `web_search`-then-`calculator` example above
6. Safety cap → `loop.py::MAX_ITERATIONS` + `test_loop.py::test_safety_cap_triggers_on_runaway_tool_use`
