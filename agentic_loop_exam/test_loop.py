"""Tests for the agentic loop.

Two layers:
- Unit tests for the tool implementations (no network, no API key needed).
- A mocked-client test of run_agent() that fakes multiple Messages API
  responses to verify the loop follows stop_reason correctly across several
  turns (tool_use -> tool_use -> end_turn), and that the safety cap fires
  when a mocked model never stops calling tools.

Run with: pytest -v
"""
from types import SimpleNamespace
from unittest.mock import MagicMock

import loop
from tools import calculator, web_search_stub


# --- Tool unit tests -----------------------------------------------------

def test_calculator_basic():
    assert calculator("23 * 47") == "1081"


def test_calculator_parentheses_and_precedence():
    assert calculator("(12 + 8) / 4") == "5.0"


def test_calculator_rejects_non_arithmetic():
    # No eval() escape hatch — anything outside the arithmetic grammar errors
    # out cleanly instead of executing.
    result = calculator("__import__('os').system('echo hi')")
    assert result.startswith("Error evaluating")


def test_web_search_stub_known_query():
    result = web_search_stub("what is Tokyo population")
    assert "9,570,000" in result


def test_web_search_stub_unknown_query():
    result = web_search_stub("something not in the mock table")
    assert result.startswith("[stub result]")


# --- Loop tests (mocked client — no real API calls) ----------------------

def _tool_use_response(name: str, tool_input: dict, tool_id: str, stop_reason="tool_use"):
    block = SimpleNamespace(type="tool_use", name=name, input=tool_input, id=tool_id)
    return SimpleNamespace(stop_reason=stop_reason, content=[block])


def _end_turn_response(text: str):
    block = SimpleNamespace(type="text", text=text)
    return SimpleNamespace(stop_reason="end_turn", content=[block])


def test_multi_step_tool_chain_reaches_end_turn():
    """Search -> calculate -> final answer: verifies the loop continues across
    two separate tool calls before stopping on end_turn."""
    client = MagicMock()
    client.messages.create.side_effect = [
        _tool_use_response("web_search", {"query": "tokyo population"}, "tool_1"),
        _tool_use_response("calculator", {"expression": "9570000 / 1000"}, "tool_2"),
        _end_turn_response("Tokyo's population divided by 1000 is 9570.0."),
    ]

    answer = loop.run_agent(client, "Search Tokyo's population, then divide it by 1000.")

    assert answer == "Tokyo's population divided by 1000 is 9570.0."
    assert client.messages.create.call_count == 3

    # Sanity-check the tool_result the second call actually saw the first
    # tool's output threaded back into the conversation.
    second_call_messages = client.messages.create.call_args_list[1].kwargs["messages"]
    tool_result_contents = [
        m["content"] for m in second_call_messages if m["role"] == "user"
    ][1:]  # skip the original prompt, keep tool_result turns
    assert any(
        block["tool_use_id"] == "tool_1" and "9,570,000" in block["content"]
        for turn in tool_result_contents
        for block in turn
    )


def test_single_tool_call_then_end_turn():
    client = MagicMock()
    client.messages.create.side_effect = [
        _tool_use_response("calculator", {"expression": "23 * 47"}, "tool_1"),
        _end_turn_response("23 * 47 is 1081."),
    ]

    answer = loop.run_agent(client, "What is 23 * 47?")

    assert answer == "23 * 47 is 1081."
    assert client.messages.create.call_count == 2


def test_safety_cap_triggers_on_runaway_tool_use(caplog):
    """A model that never stops calling tools must hit MAX_ITERATIONS and
    stop — the cap is a fallback bound, not something normal prompts should
    ever reach."""
    client = MagicMock()
    client.messages.create.side_effect = lambda **_: _tool_use_response(
        "calculator", {"expression": "1 + 1"}, "tool_x"
    )

    with caplog.at_level("WARNING"):
        answer = loop.run_agent(client, "loop forever")

    assert "stopped: exceeded max iterations" in answer
    assert client.messages.create.call_count == loop.MAX_ITERATIONS
    assert any("Safety cap hit" in record.message for record in caplog.records)
