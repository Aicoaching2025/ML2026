"""Tool definitions and implementations for the agentic loop exercise.

Two tools:
- calculator: evaluates a basic arithmetic expression (safe — no eval()).
- web_search: a stub that returns canned "mock" results, so the loop can be
  exercised end-to-end without a real search API or network access.
"""
from __future__ import annotations

import ast
import operator

# --- Tool schemas (sent to the Messages API `tools` parameter) -------------

TOOLS = [
    {
        "name": "calculator",
        "description": (
            "Evaluate a basic arithmetic expression and return the numeric result. "
            "Supports +, -, *, /, %, ** and parentheses. Use this whenever the user "
            "asks for a calculation or needs a number computed from other values."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "The arithmetic expression to evaluate, e.g. '23 * 47' or '(12 + 8) / 4'.",
                }
            },
            "required": ["expression"],
        },
    },
    {
        "name": "web_search",
        "description": (
            "Search the web for current information (facts, current events, data not "
            "in your training knowledge). Returns mock results — this is a stub for "
            "demonstrating tool-use control flow, not a live search."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "The search query."}
            },
            "required": ["query"],
        },
    },
]

# --- calculator --------------------------------------------------------

# Deliberately NOT using eval()/exec() — those execute arbitrary code from a
# model-controlled string. This restricts evaluation to a fixed set of
# arithmetic AST nodes only.
_ALLOWED_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_ALLOWED_UNARYOPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
        return _ALLOWED_BINOPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARYOPS:
        return _ALLOWED_UNARYOPS[type(node.op)](_eval_node(node.operand))
    raise ValueError(f"unsupported expression element: {ast.dump(node)}")


def calculator(expression: str) -> str:
    try:
        tree = ast.parse(expression, mode="eval")
        return str(_eval_node(tree.body))
    except Exception as exc:  # noqa: BLE001 — surfaced to the model as a tool error
        return f"Error evaluating '{expression}': {exc}"


# --- web_search (stub) --------------------------------------------------

# Fixed, deterministic "mock results" so multi-step tool chains (search then
# calculate) are reproducible in tests without hitting a real API.
_MOCK_RESULTS = {
    "tokyo population": "As of 2024, the population of Tokyo (23 special wards) is approximately 9,570,000.",
    "eiffel tower height": "The Eiffel Tower is 330 meters tall, including antennas.",
    "speed of light": "The speed of light in a vacuum is 299,792,458 meters per second.",
}


def web_search_stub(query: str) -> str:
    key = query.lower().strip()
    for known_query, result in _MOCK_RESULTS.items():
        if known_query in key or key in known_query:
            return result
    return (
        f"[stub result] No canned answer configured for '{query}'. "
        "Returning a placeholder value: 42."
    )


def execute_tool(name: str, tool_input: dict) -> str:
    """Dispatch a tool_use block to its implementation. Returns tool_result content."""
    if name == "calculator":
        return calculator(tool_input["expression"])
    if name == "web_search":
        return web_search_stub(tool_input["query"])
    return f"Error: unknown tool '{name}'"
