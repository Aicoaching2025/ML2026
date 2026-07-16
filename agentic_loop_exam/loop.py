"""Manual agentic loop over the Claude Messages API.

Demonstrates the core exam pattern: drive the loop off `response.stop_reason`
(deterministic), never off content-block types or text parsing.

    tool_use   -> execute the requested tool(s), append results, loop again
    end_turn   -> extract the final text and return
    (other)    -> log and stop rather than looping forever

Usage:
    python loop.py "What is 23 * 47?"
    python loop.py "Search for Tokyo's population, then divide it by 1000" -v
"""
from __future__ import annotations

import argparse
import logging
import os
import sys

from anthropic import Anthropic
from dotenv import load_dotenv

from tools import TOOLS, execute_tool

load_dotenv()

MODEL = os.environ.get("CLAUDE_MODEL", "claude-opus-4-8")
MAX_TOKENS = 1024

# Safety net only — the loop is expected to terminate via stop_reason well
# before this fires. If it ever does fire, that's a bug (a tool that never
# satisfies the model, or a model stuck looping) worth investigating, not a
# normal exit path.
MAX_ITERATIONS = 20

logger = logging.getLogger("agentic_loop")


def run_agent(client: Anthropic, user_prompt: str) -> str:
    messages = [{"role": "user", "content": user_prompt}]
    iterations = 0

    while True:
        iterations += 1
        if iterations > MAX_ITERATIONS:
            logger.warning(
                "Safety cap hit: %d iterations without an end_turn. Stopping.",
                MAX_ITERATIONS,
            )
            return "[stopped: exceeded max iterations without a final answer]"

        response = client.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            tools=TOOLS,
            messages=messages,
        )

        logger.info("iteration %d: stop_reason=%s", iterations, response.stop_reason)

        if response.stop_reason == "tool_use":
            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    logger.info("  tool_use: %s(%s)", block.name, block.input)
                    result = execute_tool(block.name, block.input)
                    logger.info("  tool_result: %s", result)
                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": result,
                        }
                    )
            # The assistant turn (including its tool_use blocks) must be
            # replayed back verbatim, followed by a user turn carrying the
            # matching tool_result blocks — this is what lets Claude see
            # what it asked for and what came back.
            messages.append({"role": "assistant", "content": response.content})
            messages.append({"role": "user", "content": tool_results})
            continue

        if response.stop_reason == "end_turn":
            return next(
                (block.text for block in response.content if block.type == "text"),
                "",
            )

        # max_tokens, refusal, pause_turn, etc. — not the focus of this
        # exercise, but don't spin forever on an unhandled stop_reason.
        logger.warning("Unhandled stop_reason '%s' — stopping.", response.stop_reason)
        return f"[stopped: unhandled stop_reason '{response.stop_reason}']"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the agentic loop on a single prompt.")
    parser.add_argument("prompt", help="The user prompt to send.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Log each loop iteration.")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print(
            "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and fill it in, "
            "or export it in your shell.",
            file=sys.stderr,
        )
        sys.exit(1)

    client = Anthropic()
    answer = run_agent(client, args.prompt)
    print(answer)


if __name__ == "__main__":
    main()
