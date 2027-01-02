"""Minimal CLI demo for the single research agent."""

import sys

from research_agent import build_agent

DEFAULT_QUESTION = "What's the current weather in Jakarta?"


def main() -> None:
    question = " ".join(sys.argv[1:]).strip() or DEFAULT_QUESTION
    agent = build_agent()
    result = agent.invoke({"messages": [{"role": "user", "content": question}]})
    print(result["messages"][-1].content)


if __name__ == "__main__":
    main()
