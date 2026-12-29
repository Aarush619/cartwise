"""Talk to the support agent.

python -m cartwise              chat
python -m cartwise "request"    send one request, print the reply and exit
"""

import argparse

from langgraph.checkpoint.memory import InMemorySaver

from cartwise.agents.support import build_agent
from cartwise.llm_failover import AllModelsUnavailable

CONFIG = {"configurable": {"thread_id": "cli"}}


def ask(agent, text: str) -> str:
    result = agent.invoke({"messages": [("user", text)]}, CONFIG)
    return result["messages"][-1].text or "(no reply)"


def chat(agent) -> None:
    print("Cartwise support. Press Ctrl+D to quit.")
    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not text:
            continue
        try:
            print("cartwise>", ask(agent, text))
        except AllModelsUnavailable:  # each failure was already logged
            print("cartwise> No model is available right now. Please try again later.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m cartwise")
    parser.add_argument("request", nargs="?", help="send one request and exit")
    request = parser.parse_args(argv).request
    if request is not None and not request.strip():
        parser.error("the request is empty")

    try:
        agent = build_agent(checkpointer=InMemorySaver())
    except RuntimeError as err:  # no API key set
        raise SystemExit(str(err)) from None

    if request is None:
        chat(agent)
        return
    print("you>", request)
    try:
        print("cartwise>", ask(agent, request))
    except AllModelsUnavailable as err:
        raise SystemExit(f"No model is available: {err}") from None


if __name__ == "__main__":
    main()
