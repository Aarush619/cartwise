"""Chat with the support agent: python -m cartwise"""

from langgraph.checkpoint.memory import InMemorySaver

from cartwise.agents.support import build_agent
from cartwise.llm_failover import AllModelsUnavailable


def main() -> None:
    try:
        agent = build_agent(checkpointer=InMemorySaver())
    except RuntimeError as err:  # no API key set
        raise SystemExit(str(err)) from None
    config = {"configurable": {"thread_id": "cli"}}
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
            result = agent.invoke({"messages": [("user", text)]}, config)
        except AllModelsUnavailable:  # each failure was already logged
            print("cartwise> No model is available right now. Please try again later.")
            continue
        print("cartwise>", result["messages"][-1].text or "(no reply)")


if __name__ == "__main__":
    main()
