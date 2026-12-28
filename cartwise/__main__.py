"""Chat with the support agent: python -m cartwise"""

from langgraph.checkpoint.memory import InMemorySaver

from cartwise.agents.support import build_agent


def main() -> None:
    agent = build_agent(checkpointer=InMemorySaver())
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
        result = agent.invoke({"messages": [("user", text)]}, config)
        print("cartwise>", result["messages"][-1].text or "(no reply)")


if __name__ == "__main__":
    main()
