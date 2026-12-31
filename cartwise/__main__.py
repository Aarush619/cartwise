"""Talk to Cartwise: an orchestrator with an orders agent and a returns agent.

python -m cartwise              chat
python -m cartwise "request"    send one request, print the reply and exit
python -m cartwise "first" "second"
                                send several messages in a row, in one conversation
python -m cartwise --approve yes "request"
                                the same, answering yes if a refund asks to confirm
                                (with several to confirm: --approve both, or name one)
python -m cartwise --fault timeout_after_pay --approve yes "refund order 1002"
                                the same, with the fake payment backend failing on
                                purpose (see cartwise/backend/faults.py)
"""

import argparse

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from cartwise.agents.orchestrator import build_agent
from cartwise.backend import faults, payments, refunds
from cartwise.llm_failover import AllModelsUnavailable

CONFIG = {"configurable": {"thread_id": "cli"}}


def hint(pause: dict) -> str:
    """How to answer: y/N for one step, words for several."""
    return "[y/N]" if len(pause["actions"]) == 1 else "[name which, both, or none]"


def ask_customer(pause: dict):
    """Ask in the terminal. One step: anything but y or yes is a no. Several: the
    words go to Cartwise, which reads which steps they approve."""
    try:
        answer = input(f"cartwise> {pause['question']} {hint(pause)} ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return False
    if len(pause["actions"]) == 1:
        return answer.lower() in ("y", "yes")
    return answer


def answer_with(approve: str):
    """One-shot mode has nobody to ask, so --approve answers every question."""

    def answer(pause: dict):
        print(f"cartwise> {pause['question']} {hint(pause)} {approve} (from --approve)")
        return approve

    return answer


def ask(agent, text: str, approve=ask_customer) -> str:
    """Send one message, and answer any questions until the agent replies.

    A question comes after the answers, so the reply so far is printed first.
    """
    result = agent.invoke({"messages": [("user", text)]}, CONFIG)
    while result.get("__interrupt__"):
        pause = result["__interrupt__"][0].value
        if pause.get("reply"):
            print("cartwise>", pause["reply"])
        result = agent.invoke(Command(resume=approve(pause)), CONFIG)
    return result["messages"][-1].text or "(no reply)"


def refund_report() -> list[str]:
    """What each refund really did, from the store's ledger and the payment
    provider, so a live run with a fault shows the retries and one payment."""
    lines = []
    for _key, order_id, status, tries in refunds.report():
        state = "done" if status == "done" else "still pending"
        times = len(payments.paid_for(order_id))
        lines.append(
            f"[refund of order {order_id}: {state} after {tries} tries, "
            f"money moved {times} time(s)]"
        )
    return lines


def fault_times(point: str) -> int:
    """"down" stays down past every retry; the others fail once."""
    return 99 if point == "down" else 1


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
    parser.add_argument(
        "requests",
        nargs="*",
        metavar="request",
        help="send these messages in order, in one conversation, and exit",
    )
    parser.add_argument(
        "--approve",
        default="no",
        help="in one-shot mode, the answer to a confirmation question: yes or no, "
        "or with several, both, none, or the item (default: no)",
    )
    parser.add_argument(
        "--fault",
        choices=["none", *faults.POINTS],
        default="none",
        help="make the fake payment backend fail on purpose (default: none)",
    )
    args = parser.parse_args(argv)
    if args.fault != "none":
        faults.inject(args.fault, fault_times(args.fault))
        print(f"[fault: {args.fault}]")
    if any(not request.strip() for request in args.requests):
        parser.error("a request is empty")

    try:
        agent = build_agent(checkpointer=InMemorySaver())
    except RuntimeError as err:  # no API key set
        raise SystemExit(str(err)) from None

    if not args.requests:
        chat(agent)
        return
    for request in args.requests:
        print("you>", request)
        try:
            print("cartwise>", ask(agent, request, approve=answer_with(args.approve)))
        except AllModelsUnavailable as err:
            raise SystemExit(f"No model is available: {err}") from None
        # Which agents the orchestrator picked, so a live run shows the routing.
        state = agent.get_state(CONFIG).values
        answered_by = state.get("turn_agents") or [state.get("active_agent")]
        print(f"[answered by: {', '.join(map(str, answered_by))}]")
    for line in refund_report():
        print(line)

if __name__ == "__main__":
    main()
