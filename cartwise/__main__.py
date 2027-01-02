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
python -m cartwise --script evals/conversations/hoodie_20_turns.json
                                play a scripted long conversation and check the last
                                turn in code (exits with 1 if the check fails)
"""

import argparse
import json
import re
import time

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from cartwise.agents.orchestrator import build_agent
from cartwise.backend import faults, orders, payments, refunds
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


def ask(agent, text: str, approve=ask_customer, pauses=None) -> str:
    """Send one message, and answer any questions until the agent replies.

    A question comes after the answers, so the reply so far is printed first.
    Each question asked is added to pauses, if given.
    """
    result = agent.invoke({"messages": [("user", text)]}, CONFIG)
    while result.get("__interrupt__"):
        pause = result["__interrupt__"][0].value
        if pauses is not None:
            pauses.append(pause)
        if pause.get("reply"):
            print("cartwise>", pause["reply"])
        result = agent.invoke(Command(resume=approve(pause)), CONFIG)
    return result["messages"][-1].text or "(no reply)"


def memory_line(state: dict) -> str:
    """How much history the models saw, and which order is in focus."""
    context = state.get("context") or {}
    remembered = state.get("memory") or {}
    focus = remembered.get("focus") or (
        "none, " + " or ".join(remembered["together"]) + " came up together"
        if remembered.get("together")
        else "none"
    )
    return (
        f"[memory: shown {context.get('kept_turns', 0)} of "
        f"{context.get('earlier_turns', 0)} earlier turns "
        f"(~{context.get('history_tokens', 0)} tokens), focus: {focus}]"
    )


def load_script(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        script = json.load(f)
    if not script.get("messages") or any(not str(m).strip() for m in script["messages"]):
        raise SystemExit(f"{path}: needs a list of non-empty messages")
    return script


def check(expect: dict, pauses: list[dict], reply: str) -> list[str]:
    """Check the last turn in code. Returns the problems, empty if it passed.

    asks_about: the order ids the last turn's confirmation question names, exactly
        ([] means no question at all).
    refunded: the orders the store shows refunded at the end, exactly.
    reply_mentions: words the last reply must contain.
    """
    problems = []
    if "asks_about" in expect:
        asked = sorted(
            {i for p in pauses for i in re.findall(r"order (\d{4})", p["question"])}
        )
        if asked != sorted(expect["asks_about"]):
            problems.append(f"the last turn asked about {asked or 'nothing'}, "
                            f"expected {sorted(expect['asks_about']) or 'nothing'}")
    if "refunded" in expect:
        done = sorted(o.order_id for o in orders.find_orders() if o.status == "refunded")
        if done != sorted(expect["refunded"]):
            problems.append(f"refunded {done or 'nothing'}, expected "
                            f"{sorted(expect['refunded']) or 'nothing'}")
    for word in expect.get("reply_mentions", []):
        if word.lower() not in reply.lower():
            problems.append(f"the last reply doesn't mention {word!r}")
    return problems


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
        default=None,
        help="in one-shot mode, the answer to a confirmation question: yes or no, "
        "or with several, both, none, or the item (default: no, or the script's)",
    )
    parser.add_argument(
        "--script",
        help="a JSON file with a scripted conversation to play and check "
        "(see evals/conversations/)",
    )
    parser.add_argument(
        "--pace",
        type=float,
        default=0.0,
        help="seconds to wait between messages, to stay under a free model's "
        "per-minute limit (default: 0)",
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
    script = load_script(args.script) if args.script else None
    if script and args.requests:
        parser.error("give a script or requests, not both")
    requests = script["messages"] if script else args.requests
    approve = args.approve or (script or {}).get("approve") or "no"
    if script:
        print(f"[script: {args.script}, {len(requests)} messages, approve: {approve}]")
        print(f"[{script.get('about', '')}]")

    try:
        agent = build_agent(checkpointer=InMemorySaver())
    except RuntimeError as err:  # no API key set
        raise SystemExit(str(err)) from None

    if not requests:
        chat(agent)
        return
    pauses: list[dict] = []
    reply = ""
    for n, request in enumerate(requests, 1):
        if n > 1 and args.pace:
            time.sleep(args.pace)
        print("you>", request)
        pauses = []
        try:
            reply = ask(agent, request, approve=answer_with(approve), pauses=pauses)
        except AllModelsUnavailable as err:
            raise SystemExit(f"No model is available: {err}") from None
        print("cartwise>", reply)
        # Which agents the orchestrator picked, so a live run shows the routing.
        state = agent.get_state(CONFIG).values
        answered_by = state.get("turn_agents") or [state.get("active_agent")]
        print(f"[answered by: {', '.join(map(str, answered_by))}]")
        if script:
            print(memory_line(state))
    for line in refund_report():
        print(line)
    if script:
        problems = check(script.get("expect") or {}, pauses, reply)
        if problems:
            for problem in problems:
                print(f"[check failed: {problem}]")
            raise SystemExit(1)
        print("[check passed]")

if __name__ == "__main__":
    main()
