"""Long-conversation memory: what code remembers, and what each model is shown.

A long chat has two problems. The history outgrows what a model should be sent, and
a short reference like "refund that one" can point at an order named twenty turns
back, long after that turn has left the prompt. Cartwise handles them in two parts.

1. Orders in memory, kept by code (typed state, the "memory" key of the graph state).
   After each agent's part of a turn, code reads that turn's tool results and records
   every order the store returned, with what happened to it. It also keeps the focus:
   the order the customer last singled out. A turn that singles out one order moves
   the focus there. A turn whose orders came up together (a lookup that matched two)
   leaves no single focus, so "that one" has to be asked about. A turn with no order
   tools, like small talk, changes nothing. Nothing here comes from the model's or the
   customer's words: ids come from tool results, item and color from the store.

2. A window. Each model sees its system prompt with a memory note made from part 1,
   the last few earlier turns as plain text (their tool calls and results left out,
   since the facts that matter are in memory), and the current turn in full. Earlier
   turns fit in a token budget and there are at most RECENT_TURNS of them. Older turns
   are left out of the prompt but stay in the checkpoint, the full record.

    turn 1   "check my blue hoodie"     lookup -> 1002          focus: 1002
    turns 2-19  small talk              no order tools          focus: 1002
    turn 20  "refund that one"          turn 1 is out of the window, but the note
                                        says 1002 (blue hoodie) is in focus
"""

import json
import math
import os

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from cartwise.backend import orders, refunds
from cartwise.tools.orders import refund_key

# Earlier turns kept word for word, at most. The current turn is always kept whole.
RECENT_TURNS = 6
# Token budget for those earlier turns, estimated (see estimate_tokens).
DEFAULT_HISTORY_TOKENS = 1500
# Orders listed in the note, most recent first.
NOTE_ORDERS = 8

REFERENCE_RULE = (
    'If the customer refers to an order without naming it, like "that one" or "it", '
)


def history_budget() -> int:
    """CARTWISE_HISTORY_TOKENS overrides the budget for earlier turns."""
    try:
        return max(0, int(os.environ.get("CARTWISE_HISTORY_TOKENS", DEFAULT_HISTORY_TOKENS)))
    except ValueError:
        return DEFAULT_HISTORY_TOKENS


def empty() -> dict:
    """Memory is plain JSON so the checkpointer can save it.

    orders: order id -> {"turn": last turn it came up, "note": what happened}
    focus: the order the customer last singled out, or None
    together: orders that last came up together, when there is no single focus
    """
    return {"orders": {}, "focus": None, "together": []}


# ---- 1. Orders in memory -------------------------------------------------------


def turns(messages) -> list[list]:
    """The conversation split into turns, each starting at a customer message."""
    split: list[list] = []
    for message in messages:
        if isinstance(message, HumanMessage) or not split:
            split.append([])
        split[-1].append(message)
    return split


def _result(message: ToolMessage):
    if isinstance(message.content, (dict, list)):
        return message.content
    try:
        return json.loads(message.content)
    except (TypeError, ValueError):
        return None


def _known(order_id) -> str | None:
    """Only ids the store knows go into memory, so a made-up id is never remembered."""
    order_id = str(order_id or "")
    return order_id if orders.get_order(order_id) else None


def _order_status(order_id: str) -> str:
    return orders.get_order(order_id).status.replace("_", " ")


def events(turn: list) -> tuple[list[tuple[str, str]], list[str], list[list[str]]]:
    """What this turn's tool results say about orders.

    Returns (notes, singled, together): a note per order in the order the results
    came, the orders singled out one at a time, and each filtered lookup that matched
    more than one order.
    """
    calls = {
        call["id"]: call
        for message in turn
        if isinstance(message, AIMessage)
        for call in message.tool_calls
    }
    notes, singled, together = [], [], []
    for message in turn:
        if not isinstance(message, ToolMessage) or message.status == "error":
            continue
        result = _result(message)
        if not isinstance(result, dict):
            continue
        args = (calls.get(message.tool_call_id) or {}).get("args") or {}

        if message.name == "lookup_order":
            found = [i for i in (_known(o.get("order_id")) for o in result.get("orders", [])) if i]
            for order_id in found:
                notes.append((order_id, f"looked up, {_order_status(order_id)}"))
            # A lookup with no filter lists everything: an overview, not the customer
            # pointing at something, so it doesn't move the focus.
            if not any(args.get(k) for k in ("order_id", "item", "color")):
                continue
            if len(found) == 1:
                singled.append(found[0])
            elif len(found) > 1:
                together.append(found)

        elif message.name == "check_return_policy":
            order_id = _known(result.get("order_id"))
            if order_id:
                if result.get("eligible"):
                    note = "can be returned"
                else:
                    note = f"can't be returned ({result.get('reason', 'no reason given')})"
                notes.append((order_id, note))
                singled.append(order_id)

        elif message.name == "issue_refund":
            order_id = _known(result.get("order_id") or args.get("order_id"))
            if order_id:
                if result.get("waiting_for_customer"):
                    note = "refund asked for, waiting for the customer's yes"
                elif result.get("refunded"):
                    note = "refunded"
                else:
                    note = f"refund refused ({result.get('reason', 'no reason given')})"
                notes.append((order_id, note))
                singled.append(order_id)
    return notes, singled, together


def remember(memory: dict | None, messages) -> dict:
    """Fold the current turn's tool results into memory.

    Safe to run more than once in a turn (it runs after each agent's part): the same
    messages give the same memory.
    """
    memory = json.loads(json.dumps(memory or empty()))
    split = turns(messages)
    if not split:
        return memory
    turn_no = len(split)
    notes, singled, together = events(split[-1])
    for order_id, note in notes:
        memory["orders"][order_id] = {"turn": turn_no, "note": note}

    unique = list(dict.fromkeys(singled))
    if len(unique) == 1:
        memory["focus"], memory["together"] = unique[0], []
    elif len(unique) > 1:
        memory["focus"], memory["together"] = None, unique
    elif together:
        memory["focus"], memory["together"] = None, together[-1]
    return memory


def after_answer(memory: dict | None, waiting: list[dict], turn_no: int) -> dict:
    """Record what the customer's answer did to each waiting step, read from the
    store and the refund ledger, not from the reply."""
    memory = json.loads(json.dumps(memory or empty()))
    for step in waiting:
        order_id = _known((step.get("args") or {}).get("order_id"))
        if step.get("tool") != "issue_refund" or not order_id:
            continue
        if orders.get_order(order_id).status == "refunded":
            note = "refunded"
        elif refunds.status(refund_key(order_id)) == "pending":
            note = "refund not confirmed yet, the payment service didn't answer"
        else:
            note = "not refunded, the customer didn't approve it"
        memory["orders"][order_id] = {"turn": turn_no, "note": note}
    return memory


def _name(order_id: str) -> str:
    order = orders.get_order(order_id)
    return f"{order.order_id} ({order.color} {order.item})"


def note(memory: dict | None) -> str:
    """The memory note for a system prompt. Empty when nothing is remembered.

    Built only from order ids in memory and the store's own record of each order.
    """
    memory = memory or empty()
    known = {i: m for i, m in memory.get("orders", {}).items() if orders.get_order(i)}
    if not known:
        return ""
    recent = sorted(known.items(), key=lambda kv: kv[1]["turn"], reverse=True)[:NOTE_ORDERS]
    lines = [
        "",
        "",
        "Memory of this conversation, kept by code from the store's answers. Older turns "
        "may be left out of the messages you see, so use this for orders from earlier:",
    ]
    lines += [f"- Order {_name(i)}: {m['note']} (turn {m['turn']})." for i, m in recent]

    focus = memory.get("focus")
    together = [i for i in memory.get("together") or [] if orders.get_order(i)]
    if focus and orders.get_order(focus):
        lines.append(
            f"The order the customer last singled out is {_name(focus)}. "
            + REFERENCE_RULE
            + "they mean this one."
        )
    elif together:
        names = " and ".join(_name(i) for i in together)
        lines.append(
            f"The orders that last came up together are {names}. "
            + REFERENCE_RULE
            + "it could be any of these, so list them and ask which one. Never pick one."
        )
    return "\n".join(lines)


# ---- 2. The window -------------------------------------------------------------


def estimate_tokens(messages) -> int:
    """A rough count, about 4 characters a token plus a little per message. Good
    enough to keep a budget; a real deployment would use the provider's tokenizer."""
    total = 0
    for message in messages:
        text = message.text if hasattr(message, "text") else str(message)
        total += math.ceil(len(text or "") / 4) + 4
        for call in getattr(message, "tool_calls", None) or []:
            total += math.ceil(len(json.dumps(call.get("args", {}))) / 4) + 4
    return total


def _plain(turn: list) -> list:
    """An earlier turn as the customer saw it: their message and the replies."""
    return [
        m
        for m in turn
        if isinstance(m, HumanMessage) or (isinstance(m, AIMessage) and not m.tool_calls and m.text)
    ]


def window(messages, budget: int | None = None, recent: int = RECENT_TURNS) -> tuple[list, dict]:
    """What a model is shown: the last few earlier turns as plain text, within the
    budget, then the current turn in full.

    Whole turns are kept or left out, so a tool call is never separated from its
    result. Returns (messages, info) where info says how much was kept.
    """
    budget = history_budget() if budget is None else budget
    split = turns(messages)
    if not split:
        return [], {"kept_turns": 0, "earlier_turns": 0, "history_tokens": 0}
    *earlier, current = split
    kept: list[list] = []
    used = 0
    for turn in reversed(earlier):
        if len(kept) >= recent:
            break
        plain = _plain(turn)
        cost = estimate_tokens(plain)
        if used + cost > budget:
            break
        kept.insert(0, plain)
        used += cost
    shown = [m for turn in kept for m in turn] + list(current)
    info = {"kept_turns": len(kept), "earlier_turns": len(earlier), "history_tokens": used}
    return shown, info
