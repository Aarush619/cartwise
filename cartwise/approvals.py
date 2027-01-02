"""Steps that need the customer's yes, asked once, at the end of the reply.

An agent that calls a tool listed in ACTIONS doesn't run it. The hold node puts the
call aside as an action waiting for a yes and tells the model so. When every agent
has answered its part of the message, the confirm node asks one question that names
each waiting action, at the end of the reply, after the plain answers:

    "Refund order 1002 (blue hoodie, size L, $45.00, ordered Dec 15, 2026)?"
    "Refund order 1002 (...), refund order 1003 (...), or both?"

The answer is read by code, not by a model. A clear yes approves a lone action. With
two or more, the answer has to say which ("the hoodie", "1003", "both", "none"); a bare
"yes" is not a guess, so the question is asked once more naming each item, and if
that answer is still unclear nothing runs. Only approved actions run, through the tool
itself (issue_refund checks the policy again), and code reports what each tool really
returned. Nothing that needs a yes runs before the answer.

To make another tool wait for a yes, add an Action for it to ACTIONS.
"""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import END
from langgraph.types import Command, interrupt

from cartwise.backend import orders, policy
from cartwise.tools import issue_refund
from cartwise.tools.orders import refund_key

CONFIRM_NODE = "confirm"

# What the model sees in place of the tool result while the action waits.
# It used to say "In your reply, say it is ready for their confirmation", and the
# model turned that into its own "Please let me know if you'd like to proceed" right
# before Cartwise's question, so the customer was asked twice.
WAITING_NOTE = (
    "Not done yet: Cartwise itself asks the customer about this right after your "
    "reply, and reports the result after they answer. Nothing has happened yet, so "
    "don't say it is started, initiated, prepared, in progress or done, don't "
    "mention the confirmation, and don't ask whether to go ahead. Don't say it is "
    "done. Just answer the rest of the request, for example whether the order is "
    "eligible."
)

# Sentences in which the model asks for the confirmation itself. Only an agent's
# reply with steps waiting is cleaned, and only these asks are removed: a question
# like "Which order do you mean?" stays.
OWN_ASKS = [
    re.compile(p)
    for p in (
        (
            r"\b(let me know|tell me) (if|whether|when) you('d| would) like (me )?to "
            r"(proceed|go ahead|continue|confirm)"
        ),
        r"\b(would|do) you (like|want) (me )?to (proceed|go ahead|continue|confirm)",
        r"\b(shall|should) i (proceed|go ahead|continue)",
        r"\bplease confirm\b",
        r"\b(can|could) you (please )?confirm\b",
        r"\bconfirm (if|whether|that|when) you\b",
        r"\bonce you (confirm|approve|say yes)\b",
        r"\b(ready|waiting) for your (confirmation|approval|go-ahead|yes)\b",
        r"\b(needs|requires|awaits|awaiting) your (confirmation|approval)\b",
    )
]
# A sentence ends at . ! or ? followed by a space, so "$45.00" stays whole.
# Sentences in which the model says it started a step that only waits: "I've
# initiated the refund process" comes before a question whose no refunds nothing.
OWN_CLAIMS = [
    re.compile(p)
    for p in (
        (
            r"\b(i('ve| have)|i) (initiated|started|begun|kicked off|submitted|processed|"
            r"prepared|set up|queued|arranged)\b"
        ),
        (
            r"\b(initiated|started|begun|submitted|processing|prepared|queued) (the|a|your) "
            r"(refund|return)"
        ),
        (
            r"\b(refund|return)( process| request)? (is|has been|was) (initiated|started|"
            r"begun|submitted|processed|prepared|queued|underway|under way|in progress|ready|"
            r"set up)"
        ),
        r"\b(refund|return) is (being|now being) (processed|prepared)",
    )
]

SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def _asks_itself(sentence: str) -> bool:
    text = sentence.lower().replace("\u2019", "'")
    return any(p.search(text) for p in (*OWN_ASKS, *OWN_CLAIMS))


def without_own_asks(text: str) -> str:
    """The reply with every sentence that asks for the confirmation, or says the
    waiting step already started, taken out.

    Cartwise's own question follows the reply, so a model's "Please confirm" or
    "Let me know if you'd like to proceed" would ask the customer twice, and "I've
    initiated the refund" claims what hasn't happened. The prompt and WAITING_NOTE
    tell the model not to; this makes sure, in code.
    """
    lines = []
    for line in text.split("\n"):
        kept = [
            s for s in SENTENCE_END.split(line) if s.strip() and not _asks_itself(s)
        ]
        lines.append(" ".join(kept).rstrip())
    cleaned = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def clean_reply(message, waiting: list[dict]):
    """For an agent's final reply while steps wait for a yes: drop its own asks.

    Returns the message to store, keeping its id so it replaces the original.
    """
    if (
        not waiting
        or getattr(message, "tool_calls", None)
        or not isinstance(message.content, str)
    ):
        return message
    cleaned = without_own_asks(message.content)
    if cleaned == message.content:
        return message
    return message.model_copy(update={"content": cleaned})


YES_WORDS = {
    "y",
    "yes",
    "yeah",
    "yep",
    "sure",
    "ok",
    "okay",
    "confirm",
    "go ahead",
    "do it",
}
NO_WORDS = {"n", "no", "nope", "none", "neither", "cancel", "don't", "dont", "not"}
ALL_WORDS = {"both", "all"}


@dataclass(frozen=True)
class Action:
    """A tool that needs the customer's yes, and how to talk about one call of it."""

    tool: object  # the LangChain tool to run once approved
    needs_yes: Callable[[dict], bool]  # False: run now, the tool refuses it anyway
    describe: Callable[[dict], str]  # "refund order 1002 (blue hoodie, ...)"
    names: Callable[[dict], list[str]]  # words that pick it out in an answer
    done_line: Callable[[dict, dict], str]  # from the args and the tool's result
    declined_line: Callable[[dict], str]
    # The idempotency key, made when the call is put aside and saved with it, so
    # every run of the approved call (retries, a resume after a crash) reuses it.
    key: Callable[[dict], str] | None = None


def _order(args) -> orders.Order | None:
    return orders.get_order(str(args.get("order_id", "")))


def _order_details(order: orders.Order) -> str:
    """Item, size, price and date, all from the store's record, never the model."""
    details = [f"{order.color} {order.item}"]
    if order.size:
        details.append(f"size {order.size}")
    details.append(f"${order.price:.2f}")
    details.append(
        f"ordered {order.order_date:%b} {order.order_date.day}, {order.order_date.year}"
    )
    return ", ".join(details)


def _refund_needs_yes(args) -> bool:
    """Only ask when a yes would actually move money. An unknown, ineligible or
    already refunded order is refused by issue_refund itself."""
    order = _order(args)
    return order is not None and policy.check_return(order)[0]


def _refund_done(args, result) -> str:
    order = _order(args)
    name = (
        f"order {result.get('order_id')} ({order.color} {order.item})"
        if order
        else "the order"
    )
    if result.get("refunded"):
        return f"Done: {name} is refunded, ${order.price:.2f}."
    if result.get("status") == "unknown":
        # Never claim it went through, and never say it failed: nobody knows yet.
        return (
            f"I couldn't confirm the refund of {name}: the payment service didn't "
            "answer. It won't be paid twice, so you can ask again in a few minutes "
            "and I'll check whether it went through."
        )
    return f"{name[0].upper()}{name[1:]} was not refunded: {result.get('reason')}"


def _refund_declined(args) -> str:
    order = _order(args)
    return f"Order {order.order_id} ({order.color} {order.item}) was not refunded."


ACTIONS: dict[str, Action] = {
    "issue_refund": Action(
        tool=issue_refund,
        needs_yes=_refund_needs_yes,
        describe=lambda args: (
            f"refund order {_order(args).order_id} ({_order_details(_order(args))})"
        ),
        names=lambda args: [_order(args).order_id, _order(args).item],
        done_line=_refund_done,
        declined_line=_refund_declined,
        key=lambda args: refund_key(str(args.get("order_id", ""))),
    ),
}


def confirmation_question(order: orders.Order) -> str:
    """The question for a lone refund, as the customer sees it."""
    return f"Refund order {order.order_id} ({_order_details(order)})?"


def question(waiting: list[dict]) -> str:
    """One question naming every action, so the answer can name the item."""
    labels = [w["label"] for w in waiting]
    if len(labels) == 1:
        return f"{labels[0][0].upper()}{labels[0][1:]}?"
    last = "or both" if len(labels) == 2 else "or all of them"
    text = ", ".join(labels) + f", {last}?"
    return text[0].upper() + text[1:]


def ask_again(waiting: list[dict]) -> str:
    """After a bare yes to several: never guess which, ask once more."""
    names = [w["label"].split(" (")[0] for w in waiting]
    both = "both" if len(names) == 2 else "all of them"
    return f"Which should I go ahead with: {', '.join(names)}, {both}, or none?"


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9'-]+", text.lower()))


def read_answer(answer, waiting: list[dict]) -> list[str] | None:
    """Which actions the answer approves, by id. None means it can't be told.

    True approves a lone action. A list of ids approves those (for a future button
    UI). A string is read by these rules, and anything unclear is None, never a yes.
    """
    ids = [w["id"] for w in waiting]
    if answer is True:
        return ids if len(ids) == 1 else None
    if answer is False or answer is None:
        return []
    if isinstance(answer, list):
        return [i for i in ids if i in answer]
    if not isinstance(answer, str):
        return []

    text = answer.strip().lower()
    if not text:
        return []
    words = _words(text)
    named = _named(words, waiting)
    if named is None:
        return None  # a name that fits more than one action
    says_no, says_all = words & NO_WORDS, words & ALL_WORDS
    if says_all:
        return None if says_no else ids  # "not both" can't be told
    if named:
        # "the hoodie, not the jeans" or "no to the hoodie": unclear, so ask again.
        return None if says_no else named
    if says_no:
        return []
    if words <= YES_WORDS | {"please", "go", "ahead", "do", "it"}:
        return ids if len(ids) == 1 else None  # a bare yes to several is not a pick
    return None


def _named(words: set[str], waiting: list[dict]) -> list[str] | None:
    """Ids of the actions the answer names. None if a name fits several."""
    picked = []
    for w in waiting:
        hits = [n for n in w["names"] if n.lower() in words]
        for name in hits:
            others = [o for o in waiting if o is not w and name in o["names"]]
            if others:
                return None
        if hits:
            picked.append(w["id"])
    return picked


def hold_node(tools: list, after: str):
    """For an agent with tools in ACTIONS: put those calls aside, run the rest.

    Every tool call in the model's message gets an answer here, so the agent's own
    tool node never sees a call that needs a yes.
    """
    by_name = {t.name: t for t in tools}

    def hold(state) -> Command:
        ai_message = state["messages"][-1]
        waiting = list(state.get("awaiting") or [])
        results = []
        for call in ai_message.tool_calls:
            action = ACTIONS.get(call["name"])
            if action is not None and action.needs_yes(call["args"]):
                same = [
                    w
                    for w in waiting
                    if (w["tool"], w["args"]) == (call["name"], call["args"])
                ]
                if not same:  # a model that asks twice still gets one question
                    waiting.append(
                        {
                            "id": call["id"],
                            "tool": call["name"],
                            "args": call["args"],
                            "label": action.describe(call["args"]),
                            "names": action.names(call["args"]),
                            "key": action.key(call["args"]) if action.key else None,
                        }
                    )
                content = {"waiting_for_customer": True, "note": WAITING_NOTE}
                results.append(
                    ToolMessage(
                        json.dumps(content), tool_call_id=call["id"], name=call["name"]
                    )
                )
            elif call["name"] in by_name:
                results.append(
                    by_name[call["name"]].invoke({**call, "type": "tool_call"})
                )
            else:
                error = f"Error: {call['name']} is not a valid tool for this agent."
                results.append(
                    ToolMessage(
                        error,
                        tool_call_id=call["id"],
                        name=call["name"],
                        status="error",
                    )
                )
        return Command(goto=after, update={"messages": results, "awaiting": waiting})

    return hold


def needs_hold(state) -> bool:
    return any(call["name"] in ACTIONS for call in state["messages"][-1].tool_calls)


def reply_so_far(messages) -> str:
    """What the agents answered since the customer's latest message.

    An agent's reply can be empty once its own asks are taken out, so this joins
    every non-empty reply instead of taking the last message.
    """
    since = 0
    for i, message in enumerate(messages):
        if isinstance(message, HumanMessage):
            since = i + 1
    texts = [
        m.text.strip()
        for m in messages[since:]
        if isinstance(m, AIMessage) and not m.tool_calls and m.text.strip()
    ]
    return "\n\n".join(texts)


def confirm(state) -> Command:
    """Ask once about every waiting action, then run only what was approved.

    LangGraph runs this node again from the top on each resume, and each interrupt()
    returns the answer it was given, so nothing here changes state before the answers.
    """
    waiting = state.get("awaiting") or []
    reply = reply_so_far(state["messages"])
    pause = {
        "question": question(waiting),
        "reply": reply,
        "actions": [
            {k: w[k] for k in ("id", "tool", "args", "label")} for w in waiting
        ],
    }
    approved = read_answer(interrupt(pause), waiting)
    if approved is None:
        again = {**pause, "question": ask_again(waiting), "reply": "", "again": True}
        approved = read_answer(interrupt(again), waiting) or []

    lines, declined = [], False
    for w in waiting:
        action = ACTIONS[w["tool"]]
        if w["id"] in approved:
            args = (
                {**w["args"], "idempotency_key": w["key"]}
                if w.get("key")
                else w["args"]
            )
            result = action.tool.invoke(args)
            lines.append(action.done_line(w["args"], result))
        else:
            lines.append(action.declined_line(w["args"]))
            declined = True
    if declined:
        lines.append("If you change your mind, just ask again.")
    return Command(
        goto=END, update={"messages": [AIMessage(" ".join(lines))], "awaiting": []}
    )
