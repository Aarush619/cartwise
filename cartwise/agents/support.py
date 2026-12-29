"""The support agent: a model node, a tool node, and an approval step before refunds.

    START -> model -> (no tool calls) -> END
                   -> (lookup / policy) -> tools -> model
                   -> (issue_refund) -> approve -> yes -> tools -> model
                                                -> no  -> model

The customer's yes is enforced by the graph, not by the prompt: issue_refund can
only reach the tool node through the approve node, which pauses the run with
interrupt() and waits. A model that skips check_return_policy, or forgets to ask,
still cannot refund anything without that yes.
"""

import json

from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, ToolMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, interrupt

from cartwise.backend import orders, policy
from cartwise.backend.orders import TODAY
from cartwise.llm_failover import FailoverModel, models_from_env
from cartwise.tools import ALL_TOOLS

SYSTEM_PROMPT = f"""You are Cartwise, a support assistant for a retail store.
Today is {TODAY:%A, %Y-%m-%d}.

Use the tools for every fact about orders, returns and refunds.
If a request matches more than one order, list the matches and ask which one the
customer means. Never pick one for them.
Before issuing a refund, check the return policy for that order. When the customer
has asked for a refund of one specific order and the policy says it is eligible, call
issue_refund in the same turn, without replying to the customer first. Calling
issue_refund is what shows them the confirmation question, and nothing is refunded
until they say yes there, so don't ask for that confirmation yourself.
Report what the tool returned: if "refunded" is false, say the refund did not go
through and why. If the customer said no to the confirmation, accept that and don't
ask them to confirm again."""

REFUND = "issue_refund"

# What the model sees after a no. It says what happened and what to do next, so the
# model tells the customer the refund wasn't made instead of asking them to type a yes.
DECLINED_REASON = (
    "The customer said no when asked to confirm, so no refund was made. "
    "Tell them plainly that the order was not refunded. Don't ask them to confirm "
    "again; if they change their mind, they can ask for the refund again."
)


def make_model(name: str):
    """Build one candidate model with the tools bound."""
    return init_chat_model(name).bind_tools(ALL_TOOLS)


def needs_approval(order_id: str) -> bool:
    """Only ask when a yes would actually move money.

    An unknown, ineligible or already refunded order is refused by issue_refund
    itself, so asking the customer first would only confuse them.
    """
    order = orders.get_order(order_id)
    return order is not None and policy.check_return(order)[0]


def confirmation_question(order: orders.Order) -> str:
    """The question shown at the pause, built only from the store's own record.

    The model only supplies the order ID. Item, size, price and date come from the
    store, so a made-up or wrong ID shows what that order really is, and two
    similar orders (say, two blue hoodies) can be told apart.
    """
    details = [f"{order.color} {order.item}"]
    if order.size:
        details.append(f"size {order.size}")
    details.append(f"${order.price:.2f}")
    details.append(f"ordered {order.order_date:%b} {order.order_date.day}, {order.order_date.year}")
    return f"Refund order {order.order_id} ({', '.join(details)})?"


def approve_refunds(state: MessagesState) -> Command:
    """Pause before any refund the customer hasn't approved yet.

    interrupt() saves the run in the checkpointer and stops. The caller shows the
    question, then resumes with Command(resume=True) for yes or False for no.
    When the run resumes, LangGraph runs this node again from the top and each
    interrupt() returns the answer it was given, so this node must not change
    anything itself. Only a literal True counts as a yes.
    """
    ai_message = state["messages"][-1]
    declined = []
    for call in ai_message.tool_calls:
        order_id = str(call["args"].get("order_id", ""))
        if call["name"] != REFUND or not needs_approval(order_id):
            continue
        order = orders.get_order(order_id)
        answer = interrupt(
            {
                "order_id": order.order_id,
                "item": order.item,
                "color": order.color,
                "size": order.size,
                "price": order.price,
                "order_date": order.order_date.isoformat(),
                "question": confirmation_question(order),
            }
        )
        if answer is not True:
            declined.append(call)

    if not declined:
        return Command(goto="tools")

    # Every tool call in this message gets an answer, so none of them runs.
    # The model then sees refunded: false and can tell the customer.
    results = []
    for call in ai_message.tool_calls:
        if call in declined:
            content = {
                "order_id": call["args"].get("order_id"),
                "refunded": False,
                "reason": DECLINED_REASON,
            }
        else:
            content = {
                "skipped": True,
                "reason": "Not run, because a refund in the same step was declined.",
            }
        results.append(
            ToolMessage(json.dumps(content), tool_call_id=call["id"], name=call["name"])
        )
    return Command(goto="model", update={"messages": results})


def route_after_model(state: MessagesState) -> str:
    """Refunds go through the approval step; every other tool call goes straight on."""
    tool_calls = state["messages"][-1].tool_calls
    if not tool_calls:
        return END
    if any(call["name"] == REFUND for call in tool_calls):
        return "approve"
    return "tools"


def build_agent(model=None, checkpointer=None):
    """Compile the graph.

    model is anything with invoke(messages) that already knows the tools. By default
    it is the failover list. The approval pause needs a checkpointer to save the
    paused run; without one, a refund stops at the pause and can't be resumed, so
    nothing is refunded.
    """
    model = model or FailoverModel(models_from_env(), make_model)

    def call_model(state: MessagesState) -> dict:
        messages = [SystemMessage(SYSTEM_PROMPT), *state["messages"]]
        return {"messages": [model.invoke(messages)]}

    graph = StateGraph(MessagesState)
    graph.add_node("model", call_model)
    graph.add_node("approve", approve_refunds, destinations=("tools", "model"))
    graph.add_node("tools", ToolNode(ALL_TOOLS))
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", route_after_model, ["approve", "tools", END])
    graph.add_edge("tools", "model")
    return graph.compile(checkpointer=checkpointer)
