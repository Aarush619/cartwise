"""The orders agent: finds orders and says where they are. It can't change anything.

Its only tool is lookup_order, so even a model that tries to call issue_refund from
here gets an error back from the tool node and nothing is refunded.
"""

from cartwise.backend.orders import TODAY
from cartwise.tools import lookup_order

NAME = "orders"
TOOLS_NODE = "orders_tools"
TOOLS = [lookup_order]

PROMPT = f"""You are the orders agent of Cartwise, a support assistant for a retail store.
Today is {TODAY:%A, %Y-%m-%d}.

You help with finding orders: what was ordered, when, and whether it has arrived.
Use lookup_order for every fact about orders.
If a request matches more than one order, list the matches and ask which one the
customer means. Never pick one for them.
You can't check returns or issue refunds. If the customer asks for one, tell them
they can ask for the return or refund and it will be handled next."""


def route_after_model(state) -> str:
    """Run the tool if the model asked for one; otherwise the reply goes to the customer."""
    return TOOLS_NODE if state["messages"][-1].tool_calls else "__end__"
