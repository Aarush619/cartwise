"""The returns agent: return policy checks and refunds, with the customer's yes.

    returns -> (no tool calls) -> done
            -> (lookup / policy) -> returns_tools -> returns
            -> (issue_refund) -> hold -> returns

The customer's yes is enforced by the graph, not by the prompt. issue_refund is in
cartwise.approvals.ACTIONS, so the hold node never runs it: it puts the call aside
and tells the model the customer will be asked. The question comes at the end of
the whole reply (see cartwise/approvals.py), and only an approved refund runs.
A model that skips check_return_policy, or forgets to ask, still cannot refund
anything without that yes. issue_refund also checks the policy itself.
"""

from langgraph.graph import END

from cartwise.approvals import confirmation_question, needs_hold  # noqa: F401
from cartwise.backend.orders import TODAY
from cartwise.tools import check_return_policy, issue_refund, lookup_order

NAME = "returns"
HOLD_NODE = "hold"
TOOLS_NODE = "returns_tools"
TOOLS = [lookup_order, check_return_policy, issue_refund]
REFUND = "issue_refund"

PROMPT = f"""You are the returns agent of Cartwise, a support assistant for a retail store.
Today is {TODAY:%A, %Y-%m-%d}.

Use the tools for every fact about orders, returns and refunds.
If a request matches more than one order, list the matches and ask which one the
customer means. Never pick one for them.
Before issuing a refund, check the return policy for that order. When the customer
has asked for a refund of one specific order and the policy says it is eligible, call
issue_refund in the same turn, without replying to the customer first, once for every
order they asked to refund. Calling issue_refund is what puts the confirmation question
to the customer, at the end of the reply, and nothing is refunded until they say yes
there. So don't mention that confirmation or ask whether to go ahead: Cartwise's own
question follows your reply. Until the customer answers that question nothing has
happened, so never say a refund is started, initiated, prepared, ready, in progress
or done. Never say it is done.
If a tool returns "refunded": false, say the refund did not go through and why."""


def route_after_model(state) -> str:
    """Steps that need a yes go to the hold node; every other tool call goes straight on."""
    tool_calls = state["messages"][-1].tool_calls
    if not tool_calls:
        return END
    if needs_hold(state):
        return HOLD_NODE
    return TOOLS_NODE
