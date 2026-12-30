"""Order tools. Docstrings are the descriptions the model sees."""

from dataclasses import asdict

from langchain_core.tools import tool

from cartwise.backend import orders, policy


def _to_dict(order: orders.Order) -> dict:
    return {**asdict(order), "order_date": order.order_date.isoformat()}


@tool
def lookup_order(
    order_id: str | None = None,
    item: str | None = None,
    color: str | None = None,
) -> dict:
    """Look up the customer's orders by order ID, or by item and/or color.

    Returns every match, so more than one order can come back. With no
    arguments it returns all of the customer's orders.
    """
    if order_id:
        order = orders.get_order(order_id)
        matches = [order] if order else []
    else:
        matches = orders.find_orders(item=item, color=color)
    return {"orders": [_to_dict(order) for order in matches]}


@tool
def check_return_policy(order_id: str) -> dict:
    """Check whether an order can be returned, and why. Does not change anything."""
    order = orders.get_order(order_id)
    if order is None:
        return {"order_id": order_id, "eligible": False, "reason": "Order not found."}
    eligible, reason = policy.check_return(order)
    return {"order_id": order_id, "eligible": eligible, "reason": reason}


@tool
def issue_refund(order_id: str) -> dict:
    """Refund one order. Call it as soon as the customer asks to refund a specific order.

    It doesn't run right away: the customer is asked to confirm it first, and only
    a yes runs it. The refund is refused if the return policy does not allow it.
    """
    # Checked here as well, so a refund never depends on the model's judgment.
    order = orders.get_order(order_id)
    if order is None:
        return {"order_id": order_id, "refunded": False, "reason": "Order not found."}
    eligible, reason = policy.check_return(order)
    if eligible:
        orders.mark_refunded(order_id)
    return {"order_id": order_id, "refunded": eligible, "reason": reason}
