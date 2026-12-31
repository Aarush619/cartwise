"""Order tools. Docstrings are the descriptions the model sees."""

from dataclasses import asdict
from typing import Annotated

from langchain_core.tools import InjectedToolArg, tool

from cartwise.backend import orders, policy, refunds
from cartwise.retry import RetriesExhausted, with_retries

UNKNOWN_REASON = (
    "The payment service didn't answer after {tries} tries, so the refund can't be "
    "confirmed yet. It will never be paid twice: asking again checks first."
)


def refund_key(order_id: str) -> str:
    """The idempotency key for an order's refund. One per order, never random: an
    order is refunded at most once, so every try, retry or repeat of that refund,
    in any turn, must carry the same key."""
    return f"refund-{order_id}"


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
def issue_refund(
    order_id: str,
    idempotency_key: Annotated[str | None, InjectedToolArg] = None,
) -> dict:
    """Refund one order. Call it as soon as the customer asks to refund a specific order.

    It doesn't run right away: the customer is asked to confirm it first, and only
    a yes runs it. The refund is refused if the return policy does not allow it.
    """
    # idempotency_key is set by code (cartwise/approvals.py), never by the model:
    # InjectedToolArg keeps it out of the schema the model sees.
    key = idempotency_key or refund_key(order_id)
    if idempotency_key and refunds.status(key) == "done":
        # The same approved refund, run again (e.g. a rerun after Cartwise crashed
        # mid-reply). It went through, so say so; the policy would say "already
        # refunded" and the customer would hear that it failed.
        return {
            "order_id": order_id,
            "refunded": True,
            "status": "done",
            "tries": 0,
            "reason": "Already refunded on an earlier try; nothing was paid again.",
        }

    # Checked here as well, so a refund never depends on the model's judgment.
    order = orders.get_order(order_id)
    if order is None:
        return {"order_id": order_id, "refunded": False, "reason": "Order not found."}
    eligible, reason = policy.check_return(order)
    if not eligible:
        return {"order_id": order_id, "refunded": False, "reason": reason}

    tries = 0

    def attempt():
        nonlocal tries
        tries += 1
        return refunds.issue(order_id, key)

    try:
        attempt_result = with_retries(attempt)
    except RetriesExhausted as err:
        return {
            "order_id": order_id,
            "refunded": False,
            "status": "unknown",
            "tries": err.attempts,
            "reason": UNKNOWN_REASON.format(tries=err.attempts),
        }
    return {
        "order_id": order_id,
        "refunded": True,
        "status": attempt_result.status,
        "tries": tries,
        "reason": reason,
    }
