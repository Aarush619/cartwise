"""Return rules: a small table plus the check that applies it."""

from datetime import date

from cartwise.backend.orders import TODAY, Order

# Days after the order date an item can be returned. None means final sale.
RETURN_WINDOW_DAYS: dict[str, int | None] = {
    "apparel": 30,
    "footwear": 30,
    "electronics": 15,
    "gift_card": None,
}


def check_return(order: Order, today: date = TODAY) -> tuple[bool, str]:
    """Return (eligible, reason)."""
    if order.status == "refunded":
        return False, "This order has already been refunded."
    if order.status != "delivered":
        return False, "This order has not been delivered yet."

    window = RETURN_WINDOW_DAYS[order.category]
    if window is None:
        return False, "This item is final sale and cannot be returned."

    age = (today - order.order_date).days
    if age > window:
        return False, f"Ordered {age} days ago, past the {window}-day return window."
    return True, f"Ordered {age} days ago, within the {window}-day return window."
