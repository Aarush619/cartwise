"""In-memory orders for a single fake customer."""

from dataclasses import dataclass, replace
from datetime import date

# The fake store's clock. Fixed so return windows never drift under the tests.
TODAY = date(2026, 12, 21)


@dataclass(frozen=True)
class Order:
    order_id: str
    item: str
    color: str
    category: str  # key into the return rules table
    order_date: date
    status: str  # "in_transit", "delivered" or "refunded"
    price: float  # what the customer paid, in dollars
    size: str | None = None  # None for items without a size


_SEED = (
    Order("1001", "t-shirt", "white", "apparel", date(2026, 12, 1), "delivered", 18.00, "M"),
    # Two blue items in the same week: "the blue one" is ambiguous on purpose.
    Order("1002", "hoodie", "blue", "apparel", date(2026, 12, 15), "delivered", 45.00, "L"),
    Order("1003", "jeans", "blue", "apparel", date(2026, 12, 17), "delivered", 60.00, "32"),
    Order("1004", "headphones", "black", "electronics", date(2026, 11, 20), "delivered", 120.00),
    Order("1005", "sneakers", "red", "footwear", date(2026, 12, 19), "in_transit", 85.00, "9"),
    Order("1006", "gift card", "gold", "gift_card", date(2026, 12, 10), "delivered", 50.00),
)

_orders: dict[str, Order] = {}


def reset() -> None:
    """Restore the original orders."""
    _orders.clear()
    _orders.update({order.order_id: order for order in _SEED})


def get_order(order_id: str) -> Order | None:
    return _orders.get(order_id)


def find_orders(item: str | None = None, color: str | None = None) -> list[Order]:
    """Return orders matching every given filter (case-insensitive), oldest first."""
    matches = [
        order
        for order in _orders.values()
        if (not item or item.strip().lower() in order.item)
        and (not color or color.strip().lower() == order.color)
    ]
    return sorted(matches, key=lambda order: order.order_date)


def mark_refunded(order_id: str) -> Order:
    order = replace(_orders[order_id], status="refunded")
    _orders[order_id] = order
    return order


reset()
