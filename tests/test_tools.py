import pytest

from cartwise.backend import orders
from cartwise.tools import check_return_policy, issue_refund, lookup_order


def test_lookup_by_id():
    result = lookup_order.invoke({"order_id": "1002"})
    assert result == {
        "orders": [
            {
                "order_id": "1002",
                "item": "hoodie",
                "color": "blue",
                "category": "apparel",
                "order_date": "2026-12-15",
                "status": "delivered",
                "price": 45.00,
                "size": "L",
            }
        ]
    }


def test_lookup_returns_every_match():
    found = lookup_order.invoke({"color": "blue"})["orders"]
    assert [order["order_id"] for order in found] == ["1002", "1003"]


def test_lookup_unknown_order():
    assert lookup_order.invoke({"order_id": "9999"}) == {"orders": []}


def test_policy_check_allows_return_without_changing_the_order():
    assert check_return_policy.invoke({"order_id": "1002"})["eligible"] is True
    assert orders.get_order("1002").status == "delivered"


INELIGIBLE = [
    ("1004", "15-day"),
    ("1005", "not been delivered"),
    ("1006", "final sale"),
    ("9999", "not found"),
]


@pytest.mark.parametrize("order_id, reason", INELIGIBLE)
def test_policy_check_and_refund_agree_on_refusals(order_id, reason):
    before = orders.get_order(order_id)

    check = check_return_policy.invoke({"order_id": order_id})
    assert check["eligible"] is False
    assert reason in check["reason"]

    refund = issue_refund.invoke({"order_id": order_id})
    assert refund["refunded"] is False
    assert refund["reason"] == check["reason"]
    assert orders.get_order(order_id) == before


def test_refund_works_only_once():
    assert issue_refund.invoke({"order_id": "1003"})["refunded"] is True
    assert orders.get_order("1003").status == "refunded"

    again = issue_refund.invoke({"order_id": "1003"})
    assert again["refunded"] is False
    assert "already been refunded" in again["reason"]
