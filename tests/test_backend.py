from dataclasses import replace
from datetime import timedelta

import pytest

from cartwise.backend import orders, policy


def ids(found):
    return [order.order_id for order in found]


def test_get_order():
    assert orders.get_order("1001").item == "t-shirt"
    assert orders.get_order("9999") is None


def test_two_blue_items_were_ordered_in_the_same_week():
    hoodie, jeans = orders.find_orders(color="blue")
    assert ids([hoodie, jeans]) == ["1002", "1003"]
    assert hoodie.order_date.isocalendar()[:2] == jeans.order_date.isocalendar()[:2]


def test_find_orders_ignores_case_and_combines_filters():
    assert ids(orders.find_orders(item="Hoodie", color="BLUE")) == ["1002"]
    assert orders.find_orders(item="hoodie", color="red") == []


def test_mark_refunded_and_reset():
    orders.mark_refunded("1002")
    assert orders.get_order("1002").status == "refunded"
    assert orders.get_order("1003").status == "delivered"
    orders.reset()
    assert orders.get_order("1002").status == "delivered"


def test_every_order_category_has_a_return_rule():
    assert {o.category for o in orders.find_orders()} <= policy.RETURN_WINDOW_DAYS.keys()


@pytest.mark.parametrize("age, eligible", [(0, True), (30, True), (31, False)])
def test_return_window_boundary(age, eligible):
    order = replace(
        orders.get_order("1001"), order_date=orders.TODAY - timedelta(days=age)
    )
    assert policy.check_return(order)[0] is eligible
