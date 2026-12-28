import pytest

from cartwise.backend import orders


@pytest.fixture(autouse=True)
def fresh_orders():
    """Refunds change shared state, so every test starts from the seed orders."""
    orders.reset()
