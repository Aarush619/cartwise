import pytest

from cartwise import retry
from cartwise.backend import faults, orders, payments, refunds


@pytest.fixture(autouse=True)
def fresh_orders():
    """Refunds change shared state, so every test starts from the seed orders,
    an empty ledger, no payments and no failures planned."""
    orders.reset()
    payments.reset()
    refunds.reset()
    faults.reset()


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    """Retries back off for real; in tests they only record how long they'd wait."""
    waits = []
    monkeypatch.setattr(retry, "sleep", waits.append)
    return waits
