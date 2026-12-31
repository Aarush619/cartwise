"""A fake payment provider: the final word on whether money moved.

Like Stripe, it takes an idempotency key. A second refund with a key it has seen
returns the first refund and moves no money. The store's own ledger
(cartwise/backend/refunds.py) can be wrong after a crash, so this is what it asks.

Tests can turn keys off (honors_keys = False) to prove the store's ledger alone
still pays once, and can hook before_pay to hold a payment mid-flight.
"""

import threading
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Refund:
    key: str
    order_id: str
    amount: float


_lock = threading.Lock()
_paid: list[Refund] = []  # every time money actually moved
honors_keys = True
before_pay: Callable[[str], None] | None = None  # test hook, called with the key


def reset() -> None:
    global honors_keys, before_pay
    with _lock:
        _paid.clear()
    honors_keys = True
    before_pay = None


def refund(key: str, order_id: str, amount: float) -> Refund:
    """Send money back. With a key already used, return that refund instead."""
    if before_pay is not None:
        before_pay(key)
    with _lock:
        if honors_keys:
            for done in _paid:
                if done.key == key:
                    return done
        made = Refund(key, order_id, amount)
        _paid.append(made)
        return made


def find(key: str) -> Refund | None:
    """Did a refund with this key go through? Asked after a crash or a lost reply."""
    with _lock:
        return next((done for done in _paid if done.key == key), None)


def paid_for(order_id: str) -> list[Refund]:
    """Every refund that moved money for an order. Tests check it has one entry."""
    with _lock:
        return [done for done in _paid if done.order_id == order_id]
