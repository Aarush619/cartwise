"""The store's refund ledger: pay each refund once, however often it is asked.

Every refund comes with an idempotency key ("refund-1002"). One attempt goes:

    1. claim the key, atomically: no entry -> write "pending" and own it
    2. pay through the payment provider, passing the same key
    3. write "done" and mark the order refunded

A repeat of the same key, from a retry, a duplicate call or a crash recovery:

    "done"                    -> nothing paid, report the refund as done
    "pending", attempt live   -> another attempt is paying right now: don't pay,
                                 say it is in progress (the caller retries later)
    "pending", attempt dead   -> it died after step 1, maybe after paying. Ask the
                                 provider: found -> finish step 3; not found -> pay

The provider is the final word because this ledger can be wrong: the store can pay
and crash before step 3. The provider also dedups by key, so even a ledger that
forgot everything can't pay twice.
"""

import threading
from dataclasses import dataclass

from cartwise.backend import faults, orders, payments


@dataclass
class _Entry:
    order_id: str
    status: str  # "pending" or "done"
    live: bool  # an attempt is working on it right now


@dataclass(frozen=True)
class Outcome:
    status: str  # "done" or "in_progress"
    already: bool = False  # True: this call found it done and paid nothing


class InProgress(faults.Transient):
    """Another attempt with the same key is paying right now."""


_lock = threading.Lock()
_ledger: dict[str, _Entry] = {}
_tries: dict[str, int] = {}  # attempts per key, for reports


def reset() -> None:
    with _lock:
        _ledger.clear()
        _tries.clear()


def report() -> list[tuple[str, str, str, int]]:
    """(key, order id, status, attempts) for every refund tried, oldest first."""
    with _lock:
        return [(k, e.order_id, e.status, _tries.get(k, 0)) for k, e in _ledger.items()]


def status(key: str) -> str | None:
    with _lock:
        entry = _ledger.get(key)
        return entry.status if entry else None


def issue(order_id: str, key: str) -> Outcome:
    """One attempt at the refund for this key. Raises a faults.Transient on a
    failure worth retrying, with the ledger left so a retry can't pay twice."""
    with _lock:  # step 1, atomic: two attempts can't both own the key
        _tries[key] = _tries.get(key, 0) + 1
        entry = _ledger.get(key)
        if entry is None:
            _ledger[key] = _Entry(order_id, "pending", live=True)
        elif entry.status == "done":
            return Outcome("done", already=True)
        elif entry.live:
            raise InProgress(f"{key} is being paid by another attempt")
        else:
            entry.live = True  # take over the dead attempt's refund

    try:
        found = _ask_provider(key) if entry is not None else None
        if found is None:
            _pay(order_id, key)
        return _finish(key, already=found is not None)
    finally:
        with _lock:
            if key in _ledger:
                _ledger[key].live = False  # a crash ends the attempt too


def _ask_provider(key: str) -> payments.Refund | None:
    if faults.fires("down"):
        raise faults.PaymentTimeout("the payment service didn't answer")
    return payments.find(key)


def _pay(order_id: str, key: str) -> None:
    if faults.fires("down") or faults.fires("timeout_before_pay"):
        raise faults.PaymentTimeout("the payment service didn't answer")
    payments.refund(key, order_id, orders.get_order(order_id).price)
    if faults.fires("timeout_after_pay"):
        raise faults.PaymentTimeout("the payment went through, but the reply was lost")
    if faults.fires("crash_after_pay"):
        raise faults.StoreCrash("the store crashed before saving the refund as done")


def _finish(key: str, already: bool) -> Outcome:
    with _lock:
        entry = _ledger[key]
        if entry.status == "done":
            return Outcome("done", already=True)
        entry.status = "done"
    orders.mark_refunded(entry.order_id)
    return Outcome("done", already=already)
