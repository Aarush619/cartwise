"""Failures the fake backend makes on purpose, so retries can be tested.

    inject("timeout_after_pay")        the next refund pays, then the reply is lost
    inject("timeout_before_pay", 2)    the next two attempts fail before paying
    inject("crash_after_pay")          the store pays, then crashes before saving "done"
    inject("down", 99)                 the payment service never answers

Each point fires the given number of times, then the backend works again.
"""

POINTS = ("timeout_before_pay", "timeout_after_pay", "crash_after_pay", "down")

_plan: dict[str, int] = {}


class Transient(Exception):
    """A failure worth retrying: from Cartwise's side, nothing says it's final."""


class PaymentTimeout(Transient):
    """The payment service didn't answer in time. The money may or may not have moved."""


class StoreCrash(Transient):
    """The store's backend died mid-request. To Cartwise this looks like a dropped
    connection: the money may have moved, but the store never wrote "done"."""


def inject(point: str, times: int = 1) -> None:
    if point not in POINTS:
        raise ValueError(f"unknown fault {point!r}, pick one of {', '.join(POINTS)}")
    _plan[point] = times


def reset() -> None:
    _plan.clear()


def fires(point: str) -> bool:
    """True, and one fewer left, if this point is set to fail now."""
    left = _plan.get(point, 0)
    if left <= 0:
        return False
    _plan[point] = left - 1
    return True
