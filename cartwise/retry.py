"""Bounded retries with exponential backoff, for failures worth another try.

Only safe for calls that can't do the work twice, like a refund with an idempotency
key. Anything else gets one try.
"""

import time

from cartwise.backend.faults import Transient

ATTEMPTS = 3
BASE_DELAY = 0.5  # seconds: waits 0.5, then 1.0
sleep = time.sleep  # tests swap this out so they don't wait


class RetriesExhausted(Exception):
    def __init__(self, attempts: int, last: Exception):
        super().__init__(f"gave up after {attempts} tries: {last}")
        self.attempts = attempts
        self.last = last


def with_retries(call, *, attempts: int = ATTEMPTS, base_delay: float = BASE_DELAY):
    """Run call(), retrying a Transient failure. Any other error goes straight up."""
    for attempt in range(attempts):
        try:
            return call()
        except Transient as err:
            if attempt == attempts - 1:
                raise RetriesExhausted(attempts, err) from err
            sleep(base_delay * 2**attempt)
    raise AssertionError("unreachable")
