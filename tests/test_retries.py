"""Tool failures, retries and idempotency: a refund is paid exactly once.

The fake backend fails on purpose (cartwise/backend/faults.py). Every test checks
the payment provider's own record, payments.paid_for(), which counts each time
money actually moved.
"""

import threading

import pytest
from helpers import FakeRouter, cartwise, refund_call, scripted, to
from langchain_core.messages import AIMessage
from langgraph.types import Command

from cartwise import approvals, retry
from cartwise.backend import faults, orders, payments, refunds
from cartwise.retry import RetriesExhausted, with_retries
from cartwise.tools import issue_refund
from cartwise.tools.orders import refund_key

CONFIG = {"configurable": {"thread_id": "test"}}
KEY = "refund-1002"
DONE_HOODIE = "Done: order 1002 (blue hoodie) is refunded, $45.00."


def refund(order_id="1002"):
    """The approved call, as the confirm node makes it."""
    return issue_refund.invoke({"order_id": order_id, "idempotency_key": refund_key(order_id)})


def paid(order_id="1002"):
    return len(payments.paid_for(order_id))


# The key


def test_the_model_never_sees_the_key():
    assert set(issue_refund.tool_call_schema.model_json_schema()["properties"]) == {"order_id"}


def test_one_key_per_order_never_random():
    assert refund_key("1002") == KEY == refund_key("1002")
    assert refund_key("1003") != KEY


def test_the_key_is_made_when_the_refund_is_put_aside_and_saved_with_it():
    agent = cartwise(FakeRouter(to("returns")), returns=scripted(refund_call("1002"), AIMessage("Ready.")))
    agent.invoke({"messages": [("user", "refund my blue hoodie")]}, CONFIG)

    (waiting,) = agent.get_state(CONFIG).values["awaiting"]
    assert waiting["key"] == KEY
    assert paid() == 0  # nothing is paid before the yes


# Failures, each retried to exactly one payment


@pytest.mark.parametrize("fault", ["timeout_after_pay", "crash_after_pay", "timeout_before_pay"])
def test_a_failed_try_is_retried_and_paid_once(fault):
    faults.inject(fault)

    result = refund()

    assert result["refunded"] is True
    assert result["tries"] == 2
    assert paid() == 1
    assert orders.get_order("1002").status == "refunded"
    assert refunds.status(KEY) == "done"


def test_after_a_crash_the_store_asks_the_provider_and_does_not_pay_again():
    # The provider forgets keys here, so only the store's "pending" check stands
    # between a retry and a second payment.
    payments.honors_keys = False
    faults.inject("crash_after_pay")

    refund()

    assert paid() == 1


def test_the_provider_alone_also_stops_a_second_payment():
    # As if the store's ledger were wiped after paying: the key still dedups.
    payments.refund(KEY, "1002", 45.00)
    refunds.reset()

    refund()

    assert paid() == 1


def test_two_failures_in_a_row_take_three_tries(no_waiting):
    faults.inject("timeout_before_pay", times=2)

    result = refund()

    assert result["tries"] == 3
    assert paid() == 1
    assert no_waiting == [0.5, 1.0]  # backs off, doubling


def test_the_same_refund_asked_twice_pays_once():
    payments.honors_keys = False
    refunds.issue("1002", KEY)

    again = refunds.issue("1002", KEY)

    assert again.already is True
    assert paid() == 1


# When retries run out


def test_when_retries_run_out_it_says_it_cant_confirm_and_pays_nothing(no_waiting):
    faults.inject("down", times=99)

    result = refund()

    assert result["refunded"] is False
    assert result["status"] == "unknown"
    assert "never be paid twice" in result["reason"]
    assert paid() == 0
    assert orders.get_order("1002").status == "delivered"
    assert len(no_waiting) == retry.ATTEMPTS - 1


def test_a_refund_that_paid_but_never_answered_is_found_later_not_paid_again():
    # Money moves on the first try, the reply is lost, then the payment service goes
    # down, so the retries can't even ask whether it went through.
    faults.inject("timeout_after_pay")
    faults.inject("down", times=retry.ATTEMPTS - 1)
    first = refund()
    assert first["status"] == "unknown"
    assert paid() == 1
    assert orders.get_order("1002").status == "delivered"  # not marked yet

    # The customer asks again later: same key, so the store finds it at the provider.
    later = refund()

    assert later["refunded"] is True
    assert paid() == 1
    assert orders.get_order("1002").status == "refunded"


def test_after_an_outage_asking_again_pays_once():
    faults.inject("down", times=retry.ATTEMPTS)
    assert refund()["status"] == "unknown"

    assert refund()["refunded"] is True
    assert paid() == 1


# Two at once


def hold_first_payment(monkeypatch):
    """Hold the first payment mid-flight until released."""
    inside, release = threading.Event(), threading.Event()

    def before_pay(key):
        if not inside.is_set():
            inside.set()
            release.wait(5)

    monkeypatch.setattr(payments, "before_pay", before_pay)
    return inside, release


def test_a_duplicate_while_the_first_is_paying_does_not_pay(monkeypatch):
    payments.honors_keys = False  # only the store's atomic claim can stop it
    inside, release = hold_first_payment(monkeypatch)
    first = threading.Thread(target=refunds.issue, args=("1002", KEY))
    first.start()
    inside.wait(5)

    with pytest.raises(refunds.InProgress):
        refunds.issue("1002", KEY)

    release.set()
    first.join(5)
    assert paid() == 1
    assert refunds.issue("1002", KEY).already is True


def test_a_duplicate_tool_call_waits_for_the_first_and_reports_it_done(monkeypatch):
    payments.honors_keys = False
    inside, release = hold_first_payment(monkeypatch)
    first = threading.Thread(target=refund)
    first.start()
    inside.wait(5)

    def back_off(seconds):  # while the duplicate waits, the first one finishes
        release.set()
        first.join(5)

    monkeypatch.setattr(retry, "sleep", back_off)
    second = refund()

    assert second["refunded"] is True
    assert second["tries"] == 2
    assert paid() == 1


# Through the whole graph, after the customer's yes


def approved_hoodie_refund(answer=True):
    agent = cartwise(FakeRouter(to("returns")), returns=scripted(refund_call("1002"), AIMessage("Ready.")))
    agent.invoke({"messages": [("user", "refund my blue hoodie")]}, CONFIG)
    return agent, agent.invoke(Command(resume=answer), CONFIG)


def test_a_lost_reply_after_the_yes_still_ends_in_one_refund():
    faults.inject("timeout_after_pay")

    _, result = approved_hoodie_refund()

    assert result["messages"][-1].text == DONE_HOODIE
    assert paid() == 1


def test_when_the_payment_service_is_down_the_reply_never_claims_the_refund():
    faults.inject("down", times=99)

    _, result = approved_hoodie_refund()

    reply = result["messages"][-1].text
    assert reply.startswith("I couldn't confirm the refund of order 1002 (blue hoodie)")
    assert "Done" not in reply
    assert "change your mind" not in reply  # it wasn't declined
    assert paid() == 0


def test_if_cartwise_itself_crashes_after_paying_the_rerun_pays_nothing(monkeypatch):
    # The refund is paid, then Cartwise dies before saving its reply. LangGraph runs
    # the confirm node again from the top on the next try, with the saved answer,
    # so the refund tool runs twice. The saved key makes the second run a no-op.
    real = approvals.ACTIONS["issue_refund"]
    crashed = []

    def crash_once(args, result):
        if not crashed:
            crashed.append(True)
            raise RuntimeError("Cartwise crashed")
        return real.done_line(args, result)

    monkeypatch.setitem(
        approvals.ACTIONS,
        "issue_refund",
        approvals.Action(**{**real.__dict__, "done_line": crash_once}),
    )
    agent = cartwise(FakeRouter(to("returns")), returns=scripted(refund_call("1002"), AIMessage("Ready.")))
    agent.invoke({"messages": [("user", "refund my blue hoodie")]}, CONFIG)
    with pytest.raises(RuntimeError):
        agent.invoke(Command(resume=True), CONFIG)
    assert paid() == 1

    result = agent.invoke(None, CONFIG)  # pick the run up again where it stopped

    assert result["messages"][-1].text == DONE_HOODIE
    assert paid() == 1


# The retry helper on its own


def test_only_transient_failures_are_retried():
    calls = []

    def broken():
        calls.append(1)
        raise KeyError("a bug, not a timeout")

    with pytest.raises(KeyError):
        with_retries(broken)
    assert len(calls) == 1


def test_retries_are_bounded():
    calls = []

    def always_times_out():
        calls.append(1)
        raise faults.PaymentTimeout("no answer")

    with pytest.raises(RetriesExhausted):
        with_retries(always_times_out, attempts=4)
    assert len(calls) == 4


def test_an_unknown_fault_name_is_refused():
    with pytest.raises(ValueError):
        faults.inject("typo")
