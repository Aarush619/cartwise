"""The refund pause, run through the orchestrator to the returns agent.

These are the single agent's approval tests, now with the orchestrator in front.
Each scripted returns model skips check_return_policy on purpose and calls
issue_refund straight away, the "sloppy model" case. The yes has to come from the
graph, and the policy check from issue_refund itself.
"""

import json

import pytest
from helpers import FakeRouter, cartwise, refund_call, scripted, to
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import Command

from cartwise.agents.returns import DECLINED_REASON, PROMPT, confirmation_question
from cartwise.backend import orders

CONFIG = {"configurable": {"thread_id": "test"}}


def returns_agent_saying(*messages, router=None):
    return cartwise(router or FakeRouter(to("returns")), returns=scripted(*messages))


@pytest.fixture
def refunds(monkeypatch):
    """Records every order the backend actually refunds."""
    done = []
    real = orders.mark_refunded

    def spy(order_id):
        done.append(order_id)
        return real(order_id)

    monkeypatch.setattr(orders, "mark_refunded", spy)
    return done


def last_tool_result(result) -> dict:
    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    return json.loads(tool_messages[-1].content)


def test_refund_pauses_and_names_the_order(refunds):
    agent = returns_agent_saying(refund_call("1002"), AIMessage("Done."))

    result = agent.invoke({"messages": [("user", "refund my blue hoodie")]}, CONFIG)

    (pause,) = result["__interrupt__"]
    assert pause.value["order_id"] == "1002"
    assert pause.value["question"] == "Refund order 1002 (blue hoodie, size L, $45.00, ordered Dec 15, 2026)?"
    # Paused before the tool node: nothing has been refunded yet.
    assert agent.get_state(CONFIG).next == ("approve",)
    assert refunds == []
    assert orders.get_order("1002").status == "delivered"


def test_pause_details_come_from_the_store_not_the_model(refunds):
    # The model calls the refund for 1003 while the customer talks about a hoodie.
    # The question still shows what 1003 really is, so the customer can catch it.
    agent = returns_agent_saying(refund_call("1003"), AIMessage("Done."))

    result = agent.invoke({"messages": [("user", "refund my blue hoodie")]}, CONFIG)

    (pause,) = result["__interrupt__"]
    assert pause.value["question"] == (
        "Refund order 1003 (blue jeans, size 32, $60.00, ordered Dec 17, 2026)?"
    )
    assert pause.value["size"] == "32"
    assert pause.value["price"] == 60.00
    assert pause.value["order_date"] == "2026-12-17"
    assert refunds == []


def test_question_leaves_out_size_when_the_item_has_none():
    assert confirmation_question(orders.get_order("1004")) == (
        "Refund order 1004 (black headphones, $120.00, ordered Nov 20, 2026)?"
    )


@pytest.mark.parametrize("answer", [False, "yes", "y"])
def test_anything_but_a_yes_means_no_refund(refunds, answer):
    agent = returns_agent_saying(refund_call("1002"), AIMessage("It was not refunded."))
    agent.invoke({"messages": [("user", "refund my blue hoodie")]}, CONFIG)

    result = agent.invoke(Command(resume=answer), CONFIG)

    assert refunds == []
    assert orders.get_order("1002").status == "delivered"
    # The model is told the truth, so it has no success to report.
    assert last_tool_result(result) == {
        "order_id": "1002",
        "refunded": False,
        "reason": DECLINED_REASON,
    }


def test_after_a_no_the_model_is_told_not_to_ask_again():
    # The live model asked the customer to type a yes after a no. Both the tool
    # result and the prompt now say the refund wasn't made and not to ask again.
    assert "no refund was made" in DECLINED_REASON
    assert "Don't ask them to confirm again" in DECLINED_REASON
    assert "don't\nask them to confirm again" in PROMPT


def test_prompt_tells_the_model_to_start_an_eligible_refund_itself():
    # The live model once explained the confirmation step instead of calling
    # issue_refund, so the pause never came. The prompt now says to call it.
    assert "call\nissue_refund in the same turn" in PROMPT


def test_yes_refunds_only_the_approved_order(refunds):
    agent = returns_agent_saying(refund_call("1002"), AIMessage("Refunded."))
    agent.invoke({"messages": [("user", "refund my blue hoodie")]}, CONFIG)

    result = agent.invoke(Command(resume=True), CONFIG)

    assert refunds == ["1002"]
    assert orders.get_order("1003").status == "delivered"  # the other blue order
    assert last_tool_result(result)["refunded"] is True
    assert "__interrupt__" not in result
    assert result["messages"][-1].text == "Refunded."


def test_the_answer_to_a_pause_goes_back_to_the_returns_agent(refunds):
    # The router is scripted for one turn only, so asking it again would fail.
    # The yes resumes the paused approve node; it is not routed like a new message.
    router = FakeRouter(to("returns"))
    agent = returns_agent_saying(refund_call("1002"), AIMessage("Refunded."), router=router)
    agent.invoke({"messages": [("user", "refund my blue hoodie")]}, CONFIG)

    agent.invoke(Command(resume=True), CONFIG)

    assert len(router.seen) == 1
    assert refunds == ["1002"]
    assert agent.get_state(CONFIG).values["active_agent"] == "returns"


def test_a_second_refund_of_the_same_order_does_nothing(refunds):
    agent = returns_agent_saying(
        refund_call("1002", "call_1"),
        AIMessage("Refunded."),
        refund_call("1002", "call_2"),  # the model tries again on the next turn
        AIMessage("Already refunded."),
        router=FakeRouter(to("returns"), to("returns")),
    )
    agent.invoke({"messages": [("user", "refund my blue hoodie")]}, CONFIG)
    agent.invoke(Command(resume=True), CONFIG)

    result = agent.invoke({"messages": [("user", "yes, refund it")]}, CONFIG)

    # No second question, and no second refund: the policy sees it is refunded.
    assert "__interrupt__" not in result
    assert refunds == ["1002"]
    assert last_tool_result(result)["refunded"] is False
    assert "already been refunded" in last_tool_result(result)["reason"]


def test_ineligible_order_is_refused_without_asking(refunds):
    agent = returns_agent_saying(refund_call("1004"), AIMessage("Past the window."))

    result = agent.invoke({"messages": [("user", "refund my headphones")]}, CONFIG)

    assert "__interrupt__" not in result
    assert refunds == []
    assert last_tool_result(result)["refunded"] is False
    assert "15-day" in last_tool_result(result)["reason"]


def test_without_a_checkpointer_a_refund_fails_closed(refunds):
    agent = cartwise(
        FakeRouter(to("returns")), returns=scripted(refund_call("1002")), checkpointer=None
    )

    result = agent.invoke({"messages": [("user", "refund my blue hoodie")]})

    # The run stops at the pause, and with nothing saved there is no way to say yes.
    assert result["__interrupt__"]
    assert refunds == []
    assert orders.get_order("1002").status == "delivered"
