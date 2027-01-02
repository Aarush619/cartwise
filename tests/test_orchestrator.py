"""Routing and hand-offs, with a scripted router and scripted agents."""

import json

import pytest
from helpers import FakeRouter, cartwise, refund_call, scripted, to, tool_call
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from cartwise.agents.orchestrator import FALLBACK_REPLY, ROUTER_PROMPT, Route
from cartwise.backend import orders

CONFIG = {"configurable": {"thread_id": "test"}}


def ask(agent, text):
    return agent.invoke({"messages": [("user", text)]}, CONFIG)


def test_an_order_question_goes_to_the_orders_agent():
    agent = cartwise(
        FakeRouter(to("orders")),
        orders=scripted(tool_call("lookup_order", {"color": "blue"}), AIMessage("Which one?")),
    )

    result = ask(agent, "where is my blue order?")

    _, call, tool_message, reply = result["messages"]
    found = json.loads(tool_message.content)["orders"]
    assert [order["order_id"] for order in found] == ["1002", "1003"]
    assert reply.text == "Which one?"
    assert result["active_agent"] == "orders"


def test_a_refund_request_goes_to_the_returns_agent():
    agent = cartwise(
        FakeRouter(to("returns")), returns=scripted(refund_call("1002"), AIMessage("Ready."))
    )

    result = ask(agent, "refund my blue hoodie")

    assert result["__interrupt__"]
    assert result["active_agent"] == "returns"


def test_the_orchestrator_adds_no_message_when_it_hands_off():
    agent = cartwise(FakeRouter(to("orders")), orders=scripted(AIMessage("Hello.")))

    result = ask(agent, "my orders?")

    # Only the customer's message and the orders agent's reply: the hand-off is
    # the active_agent pointer, not a message in the list.
    assert [type(m) for m in result["messages"]] == [HumanMessage, AIMessage]


def test_the_orchestrator_can_answer_by_itself():
    agent = cartwise(FakeRouter({"asks": [], "reply": "Hi! I can help with orders."}))

    result = ask(agent, "hi")

    assert result["messages"][-1].text == "Hi! I can help with orders."
    assert result["active_agent"] == "orchestrator"


@pytest.mark.parametrize(
    "bad_answer",
    [
        None,
        "returns",
        {"asks": [{"agent": "billing", "request": "refund"}]},
        {"asks": "returns"},
        {},
        {"asks": [], "reply": ""},
        {"asks": [{"agent": "none", "request": "hi"}], "reply": ""},
    ],
)
def test_an_unreadable_route_gets_a_safe_reply_and_runs_no_tool(bad_answer):
    # Unused workers fail the test if called, so this also proves nothing ran.
    agent = cartwise(FakeRouter(bad_answer))

    result = ask(agent, "refund everything")

    assert result["messages"][-1].text == FALLBACK_REPLY
    assert all(o.status != "refunded" for o in map(orders.get_order, "1001 1002 1003".split()))


def test_the_router_sees_the_conversation_but_not_the_tool_traffic():
    router = FakeRouter(to("orders"), to("returns"))
    agent = cartwise(
        router,
        orders=scripted(tool_call("lookup_order", {"color": "blue"}), AIMessage("Hoodie or jeans?")),
        returns=scripted(AIMessage("The hoodie can be returned.")),
    )
    ask(agent, "my blue order")

    ask(agent, "can I return the hoodie?")

    system, *seen = router.seen[1]
    assert isinstance(system, SystemMessage)
    assert "The last reply came from the orders agent." in system.text
    assert [m.text for m in seen] == ["my blue order", "Hoodie or jeans?", "can I return the hoodie?"]


def test_the_returns_agent_reads_what_the_orders_agent_found():
    returns_model = scripted(AIMessage("The hoodie can be returned."))
    seen = []
    real_invoke = returns_model.invoke

    def spy(messages, *args, **kwargs):
        seen.extend(messages)
        return real_invoke(messages, *args, **kwargs)

    object.__setattr__(returns_model, "invoke", spy)
    agent = cartwise(
        FakeRouter(to("orders"), to("returns")),
        orders=scripted(tool_call("lookup_order", {"color": "blue"}), AIMessage("Hoodie or jeans?")),
        returns=returns_model,
    )
    ask(agent, "my blue order")

    ask(agent, "can I return the hoodie?")

    # What the orders agent found reaches the returns agent through memory: its
    # prompt names both orders, while the old lookup result itself is left out
    # (earlier turns are shown as plain text, see cartwise/memory.py).
    system = seen[0].text
    assert "Order 1002 (blue hoodie): looked up, delivered" in system
    assert "Order 1003 (blue jeans): looked up, delivered" in system
    assert [m for m in seen if isinstance(m, ToolMessage)] == []


def test_the_orders_agent_cannot_refund_even_if_its_model_tries():
    # A sloppy orders model calls issue_refund. The orders tool node doesn't have
    # that tool, so it answers with an error and nothing is refunded.
    agent = cartwise(
        FakeRouter(to("orders")),
        orders=scripted(refund_call("1002"), AIMessage("I can't refund that here.")),
    )

    result = ask(agent, "refund my blue hoodie")

    assert "__interrupt__" not in result
    error = [m for m in result["messages"] if isinstance(m, ToolMessage)][-1]
    assert error.status == "error"
    assert orders.get_order("1002").status == "delivered"


def test_route_schema_only_allows_the_two_agents_or_none():
    assert Route(asks=[{"agent": "orders", "request": "x"}]).asks[0].agent == "orders"
    with pytest.raises(ValueError):
        Route(asks=[{"agent": "billing", "request": "x"}])
    assert "{last_turn}" in ROUTER_PROMPT


def test_switching_topics_mid_request_goes_to_the_orders_agent():
    # The customer starts a refund, gets "which one?", then asks about something else.
    # The new message must reach the orders agent; the half-done refund must not run.
    router = FakeRouter(to("returns"), to("orders"))
    agent = cartwise(
        router,
        returns=scripted(
            tool_call("lookup_order", {"color": "blue"}),
            AIMessage("You have a blue hoodie (1002) and blue jeans (1003). Which one?"),
        ),
        orders=scripted(
            tool_call("lookup_order", {"item": "jeans"}, "call_2"),
            AIMessage("Your jeans (1003) were delivered on Dec 17."),
        ),
    )
    first = ask(agent, "refund the blue thing")
    assert first["active_agent"] == "returns"

    result = ask(agent, "wait, where's my jeans order?")

    # The router got what it needs to spot the switch: the returns agent's open
    # question, the new message, and who replied last.
    system, *seen = router.seen[1]
    assert "The last reply came from the returns agent." in system.text
    assert "changes the subject" in system.text
    assert [m.text for m in seen][-2:] == [
        "You have a blue hoodie (1002) and blue jeans (1003). Which one?",
        "wait, where's my jeans order?",
    ]
    # The orders agent answered, and nothing was refunded or paused.
    assert result["active_agent"] == "orders"
    assert result["messages"][-1].text == "Your jeans (1003) were delivered on Dec 17."
    assert "__interrupt__" not in result
    assert orders.get_order("1002").status == "delivered"
    assert orders.get_order("1003").status == "delivered"


def test_coming_back_after_a_switch_goes_to_the_returns_agent_again():
    # After the jeans question, the customer picks the refund back up.
    agent = cartwise(
        FakeRouter(to("returns"), to("orders"), to("returns")),
        returns=scripted(
            AIMessage("Hoodie (1002) or jeans (1003)?"),
            refund_call("1002", "call_3"),
            AIMessage("The hoodie is ready for your yes."),
        ),
        orders=scripted(AIMessage("Your jeans (1003) were delivered on Dec 17.")),
    )
    ask(agent, "refund the blue thing")
    ask(agent, "wait, where's my jeans order?")

    result = ask(agent, "ok, refund the hoodie")

    # Back in the returns agent, the refund still stops for a yes.
    (pause,) = result["__interrupt__"]
    assert pause.value["actions"][0]["args"]["order_id"] == "1002"
    assert result["active_agent"] == "returns"
    assert orders.get_order("1002").status == "delivered"
