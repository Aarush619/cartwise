"""One customer message with asks for both agents, like "where's my jeans order and
refund the hoodie". Before, the orchestrator picked one agent and the other half was
dropped. Now each agent answers its own part, in turn, and the replies are joined.
"""

import pytest
from helpers import FakeRouter, Recording, cartwise, refund_call, scripted, to, tool_call
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from cartwise.agents.orchestrator import Route, latest_replies, plan
from cartwise.backend import orders

CONFIG = {"configurable": {"thread_id": "test"}}
JEANS = "Your jeans (1003) were delivered on Dec 17."
REFUNDED = "Your blue hoodie (1002) has been refunded."
NOT_REFUNDED = "Okay, I haven't refunded the hoodie."


@pytest.fixture
def refunds(monkeypatch):
    done = []
    real = orders.mark_refunded

    def spy(order_id):
        done.append(order_id)
        return real(order_id)

    monkeypatch.setattr(orders, "mark_refunded", spy)
    return done


def ask(agent, text):
    return agent.invoke({"messages": [("user", text)]}, CONFIG)


def jeans_and_hoodie(router, returns_reply=REFUNDED):
    orders_model = Recording(
        scripted(tool_call("lookup_order", {"item": "jeans"}), AIMessage(JEANS))
    )
    returns_model = Recording(
        scripted(refund_call("1002", "call_2"), AIMessage(returns_reply))
    )
    agent = cartwise(router, orders=orders_model, returns=returns_model)
    return agent, orders_model, returns_model


BOTH = to("orders", "returns", requests=["where's my jeans order", "refund the hoodie"])


def test_both_halves_run_and_the_refund_still_pauses(refunds):
    router = FakeRouter(BOTH)
    agent, orders_model, returns_model = jeans_and_hoodie(router)

    result = ask(agent, "where's my jeans order and refund the hoodie")

    # The orders half ran first, then the returns half reached the pause.
    assert orders_model.seen and returns_model.seen
    (pause,) = result["__interrupt__"]
    assert pause.value["order_id"] == "1002"
    assert refunds == []
    assert result["turn_agents"] == ["orders", "returns"]


def test_yes_refunds_and_one_reply_answers_both(refunds):
    router = FakeRouter(BOTH)
    agent, _, _ = jeans_and_hoodie(router)
    ask(agent, "where's my jeans order and refund the hoodie")

    result = agent.invoke(Command(resume=True), CONFIG)

    assert refunds == ["1002"]
    # One reply for the customer, holding both answers in the order they asked.
    (reply,) = latest_replies(result["messages"])
    assert reply.text == f"{JEANS}\n\n{REFUNDED}"
    assert result["messages"][-1].text == reply.text
    # The yes resumed the pause; the router wasn't asked again.
    assert len(router.seen) == 1


def test_no_refunds_nothing_and_still_answers_the_order_question(refunds):
    agent, _, _ = jeans_and_hoodie(FakeRouter(BOTH), returns_reply=NOT_REFUNDED)
    ask(agent, "where's my jeans order and refund the hoodie")

    result = agent.invoke(Command(resume=False), CONFIG)

    assert refunds == []
    assert orders.get_order("1002").status == "delivered"
    assert result["messages"][-1].text == f"{JEANS}\n\n{NOT_REFUNDED}"


def test_each_agent_is_told_which_part_is_its_own(refunds):
    agent, orders_model, returns_model = jeans_and_hoodie(FakeRouter(BOTH))
    ask(agent, "where's my jeans order and refund the hoodie")
    agent.invoke(Command(resume=True), CONFIG)

    for prompt in orders_model.system_prompts():
        assert 'Answer only this part of it: "where\'s my jeans order"' in prompt
    for prompt in returns_model.system_prompts():
        assert 'Answer only this part of it: "refund the hoodie"' in prompt
    # Both agents read the customer's whole message from the shared history.
    first_seen = returns_model.seen[0]
    assert any(
        isinstance(m, HumanMessage) and m.text == "where's my jeans order and refund the hoodie"
        for m in first_seen
    )


def test_refund_first_then_the_order_question_after_the_pause(refunds):
    router = FakeRouter(
        to("returns", "orders", requests=["refund the hoodie", "where are my jeans"])
    )
    agent, orders_model, _ = jeans_and_hoodie(router)

    paused = ask(agent, "refund the hoodie, and where are my jeans?")
    assert paused["__interrupt__"]
    assert orders_model.seen == []  # the orders half waits behind the pause

    result = agent.invoke(Command(resume=True), CONFIG)

    assert refunds == ["1002"]
    assert result["messages"][-1].text == f"{REFUNDED}\n\n{JEANS}"
    assert result["turn_agents"] == ["returns", "orders"]


def test_two_asks_for_one_agent_run_as_one_ask(refunds):
    two_refunds = AIMessage(
        "",
        tool_calls=[
            {"name": "issue_refund", "args": {"order_id": "1002"}, "id": "call_1"},
            {"name": "issue_refund", "args": {"order_id": "1003"}, "id": "call_2"},
        ],
    )
    returns_model = Recording(scripted(two_refunds, AIMessage("Both refunded.")))
    agent = cartwise(
        FakeRouter(
            to("returns", "returns", requests=["refund the hoodie", "refund the jeans"])
        ),
        returns=returns_model,
    )

    first = ask(agent, "refund the hoodie and the jeans")
    second = agent.invoke(Command(resume=True), CONFIG)
    result = agent.invoke(Command(resume=True), CONFIG)

    # One returns run with no focus note, one pause per refund, both refunded.
    assert first["__interrupt__"][0].value["order_id"] == "1002"
    assert second["__interrupt__"][0].value["order_id"] == "1003"
    assert refunds == ["1002", "1003"]
    assert all("Answer only this part" not in p for p in returns_model.system_prompts())
    assert result["messages"][-1].text == "Both refunded."
    assert result["turn_agents"] == ["returns"]


def test_a_greeting_next_to_a_request_is_dropped():
    orders_model = Recording(scripted(AIMessage(JEANS)))
    agent = cartwise(
        FakeRouter(to("none", "orders", requests=["hi", "where are my jeans"])),
        orders=orders_model,
    )

    result = ask(agent, "hi! where are my jeans?")

    assert result["messages"][-1].text == JEANS
    assert result["turn_agents"] == ["orders"]
    assert all("Answer only this part" not in p for p in orders_model.system_prompts())


def test_a_single_ask_gets_no_focus_note():
    orders_model = Recording(scripted(AIMessage(JEANS)))
    agent = cartwise(FakeRouter(to("orders")), orders=orders_model)

    ask(agent, "where are my jeans?")

    assert all("Answer only this part" not in p for p in orders_model.system_prompts())


def test_the_next_turn_knows_both_agents_answered(refunds):
    router = FakeRouter(BOTH, to("returns"))
    agent = cartwise(
        router,
        orders=scripted(AIMessage(JEANS)),
        returns=scripted(
            refund_call("1002"), AIMessage(REFUNDED), AIMessage("Within 5 days.")
        ),
    )
    ask(agent, "where's my jeans order and refund the hoodie")
    agent.invoke(Command(resume=True), CONFIG)

    ask(agent, "when does the money arrive?")

    system, *seen = router.seen[1]
    assert "several requests at once, from the orders and the returns agents" in system.text
    # The router saw the one joined reply, not two separate ones.
    assert [m.text for m in seen] == [
        "where's my jeans order and refund the hoodie",
        f"{JEANS}\n\n{REFUNDED}",
        "when does the money arrive?",
    ]


def test_plan_keeps_the_customers_order_and_merges_repeats():
    route = Route(
        asks=[
            {"agent": "returns", "request": "refund the hoodie"},
            {"agent": "none", "request": "thanks"},
            {"agent": "orders", "request": "where are my jeans"},
            {"agent": "returns", "request": "and the t-shirt"},
        ]
    )
    assert plan(route) == [
        {"agent": "returns", "request": "refund the hoodie; and the t-shirt"},
        {"agent": "orders", "request": "where are my jeans"},
    ]
