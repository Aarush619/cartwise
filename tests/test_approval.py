"""Steps that need the customer's yes: the hold, the question at the end, the answer.

Each scripted returns model skips check_return_policy on purpose and calls
issue_refund straight away, the "sloppy model" case. The yes has to come from the
graph, and the policy check from issue_refund itself.
"""

import json

import pytest
from helpers import FakeRouter, cartwise, refund_call, scripted, to
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import Command

from cartwise.agents.returns import PROMPT
from cartwise.approvals import WAITING_NOTE, confirmation_question, read_answer
from cartwise.backend import orders

CONFIG = {"configurable": {"thread_id": "test"}}
READY = "Your hoodie can be refunded, so it's ready for your yes."
HOODIE_Q = "Refund order 1002 (blue hoodie, size L, $45.00, ordered Dec 15, 2026)?"
JEANS_Q = "refund order 1003 (blue jeans, size 32, $60.00, ordered Dec 17, 2026)"
BOTH_Q = f"Refund order 1002 (blue hoodie, size L, $45.00, ordered Dec 15, 2026), {JEANS_Q}, or both?"
DONE_HOODIE = "Done: order 1002 (blue hoodie) is refunded, $45.00."
DONE_JEANS = "Done: order 1003 (blue jeans) is refunded, $60.00."
NOT_HOODIE = "Order 1002 (blue hoodie) was not refunded."
NOT_JEANS = "Order 1003 (blue jeans) was not refunded."
AGAIN = "If you change your mind, just ask again."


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


def two_refunds() -> AIMessage:
    return AIMessage(
        "",
        tool_calls=[
            {"name": "issue_refund", "args": {"order_id": "1002"}, "id": "call_1"},
            {"name": "issue_refund", "args": {"order_id": "1003"}, "id": "call_2"},
        ],
    )


def answer(agent, *answers):
    """Resume with each answer in turn, as long as the run keeps asking."""
    result = None
    for value in answers:
        result = agent.invoke(Command(resume=value), CONFIG)
        if not result.get("__interrupt__"):
            break
    return result


def test_refund_waits_and_the_question_comes_after_the_reply(refunds):
    agent = returns_agent_saying(refund_call("1002"), AIMessage(READY))

    result = agent.invoke({"messages": [("user", "refund my blue hoodie")]}, CONFIG)

    (pause,) = result["__interrupt__"]
    assert pause.value["question"] == HOODIE_Q
    assert pause.value["reply"] == READY  # shown first, the question after it
    assert pause.value["actions"][0]["args"] == {"order_id": "1002"}
    assert agent.get_state(CONFIG).next == ("confirm",)
    assert refunds == []
    assert orders.get_order("1002").status == "delivered"


def test_the_model_is_told_the_refund_waits_for_the_customer(refunds):
    agent = returns_agent_saying(refund_call("1002"), AIMessage(READY))

    result = agent.invoke({"messages": [("user", "refund my blue hoodie")]}, CONFIG)

    held = [m for m in result["messages"] if isinstance(m, ToolMessage)][-1]
    assert json.loads(held.content) == {"waiting_for_customer": True, "note": WAITING_NOTE}
    assert "Don't say it is done" in WAITING_NOTE


def test_question_details_come_from_the_store_not_the_model(refunds):
    # The model asks to refund 1003 while the customer talks about a hoodie.
    # The question still shows what 1003 really is, so the customer can catch it.
    agent = returns_agent_saying(refund_call("1003"), AIMessage(READY))

    result = agent.invoke({"messages": [("user", "refund my blue hoodie")]}, CONFIG)

    assert result["__interrupt__"][0].value["question"] == (
        "Refund order 1003 (blue jeans, size 32, $60.00, ordered Dec 17, 2026)?"
    )
    assert refunds == []


def test_question_leaves_out_size_when_the_item_has_none():
    assert confirmation_question(orders.get_order("1004")) == (
        "Refund order 1004 (black headphones, $120.00, ordered Nov 20, 2026)?"
    )


@pytest.mark.parametrize("no", [False, "no", "nope", "", "maybe"])
def test_anything_but_a_yes_means_no_refund(refunds, no):
    agent = returns_agent_saying(refund_call("1002"), AIMessage(READY))
    agent.invoke({"messages": [("user", "refund my blue hoodie")]}, CONFIG)

    result = answer(agent, no, no)

    assert refunds == []
    assert orders.get_order("1002").status == "delivered"
    # Code reports the outcome, so no model can claim a refund that didn't happen.
    assert result["messages"][-1].text == f"{NOT_HOODIE} {AGAIN}"


@pytest.mark.parametrize("yes", [True, "yes", "y", "the hoodie", "1002"])
def test_a_yes_refunds_only_the_approved_order(refunds, yes):
    agent = returns_agent_saying(refund_call("1002"), AIMessage(READY))
    agent.invoke({"messages": [("user", "refund my blue hoodie")]}, CONFIG)

    result = answer(agent, yes)

    assert refunds == ["1002"]
    assert orders.get_order("1003").status == "delivered"  # the other blue order
    assert "__interrupt__" not in result
    assert result["messages"][-1].text == DONE_HOODIE


def test_the_answer_resumes_the_question_and_is_not_routed(refunds):
    # The router is scripted for one turn only, so asking it again would fail.
    router = FakeRouter(to("returns"))
    agent = returns_agent_saying(refund_call("1002"), AIMessage(READY), router=router)
    agent.invoke({"messages": [("user", "refund my blue hoodie")]}, CONFIG)

    agent.invoke(Command(resume=True), CONFIG)

    assert len(router.seen) == 1
    assert refunds == ["1002"]
    assert agent.get_state(CONFIG).values["awaiting"] == []


def test_a_second_refund_of_the_same_order_does_nothing(refunds):
    agent = returns_agent_saying(
        refund_call("1002", "call_1"),
        AIMessage(READY),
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
    refused = json.loads([m for m in result["messages"] if isinstance(m, ToolMessage)][-1].content)
    assert refused["refunded"] is False
    assert "already been refunded" in refused["reason"]


def test_ineligible_order_is_refused_without_asking(refunds):
    agent = returns_agent_saying(refund_call("1004"), AIMessage("Past the window."))

    result = agent.invoke({"messages": [("user", "refund my headphones")]}, CONFIG)

    assert "__interrupt__" not in result
    assert refunds == []
    refused = json.loads([m for m in result["messages"] if isinstance(m, ToolMessage)][-1].content)
    assert refused["refunded"] is False
    assert "15-day" in refused["reason"]


def test_a_model_that_asks_twice_gets_one_question(refunds):
    agent = returns_agent_saying(
        refund_call("1002", "call_1"), refund_call("1002", "call_2"), AIMessage(READY)
    )

    result = agent.invoke({"messages": [("user", "refund my blue hoodie")]}, CONFIG)

    assert len(result["__interrupt__"][0].value["actions"]) == 1
    answer(agent, True)
    assert refunds == ["1002"]


def test_without_a_checkpointer_a_refund_fails_closed(refunds):
    agent = cartwise(
        FakeRouter(to("returns")),
        returns=scripted(refund_call("1002"), AIMessage(READY)),
        checkpointer=None,
    )

    result = agent.invoke({"messages": [("user", "refund my blue hoodie")]})

    # The run stops at the question, and with nothing saved there is no way to say yes.
    assert result["__interrupt__"]
    assert refunds == []


def test_prompt_tells_the_model_to_start_the_refund_and_not_claim_it():
    assert "call\nissue_refund in the same turn" in PROMPT
    assert "once for every\norder they asked to refund" in PROMPT
    assert "Never say it is done" in PROMPT


def test_the_refund_tool_tells_the_model_to_call_it_not_to_wait():
    # Live, the model said "ready for your confirmation" without calling issue_refund,
    # so no question came. The old docstring said to call it only after a yes.
    from cartwise.tools import issue_refund

    assert "Only call this after" not in issue_refund.description
    assert "as soon as the customer asks" in issue_refund.description


# Two steps that need a yes: one question naming both, and no guessing.


def two_refund_agent():
    agent = returns_agent_saying(two_refunds(), AIMessage("Both are ready for your yes."))
    result = agent.invoke({"messages": [("user", "refund the hoodie and the jeans")]}, CONFIG)
    return agent, result


def test_two_steps_get_one_question_that_names_each(refunds):
    _, result = two_refund_agent()

    (pause,) = result["__interrupt__"]
    assert pause.value["question"] == BOTH_Q
    assert [a["args"]["order_id"] for a in pause.value["actions"]] == ["1002", "1003"]
    assert refunds == []


@pytest.mark.parametrize(
    ("words", "refunded", "outcome"),
    [
        ("both", ["1002", "1003"], f"{DONE_HOODIE} {DONE_JEANS}"),
        ("yes to both", ["1002", "1003"], f"{DONE_HOODIE} {DONE_JEANS}"),
        ("just the hoodie", ["1002"], f"{DONE_HOODIE} {NOT_JEANS} {AGAIN}"),
        ("1003", ["1003"], f"{NOT_HOODIE} {DONE_JEANS} {AGAIN}"),
        ("none", [], f"{NOT_HOODIE} {NOT_JEANS} {AGAIN}"),
        ("no", [], f"{NOT_HOODIE} {NOT_JEANS} {AGAIN}"),
    ],
)
def test_the_answer_picks_which_steps_run(refunds, words, refunded, outcome):
    agent, _ = two_refund_agent()

    result = answer(agent, words)

    assert refunds == refunded
    assert result["messages"][-1].text == outcome


@pytest.mark.parametrize("unclear", [True, "yes", "go ahead", "the hoodie, not the jeans"])
def test_an_unclear_answer_to_two_is_asked_again_never_guessed(refunds, unclear):
    agent, _ = two_refund_agent()

    again = agent.invoke(Command(resume=unclear), CONFIG)

    (pause,) = again["__interrupt__"]
    assert pause.value["question"] == (
        "Which should I go ahead with: refund order 1002, refund order 1003, both, or none?"
    )
    assert refunds == []


def test_still_unclear_after_asking_again_runs_nothing(refunds):
    agent, _ = two_refund_agent()

    result = answer(agent, "yes", "yes")

    assert "__interrupt__" not in result
    assert refunds == []
    assert result["messages"][-1].text == f"{NOT_HOODIE} {NOT_JEANS} {AGAIN}"


def test_the_second_answer_can_pick(refunds):
    agent, _ = two_refund_agent()

    answer(agent, "yes", "the jeans")

    assert refunds == ["1003"]


def test_a_button_ui_can_answer_with_ids(refunds):
    agent, result = two_refund_agent()
    jeans_id = result["__interrupt__"][0].value["actions"][1]["id"]

    answer(agent, [jeans_id, "made-up-id"])

    assert refunds == ["1003"]


def test_read_answer_on_its_own():
    waiting = [
        {"id": "a", "names": ["1002", "hoodie"]},
        {"id": "b", "names": ["1003", "jeans"]},
    ]
    assert read_answer("Both, please", waiting) == ["a", "b"]
    assert read_answer("the JEANS", waiting) == ["b"]
    assert read_answer("not both", waiting) is None
    assert read_answer("neither", waiting) == []
    assert read_answer("sure", waiting) is None
    assert read_answer("sure", waiting[:1]) == ["a"]
    # A name that fits two steps can't be told, so it isn't a pick.
    two_hoodies = [{"id": "a", "names": ["1", "hoodie"]}, {"id": "b", "names": ["2", "hoodie"]}]
    assert read_answer("the hoodie", two_hoodies) is None
