"""Only Cartwise's own question asks the customer to confirm a refund.

Live runs showed the returns model ending its reply with its own ask, right before
Cartwise's question, so the customer was asked twice:

    cartwise> Your blue hoodie (order #1002) is eligible for a refund. I've prepared
              the refund and it's now ready for your confirmation. Please let me
              know if you'd like to proceed.
    cartwise> Refund order 1002 (blue hoodie, size L, $45.00, ordered Dec 15, 2026)? [y/N]

The cause was WAITING_NOTE, which told the model to "say it is ready for their
confirmation". The note no longer says that, and code takes the model's own asks
(and any claim that the waiting refund already started) out of its reply while a
step waits for a yes, so the live wording can't come back.
"""

import pytest
from helpers import FakeRouter, cartwise, refund_call, scripted, to, tool_call
from langchain_core.messages import AIMessage
from langgraph.types import Command

from cartwise.agents.returns import PROMPT
from cartwise.approvals import WAITING_NOTE, without_own_asks
from cartwise.backend import orders

CONFIG = {"configurable": {"thread_id": "test"}}
HOODIE_Q = "Refund order 1002 (blue hoodie, size L, $45.00, ordered Dec 15, 2026)?"
JEANS = "Your jeans (1003) were delivered on Dec 17."

# The three replies from the Dec 31 live runs, word for word.
LIVE = [
    (
        (
            "Your blue hoodie (order #1002) is eligible for a refund. I\u2019ve prepared "
            "the refund and it\u2019s now ready for your confirmation. Please let me "
            "know if you\u2019d like to proceed."
        ),
        "Your blue hoodie (order #1002) is eligible for a refund.",
    ),
    (
        (
            "Your blue hoodie (order #1002) is eligible for a refund. I\u2019ve prepared "
            "the refund and it\u2019s now waiting for your confirmation. Please let me "
            "know if you\u2019d like to proceed."
        ),
        "Your blue hoodie (order #1002) is eligible for a refund.",
    ),
    (
        (
            "I\u2019ve prepared a refund for your blue hoodie (order #1002). It\u2019s "
            "ready for your confirmation. Please let me know if you\u2019d like to proceed."
        ),
        # Nothing is prepared before the yes, so that sentence goes too (entry 27).
        "",
    ),
]

# The Jan 2 live replies, once the asks were gone: the model said it had started
# a refund that only waits for the customer's yes (change log entry 27).
STARTED = [
    (
        (
            "Your blue hoodie (order #1002) is eligible for a return and a refund. "
            "I\u2019ve initiated the refund process for that order."
        ),
        "Your blue hoodie (order #1002) is eligible for a return and a refund.",
    ),
    (
        (
            "Your blue hoodie (order #1002) is eligible for a return and a refund. "
            "I\u2019ve initiated the refund process."
        ),
        "Your blue hoodie (order #1002) is eligible for a return and a refund.",
    ),
]


@pytest.fixture
def refunds(monkeypatch):
    done = []
    real = orders.mark_refunded

    def spy(order_id):
        done.append(order_id)
        return real(order_id)

    monkeypatch.setattr(orders, "mark_refunded", spy)
    return done


def returns_saying(text, router=None):
    return cartwise(
        router or FakeRouter(to("returns")),
        returns=scripted(refund_call("1002"), AIMessage(text)),
    )


@pytest.mark.parametrize(("said", "kept"), LIVE)
def test_the_live_replies_lose_their_own_ask(said, kept):
    assert without_own_asks(said) == kept


@pytest.mark.parametrize(("said", "kept"), STARTED)
def test_the_live_replies_lose_their_claim_that_the_refund_started(said, kept):
    assert without_own_asks(said) == kept


@pytest.mark.parametrize(
    "claim",
    [
        "I've started the refund.",
        "I have submitted a refund for order 1002.",
        "The refund has been initiated.",
        "Your refund is being processed.",
        "The refund request is in progress.",
        "I've prepared the refund.",
    ],
)
def test_other_claims_that_it_started_are_taken_out_too(claim):
    assert without_own_asks(f"Your hoodie can be refunded. {claim}") == "Your hoodie can be refunded."


@pytest.mark.parametrize(
    "ask",
    [
        "Please confirm.",
        "Can you confirm you want this refund?",
        "Would you like me to proceed with the refund?",
        "Do you want me to go ahead?",
        "Shall I go ahead?",
        "Once you confirm, the money goes back to your card.",
        "The refund needs your approval.",
    ],
)
def test_other_ways_of_asking_are_taken_out_too(ask):
    assert without_own_asks(f"Your hoodie can be refunded. {ask}") == "Your hoodie can be refunded."


@pytest.mark.parametrize(
    "text",
    [
        "Which order do you mean: 1002 or 1003?",
        "I can confirm the hoodie is eligible: it cost $45.00 and arrived Dec 16.",
        "Your jeans were delivered.\n\nYour hoodie can be refunded.",
        "Electronics have a 15-day return window, and the headphones were delivered Dec 5.",
    ],
)
def test_answers_and_other_questions_stay_as_written(text):
    assert without_own_asks(text) == text


def test_the_customer_is_asked_once(refunds):
    agent = returns_saying(LIVE[0][0])

    result = agent.invoke({"messages": [("user", "refund my blue hoodie")]}, CONFIG)

    (pause,) = result["__interrupt__"]
    assert pause.value["reply"] == "Your blue hoodie (order #1002) is eligible for a refund."
    assert pause.value["question"] == HOODIE_Q
    # The stored reply is the clean one too, so the next turn's routing sees no ask.
    stored = agent.get_state(CONFIG).values["messages"][-1]
    assert stored.text == pause.value["reply"]

    result = agent.invoke(Command(resume=True), CONFIG)
    assert refunds == ["1002"]  # the yes to Cartwise's question still refunds


def test_a_reply_that_only_asks_leaves_just_the_question(refunds):
    agent = returns_saying("Please let me know if you'd like to proceed.")

    result = agent.invoke({"messages": [("user", "refund my blue hoodie")]}, CONFIG)

    (pause,) = result["__interrupt__"]
    assert pause.value["reply"] == ""
    assert pause.value["question"] == HOODIE_Q


@pytest.mark.parametrize(
    ("said", "reply"),
    [
        (
            "Your hoodie can be refunded. Please confirm if you'd like to proceed.",
            f"{JEANS}\n\nYour hoodie can be refunded.",
        ),
        # Nothing left of the returns part: the jeans answer still shows.
        ("Please confirm if you'd like to proceed.", JEANS),
    ],
)
def test_with_two_agents_only_the_ask_goes(refunds, said, reply):
    router = FakeRouter(
        to("orders", "returns", requests=["where's my jeans order", "refund the hoodie"])
    )
    agent = cartwise(
        router,
        orders=scripted(tool_call("lookup_order", {"item": "jeans"}), AIMessage(JEANS)),
        returns=scripted(refund_call("1002", "call_2"), AIMessage(said)),
    )

    result = agent.invoke(
        {"messages": [("user", "where's my jeans order and refund the hoodie")]}, CONFIG
    )

    (pause,) = result["__interrupt__"]
    assert pause.value["reply"] == reply
    assert pause.value["question"] == HOODIE_Q


def test_a_reply_with_nothing_waiting_is_left_alone(refunds):
    # Before any refund is put aside, asking whether the customer wants one is the
    # model's job, so nothing is taken out.
    text = "Your hoodie can be refunded. Would you like me to go ahead with the refund?"
    agent = cartwise(FakeRouter(to("returns")), returns=scripted(AIMessage(text)))

    result = agent.invoke({"messages": [("user", "can I return my hoodie?")]}, CONFIG)

    assert "__interrupt__" not in result
    assert result["messages"][-1].text == text
    assert refunds == []


def test_the_model_is_not_told_to_mention_the_confirmation():
    assert "say it is ready for their confirmation" not in WAITING_NOTE
    assert "don't mention the confirmation" in WAITING_NOTE
    assert "don't mention that confirmation or ask whether to go ahead" in PROMPT


def test_the_model_is_told_nothing_has_started_yet():
    assert "don't say it is started, initiated, prepared, in progress or done" in WAITING_NOTE
    assert "never say a refund is started, initiated, prepared, ready, in progress\nor done" in PROMPT


def test_the_reply_before_the_question_claims_nothing(refunds):
    agent = returns_saying(STARTED[1][0])

    result = agent.invoke({"messages": [("user", "refund my blue hoodie")]}, CONFIG)

    (pause,) = result["__interrupt__"]
    assert pause.value["reply"] == STARTED[1][1]
    result = agent.invoke(Command(resume=False), CONFIG)
    assert refunds == []
    assert result["messages"][-1].text.startswith("Order 1002 (blue hoodie) was not refunded.")
