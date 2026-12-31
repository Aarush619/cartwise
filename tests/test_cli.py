"""The command line, with a fake model."""

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from helpers import Unused

from cartwise import __main__ as cli
from cartwise.agents.orchestrator import build_agent
from cartwise.backend import orders
from cartwise.llm_failover import AllModelsUnavailable


class AlwaysTo:
    """A router that sends every message to the same agent."""

    def __init__(self, agent):
        self.agent = agent

    def invoke(self, messages):
        return {"asks": [{"agent": self.agent, "request": "everything"}]}


def use_model(monkeypatch, model, agent="returns"):
    """The CLI's graph, with the given model as the one worker the router picks."""
    models = {"orders_model": Unused("orders"), "returns_model": Unused("returns")}
    models[f"{agent}_model"] = model
    monkeypatch.setattr(
        cli,
        "build_agent",
        lambda checkpointer: build_agent(
            router=AlwaysTo(agent), checkpointer=checkpointer, **models
        ),
    )


def test_one_request_prints_the_reply(monkeypatch, capsys):
    use_model(
        monkeypatch,
        GenericFakeChatModel(messages=iter([AIMessage("Which one?")])),
        agent="orders",
    )
    cli.main(["the blue thing"])
    assert capsys.readouterr().out == (
        "you> the blue thing\ncartwise> Which one?\n[answered by: orders]\n"
    )


def test_several_requests_share_one_conversation_and_show_the_agent(monkeypatch, capsys):
    class Switch:
        """Routes the first message to returns and the second to orders."""

        def __init__(self):
            self.routes = iter(["returns", "orders"])
            self.seen = []

        def invoke(self, messages):
            self.seen.append([m.text for m in messages[1:]])
            return {"asks": [{"agent": next(self.routes), "request": "it"}]}

    router = Switch()
    monkeypatch.setattr(
        cli,
        "build_agent",
        lambda checkpointer: build_agent(
            router=router,
            returns_model=GenericFakeChatModel(messages=iter([AIMessage("Hoodie or jeans?")])),
            orders_model=GenericFakeChatModel(messages=iter([AIMessage("Delivered Dec 17.")])),
            checkpointer=checkpointer,
        ),
    )

    cli.main(["refund the blue thing", "wait, where's my jeans order?"])

    assert capsys.readouterr().out == (
        "you> refund the blue thing\ncartwise> Hoodie or jeans?\n[answered by: returns]\n"
        "you> wait, where's my jeans order?\ncartwise> Delivered Dec 17.\n[answered by: orders]\n"
    )
    # The second message was routed with the first turn in view.
    assert router.seen[1] == ["refund the blue thing", "Hoodie or jeans?", "wait, where's my jeans order?"]


def test_one_request_fails_when_no_model_is_available(monkeypatch):
    class NoModel:
        def invoke(self, messages):
            raise AllModelsUnavailable("all out")

    use_model(monkeypatch, NoModel(), agent="orders")
    with pytest.raises(SystemExit, match="all out"):
        cli.main(["the blue thing"])


def test_chat_asks_before_a_refund_and_a_no_keeps_the_order(monkeypatch, capsys):
    call = {"name": "issue_refund", "args": {"order_id": "1002"}, "id": "call_1"}
    use_model(
        monkeypatch,
        GenericFakeChatModel(
            messages=iter(
                [AIMessage("", tool_calls=[call]), AIMessage("Okay, no refund.")]
            )
        ),
    )
    answers = iter(["refund my blue hoodie", "n"])

    def fake_input(prompt=""):
        answer = next(answers, None)
        if answer is None:
            raise EOFError  # like pressing Ctrl+D, which ends the chat
        print(prompt + answer)
        return answer

    monkeypatch.setattr("builtins.input", fake_input)

    cli.chat(cli.build_agent(checkpointer=InMemorySaver()))

    out = capsys.readouterr().out
    assert "cartwise> Refund order 1002 (blue hoodie, size L, $45.00, ordered Dec 15, 2026)? [y/N] n" in out
    assert "cartwise> Okay, no refund." in out
    assert orders.get_order("1002").status == "delivered"


def test_one_request_declines_refunds(monkeypatch, capsys):
    call = {"name": "issue_refund", "args": {"order_id": "1002"}, "id": "call_1"}
    use_model(
        monkeypatch,
        GenericFakeChatModel(
            messages=iter([AIMessage("", tool_calls=[call]), AIMessage("Not refunded.")])
        ),
    )
    cli.main(["refund my blue hoodie"])

    out = capsys.readouterr().out
    assert "Refund order 1002 (blue hoodie, size L, $45.00, ordered Dec 15, 2026)? [y/N] no (from --approve)" in out
    assert orders.get_order("1002").status == "delivered"


def test_one_request_with_approve_yes_refunds(monkeypatch, capsys):
    call = {"name": "issue_refund", "args": {"order_id": "1002"}, "id": "call_1"}
    use_model(
        monkeypatch,
        GenericFakeChatModel(
            messages=iter([AIMessage("", tool_calls=[call]), AIMessage("Refunded.")])
        ),
    )
    cli.main(["--approve", "yes", "refund my blue hoodie"])

    out = capsys.readouterr().out
    assert "Refund order 1002 (blue hoodie, size L, $45.00, ordered Dec 15, 2026)? [y/N] yes (from --approve)" in out
    assert orders.get_order("1002").status == "refunded"


def test_a_multi_ask_message_prints_one_reply_and_both_agents(monkeypatch, capsys):
    class Both:
        def invoke(self, messages):
            return {
                "asks": [
                    {"agent": "orders", "request": "where's my jeans order"},
                    {"agent": "returns", "request": "refund the hoodie"},
                ]
            }

    monkeypatch.setattr(
        cli,
        "build_agent",
        lambda checkpointer: build_agent(
            router=Both(),
            orders_model=GenericFakeChatModel(messages=iter([AIMessage("Jeans: delivered.")])),
            returns_model=GenericFakeChatModel(
                messages=iter(
                    [
                        AIMessage(
                            "",
                            tool_calls=[
                                {"name": "issue_refund", "args": {"order_id": "1002"}, "id": "c1"}
                            ],
                        ),
                        AIMessage("Hoodie: ready for your yes."),
                    ]
                )
            ),
            checkpointer=checkpointer,
        ),
    )

    cli.main(["--approve", "yes", "where's my jeans order and refund the hoodie"])

    # Both answers first, then the question, then what happened.
    assert capsys.readouterr().out == (
        "you> where's my jeans order and refund the hoodie\n"
        "cartwise> Jeans: delivered.\n\nHoodie: ready for your yes.\n"
        "cartwise> Refund order 1002 (blue hoodie, size L, $45.00, ordered Dec 15, 2026)?"
        " [y/N] yes (from --approve)\n"
        "cartwise> Done: order 1002 (blue hoodie) is refunded, $45.00.\n"
        "[answered by: orders, returns]\n"
        "[refund of order 1002: done after 1 tries, money moved 1 time(s)]\n"
    )
    assert orders.get_order("1002").status == "refunded"


def test_two_refunds_take_a_worded_answer(monkeypatch, capsys):
    calls = [
        {"name": "issue_refund", "args": {"order_id": "1002"}, "id": "c1"},
        {"name": "issue_refund", "args": {"order_id": "1003"}, "id": "c2"},
    ]
    use_model(
        monkeypatch,
        GenericFakeChatModel(
            messages=iter([AIMessage("", tool_calls=calls), AIMessage("Both are ready.")])
        ),
    )
    cli.main(["--approve", "the jeans", "refund the hoodie and the jeans"])

    out = capsys.readouterr().out
    assert ", or both? [name which, both, or none] the jeans (from --approve)" in out
    assert orders.get_order("1003").status == "refunded"
    assert orders.get_order("1002").status == "delivered"


@pytest.mark.parametrize("fault, status, moved", [
    ("timeout_after_pay", "done after 2 tries", 1),
    ("crash_after_pay", "done after 2 tries", 1),
    ("down", "still pending after 3 tries", 0),
])
def test_a_fault_shows_the_retries_and_how_often_money_moved(monkeypatch, capsys, fault, status, moved):
    call = {"name": "issue_refund", "args": {"order_id": "1002"}, "id": "call_1"}
    use_model(
        monkeypatch,
        GenericFakeChatModel(messages=iter([AIMessage("", tool_calls=[call]), AIMessage("Ready.")])),
    )
    cli.main(["--fault", fault, "--approve", "yes", "refund my blue hoodie"])

    out = capsys.readouterr().out
    assert out.startswith(f"[fault: {fault}]\n")
    assert f"[refund of order 1002: {status}, money moved {moved} time(s)]" in out


def test_an_unknown_fault_is_refused(monkeypatch):
    with pytest.raises(SystemExit):
        cli.main(["--fault", "typo", "hello"])
