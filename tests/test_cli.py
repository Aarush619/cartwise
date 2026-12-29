"""The command line, with a fake model."""

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from cartwise import __main__ as cli
from cartwise.agents.support import build_agent
from cartwise.backend import orders
from cartwise.llm_failover import AllModelsUnavailable


def use_model(monkeypatch, model):
    monkeypatch.setattr(
        cli, "build_agent", lambda checkpointer: build_agent(model, checkpointer)
    )


def test_one_request_prints_the_reply(monkeypatch, capsys):
    use_model(
        monkeypatch, GenericFakeChatModel(messages=iter([AIMessage("Which one?")]))
    )
    cli.main(["the blue thing"])
    assert capsys.readouterr().out == "you> the blue thing\ncartwise> Which one?\n"


def test_one_request_fails_when_no_model_is_available(monkeypatch):
    class NoModel:
        def invoke(self, messages):
            raise AllModelsUnavailable("all out")

    use_model(monkeypatch, NoModel())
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
