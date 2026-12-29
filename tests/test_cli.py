"""One-shot mode, with a fake model."""

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from cartwise import __main__ as cli
from cartwise.agents.support import build_agent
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
