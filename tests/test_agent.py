"""Checks the graph wiring with a scripted model. No API key needed."""

import json

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from cartwise.agents.support import build_agent


class ScriptedModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def test_agent_runs_the_tool_and_returns_to_the_model():
    call = {"name": "lookup_order", "args": {"color": "blue"}, "id": "call_1"}
    model = ScriptedModel(
        messages=iter([AIMessage("", tool_calls=[call]), AIMessage("Which one?")])
    )

    result = build_agent(model).invoke({"messages": [("user", "Return the blue one")]})

    _, _, tool_message, reply = result["messages"]
    found = json.loads(tool_message.content)["orders"]
    assert [order["order_id"] for order in found] == ["1002", "1003"]
    assert reply.text == "Which one?"
