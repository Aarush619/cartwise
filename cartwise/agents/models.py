"""Building the real models for each agent. Tests pass fake ones instead."""

from langchain.chat_models import init_chat_model


def make_model(name: str, tools: list):
    """One candidate model for a worker agent, with that agent's tools bound."""
    return init_chat_model(name).bind_tools(tools)


def make_router(name: str, schema):
    """One candidate model for the orchestrator. It answers with a schema object,
    not with text or tool calls, so its decision is a typed value code can check."""
    return init_chat_model(name).with_structured_output(schema)
