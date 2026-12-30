"""Fake models for the tests. Nothing here calls a provider."""

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from cartwise.agents.orchestrator import build_agent


class FakeRouter:
    """Gives each route in turn and records what the orchestrator showed it.

    A route can be a dict like to("returns"), or anything else to test
    answers the router should never give. Asking for more routes than were
    scripted raises, so a test also proves the router wasn't asked again.
    """

    def __init__(self, *routes):
        self.routes = list(routes)
        self.seen = []

    def invoke(self, messages):
        self.seen.append(messages)
        if not self.routes:
            raise AssertionError("the orchestrator was asked to route again")
        return self.routes.pop(0)


class Unused:
    """A worker model that must not be called in this test."""

    def __init__(self, name):
        self.name = name

    def invoke(self, messages):
        raise AssertionError(f"the {self.name} agent should not have run")


def to(*agents: str, requests=None) -> dict:
    """A route with one ask per agent named, e.g. to("orders", "returns")."""
    requests = requests or [f"the {agent} part" for agent in agents]
    return {"asks": [{"agent": a, "request": r} for a, r in zip(agents, requests)]}


def scripted(*messages):
    return GenericFakeChatModel(messages=iter(messages))


def refund_call(order_id: str, call_id: str = "call_1") -> AIMessage:
    call = {"name": "issue_refund", "args": {"order_id": order_id}, "id": call_id}
    return AIMessage("", tool_calls=[call])


def tool_call(name: str, args: dict, call_id: str = "call_1") -> AIMessage:
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": call_id}])


def cartwise(router, orders=None, returns=None, checkpointer="memory"):
    """The real graph with fake models. Any worker left out fails the test if used."""
    return build_agent(
        router=router,
        orders_model=orders or Unused("orders"),
        returns_model=returns or Unused("returns"),
        checkpointer=InMemorySaver() if checkpointer == "memory" else checkpointer,
    )


class Recording:
    """Wraps a worker model and records every message list it was shown."""

    def __init__(self, model):
        self.model = model
        self.seen = []

    def invoke(self, messages, *args, **kwargs):
        self.seen.append(list(messages))
        return self.model.invoke(messages, *args, **kwargs)

    def system_prompts(self) -> list[str]:
        return [messages[0].text for messages in self.seen]
