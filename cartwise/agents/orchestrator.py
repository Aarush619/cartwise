"""The orchestrator and the whole graph: one front desk, two worker agents.

    START -> orchestrator -> orders  <-> orders_tools               -> END
                          -> returns <-> returns_tools / approve    -> END
                          -> END (a short reply of its own, e.g. to "hi")

Every new customer message starts at the orchestrator. It reads the conversation,
picks one agent, and that agent runs its own tool loop until it replies. The
orchestrator never calls a store tool and never writes a message unless it answers
the customer itself.

A refund pause is not a new message: resuming with Command(resume=...) continues
the paused approve node inside the returns agent, so the yes or no always lands
where the refund was asked for and the orchestrator is not asked again.
"""

from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command
from pydantic import BaseModel, Field, ValidationError

from cartwise.agents import orders as orders_agent
from cartwise.agents import returns as returns_agent
from cartwise.agents.models import make_model, make_router
from cartwise.llm_failover import FailoverModel, models_from_env

ORCHESTRATOR = "orchestrator"
AGENTS = (orders_agent.NAME, returns_agent.NAME)


class CartwiseState(MessagesState):
    """What every node shares: the one message list, and who handled the last turn."""

    active_agent: str | None


class Route(BaseModel):
    """Which agent should handle the customer's latest message."""

    agent: Literal["orders", "returns", "none"] = Field(
        description="orders, returns, or none if neither agent is needed"
    )
    reply: str = Field(
        default="",
        description="Only when agent is none: a short reply to the customer.",
    )


ROUTER_PROMPT = """You are the front desk of Cartwise, a support assistant for a retail store.
You don't answer questions about orders yourself. Pick who handles the customer's
latest message:
- orders: finding orders, what was ordered, when, whether it has arrived.
- returns: returns, refunds, and whether something can be returned.
- none: anything else, like a greeting or something the store can't help with.
  Then write a short, friendly reply that says what you can help with.
Read the whole conversation: a short answer such as "the hoodie" or "yes" carries on
the request before it, so send it to the agent that asked. But if the latest message
changes the subject, even in the middle of another request, route the new subject:
"wait, where's my jeans order?" goes to orders, whoever asked the last question.
{last_turn}"""

# Used when the router's answer can't be read. It runs no tool and moves no money.
FALLBACK_REPLY = (
    "Sorry, I didn't catch that. I can help you find an order or with a return "
    "or refund. Which would you like?"
)


def conversation(messages) -> list:
    """What the orchestrator reads: the customer's messages and the replies they saw.

    Tool calls and tool results are the worker agents' working notes. Leaving them
    out keeps the router's input short and stops it trying to call store tools.
    """
    return [
        m
        for m in messages
        if isinstance(m, HumanMessage)
        or (isinstance(m, AIMessage) and not m.tool_calls and m.text)
    ]


def last_turn_note(active_agent: str | None) -> str:
    if active_agent in AGENTS:
        return f"The last reply came from the {active_agent} agent."
    return "No agent has replied yet."


def read_route(raw) -> Route | None:
    """Check the router's answer in code. Anything that isn't a valid Route is None."""
    if isinstance(raw, Route):
        return raw
    try:
        return Route.model_validate(raw)
    except ValidationError:
        return None


def default_models():
    """The failover list for each agent. They share one record of models that are out
    for the run, so a model out of daily quota is only discovered once."""
    names = models_from_env()
    dead: set[str] = set()
    router = FailoverModel(names, lambda n: make_router(n, Route), dead=dead)
    orders_model = FailoverModel(names, lambda n: make_model(n, orders_agent.TOOLS), dead=dead)
    returns_model = FailoverModel(names, lambda n: make_model(n, returns_agent.TOOLS), dead=dead)
    return router, orders_model, returns_model


def build_agent(router=None, orders_model=None, returns_model=None, checkpointer=None):
    """Compile the graph.

    Each model is anything with invoke(messages). The router returns a Route (or a
    dict shaped like one); the worker models return AIMessages and already know
    their own tools. By default all three use the failover list.

    The refund pause needs a checkpointer to save the paused run; without one, a
    refund stops at the pause and can't be resumed, so nothing is refunded.
    """
    if router is None or orders_model is None or returns_model is None:
        defaults = default_models()
        router = router or defaults[0]
        orders_model = orders_model or defaults[1]
        returns_model = returns_model or defaults[2]

    def orchestrate(state: CartwiseState) -> Command:
        prompt = ROUTER_PROMPT.format(last_turn=last_turn_note(state.get("active_agent")))
        route = read_route(router.invoke([SystemMessage(prompt), *conversation(state["messages"])]))
        if route is None:
            reply = AIMessage(FALLBACK_REPLY)
            return Command(goto=END, update={"messages": [reply], "active_agent": ORCHESTRATOR})
        if route.agent == "none":
            reply = AIMessage(route.reply.strip() or FALLBACK_REPLY)
            return Command(goto=END, update={"messages": [reply], "active_agent": ORCHESTRATOR})
        # The hand-off is only a pointer in state. The agent reads the same messages.
        return Command(goto=route.agent, update={"active_agent": route.agent})

    def worker(model, prompt):
        def call_model(state: CartwiseState) -> dict:
            return {"messages": [model.invoke([SystemMessage(prompt), *state["messages"]])]}

        return call_model

    graph = StateGraph(CartwiseState)
    graph.add_node(ORCHESTRATOR, orchestrate, destinations=(*AGENTS, END))

    graph.add_node(orders_agent.NAME, worker(orders_model, orders_agent.PROMPT))
    graph.add_node(orders_agent.TOOLS_NODE, ToolNode(orders_agent.TOOLS))
    graph.add_conditional_edges(
        orders_agent.NAME, orders_agent.route_after_model, [orders_agent.TOOLS_NODE, END]
    )
    graph.add_edge(orders_agent.TOOLS_NODE, orders_agent.NAME)

    graph.add_node(returns_agent.NAME, worker(returns_model, returns_agent.PROMPT))
    graph.add_node(
        returns_agent.APPROVE_NODE,
        returns_agent.approve_refunds,
        destinations=(returns_agent.TOOLS_NODE, returns_agent.NAME),
    )
    graph.add_node(returns_agent.TOOLS_NODE, ToolNode(returns_agent.TOOLS))
    graph.add_conditional_edges(
        returns_agent.NAME,
        returns_agent.route_after_model,
        [returns_agent.APPROVE_NODE, returns_agent.TOOLS_NODE, END],
    )
    graph.add_edge(returns_agent.TOOLS_NODE, returns_agent.NAME)

    graph.add_edge(START, ORCHESTRATOR)
    return graph.compile(checkpointer=checkpointer)
