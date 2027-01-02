"""The orchestrator and the whole graph: one front desk, two worker agents.

    START -> orchestrator -> orders  <-> orders_tools               -> next_ask
                          -> returns <-> returns_tools / hold       -> next_ask
                          -> END (a short reply of its own, e.g. to "hi")
    next_ask -> the next agent with an ask in this message,
             -> confirm, if a step is waiting for a yes, -> END
             -> END

Every new customer message starts at the orchestrator. It reads the conversation
and splits the latest message into asks, one per agent: "where's my jeans order and
refund the hoodie" is an orders ask and a returns ask. Each agent runs its own tool
loop in turn, in the customer's order, and when more than one agent answered, their
replies are joined into one reply. The orchestrator never calls a store tool and
never writes a message unless it answers the customer itself.

A step that needs a yes (a refund) isn't run by its agent. It waits, and after every
agent has answered, the confirm node asks one question about all waiting steps at
the end of the reply. The answer is not a new message: resuming with
Command(resume=...) continues the confirm node, so the orchestrator is not asked again.

Long conversations (see cartwise/memory.py): after each agent's part, code records
the orders that turn's tool results named, and which one the customer singled out.
Every model sees a note made from that record, the last few earlier turns as plain
text within a token budget, and the current turn in full. Older turns stay in the
checkpoint but are left out of the prompt.
"""

from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, SystemMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command
from pydantic import BaseModel, Field, ValidationError

from cartwise import approvals, memory
from cartwise.agents import orders as orders_agent
from cartwise.agents import returns as returns_agent
from cartwise.agents.models import make_model, make_router
from cartwise.llm_failover import FailoverModel, models_from_env

ORCHESTRATOR = "orchestrator"
NEXT_ASK = "next_ask"
AGENTS = (orders_agent.NAME, returns_agent.NAME)


class CartwiseState(MessagesState):
    """What every node shares: the one message list, and who handles this turn.

    active_agent: the agent running now, or the one that replied last.
    focus: the part of the latest message the running agent should answer, set only
        when the message held asks for more than one agent.
    pending: the asks still to run this turn, each {"agent": ..., "request": ...}.
    turn_agents: every agent that has run this turn, in order.
    awaiting: steps that need the customer's yes, asked about at the end of the turn.
    memory: orders the conversation has covered and the one in focus, kept by code
        (see cartwise/memory.py).
    context: how much history the models were shown this turn, for the logs.
    """

    active_agent: str | None
    awaiting: list[dict]
    context: dict
    memory: dict
    focus: str | None
    pending: list[dict]
    turn_agents: list[str]


class Ask(BaseModel):
    """One request in the customer's latest message, and the agent that handles it."""

    agent: Literal["orders", "returns", "none"] = Field(
        description="orders, returns, or none if neither agent is needed for this request"
    )
    request: str = Field(
        default="",
        description="This request in the customer's own words, without the other requests.",
    )


class Route(BaseModel):
    """Who handles the customer's latest message: one ask for each request in it."""

    asks: list[Ask] = Field(
        default_factory=list,
        description="One ask per request in the latest message, in the customer's order. "
        "Empty if neither agent is needed.",
    )
    reply: str = Field(
        default="",
        description="Only when no agent is needed: a short reply to the customer.",
    )


ROUTER_PROMPT = """You are the front desk of Cartwise, a support assistant for a retail store.
You don't answer questions about orders yourself. Decide who handles the customer's
latest message, as a list of asks, one for each request in it:
- orders: finding orders, what was ordered, when, whether it has arrived.
- returns: returns, refunds, and whether something can be returned.
If the message has more than one request, give each its own ask, in the customer's
order, with that request's own words, and never leave one out:
"where's my jeans order and refund the hoodie" is an orders ask "where's my jeans
order" and a returns ask "refund the hoodie".
If neither agent is needed, like a greeting or something the store can't help with,
leave the asks empty and write a short, friendly reply that says what you can help with.
Read the whole conversation: a short answer such as "the hoodie" or "yes" carries on
the request before it, so send it to the agent that asked. But if the latest message
changes the subject, even in the middle of another request, route the new subject:
"wait, where's my jeans order?" goes to orders, whoever asked the last question.
{last_turn}"""

# Added to an agent's own prompt when the message held asks for more than one agent,
# so each agent answers its own part and leaves the rest to the next one.
FOCUS_NOTE = """

The customer's latest message has more than one request, and another agent handles
the others. Answer only this part of it: "{focus}"
Don't act on the other requests and don't say they will be handled; that is done for you."""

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


def last_turn_note(active_agent: str | None, turn_agents=None) -> str:
    agents = [a for a in (turn_agents or []) if a in AGENTS]
    if len(agents) > 1:
        return (
            "The last reply answered several requests at once, from the "
            + " and the ".join(agents)
            + f" agents. The {active_agent} agent answered last."
        )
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


def plan(route: Route) -> list[dict]:
    """The asks to run, one per agent, in the order the customer gave them.

    Asks for "none" are dropped, and two asks for the same agent become one, so
    "refund the hoodie and the jeans" is a single returns ask that can refund both.
    """
    by_agent: dict[str, list[str]] = {}
    for ask in route.asks:
        if ask.agent in AGENTS:
            by_agent.setdefault(ask.agent, []).append(ask.request.strip())
    return [
        {"agent": agent, "request": "; ".join(r for r in requests if r)}
        for agent, requests in by_agent.items()
    ]


def latest_replies(messages) -> list[AIMessage]:
    """The replies the customer would see since their latest message."""
    since = 0
    for i, message in enumerate(messages):
        if isinstance(message, HumanMessage):
            since = i + 1
    return [
        m for m in messages[since:] if isinstance(m, AIMessage) and not m.tool_calls and m.text
    ]


def combine_replies(state) -> list:
    """When more than one agent answered this turn, join their replies into one.

    The joined reply is plain code, not a model call, so nothing is reworded or
    added: each agent's answer is there as it wrote it, in the order they ran.
    """
    replies = latest_replies(state["messages"])
    if len(state.get("turn_agents") or []) < 2 or len(replies) < 2:
        return []
    joined = AIMessage("\n\n".join(m.text.strip() for m in replies))
    return [*(RemoveMessage(id=m.id) for m in replies), joined]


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
        prompt = ROUTER_PROMPT.format(
            last_turn=last_turn_note(state.get("active_agent"), state.get("turn_agents"))
        ) + memory.note(state.get("memory"))
        shown, context = memory.window(state["messages"])
        route = read_route(router.invoke([SystemMessage(prompt), *conversation(shown)]))
        asks = plan(route) if route is not None else []
        if not asks:
            text = (route.reply.strip() if route is not None else "") or FALLBACK_REPLY
            return Command(
                goto=END,
                update={
                    "messages": [AIMessage(text)],
                    "active_agent": ORCHESTRATOR,
                    "focus": None,
                    "pending": [],
                    "turn_agents": [ORCHESTRATOR],
                    "awaiting": [],
                    "context": context,
                },
            )
        first, *rest = asks
        # The hand-off is only a pointer in state. The agent reads the same messages.
        return Command(
            goto=first["agent"],
            update={
                "active_agent": first["agent"],
                "focus": first["request"] if rest else None,
                "pending": rest,
                "turn_agents": [first["agent"]],
                "awaiting": [],
                "context": context,
            },
        )

    def next_ask(state: CartwiseState) -> Command:
        """After an agent replies: run the next ask of this message, or finish the turn."""
        pending = state.get("pending") or []
        # What this agent's tools found goes into memory before anyone else runs.
        remembered = memory.remember(state.get("memory"), state["messages"])
        if pending:
            ask, *rest = pending
            return Command(
                goto=ask["agent"],
                update={
                    "active_agent": ask["agent"],
                    "focus": ask["request"],
                    "pending": rest,
                    "turn_agents": [*(state.get("turn_agents") or []), ask["agent"]],
                    "memory": remembered,
                },
            )
        # Any question about steps that need a yes comes last, after every answer.
        after = approvals.CONFIRM_NODE if state.get("awaiting") else END
        return Command(
            goto=after,
            update={"messages": combine_replies(state), "focus": None, "memory": remembered},
        )

    def confirm(state: CartwiseState) -> Command:
        """Ask about the waiting steps (cartwise/approvals.py), then record in memory
        what the answer did, read from the store."""
        command = approvals.confirm(state)
        turn_no = len(memory.turns(state["messages"]))
        remembered = memory.after_answer(state.get("memory"), state.get("awaiting") or [], turn_no)
        return Command(goto=command.goto, update={**command.update, "memory": remembered})

    def worker(model, prompt, holds=False):
        def call_model(state: CartwiseState) -> dict:
            system = prompt
            if state.get("focus"):
                system += FOCUS_NOTE.format(focus=state["focus"])
            system += memory.note(state.get("memory"))
            shown, _ = memory.window(state["messages"])
            message = model.invoke([SystemMessage(system), *shown])
            if holds:
                # Only Cartwise's question asks for the yes, never the model's reply.
                message = approvals.clean_reply(message, state.get("awaiting") or [])
            return {"messages": [message]}

        return call_model

    graph = StateGraph(CartwiseState)
    graph.add_node(ORCHESTRATOR, orchestrate, destinations=(*AGENTS, END))
    graph.add_node(NEXT_ASK, next_ask, destinations=(*AGENTS, approvals.CONFIRM_NODE, END))
    graph.add_node(approvals.CONFIRM_NODE, confirm, destinations=(END,))

    graph.add_node(orders_agent.NAME, worker(orders_model, orders_agent.PROMPT))
    graph.add_node(orders_agent.TOOLS_NODE, ToolNode(orders_agent.TOOLS))
    graph.add_conditional_edges(
        orders_agent.NAME,
        orders_agent.route_after_model,
        {orders_agent.TOOLS_NODE: orders_agent.TOOLS_NODE, END: NEXT_ASK},
    )
    graph.add_edge(orders_agent.TOOLS_NODE, orders_agent.NAME)

    graph.add_node(returns_agent.NAME, worker(returns_model, returns_agent.PROMPT, holds=True))
    graph.add_node(
        returns_agent.HOLD_NODE,
        approvals.hold_node(returns_agent.TOOLS, after=returns_agent.NAME),
        destinations=(returns_agent.NAME,),
    )
    graph.add_node(returns_agent.TOOLS_NODE, ToolNode(returns_agent.TOOLS))
    graph.add_conditional_edges(
        returns_agent.NAME,
        returns_agent.route_after_model,
        {
            returns_agent.HOLD_NODE: returns_agent.HOLD_NODE,
            returns_agent.TOOLS_NODE: returns_agent.TOOLS_NODE,
            END: NEXT_ASK,
        },
    )
    graph.add_edge(returns_agent.TOOLS_NODE, returns_agent.NAME)

    graph.add_edge(START, ORCHESTRATOR)
    return graph.compile(checkpointer=checkpointer)
