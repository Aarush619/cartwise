"""The support agent: one model node looping with one tool node."""

from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from cartwise.backend.orders import TODAY
from cartwise.llm_failover import FailoverModel, models_from_env
from cartwise.tools import ALL_TOOLS

SYSTEM_PROMPT = f"""You are Cartwise, a support assistant for a retail store.
Today is {TODAY:%A, %Y-%m-%d}.

Use the tools for every fact about orders, returns and refunds.
If a request matches more than one order, list the matches and ask which one the
customer means. Never pick one for them.
Before issuing a refund, check the return policy and get the customer's
confirmation for that specific order."""


def make_model(name: str):
    """Build one candidate model with the tools bound."""
    return init_chat_model(name).bind_tools(ALL_TOOLS)


def build_agent(model=None, checkpointer=None):
    """Compile the graph.

    model is anything with invoke(messages) that already knows the tools. By default
    it is the failover list. Pass a checkpointer to remember earlier turns.
    """
    model = model or FailoverModel(models_from_env(), make_model)

    def call_model(state: MessagesState) -> dict:
        messages = [SystemMessage(SYSTEM_PROMPT), *state["messages"]]
        return {"messages": [model.invoke(messages)]}

    graph = StateGraph(MessagesState)
    graph.add_node("model", call_model)
    graph.add_node("tools", ToolNode(ALL_TOOLS))
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", tools_condition)
    graph.add_edge("tools", "model")
    return graph.compile(checkpointer=checkpointer)
