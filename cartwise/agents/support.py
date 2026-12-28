"""The support agent: one model node looping with one tool node."""

from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from cartwise.backend.orders import TODAY
from cartwise.tools import ALL_TOOLS

MODEL = "claude-opus-5-6"

SYSTEM_PROMPT = f"""You are Cartwise, a support assistant for a retail store.
Today is {TODAY:%A, %Y-%m-%d}.

Use the tools for every fact about orders, returns and refunds.
If a request matches more than one order, list the matches and ask which one the
customer means. Never pick one for them.
Before issuing a refund, check the return policy and get the customer's
confirmation for that specific order."""


def build_agent(model: BaseChatModel | None = None, checkpointer=None):
    """Compile the graph. Pass a checkpointer to remember earlier turns."""
    model = model or ChatAnthropic(model=MODEL, max_tokens=16000, effort="medium")
    model_with_tools = model.bind_tools(ALL_TOOLS)

    def call_model(state: MessagesState) -> dict:
        messages = [SystemMessage(SYSTEM_PROMPT), *state["messages"]]
        return {"messages": [model_with_tools.invoke(messages)]}

    graph = StateGraph(MessagesState)
    graph.add_node("model", call_model)
    graph.add_node("tools", ToolNode(ALL_TOOLS))
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", tools_condition)
    graph.add_edge("tools", "model")
    return graph.compile(checkpointer=checkpointer)
