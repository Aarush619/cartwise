# Cartwise

A retail assistant built with [LangGraph](https://github.com/langchain-ai/langgraph).
It is meant to grow into a multi-agent system. Today it has one support agent with
three tools and a fake in-memory backend. There is no RAG: every fact comes from a tool.

## Setup

Needs Python 3.11 or later.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

The tests need no API key. To chat with the agent, set one first:

```bash
export ANTHROPIC_API_KEY=...
python -m cartwise
```

Try "I want to return the blue thing I ordered last week". Two orders match, so the
agent should ask which one you mean.

## Layout

| Path | What it holds |
|---|---|
| `cartwise/agents/` | LangGraph agents. `support.py` is the only one so far. |
| `cartwise/tools/` | The tools the agent can call. |
| `cartwise/backend/` | Fake orders and the return rules table. |
| `evals/` | Eval cases. There is no runner yet. |
| `tests/` | Tests for the backend, the tools and the graph wiring. |

## Tools

| Tool | What it does |
|---|---|
| `lookup_order` | Finds orders by ID, item or color, and returns every match. |
| `check_return_policy` | Says whether an order can be returned, and why. |
| `issue_refund` | Refunds an order. It checks the policy itself, so the model can't bypass it. |

## Fake backend

- All orders belong to one customer and reset when the process restarts.
- The store's date is fixed at 2026-12-21, so return windows don't drift.
- Return windows count from the order date: 30 days for apparel and footwear, 15 for
  electronics. Gift cards are final sale.

## Next

1. Return flow end to end
2. Eval runner
3. More agents
