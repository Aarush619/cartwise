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

The tests need no API key. To chat with the agent, set a free Groq key first
(get one at [console.groq.com/keys](https://console.groq.com/keys)):

```bash
export GROQ_API_KEY=...
python -m cartwise
```

Try "I want to return the blue thing I ordered last week". Two orders match, so the
agent should ask which one you mean.

### In Codespaces

Save the key as a Codespaces secret instead of exporting it:

1. In your GitHub account, open **Settings → Codespaces → Secrets → New secret**.
2. Name it `GROQ_API_KEY`, paste the key, and give it access to this repository.
   If you already have the secret for another repository, just add this one to its access list.
3. Create a codespace, or restart one that is already running so it picks up the secret.

Never commit the key.

### From GitHub Actions

1. In this repository, open **Settings → Secrets and variables → Actions → New repository
   secret** and add `GROQ_API_KEY`. This is separate from the Codespaces secret.
2. Open **Actions → Live run → Run workflow**, change the request if you like, and run it.
3. The reply is in the log of the **Ask Cartwise** step. Logs of a public repository are public.

To send one request from a terminal: `python -m cartwise "the blue thing I ordered last week"`.

## Models

Free models have daily limits, so the agent tries these in order. It moves on when a
model is out of daily quota, unavailable or retired.

| Order | Model | Needs |
|---|---|---|
| 1 | GPT-OSS 120B on Groq | `GROQ_API_KEY` |
| 2 | GPT-OSS 20B on Groq | `GROQ_API_KEY` |
| 3 | Mistral Small | `MISTRAL_API_KEY` (optional) |
| 4 | Gemini Flash | `GOOGLE_API_KEY` (optional) |

To override the list, set `MODELS` (comma-separated, tried in order) or `MODEL` (just
one, no failover):

```bash
MODELS="groq:openai/gpt-oss-20b,mistralai:mistral-small-latest" python -m cartwise
```

## Layout

| Path | What it holds |
|---|---|
| `cartwise/agents/` | LangGraph agents. `support.py` is the only one so far. |
| `cartwise/llm_failover.py` | The model list and failover, adapted from [JobPilot](https://github.com/Aarush619/jobpilot). |
| `cartwise/tools/` | The tools the agent can call. |
| `cartwise/backend/` | Fake orders and the return rules table. |
| `evals/` | Eval cases. There is no runner yet. |
| `tests/` | Tests for the backend, the tools, the failover, the graph wiring and the command line. |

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
