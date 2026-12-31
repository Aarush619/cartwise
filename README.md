# Cartwise

A retail assistant built with [LangGraph](https://github.com/langchain-ai/langgraph).
It is a small multi-agent system: an orchestrator hands each request in a customer
message to an orders agent or a returns agent, over a fake in-memory backend. There is no RAG: every
fact comes from a tool.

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
2. Open **Actions → Live run → Run workflow**, change the request if you like, pick the
   answer to a confirmation question under **approve** (no by default: yes or no, or with
   two to confirm, both, none or the item, like "the jeans"), and run it.
3. The reply is in the log of the **Ask Cartwise** step. Logs of a public repository are public.

To send one request from a terminal: `python -m cartwise "the blue thing I ordered last week"`.
Pass more than one to send them in a row in the same conversation, for example
`python -m cartwise "refund the blue thing" "wait, where's my jeans order?"`. After each
reply it prints which agent answered. The **then** box in the live run sends a second message.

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
| `cartwise/agents/` | `orchestrator.py` (the router and the whole graph), `orders.py`, `returns.py`, `models.py`. |
| `cartwise/approvals.py` | Steps that need a yes: the hold, the one question at the end, and reading the answer. |
| `cartwise/llm_failover.py` | The model list and failover, adapted from [JobPilot](https://github.com/Aarush619/jobpilot). |
| `cartwise/tools/` | The tools the agent can call. |
| `cartwise/backend/` | Fake orders and the return rules table. |
| `evals/` | Eval cases. There is no runner yet. |
| `tests/` | Tests for the backend, the tools, the failover, the routing, the refund approval and the command line. |

## Tools

| Tool | What it does |
|---|---|
| `lookup_order` | Finds orders by ID, item or color, and returns every match. |
| `check_return_policy` | Says whether an order can be returned, and why. |
| `issue_refund` | Refunds an order. It checks the policy itself, so the model can't bypass it, and it only runs after the customer says yes (see Approvals). |

## Agents

```
START -> orchestrator -> orders  <-> orders_tools                -> next_ask
                      -> returns <-> returns_tools / hold        -> next_ask
next_ask -> confirm (one question about every step waiting for a yes) -> END
                      -> END (its own short reply, e.g. to "hi")
next_ask -> the next agent with a request in this message, or END
```

| Agent | Tools | Job |
|---|---|---|
| orchestrator | none | Reads the conversation and splits the latest message into requests, one per agent. |
| orders | `lookup_order` | Finds orders and says where they are. Can't change anything. |
| returns | `lookup_order`, `check_return_policy`, `issue_refund` | Returns and refunds, with the pause below. |

**How the orchestrator decides.** Every new customer message starts at the orchestrator.
Its model answers with a `Route` object, not with free text or a tool call, so the choice
is a typed value that code checks. A `Route` holds a list of asks, one for each request in
the message, each with an `agent` (`orders`, `returns` or `none`) and that request's own
words; with no asks it holds a short reply instead. It reads only the customer's messages
and the replies they saw, plus one line saying which agent replied last, so a short answer
like "the hoodie" goes back to the agent that asked. Anything that isn't a valid `Route`
gets a fixed "orders or returns?" reply and runs no tool.

**More than one request in a message.** "Where's my jeans order and refund the hoodie" is
two asks: orders gets "where's my jeans order", returns gets "refund the hoodie". The agents
run one after the other, in the customer's order, and each is told which part is its own,
so it doesn't act on the rest. Asks for the same agent are merged into one, so "refund the
hoodie and the jeans" is one returns run that can refund both, with a pause for each. A
`none` ask next to a real one (the "hi" in "hi, where are my jeans?") is dropped. When more
than one agent answered, code joins their replies into one, in that order, without a model
rewording them. A refund never pauses the turn halfway: it waits, every agent answers, and
the question comes at the end (see below). A message with one request runs exactly as
before, with no extra note to the agent.

**How state and messages pass.** All agents share one state: the message list,
`active_agent`, and for a message with several requests, the part the running agent
answers (`focus`), the asks still to run (`pending`), the agents that ran (`turn_agents`),
and the steps waiting for a yes (`awaiting`). A hand-off is only `active_agent` plus a `Command(goto=...)`; the
orchestrator adds no message, so the agent it picks reads the same history, including
what the other agent looked up earlier. Each agent sees that history under its own system
prompt, and can only run the tools its own tool node holds.

**Safety doesn't depend on routing.** Only the returns agent has `issue_refund`, and only
through the hold and the question. A wrong route to the orders agent can't refund
anything: its tool node answers an `issue_refund` call with an error. The answer to the
question is resumed, not routed, so it never reaches the orchestrator.

Each agent has its own failover list, but they share the record of models that are out
for the run, so a model out of daily quota is found once, not three times.

## Approvals

The customer's yes is part of the graph, not just the prompt, and the question comes
last, after every answer, so it isn't buried. Steps that need a yes are listed in
`cartwise/approvals.py` (`ACTIONS`); today that is `issue_refund`. Adding another tool
there makes it wait for a yes the same way.

1. The customer asks: "where's my jeans order and refund the hoodie".
2. The orders agent answers the jeans part. The returns agent looks the hoodie up and
   calls `issue_refund` for order 1002.
3. The `hold` node doesn't run it. It sets the call aside and tells the model the refund
   waits for the customer, so its reply says it's ready, not done.
4. When every agent has answered, the `confirm` node shows the reply, then asks one
   question with LangGraph's `interrupt()` and saves the run in the checkpointer. The
   question is built from the store's own record for each order ID (item, size, price,
   order date), never from the model's words, so a wrong ID shows what that order really
   is: "Refund order 1002 (blue hoodie, size L, $45.00, ordered Dec 15, 2026)? [y/N]".
5. Code reads the answer, runs only the approved steps through the tool (`issue_refund`
   checks the policy again), and reports what each tool returned: "Done: order 1002 (blue
   hoodie) is refunded, $45.00." On anything else nothing runs: "Order 1002 (blue hoodie)
   was not refunded."

**Two or more steps.** They share one question that names each: "Refund order 1002
(...), refund order 1003 (...), or both?". The answer has to say which: "both", "none",
"the hoodie", "1003". A bare "yes" or "go ahead" isn't a guess: Cartwise asks once more,
"Which should I go ahead with: refund order 1002, refund order 1003, both, or none?", and
if that answer is still unclear, nothing runs. An answer like "the hoodie, not the jeans"
counts as unclear too, and so does a name that fits two steps. A future button UI can
answer with the steps' ids instead of words.

A model that skips `check_return_policy`, or forgets to ask, still can't refund without
that yes. An order that can't be refunded anyway (unknown, past its window, already
refunded) skips the question and is refused by `issue_refund`, so a second refund of the
same order does nothing. The question needs a checkpointer to save the run; without one,
the run stops at the question and can't be resumed, so nothing is refunded. One-shot mode
(`python -m cartwise "..."`) has nobody to ask, so it answers with `--approve`, which is
`no` unless you pass `--approve yes` (or `both`, or an item, with two to confirm).

### If the process crashes halfway through a refund

Today a refund is one dictionary write in one process, so there is no halfway: either
the order is marked refunded or nothing happened, and a crash wipes every order back
to the seed data anyway.

A real store would have two steps in two systems: send the money back through the
payment provider, then mark the order refunded in the database. A crash between them,
or LangGraph re-running the tool node when a run is resumed from its last checkpoint,
could send the money twice. The usual guard:

1. Before moving money, write a refund row keyed by the order ID (unique), with
   status `pending`. If the row already exists, this is a retry: don't create a new one.
2. Call the payment provider with an idempotency key taken from that row, such as
   `refund-1002`. Providers like Stripe return the first refund again for a repeated
   key instead of making a new one.
3. Mark the row and the order `refunded`.

Every retry then reuses the same key, so the money moves at most once. This is also why
the `confirm` node changes nothing before the answers: LangGraph runs a paused node again
from the top when it resumes.

## Fake backend

- All orders belong to one customer and reset when the process restarts.
- Each order has a price, and a size where the item has one (not headphones or gift cards).
- The store's date is fixed at 2026-12-21, so return windows don't drift.
- Return windows count from the order date: 30 days for apparel and footwear, 15 for
  electronics. Gift cards are final sale.

## Next

1. Return flow end to end
2. Eval runner, including the routing cases
3. Let a worker agent hand a request back to the orchestrator mid-turn (today the
   next customer message is routed again instead)
