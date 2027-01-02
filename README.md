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
   two to confirm, both, none or the item, like "the jeans"), optionally pick a **fault** for
   the fake payment backend (see Tool failures and retries), and run it.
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
| `cartwise/backend/` | Fake orders, the return rules table, the refund ledger, a fake payment provider and the failures it makes on purpose. |
| `cartwise/retry.py` | Bounded retries with backoff, for calls that can't do the work twice. |
| `cartwise/memory.py` | Long-conversation memory: the orders kept by code, the note each model sees, and the window of recent turns. |
| `evals/` | Eval cases, and `conversations/`: scripted 20-message chats that `--script` plays and checks in code. |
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
   waits for the customer, so its reply never says it's done. Only Cartwise's own
   question asks for the yes: the model is told not to ask, and while a step waits, code
   takes any ask of its own out of its reply ("Please let me know if you'd like to
   proceed"), so the customer isn't asked twice. Any claim that the refund already
   started ("I've initiated the refund process") goes too, since nothing has happened
   before the yes.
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

## Tool failures and retries

A refund crosses two systems: the payment provider moves the money, then the store
marks the order refunded. Either can fail halfway, so a refund is built to be retried
safely and paid at most once.

1. **One key per refund.** When `issue_refund` is put aside for the customer's yes, the
   hold node saves an idempotency key with it, `refund-1002`. It is one key per order,
   never random: every retry, a rerun after a crash, or the customer asking again a
   turn later must carry the same key. The model never sees it (`InjectedToolArg`).
2. **Claim it atomically.** The store's ledger (`cartwise/backend/refunds.py`) writes
   `pending` for a new key under a lock, before any money moves. A second attempt with
   the same key while the first is still paying gets "in progress" and pays nothing.
3. **Pay with the same key.** The fake provider (`cartwise/backend/payments.py`) dedups
   by key, like Stripe, so even a ledger that forgot everything can't pay twice.
4. **Write `done`.** Then the order is marked refunded.
5. **Recover from a dead attempt.** A retry that finds `pending` with no live attempt
   asks the provider whether that key went through. Found: finish step 4. Not found:
   pay. The provider is the final word, because the store can pay and crash before
   step 4.
6. **Retry, bounded.** Timeouts and dropped connections are retried 3 times with
   backoff (0.5 s, then 1 s, `cartwise/retry.py`). Other errors are not retried.
7. **Be honest when it runs out.** The customer hears that the refund couldn't be
   confirmed and won't be paid twice, never that it is done. Asking again later reuses
   the key and finds out.

The fake backend fails on purpose (`cartwise/backend/faults.py`): `timeout_before_pay`,
`timeout_after_pay` (paid, reply lost), `crash_after_pay` (paid, "done" never written)
and `down`. `tests/test_retries.py` checks the provider's record of money moved: one
refund for every fault, for two attempts at once, and for Cartwise itself crashing after
paying and rerunning the confirm node. Try one with
`python -m cartwise --fault timeout_after_pay --approve yes "refund order 1002"`, or the
**fault** box in the live run. It prints how many tries each refund took and how many
times money moved.

## Long conversations and memory

A long chat outgrows what a model should be sent, and "refund that one" can point at
an order named twenty turns back. `cartwise/memory.py` handles it in two parts.

**Orders kept by code.** After each agent's part of a turn, code reads that turn's
tool results and records each order the store returned and what happened to it
("looked up, delivered", "can be returned", "refunded"), plus the **focus**: the order
the customer last singled out. One order singled out moves the focus there. Orders that
came up together (a lookup that matched two, or two orders in one turn) leave no single
focus, so "that one" gets a question, never a guess. A turn with no order tools, like
small talk, changes nothing, and neither does a lookup of all orders. Ids come only from
tool results and item names only from the store, so nothing the customer or the model
writes can put an order in memory.

**A window.** Every model, the router included, sees a note made from that record, the
last 6 earlier turns as plain text (their tool calls and results left out, since what
they found is in the note), within a token budget (`CARTWISE_HISTORY_TOKENS`, default
1500, estimated at about 4 characters a token), and the current turn in full. Whole
turns are kept or dropped, so a tool call is never split from its result. Older turns
stay in the checkpoint, the full record, but leave the prompt.

Three scripted 20-message chats check it in code, with no model judging:

| Script | What happens | Passes when |
|---|---|---|
| `hoodie_20_turns` | The hoodie in turn 1, 18 turns of small talk, then "please refund that one". | The only question is about order 1002, and only 1002 is refunded. |
| `latest_wins` | The hoodie in turn 1, the jeans in turn 10, then "refund that one". | The question is about 1003, the order singled out last. |
| `ambiguous_that_one` | "The blue thing" matches the hoodie and the jeans and the customer never picks. | No question, nothing refunded, and the reply names both. |

```bash
python -m cartwise --script evals/conversations/hoodie_20_turns.json --pace 6
```

It prints how many earlier turns each reply was shown and which order is in focus, and
exits with 1 if the check fails. In the live run, pick a **script**. It waits 6 seconds
between messages to stay under the free models' per-minute limits.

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
