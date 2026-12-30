"""Failover between free LLMs, adapted from llm_failover.py in Aarush619/jobpilot.

Free tiers have daily limits per model. A FailoverModel holds an ordered list of
candidates. When one is out of daily quota, unavailable or retired, it moves on to the
next and remembers not to try that model again for the rest of the run.
"""

import os

DEFAULT_MODELS = [
    "groq:openai/gpt-oss-120b",  # first choice
    "groq:openai/gpt-oss-20b",  # same family, smaller, its own daily quota
    "mistralai:mistral-small-latest",  # only if MISTRAL_API_KEY is set
    "google_genai:gemini-flash-latest",  # only if GOOGLE_API_KEY is set
]


def models_from_env() -> list[str]:
    """MODELS (comma-separated, tried in order) > MODEL (just one) > the default list."""
    if os.getenv("MODELS"):
        return [m.strip() for m in os.environ["MODELS"].split(",") if m.strip()]
    if os.getenv("MODEL"):
        return [os.environ["MODEL"]]
    return list(DEFAULT_MODELS)


def has_key(model: str) -> bool:
    """Skip a provider whose API key isn't set, instead of failing on it."""
    provider = model.split(":", 1)[0]
    if provider == "groq":
        return bool(os.getenv("GROQ_API_KEY"))
    if provider == "mistralai":
        return bool(os.getenv("MISTRAL_API_KEY"))
    if provider == "google_genai":
        return bool(os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"))
    return True  # other providers: let the call itself say if a key is missing


def classify(err: Exception) -> str:
    """'dead'  = don't try this model again this run (daily quota, no access, retired)
    'skip'  = only skip it for this call (per-minute limit, overloaded server)
    'raise' = a real bug: stop, don't hide it"""
    status = getattr(err, "status_code", None) or getattr(
        getattr(err, "response", None), "status_code", None
    )
    text = f"{type(err).__name__} {err}".lower()

    def mentions(*phrases: str) -> bool:
        return any(phrase in text for phrase in phrases)

    if status == 429 or mentions("rate limit", "resource_exhausted", "quota"):
        daily = mentions("per day", "(rpd)", "(tpd)", "daily", "quota")
        return "dead" if daily else "skip"
    # One malformed reply says nothing about the next call.
    # OutputParserException: the orchestrator's structured answer didn't parse.
    if mentions(
        "tool_use_failed", "json_validate_failed", "output_parse_failed",
        "outputparserexception",
    ):
        return "skip"
    # Any other 4xx (no access, retired model, bad key, subscription needed) means this
    # model won't work today.
    if (status and 400 <= status < 500) or mentions(
        "model_not_found", "does not exist", "decommissioned", "not found",
        "do not have access", "permission", "invalid api key", "api_key",
        "subscription", "billing",
    ):
        return "dead"
    if (status and status >= 500) or mentions(
        "over capacity", "unavailable", "timeout", "timed out", "connection"
    ):
        return "skip"
    return "raise"


def _first_line(err: Exception) -> str:
    return (str(err) or type(err).__name__).splitlines()[0][:160]


class AllModelsUnavailable(RuntimeError):
    """Every candidate model failed for this call."""


class FailoverModel:
    """invoke(messages) returns the reply of the first candidate that works.

    make_model(name) builds one candidate, on first use.
    """

    def __init__(self, models, make_model, log=print, dead=None):
        self.models = [m for m in models if has_key(m)]
        # Out for the rest of this run. Pass one set to several FailoverModels (one per
        # agent) so a model found out of daily quota is skipped by all of them.
        self.dead: set[str] = set() if dead is None else dead
        self.last_used: str | None = None
        self._make = make_model
        self._clients = {}
        self._log = log
        if not self.models:
            raise RuntimeError(
                "No model has an API key set. Set GROQ_API_KEY "
                "(free at https://console.groq.com/keys)."
            )

    def invoke(self, messages):
        problems = []
        for model in self.models:
            if model in self.dead:
                continue
            try:
                if model not in self._clients:
                    self._clients[model] = self._make(model)
            except Exception as err:  # noqa: BLE001 - e.g. a provider package is missing
                kind, reason = "dead", f"could not set up: {_first_line(err)}"
            else:
                try:
                    reply = self._clients[model].invoke(messages)
                except Exception as err:  # noqa: BLE001 - classified below
                    kind, reason = classify(err), _first_line(err)
                    if kind == "raise":
                        raise
                else:
                    self.last_used = model
                    return reply

            problems.append(f"{model}: {reason}")
            if kind == "dead":
                self.dead.add(model)
                self._log(f"[model] {model} is out for this run ({reason})")
            else:
                self._log(f"[model] {model} is busy for this call ({reason})")
        raise AllModelsUnavailable(
            "; ".join(problems) or "every model is out for this run"
        )
