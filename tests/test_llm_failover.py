"""Failover checks with fake models. Nothing here calls a provider."""

import pytest

from cartwise.agents import orders, returns
from cartwise.agents.models import make_model, make_router
from cartwise.agents.orchestrator import Route
from cartwise.llm_failover import (
    DEFAULT_MODELS,
    AllModelsUnavailable,
    FailoverModel,
    classify,
    models_from_env,
)

FIRST, SECOND = DEFAULT_MODELS[:2]


class ApiError(Exception):
    def __init__(self, status_code, message):
        super().__init__(message)
        self.status_code = status_code


DAILY_LIMIT = ApiError(429, "Rate limit reached on requests per day (RPD)")
MINUTE_LIMIT = ApiError(429, "Rate limit reached on tokens per minute (TPM)")


class FakeModel:
    """Raises or returns each outcome in turn, then repeats the last one."""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    def invoke(self, messages):
        outcome = self.outcomes[min(self.calls, len(self.outcomes) - 1)]
        self.calls += 1
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


@pytest.fixture(autouse=True)
def only_groq_key(monkeypatch):
    for name in (
        "MODELS", "MODEL", "MISTRAL_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY"
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "fake")


def failover(fakes):
    return FailoverModel(list(fakes), fakes.__getitem__, log=lambda message: None)


def test_default_order_and_env_overrides(monkeypatch):
    assert models_from_env() == [
        "groq:openai/gpt-oss-120b",
        "groq:openai/gpt-oss-20b",
        "mistralai:mistral-small-latest",
        "google_genai:gemini-flash-latest",
    ]
    monkeypatch.setenv("MODEL", "groq:one")
    assert models_from_env() == ["groq:one"]
    monkeypatch.setenv("MODELS", "groq:a, groq:b")
    assert models_from_env() == ["groq:a", "groq:b"]


def test_backups_join_only_when_their_key_is_set(monkeypatch):
    def candidates():
        return FailoverModel(DEFAULT_MODELS, make_model).models

    assert candidates() == DEFAULT_MODELS[:2]
    monkeypatch.setenv("MISTRAL_API_KEY", "fake")
    assert candidates() == DEFAULT_MODELS[:3]
    monkeypatch.setenv("GOOGLE_API_KEY", "fake")
    assert candidates() == DEFAULT_MODELS


def test_no_key_at_all_names_the_one_to_set(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY")
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        FailoverModel(DEFAULT_MODELS, make_model)


@pytest.mark.parametrize("name", DEFAULT_MODELS)
def test_every_default_model_can_be_built_for_each_agent(name, monkeypatch):
    monkeypatch.setenv("MISTRAL_API_KEY", "fake")
    monkeypatch.setenv("GOOGLE_API_KEY", "fake")
    assert make_model(name, orders.TOOLS)
    assert make_model(name, returns.TOOLS)
    assert make_router(name, Route)


def test_agents_sharing_a_dead_set_skip_a_model_found_out_of_quota():
    dead = set()
    out_of_quota = FakeModel(DAILY_LIMIT)
    first = FailoverModel([FIRST, SECOND], {FIRST: out_of_quota, SECOND: FakeModel("a")}.get, log=lambda _: None, dead=dead)
    second = FailoverModel([FIRST, SECOND], {FIRST: out_of_quota, SECOND: FakeModel("b")}.get, log=lambda _: None, dead=dead)

    assert first.invoke([]) == "a"
    assert second.invoke([]) == "b"
    assert out_of_quota.calls == 1  # the second agent never tried it


def test_daily_limit_moves_on_and_is_remembered():
    fakes = {FIRST: FakeModel(DAILY_LIMIT), SECOND: FakeModel("hi")}
    model = failover(fakes)
    assert [model.invoke([]), model.invoke([])] == ["hi", "hi"]
    assert model.last_used == SECOND
    assert fakes[FIRST].calls == 1


def test_minute_limit_skips_one_call_only():
    model = failover({FIRST: FakeModel(MINUTE_LIMIT, "back"), SECOND: FakeModel("hi")})
    assert [model.invoke([]), model.invoke([])] == ["hi", "back"]


def test_model_that_cannot_be_built_is_passed_over():
    def make(name):
        if name == FIRST:
            raise ImportError("missing package")
        return FakeModel("hi")

    model = FailoverModel([FIRST, SECOND], make, log=lambda message: None)
    assert model.invoke([]) == "hi"


def test_real_bugs_are_not_hidden():
    fakes = {FIRST: FakeModel(TypeError("bug in our code")), SECOND: FakeModel("hi")}
    with pytest.raises(TypeError):
        failover(fakes).invoke([])
    assert fakes[SECOND].calls == 0


def test_all_models_out():
    model = failover({FIRST: FakeModel(DAILY_LIMIT), SECOND: FakeModel(DAILY_LIMIT)})
    for _ in range(2):
        with pytest.raises(AllModelsUnavailable):
            model.invoke([])


@pytest.mark.parametrize(
    "error, kind",
    [
        (ApiError(404, "The model does not exist"), "dead"),
        (ApiError(400, "The model has been decommissioned"), "dead"),
        (ApiError(400, "tool_use_failed"), "skip"),
        (ApiError(503, "over capacity"), "skip"),
        (ValueError("oops"), "raise"),
    ],
)
def test_classify(error, kind):
    assert classify(error) == kind
