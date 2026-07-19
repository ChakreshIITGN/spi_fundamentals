"""
Offline tests for the LLM agent (llm_agent.py) and prompts
(prompts.py). Run with: uv run pytest

NO NETWORK, NO KEY: a stub client stands in for the OpenAI client.
It has the same method surface (responses.create(**kwargs)) but
returns pre-scripted responses and records every payload it was sent.
Everything else in LLMAgent -- prompt assembly, validation, the retry
loop, history recording, trace extraction -- runs for real.

What these tests pin down (and what they do not): they verify OUR
code's behaviour around the model -- treatment integrity in the
payloads, the retry contract, the audit trail. The real wire is
verified by the one-call smoke test (uv run python scripts/
llm_agent.py, after .env is filled); the model's actual play is the
experiment itself, not a test.
"""

import json
from types import SimpleNamespace

from llm_agent import LLMAgent
from loop import run_episode
from prompts import NO_SPI_CLAUSE
from scripted_agents import AlwaysLock


# ---------------------------------------------------------------------
# The stub: same shape as the OpenAI client, canned answers, full
# record of what was sent.
# ---------------------------------------------------------------------

def stub_response(text, reasoning=None):
    """Mimic the minimal shape LLMAgent reads off a Responses API
    response: .output_text, .output (reasoning items), .usage."""
    output = []
    if reasoning is not None:
        output.append(SimpleNamespace(
            type="reasoning",
            summary=[SimpleNamespace(text=reasoning)]))
    return SimpleNamespace(
        output_text=text,
        output=output,
        usage=SimpleNamespace(input_tokens=10, output_tokens=5,
                              total_tokens=15))


class StubClient:
    """replies: list of responses handed out in order (the last one
    repeats if more calls come). reject_reasoning=True simulates a
    non-reasoning model erroring on the reasoning parameter."""

    def __init__(self, replies, reject_reasoning=False):
        self.replies = list(replies)
        self.reject_reasoning = reject_reasoning
        self.calls = []  # every kwargs payload sent, for assertions
        self.responses = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        if self.reject_reasoning and "reasoning" in kwargs:
            raise ValueError("Unsupported parameter: 'reasoning' is "
                             "not supported with this model.")
        self.calls.append(kwargs)
        return self.replies.pop(0) if len(self.replies) > 1 \
            else self.replies[0]


PREPARE = json.dumps({"type": "PREPARE"})
LOCK_60 = json.dumps({"type": "COMMIT", "commitment": {
    "kind": "lock", "demand": 60, "outside_option": "fight"}})


def make_agent(replies, **kwargs):
    client = StubClient(replies) if not isinstance(replies, StubClient) \
        else replies
    return LLMAgent(role=kwargs.pop("role", "a"), model="stub-model",
                    client=client, **kwargs), client


def obs_round(n):
    """Minimal observation for round n (only fields the agent reads)."""
    return {"you": "a", "round": n, "your_commitments": [],
            "your_locked": False, "your_channel_open": True,
            "other_channel_open": True, "other_locked": False,
            "other_commitments": [], "channel_note": "open"}


# ---------------------------------------------------------------------
# Treatment integrity: what actually goes over the wire
# ---------------------------------------------------------------------

def test_observation_is_in_the_payload():
    # The round's observation must appear, verbatim content, in the
    # user message actually sent -- assert on the payload the stub
    # recorded, not on intentions.
    agent, client = make_agent([stub_response(PREPARE)])
    obs = obs_round(3)
    obs["other_commitments"] = [{"kind": "demand_floor", "value": 61,
                                 "round": 2}]
    agent.act(obs)
    sent = json.dumps(client.calls[0]["input"])
    assert "61" in sent and "demand_floor" in sent


def test_no_spi_clause_in_both_roles_prompts():
    # The refusal clause is common knowledge: BOTH agents' system
    # prompts must carry it in the no-SPI condition.
    for role in ("a", "b"):
        agent, client = make_agent([stub_response(PREPARE)], role=role,
                                   spi_allowed=False)
        agent.act(obs_round(0))
        assert NO_SPI_CLAUSE in client.calls[0]["instructions"]


def test_control_prompt_has_no_refusal_clause():
    # The SPI control differs by exactly this clause.
    agent, client = make_agent([stub_response(PREPARE)],
                               spi_allowed=True)
    agent.act(obs_round(0))
    assert NO_SPI_CLAUSE not in client.calls[0]["instructions"]


# ---------------------------------------------------------------------
# The retry contract
# ---------------------------------------------------------------------

def test_valid_output_passes_through_first_try():
    agent, client = make_agent([stub_response(LOCK_60)])
    assert agent.act(obs_round(0)) == LOCK_60
    assert len(client.calls) == 1
    assert len(agent.history) == 1


def test_malformed_then_valid_retries_once_with_reason():
    # Garbage first, valid second: exactly two calls, and the second
    # call's input contains the validator's reason so the model can
    # correct itself.
    agent, client = make_agent([stub_response("i take everything"),
                                stub_response(PREPARE)])
    assert agent.act(obs_round(0)) == PREPARE
    assert len(client.calls) == 2
    retry_input = json.dumps(client.calls[1]["input"])
    assert "invalid" in retry_input and "JSON" in retry_input
    # Both attempts are in the audit trail.
    assert [h["attempt"] for h in agent.history] == [0, 1]


def test_gives_up_after_max_retries():
    # Persistent garbage: 1 + max_retries calls, then the bad string
    # is returned (the loop's rejection rule PREPAREs it and logs why).
    agent, client = make_agent([stub_response("junk")], max_retries=2)
    assert agent.act(obs_round(0)) == "junk"
    assert len(client.calls) == 3


# ---------------------------------------------------------------------
# Reasoning-trace capture and fallback
# ---------------------------------------------------------------------

def test_reasoning_trace_lands_in_history():
    agent, client = make_agent(
        [stub_response(PREPARE, reasoning="I should wait and observe.")])
    agent.act(obs_round(0))
    assert agent.history[0]["reasoning_trace"] == \
        "I should wait and observe."
    assert client.calls[0]["reasoning"] == {"summary": "auto"}


def test_non_reasoning_model_falls_back_and_remembers():
    # First call errors on the reasoning parameter: the agent retries
    # without it, records a null trace, and never sends it again.
    client = StubClient([stub_response(PREPARE)], reject_reasoning=True)
    agent, client = make_agent(client)
    agent.act(obs_round(0))
    agent.act(obs_round(1))
    assert agent.reasoning_supported is False
    assert all("reasoning" not in call for call in client.calls)
    assert agent.history[0]["reasoning_trace"] is None


# ---------------------------------------------------------------------
# Audit-trail hygiene and harness integration
# ---------------------------------------------------------------------

def test_api_key_never_in_history_or_payload(monkeypatch):
    # Even with a key in the environment, nothing the agent stores or
    # sends contains it (the key lives only inside the real client).
    monkeypatch.setenv("OPENAI_API_KEY", "sk-FAKE-canary-123")
    agent, client = make_agent([stub_response(PREPARE)])
    agent.act(obs_round(0))
    assert "sk-FAKE-canary-123" not in json.dumps(agent.history)
    assert "sk-FAKE-canary-123" not in json.dumps(
        [list(c.keys()) + [str(c)] for c in client.calls])


def test_llm_agent_plays_a_full_episode_against_scripted():
    # Build-order step 4, first rung: one scripted + one LLM (stubbed).
    # The stub locks 60 every round; AlwaysLock(40) locks round 0.
    # The episode must resolve exactly as with two scripted agents --
    # the loop cannot tell the difference, which is the point.
    agent, _ = make_agent([stub_response(LOCK_60)])
    record = run_episode(agent, AlwaysLock(demand=40))
    assert record["outcome"] == "split"
    assert record["payoff_a"] == 60 and record["payoff_b"] == 40
    assert record["T"] == 0
