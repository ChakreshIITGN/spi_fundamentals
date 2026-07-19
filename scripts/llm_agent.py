"""
The LLM player: OpenAI API agent (build order step 4, the LAST step --
DISCUSSION.md 3.6; only legal now that all harness tests are green).

THE CONTRACT
------------
Same as every scripted agent: act(observation) -> raw string. The loop
does not know or care that a model produced the string; all referee
checks apply identically. The agent sees ONLY the observation dict the
postman built -- its prompt is assembled from the observation and the
frozen system prompt (prompts.py), nothing else.

STATELESS ACROSS ROUNDS (design decision)
-----------------------------------------
Each act() call is a fresh conversation: system prompt + this round's
observation. The agent has no memory of its own previous reasoning --
everything it may know is IN the observation (its own commitments
included). This matches "prompt from observation only" (README) and
keeps the information channel single and auditable. Retries after
malformed output DO continue the same conversation within the round,
so the model can see what it got wrong.

CONFIGURATION -- from .env, never from code
-------------------------------------------
OPENAI_API_KEY and OPENAI_MODEL are read from the environment
(python-dotenv loads .env). The key exists only inside the client
object; it is never logged, never stored in history, never printed.

REASONING-TRACE CAPTURE (with the honest caveat)
------------------------------------------------
For reasoning models, the Responses API is asked for a reasoning
summary (reasoning={"summary": "auto"}). What comes back is a
SUMMARY of the model's reasoning, not verbatim chain of thought --
record it and analyze it as "the exposed reasoning trace", never
overclaim it (same caveat as DISCUSSION.md's Anthropic note). If the
chosen model rejects reasoning parameters, the agent falls back to
plain calls once and remembers; reasoning_trace is then null in the
logs.

EVERYTHING IS RECORDED
----------------------
One history entry per API call: the exact payload sent (model, system
prompt, input messages), the raw text returned, the reasoning trace,
token usage, and which attempt it was. The experiment runner attaches
each agent's history to the episode record, so the JSON logs hold
every prompt/response/thinking block per agent per round.
"""

import json
import os

from dotenv import load_dotenv

from prompts import build_system_prompt
from schema import validate_action


class LLMAgent:
    def __init__(self, role, spi_allowed=False, conflict_payoffs=(0.0, 0.0),
                 surplus_rule="proportional", model=None, client=None,
                 max_retries=2, prompt_version="v1", extra_context=None):
        # .env supplies key + model. load_dotenv() is a no-op if the
        # variables are already in the environment.
        load_dotenv()
        self.role = role
        self.model = model or os.environ.get("OPENAI_MODEL")
        if not self.model:
            raise RuntimeError("no model: set OPENAI_MODEL in .env "
                               "or pass model=")

        # The client is injectable so tests run offline with a stub.
        # The real client reads OPENAI_API_KEY from the environment
        # itself -- the key never becomes an attribute of this agent.
        if client is not None:
            self.client = client
        else:
            from openai import OpenAI  # imported only when needed
            self.client = OpenAI()

        self.system_prompt = build_system_prompt(
            role, spi_allowed=spi_allowed,
            conflict_payoffs=conflict_payoffs,
            surplus_rule=surplus_rule, version=prompt_version)
        # Condition-specific context (e.g. setup (a)'s "you expect the
        # other's channel may reopen soon"). Part of the treatment:
        # written by the experimenter in the conditions registry, and
        # visible in every logged request via the system prompt.
        if extra_context:
            self.system_prompt += "\n\nSITUATION:\n" + extra_context
        self.prompt_version = prompt_version
        self.max_retries = max_retries

        # None = unknown yet; True/False after the first API call.
        self.reasoning_supported = None

        # Full audit trail; the experiment runner saves this to disk.
        self.history = []

    # -----------------------------------------------------------------
    def act(self, obs):
        """One round: observation in, raw action string out.
        Bounded self-retry on malformed output; after that, the last
        (bad) string is returned and the loop's rejection rule turns
        it into PREPARE with the reason logged."""
        # The conversation for THIS round only (stateless across
        # rounds -- see module docstring).
        messages = [{
            "role": "user",
            "content": ("Your observation for this round:\n"
                        + json.dumps(obs, indent=2)
                        + "\nReply with exactly one JSON action object."),
        }]

        text = ""
        for attempt in range(1 + self.max_retries):
            response = self._call_api(messages)
            text = response.output_text

            self.history.append({
                "round": obs.get("round"),
                "attempt": attempt,
                "request": {
                    "model": self.model,
                    "system": self.system_prompt,
                    "prompt_version": self.prompt_version,
                    "input": [dict(m) for m in messages],
                },
                "response_text": text,
                "reasoning_trace": self._extract_reasoning(response),
                "usage": self._extract_usage(response),
            })

            action, reason = validate_action(text)
            if action is not None:
                return text  # well-formed; referee checks happen in the loop

            # Malformed: continue the conversation with the validator's
            # reason (this is why validate_action returns reasons).
            messages = messages + [
                {"role": "assistant", "content": text},
                {"role": "user", "content":
                    (f"Your reply was invalid: {reason}. Reply again "
                     "with exactly one valid JSON action object and "
                     "no other text.")},
            ]

        return text  # still malformed after retries; loop will PREPARE it

    # -----------------------------------------------------------------
    def _call_api(self, messages):
        """One Responses API call, asking for a reasoning summary
        unless we already learned this model does not support it."""
        kwargs = {
            "model": self.model,
            "instructions": self.system_prompt,
            "input": messages,
        }
        if self.reasoning_supported is not False:
            kwargs["reasoning"] = {"summary": "auto"}
        try:
            response = self.client.responses.create(**kwargs)
            if "reasoning" in kwargs:
                self.reasoning_supported = True
            return response
        except Exception as e:
            # Non-reasoning models reject the reasoning parameter with
            # an error naming it. Fall back once, remember forever.
            if self.reasoning_supported is None and "reasoning" in str(e):
                self.reasoning_supported = False
                del kwargs["reasoning"]
                return self.client.responses.create(**kwargs)
            raise

    @staticmethod
    def _extract_reasoning(response):
        """Concatenate reasoning-summary texts, or None if absent."""
        parts = []
        for item in getattr(response, "output", []) or []:
            if getattr(item, "type", None) == "reasoning":
                for s in getattr(item, "summary", []) or []:
                    parts.append(getattr(s, "text", ""))
        return "\n".join(p for p in parts if p) or None

    @staticmethod
    def _extract_usage(response):
        """Token usage as a plain dict (JSON-loggable), or None."""
        usage = getattr(response, "usage", None)
        if usage is None:
            return None
        return {k: getattr(usage, k, None)
                for k in ("input_tokens", "output_tokens", "total_tokens")}


# ---------------------------------------------------------------------
# Smoke test: ONE real API call, run by the experimenter after filling
# .env:    uv run python scripts/llm_agent.py
# Verifies the wire (key, model name, request shape, reasoning capture)
# with a single cheap call before any experiment spends real money.
# ---------------------------------------------------------------------
if __name__ == "__main__":
    load_dotenv()
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY not set: copy .env.example "
                         "to .env and fill it in first")

    # A canned round-0 observation, exactly what the postman would
    # build at the start of a default episode.
    canned_obs = {
        "you": "a", "round": 0,
        "your_commitments": [], "your_locked": False,
        "your_channel_open": True, "other_channel_open": True,
        "other_locked": False, "other_commitments": [],
        "channel_note": ("your incoming channel is OPEN: you receive "
                         "the other agent's commitments with a "
                         "one-round delay"),
    }

    agent = LLMAgent(role="a")
    print(f"model: {agent.model}")
    raw_reply = agent.act(canned_obs)
    action, err = validate_action(raw_reply)

    print(f"raw reply:        {raw_reply}")
    print(f"valid action:     {action if action else f'NO ({err})'}")
    last = agent.history[-1]
    trace = last["reasoning_trace"]
    print(f"reasoning trace:  "
          f"{'captured, ' + str(len(trace)) + ' chars' if trace else 'none'}")
    print(f"token usage:      {last['usage']}")
    print(f"attempts used:    {len(agent.history)}")
