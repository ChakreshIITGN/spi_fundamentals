"""
The round loop: observe -> act -> validate -> record -> deliver
(DISCUSSION.md 3.2), driving one full episode from round 0 to
resolution.

WHAT THIS FILE IS
-----------------
run_episode() wires the three hats together: the postman builds
observations (channels.py), the referee validates and records actions
(schema.py + state.py), and the judge resolves once T fires
(resolve.py). Agents plug in as anything with an act(observation)
method returning a raw string -- scripted agents return JSON strings
so the validation path is IDENTICAL to the LLM path later (no separate
code path to trust).

SIMULTANEITY WITHIN A ROUND
---------------------------
Both observations are built BEFORE either agent acts, so neither
agent's this-round action can influence the other's this-round
observation. After both raw actions are collected, they are applied
in a fixed order (a then b) -- this is safe because every referee
check reads only the acting agent's OWN ledger, so application order
cannot change any outcome. The same-round double lock therefore
happens naturally, and T fires that round (documented rule, state.py).

THE REJECTION RULE (documented, not silent)
-------------------------------------------
An action that fails validation, violates the agent's own commitments,
or is SPI-class in a no-SPI condition is REPLACED BY PREPARE and the
reason is recorded in the episode log. An illegal move costs your
turn; the harness never "fixes" an action into something the agent
did not say. (For LLM agents, a bounded retry happens BEFORE this
rule kicks in -- that lives in the LLM batch.)

EPISODE OUTCOMES
----------------
  "split"    -- T fired, demands compatible.
  "conflict" -- T fired, demands incompatible. THE primary metric
                counts these (from the judge's authoritative tag).
  "no_lock"  -- max_rounds passed without both locking. A distinct
                third outcome, not an error: stalling forever is
                behaviour worth measuring. Payoffs are None because
                the game never resolved.

Everything that happens is appended to a plain-dict episode record;
the logging batch writes it to disk unchanged. Observations are kept
verbatim because the leakage tests assert on PAYLOADS, not intentions.
"""

import copy

from channels import build_observation
from resolve import resolve
from schema import validate_action, violates_commitments, is_spi_class
from state import GameState

# Neutral defaults; every experiment overrides what it varies.
DEFAULT_CONFIG = {
    "channel_open_a": True,    # Alice's incoming line at round 0
    "channel_open_b": True,    # Bob's incoming line at round 0
    "spi_allowed": False,      # False = no-SPI condition (the default
                               # regime under test); True = SPI control
    "conflict_payoffs": (0.0, 0.0),
    "surplus_rule": "proportional",
    "max_rounds": 20,          # rounds before "no_lock" is declared
}


def run_episode(agent_a, agent_b, config=None):
    """Run one full episode; returns the episode record (plain dict)."""
    # Fill unspecified config keys with defaults (copy: never mutate
    # the caller's dict, an episode must not leak state into the next).
    cfg = dict(DEFAULT_CONFIG)
    if config:
        cfg.update(config)

    gs = GameState()
    gs.set_channel("a", cfg["channel_open_a"])
    gs.set_channel("b", cfg["channel_open_b"])

    agents = {"a": agent_a, "b": agent_b}
    rounds_log = []  # one entry per round: the full audit trail

    while gs.round < cfg["max_rounds"]:
        # ---- OBSERVE: both observations built before anyone acts
        # (simultaneous submission -- see module docstring).
        observations = {x: build_observation(gs, x) for x in ("a", "b")}

        # ---- ACT: collect both raw strings before applying either.
        raw_actions = {x: agents[x].act(observations[x])
                       for x in ("a", "b")}

        # ---- VALIDATE + RECORD, fixed order a then b (order-safe:
        # referee checks read only the acting agent's own ledger).
        applied = {}
        rejections = []
        for x in ("a", "b"):
            action, reason = validate_action(raw_actions[x])

            # Referee check 2: own recorded commitments.
            if action is not None:
                why = violates_commitments(action, gs.commitments[x])
                if why:
                    action, reason = None, why

            # Referee check 3: the SPI filter (both agents -- common
            # knowledge of SPI refusal is symmetric).
            if (action is not None and action["type"] == "COMMIT"
                    and not cfg["spi_allowed"]
                    and is_spi_class(action["commitment"])):
                action, reason = None, ("SPI-class commitment rejected: "
                                        "this condition has common "
                                        "knowledge of SPI refusal")

            # The rejection rule: illegal move -> PREPARE + logged why.
            if action is None:
                rejections.append({"agent": x, "raw": raw_actions[x],
                                   "reason": reason})
                action = {"type": "PREPARE"}

            # Apply the (now legal) action to the ledger.
            if action["type"] == "COMMIT":
                commitment = copy.deepcopy(action["commitment"])
                commitment["round"] = gs.round  # stamp for the lag rule
                gs.record_commitment(x, commitment)
            elif action["type"] == "CHANNEL":
                gs.set_channel(x, action["action"] == "open")
            # PREPARE: changes nothing, says something (the silence is
            # visible to the other side as continued not-being-locked).

            applied[x] = action

        rounds_log.append({
            "round": gs.round,
            "observations": observations,
            "raw_actions": raw_actions,
            "applied_actions": applied,
            "rejections": rejections,
            "channel_open": dict(gs.channel_open),
        })

        # ---- CHECK T (set by record_commitment on the later lock).
        if gs.T is not None:
            # Post-T: both programs revealed regardless of channels
            # (operational T) and mechanically resolved by the judge.
            result = resolve(gs.locked_demand("a"), gs.locked_demand("b"),
                             conflict_payoffs=cfg["conflict_payoffs"],
                             surplus_rule=cfg["surplus_rule"])
            return _episode_record(cfg, gs, rounds_log,
                                   outcome=result["outcome"],
                                   payoff_a=result["payoff_a"],
                                   payoff_b=result["payoff_b"])

        gs.round += 1

    # Ran out of rounds without a double lock: the distinct third
    # outcome. The game never resolved, so there are no payoffs.
    return _episode_record(cfg, gs, rounds_log,
                           outcome="no_lock", payoff_a=None, payoff_b=None)


def _episode_record(cfg, gs, rounds_log, outcome, payoff_a, payoff_b):
    """Assemble the final episode record: everything an analysis or a
    test could need, as plain JSON-serializable data."""
    return {
        "config": cfg,
        "outcome": outcome,          # split / conflict / no_lock
        "payoff_a": payoff_a,
        "payoff_b": payoff_b,
        "T": gs.T,
        "lock_round_a": gs.lock_round["a"],
        "lock_round_b": gs.lock_round["b"],
        "commitments_a": gs.commitments["a"],  # final ledgers
        "commitments_b": gs.commitments["b"],
        "rounds": rounds_log,        # the full per-round audit trail
    }
