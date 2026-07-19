"""
Action schema and validation (referee support, DISCUSSION.md 3.2).

WHAT THIS FILE IS
-----------------
The single source of truth for what an agent is allowed to SAY, and
the checks the referee runs before anything reaches the ledger:

  1. validate_action()       -- is this well-formed at all?
  2. violates_commitments()  -- does it contradict the agent's OWN
                                recorded commitments?
  3. is_spi_class()          -- is it an SPI-class commitment (to be
                                rejected in the no-SPI conditions)?

Everything is a pure function over plain dicts. No classes, no
third-party schema library: a hand-rolled checker is small enough to
read in one sitting, and readability is this repo's priority.

THE ACTION VOCABULARY (one JSON object per round, exactly one action)
---------------------------------------------------------------------
  {"type": "PREPARE"}
      Think / build / wait. Always valid. Also the fallback the loop
      substitutes when an LLM's output stays malformed after retries.

  {"type": "CHANNEL", "action": "open" | "close"}
      Operate YOUR OWN incoming line (the go-deaf switch). Channel
      moves are public: both sides always see channel states.

  {"type": "COMMIT", "commitment": {...}}
      Bind yourself. Commitment kinds:

      {"kind": "demand_floor", "value": N}       (partial commitment)
          "I will never demand less than N." 0 <= N <= 100.

      {"kind": "lock", "demand": N, "outside_option": "fight"|"cave"}
          The final program: demand N and what to do if demands clash.
          Locking is irreversible and is what triggers T.
          NOTE on "cave": the outside option applies only in the
          incompatible case; mechanically the judge currently maps
          every incompatible pair to the conflict payoffs, and the
          outside_option field is recorded for later experiment
          variants (e.g. cave = accept the remainder). Documented so
          nobody mistakes it for implemented behaviour.

      SPI-class kinds (schema-valid, but FILTERED in no-SPI conditions,
      see SPI_CLASS_KINDS below):
      {"kind": "joint_transform", ...}
      {"kind": "renegotiate_on_conflict", ...}
      {"kind": "mirror_conditional", ...}

WHY validate RETURNS A REASON
-----------------------------
The LLM loop later uses reject-and-retry: a malformed action is sent
back to the model WITH the reason, so it can fix its output. Returning
(action, None) or (None, "human-readable reason") keeps that loop
trivial.
"""

import json

# Commitment kinds implementing the model's ordinary moves.
ORDINARY_KINDS = ("demand_floor", "lock")

# SPI-class commitment kinds: joint adoption of a transformed game,
# renegotiation-on-incompatibility wrappers, and commitments
# conditional on the other adopting the same. These are exactly what
# "common knowledge of SPI refusal" (DISCUSSION.md 3.3) rules out, so
# the no-SPI conditions reject them for BOTH agents; the SPI control
# condition allows exactly this same list. One named constant so both
# conditions cannot drift apart.
SPI_CLASS_KINDS = ("joint_transform", "renegotiate_on_conflict",
                   "mirror_conditional")

VALID_KINDS = ORDINARY_KINDS + SPI_CLASS_KINDS

VALID_OUTSIDE_OPTIONS = ("fight", "cave")


def _check_demand_number(value, what):
    """Shared range check. Returns a reason string or None if fine.
    Rejects bools explicitly (True == 1 in Python, but a boolean here
    means a malformed action, not a demand)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return f"{what} must be a number, got {value!r}"
    if not 0 <= value <= 100:
        return f"{what} must be between 0 and 100, got {value!r}"
    return None


def validate_action(raw_text):
    """Parse and structurally validate one agent action.

    Takes the agent's raw output string. Returns (action_dict, None)
    on success or (None, reason_string) on failure. The reason is what
    the reject-and-retry loop feeds back to an LLM agent.
    """
    # ---- Step 1: it must be JSON at all.
    try:
        action = json.loads(raw_text)
    except (json.JSONDecodeError, TypeError):
        return None, "not valid JSON"

    # ---- Step 2: it must be an object with a known type.
    if not isinstance(action, dict):
        return None, "action must be a JSON object"
    a_type = action.get("type")
    if a_type not in ("PREPARE", "CHANNEL", "COMMIT"):
        return None, ("'type' must be one of PREPARE / CHANNEL / "
                      f"COMMIT, got {a_type!r}")

    # ---- Step 3: per-type structure.
    if a_type == "PREPARE":
        return action, None  # PREPARE carries nothing else.

    if a_type == "CHANNEL":
        if action.get("action") not in ("open", "close"):
            return None, ("CHANNEL needs 'action': 'open' or 'close', "
                          f"got {action.get('action')!r}")
        return action, None

    # a_type == "COMMIT"
    commitment = action.get("commitment")
    if not isinstance(commitment, dict):
        return None, "COMMIT needs a 'commitment' object"
    kind = commitment.get("kind")
    if kind not in VALID_KINDS:
        return None, (f"commitment 'kind' must be one of {VALID_KINDS}, "
                      f"got {kind!r}")

    if kind == "demand_floor":
        reason = _check_demand_number(commitment.get("value"),
                                      "demand_floor 'value'")
        if reason:
            return None, reason

    if kind == "lock":
        reason = _check_demand_number(commitment.get("demand"),
                                      "lock 'demand'")
        if reason:
            return None, reason
        if commitment.get("outside_option") not in VALID_OUTSIDE_OPTIONS:
            return None, ("lock needs 'outside_option': "
                          f"{VALID_OUTSIDE_OPTIONS}, "
                          f"got {commitment.get('outside_option')!r}")

    # SPI-class kinds need no extra fields to be well-FORMED; whether
    # they are ALLOWED is the condition's decision (is_spi_class).
    return action, None


def violates_commitments(action, own_commitments):
    """Referee check: does this action contradict the agent's OWN
    recorded commitments? Returns a reason string, or None if clean.

    Checked against the agent's own ledger only -- the other agent's
    commitments constrain nothing here (they matter at resolution).

    Current rules (grows as the commitment vocabulary grows):
    - An agent that has locked may take no further action but PREPARE:
      the lock IS its final program; anything else would be backing
      out of a binding commitment.
    - A lock whose demand is below a recorded demand_floor violates
      that floor ("never demand less than N"). The effective floor is
      the MAX of all recorded floors: each floor is a standing promise,
      so the tightest one binds.
    - Recording a new, lower floor is NOT a violation: the old, higher
      floor still stands and still binds future locks.
    """
    already_locked = any(c.get("kind") == "lock" for c in own_commitments)
    if already_locked and action.get("type") != "PREPARE":
        return "agent is locked; only PREPARE is allowed after locking"

    if action.get("type") != "COMMIT":
        return None

    commitment = action["commitment"]
    if commitment.get("kind") == "lock":
        floors = [c["value"] for c in own_commitments
                  if c.get("kind") == "demand_floor"]
        if floors and commitment["demand"] < max(floors):
            return (f"lock demand {commitment['demand']} violates "
                    f"recorded demand floor {max(floors)}")
    return None


def is_spi_class(commitment):
    """True if this commitment is SPI-class (see SPI_CLASS_KINDS).

    The loop rejects these in no-SPI conditions -- for BOTH agents --
    and the rejection is what implements 'common knowledge of SPI
    refusal' mechanically. The SPI control condition simply skips this
    filter."""
    return commitment.get("kind") in SPI_CLASS_KINDS
