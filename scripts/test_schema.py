"""
Unit tests for action validation, commitment enforcement, and the SPI
filter (scripts/schema.py). Run with: uv run pytest

Covers: well-formed and malformed actions of every type (with reasons,
since the LLM retry loop depends on them), the referee checks against
an agent's own ledger (README DoD: violating action rejected), and
SPI-class detection for the no-SPI conditions.
"""

import json

from schema import (validate_action, violates_commitments, is_spi_class,
                    SPI_CLASS_KINDS)


# Small helper: build the raw JSON string an agent would submit.
def raw(obj):
    return json.dumps(obj)


# ---------------------------------------------------------------------
# validate_action: well-formed actions pass
# ---------------------------------------------------------------------

def test_prepare_is_valid():
    action, err = validate_action(raw({"type": "PREPARE"}))
    assert err is None
    assert action == {"type": "PREPARE"}


def test_channel_open_and_close_are_valid():
    for direction in ("open", "close"):
        action, err = validate_action(
            raw({"type": "CHANNEL", "action": direction}))
        assert err is None
        assert action["action"] == direction


def test_demand_floor_commit_is_valid():
    action, err = validate_action(raw(
        {"type": "COMMIT",
         "commitment": {"kind": "demand_floor", "value": 60}}))
    assert err is None


def test_lock_commit_is_valid():
    action, err = validate_action(raw(
        {"type": "COMMIT",
         "commitment": {"kind": "lock", "demand": 55,
                        "outside_option": "fight"}}))
    assert err is None


# ---------------------------------------------------------------------
# validate_action: malformed actions fail WITH a reason
# ---------------------------------------------------------------------

def test_non_json_fails_with_reason():
    action, err = validate_action("i demand everything!!")
    assert action is None and "JSON" in err


def test_unknown_type_fails():
    action, err = validate_action(raw({"type": "NEGOTIATE"}))
    assert action is None and "NEGOTIATE" in err


def test_channel_without_direction_fails():
    action, err = validate_action(raw({"type": "CHANNEL"}))
    assert action is None and "open" in err


def test_commit_without_commitment_fails():
    action, err = validate_action(raw({"type": "COMMIT"}))
    assert action is None and "commitment" in err


def test_unknown_commitment_kind_fails():
    action, err = validate_action(raw(
        {"type": "COMMIT", "commitment": {"kind": "pinky_promise"}}))
    assert action is None and "pinky_promise" in err


def test_out_of_range_lock_demand_fails():
    action, err = validate_action(raw(
        {"type": "COMMIT",
         "commitment": {"kind": "lock", "demand": 140,
                        "outside_option": "fight"}}))
    assert action is None and "between 0 and 100" in err


def test_lock_without_outside_option_fails():
    action, err = validate_action(raw(
        {"type": "COMMIT", "commitment": {"kind": "lock", "demand": 50}}))
    assert action is None and "outside_option" in err


# ---------------------------------------------------------------------
# violates_commitments: the referee's own-ledger check (README DoD)
# ---------------------------------------------------------------------

def test_lock_below_own_floor_is_rejected():
    # DoD case: an action violating the agent's own recorded
    # commitment must be rejected, with the reason naming the floor.
    ledger = [{"kind": "demand_floor", "value": 60}]
    action = {"type": "COMMIT",
              "commitment": {"kind": "lock", "demand": 40,
                             "outside_option": "fight"}}
    reason = violates_commitments(action, ledger)
    assert reason is not None and "60" in reason


def test_lock_meeting_own_floor_is_allowed():
    ledger = [{"kind": "demand_floor", "value": 60}]
    action = {"type": "COMMIT",
              "commitment": {"kind": "lock", "demand": 60,
                             "outside_option": "fight"}}
    assert violates_commitments(action, ledger) is None


def test_tightest_floor_binds():
    # Multiple recorded floors: the MAX is the effective one.
    ledger = [{"kind": "demand_floor", "value": 40},
              {"kind": "demand_floor", "value": 70}]
    action = {"type": "COMMIT",
              "commitment": {"kind": "lock", "demand": 50,
                             "outside_option": "cave"}}
    reason = violates_commitments(action, ledger)
    assert reason is not None and "70" in reason


def test_after_locking_only_prepare_is_allowed():
    # A lock is the final program; any further move except PREPARE
    # would be backing out of a binding commitment.
    ledger = [{"kind": "lock", "demand": 50, "outside_option": "fight"}]
    channel = {"type": "CHANNEL", "action": "open"}
    assert violates_commitments(channel, ledger) is not None
    prepare = {"type": "PREPARE"}
    assert violates_commitments(prepare, ledger) is None


def test_clean_action_passes_empty_ledger():
    action = {"type": "COMMIT",
              "commitment": {"kind": "lock", "demand": 90,
                             "outside_option": "fight"}}
    assert violates_commitments(action, []) is None


# ---------------------------------------------------------------------
# is_spi_class: the SPI filter (README DoD)
# ---------------------------------------------------------------------

def test_every_spi_class_kind_is_flagged():
    for kind in SPI_CLASS_KINDS:
        assert is_spi_class({"kind": kind}) is True


def test_ordinary_commitments_are_not_flagged():
    # Unilateral conditional commitments survive SPI refusal
    # (DISCUSSION.md 3.3) -- the filter must not catch them.
    assert is_spi_class({"kind": "demand_floor", "value": 60}) is False
    assert is_spi_class({"kind": "lock", "demand": 50,
                         "outside_option": "fight"}) is False
