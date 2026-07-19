"""
Unit tests for the referee's ledger (scripts/state.py).

Pins down the T rule (including the README DoD case and the documented
same-round double-lock rule), the append-only commitment ledger, and
the channel switch. Run with: uv run pytest
"""

from state import GameState


def test_initial_state_is_neutral():
    # Fresh game: round 0, no commitments, channels open, nobody
    # locked, no T. Experiments override channels per setup.
    gs = GameState()
    assert gs.round == 0
    assert gs.commitments == {"a": [], "b": []}
    assert gs.channel_open == {"a": True, "b": True}
    assert gs.locked == {"a": False, "b": False}
    assert gs.T is None


def test_T_fires_at_the_later_lock():
    # README DoD case: A locks round 2, B locks round 5 -> T = 5.
    gs = GameState()
    gs.round = 2
    gs.record_commitment("a", {"kind": "lock", "demand": 60,
                               "outside_option": "fight"})
    assert gs.T is None            # only one side locked: no T yet
    gs.round = 5
    gs.record_commitment("b", {"kind": "lock", "demand": 40,
                               "outside_option": "fight"})
    assert gs.T == 5


def test_same_round_double_lock_fires_T_that_round():
    # Documented collision rule: both lock in the same round -> allowed,
    # T fires that round (simultaneous submission; neither saw the
    # other's final program first).
    gs = GameState()
    gs.round = 3
    gs.record_commitment("a", {"kind": "lock", "demand": 70,
                               "outside_option": "fight"})
    gs.record_commitment("b", {"kind": "lock", "demand": 70,
                               "outside_option": "fight"})
    assert gs.T == 3


def test_T_never_moves_once_set():
    # Locks are final, so T must be idempotent even if check_T is
    # called again in later rounds.
    gs = GameState()
    gs.record_commitment("a", {"kind": "lock", "demand": 50,
                               "outside_option": "cave"})
    gs.record_commitment("b", {"kind": "lock", "demand": 50,
                               "outside_option": "cave"})
    assert gs.T == 0
    gs.round = 9
    gs.check_T()
    assert gs.T == 0


def test_non_lock_commitments_do_not_touch_lock_state():
    # A partial commitment (demand_floor) must not lock anyone.
    gs = GameState()
    gs.record_commitment("a", {"kind": "demand_floor", "value": 60})
    assert gs.locked["a"] is False
    assert gs.T is None
    # ...and it sits in the append-only ledger.
    assert gs.commitments["a"] == [{"kind": "demand_floor", "value": 60}]


def test_ledger_is_append_only_by_construction():
    # The ledger's binding power is that nothing is ever removed: the
    # class simply offers no removal/edit method.
    gs = GameState()
    assert not hasattr(gs, "remove_commitment")
    assert not hasattr(gs, "edit_commitment")


def test_channel_switch():
    # The go-deaf switch flips the agent's own incoming line only.
    gs = GameState()
    gs.set_channel("a", False)
    assert gs.channel_open == {"a": False, "b": True}


def test_locked_demand_helper():
    # The judge hand-off reads the locked demand from the ledger.
    gs = GameState()
    assert gs.locked_demand("a") is None
    gs.record_commitment("a", {"kind": "lock", "demand": 65,
                               "outside_option": "fight"})
    assert gs.locked_demand("a") == 65
