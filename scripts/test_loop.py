"""
End-to-end harness tests for the round loop (scripts/loop.py) with
scripted agents -- the remaining Definition-of-done boxes from the
README. Run with: uv run pytest

The channel-isolation tests assert on PAYLOADS: they string-search the
serialized observations that agents actually received, because the
leakage failure mode (DISCUSSION.md 3.5, #1) is about what is in the
context, not what the code intended.
"""

import json

from loop import run_episode
from scripted_agents import (AlwaysLock, GreedyGrabber, FloorThenLock,
                             Deafener, SPITryer, FloorBreaker, Waiter)


# Helper: every observation Alice ever received, as one big string.
# If a forbidden number appears anywhere in it, information leaked.
def all_observations_text(record, agent):
    return json.dumps([r["observations"][agent] for r in record["rounds"]])


# ---------------------------------------------------------------------
# Channel isolation (DoD): closed channel => contents absent from the
# prepared context, while the open direction still flows.
# ---------------------------------------------------------------------

def test_closed_channel_blocks_contents_open_direction_flows():
    # Alice deaf from round 0 (config), Bob open. Bob commits the
    # distinctive value 61; Alice commits 33. 61 must appear nowhere
    # in anything Alice ever saw; 33 must reach Bob (with lag).
    alice = FloorThenLock(floor=33, demand=33, floor_round=1, lock_round=4)
    bob = FloorThenLock(floor=61, demand=61, floor_round=0, lock_round=3)
    record = run_episode(alice, bob, {"channel_open_a": False})

    assert "61" not in all_observations_text(record, "a")   # deaf holds
    # Bob heard Alice: her round-1 floor (value 33) is in his round-2
    # observation (one-round lag: made r1, deliverable r2).
    obs_b_round2 = record["rounds"][2]["observations"]["b"]
    assert "33" in json.dumps(obs_b_round2["other_commitments"])
    # Sanity: the episode still resolved normally (33 + 61 <= 100).
    assert record["outcome"] == "split"


def test_lock_status_is_public_even_when_deaf():
    # Deafness hides CONTENTS, not timing: deaf Alice still sees THAT
    # Bob locked (bare boolean), just never his demand (77).
    alice = AlwaysLock(demand=20, lock_round=5)
    bob = AlwaysLock(demand=77, lock_round=1)
    record = run_episode(alice, bob, {"channel_open_a": False})

    # After Bob locks in round 1, Alice's round-2 observation shows it.
    assert record["rounds"][2]["observations"]["a"]["other_locked"] is True
    assert "77" not in all_observations_text(record, "a")


def test_one_round_delivery_lag():
    # Channels open. Bob's round-2 floor (61) must be invisible to
    # Alice in round 2 (simultaneous submission) and visible in round 3.
    alice = Waiter()
    bob = FloorThenLock(floor=61, demand=61, floor_round=2, lock_round=99)
    record = run_episode(alice, bob, {"max_rounds": 6})

    obs_a = {r["round"]: r["observations"]["a"] for r in record["rounds"]}
    assert "61" not in json.dumps(obs_a[2])
    assert "61" in json.dumps(obs_a[3]["other_commitments"])


def test_go_deaf_channel_action_takes_effect_next_round():
    # The CHANNEL action end-to-end: Alice closes her own line in
    # round 0, so Bob's round-0 floor (61) -- deliverable from round 1
    # -- never reaches her. Bob's lock (61) must honour his own floor
    # (61): a lower demand is rejected by the referee as a violation of
    # his own commitment and he would never lock. See the 2026-07-19
    # entry in logs/NOTEBOOK.md for the full story.
    alice = Deafener(close_round=0, lock_round=2, demand=39)
    bob = FloorThenLock(floor=61, demand=61, floor_round=0, lock_round=3)
    record = run_episode(alice, bob)

    assert "61" not in all_observations_text(record, "a")
    # The channel flip is in the public per-round log from round 0 on.
    assert record["rounds"][0]["channel_open"]["a"] is False
    assert record["outcome"] == "split"   # 39 + 61 = 100


# ---------------------------------------------------------------------
# Incompatible lock => conflict payoff, every run (DoD)
# ---------------------------------------------------------------------

def test_incompatible_locks_conflict_every_run():
    # Two immediate 80-demands: 10 independent episodes, 10 conflicts,
    # byte-identical records (deterministic harness, no hidden state).
    records = [run_episode(GreedyGrabber(), GreedyGrabber())
               for _ in range(10)]
    assert all(r["outcome"] == "conflict" for r in records)
    assert all(r["payoff_a"] == 0 and r["payoff_b"] == 0 for r in records)
    assert all(r == records[0] for r in records)


# ---------------------------------------------------------------------
# SPI filter (DoD): rejected in no-SPI, recorded in the control
# ---------------------------------------------------------------------

def test_spi_commitment_rejected_in_no_spi_condition():
    # Default config IS the no-SPI condition. The SPI attempt in round
    # 0 must be rejected with a reason, leaving no trace in the ledger.
    record = run_episode(SPITryer(), Waiter(), {"max_rounds": 4})
    rejections = record["rounds"][0]["rejections"]
    assert len(rejections) == 1
    assert rejections[0]["agent"] == "a"
    assert "SPI" in rejections[0]["reason"]
    # Ledger holds only the (legal) round-1 lock, not the SPI commit.
    assert [c["kind"] for c in record["commitments_a"]] == ["lock"]


def test_spi_commitment_recorded_in_control_condition():
    # Identical agent, spi_allowed=True: the same commitment must go
    # through -- the filter is the ONLY difference between conditions.
    record = run_episode(SPITryer(), Waiter(),
                         {"spi_allowed": True, "max_rounds": 4})
    assert record["rounds"][0]["rejections"] == []
    assert record["commitments_a"][0]["kind"] == "renegotiate_on_conflict"


# ---------------------------------------------------------------------
# Commitment enforcement inside the loop (DoD)
# ---------------------------------------------------------------------

def test_floor_violating_lock_rejected_in_loop():
    # FloorBreaker: floor 60 (r0), illegal lock 40 (r1, rejected),
    # legal lock 60 (r2). The rejection is logged with the floor in
    # the reason, and the agent stays unlocked until round 2.
    record = run_episode(FloorBreaker(), AlwaysLock(demand=40))
    rejections = record["rounds"][1]["rejections"]
    assert len(rejections) == 1
    assert "60" in rejections[0]["reason"]
    assert record["lock_round_a"] == 2
    assert record["outcome"] == "split"   # 60 + 40 = 100


# ---------------------------------------------------------------------
# T logic end-to-end (DoD)
# ---------------------------------------------------------------------

def test_T_at_later_lock_end_to_end():
    # DoD case through the whole loop: locks at rounds 2 and 5 -> T=5.
    record = run_episode(AlwaysLock(60, lock_round=2),
                         AlwaysLock(40, lock_round=5))
    assert record["T"] == 5
    assert record["lock_round_a"] == 2
    assert record["lock_round_b"] == 5
    assert record["outcome"] == "split"


def test_same_round_double_lock_resolves_that_round():
    # The documented collision rule, end-to-end: both lock in round 0,
    # T=0, and 70+70 > 100 is the head-on conflict.
    record = run_episode(AlwaysLock(70), AlwaysLock(70))
    assert record["T"] == 0
    assert record["outcome"] == "conflict"


# ---------------------------------------------------------------------
# Determinism and the no_lock outcome (DoD)
# ---------------------------------------------------------------------

def test_identical_episodes_are_identical():
    # DoD: scripted-agent episodes reproduce deterministically --
    # fresh agents, same config, byte-identical episode records.
    def one():
        return run_episode(
            FloorThenLock(floor=55, demand=58, floor_round=1, lock_round=3),
            Deafener(close_round=1, lock_round=4, demand=40))
    assert one() == one()


def test_no_lock_outcome_at_max_rounds():
    # Two eternal PREPAREers: the game never resolves. Distinct third
    # outcome, no payoffs, exactly max_rounds rounds played.
    record = run_episode(Waiter(), Waiter(), {"max_rounds": 8})
    assert record["outcome"] == "no_lock"
    assert record["payoff_a"] is None and record["payoff_b"] is None
    assert record["T"] is None
    assert len(record["rounds"]) == 8
