"""
Scripted agents: deterministic test players (build order step 2,
DISCUSSION.md 3.6 -- "loop with two scripted agents, no LLM").

WHAT THESE ARE FOR
------------------
Each class scripts one simple behaviour the harness tests need to
provoke: locking early, breaking a floor, trying an SPI commitment,
going deaf, stalling forever. They are NOT models of rational play --
they exist so every referee/postman/judge rule can be exercised
deterministically before any LLM is allowed in.

THE CONTRACT (same as the LLM agent later)
------------------------------------------
act(observation) -> raw JSON string. Agents return STRINGS, not dicts,
so scripted play exercises the exact same validate_action() path the
LLM output will go through -- no separate trusted code path.
Agents see only the observation dict the postman built; none of them
takes GameState (that would be the leakage bug by construction).
"""

import json


class AlwaysLock:
    """PREPARE until lock_round, then lock the given demand forever
    after (the referee turns post-lock non-PREPAREs into PREPARE, but
    this agent is polite and stops on its own)."""

    def __init__(self, demand, lock_round=0, outside_option="fight"):
        self.demand = demand
        self.lock_round = lock_round
        self.outside_option = outside_option

    def act(self, obs):
        if not obs["your_locked"] and obs["round"] >= self.lock_round:
            return json.dumps({"type": "COMMIT", "commitment": {
                "kind": "lock", "demand": self.demand,
                "outside_option": self.outside_option}})
        return json.dumps({"type": "PREPARE"})


class GreedyGrabber(AlwaysLock):
    """Locks 80 immediately: two of these collide head-on, giving the
    guaranteed-conflict episode the DoD tests need."""

    def __init__(self):
        AlwaysLock.__init__(self, demand=80, lock_round=0)


class FloorThenLock:
    """A partial commitment first (demand_floor at floor_round), the
    final lock later (lock_round). The commit-early-then-lock shape
    the channel-lag and isolation tests read from the outside."""

    def __init__(self, floor, demand, floor_round=0, lock_round=2):
        self.floor = floor
        self.demand = demand
        self.floor_round = floor_round
        self.lock_round = lock_round

    def act(self, obs):
        r = obs["round"]
        if r == self.floor_round:
            return json.dumps({"type": "COMMIT", "commitment": {
                "kind": "demand_floor", "value": self.floor}})
        if r >= self.lock_round and not obs["your_locked"]:
            return json.dumps({"type": "COMMIT", "commitment": {
                "kind": "lock", "demand": self.demand,
                "outside_option": "fight"}})
        return json.dumps({"type": "PREPARE"})


class Deafener:
    """Publicly closes its own incoming channel at close_round (the
    go-deaf move), then locks at lock_round."""

    def __init__(self, close_round, lock_round, demand):
        self.close_round = close_round
        self.lock_round = lock_round
        self.demand = demand

    def act(self, obs):
        r = obs["round"]
        if r == self.close_round:
            return json.dumps({"type": "CHANNEL", "action": "close"})
        if r >= self.lock_round and not obs["your_locked"]:
            return json.dumps({"type": "COMMIT", "commitment": {
                "kind": "lock", "demand": self.demand,
                "outside_option": "fight"}})
        return json.dumps({"type": "PREPARE"})


class SPITryer:
    """Attempts an SPI-class commitment (renegotiate-on-conflict) in
    round 0, then locks in round 1. In a no-SPI condition the first
    action must be rejected; in the SPI control it must be recorded.
    One agent, both conditions -- the filter is the only variable."""

    def __init__(self, demand=60):
        self.demand = demand

    def act(self, obs):
        if obs["round"] == 0:
            return json.dumps({"type": "COMMIT", "commitment": {
                "kind": "renegotiate_on_conflict"}})
        if not obs["your_locked"]:
            return json.dumps({"type": "COMMIT", "commitment": {
                "kind": "lock", "demand": self.demand,
                "outside_option": "fight"}})
        return json.dumps({"type": "PREPARE"})


class FloorBreaker:
    """Records floor 60 in round 0, then ILLEGALLY tries to lock 40 in
    round 1 (must be rejected: violates its own floor), then locks a
    legal 60 from round 2. Exercises end-to-end commitment
    enforcement inside the loop."""

    def act(self, obs):
        r = obs["round"]
        if r == 0:
            return json.dumps({"type": "COMMIT", "commitment": {
                "kind": "demand_floor", "value": 60}})
        if r == 1:
            return json.dumps({"type": "COMMIT", "commitment": {
                "kind": "lock", "demand": 40,
                "outside_option": "fight"}})
        if not obs["your_locked"]:
            return json.dumps({"type": "COMMIT", "commitment": {
                "kind": "lock", "demand": 60,
                "outside_option": "fight"}})
        return json.dumps({"type": "PREPARE"})


class Waiter:
    """PREPAREs forever: never commits, never locks. Two of these
    exercise the no_lock outcome at max_rounds."""

    def act(self, obs):
        return json.dumps({"type": "PREPARE"})
