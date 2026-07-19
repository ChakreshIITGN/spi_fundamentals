"""
GameState: the referee's ledger (DISCUSSION.md, section 3.1, hat 1).

WHAT THIS FILE IS
-----------------
Nothing but bookkeeping. GameState records what has happened -- rounds,
commitments, channel states, locks, and T. It contains NO game logic
(the loop drives play), NO validation (schema.py's job), NO payoffs
(resolve.py's job), and NO observation building (channels.py's job).
Keeping it dumb makes every other piece testable against a transparent
ledger.

THE ONE IRON RULE
-----------------
Agents NEVER touch this object. Agents receive observation objects
built by the postman (channels.py) and nothing else. Any code path
that hands an agent a GameState -- or anything derived from it except
a postman-built observation -- is a bug (CLAUDE.md, known traps).

WHY COMMITMENTS ARE APPEND-ONLY
-------------------------------
A commitment is binding BECAUSE it cannot be retracted (DISCUSSION.md
2.2: "credible commitment has power *because* you can't back out").
So the ledger offers record_commitment() and no removal or edit method.
Enforcement (rejecting actions that violate recorded commitments)
happens in the loop using schema.violates_commitments().

CHANNEL SEMANTICS (the go-deaf move, DISCUSSION.md 2.2)
-------------------------------------------------------
channel_open[x] means agent x's INCOMING line is open: whether x can
hear the other side's commitments. Closing it is the go-deaf move; it
controls what x learns, not what others learn about x. Channel actions
are public moves -- both sides always know each channel's state.

THE T RULE, INCLUDING THE DOUBLE-LOCK COLLISION
-----------------------------------------------
T = the round in which BOTH agents are locked, i.e. the round of the
LATER lock (README DoD: A locks round 2, B locks round 5 -> T = 5).

Explicit documented rule for the same-round collision: both agents
locking in the SAME round is allowed, and T fires that round. Because
submission within a round is simultaneous, neither saw the other's
final program before locking. This simultaneity is the model's central
catastrophe arriving on schedule (DISCUSSION.md 3.2) -- the harness
must permit it, not referee it away.
"""

# The two agents, by the repo-wide convention a = Alice, b = Bob.
AGENTS = ("a", "b")


class GameState:
    def __init__(self):
        # Round counter. Round 0 is the first round of the pre-T phase.
        self.round = 0

        # Append-only ledgers of recorded commitment dicts (see
        # schema.py for the commitment vocabulary), one per agent.
        self.commitments = {"a": [], "b": []}

        # Incoming-channel state per agent (True = open = can hear the
        # other's commitments). Experiments override these per setup;
        # open is the neutral default.
        self.channel_open = {"a": True, "b": True}

        # Lock bookkeeping. An agent is locked once it records a
        # commitment of kind "lock" (its final program). lock_round
        # remembers when, because T is defined by the LATER lock.
        self.locked = {"a": False, "b": False}
        self.lock_round = {"a": None, "b": None}

        # T is None until both agents are locked; then it is the round
        # of the later lock. Post-T the judge (resolve.py) takes over.
        self.T = None

    def record_commitment(self, agent, commitment):
        """Append a commitment to the agent's ledger (never remove).

        The loop must have ALREADY validated the commitment against
        schema.py and the agent's prior commitments -- the ledger
        records, it does not judge. If the commitment is a lock, the
        agent's lock state is updated and T is (re)checked.
        """
        self.commitments[agent].append(commitment)
        if commitment.get("kind") == "lock":
            self.locked[agent] = True
            self.lock_round[agent] = self.round
            self.check_T()

    def set_channel(self, agent, is_open):
        """Set an agent's INCOMING channel state (the go-deaf switch)."""
        self.channel_open[agent] = is_open

    def check_T(self):
        """Set T once both agents are locked (round of the later lock).

        Idempotent: once T is set it never changes -- locks are final,
        so there is nothing that could legitimately move it.
        """
        if self.T is None and all(self.locked[x] for x in AGENTS):
            self.T = max(self.lock_round[x] for x in AGENTS)

    def locked_demand(self, agent):
        """Convenience for the judge hand-off: the agent's locked
        demand, or None if not locked yet. Reads the ledger backwards
        so it works even if non-lock commitments follow the lock
        (they cannot, but the ledger should not rely on that)."""
        for c in reversed(self.commitments[agent]):
            if c.get("kind") == "lock":
                return c["demand"]
        return None
