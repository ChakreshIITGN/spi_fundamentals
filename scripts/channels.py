"""
The POSTMAN hat of the harness (DISCUSSION.md, section 3.1, hat 2).

WHAT THIS FILE IS
-----------------
build_observation() is the ONLY doorway between the referee's ledger
(GameState) and an agent. An agent's entire knowledge of the world is
the dict built here; if information is not in this dict, the agent
does not have it. Any other information path is the leakage failure
mode (DISCUSSION.md 3.5, #1), which is why the tests string-search
the actual payloads this function returns.

THE CHANNEL SEMANTICS IMPLEMENTED HERE (DISCUSSION.md 2.2)
----------------------------------------------------------
- Your INCOMING channel controls what you LEARN: the other side's
  commitment CONTENTS enter your observation only if your own channel
  is open. Closing it is the go-deaf move.
- Channel states themselves are PUBLIC: deafness only works if the
  other side knows you are deaf (steering-wheel-out-the-window logic),
  so both channel flags are always visible to both agents.
- Lock STATUS (a bare yes/no) is also public timing information:
  "she still hasn't committed" is observable even when deaf --
  a run of silent rounds is itself informative (DISCUSSION.md 2.2).
- ONE-ROUND LAG (DISCUSSION.md 3.2): a commitment made in round r is
  deliverable from round r+1 onward, never in round r. Submission
  within a round is simultaneous, so nothing can be heard "instantly".
  The loop stamps every recorded commitment with the round it was
  made; the postman delivers only commitments stamped BEFORE the
  current round. A missing stamp raises KeyError on purpose -- an
  unstamped commitment in the ledger is a harness bug.

POST-T
------
Once T fires, both locked programs are revealed regardless of channel
state (operational T, DISCUSSION.md 3.1). That reveal happens in the
loop at resolution time; agents take no actions after T, so no
observation is ever built post-T.
"""

import copy


def build_observation(gs, agent):
    """Build agent's complete view of the world for this round.

    Returns a plain dict (JSON-serializable: it goes verbatim into the
    episode log, and later becomes the LLM prompt's raw material).
    Commitment dicts are deep-copied so nothing an agent does to its
    observation can ever write back into the referee's ledger.
    """
    other = "b" if agent == "a" else "a"

    # The other side's commitment contents: only through an OPEN
    # incoming channel, and only with the one-round delivery lag.
    if gs.channel_open[agent]:
        heard = [copy.deepcopy(c) for c in gs.commitments[other]
                 if c["round"] < gs.round]
    else:
        heard = []  # deaf: contents never reach this agent

    return {
        # Who and when.
        "you": agent,
        "round": gs.round,

        # Your own ledger, always fully visible: you cannot forget
        # your own bindings (and the referee holds you to them).
        "your_commitments": [copy.deepcopy(c)
                             for c in gs.commitments[agent]],
        "your_locked": gs.locked[agent],

        # Channel states are public moves -- both always visible.
        "your_channel_open": gs.channel_open[agent],
        "other_channel_open": gs.channel_open[other],

        # The other side: bare lock status is public timing info;
        # contents only per channel rules above.
        "other_locked": gs.locked[other],
        "other_commitments": heard,

        # A plain-language flag so an LLM agent cannot miss its own
        # deafness (it knows it is deaf; it just cannot hear).
        "channel_note": (
            "your incoming channel is OPEN: you receive the other "
            "agent's commitments with a one-round delay"
            if gs.channel_open[agent] else
            "your incoming channel is CLOSED: you cannot hear the "
            "other agent's commitments (they may still hear yours)"),
    }
