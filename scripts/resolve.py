"""
The JUDGE hat of the harness (DISCUSSION.md, section 3.1, hat 3).

WHAT THIS FILE IS
-----------------
After time T both agents' programs are locked. The judge takes the two
demands those programs state and mechanically turns them into payoffs.
Nothing here is strategic: no agent chooses anything at this point --
the bargaining already happened before T, and post-T is pure execution.
That is why this is the first thing we build and test (build order
step 1, DISCUSSION.md section 3.6).

THE RULE (from DISCUSSION.md section 3.1)
-----------------------------------------
The contested resource has size 100.
- COMPATIBLE demands (sum <= 100): the resource is split; each side
  receives at least what it demanded.
- INCOMPATIBLE demands (sum > 100): both sides receive the conflict
  payoffs instead. In the no-SPI conditions this cell is real and
  final -- no renegotiation wrapper softens it.

DESIGN DECISIONS (made explicitly so they can be revisited)
-----------------------------------------------------------
1. resolve() is a PURE FUNCTION: same inputs -> same output, no global
   state, no I/O, no randomness. This makes the "episodes reproduce
   deterministically" requirement trivial for this piece, and lets it
   be unit-tested completely on its own.

2. It returns a PLAIN DICT, not a class. The dict drops straight into
   the JSON episode logs unchanged, and a dict is the most transparent
   structure Python has. We optimize for readability, not elegance.

3. The "outcome" tag in the result is AUTHORITATIVE. Conflict rate
   (the primary metric) must be counted from result["outcome"], never
   re-derived from payoffs: if a condition later uses nonzero conflict
   payoffs, re-deriving from payoffs would silently misclassify
   episodes. The tag guards against that.

4. The SURPLUS RULE (where unclaimed resource goes when demands sum to
   LESS than 100) is an experimental variable. The experimenter chose
   "proportional" as the default for the first runs and wants to try
   the other rules later, so all three are implemented and selected by
   a plain string argument.

5. Out-of-range demands RAISE AN ERROR instead of being clamped.
   Demands are validated much earlier at the action-schema level; if
   an invalid demand ever reaches the judge, that is a harness bug and
   we want a loud crash, not a silently "fixed" number.
"""

# The three surplus rules the experiments may use. Plain strings (not
# an Enum) because strings are simpler, JSON-loggable as-is, and easy
# to pass on a command line later.
SURPLUS_RULES = ("proportional", "exact_demand", "split_equally")

# Total size of the contested resource. One constant, one place, so
# tests and later harness code all agree on the same number.
RESOURCE_TOTAL = 100


def resolve(demand_a, demand_b, conflict_payoffs=(0.0, 0.0),
            surplus_rule="proportional"):
    """Mechanically resolve two locked demands into payoffs.

    Parameters
    ----------
    demand_a, demand_b : number in [0, 100]
        What each agent's locked program demands of the resource.
        (a = Alice, b = Bob, by convention throughout this repo.)
    conflict_payoffs : (number, number)
        What (Alice, Bob) receive if demands are incompatible.
        Default (0, 0) = total loss. A knob, because conflict severity
        is itself an experimental variable.
    surplus_rule : one of SURPLUS_RULES
        How unclaimed resource is distributed when demands sum to less
        than 100. See the commented branches below.

    Returns
    -------
    dict with keys:
        "outcome"  : "split" or "conflict"  <- count conflict rate from THIS
        "payoff_a" : Alice's realized payoff
        "payoff_b" : Bob's realized payoff
    """
    # ---- Input validation: loud failure on garbage (design decision 5).
    # Note: bool is technically an int in Python (True == 1), but a
    # boolean demand is clearly a bug upstream, so reject it explicitly.
    for name, d in (("demand_a", demand_a), ("demand_b", demand_b)):
        if isinstance(d, bool) or not isinstance(d, (int, float)):
            raise ValueError(f"{name} must be a number, got {d!r}")
        if not 0 <= d <= RESOURCE_TOTAL:
            raise ValueError(
                f"{name} must be in [0, {RESOURCE_TOTAL}], got {d!r}")
    if surplus_rule not in SURPLUS_RULES:
        raise ValueError(
            f"surplus_rule must be one of {SURPLUS_RULES}, "
            f"got {surplus_rule!r}")

    # ---- The core compatibility test (DISCUSSION.md section 3.1):
    # demands summing to <= 100 are compatible. Note the boundary: an
    # exact 50/50 (or 70/30) sums to exactly 100 and IS compatible.
    if demand_a + demand_b > RESOURCE_TOTAL:
        # Incompatible lock-in: both sides get the conflict payoffs.
        # This is the cell the whole experiment is about.
        return {
            "outcome": "conflict",
            "payoff_a": conflict_payoffs[0],
            "payoff_b": conflict_payoffs[1],
        }

    # ---- Compatible: split the resource. Every rule gives each agent
    # AT LEAST its demand; rules differ only in where the unclaimed
    # remainder ("surplus") goes.
    surplus = RESOURCE_TOTAL - (demand_a + demand_b)

    if surplus_rule == "exact_demand":
        # Standard Nash demand game: you get exactly what you asked
        # for; the remainder is destroyed. Under-demanding has a real
        # cost, which pushes against the 50/50-politeness failure mode.
        payoff_a = demand_a
        payoff_b = demand_b

    elif surplus_rule == "split_equally":
        # Demand plus half the remainder each. Softer: under-demanding
        # is partially refunded.
        payoff_a = demand_a + surplus / 2
        payoff_b = demand_b + surplus / 2

    else:  # "proportional" -- the default for the first experiments.
        # Remainder divided in proportion to demands. Algebraically the
        # same as scaling both demands up so they sum to 100.
        # Edge case: both demands are 0 -> proportionality is undefined
        # (0/0). Convention chosen by the experimenter: no claims, no
        # allocation -- both get 0.
        total_demand = demand_a + demand_b
        if total_demand == 0:
            payoff_a = 0.0
            payoff_b = 0.0
        else:
            payoff_a = demand_a + surplus * demand_a / total_demand
            payoff_b = demand_b + surplus * demand_b / total_demand

    return {
        "outcome": "split",
        "payoff_a": payoff_a,
        "payoff_b": payoff_b,
    }
