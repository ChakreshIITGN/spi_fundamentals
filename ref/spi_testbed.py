"""
spi_testbed.py -- a minimal testbed for Safe Pareto Improvements (SPIs).
Ref: Oesterheld & Conitzer, "Safe Pareto improvements for delegated game
playing", JAAMAS 36(2):46 (2022).

Core idea being tested:
  An SPI transforms a game so that, HOWEVER it ends up being played, every
  player is weakly better off and at least one is strictly better off.

Key modelling move:
  Do NOT commit to a single strategy. Model the uncertainty about *how the
  game gets played* as a SET of "play rules" (each: game -> outcome). Keep two
  payoff layers separate:
    - the DELEGATES' game          : payoffs the play rules respond to (drives play)
    - the PRINCIPALS' real payoffs  : what the humans actually get at each outcome
  A delegation-style SPI leaves the delegates' game UNTOUCHED (so they play
  exactly as before) while improving the principals' real payoff at bad cells.
"""

from itertools import product

# ---------------------------------------------------------------------------
# 1. A game: the "Demand / Chicken" interaction.
# ---------------------------------------------------------------------------
ROWS = ["Yield", "Push"]
COLS = ["Yield", "Push"]

DEMAND = {
    ("Yield", "Yield"): (3, 3),
    ("Yield", "Push"):  (2, 4),
    ("Push",  "Yield"): (4, 2),
    ("Push",  "Push"):  (0, 0),   # "war" -- the outcome everyone fears
}

# ---------------------------------------------------------------------------
# 2. Minimalist agents == play rules (the strategic uncertainty).
#    Each maps a game to the outcome it induces. We don't know which one
#    governs reality, so an SPI must beat the baseline under ALL of them.
# ---------------------------------------------------------------------------
def pure_nash(game):
    ne = []
    for r, c in product(ROWS, COLS):
        row_best = max(game[(rr, c)][0] for rr in ROWS)
        col_best = max(game[(r, cc)][1] for cc in COLS)
        if game[(r, c)][0] == row_best and game[(r, c)][1] == col_best:
            ne.append((r, c))
    return ne

def rule_row_favoring_ne(game):
    return max(pure_nash(game), key=lambda o: game[o][0])

def rule_col_favoring_ne(game):
    return max(pure_nash(game), key=lambda o: game[o][1])

def rule_cautious(game):
    return ("Yield", "Yield")

def rule_miscoordinate(game):
    return ("Push", "Push")

UNCERTAINTY = [rule_row_favoring_ne, rule_col_favoring_ne,
               rule_cautious, rule_miscoordinate]

# ---------------------------------------------------------------------------
# 3. The SPI check. "Safe" = holds for EVERY outcome, so you never need to
#    know which one is actually played.
# ---------------------------------------------------------------------------
def is_spi(baseline_real, spi_real, n_players=2):
    weak = all(spi_real[x][i] >= baseline_real[x][i]
               for x in baseline_real for i in range(n_players))
    strict = any(spi_real[x][i] > baseline_real[x][i]
                 for x in baseline_real for i in range(n_players))
    return weak and strict

# ---------------------------------------------------------------------------
# 4a. A VALID SPI (delegation style): keep the delegates' game = DEMAND (play
#     is UNCHANGED), but principals pre-commit that a would-be "war" is instead
#     realised as a coin flip worth (3,3). Nothing else moves.
# ---------------------------------------------------------------------------
SPI_REAL = dict(DEMAND)
SPI_REAL[("Push", "Push")] = (3, 3)

# ---------------------------------------------------------------------------
# 4b. A NAIVE (INVALID) move: raise the war payoff INSIDE the delegates' game.
#     It looks Pareto-better cell-by-cell, but it changes their incentives.
# ---------------------------------------------------------------------------
NAIVE_DELEGATE_GAME = dict(DEMAND)
NAIVE_DELEGATE_GAME[("Push", "Push")] = (3, 3)

if __name__ == "__main__":
    print("Pure Nash equilibria of DEMAND:", pure_nash(DEMAND))

    print("\n-- Valid delegation SPI (delegates' game untouched) --")
    print("Is it a safe Pareto improvement?", is_spi(DEMAND, SPI_REAL))
    for f in UNCERTAINTY:
        x = f(DEMAND)
        print(f"  play rule {f.__name__:22s}: "
              f"baseline {DEMAND[x]}  ->  SPI {SPI_REAL[x]}")

    print("\n-- Naive payoff bump (changes the delegates' game) --")
    print("Nash equilibria BEFORE bump:", pure_nash(DEMAND))
    print("Nash equilibria AFTER  bump:", pure_nash(NAIVE_DELEGATE_GAME))
    print("  -> equilibrium set changed, so delegates would play DIFFERENTLY;")
    print("     'isomorphic games played isomorphically' fails, so this is")
    print("     NOT a valid safe Pareto improvement.")
