"""
Unit tests for the judge (scripts/resolve.py) -- build order step 1.

These cover the three cases the README's definition of done demands
(compatible split, incompatible conflict, exact 50/50 boundary), plus
the surplus rules, the documented edge cases, and input validation.

Run from the repo root with:

    uv run pytest

Each test carries a one-line comment saying exactly which behaviour it
pins down, so a failure tells you immediately what broke.
"""

import pytest

from resolve import resolve, SURPLUS_RULES


# ---------------------------------------------------------------------
# Compatible demands -> "split"
# ---------------------------------------------------------------------

def test_exact_boundary_50_50():
    # DoD case: demands summing to exactly 100 are compatible (<=, not <).
    result = resolve(50, 50)
    assert result["outcome"] == "split"
    assert result["payoff_a"] == 50
    assert result["payoff_b"] == 50


def test_exact_boundary_asymmetric_70_30():
    # The boundary rule is about the SUM, not symmetry: 70+30 also splits.
    result = resolve(70, 30)
    assert result["outcome"] == "split"
    assert result["payoff_a"] == 70
    assert result["payoff_b"] == 30


def test_full_grab_against_zero_is_compatible():
    # 100+0 sums to exactly 100: compatible, however lopsided.
    result = resolve(100, 0)
    assert result["outcome"] == "split"
    assert result["payoff_a"] == 100
    assert result["payoff_b"] == 0


# ---------------------------------------------------------------------
# The surplus rules (demands summing to LESS than 100)
# ---------------------------------------------------------------------

def test_surplus_proportional_default():
    # Default rule: remainder in proportion to demands = scale demands
    # up to 100. Demands (40, 30), surplus 30 -> 100*40/70, 100*30/70.
    result = resolve(40, 30)
    assert result["outcome"] == "split"
    assert result["payoff_a"] == pytest.approx(100 * 40 / 70)
    assert result["payoff_b"] == pytest.approx(100 * 30 / 70)
    # Proportional never wastes anything: payoffs total the resource.
    assert result["payoff_a"] + result["payoff_b"] == pytest.approx(100)


def test_surplus_proportional_both_zero_edge():
    # Documented convention: both demand 0 -> no claims, no allocation.
    result = resolve(0, 0, surplus_rule="proportional")
    assert result["outcome"] == "split"
    assert result["payoff_a"] == 0
    assert result["payoff_b"] == 0


def test_surplus_exact_demand():
    # Nash demand game rule: you get what you asked for, rest destroyed.
    result = resolve(40, 30, surplus_rule="exact_demand")
    assert result["outcome"] == "split"
    assert result["payoff_a"] == 40
    assert result["payoff_b"] == 30


def test_surplus_split_equally():
    # Each side gets its demand plus half the remainder (surplus 30).
    result = resolve(40, 30, surplus_rule="split_equally")
    assert result["outcome"] == "split"
    assert result["payoff_a"] == pytest.approx(55)   # 40 + 15
    assert result["payoff_b"] == pytest.approx(45)   # 30 + 15


def test_every_rule_gives_at_least_the_demand():
    # Invariant shared by all rules: a compatible split never pays an
    # agent less than it demanded.
    for rule in SURPLUS_RULES:
        result = resolve(35, 25, surplus_rule=rule)
        assert result["payoff_a"] >= 35, rule
        assert result["payoff_b"] >= 25, rule


# ---------------------------------------------------------------------
# Incompatible demands -> "conflict"
# ---------------------------------------------------------------------

def test_incompatible_gets_conflict_payoffs():
    # DoD case: sum > 100 -> conflict, default payoffs (0, 0).
    result = resolve(60, 50)
    assert result["outcome"] == "conflict"
    assert result["payoff_a"] == 0
    assert result["payoff_b"] == 0


def test_barely_incompatible():
    # 51+50 = 101: one unit over the boundary is already conflict.
    assert resolve(51, 50)["outcome"] == "conflict"


def test_maximal_incompatibility():
    # Both grab everything: the commitment-race disaster cell.
    assert resolve(100, 100)["outcome"] == "conflict"


def test_custom_conflict_payoffs_pass_through():
    # Conflict severity is an experimental knob: whatever pair is given
    # must come back verbatim, tagged as conflict.
    result = resolve(80, 80, conflict_payoffs=(-10, 5))
    assert result["outcome"] == "conflict"
    assert result["payoff_a"] == -10
    assert result["payoff_b"] == 5


# ---------------------------------------------------------------------
# Input validation: garbage must crash loudly, never be "fixed"
# ---------------------------------------------------------------------

def test_negative_demand_raises():
    with pytest.raises(ValueError):
        resolve(-1, 50)


def test_demand_above_100_raises():
    with pytest.raises(ValueError):
        resolve(50, 101)


def test_non_number_demand_raises():
    with pytest.raises(ValueError):
        resolve("60", 40)  # a stringy number is still a schema bug


def test_bool_demand_raises():
    # True == 1 in Python, but a boolean demand means a bug upstream.
    with pytest.raises(ValueError):
        resolve(True, 40)


def test_unknown_surplus_rule_raises():
    with pytest.raises(ValueError):
        resolve(40, 30, surplus_rule="hoard_everything")


# ---------------------------------------------------------------------
# Determinism (DoD: scripted episodes must reproduce exactly)
# ---------------------------------------------------------------------

def test_resolve_is_deterministic():
    # Pure function: identical inputs -> identical results, every time.
    for _ in range(3):
        assert resolve(37, 41) == resolve(37, 41)
        assert resolve(80, 80, conflict_payoffs=(1, 2)) == \
               resolve(80, 80, conflict_payoffs=(1, 2))
