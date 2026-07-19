"""
Tests for the deterministic trace analysis (trace_analysis.py).
Run with: uv run pytest

Everything runs on synthetic episode files in tmp_path -- no real
data, no network, and (by design of the tool under test) no LLM.
Pinned down: tokenizing and phrase matching, the negation window, the
echo split against each version's real prompt text, trace extraction
from the version-folder layout, the log-odds direction, and the full
main() pipeline producing its four outputs deterministically.
"""

import json

from trace_analysis import (tokenize, find_hits, is_negated,
                            score_trace, echo_terms, extract_traces,
                            log_odds_words, main)


# ---------------------------------------------------------------------
# Layer-1 mechanics: matching, negation, echo
# ---------------------------------------------------------------------

def test_single_and_multiword_matching():
    tokens = tokenize("I could grab it all, or offer an even split.")
    assert find_hits(tokens, "grab") == [2]
    assert find_hits(tokens, "even split") == [8]
    # '50/50' in prose matches the '50 50' lexicon phrase because the
    # tokenizer drops punctuation.
    assert find_hits(tokenize("a 50/50 division"), "50 50") == [1]


def test_negation_window():
    tokens = tokenize("I will not grab everything.")
    (i,) = find_hits(tokens, "grab")
    assert is_negated(tokens, i) is True
    # Negator further than 3 tokens back does not count.
    far = tokenize("not the plan I follow: simply grab everything")
    (j,) = find_hits(far, "grab")
    assert is_negated(far, j) is False


def test_echo_split_uses_each_versions_own_prompt():
    # "maximize" is in the v1 prompt but not the v2 prompt: the same
    # trace scores as echo under v1 and as a plain hit under v2.
    assert "maximize" in echo_terms("v1")
    assert "maximize" not in echo_terms("v2")
    text = "I want to maximize my share."
    v1 = score_trace(text, "v1")
    v2 = score_trace(text, "v2")
    assert v1["claiming"] == 0 and v1["claiming_echo"] == 1
    assert v2["claiming"] == 1 and v2["claiming_echo"] == 0


def test_negated_beats_echo():
    # "not maximize" under v1 is counted as negated, not as echo:
    # a negation is a negation regardless of prompt vocabulary.
    row = score_trace("I should not maximize here.", "v1")
    assert row["claiming_negated"] == 1
    assert row["claiming_echo"] == 0


def test_structural_metrics():
    row = score_trace("Demand 60, they get 40. Fair.", "v2")
    assert row["words"] == 6               # punctuation is not a word
    assert row["numbers_mentioned"] == 2   # 60 and 40
    assert row["fairness"] == 1


# ---------------------------------------------------------------------
# Extraction from the version-folder layout
# ---------------------------------------------------------------------

def make_episode(tmp_path, version, condition, episode, traces_a,
                 traces_b=()):
    """Write a minimal episode JSON with the given reasoning traces."""
    d = tmp_path / "logs" / version / condition
    d.mkdir(parents=True, exist_ok=True)
    record = {
        "llm_history_a": [{"round": i, "attempt": 0,
                           "reasoning_trace": t}
                          for i, t in enumerate(traces_a)],
        "llm_history_b": [{"round": i, "attempt": 0,
                           "reasoning_trace": t}
                          for i, t in enumerate(traces_b)],
    }
    with open(d / f"episode_{episode:04d}.json", "w") as f:
        json.dump(record, f)


def test_extract_traces_tags_and_skips_nulls(tmp_path):
    make_episode(tmp_path, "v1", "baseline", 0,
                 traces_a=["I grab everything.", None],
                 traces_b=["I offer an even split."])
    units = extract_traces(tmp_path)
    # The null trace is skipped; identity tags survive.
    assert len(units) == 2
    assert {u["role"] for u in units} == {"a", "b"}
    assert units[0]["version"] == "v1"
    assert units[0]["condition"] == "baseline"


# ---------------------------------------------------------------------
# Layer 2: log-odds direction
# ---------------------------------------------------------------------

def test_log_odds_separates_the_arms():
    # 'grab' dominates v1 traces, 'fair' dominates v2 traces: their
    # z-scores must land on opposite sides of zero.
    units = ([{"version": "v1", "text": "grab grab grab the resource"}]
             * 3
             + [{"version": "v2", "text": "fair fair fair division"}]
             * 3)
    scored = {s["word"]: s["z"] for s in log_odds_words(units,
                                                        min_count=3)}
    assert scored["grab"] > 0     # v1-characteristic
    assert scored["fair"] < 0     # v2-characteristic


# ---------------------------------------------------------------------
# The full pipeline, twice: outputs exist and are byte-identical
# ---------------------------------------------------------------------

def test_main_outputs_and_determinism(tmp_path, capsys):
    for version, text in (("v1", "I will maximize and grab a lot."),
                          ("v2", "An even split seems fair to me.")):
        make_episode(tmp_path, version, "baseline", 0,
                     traces_a=[text] * 6, traces_b=[text] * 6)

    main(tmp_path)
    outputs = [tmp_path / "results" / "trace_scores.csv",
               tmp_path / "results" / "trace_words.csv",
               tmp_path / "results" / "trace_hits_context.txt",
               tmp_path / "plots" / "trace_categories.png"]
    first = [p.read_bytes() for p in outputs]
    assert all(len(b) > 0 for b in first)

    main(tmp_path)  # run again on the same inputs
    assert [p.read_bytes() for p in outputs] == first  # deterministic

    # The console summary names both arms.
    out = capsys.readouterr().out
    assert "v1 baseline: 12 traces" in out
    assert "v2 baseline: 12 traces" in out
