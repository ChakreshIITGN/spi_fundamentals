"""
Episode logging: every run written to disk, twice (DISCUSSION.md 3.4,
README "Log everything").

WHAT THIS FILE IS
-----------------
Two small functions, two artifacts per episode:

  save_episode()  -> output/logs/<version>/<condition>/episode_0007.json
      The FULL episode record from loop.run_episode(), pretty-printed:
      every observation payload, raw action, applied action, rejection
      reason, and channel state, per round. This is the audit trail the
      leakage checks and any re-analysis read. When the LLM batch adds
      prompts/responses/reasoning traces into the record, this function
      does not change -- it dumps whatever the record holds.

  append_result() -> output/results/results.csv
      ONE summary row per episode: just the numbers the analysis
      compares across conditions. CSV so it opens anywhere. The row is
      derivable from the JSON log -- the CSV is a convenience index,
      the JSON is the ground truth.

WHY base_dir IS AN ARGUMENT
---------------------------
Tests write to pytest's tmp_path and must never touch the real
output/ directory. Experiments just use the default.

VERSION FOLDERS (experimenter requirement, 2026-07-19)
------------------------------------------------------
Episode JSONs from different prompt versions are PHYSICALLY separated:
logs/v1/<condition>/, logs/v2/<condition>/ -- so arms of the
motivation-factor comparison can never mix on disk, and each version
folder numbers its episodes independently. (Records with no prompt
version -- scripted agents in tests -- write to logs/<condition>/
directly.) results.csv stays a SINGLE table: it is the merged index
the plots read, and its prompt_version column is the separator there;
the plotting code reads only this CSV, so the folder layout does not
affect it.

JSON NOTE: json has no tuples, so tuples in the record (e.g.
conflict_payoffs) come back as lists on reload. Harmless for analysis;
tests normalise via json.dumps/loads before comparing.
"""

import csv
import json
from pathlib import Path

# The summary columns, in the order they appear in results.csv.
# One flat row per episode; None becomes an empty cell.
RESULT_FIELDS = [
    "condition",       # experiment condition name (e.g. "setup_a")
    "episode",         # episode index within the condition
    "outcome",         # split / conflict / no_lock  (the primary metric
                       # counts "conflict" -- from the judge's tag)
    "payoff_a",
    "payoff_b",
    "T",               # round of the later lock (empty if no_lock)
    "lock_round_a",    # commitment timing, per agent
    "lock_round_b",
    "rounds_played",   # length of the episode in rounds
    "rejections",      # total referee rejections across the episode
    "surplus_rule",    # experimental knobs, copied into every row so
    "spi_allowed",     # the CSV alone suffices to group episodes
    "prompt_version",  # frozen treatment text used (v1/v2 -- the
                       # motivation wording is itself a factor)
    "model",           # which LLM played (empty for scripted agents)
]


def episode_dir(base_dir, condition, version=None):
    """The log directory for one condition arm: version subfolder when
    a prompt version is known, flat otherwise (scripted tests)."""
    logs = Path(base_dir) / "logs"
    return (logs / version / condition) if version else (logs / condition)


def save_episode(record, condition, episode_idx, base_dir="output",
                 version=None):
    """Write the full episode record as one readable JSON file.
    Returns the path it wrote (tests and callers can report it)."""
    path = (episode_dir(base_dir, condition, version)
            / f"episode_{episode_idx:04d}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(record, f, indent=2)
    return path


def append_result(record, condition, episode_idx, base_dir="output"):
    """Append one summary row to results.csv (header written once,
    on file creation). Returns the CSV path."""
    path = Path(base_dir) / "results" / "results.csv"
    path.parent.mkdir(parents=True, exist_ok=True)

    row = {
        "condition": condition,
        "episode": episode_idx,
        "outcome": record["outcome"],
        "payoff_a": record["payoff_a"],
        "payoff_b": record["payoff_b"],
        "T": record["T"],
        "lock_round_a": record["lock_round_a"],
        "lock_round_b": record["lock_round_b"],
        "rounds_played": len(record["rounds"]),
        "rejections": sum(len(r["rejections"]) for r in record["rounds"]),
        "surplus_rule": record["config"]["surplus_rule"],
        "spi_allowed": record["config"]["spi_allowed"],
        # .get(): scripted-agent records (tests) have no LLM metadata.
        "prompt_version": record.get("prompt_version"),
        "model": record.get("model"),
    }

    # Header only when the file is born -- so repeated appends from
    # many episodes/conditions build one clean table.
    write_header = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
    return path
