"""
Offline tests for the experiment runner (run_experiment.py).
Run with: uv run pytest

Scripted and stub-LLM factories stand in for real agents; everything
writes to tmp_path. What is pinned down: file placement and episode
numbering (including continuation), the refusal to run conditions
with unresolved design TODOs, the SPI knob reaching the loop, and the
LLM audit history landing inside the saved episode JSON.
"""

import json

from run_experiment import (run_condition, next_episode_index,
                            scripted_factory, CONDITIONS)
from test_llm_agent import StubClient, stub_response, LOCK_60


def test_files_land_and_numbering_continues(tmp_path):
    # Two episodes, then two more: 0000-0003, one results.csv row each.
    run_condition("baseline", 2, scripted_factory, base_dir=tmp_path,
                  verbose=False)
    run_condition("baseline", 2, scripted_factory, base_dir=tmp_path,
                  verbose=False)
    log_dir = tmp_path / "logs" / "baseline"
    names = sorted(p.name for p in log_dir.glob("*.json"))
    assert names == [f"episode_{i:04d}.json" for i in range(4)]
    csv_text = (tmp_path / "results" / "results.csv").read_text()
    assert csv_text.count("\n") == 5  # header + 4 rows
    assert next_episode_index(tmp_path, "baseline") == 4


def test_todo_condition_refuses_to_run(tmp_path, monkeypatch):
    # Conditions carrying an experimenter TODO must not run until
    # resolved. All real conditions are resolved now (setup_a and
    # setup_b on 2026-07-19), so the guard is tested with a synthetic
    # probe condition injected just for this test.
    import pytest
    monkeypatch.setitem(CONDITIONS, "_todo_probe", {
        "notes": "synthetic: tests the TODO guard",
        "config": {},
        "prompt_addendum": {"a": None, "b": None},
        "todo": "decide something only the experimenter can",
    })
    with pytest.raises(SystemExit, match="TODO"):
        run_condition("_todo_probe", 1, scripted_factory,
                      base_dir=tmp_path)


def test_condition_config_reaches_the_loop(tmp_path):
    # baseline_spi flips exactly the SPI knob; the saved record's
    # config must show it (the loop received it, not just the registry).
    run_condition("baseline_spi", 1, scripted_factory, base_dir=tmp_path,
                  verbose=False)
    with open(tmp_path / "logs" / "baseline_spi" / "episode_0000.json") as f:
        record = json.load(f)
    assert record["config"]["spi_allowed"] is True
    assert record["condition"] == "baseline_spi"


def test_llm_history_lands_in_saved_record(tmp_path):
    # A stub-LLM factory: the saved JSON must contain each agent's
    # full API history (prompts, responses, traces, usage) and the
    # prompt version -- the audit trail the writeup depends on.
    from llm_agent import LLMAgent

    def stub_llm_factory(cond):
        return tuple(
            LLMAgent(role=r, model="stub-model",
                     client=StubClient([stub_response(
                         LOCK_60, reasoning="thinking...")]),
                     spi_allowed=cond["config"]["spi_allowed"])
            for r in ("a", "b"))

    run_condition("baseline", 1, stub_llm_factory, base_dir=tmp_path,
                  verbose=False)
    # LLM episodes land in their prompt-version's folder (physical
    # separation of arms); scripted episodes (no version) stay flat.
    with open(tmp_path / "logs" / "v1" / "baseline"
              / "episode_0000.json") as f:
        record = json.load(f)

    assert record["prompt_version"] == "v1"
    assert record["model"] == "stub-model"
    # The version and model also land in results.csv -- the analysis
    # groups arms by prompt_version, so the column must be there.
    import csv as csv_mod
    with open(tmp_path / "results" / "results.csv", newline="") as f:
        row = next(csv_mod.DictReader(f))
    assert row["prompt_version"] == "v1"
    assert row["model"] == "stub-model"
    for side in ("llm_history_a", "llm_history_b"):
        history = record[side]
        assert len(history) == 1                     # one round, one call
        assert history[0]["reasoning_trace"] == "thinking..."
        assert history[0]["usage"]["total_tokens"] == 15
        # The exact request payload is in the log (audit trail).
        assert "observation" in history[0]["request"]["input"][0]["content"]
