"""
Tests for episode logging (episode_log.py) and plotting
(plot_results.py). Run with: uv run pytest

Everything writes to pytest's tmp_path -- the real output/ directory
is never touched by tests. Episodes come from real run_episode calls
with scripted agents, so what gets logged is exactly what experiments
will log.
"""

import csv
import json

from episode_log import save_episode, append_result, RESULT_FIELDS
from loop import run_episode
from plot_results import main as plot_main
from scripted_agents import AlwaysLock, GreedyGrabber, Waiter


def test_save_episode_roundtrip(tmp_path):
    # The JSON file lands in logs/<condition>/ and reloads to exactly
    # the record that was saved. Compare after a dumps/loads pass on
    # the original: JSON has no tuples, so e.g. conflict_payoffs
    # (a tuple in config) legitimately comes back as a list.
    record = run_episode(GreedyGrabber(), GreedyGrabber())
    path = save_episode(record, "test_cond", 7, base_dir=tmp_path)

    assert path == tmp_path / "logs" / "test_cond" / "episode_0007.json"
    with open(path) as f:
        reloaded = json.load(f)
    assert reloaded == json.loads(json.dumps(record))


def test_append_result_rows_and_header(tmp_path):
    # Two appends -> one header + two rows, with the right values in
    # the right columns (conflict episode: payoffs 0, T 0).
    record = run_episode(GreedyGrabber(), GreedyGrabber())
    append_result(record, "test_cond", 0, base_dir=tmp_path)
    path = append_result(record, "test_cond", 1, base_dir=tmp_path)

    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert list(rows[0].keys()) == RESULT_FIELDS
    assert rows[0]["outcome"] == "conflict"
    assert float(rows[0]["payoff_a"]) == 0.0
    assert rows[0]["T"] == "0"
    assert rows[1]["episode"] == "1"


def test_no_lock_row_has_empty_payoffs(tmp_path):
    # no_lock episodes never resolved: payoffs and T are None, which
    # must land as EMPTY cells (not "None" strings) in the CSV.
    record = run_episode(Waiter(), Waiter(), {"max_rounds": 4})
    path = append_result(record, "stall", 0, base_dir=tmp_path)

    with open(path, newline="") as f:
        row = next(csv.DictReader(f))
    assert row["outcome"] == "no_lock"
    assert row["payoff_a"] == "" and row["T"] == ""
    assert row["rounds_played"] == "4"


def test_rejection_count_is_logged(tmp_path):
    # The rejections column aggregates referee rejections over the
    # whole episode (here: SPITryer's round-0 SPI attempt = exactly 1).
    from scripted_agents import SPITryer
    record = run_episode(SPITryer(), AlwaysLock(40), {"max_rounds": 4})
    path = append_result(record, "spi", 0, base_dir=tmp_path)
    with open(path, newline="") as f:
        row = next(csv.DictReader(f))
    assert row["rejections"] == "1"


def test_plots_end_to_end(tmp_path):
    # Full pipeline on real (scripted) episodes across two conditions
    # with all three outcomes present: plot_results.main() must produce
    # the three PNGs, non-empty, without needing a display.
    episodes = [
        ("peace", run_episode(AlwaysLock(60, 1), AlwaysLock(40, 2))),
        ("peace", run_episode(Waiter(), Waiter(), {"max_rounds": 3})),
        ("war", run_episode(GreedyGrabber(), GreedyGrabber())),
        ("war", run_episode(AlwaysLock(50), AlwaysLock(50))),
    ]
    for i, (cond, record) in enumerate(episodes):
        append_result(record, cond, i, base_dir=tmp_path)

    plots_dir = tmp_path / "plots"
    plot_main(tmp_path / "results" / "results.csv", plots_dir)

    for name in ("conflict_rate.png", "payoffs.png", "timing.png"):
        assert (plots_dir / name).stat().st_size > 0
