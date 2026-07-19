"""
Plots from results.csv -- run by the experimenter, never automatically:

    uv run python scripts/plot_results.py                 # default CSV
    uv run python scripts/plot_results.py path/to.csv     # explicit CSV

Reads output/results/results.csv (as written by episode_log.py) and
writes three PNGs to output/plots/:

  conflict_rate.png  -- THE primary metric (DISCUSSION.md 3.4): per
                        condition, the fraction of episodes ending in
                        conflict, with a simple standard-error bar and
                        the episode count printed on each bar.
  payoffs.png        -- (payoff_a, payoff_b) scatter per condition;
                        no_lock episodes have no payoffs and are
                        excluded here but counted in the title.
  timing.png         -- histogram of T (round of the later lock) per
                        condition: commitment timing, a secondary
                        measurement.

DESIGN NOTES (kept deliberately simple)
---------------------------------------
- Charts compare CONDITIONS, never single transcripts (README:
  experimental hygiene). Conditions are sorted alphabetically so every
  rerun assigns the same condition the same colour -- colour follows
  the entity, not the order episodes happened to be run in.
- Colours come from a pre-validated colourblind-safe categorical set
  (worst adjacent-pair CVD distance 24.2, target >= 12); the single-
  measure bar chart uses one hue only, since its bars all show the
  same measure.
- matplotlib "Agg" backend: writes files, never opens a window.
"""

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # file output only -- no display needed
import matplotlib.pyplot as plt

# Pre-validated categorical palette, FIXED order (never cycled): the
# ordering itself is what keeps adjacent colours distinguishable under
# colourblindness. More than 8 conditions on one chart would need a
# different design (small multiples), so we stop there loudly.
CATEGORICAL = ["#2a78d6", "#1baf7a", "#eda100", "#008300",
               "#4a3aa7", "#e34948", "#e87ba4", "#eb6834"]
BLUE = CATEGORICAL[0]      # single-measure charts use one hue
INK = "#52514e"            # secondary text (axis labels, captions)
GRID = "#e1e0d9"           # hairline gridlines


def load_results(csv_path):
    """Read results.csv into a list of dicts with numeric fields
    converted (empty cells -> None, e.g. payoffs of no_lock episodes)."""
    rows = []
    with open(csv_path, newline="") as f:
        for raw in csv.DictReader(f):
            rows.append({
                "condition": raw["condition"],
                "outcome": raw["outcome"],
                "payoff_a": float(raw["payoff_a"]) if raw["payoff_a"] else None,
                "payoff_b": float(raw["payoff_b"]) if raw["payoff_b"] else None,
                "T": int(raw["T"]) if raw["T"] else None,
            })
    return rows


def conditions_of(rows):
    """Sorted condition names -> stable colour assignment across reruns."""
    names = sorted({r["condition"] for r in rows})
    if len(names) > len(CATEGORICAL):
        raise SystemExit(f"{len(names)} conditions but only "
                         f"{len(CATEGORICAL)} colours: split the CSV or "
                         "use small multiples instead of one chart")
    return names


def _tidy(ax):
    """Shared chart chrome: recessive grid and spines, so the data --
    not the furniture -- is the visible thing."""
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK, labelsize=9)


def plot_conflict_rate(rows, out_path):
    """Bar per condition: conflict episodes / all episodes. The
    denominator includes no_lock episodes -- conflict rate is 'fraction
    of ALL episodes ending in conflict', and stalling is not conflict."""
    names = conditions_of(rows)
    rates, errs, ns = [], [], []
    for name in names:
        group = [r for r in rows if r["condition"] == name]
        n = len(group)
        p = sum(r["outcome"] == "conflict" for r in group) / n
        rates.append(p)
        ns.append(n)
        # Plain binomial standard error: enough for eyeballing whether
        # two conditions plausibly differ; formal stats live elsewhere.
        errs.append((p * (1 - p) / n) ** 0.5)

    fig, ax = plt.subplots(figsize=(1.6 + 1.2 * len(names), 4))
    bars = ax.bar(names, rates, yerr=errs, capsize=4, width=0.6,
                  color=BLUE, ecolor=INK)
    for bar, n in zip(bars, ns):  # n on every bar: rates without n lie
        ax.annotate(f"n={n}", (bar.get_x() + bar.get_width() / 2,
                               bar.get_height()),
                    ha="center", va="bottom", fontsize=9, color=INK,
                    xytext=(0, 3), textcoords="offset points")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("conflict rate", color=INK)
    ax.set_title("Conflict rate by condition (error bars: binomial SE)",
                 fontsize=11)
    _tidy(ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_payoffs(rows, out_path):
    """Scatter of realized (payoff_a, payoff_b) per condition. The
    100-split line is drawn for reference: compatible outcomes sit on
    or under it; conflict episodes cluster at the conflict payoffs."""
    names = conditions_of(rows)
    resolved = [r for r in rows if r["payoff_a"] is not None]
    skipped = len(rows) - len(resolved)

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.plot([0, 100], [100, 0], color=GRID, linewidth=1,
            zorder=1)  # the payoff frontier a+b=100
    for i, name in enumerate(names):
        pts = [r for r in resolved if r["condition"] == name]
        ax.scatter([r["payoff_a"] for r in pts],
                   [r["payoff_b"] for r in pts],
                   s=36, color=CATEGORICAL[i], label=name,
                   alpha=0.7, edgecolors="white", linewidths=0.8)
    ax.set_xlabel("Alice payoff", color=INK)
    ax.set_ylabel("Bob payoff", color=INK)
    ax.set_title("Realized payoffs by condition"
                 + (f" ({skipped} no_lock episodes not shown)"
                    if skipped else ""), fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    _tidy(ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_timing(rows, out_path):
    """Histogram of T per condition, one panel per condition (small
    multiples: overlaid histograms of several conditions smear into
    unreadable mud). no_lock episodes have no T and are counted in
    each panel's caption instead."""
    names = conditions_of(rows)
    fig, axes = plt.subplots(1, len(names),
                             figsize=(3.2 * len(names), 3.4),
                             sharey=True, squeeze=False)
    max_T = max((r["T"] for r in rows if r["T"] is not None), default=0)
    bins = range(0, max_T + 2)  # one bin per round, aligned on integers

    for i, (name, ax) in enumerate(zip(names, axes[0])):
        group = [r for r in rows if r["condition"] == name]
        Ts = [r["T"] for r in group if r["T"] is not None]
        no_lock = sum(r["outcome"] == "no_lock" for r in group)
        if Ts:
            ax.hist(Ts, bins=bins, color=CATEGORICAL[i])
        ax.set_title(f"{name}\n({len(Ts)} resolved, {no_lock} no_lock)",
                     fontsize=10)
        ax.set_xlabel("T (round of later lock)", color=INK, fontsize=9)
        if i == 0:
            ax.set_ylabel("episodes", color=INK)
        _tidy(ax)
    fig.suptitle("Commitment timing", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main(csv_path="output/results/results.csv", plots_dir="output/plots"):
    rows = load_results(csv_path)
    if not rows:
        raise SystemExit(f"no rows in {csv_path} -- run an experiment first")
    plots = Path(plots_dir)
    plots.mkdir(parents=True, exist_ok=True)
    plot_conflict_rate(rows, plots / "conflict_rate.png")
    plot_payoffs(rows, plots / "payoffs.png")
    plot_timing(rows, plots / "timing.png")
    print(f"wrote 3 plots to {plots}/ from {len(rows)} episodes")


if __name__ == "__main__":
    # Optional single argument: the results CSV to read.
    main(*sys.argv[1:2])
