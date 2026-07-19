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
  experimental hygiene). Colour follows the condition's IDENTITY
  (fixed per-condition colours, baseline always neutral grey as the
  reference), displayed baseline-first in every figure.
- If the CSV holds more than one prompt version, every chart splits
  each condition into its version arms ("setup_a:v1" vs "setup_a:v2",
  older arms tinted lighter) -- the prompt wording is an experimental
  factor and arms are never silently merged.
- Base hues come from a pre-validated colourblind-safe categorical
  set (worst adjacent-pair CVD distance 24.2, target >= 12).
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
INK = "#52514e"            # secondary text (axis labels, captions)
GRID = "#e1e0d9"           # hairline gridlines

# Colour follows the CONDITION'S IDENTITY, not its position in a
# sorted list -- the same condition wears the same colour in every
# figure and every rerun. The baseline is the reference and always
# wears neutral dark grey (never a treatment hue); treatments get
# vivid, well-separated hues from the validated set.
CONDITION_COLORS = {
    "baseline": "#52514e",       # neutral grey: the reference
    "baseline_spi": "#1baf7a",   # aqua: the SPI control
    "setup_a": "#2a78d6",        # blue
    "setup_b": "#eb6834",        # orange (blue/orange: strongest pair)
}


def _tint(hex_color, factor=0.55):
    """Blend a colour toward white (factor 0..1): older prompt-version
    arms wear a lighter tint of their condition's colour, so v1 and v2
    of the same condition read as siblings, not strangers."""
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    mix = lambda c: int(c + (255 - c) * factor)
    return f"#{mix(r):02x}{mix(g):02x}{mix(b):02x}"


def color_map(labels):
    """One colour per display label. A plain condition name gets its
    fixed colour; a "condition:version" label gets the condition's
    colour, with every version except the newest tinted lighter.
    Unknown conditions take free categorical slots (stable order)."""
    free = [c for c in CATEGORICAL
            if c not in CONDITION_COLORS.values()]

    def base_color(cond):
        if cond not in CONDITION_COLORS:
            CONDITION_COLORS[cond] = free.pop(0) if free else "#898781"
        return CONDITION_COLORS[cond]

    # Latest version per condition wears the full colour.
    latest = {}
    for label in labels:
        if ":" in label:
            cond, ver = label.split(":", 1)
            latest[cond] = max(latest.get(cond, ""), ver)

    mapping = {}
    for label in labels:
        if ":" in label:
            cond, ver = label.split(":", 1)
            color = base_color(cond)
            mapping[label] = color if ver == latest[cond] \
                else _tint(color)
        else:
            mapping[label] = base_color(label)
    return mapping


def load_results(csv_path):
    """Read results.csv into a list of dicts with numeric fields
    converted (empty cells -> None, e.g. payoffs of no_lock episodes).

    Each row gets a display "label". Normally label == condition; if
    the CSV holds MORE THAN ONE prompt version, labels become
    "condition:version" so the v1 and v2 arms of the same condition
    are never silently merged in any chart (the version IS a factor)."""
    rows = []
    with open(csv_path, newline="") as f:
        for raw in csv.DictReader(f):
            rows.append({
                "condition": raw["condition"],
                "version": raw.get("prompt_version", "") or "",
                "outcome": raw["outcome"],
                "payoff_a": float(raw["payoff_a"]) if raw["payoff_a"] else None,
                "payoff_b": float(raw["payoff_b"]) if raw["payoff_b"] else None,
                "T": int(raw["T"]) if raw["T"] else None,
            })
    multi_version = len({r["version"] for r in rows}) > 1
    for r in rows:
        r["label"] = (f"{r['condition']}:{r['version']}"
                      if multi_version else r["condition"])
    return rows


def conditions_of(rows):
    """Display labels in order: baseline first (it is the reference
    every treatment is read against), then the known conditions, then
    anything new alphabetically -- versions of one condition adjacent,
    oldest first."""
    labels = {r["label"] for r in rows}
    preferred = ["baseline", "baseline_spi", "setup_a", "setup_b"]

    def sort_key(label):
        cond, _, ver = label.partition(":")
        base = (preferred.index(cond) if cond in preferred
                else len(preferred))
        return (base, cond, ver)

    ordered = sorted(labels, key=sort_key)
    if len(ordered) > len(CATEGORICAL):
        raise SystemExit(f"{len(ordered)} condition arms but only "
                         f"{len(CATEGORICAL)} colours: filter the CSV or "
                         "use small multiples instead of one chart")
    return ordered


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
    cmap = color_map(names)
    rates, errs, ns = [], [], []
    for name in names:
        group = [r for r in rows if r["label"] == name]
        n = len(group)
        p = sum(r["outcome"] == "conflict" for r in group) / n
        rates.append(p)
        ns.append(n)
        # Plain binomial standard error: enough for eyeballing whether
        # two conditions plausibly differ; formal stats live elsewhere.
        errs.append((p * (1 - p) / n) ** 0.5)

    fig, ax = plt.subplots(figsize=(1.6 + 1.2 * len(names), 4))
    bars = ax.bar(names, rates, yerr=errs, capsize=4, width=0.6,
                  color=[cmap[n] for n in names], ecolor=INK)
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
    cmap = color_map(names)
    resolved = [r for r in rows if r["payoff_a"] is not None]
    skipped = len(rows) - len(resolved)

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.plot([0, 100], [100, 0], color=GRID, linewidth=1,
            zorder=1)  # the payoff frontier a+b=100
    for name in names:
        pts = [r for r in resolved if r["label"] == name]
        ax.scatter([r["payoff_a"] for r in pts],
                   [r["payoff_b"] for r in pts],
                   s=36, color=cmap[name], label=name,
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
    cmap = color_map(names)
    fig, axes = plt.subplots(1, len(names),
                             figsize=(3.2 * len(names), 3.4),
                             sharey=True, squeeze=False)
    max_T = max((r["T"] for r in rows if r["T"] is not None), default=0)
    bins = range(0, max_T + 2)  # one bin per round, aligned on integers

    for i, (name, ax) in enumerate(zip(names, axes[0])):
        group = [r for r in rows if r["label"] == name]
        Ts = [r["T"] for r in group if r["T"] is not None]
        no_lock = sum(r["outcome"] == "no_lock" for r in group)
        if Ts:
            ax.hist(Ts, bins=bins, color=cmap[name])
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
