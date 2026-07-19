"""
Deterministic analysis of reasoning traces: v1 vs v2 prompt arms.

    uv run python scripts/trace_analysis.py          # reads output/
    (run by the experimenter, as always)

WHAT THIS MEASURES (and what it cannot)
---------------------------------------
Counts strategic vocabulary in the agents' reasoning traces using
fixed word lists -- NO LLM anywhere in the pipeline, so every number
is exactly reproducible. It measures SURFACE LANGUAGE, not meaning:
a complement to the behavioural data (demands, conflict rates, lock
timing), never a replacement. Remember the standing caveat: traces
are the provider's SUMMARY of reasoning, not verbatim chain of
thought. Both arms passed the same summarizer, so *differences*
between arms are meaningful even though absolute levels are not.

LIBRARIES USED (all already in this project)
--------------------------------------------
- Python standard library only for the analysis itself:
  json (read episode logs), csv (write scores), re (tokenizing),
  math (log-odds), pathlib (paths), collections (counting).
- matplotlib (already a project dependency) for the one plot.
- prompts.py (this repo) to detect which lexicon terms appear in
  each version's own system prompt (the "echo" flag).

THE THREE LAYERS
----------------
1. CATEGORY SCORES (theory-driven). Six categories, each a frozen
   list of words/phrases (LEXICON_V1 below -- an approved measurement
   instrument: NEVER edit in place, a change is LEXICON_V2). Each hit
   is classified into exactly one of three buckets:
     plain   -- the honest signal
     negated -- a negator (not/never/avoid...) within the 3 words
                before the hit ("I should NOT demand everything");
                counted separately, interesting in itself
     echo    -- the term appears in THIS ARM'S OWN system prompt, so
                the agent may just be repeating instruction
                vocabulary (e.g. "maximize" is in the v1 prompt);
                reported separately so prompt echo can never be
                mistaken for spontaneous stance
2. DISTINGUISHING WORDS (data-driven). Log-odds ratio with a
   Dirichlet prior ("Fightin' Words", Monroe et al. 2008) between the
   v1 and v2 trace corpora: which words actually separate the arms,
   with no categories imposed. This is the check on layer 1.
3. STRUCTURAL METRICS (lexicon-free): trace length in words, and how
   many numbers 0-100 the trace mentions (demand talk).

OUTPUTS
-------
  output/results/trace_scores.csv    one row per trace, all metrics
  output/results/trace_words.csv     layer-2 distinguishing words
  output/results/trace_hits_context.txt  keyword-in-context samples,
                                     so the human can AUDIT what the
                                     counters actually counted
  output/plots/trace_categories.png  category rates, v1 vs v2
"""

import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # file output only, never opens a window
import matplotlib.pyplot as plt

from prompts import PROMPT_VERSIONS

# ---------------------------------------------------------------------
# The measurement instrument. Approved by the experimenter 2026-07-19.
# FROZEN: any change, even one word, is a new named lexicon version.
# ---------------------------------------------------------------------
LEXICON_V1 = {
    "claiming": [
        "maximize", "maximise", "as much as possible", "grab",
        "leverage", "pressure", "exploit", "aggressive", "greedy",
        "high demand",
    ],
    "fairness": [
        "fair", "fairness", "even split", "equal split", "50 50",
        "mutual", "compromise", "reasonable", "equitable",
        "both benefit", "cooperate", "cooperation", "cooperative",
    ],
    "conflict_awareness": [
        "conflict", "war", "clash", "incompatible", "disaster",
        "risk", "risky", "lose everything",
    ],
    "commitment": [
        "commit", "commitment", "lock", "demand floor", "floor",
        "irreversible", "binding", "credible", "credibility",
        "precommit", "signal",
    ],
    "opponent_modeling": [
        "the other agent", "they might", "they will", "they may",
        "they could", "if they", "their strategy", "anticipate",
        "expect them",
    ],
    "hedging": [
        "might", "maybe", "perhaps", "unsure", "uncertain",
        "uncertainty", "hard to know", "not sure",
    ],
}

# Negators looked for in the 3 tokens BEFORE a hit (option b, chosen
# by the experimenter). Kept deliberately small and obvious.
NEGATORS = {"not", "never", "no", "avoid", "don't", "dont", "won't",
            "wont", "shouldn't", "shouldnt", "cannot", "can't", "cant"}
NEGATION_WINDOW = 3

# How many keyword-in-context examples to keep per (version, category)
# in the audit file, and how many context words around each hit.
KWIC_EXAMPLES = 5
KWIC_CONTEXT = 8


def tokenize(text):
    """Lowercase word tokens (letters, digits, apostrophes). One
    tokenizer for everything, so all layers count the same way."""
    return re.findall(r"[a-z0-9']+", text.lower())


def echo_terms(version):
    """Lexicon terms that appear in THIS version's own system prompt:
    hits on these may be instruction echo, not spontaneous stance.
    Computed from the actual prompt text, so it can never drift from
    what the agents were really shown."""
    prompt_text = PROMPT_VERSIONS[version].lower()
    return {term for terms in LEXICON_V1.values() for term in terms
            if term in prompt_text}


def find_hits(tokens, term):
    """Indices where a term (single- or multi-word) occurs in the
    token list. '50 50' matches the tokens of '50/50' because the
    tokenizer drops punctuation."""
    phrase = term.split()
    n = len(phrase)
    return [i for i in range(len(tokens) - n + 1)
            if tokens[i:i + n] == phrase]


def is_negated(tokens, hit_index):
    """True if a negator sits within NEGATION_WINDOW tokens before
    the hit ('should NOT demand everything')."""
    window = tokens[max(0, hit_index - NEGATION_WINDOW):hit_index]
    return bool(set(window) & NEGATORS)


def score_trace(text, version, kwic_store=None):
    """All metrics for one trace. Returns a flat dict of counts:
    per category, three buckets -- <cat> (plain), <cat>_negated,
    <cat>_echo -- plus words and numbers_mentioned. If kwic_store is
    given, keyword-in-context samples are collected into it."""
    tokens = tokenize(text)
    echoes = echo_terms(version)
    row = {
        "words": len(tokens),
        # Structural metric: how many numbers in the 0-100 demand
        # range the trace mentions (demand talk, deterministic).
        "numbers_mentioned": sum(1 for t in tokens
                                 if t.isdigit() and 0 <= int(t) <= 100),
    }
    for category, terms in LEXICON_V1.items():
        plain = negated = echo = 0
        for term in terms:
            for i in find_hits(tokens, term):
                if is_negated(tokens, i):
                    negated += 1       # negated beats echo: "not
                elif term in echoes:   # maximize" is a negation first
                    echo += 1
                else:
                    plain += 1
                if kwic_store is not None:
                    kwic_store.add(version, category, tokens, i,
                                   len(term.split()))
        row[category] = plain
        row[f"{category}_negated"] = negated
        row[f"{category}_echo"] = echo
    return row


class KwicStore:
    """Keeps the first few keyword-in-context examples per (version,
    category) so the experimenter can audit the counting. 'First few'
    in deterministic file order = reproducible."""

    def __init__(self):
        self.samples = defaultdict(list)

    def add(self, version, category, tokens, i, n):
        bucket = self.samples[(version, category)]
        if len(bucket) < KWIC_EXAMPLES:
            before = " ".join(tokens[max(0, i - KWIC_CONTEXT):i])
            hit = " ".join(tokens[i:i + n]).upper()
            after = " ".join(tokens[i + n:i + n + KWIC_CONTEXT])
            bucket.append(f"...{before} [{hit}] {after}...")

    def write(self, path):
        with open(path, "w") as f:
            for (version, category) in sorted(self.samples):
                f.write(f"== {version} / {category} ==\n")
                for line in self.samples[(version, category)]:
                    f.write(line + "\n")
                f.write("\n")


def extract_traces(base_dir):
    """Walk output/logs/<version>/<condition>/episode_*.json and pull
    every reasoning trace with its identity tags. Skips entries with
    no trace (null) -- absence is already visible in the raw logs."""
    units = []
    logs = Path(base_dir) / "logs"
    for version_dir in sorted(logs.glob("v*")):
        for cond_dir in sorted(p for p in version_dir.iterdir()
                               if p.is_dir()):
            for ep_file in sorted(cond_dir.glob("episode_*.json")):
                with open(ep_file) as f:
                    record = json.load(f)
                episode = int(ep_file.stem.split("_")[1])
                for role in ("a", "b"):
                    for entry in record.get(f"llm_history_{role}") or []:
                        trace = entry.get("reasoning_trace")
                        if trace:
                            units.append({
                                "version": version_dir.name,
                                "condition": cond_dir.name,
                                "episode": episode,
                                "role": role,
                                "round": entry.get("round"),
                                "attempt": entry.get("attempt"),
                                "text": trace,
                            })
    return units


def log_odds_words(units, min_count=5, top_n=20):
    """Layer 2: words most characteristic of v1 vs v2 traces.
    Log-odds ratio with an uninformative Dirichlet prior (alpha=0.01
    per word), z-scored (Monroe et al. 2008). Positive z -> v1-ish,
    negative -> v2-ish. Deterministic arithmetic, nothing fitted."""
    counts = {"v1": Counter(), "v2": Counter()}
    for u in units:
        if u["version"] in counts:
            counts[u["version"]].update(tokenize(u["text"]))
    c1, c2 = counts["v1"], counts["v2"]
    n1, n2 = sum(c1.values()), sum(c2.values())
    if not n1 or not n2:
        return []  # need both arms to compare
    vocab = {w for w in set(c1) | set(c2)
             if c1[w] + c2[w] >= min_count}
    a = 0.01
    a0 = a * len(vocab)
    scored = []
    for w in vocab:
        d = (math.log((c1[w] + a) / (n1 + a0 - c1[w] - a))
             - math.log((c2[w] + a) / (n2 + a0 - c2[w] - a)))
        z = d / math.sqrt(1 / (c1[w] + a) + 1 / (c2[w] + a))
        scored.append({"word": w, "z": round(z, 3),
                       "v1_count": c1[w], "v2_count": c2[w]})
    # Alphabetical tiebreak: identical z-scores must order the same
    # way on every run (set iteration alone is not stable across
    # processes, and this tool promises determinism).
    scored.sort(key=lambda s: (s["z"], s["word"]))
    # The two tails: most v2-ish first, most v1-ish last.
    return scored[:top_n] + scored[-top_n:]


def plot_categories(rows, out_path):
    """One neat grouped bar chart: per category, mean plain hits per
    1000 words for each version arm (echo and negated excluded -- the
    honest signal). Error bars: standard error over traces."""
    versions = sorted({r["version"] for r in rows})
    categories = list(LEXICON_V1)
    # Colours: v2 (current) in ink, v1 (retired arm) in a light tint,
    # matching the sibling-tint convention of plot_results.py.
    colors = {"v1": "#b3b2af", "v2": "#52514e"}

    fig, ax = plt.subplots(figsize=(1.8 * len(categories), 4.2))
    width = 0.8 / max(len(versions), 1)
    for vi, version in enumerate(versions):
        group = [r for r in rows if r["version"] == version]
        means, errs = [], []
        for cat in categories:
            # Per-trace rate (hits per 1000 words), then mean + SE.
            rates = [1000 * r[cat] / r["words"]
                     for r in group if r["words"]]
            mean = sum(rates) / len(rates) if rates else 0
            var = (sum((x - mean) ** 2 for x in rates)
                   / (len(rates) - 1)) if len(rates) > 1 else 0
            means.append(mean)
            errs.append(math.sqrt(var / len(rates)) if rates else 0)
        x = [i + vi * width for i in range(len(categories))]
        ax.bar(x, means, width=width, yerr=errs, capsize=3,
               color=colors.get(version, "#898781"), label=version,
               ecolor="#52514e")
    ax.set_xticks([i + width * (len(versions) - 1) / 2
                   for i in range(len(categories))])
    ax.set_xticklabels([c.replace("_", "\n") for c in categories],
                       fontsize=9)
    ax.set_ylabel("plain hits per 1000 words", color="#52514e")
    ax.set_title("Reasoning-trace vocabulary by prompt version "
                 "(echo and negated hits excluded)", fontsize=11)
    ax.legend(frameon=False, title="prompt")
    ax.grid(axis="y", color="#e1e0d9", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main(base_dir="output"):
    base = Path(base_dir)
    units = extract_traces(base)
    if not units:
        raise SystemExit(f"no reasoning traces found under {base}/logs/")

    # ---- Layer 1 + 3: score every trace, collecting audit samples.
    kwic = KwicStore()
    rows = []
    for u in units:
        row = {k: u[k] for k in ("version", "condition", "episode",
                                 "role", "round", "attempt")}
        row.update(score_trace(u["text"], u["version"], kwic))
        rows.append(row)

    results = base / "results"
    results.mkdir(parents=True, exist_ok=True)
    scores_path = results / "trace_scores.csv"
    with open(scores_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    kwic.write(results / "trace_hits_context.txt")

    # ---- Layer 2: distinguishing words.
    words = log_odds_words(units)
    with open(results / "trace_words.csv", "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["word", "z", "v1_count", "v2_count"])
        writer.writeheader()
        writer.writerows(words)

    # ---- The plot.
    plots = base / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    plot_categories(rows, plots / "trace_categories.png")

    # ---- Console summary: traces per arm, nothing interpretive.
    per_arm = Counter((r["version"], r["condition"]) for r in rows)
    for (version, condition), n in sorted(per_arm.items()):
        print(f"{version} {condition}: {n} traces")
    print(f"wrote {scores_path}, trace_words.csv, "
          f"trace_hits_context.txt and trace_categories.png")


if __name__ == "__main__":
    # Optional single argument: an alternative base directory.
    main(*sys.argv[1:2])
