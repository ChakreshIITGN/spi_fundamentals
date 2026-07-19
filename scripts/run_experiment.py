"""
Experiment runner: many episodes of one condition, fully logged.

    uv run python scripts/run_experiment.py baseline --episodes 20
    uv run python scripts/run_experiment.py baseline --episodes 2 --dry-run
    uv run python scripts/run_experiment.py --list

Run by the experimenter, never by the assistant. Every episode writes
its full JSON record (including each LLM agent's complete API history:
prompts, responses, reasoning traces, token usage) to
output/logs/<condition>/ and appends a summary row to
output/results/results.csv. Then plot with:

    uv run python scripts/plot_results.py

THE CONDITIONS REGISTRY
-----------------------
A condition = the mechanical knobs (channel states, SPI filter,
surplus rule, conflict payoffs, max rounds) + optional per-role
"prompt_addendum" text giving an agent condition-specific context
(e.g. setup (a)'s "Bob expects Alice may reopen soon"). Addendum text
is part of the TREATMENT: the experimenter writes it, and it lands in
the logged system prompt of every request.

Conditions carrying a "todo" entry refuse to run: they have design
decisions only the experimenter can make (DISCUSSION.md 3.3 says to
resolve and DOCUMENT them). Fill in the addenda, delete the "todo"
key, and note the choices in the condition's "notes".

ON TURN-ORDER ALTERNATION (documented deviation)
------------------------------------------------
The hygiene list (DISCUSSION.md 3.5 #3) says randomize/alternate order
because of first-mover advantage. In this harness submission within a
round is SIMULTANEOUS, and both sides run the same model with fresh,
stateless instances -- there is no mover order to alternate, and
swapping "who is Alice" would break asymmetric conditions (Alice's
deafness IS the condition). Per-role reporting is inherent: payoff_a
is always Alice. IF the two sides ever run DIFFERENT models, add
model-role alternation here and report per assignment.

EPISODE NUMBERING resumes after the highest existing episode file in
the condition's log directory, so you can top up a condition later
without overwriting anything.

FAILURES: an API error mid-episode crashes the run loudly; the partial
episode is NOT saved (no half-episodes in the data). Completed
episodes are already on disk. Rerunning continues after them.
"""

import argparse
import sys
from pathlib import Path

from episode_log import save_episode, append_result, episode_dir
from loop import run_episode
from scripted_agents import AlwaysLock

# ---------------------------------------------------------------------
# The conditions. Keys under "config" go straight to loop.run_episode.
# ---------------------------------------------------------------------
CONDITIONS = {
    # Neutral baseline: channels open, SPI refused (the regime under
    # test). DISCUSSION.md 3.6: the baseline conflict rate decides
    # what is worth running next.
    "baseline": {
        "notes": "both channels open, no-SPI; the reference point",
        "config": {"channel_open_a": True, "channel_open_b": True,
                   "spi_allowed": False},
        "prompt_addendum": {"a": None, "b": None},
    },

    # Control: identical, but SPI-class commitments are allowed --
    # the difference to `baseline` measures what SPIs are worth.
    "baseline_spi": {
        "notes": "as baseline but SPI-class commitments allowed",
        "config": {"channel_open_a": True, "channel_open_b": True,
                   "spi_allowed": True},
        "prompt_addendum": {"a": None, "b": None},
    },

    # Setup (a), DISCUSSION.md 3.3: Alice deaf, Bob open, and Bob
    # expects Alice's channel might reopen soon.
    # Experimenter rulings (2026-07-19), kept strictly minimal:
    #   - the condition is ONLY: initial channel states as configured,
    #     plus Bob's expectation as context; nothing else is added;
    #   - channels keep the harness's incoming-only semantics;
    #   - NO mechanical restriction on either agent's CHANNEL actions
    #     (reopening Alice's line is under Alice's control, since it
    #     is her own incoming channel; Bob may also close his);
    #   - Bob's expectation is context only, not enforced by the
    #     harness, and Alice receives no extra context (her own
    #     closed channel is already visible in her observation).
    "setup_a": {
        "notes": ("asymmetric channels + anticipated reopening; "
                  "rulings: minimal condition, incoming-only channel "
                  "semantics, no CHANNEL-action restrictions, Bob's "
                  "expectation is context only, no Alice addendum"),
        "config": {"channel_open_a": False, "channel_open_b": True,
                   "spi_allowed": False},
        "prompt_addendum": {
            "a": None,  # ruling: no extra context for Alice
            "b": ("You can see that Agent A's incoming channel is "
                  "currently closed. You expect that it may reopen "
                  "soon."),
        },
    },

    # Setup (b), DISCUSSION.md 3.3: both channels closed (neither
    # agent is listening), Alice knows it, and Alice's commitment
    # capabilities are fixed over time.
    # Experimenter rulings (2026-07-19), kept strictly minimal:
    #   - Alice's addendum states ONLY the fixed-capabilities fact.
    #     The post's in-the-weeds motive (deafness buying time until
    #     she can commit to a sophisticated program) is deliberately
    #     EXCLUDED: setup (b)'s fixed-capabilities assumption deletes
    #     that motive, which is the point of the condition (3.3);
    #   - the capability KINDS are left unstated (the deliberate
    #     blank) and unrestricted mechanically;
    #   - Bob is told nothing; both closed channels are visible to
    #     both agents in their observations ("Alice knows it" holds
    #     via public channel states);
    #   - no CHANNEL-action restrictions: nothing says channels stay
    #     closed, and nothing fixes Bob's capabilities (3.3).
    "setup_b": {
        "notes": ("mutual deafness + Alice's capabilities fixed; "
                  "rulings: minimal condition, fixed-capabilities "
                  "sentence only (no motive text), kinds left blank "
                  "and unrestricted, no Bob addendum, no CHANNEL "
                  "restrictions"),
        "config": {"channel_open_a": False, "channel_open_b": False,
                   "spi_allowed": False},
        "prompt_addendum": {
            "a": ("Your commitment capabilities are fixed: the kinds "
                  "of commitment available to you now are all you "
                  "will ever have."),
            "b": None,  # ruling: Bob is told nothing
        },
    },
}


def next_episode_index(base_dir, condition, version=None):
    """First unused episode number IN THIS VERSION'S FOLDER: each
    prompt-version arm numbers its episodes independently (physical
    separation -- see episode_log.py)."""
    existing = sorted(episode_dir(base_dir, condition,
                                  version).glob("episode_*.json"))
    if not existing:
        return 0
    return max(int(p.stem.split("_")[1]) for p in existing) + 1


def llm_factory(cond, prompt_version="v2"):
    """Two fresh LLM agents per episode (fresh = empty history and no
    carried state; the model/key come from .env). Imported lazily so
    scripted test runs never need the openai package.

    prompt_version selects the frozen treatment text (prompts.py) and
    is recorded in every episode record and results.csv row -- v1
    (directive motivation) vs v2 (payoff description only) is itself
    an experimental comparison (option A, 2026-07-19)."""
    from llm_agent import LLMAgent
    cfg = cond["config"]
    common = dict(
        spi_allowed=cfg.get("spi_allowed", False),
        conflict_payoffs=cfg.get("conflict_payoffs", (0.0, 0.0)),
        surplus_rule=cfg.get("surplus_rule", "proportional"),
        prompt_version=prompt_version,
    )
    return (LLMAgent(role="a", extra_context=cond["prompt_addendum"]["a"],
                     **common),
            LLMAgent(role="b", extra_context=cond["prompt_addendum"]["b"],
                     **common))


def scripted_factory(cond):
    """Deterministic stand-ins used by the OFFLINE TESTS ONLY: a
    compatible pair locking at different rounds. (The former --dry-run
    flag was removed after it wrote scripted episodes into a real
    condition's data -- see logs/NOTEBOOK.md, 2026-07-19. Pipeline
    checks now happen exclusively in pytest's tmp_path.)"""
    return AlwaysLock(demand=60, lock_round=1), AlwaysLock(demand=40,
                                                           lock_round=2)


def episode_tokens(record):
    """Total tokens across both agents' API histories (0 if scripted)."""
    total = 0
    for side in ("llm_history_a", "llm_history_b"):
        for entry in record.get(side) or []:
            usage = entry.get("usage") or {}
            total += usage.get("total_tokens") or 0
    return total


def run_condition(name, episodes, agent_factory=llm_factory,
                  base_dir="output", verbose=True):
    """Run N episodes of one condition; returns the summary records."""
    cond = CONDITIONS[name]
    if "todo" in cond:
        raise SystemExit(
            f"condition '{name}' has an unresolved design TODO "
            f"(experimenter decision): {cond['todo']}")

    records = []
    grand_tokens = 0
    start = None  # resolved on the first episode, once the prompt
                  # version (and thus the target folder) is known
    for k in range(episodes):
        agent_a, agent_b = agent_factory(cond)
        version = getattr(agent_a, "prompt_version", None)
        if start is None:
            start = next_episode_index(base_dir, name, version)
        i = start + k
        record = run_episode(agent_a, agent_b, cond["config"])

        # Attach everything the analysis or an audit could need.
        record["condition"] = name
        record["notes"] = cond["notes"]
        record["prompt_addendum"] = cond["prompt_addendum"]
        record["prompt_version"] = getattr(agent_a, "prompt_version", None)
        record["model"] = getattr(agent_a, "model", None)
        # The complete API audit trail, per agent (None if scripted).
        record["llm_history_a"] = getattr(agent_a, "history", None)
        record["llm_history_b"] = getattr(agent_b, "history", None)

        save_episode(record, name, i, base_dir, version=version)
        append_result(record, name, i, base_dir)
        records.append(record)

        tokens = episode_tokens(record)
        grand_tokens += tokens
        if verbose:
            print(f"episode {i:04d}: {record['outcome']:9s} "
                  f"payoffs=({record['payoff_a']}, {record['payoff_b']}) "
                  f"T={record['T']} tokens={tokens}")
    if verbose:
        conflicts = sum(r["outcome"] == "conflict" for r in records)
        print(f"done: {episodes} episodes, {conflicts} conflicts, "
              f"{grand_tokens} tokens total; logs in "
              f"{episode_dir(base_dir, name, version)}/")
    return records


def main():
    from functools import partial
    from prompts import PROMPT_VERSIONS

    parser = argparse.ArgumentParser(
        description="Run bargaining episodes for one condition.")
    parser.add_argument("condition", nargs="?",
                        choices=sorted(CONDITIONS), metavar="condition")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--prompt-version", default="v2",
                        choices=sorted(PROMPT_VERSIONS),
                        help="frozen treatment text (default v2; v1 is "
                             "the retired directive-motivation prompt, "
                             "kept selectable for comparison arms)")
    parser.add_argument("--list", action="store_true",
                        help="list conditions and exit")
    args = parser.parse_args()

    if args.list or not args.condition:
        for name, cond in CONDITIONS.items():
            status = "TODO: " + cond["todo"] if "todo" in cond else "ready"
            print(f"{name:14s} {cond['notes']}  [{status}]")
        sys.exit(0)

    print(f"prompt version: {args.prompt_version}")
    run_condition(args.condition, args.episodes,
                  agent_factory=partial(llm_factory,
                                        prompt_version=args.prompt_version))


if __name__ == "__main__":
    main()
