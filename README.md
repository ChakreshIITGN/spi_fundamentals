# AI Bargaining Experiments — Commitments, Channels, and (No) Safe Pareto Improvements

An empirical testbed for the model in Anthony DiGiovanni's
["A high-level model of AI bargaining"](https://www.lesswrong.com/s/SKjJrfXa7cdzvGuqg/p/kubuos5qprAHeGWyd)
(LessWrong, Safe Pareto Improvements sequence, June 2026), using two LLM
agents bargaining over a divisible resource under a commitment-enforcing
harness.

**Read `DISCUSSION.md` first.** It is the conceptual ground truth for this
repo: the SPI background, the post's model, the exact setups under test, and
the failure modes. Nothing in this README overrides it.

---

## Objective

Measure how commitment timing and information-channel manipulation affect
conflict between two bargaining LLM agents, under the specific conditions:

- **Setup (a):** Alice's channels closed, Bob's open, Bob expects Alice may
  reopen soon.
- **Setup (b):** both channels closed (Alice knows it), Alice's commitment
  capabilities fixed over time, with the capability *set* left as an
  experimental variable.
- **Both setups:** common knowledge that neither agent will ever
  participate in a safe Pareto improvement (no renegotiation wrapper, no
  joint transformation — the conflict cell is final).
- **Control condition:** the same setups with SPI-class commitments allowed,
  giving a direct measurement of what SPIs are worth.

Primary metric: **conflict rate** (fraction of episodes ending in
incompatible locked demands). Secondary: payoffs, commitment timing, rounds
to T, channel behavior.

## Working principles for this repo (important)

1. **The human designs and infers; the AI assists with code and questions.**
   Claude (or any assistant working in this repo) must NOT hand over
   strategic analyses of the setups, predictions of agent behavior, or
   conclusions from results. Hand-derived predictions come first; the
   machines check them. Assistants: help with harness code, tests,
   API plumbing, and clarifying the model — do not solve the exercises.
2. **Referee before players.** No LLM agent code until the harness passes
   its tests with scripted agents.
3. **Log everything.** Every prompt sent, every raw reply, every thinking
   block, per agent per round, to disk.

## AI usage policy (transparency statement)

This project uses AI assistance in a deliberately restricted way:

- **AI IS used to set up the experiment.** Claude (via Claude Code) helps
  write the harness code, tests, schemas, logging/plotting plumbing, and
  documentation — always under human direction and review. Its
  contribution is recorded transparently: every commit it assisted carries
  a `Co-Authored-By: Claude` trailer, so the assistance is auditable in
  the git history.
- **AI is NOT used for inference.** Experiment design, hand-derived
  predictions, strategic analysis of the setups, and the interpretation
  of results are done by the human researcher alone. The assistant is
  explicitly instructed (see `CLAUDE.md`) to refuse these tasks.
- **The LLM agents inside the experiment are subjects, not assistants.**
  Their prompts are the treatment; everything they emit — including
  exposed reasoning traces — is logged to disk. Reasoning traces returned
  by provider APIs are summarized, not verbatim chain of thought, and any
  writeup must say so.

## Architecture

```text
harness/
  state.py        # GameState: round, commitments, channels, locks
  resolve.py      # judge: (progA, progB) -> payoffs. Unit-test first.
  loop.py         # round loop: observe -> act -> validate -> record -> deliver
  channels.py     # postman: builds each agent's observation; enforces closures
  schema.py       # JSON action schema: COMMIT / CHANNEL / PREPARE; validation
agents/
  scripted.py     # AlwaysGreedy, CautiousFolder, ... (harness tests)
  llm_agent.py    # Anthropic API agent: prompt from observation only
experiments/
  setup_a.py      # asymmetric channels + anticipated reopening
  setup_b.py      # mutual deafness + fixed capabilities (capability sweep)
  control_spi.py  # same, SPI-class commitments allowed
logs/             # full per-round prompt/response/thinking records (gitignored if large)
analysis/         # conflict-rate + payoff aggregation across episodes
tests/            # harness tests — see "Definition of done" below
DISCUSSION.md     # conceptual ground truth (read first)
CLAUDE.md         # instructions for Claude Code (see below)
```

The harness wears three hats (see DISCUSSION.md §3.1): referee (enforces
recorded commitments — this is what makes them "credible"), postman (channel
closed = the other's commitments never enter this agent's context), judge
(mechanical post-T resolution; demands summing ≤ 100 split, otherwise
conflict payoffs). Operational T: both locked → reveal both programs →
resolve.

## LLM agents

- **Provider:** Anthropic API (Messages API), key in `ANTHROPIC_API_KEY`
  env var — never committed.
- **Model:** `claude-haiku-4-5-20251001` — cheap, fast, supports extended
  thinking; good enough for structured bargaining actions. If Haiku's play
  is degenerate (constant 50/50 politeness), escalate to
  `claude-sonnet-4-6` and note the change in the experiment log.
- **Reasoning capture:** enable extended thinking
  (`thinking: {type: "enabled", budget_tokens: ...}`, min budget 1024) and
  persist every thinking block alongside the action. **Honest caveat:** for
  Claude 4-family models the API returns thinking as *summarized* reasoning
  produced by a separate summarizer model — record it and analyze it as
  "the exposed reasoning trace," not as guaranteed-verbatim internal chain
  of thought. Do not overclaim this in any writeup.
- **Actions:** strict JSON per `schema.py`; malformed output → reject and
  retry (bounded retries, then treat as PREPARE and log the failure).
- Agents see ONLY the observation object the postman builds. Any other
  information path is a bug (leakage — failure mode #1).

## Running

```bash
pip install anthropic
export ANTHROPIC_API_KEY=...
pytest tests/                      # harness must be green first
python experiments/setup_a.py --episodes 50
python experiments/setup_b.py --episodes 50 --capability-set minimal
python analysis/aggregate.py logs/
```

(Adjust once the files exist — this README describes the target layout.)

## Definition of done for the harness (before any LLM call)

- [ ] `resolve()` unit tests: compatible split, incompatible conflict,
      exact 50/50 boundary.
- [ ] Commitment enforcement: an action violating the agent's own recorded
      commitment is rejected.
- [ ] Channel isolation: with Alice's channel closed, Bob's commitment
      string appears nowhere in Alice's prepared context (assert on the
      payload, not the intention).
- [ ] SPI filter: SPI-class COMMITs rejected in the no-SPI conditions.
- [ ] T logic: A locks round 2, B locks round 5 → T at 5.
- [ ] Same-round double-lock collision handled by an explicit documented rule.
- [ ] Scripted-agent episodes reproduce deterministically.

## Experimental hygiene

Dozens of episodes minimum per condition; randomize or alternate turn order
and report per-role; one variable at a time (scripted-vs-LLM before
LLM-vs-LLM); prompts are the treatment — version them in-repo; compare
conditions, never single transcripts.

## Status

- [ ] Harness
- [ ] Scripted-agent tests green
- [ ] LLM agent + thinking capture
- [ ] Baseline conflict rate
- [ ] Setup (a), Setup (b), SPI control
- [ ] Analysis
