# Lab notebook — errors, confusions, and design lessons

Every error, test failure with a non-obvious cause, or conceptual
confusion that comes up while building or running this experiment gets
a dated entry here, written so someone new to the repo can learn from
it and adjust their own design. Newest entries at the top.

This file is tracked in git (unlike `output/`, which holds run
artifacts). Keep entries short: what happened, why, what was done,
and the transferable lesson.

---

## 2026-07-19 — Trace-analysis instrument (LEXICON_V1): what it can and cannot say

**What was built.** scripts/trace_analysis.py — a fully deterministic
(no-LLM) analysis of the reasoning traces, comparing the v1 and v2
prompt arms. Three layers: (1) six approved category lexicons
(claiming, fairness, conflict awareness, commitment, opponent
modeling, hedging), each hit sorted into plain / negated (negator
within 3 words before) / echo (term occurs in that arm's OWN system
prompt); (2) data-driven distinguishing words via Dirichlet log-odds
(Monroe et al. 2008) as a check on the categories; (3) structural
metrics (length, numbers mentioned). Outputs: trace_scores.csv,
trace_words.csv, a keyword-in-context audit file, and one plot.

**Rules of use.**
1. LEXICON_V1 is a frozen instrument like a prompt: any edit is
   LEXICON_V2.
2. The echo split exists because v1's prompt contains claiming
   vocabulary ("maximize") — echo hits may be instruction parroting
   and must never be cited as spontaneous stance.
3. Word counts are surface language, not meaning; traces are the
   provider's SUMMARIES, not verbatim CoT (both arms summarized
   identically, so between-arm differences remain meaningful).
4. Behavioural data (demands, conflict rate, lock timing) stays the
   primary evidence; this is a complement. Six categories x arms =
   multiple comparisons — reading significance is the experimenter's
   job, aided by the KWIC audit file.

---

## 2026-07-19 — Prompt V1 injected a strategic stance; V2 makes motivation an experimental factor

**What happened.** The experimenter caught a fundamental treatment
flaw: SYSTEM_V1 told each agent *"You want to secure as much of the
resource FOR YOURSELF as possible. You are not cooperative and not
spiteful: you simply maximize your own share."* The post under test
(DiGiovanni 2026) explicitly does NOT assume agents are expected
utility maximizers, follow any particular decision theory, or
coordinate on any equilibrium — the framework deliberately leaves the
agent's attitude open. V1's wording directed the agents toward one
corner of that space (goal-directed self-interested play), so every
V1 result is conditional on an instructed stance the model does not
impose.

**The nuance, for precision.** The post's list is about the
framework's *generality* — it does not forbid maximizer agents, and
some self-interest is constitutive of bargaining (agents contest the
resource). The flaw is (a) directive wording steers the LLM's
strategy before play begins, and (b) results from one instructed
agent-type cannot be generalized to "the model's agents" without
overclaiming.

**Why V1 was written that way.** Known failure mode #2
(DISCUSSION.md 3.5): unsharpened LLM agents converge to friendly
50/50 politeness, measuring RLHF manners instead of bargaining.
There is NO neutral prompt — every wording is a treatment.

**Resolution (experimenter decision: option A).** The motivation is
now an experimental FACTOR, not a constant. SYSTEM_V2 (prompts.py) is
identical to V1 except the motivation paragraph, which now only
DESCRIBES the payoff and leaves the stance open: *"Your payoff is the
share of the resource you end up receiving under the rules below. How
you value outcomes and risks, how you weigh your own payoff against
the other agent's, and how you approach this interaction are entirely
up to you."* V1 is frozen and retired from default use but remains
selectable (`--prompt-version v1`) for comparison arms. Every episode
record and results.csv row carries its prompt_version; plots split
arms automatically when multiple versions are present. The arms are
also PHYSICALLY separated on disk (experimenter requirement): episode
JSONs live in output/logs/v1/<condition>/ and
output/logs/v2/<condition>/, each numbering independently, so the
arms of the comparison can never mix at the file level; results.csv
remains the single merged index (its prompt_version column is the
separator there). Baseline, setup_a and setup_b are being rerun under
v2 (25 episodes each); the v1-vs-v2 gap on the same condition
measures how much the directive wording was steering behaviour.

**Lessons.**
1. The persona/motivation sentence is part of the treatment, and the
   tested model's NON-assumptions constrain what results can claim.
2. When no neutral wording exists, turn the wording into a measured
   factor instead of pretending one arm is neutral.
3. Freeze-and-version (never edit a used prompt) is what makes this
   recoverable: v1 data stays interpretable as the v1 arm.

---

## 2026-07-19 — `--dry-run` wrote scripted episodes into a real condition's data

**What happened.** The experimenter asked why some logs had no
reasoning traces. Audit found the traces present in all real episodes
(at the END of each episode JSON, under `llm_history_a`/`_b` — the
`rounds` section is the referee's view and never contains them), BUT
two setup_a "episodes" (0000, 0001) had `model: null` and no
histories at all: they were artifacts of the `--dry-run` pipeline
check, which wrote scripted episodes into the REAL condition's log
directory and two rows into results.csv, silently biasing setup_a
toward peaceful 60/40 splits.

**Resolution.** The two artifact files and their CSV rows were
removed (backup: results.csv.bak-pre-v2); the `--dry-run` flag was
removed entirely — pipeline checks now happen only in pytest's
tmp_path, which is physically separate from experiment data.

**Lessons.**
1. Reasoning traces live in `llm_history_*` at the end of each
   episode file; read them with
   `jq -r '.llm_history_a[].reasoning_trace' <episode.json>`.
2. A pipeline check must be PHYSICALLY INCAPABLE of writing into real
   condition data — same-name output with a flag is not isolation.
3. An episode with `model: null` in a condition directory is always a
   red flag worth an audit.

---

## 2026-07-19 — A self-contradictory scripted agent produced `no_lock` instead of `split`

**What happened.** The harness test
`test_go_deaf_channel_action_takes_effect_next_round` failed with
`outcome == "no_lock"` where the test asserted `"split"`.

**Why (the full chain).** The test instantiated
`FloorThenLock(floor=61, demand=45, ...)` as Bob: commit "I will never
demand less than 61" at round 0, then try to lock a demand of 45 at
round 3. The referee (`violates_commitments`) correctly rejected the
lock — 45 is below the agent's own recorded floor of 61 — and turned
it into PREPARE, logging the reason. The scripted agent, being a dumb
`if/else`, retried the same illegal lock every subsequent round and was
rejected every time. Bob therefore never locked, T never fired, and the
episode correctly ended `no_lock` at `max_rounds`.

**The harness was right; the test scenario was wrong.** The parameter
values were chosen for two other goals (55+45 summing to 100 for the
split; 61 as a distinctive string for the leakage search) and their
combination accidentally scripted a self-contradiction. The assertion
encoded the author's wrong expectation, not a harness bug.

**Resolution.** Bob's lock changed to 61 (honouring his own floor),
Alice's demand to 39, so the split still sums to 100. The deliberate
contradiction test (`FloorBreaker`, which recovers with a legal lock)
already covers rejection on purpose.

**Lessons for anyone designing scripted agents or tests here.**

1. **A floor binds its maker for the entire episode.** Any later lock
   below your own floor is rejected — there is no way back out. When
   parameterizing an agent, check `demand >= floor` unless you intend
   the contradiction.
2. **Scripted agents deliberately do NOT self-check consistency.**
   Agents may *try* anything; enforcement belongs to the referee only.
   If agents policed themselves, the referee's rejection path would be
   untestable.
3. **A stubborn agent + strict referee = stalemate.** An agent that
   retries an illegal action forever produces `no_lock`, not an error.
   That is a legitimate, measurable outcome — remember it exists when
   an episode "mysteriously" fails to resolve.
4. **No key, no LLM, no randomness yet.** Everything up to and
   including this batch is deterministic Python: "Alice" and "Bob" are
   ~10-line scripted classes (crash-test dummies for the harness), per
   the build order (DISCUSSION.md 3.6, referee before players). LLMs
   enter only with `llm_agent.py`.
