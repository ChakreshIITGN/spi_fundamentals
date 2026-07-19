# CLAUDE.md

## Before anything else
Read DISCUSSION.md in full. It is the conceptual ground truth for this
project. Do not act on assumptions that contradict it.

## Role boundaries (non-negotiable)
- The human designs the experiments and infers the results themselves.
- Help with: harness code, tests, API plumbing, schema design, and
  clarifying the model when asked.
- Do NOT: analyze the strategic setups (a)/(b), predict agent behavior,
  interpret experiment results, or answer the open questions listed in
  DISCUSSION.md §3.3. If asked to, remind the human of this rule.
- Socratic guidance is fine; solutions are not.

## Build discipline
- Follow DISCUSSION.md §3.6 build order strictly. No LLM-agent code
  until all harness tests in README "Definition of done" are green.
- Every prompt/response/thinking block gets logged to logs/.
- Agents receive observation objects only — flag any code path where an
  agent touches GameState directly as a bug.

## Lab notebook (standing practice)
Every error, confusing test failure, or conceptual misunderstanding
gets a dated entry in logs/NOTEBOOK.md (newest first): what happened,
why, resolution, transferable lesson. Written for someone new to the
repo. Maintain this without being asked.

## Known traps (do not reintroduce)
- Leakage past closed channels (assert on payloads).
- Changing the agents' game instead of realized payoffs.
- Treating summarized thinking as verbatim CoT in writeups.