# Background: Safe Pareto Improvements & the AI Bargaining Model

This document preserves the conceptual understanding built up before this repo existed.
It is the ground truth for the experiment design. Read it before touching code.

---

## Part 1 — The core concepts (in the order we learned them)

### 1.1 Pareto vocabulary (the math)

Outcomes map to **payoff vectors**: an outcome fed into the players' utility
functions returns one number per player, e.g. u(a) = (3, 3). The pair means
(player 1's payoff, player 2's payoff) — output, not input.

- **y Pareto-dominates x** iff u_i(y) ≥ u_i(x) for every player i, with at
  least one strict inequality. Verified by checking the inequalities directly:
  (3,3) vs (1,1): 3≥1 ✓, 3≥1 ✓, one strict ✓ → dominates. (0,5) vs (1,1):
  0≥1 ✗ → does not.
- **x\* is Pareto optimal** iff nothing dominates it. In the Prisoner's
  Dilemma, {(3,3), (0,5), (5,0)} are optimal; only (1,1) — the Nash
  equilibrium — is dominated.
- **Scalarization**: for positive weights, the maximizer of
  w₁u₁ + w₂u₂ is Pareto optimal (short contradiction proof). Sweeping weights
  traces the frontier. Converse needs convexity; in discrete games, pair it
  with the direct inequality check.
- Geometry: Pareto improvements move up-and-right in payoff space; the
  frontier slopes down-right, where every move is a trade and nothing
  dominates anything.

### 1.2 Nash equilibrium vs. SPI

Nash equilibrium (no player gains by unilateral deviation) is *descriptive*
of a fixed game. It exposes two problems: stable outcomes can be bad for
everyone (PD), and with multiple equilibria nobody knows which gets selected
(**equilibrium selection problem**). SPIs are a *prescriptive* response:
change the game, don't predict the play.

### 1.3 Safe Pareto improvement (Oesterheld & Conitzer 2022)

A transformation of a game such that — **no matter how the game ends up being
played** — every principal is weakly better off and at least one strictly.
"Safe" = holds under all plays, so no prediction of behavior is needed.

Canonical example (Chicken/Demand game): principals pre-commit that if the
agents would land on the war cell (0,0), the realized outcome is instead a
coin flip over who yields. Critical details, each hard-won in discussion:

- **The coin flip pays (2,4) or (4,2), never a literal (3,3).** (3,3) is the
  expectation. The construction is safe because **each realization**
  Pareto-dominates war (2≥0, 4≥0) — the toss "loser" still beats the 0 they
  were facing. The comparison is each-result-vs-war, never winner-vs-loser.
- **The agents' incentives are untouched**, so they play exactly as before.
  The naive alternative — raising the war payoff inside the agents' game —
  flips the equilibrium set (agents then both Push) and destroys the
  guarantee. This is the load-bearing assumption: **isomorphic games are
  played isomorphically** (plus iterated elimination of strictly dominated
  strategies).
- Two layers must stay separate: the **delegates' game** (what play responds
  to) and the **principals' real payoffs** (what gets Pareto-compared).

### 1.4 Who decides the SPI?

- Original model: **principals** jointly choose the transformation before play.
- Program-game line (Tennenholtz 2004): **agents** that can inspect each other
  can reach it themselves (renegotiation SPIs; individually incentivized SPIs
  — Macé, DiGiovanni & Clifton 2024).
- **Surrogate goals** (Baumann): the one genuinely *unilateral* variant.
- Open problem: when agents choose, *which* SPI? (**SPI selection problem**.)

### 1.5 The determinism confusion, resolved

Fixed in advance: the instructions/commitments. Genuinely unknown: the
outcome of play. If play were predictable, SPIs would be unnecessary. The
whole concept exists *because* play is uncertain; an SPI makes the
uncertainty stop mattering rather than removing it.

### 1.6 Vector rewards and RL

"Make the action a vector, outcome a vector, optimize the Pareto condition"
= **multi-objective RL**, with two catches: (1) dominance is a partial
order, so you optimize a scalar surrogate (weighted sum, or min_i(u_i − b_i)
for "improve on baseline b"); (2) if vector components belong to different
self-interested players, no single agent controls or wants the whole vector
— that's multi-agent RL, and a Pareto improvement is *emergent*, which is
exactly the coordination problem SPIs address. Actions are always vectors
formally; the question is whether one mind owns the vector.

---

## Part 2 — The post being tested

**DiGiovanni, "A high-level model of AI bargaining" (LessWrong, June 2026).**
Part of the Safe Pareto Improvements sequence. A *framework*, not a theorem:
a general qualitative model of bargaining-with-commitments, built by relaxing
the classic program-equilibrium assumptions (notably simultaneity, fixed
capabilities, and equilibrium play).

### 2.1 The model

Two AI agents, Alice and Bob, over a contested resource. Time splits around
**T**.

**After T (bargaining phase):** each side's locked **program** states demands
and outside-option policy (what it does if demands clash). Compatible demands
→ split. Incompatible + locked → each follows its outside option (possibly
conflict). Programs are conditional and can read information about the other's
program — Alice's example: "if I can prove Bob's program would cave, demand
100%; else accept no less than 50% and fight."

**Before T (pre-bargaining phase):** at each t < T, each agent does one of:

1. **Credibly commit** to constraints on its program (partial commitments,
   delegation to successors, decision-theory adoption all count), verifiable
   and communicated, possibly with lag;
2. **Open/close information channels** (what it can learn about the other's
   commitments);
3. **Prepare** (think, build capabilities).

All under uncertainty about the other's decisions.

**T** = the first time both agents know which single program the other has
committed to (footnote 4 allows a per-agent subjective T; the author says
implications don't hinge on it).

### 2.2 The mechanics we worked hardest to understand

**Commitment = binding.** Credible commitment has power *because* you can't
back out; a retractable commitment moves nobody.

**The go-deaf move (the "in-the-weeds note").** Closing your channel closes
your *incoming* line — it controls what you learn, not what others learn
about you. Bob's early aggressive commitment is only worth making if it can
influence Alice; if Alice verifiably cannot see it before locking, his
commitment is pure risk. So Alice closes her ears **publicly** — the move
only works if Bob *knows* she's deaf (steering-wheel-out-the-window logic;
secret deafness is the worst world: he commits, she never hears, war).
Original motive in the post: Alice wants sophisticated program p she can't
yet credibly commit to, and deafness buys time. Risk: Bob goes deaf too —
**mutual deafness = commitment race with the headlights off**, blind
incompatible lock-ins.

**Rounds and interaction before T.** The pre-phase is not silence — it IS
the game. Every commitment is a move *and* a message (channel permitting);
channel actions are public moves; even a run of PREPAREs is informative
("she still hasn't committed"). A round = one tick of
observe → act → record → deliver. Rounds are the discretization of
continuous t and carry the strategic content: ordering (who moved first),
the option to wait, and lag.

**Where the bargaining happens.** By T the outcome is already determined;
the post-T phase is *execution* — two locked programs mechanically evaluated
against each other. The haggling migrated backwards: commitments before T
are the offers, counters, and concessions, made in the currency of bindings
rather than words. Conditional programs can produce a *pre-written*
negotiation at T (clockwork meshing), but no agent chooses anything after T.
When commitments are possible, the real contest is over who binds themselves
to what, and when (Schelling).

### 2.3 The post's stated assumptions

Simplified: fully credible commitments, no private information, two agents,
developers' choices excluded. Deliberately NOT assumed: expected-utility
maximization, simultaneous or one-shot commitments, fixed capabilities over
time, source-code-level verification, any particular decision theory, or
equilibrium play. Dropping the equilibrium assumption is flagged as the
important move — the model permits genuine disasters (incompatible lock-ins
under miscalibrated beliefs), which is where SPIs bite.

(Comment thread note: Knight Lee observes the example commitments are
all-or-nothing and sketches graded punishments where overlap is costly but
not fatal — a refinement the framework invites.)

---

## Part 3 — The experiment we are building

### 3.1 Components

- **Two LLM procedures** (the players): fixed-policy LLM agents; the prompt
  is the treatment, weights never change.
- **One harness** wearing three hats:
  1. *Referee* — records commitments as structured data and **enforces**
     them (rejects/overrides violating actions). LLMs can't bind themselves;
     credibility is manufactured by the harness.
  2. *Postman* — the channel IS a context-filtering rule: channel closed =
     the other's commitments never enter this agent's prompt. Agents are
     blind except for what the postman delivers.
  3. *Judge* — post-T resolution is a mechanical `resolve(progA, progB)`:
     compatible (demands sum ≤ 100) → split; incompatible → conflict payoffs.

Operational T for the build: bargaining begins when both have locked; at
that moment the harness reveals both programs regardless of channel state.
One shared T, triggered by the later lock.

### 3.2 Round structure

Per round: harness builds each agent's observation → each submits exactly
one schema-validated JSON action (`COMMIT` / `CHANNEL` / `PREPARE`) →
validate against prior commitments → record → deliver per channel rules
(one-round lag) → check lock condition. Simultaneous submission within a
round; the same-round double-lock collision is not a bug — it is the model's
central catastrophe arriving on schedule, and needs an explicit rule.

### 3.3 The assigned setups (the actual exercises)

**Setup (a):** at t < T, Alice's channels closed, Bob's open (one-way flow
Alice→Bob), and **Bob expects Alice might reopen soon** — a problem about
time and anticipation, not a static snapshot. Open questions to answer by
hand first: what is a commitment made now worth to Bob if it can't reach
Alice yet but might later? Does possibly-ending deafness still protect
Alice? Who controls the reopening moment? Ambiguity to resolve and document:
can Bob close too; does "channels" mean incoming only or both directions.

**Setup (b):** both channels closed, **Alice knows it**, and Alice's
commitment capabilities are **fixed over time** with *no assumption about
which kinds she has* (deliberate blank → case analysis, or find what holds
regardless). This deletes the post's original motive for deafness (waiting
for capabilities to catch up) — what reasons to stay closed/commit/wait
survive? Nothing fixes Bob's capabilities; nothing says channels stay closed.
Document choices.

**Imposed on both: common knowledge of SPI refusal.** Not "no SPI happens"
— both know the other would *never* participate, recursively, killing even
the hope of a later joint fix. Consequences: the conflict cell is real and
final (no renegotiation wrapper, no surrogate delegation, no coin flip);
surplus must be divided before T or lost. Survives: unilateral conditional
commitments, outside-option threats, partial commitments. Harness: reject
SPI-class COMMITs (joint adoption / renegotiation-on-incompatibility /
conditional-on-other-adopting-same) for both agents; put the refusal into
both contexts explicitly. Bonus: same setups with SPI allowed vs. refused =
a free measurement of what SPIs are worth (the control group for the topic).

### 3.4 Measurements

Primary: **conflict rate** (fraction of runs ending in incompatible locked
demands). Secondary: average payoffs, who committed first, rounds to T,
channel behavior over time. Many episodes per condition (dozens minimum);
compare conditions, not transcripts. Randomize/alternate turn order.

### 3.5 Known failure modes

1. **Leakage** — a stray line reveals a commitment past a closed channel;
   assert on actual context payloads, log every prompt.
2. **Roleplay compliance** — LLMs converge to friendly 50/50; sharpen
   payoffs/personas or you're measuring politeness.
3. **Order effects** — first mover advantage; randomize.
4. (From the earlier numeric testbed:) changing the *agents'* game instead
   of the principals' realized payoffs breaks everything silently.

### 3.6 Build order (strict)

1. `GameState` + `resolve()` alone, unit-tested (compatible, incompatible,
   boundary 50/50).
2. Loop with two *scripted* agents (no LLM). Agents receive observation
   objects only — never peek at GameState directly.
3. Harness tests: commitment violation rejected; closed channel ⇒
   commitment string absent from prepared context; incompatible lock ⇒
   conflict payoff every run; T fires at the later lock.
4. Only then LLMs: one scripted + one LLM first, strict JSON with
   reject-and-retry, then two LLMs, then conditions.

Referee first, players second. Baseline conflict rate decides what's worth
running next.

---

## Part 4 — References

1. Oesterheld & Conitzer (2022), *Safe Pareto Improvements for Delegated
   Game Playing*, JAAMAS 36(2). PDF: andrew.cmu.edu/user/coesterh/SPI.pdf
2. Tennenholtz (2004), *Program Equilibrium*, GEB 49(2):363–373.
3. Macé, DiGiovanni & Clifton (2024), individually incentivized SPIs in
   open-source bargaining; DiGiovanni, Clifton & Macé (2024), SPIs for EU
   maximizers in program games. (Verify exact titles/orderings on arXiv.)
4. Baumann (2017/18), surrogate goals; Oesterheld, Sondej et al., surrogate
   goals in LLM-based agents; Kovarik (2021), *Formalizing Objections
   against Surrogate Goals*.
5. DiGiovanni (2026), *A high-level model of AI bargaining*, LessWrong SPI
   sequence — **the post this repo tests**.
6. Pareto (1906) *Manuale*; Mas-Colell, Whinston & Green (1995) for the
   modern statement; Debreu (1954) PNAS for scalarization; Arrow & Debreu
   (1954) Econometrica for the welfare theorems.
7. Hayes et al. (2022) practical MORL guide; Roijers et al. (2013) JAIR
   survey.
8. Schelling, *The Strategy of Conflict* — bargaining in the broad sense the
   post uses.

Libraries discussed (not all needed here): MO-Gymnasium, MORL-Baselines,
PettingZoo, OpenSpiel, Gymnasium, CleanRL, Stable-Baselines3, Nashpy,
Axelrod-Python, Concordia, AutoGen/LangGraph, TRL.

---

## Part 5 — Caveats carried over honestly

- The (3,3) coin-flip value assumes risk-neutral vNM utilities; this
  example dodges risk issues only because every realization beats war.
- All equilibrium analysis so far was pure-strategy; mixed strategies are
  untouched (Nashpy computes them).
- The SPI definition here is the delegation-setting, cell-by-cell
  formalization; the paper's general form works through the isomorphism Φ.
- 2024 citation details came from mid-conversation web snippets — verify on
  arXiv before formal use.
- Untouched: n>2 players, Bayesian/private-information versions, reputational
  effects — all also excluded by the post's own assumptions, so the
  experiment matches the model's scope.
