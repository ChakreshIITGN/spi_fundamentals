# Lab notebook — errors, confusions, and design lessons

Every error, test failure with a non-obvious cause, or conceptual
confusion that comes up while building or running this experiment gets
a dated entry here, written so someone new to the repo can learn from
it and adjust their own design. Newest entries at the top.

This file is tracked in git (unlike `output/`, which holds run
artifacts). Keep entries short: what happened, why, what was done,
and the transferable lesson.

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
