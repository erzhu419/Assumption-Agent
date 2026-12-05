**Verdict `needs_targeted_fix`.** All 20 U6 pytest tests passed, and all 14 G0 checks reproduced every pinned non-timing field. The re-audit still found **4 open P0 and 5 open P1 items**. In particular, the same assessment data can authorize two receipts if the caller changes the UID strings, and both engines can revoke a relation after its allowed epoch has expired.

The receipt SHA-256 matched `b849a6d430b1d9c079501a3d1ea5e6ec735e21d850eccd9e209c9ad7abd88b19`, and its recorded `git_head_sha` matched `92c259cad38344801170f5d1bc697ae02fc2eca3`. The receipts commit did not change executable code or tests. Git checks found **0 sealed U4/U5 changes** and a clean worktree. No files were edited and no restricted lineages were opened.

Repository-wide pytest was attempted, but stopped at collection with **54 errors**, including missing historical artifacts and imports outside the U6 patch. The full suite therefore did not establish repository-wide regression clearance.

### Closure table

`OPEN` means a reproducible case still violates the item’s contract, even where the original counterexample now passes.

| Item | Status | Verification evidence |
|---|---|---|
| P0-1 | PASS | Exact `Fraction` inequalities bracketed the directed roots and both `relke_factor_div(0.088)` endpoints. The downward float root for `3.` plus 39 nines was `nextafter(2.0, -inf)`. |
| P0-2 | PASS | Source review found explicit directed contexts and exact negation, absolute value, and integer shifts on the audited paths. The 40-digit negation and square passed at ambient precisions 6, 28, and 60. An independent rational Taylor enclosure lay inside the exact-binary `tanh(-0.074)` interval. |
| P0-3 | PASS | The original Type-9 swap selected the same 51-bit refit with bit-identical predictions. All 24 permutations passed on the Type-9 fixture and on the public Track-A smoke stream for both WithPrior architectures. |
| P0-4 | PASS | Types 8, 19, and 22 emitted both swap bits on tied pairs. Their orbit sizes were 2, 4, and 4, and none authorized closure even with a passing holdout score. |
| P0-5 | PASS | The original tied `27×4` fixture charged exactly **131** screen evaluations, matching an independent count of legal primitives. |
| P0-6 | OPEN | All three WithPrior arms touched sentinel values only inside consumption and entered E10 revocation with `attempt_m=1`. Exact duplicate UIDs raised `RuntimeError`, but relabeling the same assessment data bypassed the check. |
| P0-7 | OPEN | E01 matched the live digest and rejected route and `sublates` edits. Failed E05 cleared the receipt and E06 did not shift spuriously. Missing live dependencies and route-only changes still bypass parts of the binding contract. |
| P0-8 | OPEN | The original Type-15 binding stayed `UNASSESSED` and the registry lookup enforced `public_max_epoch=0`. Both engines still revoked a relation after the event advanced past that maximum. |
| P0-9 | PASS | Recursively inspected all five learner boundaries across public P1–P4 fixtures. No truth fields, false-certificate fields, or regime strings crossed the boundary. The P2 post-hoc ledger counted two false relations and two revocations. |
| P0-10 | PASS | The original uncertified abundant B1 retained its wire and epoch in matched Flat and both Tree arms. Explicitly offering B1 to the retro path also produced zero checks and zero updates. |
| P0-11 | OPEN | Track A returned `FAIL` for the four original malformed fixtures. Track B rejected `n=2` and a missing P3 contrast via `valid=False`, but provides no `verdict` field. Both evaluators still accept non-frozen sample sizes, and malformed numeric inputs can raise. |
| P1-1 | PASS | The round-tripped guarded constant returned `NaN` outside the guard and `2.0` inside. |
| P1-2 | PASS | Instrumentation matched all seven certified public P2 receipts to their event domain and support. Each used 4,096 draws, including superseded A1 attempts 1 and 2. |
| P1-3 | OPEN | Mutating event fields, generator parameter ranges, or unit-G0 seeds changed the hash. Mutating the runtime support box changed observations without changing the hash. |
| P1-4 | OPEN | G0 #1–6 now cover exact wire bytes, future-event mutation, charging, and duplicate issuance. G0 #1 still does not mutate the private prior or latent truth or compare full learner state. |
| P1-5 | OPEN | G0 #7 reached the intended raw duplicate-orbit and missing-fallback decoder errors. The independent sealed-path diff was clean. G0 #8 still misses canonical digest and suite-seed collisions. |
| P1-6 | OPEN | The Stage-2 minimum was `0.3170869123`, above `0.3128`. G0 #11 exercised genuine `success=False`, budget truncation, and `OPT_FAILED → UNASSESSED`. Its pinned negative is an iteration limit, not the required abnormal line-search exit. |
| P1-7 | OPEN | G0 #13 asserts the `120 × solves` cap, retro subcaps, and `C_low` retention. G0 #14 checks all 24 catalog permutations. G0 #13 still reports false-relation scope accounting without asserting it. |
| P2-1 | PASS | The Type-18 comment starts at `u = 2 × 0.8 × 1.8 = 2.88` and gives a valid bound on all three intervals. |

### Remaining findings and reproductions

Paths below are relative to `src/hegel_machine/u6/` unless prefixed with `scripts/`.

- **P0-6 — Receipt issuance is not bound to the consumed block.** `u6_prior_quarantine.py:323–361`. Consume nine zero-label rows once and certify constant `0.0` with their real UIDs. Reuse the same arrays with constant `0.001` and prefix each UID with `renamed-`. Both receipts certify at attempts 1 and 2. The API also certified never-ingested UIDs before any consumption or reservation.
- **P0-7 — Live dependency and epoch binding remain incomplete.** `u6_tree_engine.py:499–506,669–685` and `u6_adaptive_flat.py:428–436,586–602`. After public P2 E01, remove the routed concept from `nodes` or `concepts` and leave its route entry intact. `predict_domain` still authorizes certification. On consecutive zero-label abundant batches with distinct UIDs, the third certified batch changed both route and dependency ID while the epoch stayed at `1` in both architectures.
- **P0-8 — Revocation uses a relation selected before an epoch change.** `u6_tree_engine.py:499–545` and `u6_adaptive_flat.py:428–479`. Register Type 15 on `(0,1)` with `public_max_epoch=0`. Use six rows drawn on `[0.15,0.65]` with seed `30450101` and zero labels, then repeat those covariates to make a 27-row batch with labels `2.0`. With no support shift, the predictor change advances the epoch to `1`, but both engines record `REVOKED` for the expired relation.
- **P0-11 — Gate inputs can override the frozen sample sizes.** `u6_gate_evaluator.py:214–241,299–310,445–477`. Extend the passing G0 #12 vectors to `n=33` and supply `expected_n=33`. Track A returns `PASS`. Track B returns `valid=True` for `n=17` with `expected_n=17`. Track A also passed with 17 revocations out of 16, and Track B raised `ValueError` on a required vector of `"bad"` values.
- **P1-3 — The manifest omits executable inputs.** `u6_manifest.py:964–974,987–999` and `u6_benchmark_worlds.py:57–62`. Narrow the numeric Track-A `high_box` fields in memory while leaving `high_box_str` intact. Public P1 E04 rows change under the same manifest hash. Changing `U6_GUARD_STEP` also leaves the hash unchanged.
- **P1-4 — G0 #1 checks probe-label isolation, not private-truth invariance.** `scripts/run_u6_g0_receipts.py:139–167`. The second world shares `domains` and `prior_package` with the first. Only probe labels change, and the assertions compare selected telemetry rather than full state.
- **P1-5 — G0 #8 does not test the canonical isolation it claims.** `scripts/run_u6_g0_receipts.py:688–700`. In memory, give the U5 suite dictionary the public U6 smoke seed and make U5’s canonical `manifest_sha256()` return U6’s hash. G0 #8 still passes because it reads integer sequences and hashes U5 source bytes instead. It does not compare a U4 digest.
- **P1-6 — G0 #11 omits the frozen abnormal line-search control.** `scripts/run_u6_g0_receipts.py:983–1005`. The actual pinned SciPy result was `success=False` with `TOTAL NO. OF ITERATIONS REACHED LIMIT`. An independent in-memory run with `maxls=1` returned genuine `ABNORMAL` and still mapped to `OPT_TRUNCATED → UNASSESSED`. That control is not in the pinned check.
- **P1-7 — G0 #13 does not assert its registered-scope accounting.** `scripts/run_u6_g0_receipts.py:1151–1182`. Zeroing the returned false-relation and destruction ledger counts in memory still yields `passed=True`. Independently, the original `C_low` node and receipt survived E06 and remained addressable in `I_active`.

```yaml
tier1_codex_audit: U6_PHASE1_BUILD_AND_G0_REAUDIT
reviewed_code_commit: 92c259cad38344801170f5d1bc697ae02fc2eca3
reviewed_receipts_commit: 75ca002a1e06aabd0ad6b8cc78327a6847fcc5a5
p0_count: 4
p1_count: 5
p2_count: 0
new_direction_proposed: no
disagreement_status: aligned
goal_achieved: no
verdict: needs_targeted_fix
```