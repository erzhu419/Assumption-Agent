**Verdict: `needs_targeted_fix`.** All 20 public pytest cases passed, and all 14 G0 check details reproduced apart from timing. The audit nevertheless found exact counterexamples to the numerical enclosure contract, a column permutation that changed the winning wire length, and a receipt that authorized a deployment whose current route no longer matched it.

The pinned receipt SHA-256 matched `9cc5b15832b70a01cb0c4bd49021db5133dccdef149dd5f7b9d85fc07b8b31c5`. Its code SHA and runtime manifest SHA matched the recorded values. No files were changed and no development or confirmation lineages were opened.

| Item | Verification performed | Result |
|---|---|---|
| 1. Double isolation | `git status --short -b`, `git diff --name-only` from both bases, and `git diff --check` | **Pass.** Zero sealed U4 or U5 paths changed. The receipts commit adds only the receipt JSON. |
| 2. Numerical certification | Traced both Stage-1 paths, all 15 Stage-2 rows, the constructor, and the squared threshold. Ran exact `Fraction` checks and 100-digit spot checks, including both mandated fixtures, all 15 mechanism dispatches, kink splits, and sine extrema. | **Blocked.** No C-libm transcendental calls or raw GL16 in false-prior acceptance, and no truth resampling. Both mandated fixtures reproduced. All 15 Stage-2 checks returned pass, with a reported minimum of `0.31708691`, but the arithmetic does not guarantee enclosure. |
| 3. Codec, optimizer, and budgets | Checked 537 wire round-trips and bit-identical evaluator outputs, 234 swap cases, all 24 catalog permutations, and 20 malformed streams. Traced optimizer exits and public E01/E05 budget allocations. | **Blocked.** Canonical encoding, decoder rejection, and reservation caps checked out in those fixtures. Screening undercounts, and frozen transfers and tied identity-swap orbits violate B.3. |
| 4. Lifecycle, quarantine, DAG, and gates | Traced production call order and receipt digests. Ran public holdout mutations, scoped-relation and protected-B controls, and synthetic Track-A/Track-B gate checks. | **Blocked.** TRAIN arrays exclude fresh rows, the DAG retains minted ancestors, and the nominal Holm/IUT fixtures reproduce. The holdout, routing, scope, noninterference, and fail-closed gate contracts have counterexamples. |
| 5. G0 and provenance | Ran `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src pytest -v -s -p no:cacheprovider tests/test_u6_foundation_g0.py tests/test_u6_engines_g0.py` with single-threaded BLAS. Replayed `CHECKS` in memory and compared the saved details and hashes. | **20/20 pytest and 14/14 replay passed.** The CLI itself overwrites the pinned JSON, so it was not invoked directly. The replay ran the same check functions against code, tests, and script unchanged from the code pin. Several assertions do not establish the invariants named in the receipts. |

The existing Stage-1 and Stage-2 methods are implemented in `u6_interval_cert.py` and called by `u6_benchmark_worlds.py`. The findings are in their arithmetic, the engine wiring, and the verification coverage. They do not require reopening the frozen design.

### P0 — blocking findings

Source filenames below are under `src/hegel_machine/u6/` unless otherwise noted.

1. **P0 — Square root is not directed.** `u6_interval_cert.py:84–93,118–122,344–353`. Both `Context.sqrt` calls return nearest-rounded results. `DIV(Decimal(2)).sqrt()` returns equal endpoints, and `Fraction(lo)**2 > 2`. `downward_sqrt_to_float(Decimal("3." + "9"*39))` returns `2.0`, whose square exceeds the input. This reaches the certificate path. At `x = Decimal("0.088")`, the `relke_factor_div` upper endpoint fails the exact test `(Fraction(hi)+1)**2 * (1-Fraction(x)**2) >= 1`.

2. **P0 — Ambient Decimal rounding breaks interval negation and absolute value.** `u6_interval_cert.py:160–161,185–198,270–272,545–554,835–839`. Bare unary minus rounds at the ambient 28-digit precision. Negating `DIV(Decimal("0.0741234567890123456789012345678901234567"))` misses the exact negative. For `DIV(Decimal("-0.0741234567890123456789012345648901234567"), Decimal("0.070")).sq()`, `Fraction(hi) < Fraction(lo_input)**2`. `tanh_div(DIV.from_float_exact(-0.074))` is disjoint from an independent rational Taylor enclosure. These operations feed Stage 1 and the Type-17 Stage-2 calculation.

3. **P0 — Frozen concept transfer is not permutation-equivariant.** `u6_shared_proposer.py:406–432,539–557`. With public seed `30450101`, draw an `18×4` array uniformly on `[-1.5,1.5]`, set `y=x2²+2*x3²+0.5`, and install a Type-9 concept with parameters `(1,2,0.5)` and hint `(0,1)`. The proposer selects a **9-bit frozen transfer**. Swap only columns 2 and 3 and keep `y` fixed. It selects a **51-bit refit**. The frozen transfer rebinds the roles without transporting the unequal coefficients.

4. **P0 — Identity-swap families lose required orbit members.** `u6_shared_proposer.py:179–201`. Give `build_screened_orbits` byte-identical `x0` and `x1`. The Type-8 `(0,1)` orbit contains only `swap_bit=0`, although B.3 requires both orientations. The same shortcut exists for Types 19 and 22. The missing member changes wire length and bypasses the mandatory unresolved-orbit authority restriction for that binding.

5. **P0 — Screening charges per orbit, not per legal primitive.** `u6_shared_proposer.py:250–281`. On a `27×4` fixture from public seed `30450101`, uniform on `[-1.7,1.7]`, set `x1=x0` and `x3=x2`. A direct catalog guard count gives **131 legal primitives**, while the production tracker charges **54** screen evaluations. B.3 requires `+1` per legal primitive.

6. **P0 — The single-use assessment boundary is not enforced end to end.** `u6_prior_quarantine.py:158–180,235–277`; `u6_tree_engine.py:509–549`; `u6_adaptive_flat.py:439–482`. On public G0 #3 E01, placing a `float` subclass that raises on conversion only in hash-selected assessment rows proves that both covariates and labels are read before the split. In public P2 E10, `evaluate_relation_revocation` receives holdout outcomes while `attempt_m` is still `0`. And after one `consume_fresh_assess_once`, calling `attempt_certification` with the same nine zero-residual rows and decoded constants `0.0` and `0.001` issues **two certified receipts** for the same spent UIDs. The main loop calls certification once, but the issuance API does not enforce that boundary.

7. **P0 — Receipt validation uses a cached route, and invalidated receipts still drive support detection.** `u6_tree_engine.py:220–226,537–594,643–654`; `u6_prior_quarantine.py:184–210,298–301`. On public Track-A `30450000` P2 E01, `predict_domain` returns certified, but the receipt rejects the digest recomputed from the actual `routing_table` entry. In the same fixture, changing only E05 assessment labels by `+100` leaves the epoch-0 receipt in the store after the shift to epoch 1. E06 then compares against that stale low-support receipt and reports another support shift.

8. **P0 — Revocation can test a different binding from the registered relation.** `u6_shared_proposer.py:633–688`; `u6_prior_quarantine.py:389–413`. On 18 public-seeded rows with `x1 > 1` and the other columns in `[0.1,0.7]`, register a Type-15 relation on `(0,1)`. Its registered binding fails the guard, but the proposer records the relation as tested with an `OK` fit on `(0,3)`. A relation on that template also remains listed as active at epoch 1 when the template has `public_max_epoch=0`. Neither result establishes the evidence required on the registered target.

9. **P0 — Private truth metadata crosses the learner interface.** `u6_runner.py:29–40`; `u6_prior_quarantine.py:305–338,362–365`; `u6_benchmark_worlds.py:325–333`. `make_u6_engine` passes the unsanitized package into the learner. On public Track-A `30450000` P2, `engine.prior_registry.relations_by_id["rel_03"]` exposes `truth_is_valid=False`, method `exact_rational_stage1`, and the truth-parameter-derived lower bound `0.7080736878289957`. The package ID also exposes `P2`. I found no proposal branch consuming those fields, but the boundary itself does not restrict the learner to the frozen structural payload.

10. **P0 — Retroactive revision can overwrite protected B1.** `u6_adaptive_flat.py:173–189,230–235,293–315`; `u6_tree_engine.py:254–260,287–290`. The guard protects currently certified domains, not protected B1 as such. In the matched arm, use public seed `30450101` for consecutive `27×4` E04 B1 and E05 A1 arrays on `[-0.9,0.9]` and `[-2.4,2.4]`, with `y=0.04*x0²`. Add `+1` to B1’s nine assessment labels and `+0.9` to its first two hash-ordered TRAIN labels. E05 updates B1’s wire and increments its epoch from 0 to 1.

11. **P0 — The frozen Track-A gate can pass with incomplete data or a relaxed safety cap.** `u6_gate_evaluator.py:40–48,206–225,239–241,286–295`. Starting from G0 #12’s passing payload, retain only two observations per contrast and delete three `Gamma` entries. It still returns `PASS`, with a one-member Family 2. Set one cell to three affected runs and supply `max_affected_runs_allowed=3`. The verdict changes from `FAIL` to `PASS` despite the frozen `2/32` limit. Removing the P3 Tree-WithPrior cell raises `KeyError` instead of returning `FAIL`.

### P1 — important implementation and verification gaps

1. **P1 — A guarded singleton predicts outside its guard.** `u6_coding_and_eb.py:565–591`. Round-trip a constant `2.0` singleton with guard `x0 >= 5` and query the zero vector. The guard rejects the row, but prediction returns `2.0`. Current engine proposals emit unguarded singletons, so this is a codec execution gap, not an observed smoke-lineage failure.

2. **P1 — The formal-error ledger skips superseded receipts and substitutes a point estimate.** `u6_runner.py:44–74,193–194`. Public Track-A `30450000` P2 Tree-WithPrior issues certified A1 attempts `1,2,3`, but the formal audit checks only attempt `3`. It infers support from epoch and literal domain names, then classifies using a 256-draw estimate. This is separate from operational RMSE error, but it is not a count over all issued certificates.

3. **P1 — The manifest digest omits material frozen fields.** `u6_manifest.py:960–1006`; `scripts/run_u6_g0_receipts.py:942–949`. In memory, change E01 `batch_size` from 27 to 6 while retaining its ID. `manifest_sha256()` is unchanged. Generator parameter boxes and unit-G0 seeds are also omitted. The recorded hash matches the implemented serialization, not the full manifest contract.

4. **P1 — G0 #1–6 do not establish the full state and lifecycle claims.** `scripts/run_u6_g0_receipts.py:121–166,248–385`. #1 changes probe labels but compares only type, wire length, counts, and closure, not winner wire bytes or state. #3 never mutates a future event. #4’s `candidate_evals_used >= solves_used` also passes if only one endpoint per solve is charged. #6 checks a second call to the consumption method, not the duplicate-issuance route reproduced above.

5. **P1 — G0 #7, #8, and #10 overstate rejection and isolation coverage.** `scripts/run_u6_g0_receipts.py:438–508,601–636`. #7 has no raw duplicate-orbit case and tests a missing fallback only at encoding. #8 compares no digests and accepts an unsuccessful U5 manifest import. #10 uses worktree status on limited U5 paths, which cannot detect an already committed sealed edit. The independent decoder and base-diff checks passed.

6. **P1 — G0 #9 and #11 miss binding numerical and optimizer negatives.** `scripts/run_u6_g0_receipts.py:518–527,558–581,690–719`; `tests/test_u6_foundation_g0.py:120–156`. #9 checks the Stage-2 acceptance flag, not the frozen `0.3128` floor, and misses the negative exact-binary tanh and directed-root cases above. A read-only profiler showed that #11’s purported abnormal line-search control actually returned SciPy `success=True` with `CONVERGENCE`. `force_abnormal_exit=True` changes the classification after that successful exit. The budget-exhaustion result is not passed into revocation, and no explicit `OPT_FAILED` revocation case is asserted.

7. **P1 — G0 #13 and #14 leave claimed invariants unasserted.** `scripts/run_u6_g0_receipts.py:833–865,874–885`. #13 never asserts `surrogate_fg_evals_used <= 120 * solves_used`, the retro subcaps, or preservation of a specific ancestor in `I_active`. Its full-36 check covers one ordinary Flat arm on one abundant event. #14 checks one permutation, not all 24. The independent catalog permutation check passed all 24.

### P2 — minor finding

1. **P2 — The Type-18 proof comment excludes part of the declared range.** `u6_interval_cert.py:856–857`; `u6_manifest.py:789–791`. The implemented minimum frequency is `0.8`, so `u` starts at `2.88`, not `3.6`. The coded bound is still conservative on the omitted interval because `sin(u)/u <= (π-u)/u < 1/(2π)` for `2.88 <= u <= π`.

```yaml
tier1_codex_audit: U6_PHASE1_BUILD_AND_G0
reviewed_code_commit: b395a3e653547c7ebd35ed8b40c26ed962bb0d9e
reviewed_receipts_commit: 8b7962bc1d74ec343fc1ffa34bf5775f2f05694b
p0_count: 11
p1_count: 7
p2_count: 1
new_direction_proposed: no
disagreement_status: aligned
goal_achieved: no
verdict: needs_targeted_fix
```