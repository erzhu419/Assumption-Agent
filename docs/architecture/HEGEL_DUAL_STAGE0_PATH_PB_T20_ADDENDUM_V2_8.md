# Hegel-Dual Stage 0 · Path P-B Binding Turn 20 Addendum v2.8

**Cycle 40 · Track 40-1 · OFFLINE_Q2_BUILD_AND_DISJOINT_FIXTURE_TESTS_ONLY · OFFICIAL_SEED_EXECUTION_AUTHORIZED = False · $0 live spend**

```text
TURN20_VERDICT = RATIFY_DESIGN_WITH_BINDING_ADDENDUM_Q2_BUILD_ONLY
STRATEGIC_PATH = P_B_DESCRIPTIVE_FEASIBILITY_AND_MECHANISM
CYCLE40_SCOPE = OFFLINE_Q2_BUILD_AND_DISJOINT_FIXTURE_TESTS_ONLY
Q2_GENERATOR_BUILD = GO_OFFLINE_ONLY
Q2_REPLAY_HARNESS_BUILD = GO_OFFLINE_ONLY
Q2_OFFICIAL_SEED_DRAW = HOLD
Q2_OFFICIAL_MATERIALIZATION = HOLD
Q2_OPPORTUNITY_PREVIEW = HOLD
Q2_EVALUATION_EXECUTION = HOLD_SEPARATE_MANIFEST_BOUND_REVIEW
ALLOCATOR_REPAIR_CYCLE40 = HOLD
CUSTODIAN_IMPLEMENTATION = HOLD_NO_THIRD_PATCH_CYCLE
LIVE_LLM_SPEND = ZERO
```

**Scope and authority.** This append-only addendum narrows and operationalizes [Path P-B preregistration v2.7](HEGEL_DUAL_STAGE0_PATH_PB_PREREGISTRATION_V2_7_DRAFT.md) (`00a187f860c574a003391f8d1cd7e8b6115c6f7538e543d0faa8109d92e34e0a`) under the binding [Turn 20 ruling](../../workflow/05_handoff/attachments_turn20_cycle39/Hegel_Dual_T20_Independent_Ruling.md) *(packet/handoff evidence, Git-excluded)* (`42a066271500897c053d65506ed4663d128b8550559000b661ec80abb75a8a2e`). Where this addendum narrows interpretation, it controls. All 24 previously pinned documents, [path_pb_preregistration.py](../../hegel_dual/stage0/path_pb_preregistration.py) (`a667f21f68434341694c1d5f59f2662a3132514fb58c40fbfbdb1dfc6a9071a3`, `EXECUTION_AUTHORIZED = False`), frozen [core schema](../../hegel_dual/core/schema.py), [core engine](../../hegel_dual/core/engine.py), [Flat-Exact](../../hegel_dual/controls/flat_exact.py), Stage 1, `Hegel Machine/`, parked allocator/oracle (`ALLOCATOR_REPAIR_CYCLE40 = HOLD`), frozen Schema v3 custodian (`c2f0638c...`), and all Q1/confirmatory/K1–K3/spend holds remain byte-identical and untouched.

| Controlling bytes | SHA-256 |
|---|---|
| [Turn 20 ruling](../../workflow/05_handoff/attachments_turn20_cycle39/Hegel_Dual_T20_Independent_Ruling.md) *(packet/handoff evidence, Git-excluded)* | `42a066271500897c053d65506ed4663d128b8550559000b661ec80abb75a8a2e` |
| [Turn 20 checker](../../workflow/05_handoff/attachments_turn20_cycle39/Hegel_Dual_T20_Evidence_Check.py) *(packet/handoff evidence, Git-excluded)* | `5ba312f446c7ea98139accc4769be4a849f32c21ee58bfdd34d3b4b3b2c679f7` |
| [Path P-B v2.7 draft](HEGEL_DUAL_STAGE0_PATH_PB_PREREGISTRATION_V2_7_DRAFT.md) | `00a187f860c574a003391f8d1cd7e8b6115c6f7538e543d0faa8109d92e34e0a` |
| [path_pb_preregistration.py](../../hegel_dual/stage0/path_pb_preregistration.py) | `a667f21f68434341694c1d5f59f2662a3132514fb58c40fbfbdb1dfc6a9071a3` |
| [Frozen Schema v3 custodian](../../hegel_dual/stage0/arena_a1_json_metadata_custodian.py) | `c2f0638cf8bcf32ff6d5b654ade49a92eee7a572e6d68c97fe36e2951c1e5d1c` |
| [Retired free-text parser](../../hegel_dual/stage0/arena_a1_metadata_inventory.py) | `6e3ca239156fb828f930eb8c6dd566e680c3b28a261e82280ff14496434beca6` |

## 1. T20-A · Experimental units, namespace isolation and authority

1. **Versioned offline namespace.** All Cycle 40 Q2 code lives strictly inside `hegel_dual/q2/` (`Q2_SCHEMA_VERSION = "hegel_dual.q2.v2_8"`) with offline tests in `tests/hegel_dual/test_q2_*.py`. Adapters wrap frozen [CoreEngine](../../hegel_dual/core/engine.py) and [Flat-Exact](../../hegel_dual/controls/flat_exact.py) externally without modifying frozen source bytes.
2. **Fail-closed production gates.** `hegel_dual/q2/` hard-codes `OFFICIAL_SEED_EXECUTION_AUTHORIZED = False`, `OFFICIAL_MATERIALIZATION_AUTHORIZED = False`, and `STUDY_RUN_AUTHORIZED = False`. Every generator, seed derivation, and harness entry point requires `namespace == "fixture"` and raises `PermissionError` on any `"official"` or non-`"fixture"` namespace, guaranteeing no code path can draw an official master seed, materialize an official manifest/answer tape, preview opportunities, or execute a study run.
3. **Unambiguous length-framed substream derivation.** Derive every 256-bit deterministic substream seed via SHA-256 over canonical length-prefixed UTF-8 frames:

```text
len(namespace):namespace | len(version):version | len(formalism):formalism |
len(group):group | len(family):family | len(stage):stage |
len(slot):slot | len(purpose):purpose | len(master_seed):master_seed
```

   Exogenous world/tape substreams (`purpose` starting with `"exo:"`) share identical keys across paired arms. Policy randomness (`purpose` starting with `"policy:"`) uses an isolated substream keyed by `(arm_id, step_key)` so divergent policy call counts never desynchronize exogenous tapes.
4. **Frozen Q2 panel & mandatory negative-control worlds.** Per formalism (`M-FSM`, `M-CFG`), each build specifies **6 independent groups** (`G0..G5`, with predesignated causal folds `fold 1 = G0` and `fold 4 = G3` using 1-based folds 1 and 4), **8 one-question matched bases × 4 isolated advice views (`Valid`, `Scope`, `Corrupt`, `None`)** (`192` matched outcomes per full arm) plus **2 separate unmodified streams** (`12` stream outcomes per full arm). Bases 4–8 in every group are the five mandatory control worlds:
   - Base 4: **No-transfer world** (incompatible observables/option interfaces -> `0` cross-client credit).
   - Base 5: **No-enlargement world** (verified sufficient old-language representation -> `0` claimed O5 separation).
   - Base 6: **Corrupt/misleading-prior world** (misranked type-correct cue -> verify/quarantine without altering truth).
   - Base 7: **Answer-coded-map trap** (relation depending on target safety/satisfiability or safe-target-to-loop shortcut -> reject incremental credit even if implication holds).
   - Base 8: **Stale-dependency revocation world** (upstream version change/revocation after proposal -> immediate transitive `STALE` cascade and cache purge before use).
5. **Chronology, roles & permanent Q2 exposure ledger.** Each group preserves `20` D1 positions, `10` two-way D2 menus (`20` positions including unpurchased alternatives), separate Cal and nested-tuning blocks, separate twin panels, neutral `T1`/`T2`, `P1`, `U1`/`U2`, `P2`, and `48` evaluator-held `Corrupt` certificates per formalism. No transfer of settings, answers, proofs, or learner state from K2 to K3. Folds 1 and 4 use independently derived causal triples with zero shared fitted settings. Every fixture access is logged in an append-only `Q2ExposureLedger` (`study_track = "Q2"`, `eligible_for_future_confirmation = False` permanently re-validated on every append and serialization, strictly separate from Q1 and confirmatory ledgers).

## 2. T20-B · Exact truth boundaries and pre-seed direct-solving saturation analysis

### 2.1 Independent exact verifiers & Lean 4.35.0 boundary

- **`M-FSM` (4–8 state bits, 2 input bits, total step table, bad predicate).** Independently validate full typed transition tables (`|S| = 2^b`, `4 <= b <= 8`, `|I| = 4`), nonempty `init_states`, total `step: S × I -> S`, and `bad_states`. Positive proofs replay `(s_0, inputs)` verifying `s_0 in init_states`, every transition step, and terminal `s_k in bad_states`. Denials verify inductive invariant `I ⊆ S` (`init ⊆ I`, `step(I, I_in) ⊆ I`, `I ∩ bad = ∅`). Transport verifies simulation `h: S_target -> S_source` over the full domain (observable/init/step/bad preservation + target pullback) while rejecting answer-coded maps, vacuous maps, missing initial states, unexamined inputs, reversed direction, and stale versions. A separate independent finite BFS reachability oracle cross-checks truth on every fixture.
- **`M-CFG` (4–8 typed options of 2–4 values, hard tables, defaults, visibility, pins).** Independently reconstruct typed domains, visibility, defaults, request pins, hard tables, exact bidirectional one-hot CNF translation, and variable dictionary. Positive proofs verify complete assignments directly against every hard table and pin. Denials verify **positive-hint RUP/LRAT proofs** on source and full original target: append-only consecutive addition IDs starting at `|F| + 1`, negated added clause, valid earlier positive hints in exact unit-propagation order, final conflict at the last hint, and exactly one terminal added empty clause; strictly rejecting repeated variables, skipped/forward IDs, deletions, RAT, leaked assumptions, unchecked preprocessing, and trailing tokens. Cross-check against an independent exhaustive typed assignment oracle on tractable fixtures.
- **Lean 4.35.0 boundary.** Retain pinned Lean `4.35.0` (`eb6cafb7290e8bd5f2937522d8d804f58f02bafc`) in `bwrap` sandbox with independent root reconstruction and `#print axioms`: direct finite, translation, restriction, projection, and O5 checks require empty axioms (`[]`); LRAT soundness permits only `{Classical.choice, Quot.sound, propext}`.
- **Enlargement O1–O5.** Independently verify O1 preservation, O2 old-language failure (ruling out every unary/binary old table conjunction and old map family), O3 attainment + expansion back to original domain, O4 nonvacuity (`>= 2` nonempty accepted examples + protected core), and O5 universal separation (for one excluded point, exhibit a reachable/feasible subinstance agreeing on every permitted unary/binary scope, verified under its own binding without transferring status to the full UNSAT root).

### 2.2 Pre-seed direct-solving saturation theorem (analytic + disjoint fixture proof)

Turn 20 `T20-B` mandates checking whether an unhandicapped competent `Direct Proof-First` solver already solves 100% of admissible questions inside the frozen `50,000` cold work-unit cap and `16,384` proof-symbol cap **before drawing any official seed**, without handicapping direct solving or altering caps.

| Formalism | Frozen V2.7 dimension | Unhandicapped `Direct Proof-First` worst-case / hard-family cost | `50,000` unit / `16,384` symbol cap comparison | Pre-seed saturation ruling |
|---|---|---|---|---|
| **`M-FSM`** | 4–8 state bits (`|S| <= 256`), 2 input bits (`|I| = 4`), explicit total step table (`<= 1,024` entries) | Exact BFS + reachable-set invariant: analytic ceiling **`4,866` units** UNSAT / **`3,586` units** SAT (measured on maximal 256-init 8-observable UNSAT / 255-step SAT fixtures: **`4,619` units** UNSAT / **`3,083` units** SAT); **`<= 256` proof symbols** | `4,619 <= 4,866 << 50,000` (`<= 9.73%` of cap); `256 << 16,384` (`1.56%` of cap) | **`M_FSM_JOINT_SOLVE_CLAIM = STRUCTURALLY_UNATTAINABLE_AT_4_8_BITS`**. Every admissible 4–8 bit explicit-table `M-FSM` is provably solvable directly (binary solve-interaction permutation ties across assignments at rank `100`, while cold-cost interaction achieves rank `1`). Retain 4–8 bit `M-FSM` for **cost/net-utility scoping only** (or request Turn-21 prospective authorization for symbolic 14–16 bit gate-list `M-FSM` before any official seed draw). |
| **`M-CFG`** | 4–8 typed options of 2–4 values (`<= 32` Boolean vars, raw product `<= 65,536`), bounded hard tables (`<= 24` tables, width `<= 4`), positive-hint RUP/LRAT | Brute-force enumeration: up to `65,536 > 50,000` checks (exceeds cap). Competent unhandicapped two-watch 1-UIP CDCL (`solve_mcfg_direct_cdcl`) on the disjoint compact 8-option 4-valued structured UNSAT family (`6` coupled 4-ary tables, `702` clauses / `2,572` literals, distinguishing core table `(2,0)` surviving restriction, across `hard_fixture` and all 6 scored clients `G0..G5`): hits **`BUDGET_EXHAUSTED` at `50,000` units** (`840–844` symbols before cap; full uncapped direct `95,518–98,658` units), while **100% cold parameter-only deployment (zero evaluator bundle, zero stored source proof, single-pass complete billing)** settles as **`UNSAT` in `18,638` units and `68` proof symbols** (and acquisition-stage `solve_with_certified_transport` + full independent revalidation settles in **`29,867` units and `200` symbols**; internal 99-draw permutation binary solve-interaction rank `3 <= 5`, zero evaluator bundles) | Direct CDCL `BUDGET_EXHAUSTED` (`> 50,000` units) vs zero-bundle cold parameter-only **`18,638` units** & **`68` symbols** (`29,867` / `200` on acquisition lift + revalidation) | **`M_CFG_NON_SATURATED_AT_4_8_OPTIONS`**. Both strict `solve_rate` gain AND strict `net_utility` gain over unhandicapped `Direct Proof-First` are structurally attainable within V2.7's exact unchanged caps (zero evaluator bundle at cold deployment, zero precomputed target proof subsidy)! |

**Binding honesty rule.** Cycle 40 builds BOTH `M-FSM` and `M-CFG` generators, verifiers, solvers, and harnesses cleanly without handicapping `Direct Proof-First` or altering any cap. Turn 21 receives this exact saturation proof before any official seed draw: on `4–8`-bit `M-FSM`, `Direct Proof-First` is expected to achieve `100%` solve rate (`solve_rate` delta `= 0`), so any claim on `4–8`-bit `M-FSM` is explicitly scoped to **cost/net-utility** unless Turn 21 prospectively authorizes a symbolic 14–16 bit `M-FSM` amendment prior to seed draw.

## 3. T20-C · Precommitted two-world response dependence, erasure & mutant checks

1. **Two-world contrary-valued response dependence (resolving V2.7 §4.4).** For an exact guard and fixed world, a verified preservation proof and a genuine counterexample cannot both be truthful. Cycle 40 constructs precommitted, independently verified pairs **`TwoWorldPair(world_positive, world_negative)`** for each predesignated causal fold (`fold 1` and `fold 4`) satisfying ALL of:
   - Identical observable prefix through the chosen Round-2 menu query (identical D1 history, menu schemas, guard schemas, exogenous randomness, Eval roots, costs, observation rights, and prior library).
   - Differing in **one named, sealed hidden structural parameter** in the probed D2 target (`hidden_param_id`) that truthfully makes the derived guard preservation hold in `world_positive` (with verified receipt bound to `world_positive`) and truthfully fail with a verified counterexample in `world_negative` (with verified receipt bound to `world_negative`).
   - Zero side-channel leakage: programmatic noninterference test proves that before the D2 paid probe reply is read, the serialized learner-visible history of `world_positive` and `world_negative` is byte-identical!
   - Separate **same-world paid erasure** erases the probe answer value at the learner read while retaining the full invoice and billing record, requiring an altered full outcome and verified cold benefit.
   - Any numeric routing probe stays strictly in a typed diagnostic channel that can NEVER write to `T_PLUS_CERT` or `T_MINUS_C0`.
2. **45 dispatch checks per group (`270` per formalism).** Cross `5` link states (`present`, `absent`, `stale`, `wrong_scope`, `invalid_shuffled`) × `3` D1 histories (`qualifying_d1`, `nonqualifying_d1`, `failed_transition`) × `3` execution modes (`full_recursive`, `independent_flat_exact`, `masked_recursive`) through real evaluator, selector, and invoice paths. Invalid underlying evidence halts before dispatch; negative controls prohibit extension.
3. **Mandatory mutant-detection suite.** Offline tests inject and prove detection of all 7 required mutants:
   1. Divergent core/surrounding debit (`debit_mutant`),
   2. Stale-map reuse after dependency revocation (`stale_map_mutant`),
   3. Discarded selector return (`discarded_selector_mutant`),
   4. Ignored paid reply value (`ignored_reply_mutant`),
   5. Reused revoked evidence (`revoked_evidence_mutant`),
   6. Masked `checked_neg_link` field leak (`masked_link_leak_mutant`),
   7. Cold deployment fitting from a replay cache (`replay_cache_fitter_mutant`).

## 4. T20-D · Conditional exchangeability null and `M >= 32` (target `64`) orbit proof

1. **Formal null $H_0^{\text{align}}$ and exchangeability-breaking mechanism.**
   - **Unit moved:** The assignment of live `checked_neg_link` routing pointers across a prespecified stratum of `k = 5` identically conditioned D2 menus in each predesignated causal fold (`fold 1` and `fold 4`).
   - **Conditioning set (nuisance variables held fixed):** `(formalism, group, release_window, advice_view, typed_menu_schema, eligibility_flag, syntactic_guard_schema, cost_tariff, D1_history_signature)` — identical across all `k = 5` menus in the stratum. (Conditioning on the full latent target formulas themselves would deterministically fix entailment and collapse the orbit to a singleton; the permutation null explicitly conditions on the observable stratum covariates and removes association with the **unobserved latent structural match** between the certified `T-_C0` obstruction and each menu's sealed target family.)
   - **Re-verification / zero-forgery rule:** Permuting routing pointers NEVER fabricates a verifier receipt. A permuted pointer routes the acquisition selector to the permuted menu's derived probe, which executes against that menu's true sealed response tape and exact verifier (yielding counterexample/`UNKNOWN` when misrouted onto a non-matching slot).
   - **Under $H_0^{\text{align}}$:** Conditional on stratum covariates and D1 history, `checked_neg_link` alignment is independent of latent target structural payoffs, so $\pi_{\text{obs}}$ is uniformly exchangeable over the joint orbit $\Pi$ of size $M$, giving exact level $P_{H_0}(r \le 5) \le 5/100 = 0.05$ under adverse ties.
   - **Under $H_1^{\text{align}}$ (breaks exchangeability):** The verifier actually certified `TARGET_IMPLIES_SOURCE` on the `2` genuinely matching menus (and not on the `3` non-matching menus in the same stratum), so $\pi_{\text{obs}}$ concentrates derived-coordinate purchases on the exact slots whose hidden structures yield consequential Eval improvements, strictly outperforming mismatched permutations $\pi \in \Pi \setminus \{\pi_{\text{obs}}\}$.
2. **Constructive proof of `M = 100 >= 64 > 32` effective equiprobable assignments.**
   - In **Fold 1 (`G0`)**: `1` stratum of `k = 5` identically conditioned D2 menus with `2` linked / `3` unlinked -> $\binom{5}{2} = 10$ genuinely distinct, equiprobable legal assignments (`>= 2` movable blocks; remaining `5` D2 menus hold fixed/control roles).
   - In **Fold 4 (`G3`)**: `1` stratum of `k = 5` identically conditioned D2 menus with `2` linked / `3` unlinked -> $\binom{5}{2} = 10$ genuinely distinct, equiprobable legal assignments (`>= 2` movable blocks).
   - **Joint equiprobable orbit size across Folds 1 & 4:** $M = 10 \times 10 = \mathbf{100} \ge 64 > 32$.
   - **Conditional best-case rank-5 pass probability** (99 independent uniform draws with replacement, identity repeats retained):

$$
P(r \le 5 \mid \text{observed uniquely best}, M = 100) = \sum_{j=0}^{4}\binom{99}{j}(0.01)^j(0.99)^{99-j} \approx \mathbf{0.9967125678} \quad (99.67\%)
$$

   Compared against `M = 4` ($2.26 \times 10^{-8}$), `M = 16` (`25.19%`), `M = 32` (`80.18%`), and `M = 64` (`98.01%`). The permutation diagnostic reports legal assignment count (`M`), effective movement after identical blocks, guaranteed tie mass, realized statistic vector, support size (`2..100`), and adverse-tie rank (`r <= 5`).

## 5. T20-E · Frozen comparison matrix, primitive tariff, core-episode boundaries & verdict rules

1. **Machine-readable 48-cell factorial + complete comparator manifest.**
   - Basic factorial: `3` prior conditions (`Aligned`, `Withheld`, `Permuted`) × `4` representation conditions (`Paid-Enlarged`, `Fixed-Old`, `Failed-Sham`, `Enlarged-From-Start`) × `2` schedules (`Recursive`, `Open-Loop`) × `2` masks (`z=1`, `z=0`) = **`48` cells** before advice views (`192` cell-view combinations per group).
   - Named primary comparators (`7`): `Flat-Strong`, `Direct Proof-First`, `Local-Only`, `Withheld-Prior`, `Permuted-Prior`, `Same-Pool Refit`, `Source-Ablation`.
   - Named ancillary controls (`8`): `P000`, `Open-Loop`, `Batch`, `Masked-Links`, `Positive-Only`, `Fixed-Old`, `Failed-Sham`, `Enlarged-From-Start`.
   - Additional V2.7 §4.2 controls explicitly indexed in the manifest: `D1-Only`, `Predecessor`, `Cache-Equality`, `Cache-Containment`, `Cache-Incremental`, `Local-CEGIS`, `CTMR-Style`, `Trinity-Routing`, `Dream-RSI-Replay`, `Equal-Cost-Dummy`, `Forced-Common-Decisions`, `Paid-Value-Withholding`, `Direct-Decoder`, `Inverse-Decoder`, `Stat-Field-Mask`, `Twin-Panel`, `Post-Seal-Auditor`.
   - Aliased cells (e.g., `Masked-Links` == `(Aligned, Paid-Enlarged, Recursive, z=0)`) share identical canonical cell IDs; structurally invariant cells (e.g., `Open-Loop` at `z=1` vs `z=0`) are declared upfront and verified bit-for-bit invariant.
2. **Predeclared CoreEngine episode boundaries & pre-dispatch resource gate.**
   - Because `10 × 2 = 20 > 16 = EPISODE_BUDGET_CAP`, each D2 menu opportunity (`m = 1..10`) receives **one predeclared 16-unit core episode** (independent of which alternative is selected; refusal or abstention consumes that menu opportunity), and each cold Eval root receives **one predeclared 16-unit core episode**. One fit-level enlargement transition opportunity (`EXTEND_ONCE`) is tracked across the fit without multiplying enlargement rights or creating retry episodes.
   - Because frozen `CoreEngine.step(state, action, obs, rng_token)` receives `obs` as a parameter, `hegel_dual/q2/metering.py` enforces a **pre-dispatch affordability gate (`CoreEpisodeGuard`) OUTSIDE frozen `step`/`flat_step`**: it computes exact core cost + surrounding debit BEFORE invoking the evaluator, closing over-cap actions as `BUDGET_EXHAUSTED` with **`0` evaluator calls, `0` replies, and `0` new charge**, verified via a counting evaluator!
3. **Versioned integer primitive tariff (`PRIMITIVE_TARIFF_V2_8`).** Every primitive operation is charged `1` integer work unit (or exact core tariff `WORK_UNITS[op]` mirrored once into the surrounding invoice) with bounded 64-bit nonnegative integer widths, strict parent/child cap clipping (`800,000` matched = `400k` prefix + `8 × 50k` cold; `200,000` stream = `100k` prefix + `2 × 50k` cold; `300,000` K2 = `100k` setup + `100k` U1 + `100k` U2; `16,384` proof symbols/attempt; `1` worker, `1 GiB` memory, `60 s`/block, `10 s`/attempt logged in a separate non-semantic compliance record), and an **independent debit reconstructor** checking exact equality from ordered primitive events at `cap` and rejection at `cap + 1`.
4. **Canonical parity & exact integer solve floors.** Every matched path executes frozen `CoreEngine.step` and frozen `Flat-Exact.flat_step` on the same decision tape and asserts exact equality of `canonical_json` bytes before comparing hashes. Exact paired Fraction scoring preserves all integer solve floors (`+2/192` for `.01` interaction, `+6/192` for `+3 pp` / `Masked-Links`, `+3/96` on Scope/Corrupt with no loss in either view, `+10/192` for `P000 +5 pp`, `0` aggregate loss on 12 streams or 48-question singleton views, K2 `+50 pp` vs Fixed-Old/Failed-Sham & exact `0 pp` vs Enlarged-From-Start). The scalar V2.7 checker is strictly necessary, NEVER sufficient as a study verdict.

## 6. Deferred registers preserved unchanged (Zero Cycle 40 edits)

- **Parked allocator preconditions (`ALLOCATOR_REPAIR_CYCLE40 = HOLD`):** `R49-P1-01` (Unicode scalar validation), `R49-P1-02` (single owned immutable snapshot before verification/binding), `R49-P1-03` (bounded integer domains before arithmetic/serialization), `R39-P1-02` (real allocation).
- **Q1 future register (`Q1 = HOLD_SEPARATE_REVIEW_PER_FRAME`):** Require per-slot reasons, stage-appropriate consistency, contradiction rejection (e.g., rejecting `CAPACITY_DEFICIT` alongside `MATCHING_VERIFIED` on all-32 rows), signed matching witness/deficit certificate, and independent replay before Q1 reliance. **No Cycle 40 patch.**
- **Custodian & historical holds:** Schema v3 frozen (`c2f0638c...`, `R48-P0-01`, `R48-P1-01..04`, `HOLD_NO_THIRD_PATCH_CYCLE`), Schema v4 paper-only, both live screens `HOLD`, 58-class confirmatory program suspended (`80%` complete-decision reopening rule), all historical STOPs/seals/errata/CTMR holdout intact.

## Machine-readable Turn 20 status

```text
TURN20_REVIEWED_HEAD = 6a943587b9fb650637c1fa10535f4d2561e3f796
TURN20_VERDICT = RATIFY_DESIGN_WITH_BINDING_ADDENDUM_Q2_BUILD_ONLY
STRATEGIC_PATH = P_B_DESCRIPTIVE_FEASIBILITY_AND_MECHANISM
P_A_LARGER_FRAME = DENIED
P_C_STOP_LOSS = SUSPEND_CURRENT_DUAL_ARENA_CONFIRMATORY_PROGRAM
TRACK39_1 = ACCEPT_SCOPED_DESIGN_AND_ARITHMETIC
V2_7_PREREGISTRATION = RATIFIED_AS_DESIGN_BASELINE_WITH_T20_ADDENDUM
R49_P1_04_05 = CLOSED_NAMED_PAPER_CASES
R49_P2_01_04 = CLOSED_NAMED_CASES
TRACK39_2 = ACCEPT_NAMED_REPAIRS_PARK_ALLOCATOR
R48_P1_05 = CLOSED_SYNTHETIC
T19_P1_01 = CLOSED_SYNTHETIC
R49_P1_01 = OPEN_PRECONDITION_UNICODE_SCALARS
R49_P1_02 = OPEN_PRECONDITION_SINGLE_SNAPSHOT
R49_P1_03 = OPEN_PRECONDITION_BOUNDED_INTEGERS
R39_P1_02 = OPEN_REAL_ALLOCATION
ALLOCATOR_REPAIR_CYCLE40 = HOLD
REAL_ROSTER_REPLAY = HOLD
CYCLE40_SCOPE = OFFLINE_Q2_BUILD_AND_DISJOINT_FIXTURE_TESTS_ONLY
Q2_GENERATOR_BUILD = GO_OFFLINE_ONLY
Q2_REPLAY_HARNESS_BUILD = GO_OFFLINE_ONLY
Q2_T20_ADDENDUM = REQUIRED_BEFORE_IMPLEMENTATION_FREEZE
Q2_PERMUTATION_LAW = REQUIRE_NULL_EXCHANGEABILITY_AND_ORBIT_AUDIT
Q2_DIRECT_SATURATION = REQUIRE_PRE_SEED_COST_BOUND
Q2_OFFICIAL_SEED_DRAW = HOLD
Q2_OFFICIAL_MATERIALIZATION = HOLD
Q2_OPPORTUNITY_PREVIEW = HOLD
Q2_EVALUATION_EXECUTION = HOLD_SEPARATE_MANIFEST_BOUND_REVIEW
DESCRIPTIVE_EXECUTION = HOLD_SEPARATE_AUTHORIZATION_REQUIRED
TRACK38_2 = FREEZE_SCHEMA_V3_DIAGNOSTIC_ONLY
CUSTODIAN_IMPLEMENTATION = HOLD_NO_THIRD_PATCH_CYCLE
SCHEMA_V4 = PAPER_ONLY_HOLD
R48_P0_01 = OPEN_BLOCKS_LIVE_USE
R48_P1_01_04 = OPEN_REQUIRE_EVENT_AND_READER_EVIDENCE
Q1 = HOLD_SEPARATE_REVIEW_PER_FRAME
A1_N01_N32 = FROZEN_PAPER_ONLY
B_CFG_B01_B32 = FROZEN_PAPER_ONLY
B_CT = RESERVE_ONLY
VERIFIED_REAL_INDEPENDENCE_COUNT = 0
ALLOCATION_MODE = STRICT_GLOBAL_DISJOINT
PROTECTED_CLASSES_PER_ARENA = 12
A1_NEW_METADATA_SCREEN = HOLD
ARENA_B_SUPPLY_SCREEN = HOLD
ARENA_A1_SOURCE_ADMISSION = NONE
ARENA_A1_CENSUS_EXECUTION = HOLD
SUCCESSOR_K0_EXECUTION = HOLD
SJER_V2_4 = DESIGN_ONLY_HOLD
CURRENT_BASELINE = G8_HOLM_FROZEN_REFERENCE_ONLY
S_A_G11_FOUR_NET = PAPER_SENSITIVITY_ONLY
S_B_G13_GLOBAL_IUT = UNRATIFIED_HOLD
POWER_AFFORDABILITY = REASONED_PRE_SCREEN_HOLD_FEASIBILITY_UNESTABLISHED
CONFIRMATORY_INFERENCE = HOLD
JOINT_ELIGIBILITY = HOLD
K0_V2_JOINT_VERDICT = HOLD_PERMANENT
ARENA_A_V2_SUCCESSOR_CREDIT = 0
K1_K3_UNLOCK = HOLD
LIVE_LLM_SPEND = ZERO
```
