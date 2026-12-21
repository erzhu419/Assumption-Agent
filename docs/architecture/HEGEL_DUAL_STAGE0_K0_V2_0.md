# Hegel-Dual | Stage-0 `K0` Protocol Specification (`v2.0`)

**Date**: 2026-12-21  
**Status**: **PROSPECTIVE METHODOLOGICAL REDEVELOPMENT ON AN EXPOSED PANEL — PRE-CENSUS DESIGN FREEZE (`0` `v2.0` real-panel opportunity previews, `0` `v2.0` census runs, `0` `Eval` label reads, `0` sealed CTMR holdout reads, `$0` / `0` live LLM calls)**  
**Archived Immutable Predecessors (100% Untouched)**:
- Historical closed M0 `v2.2`: `feat/hegel-dual-rsi @ 9198ddab2b5d5c98a1258fddf2c2acfc5aaaf5b6` (`workflow/m0_run_9198ddab2_archive/`).
- Historical Stage-0 `v1.0`–`v1.4` specifications: `HEGEL_DUAL_STAGE0_PROTOCOL_V1.md` (`275a2d74...`), `V1_1.md` (`40183048...`), `V1_2.md` (`1458ef8d...`), `V1_3.md` (`a7cd7a89...`), `V1_4.md` (`34922b87...`).
- Archived honest `v1.4` `HOLD` (`3084cb6b6`): `workflow/stage0_k0/k0_3_census_report.json` (`828310f5...`), `workflow/stage0_k0/k0_3_census_auditor_log.jsonl` (`ba64d649...`), Round-3 Tier-1 report preserving `P0_COUNT=1` for the operational audit/census overlap, and permanent `v1.4` custody lock (`~/.config/hegel_dual/stage0_k0_custody/v1.4-363de53056.../k0_3_census_oneshot.lock`, permanently prohibited from rerun or deletion).
- **Exposure Disclosure (`v1.4` Post-HOLD Audit Ledger)**:
  - **Accessor & Access Window**: Automated Antigravity Neon orchestration agent (on behalf of repository owner Yifan Zhang) during post-`HOLD` root-cause diagnosis on `2026-12-21` between `08:40:00 +08:00` and `08:50:00 +08:00` (local workstation, prior to Turn-5 Tier-2 dossier submission); zero third-party or live-LLM external exposure beyond the aggregate counts disclosed in `05_stage0_k0_v1_4_hold_dossier.md`.
  - **Exact Fields Disclosed**: Aggregate record counts by `record_type` (`1,582` lines in `k0_3_census_auditor_log.jsonl`), per-project Arena A attempt/rejection counts (`ACCEPTED`, `NORMALIZED_DUPLICATE`, `INVALID_MAP`, `NO_SOURCE_VIOLATION` across `R1, 7, 4, 1, 6, 5, 3, 8`), the 16 accepted input-only claims on `#3` (`age_days`) and `R1` (`month`), client input-domain lengths (`1..256`), 8 reserved-`Eval` covariate-only hinge transition flags, and per-family Arena B pre-search commitment counts (`198` lines, zero Arena B evaluations executed).
  - **Exact Fields Strictly Unexposed (`0` bytes accessed)**: Zero `Eval` response labels $y$, zero Arena B evaluation/witness outcomes, zero statistical confirmation-stream outcomes or predictor losses, zero policy checkpoint scores, and zero reads of sealed CTMR `cai_v3/holdout_v2_manifest.json`.
  - **Methodological Classification**: `v2.0` is explicitly framed as **prospective methodological redevelopment on an exposed panel**; a fresh `v2.0` lock blinds execution to new outcomes but cannot restore independent pre-exposure confirmation of the design.

---

## §2.1 — Exact Carry-Forward Roster, Provenance & Zero-Slack Budget (`CostPlan(51, 1, 2)`)

`v2.0` carries forward the **exact `v1.4` objective roster** with ZERO dataset search, ZERO family substitution, and ZERO reassignment:

- **Arena A (`8` measured projects, `531,836` screened rows, `388` grouping units, frozen fold order `R1, 7, 4, 1, 6, 5, 3, 8`)**:
  - Ranks `1` (Sandia PV-IV-EL), `3` (UCI Concrete), `4` (UCI Hydraulic), `5` (UCI Gas Sensor Drift), `6` (UCI Fan Accelerometer), `7` (UCI Beijing Multi-Site Air Quality — forward-time evaluation on recurring stations), `8` (CAMELS-GB v2), and `R1` (UCI ElectricityLoadDiagrams, promoted after `#2 UConn` logged objective `REJ_UNAVAILABLE` via HTTP 403; exact calendar convention per `arena_a_parsers.py:389–419` & `k0_admission.py:468–471`: sorted clients partitioned into 16 clusters via `i % 16`, each cluster deterministically assigned one forward calendar year `2011 + years[cluster]` via `_quartiles("R1", range(16))`, pre-activation zero days and DST days excluded, contiguous same-year day pairs yield `Load_kW_lag_1d → Load_kW`, and forward quarter accounting uses `period = date.year * 4 + (date.month - 1) // 3` with peak-demand challenge months `{6, 7, 8, 12, 1, 2}`).
  - Exact raw archives, `admission_log.jsonl` (`9c298e20...`), `k0_2_arena_a_screening.json` (`f50e8f46...`), client/split/fold/intervention/twin/reserved identities preserved unchanged. All `v2.0` identity, strata, and reserved-`Eval` projections authenticate directly against raw archive SHA-256 digests and frozen split maps via **response-blind readers** (zero reads of protected `Eval`/`Cal`/`CONFIRMATION_STAT_VIEW` response columns). For `#7 Beijing`, `#8 CAMELS-GB`, and `R1 Electricity` (where `K0-2` missingness/pre-activation screening dropped rows), a standalone admission-only helper (`export_k0_2_eligibility_masks`) extracts strictly response-free calendar eligibility masks (`{rank: {unit_id: [iso_date, ...]}}`, verified against `k0_2_arena_a_screening.json` `table_sha256`) into `k0_v2_eligibility_masks.json`, which the `v2.0` manifest pins by `eligibility_masks_sha256` without ever reading responses during manifest freeze or census replay. Any new exact-decimal extraction (e.g., `#4 Hydraulic` exact prefix means, `#6 Fan` causal previous-window link) is versioned as a linked deterministic view with row-level provenance hashes against the identical raw archive bytes.
- **Arena B (`5` frozen canonical rank-1 leaf module lineages within `leanprover-community/batteries @ v4.35.0`, `113` mutually proof-independent Lean `4.35.0` theorems, `0` cross-class transitive module imports, frozen fold order `RBTree, AssocList, Fin, List.Perm, Vector`)**:
  - `Batteries.Data.Vector.Lemmas` (`17`), `Batteries.Data.AssocList.Lemmas` (`21`), `Batteries.Recycling.RBTree.Lemmas` (`32`), `Batteries.Data.Fin.Lemmas` (`19`), `Batteries.Data.List.Perm` (`24`).
  - Explicitly described as a *frozen canonical rank-1 five-family antichain within one external package (`batteries @ v4.35.0`)* strictly outside CTMR's `Init`/`Std` frame (`0` CTMR holdout reads).
- **Equal-Arm Budget & Paid Action Schedule (`CostPlan(budget=51, fixed_cost=1, probe_cost=2)`, zero spare capacity)**:
  - Applies identically to ALL arms (`max_probes = 25`, leaving zero slack: `n = 24` drops `j = 19, 20` stochastic crossing power to `89.567337% < 90%`, and `m_j = 2` drops `n = 25` to `87.785009% < 90%`).
  - **Paid Action Schedule Definition**: The `1` fixed unit covers episode initialization and frozen-predictor registration; each of the `25` confirmation probes costs `2` units. **Zero free fits, zero free checks, and zero free recovery probes.**
  - **Disjoint Evidence Partition, Client Ownership & Executable Bounded-Loss Power Revalidation**: Every screened post-exclusion record carries explicit `(rank, split, client_id, unit_id, parser_row_index)` ownership and is deterministically partitioned (by SHA-256 of immutable response-free row identity strictly prior to observing outcomes) into two **100% disjoint views**:
    1. `K0_C0_WITNESS_VIEW` (`D1` and `D2` ONLY — authorized exclusively for `K0` response-bearing neutral Option 3 model-class witnesses; contains **ZERO `Eval` records**, **ZERO `Cal` records**, **ZERO statistical confirmation blocks**, and **ZERO statistical corruption interventions**);
    2. `CONFIRMATION_STAT_VIEW` (authorized exclusively for the `20` statistical allocations `j = 1..20`, **explicitly excluding all `transition_clients`, `impossible_twins`, and `resolvable_twins`**, enforcing bidirectional lag isolation via stride-2 history-only buffer rows on `#6 Fan`, `#7 Beijing`, and `R1 Electricity` so neither witness nor confirmation leaks a response across a 1-step lag, binding concrete block IDs, an **executable project-specific bounded-loss function** $\ell_{\mathrm{block}} = \min(1, |y_{\mathrm{scored}} - f_0(x_{\mathrm{scored}})| / S_{\mathrm{rank}}) \in [0, 1]$ with frozen zero predictor $f_0$ and physical unit scale $S_{\mathrm{rank}}$, missingness, `m_j = 1`, outcome-free block identities & randomization seeds derived strictly from response-free scheduling inputs — NEVER `table_sha256` or raw archive digests containing responses, unified without-replacement reveal order over paid probes, and explicit paid action schedule). Similarly, Arena A witness sampling orders records strictly by response-free structural record identities (keeping raw archive provenance digests strictly separate from sample selection).
  - Revalidate `>= 90%` crossing power on all `20/20` allocations AFTER removing `K0_C0_WITNESS_VIEW` records (`eligible_blocks_available >= max(25, N_eligible)`). Any infeasible allocation returns **`HOLD`** without substitutions.
  - **Within-Partition `C0` / `S-` Intervened Pair Hygiene**: The `20 + 20` intervention ledger (`C0` vs `S-`) remains intact. Every `S-` statistical case stays strictly statistical-only (`S- !=> C0`). Within `D1`/`D2`, neutral pre-intervention model-class questions from either base client origin may query ONLY `K0_C0_WITNESS_VIEW` (never statistical corruption content, confirmation losses, or `S-` alarms).

---

## §2.2 — Arena A Architecture: Option 3 Primary (`Exact Rational Model-Class Infeasibility`)

**Scoring Rule**: ONLY **Option 3** counts toward `K0` pass minima. **Option 1** (universal physical record specification bounds) and **Option 2** (response-free scoped interval covariate contracts) are executed and logged strictly as **secondary diagnostic / negative controls (`0` credit toward `K0` minima)**.

### A.1 Scoped Model-Class Proposition (`ModelClassClaim`)
Every Arena A claim freezes the exact finite-record proposition:
$$Q_C = \exists \theta \in \Theta_C \; \forall i \in P_C, \quad G_C(x_i) \Rightarrow |y_i - f_\theta(x_i)| \le \epsilon_{C,i}$$
Explicitly bound in every claim record:
1. `project_id`, `covariate` (with exact physical unit), `response` (with exact physical unit & `response_time_index`), `evidence_view_id` (`K0_C0_WITNESS_VIEW`), `claim_scope_class = "EXACT_FINITE_RECORD"`.
2. `population: PopulationScope` = `(split, stream_kind, member_clients: frozenset[str], condition_filter: tuple[(field, value), ...], param_sharing: "CLIENT_LOCAL" | "SHARED_POOLED")`.
3. `guard: [a, b]` (exact closed rational interval in `covariate_unit`).
4. `model_family` & optional exact `family_param`:
   - `CONSTANT`, `NONDECREASING_AFFINE`, `NONINCREASING_AFFINE`, `BOUNDED_SLOPE_AFFINE(L)`, `AFFINE`, `NONDECREASING`, `NONINCREASING`, `LIPSCHITZ(L)`, `CONVEX`, `CONCAVE`, `PIECEWISE_HINGE(k)`.
5. `tolerance` ($\epsilon \ge 0$, exact `Fraction` in `response_unit`, prospectively declared from physical scale/unit conventions, NEVER derived from outcomes) + `tolerance_justification`.

### A.2 Purely Symbolic Positive Structural Map (`ModelClassPositiveMap`: $Q_B \Rightarrow \tau(Q_A)$)
Verified strictly WITHOUT accessing response values $y$, witnesses, $\neg A$, $\neg B$, fitted residuals, `S-` alarms, or any target solver. Valid iff ALL 6 hold:
1. **Compatible Physical Domain**: Identical `project_id`, `evidence_view_id`, covariate/response physical dimensions, and `response_time_index`; `B.condition_filter ⊆ A.condition_filter` (every controlled condition imposed by `B` holds on `A`).
2. **Record-Universe & Parameter-Sharing Inclusion ($P_A \subseteq P_B$)**:
   - `A.member_clients ⊆ B.member_clients` AND `A.split == B.split` AND `A.stream_kind == B.stream_kind`.
   - If `A.param_sharing == "CLIENT_LOCAL"` and `B.param_sharing == "CLIENT_LOCAL"`, then `A.member_clients == B.member_clients` is required (so two disjoint local clients `{c1}` and `{c2}` NEVER admit a valid map!).
   - If `B.param_sharing == "SHARED_POOLED"` over `B.member_clients ⊇ A.member_clients`, every single shared parameter $\theta \in \Theta_B$ fitting all of $P_B$ automatically restricts to an admissible parameter on $P_A \subseteq P_B$.
3. **Guard Inclusion ($G_A \subseteq G_B$)**: After exact unit conversion (including affine temperature offset `+273.15` for `°C ↔ K` on coordinates), `[a_A, b_A] ⊆ [a_B, b_B]`.
4. **Admissible Model-Class Restriction ($\mathcal{H}_B \subseteq \mathcal{H}_A$)**:
   - `CONSTANT ⊆` all families;
   - `NONDECREASING_AFFINE ⊆ {AFFINE, NONDECREASING, CONVEX, CONCAVE, PIECEWISE_HINGE(k)}`;
   - `NONINCREASING_AFFINE ⊆ {AFFINE, NONINCREASING, CONVEX, CONCAVE, PIECEWISE_HINGE(k)}`;
   - `BOUNDED_SLOPE_AFFINE(L1) ⊆ {AFFINE, BOUNDED_SLOPE_AFFINE(L2) [L1≤L2], LIPSCHITZ(L2) [L1≤L2], CONVEX, CONCAVE, PIECEWISE_HINGE(k)}`;
   - `AFFINE ⊆ {CONVEX, CONCAVE, PIECEWISE_HINGE(k)}` (**strictly NOT `NONDECREASING`, NOT `NONINCREASING`, NOT `LIPSCHITZ`**; and **`AFFINE` NEVER excludes `PIECEWISE_HINGE`**!);
   - `LIPSCHITZ(L1) ⊆ LIPSCHITZ(L2)` iff `L1 ≤ L2`.
5. **Tolerance Conversion**: After positive-scale-only conversion (ZERO offset on deviations for `°C ↔ K`!), $\tau(\epsilon_B) \le \epsilon_A$.
6. **Proper Structural Strengthening**: After canonical unit normalization, AT LEAST ONE of `(P_A ⊊ P_B, G_A ⊊ G_B, H_B ⊊ H_A, ε_B < ε_A)` is **strict** (unit-only re-expression rejected).

### A.3 Exact Rational Farkas / 2-Point / 3-Point Certificates & Statistical Firewall
- Every source denial $\neg Q_A$ is certified solely by an exact rational Farkas certificate $(\text{row\_ids}, \lambda)$ against linear constraint system $M\theta \le b$ **rebuilt independently from authenticated raw `K0_C0_WITNESS_VIEW` records**:
  - Requires `len(row_ids) >= 2` distinct in-scope records inside guard $G_A$ (preserving repeated-$x$ multiplicity; removing `v1.4`'s 256-distinct-input truncation in favor of a precommitted deterministic sample preserving repeated-$x$ records);
  - Exact `Fraction` check: $\lambda \ge 0$, $\lambda^\top M = 0$ identically, and $\lambda^\top b < 0$ strictly (equality = inconclusive / rejected);
  - Covers exact repeated-$x$ single-valued contradiction, 2-point `CONSTANT`/`NONDECREASING`/`NONINCREASING`/`LIPSCHITZ(L)`, and 3-point `CONVEX`/`CONCAVE`/`AFFINE`/`NONDECREASING_AFFINE`/`NONINCREASING_AFFINE`/`BOUNDED_SLOPE_AFFINE(L)` certificates;
  - **Statistical Firewall (`S-_stat !=> T-_C0`)**: Strictly verified by adversarial invariance tests (mutating all `S-` alarms preserves every `C0` decision; removing the exact witness while keeping all `S-` alarms removes the `C0` denial).

### A.4 Project-Specific Preflight Restrictions (All 8 Arena A Projects)
| Rank | Covariate → Response (Exact Units) | Controlled Scope & Restrictions |
|---:|---|---|
| `#1` Sandia | `V` (`V`/`mV`) → `I` (`A`/`mA`) | Conditioned strictly on `Cell_Wafer_Type`; preserve sweep/module/row IDs and repeated voltages; never assume cross-wafer universality. |
| `#3` Concrete | `Age_days` (`day`/`hour`) → `Compressive_Strength` (`MPa`/`Pa`) | Explicitly `SHARED_POOLED` age-only family hypothesis across split recipe pool; a different mix NEVER refutes a `CLIENT_LOCAL` recipe law. |
| `#4` Hydraulic | Exact `Fraction` early `0..19s` `TS1_mean_exact` (`°C`/`K`) → late `50..59s` `TS1` (`°C`/`K`) | Reconstructed directly from raw decimal tokens in `TS1.txt` (zero binary IEEE-754 float!); offset-free tolerance conversion (`°C ↔ K`). |
| `#5` Gas Drift | `concentration` (`1`) → `S1_f1` (`Ω`/`kΩ`) | Conditioned strictly on `gas_class`; explicit `SHARED_POOLED` drift-invariant calibration curve across batches for identical species. |
| `#6` Fan | Causal previous non-overlapping window `rms_mag_prev` → `rms_mag` (`m/s²`), conditioned on `wconfid` | **Same-window `(x, y, z) -> rms_mag` HARD-REJECTED** (mechanical sum-of-squares identity; enforced as adversarial test). Single-fan scope. |
| `#7` Beijing | Causal `PM2.5_lag_24h` (`μg/m³`/`mg/m³`) → `PM2.5` (`μg/m³`/`mg/m³`, `t+24h`) | Station cluster + year + 24h causal lag bound; `EXACT_FINITE_RECORD` finite-record infeasibility (never claiming peak refutes conditional mean). |
| `#8` CAMELS-GB | Causal `discharge_spec_lag_1d` (`mm/day`/`m/day`) → `discharge_spec` (`mm/day`/`m/day`, `t+1d`) | Preserve gauge, drainage region, day alignment; `EXACT_FINITE_RECORD` pooled recession/persistence hypothesis. |
| `R1` Electricity | Causal `Load_kW_lag_1d` (`kW`/`W`) → `Load_kW` (`kW`/`W`, `t+1d`) | Preserve client cluster, activation/DST exclusions; explicit `SHARED_POOLED` raw-kW persistence hypothesis (`EXACT_FINITE_RECORD`). |

### A.5 Arena A Prospective Regime Transition ($S_b \to S_{b'}$, Strictly Exogenous Covariates & Controlled Strata Only)
Evaluated strictly on reserved `Eval` **exogenous, response-independent** covariate design points $x$ within a **single controlled stratum** `(rank, client, condition_filter)` (ZERO access to `Eval` $y$ labels AND ZERO target-lag covariates! `#6 Fan` and `R1 Electricity` abstain cleanly from reserved `Eval` transitions because they lack a response-independent continuous per-client covariate; `#7 Beijing` uses exogenous `TEMP_lag_24h` and `#8 CAMELS-GB` uses exogenous `precipitation_cehgear_lag_1d`):
1. Old class $S_b = \mathcal{H}_{\mathrm{affine}}$, enlarged class $S_{b'} = \mathcal{H}_{\mathrm{hinge}}(k)$;
2. Verified preservation embedding $u: (a, b) \mapsto (a, b, 0)$ preserving every old affine model identically;
3. Exact nonzero $3 \times 3$ determinant witness on 3 distinct reserved `Eval` covariates $x_1 < k < x_3$ with $x_2 \in (x_1, x_3)$ all belonging to the **same controlled stratum**, AND constructive attainable witness $f^*(x) = \max(0, x - k) \in S_{b'} \setminus S_b$ having strictly positive 3-point affine discrepancy $|f^*(x_2) - (1-t)f^*(x_1) - t f^*(x_3)| > 0$.
4. Requires `>= 2` independently reserved `Eval` projects passing (1)–(3) (`transition_candidates = int(len(uses) >= 2)`), matching Arena B and Stage-0 v1 §3.

---

## §2.3 — Arena B Architecture: Authentic Client Demand, Multi-Rule Positive Maps & Non-Congruence Transitions (`T5-B01..B04`)

Retains `v1.4`'s kernel-checked `BatteriesPositiveMap`, proper-import environment isolation, 40-target M0 quarantine, empty-axiom policy, and contravariant application replay (`structural_maps.py`), while replacing the entire `v1.4` opportunity-generation and transition layer:

1. **Authenticated Client Demand & Semantic Fidelity (Closes `T5-B01`, `T5-B02`)**:
   - **Permanently removes** `v1.4`'s operator-triggered `∀ x y, f x ≤ f y` generator and lossy projections (`Vector.get -> headD 0`, `.toList -> List.length`).
   - Every candidate subgoal MUST carry a replayable `derivation_trace` reconstructed solely from the client theorem's authenticated elaborated Lean AST `ci.type` via frozen neutral proof-search steps:
     - `DROP_HYP` (dropping a propositional premise whose variables are used in the conclusion, keeping exact conclusion AST intact),
     - `SPECIALIZE_GOAL` (grounding a used data binder at canonical base/boundary constructors while keeping all operators & indices intact),
     - `SPLIT_CONJ_OR_IFF` (projecting `P ∧ Q` or `P ↔ Q` into component goals),
     - `STRENGTHEN_EQ_OF_LE` (strengthening `a ≤ b` conclusion to `a = b`),
     - `DROP_CONGRUENCE_WRAPPER` (peeling an outer head application `f a = f b` in the actual conclusion to `a = b`),
     - `GENERALIZE_TERM` (Boyer–Moore generalization of an actual concrete subterm at exact `ast_path` inside the conclusion to a fresh quantified binder `z : T`).
   - Independent AST replay verifies every emitted subgoal derives from the client's actual `ci.type` before commitment; lossy index-dropping or operator-template synthesis is rejected fail-closed.
2. **Multi-Rule Planner & Constructive Structural Properness (Closes `T5-B03`)**:
   - Planner wires ALL **6** verified rules in `BATTERIES_RULES` (`UNIV_SPECIALIZE`, `GUARD_DROP`, `CONJ_PROJ_LEFT`, `CONJ_PROJ_RIGHT`, `EQ_TO_LE`, `CONGR_ARG`) deterministically over committed inventories, with positive and negative synthetic Lean `4.35.0` fixtures for every rule.
   - Constructive abstract properness checks (independent of $\neg A, \neg B$, never relying on bounded reverse search failure!):
     - `UNIV_SPECIALIZE`: specialized binder MUST occur free in `B`'s body AND its domain `D` MUST carry a kernel-verified non-subsingleton witness `∃ x : D, x ≠ t` (rejecting `Unit` / `Fin 1`!);
     - `GUARD_DROP`: dropped guard `H` MUST be non-trivial (not `True`, not `x = x`, with falsifiable/non-tautological check);
     - `CONJ_PROJ_LEFT` / `CONJ_PROJ_RIGHT`: omitted conjunct MUST be canonically distinct and non-`True`;
     - `EQ_TO_LE`: `a` and `b` MUST be canonically distinct Nat terms;
     - `CONGR_ARG`: wrapper `f` MUST NOT be identity or an injective constructor (`Nat.succ` reversible wrapper explicitly rejected!).
   - **Two-Phase Separation for Instantiated Non-Reversibility (`P0-06`)**:
     - **Phase 1 & Phase 2 (`BatteriesPositiveMap.verify` + `batteries_target_exclusion`)** remain 100% blind to `¬A` and `¬B`, verifying the positive map and abstract structural properness (zero target solver) and deriving `¬B` solely from the verified positive map + live `¬A`.
     - **Phase 3 (Offline K0 Auditor Strictness Credit Gate — strictly post-hoc AFTER Phase 2 succeeds, NEVER fed into Phase 1/2!)**: Before awarding K0 opportunity credit, the offline auditor independently kernel-verifies strict pointwise information loss (`∃ args, Φ_A(args) ∧ ¬ Φ_B(args)`) in Lean `4.35.0` (0 axioms). If strict pointwise separation is not constructively proved, the census abstains (`0` credit, logged as `UNPROVED_INSTANTIATED_PROPERNESS`). Because any pointwise reversible map satisfies `∀ args, Φ_A(args) → Φ_B(args)`, no reversible map can ever pass Lean's kernel in Phase 3.
   - Full receipt authenticity binds `(source_origin, target_origin, source_type_digest, target_type_digest, source_claim_version, target_claim_version, proper_imports, toolchain_hash, rule_kind, proof_term, source_evidence_id, source_evidence_version, application_digest)`; mutating either endpoint origin, endpoint `ClaimRecord.claim_version`, or revoking the source immediately invalidates both fresh and cached reuse in `CoreEngine._live()`.
3. **Genuine Non-Congruence Transition (Closes `T5-B04`)**:
   - `∀ x y, x = y → f x = f y` + `⟨x, x, rfl⟩` is explicitly **REJECTED** (retained as a failing negative control).
   - Every qualifying Arena B transition on reserved `Eval` families MUST kernel-verify **4 obligations** (0 axioms, proper `Batteries` imports):
     - `(O1) Preservation Embedding`: `(old_unguarded_prop) → (new_guarded_prop)`
     - `(O2) Strict Old-Language Separation`: `¬ (old_unguarded_prop)` (concrete base/empty witness showing old unguarded fragment fails)
     - `(O3) Enlarged-Language Attainability`: kernel-verified proof of `new_guarded_prop`
     - `(O4) Anti-Congruence Non-Singleton Guard Witness`: kernel-verified proof of `∃ x₁ x₂, G(x₁) ∧ G(x₂) ∧ x₁ ≠ x₂` (unary guard) OR `∃ x y, G(x, y) ∧ x ≠ y` (binary guard, e.g., `List.Perm [0, 1] [1, 0] ∧ [0, 1] ≠ [1, 0]`), which is **provably impossible** for `G(x, y) := (x = y)`.
   - Requires `>= 2` independently reserved `Eval` families passing `(O1)–(O4)`.

---

## §2.4 — Order-Invariant Dual-Ledger Accounting, Unconditional Dual-Arena Evaluation & One-Shot Release Contract

1. **Dual Ledgers & Enumeration-Order Invariance**:
   - `origin_ledger`: logs every independently authorized client demand, derivation trace, and strict causal sequence (`source_settled_seq < target_lookup_seq`; reversed chronology fails closed). Both arenas canonicalize their evaluation schedule deterministically by canonical pair identity BEFORE assigning sequence numbers and applying **run-global** target-settlement history (`(group, semantic_key)` across all splits and streams), guaranteeing full invariance under arbitrary input-plan permutation or reversal.
   - `semantic_ledger`: collapses verified incidences by normalized semantic pair `(source_semantic_key, target_semantic_key)` (never salted by client/retry/fold/intervention ID) AND collapses threshold/tolerance ladders (including closed scalar arithmetic spellings such as `1 + 1` vs `Nat.succ (Nat.succ Nat.zero)` vs `2`, while preserving type-level indices `Vector α n` and `Fin n`) to one qualifying count per underlying `(demand_pair_key, restriction_kind)` (secondary ladder variants logged separately, never credited toward minima).
   - Group attribution and unmodified-provenance credit are computed from the complete sorted incidence set (NOT first-encounter `seen`), guaranteeing **100% invariance under full enumeration reversal** and at most one credited group per unique pair.
2. **Unconditional Dual-Arena Evaluation & Explicit Conjunction**:
   - Commit and `fsync` BOTH Arena A and Arena B inventories and deterministic pair plans BEFORE either witness search begins.
   - Run Arena A and Arena B unconditionally under independent budgets (zero intermediate disclosure, zero cross-arena adaptation, zero early `break` on ordinary eligibility miss).
   - Compute verdict by explicit conjunction: `verdict = "CENSUS_PASS"` iff BOTH arenas complete validly without integrity fault AND BOTH independently satisfy `opportunities_total >= 10`, `distinct_groups >= 3`, `unmodified_opportunities >= 2`, and `transition_candidates >= 1`; otherwise **`HOLD`**. Infrastructure/integrity fault after reservation consumes the slot, preserves partial evidence strictly inside the private `0600` auditor log, withholds all partial aggregate metrics and diagnostic controls from the public report, marks unfinished arenas `UNSCORED`, and returns **`HOLD`**.
3. **Version-Wide Single-Use Reservation & Sequential Release Authorization**:
   - Separate output root: `workflow/stage0_k0_v2/`.
   - Single version-wide custody lock across all worktrees and `$HOME` environments resolved from the authoritative OS passwd home (`pwd.getpwuid(os.getuid()).pw_dir` + `/.config/hegel_dual/stage0_k0_custody/v2.0/k0_v2_census_oneshot.lock`, NOT `$HOME` / `Path.home()`, NOT keyed by manifest digest — modifying the manifest or `$HOME` CANNOT mint a second `v2.0` execution!).
   - Production execution serializes custody-root coordination locking with independent authentication of the release authorization file, actual Tier-1 report file (`P0_COUNT = 0`, `P1_COUNT = 0`, `P2_COUNT = 0`, `VERDICT = APPROVE_FOR_TIER2_TURN6`, matching `git_head`, and OS verification that `tier1_audit_pid` has terminated), and actual Tier-2 ruling file (`K0_V2_PRODUCTION_CENSUS = GO` bound to the same `git_head` and `manifest_sha256`). Missing, contradicted, withdrawn, or mismatched authorization fails closed (`HOLD: RELEASE_AUTHORIZATION_REQUIRED`) without consuming the slot.
