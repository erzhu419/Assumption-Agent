# Milestone M1 — Pre-Registered Authentic Multi-Theorem Recertification Benchmark (`M14_M1`)

**Original v1 status**: PRE-REGISTERED BEFORE RUNNING ANY M1 COMPARATOR (`0` Live LLM Calls, `M14_ALLOW_LIVE_LLM=0`)
**Current protocol** — Amendment v1.1 below supersedes conflicting v1 language for the clean rerun.
**Branch / Base Commit**: `feat/hegel-2d-bprr` on top of G0-cleared commit `22a7e0cbd7d7ff3748462512ddc340d182b508da`
**Authoritative Contract**: `Hegel Machine/docs/architecture/M14_BPRR_2D_HYBRID_BLUEPRINT.md` (v2.1 §6.2 & §7) and `Hegel Machine/docs/architecture/M14_BPRR_2D_ROADMAP.md` (v2.1 §2 `G1`)
**Pinned Runtime**: `leanprover/lean4:v4.15.0` (`11651562caae`), `Lake 5.0.0-1165156`, `bubblewrap 0.6.1`, `mathlib4 @ 9837ca9d65d9de6fad1ef4381750ca688774e608` (read-only mount; `_m14_lean_env` never mutated).
**Frozen Integrity**: `0` bytes modified across all 66 frozen assets (`M14_MARCH_MANIFEST.json`) and all 20 G0-verified M0 deliverables (`22a7e0cbd`).
**Holdout Protection**: `0` bytes accessed from `ProofNet-v2 test` (`N = 186`), `PutnamBench-lean4 test` (`N = 130`), `Hegel-2D-Hybrid` sealed seeds `201–208` & `301–308`, or future `M3` sealed families.

---

## 1. Exhaustive Census of `mathlib4 v4.15.0` Commits (`ae96bfcfb2..9837ca9d65`)

All **21** commits in `ae96bfcfb2..9837ca9d65` whose parent and child both pin `leanprover/lean4:v4.15.0` were audited prior to running any comparator under the following **objective inclusion rule** for Population 1 (*Historical Evolution*):

> **Population 1 Inclusion Rule**: Multi-file (`>= 2` `.lean` files) mathematical commits (non-CI, non-tactic-meta, non-doc-only) that modify existing declarations (`decl_removed > 0`, excluding pure file-split refactors with identical declaration semantics) and whose both parent and child endpoints compile cleanly against pinned `leanprover/lean4:v4.15.0`.

| # | Parent -> Child | `.lean` Files | `decl(-/+)` | `imp` / `env` | PR & Subject | Pre-Registered Decision |
|---|---|---|---|---|---|---|
| 01 | `ae96bfcfb2 -> 29f9a66d62` | 1 | `-0 / +0` | `0 / 0` | `#20461` bump toolchain to v4.15.0 | EXCLUDED (toolchain bump) |
| 02 | `29f9a66d62 -> e71f6e9769` | 1 | `-0 / +5` | `0 / 0` | `#18954` lemmas about `LinearOrderedAddCommGroupWithTop` | EXCLUDED (single-file additive) |
| 03 | `e71f6e9769 -> a97b21ff86` | 1 | `-0 / +2` | `1 / 0` | `#19886` lemmas about moment generating functions | EXCLUDED (single-file additive) |
| 04 | `a97b21ff86 -> b56ba00ef2` | 4 | `-0 / +1` | `3 / 2` | `#20422` `cc` raises panic | EXCLUDED (tactic meta bugfix / additive) |
| 05 | `b56ba00ef2 -> c8e9d14233` | 1 | `-0 / +1` | `1 / 2` | `#20469` add `ContinuousMulEquiv.isHaarMeasure_map` | EXCLUDED (single-file additive) |
| 06 | `c8e9d14233 -> 9309505cf5` | 6 | `-15 / +15` | `12 / 6` | `#20427` split `Kernel/MeasurableIntegral` | EXCLUDED (pure file split) |
| 07 | `9309505cf5 -> e6514e003e` | 4 | `-8 / +8` | `7 / 10` | `#20405` split `AEEqOfIntegral` | EXCLUDED (pure file split) |
| 08 | `e6514e003e -> 8d47a00443` | 20 | `-0 / +0` | `0 / 31` | `#20376` `inherit_doc`s for notations | EXCLUDED (doc-only sweep) |
| **09** | **`8d47a00443 -> 464a3677e8`** | **7** | **`-13 / +15`** | **`4 / 7`** | **`#20242` Archimedean complete field uniqueness** | **INCLUDED (`H1_pr20242_archimedean`)** |
| 10 | `464a3677e8 -> 6d2cbb58e6` | 1 | `-0 / +0` | `0 / 1` | `#20441` empty set topological basis | EXCLUDED (single-file additive) |
| 11 | `6d2cbb58e6 -> 0061a577b4` | 2 | `-0 / +2` | `0 / 0` | `#20282` lemmas about profinite group | EXCLUDED (pure additive) |
| **12** | **`0061a577b4 -> a36b4f2f1d`** | **4** | **`-5 / +4`** | **`0 / 3`** | **`#14265` RingTheory/Generators algebra instance def** | **INCLUDED (`H2_pr14265_ring_generators`)** |
| 13 | `a36b4f2f1d -> 83411aa397` | 7 | `-0 / +7` | `3 / 4` | `#13480` add Lie's theorem | EXCLUDED (pure additive) |
| 14 | `83411aa397 -> 2c7a747a21` | 1 | `-0 / +1` | `1 / 0` | `#20190` polynomial derivative `(a^n)' = 0` | EXCLUDED (single-file additive) |
| 15 | `2c7a747a21 -> a0b2b5768e` | 1 | `-0 / +2` | `0 / 0` | `#20468` `(radical a).natDegree <= a.natDegree` | EXCLUDED (single-file additive) |
| 16 | `a0b2b5768e -> b43248be90` | 3 | `-0 / +4` | `4 / 0` | `#18195` more on `OrthogonalIdempotents` | EXCLUDED (pure additive) |
| **17** | **`b43248be90 -> 80fa5c2eaa`** | **2** | **`-1 / +2`** | **`0 / 2`** | **`#19888` `IsLeftCancelAdd Ordinal`** | **INCLUDED (`H3_pr19888_ordinal_cancel`)** |
| 18 | `80fa5c2eaa -> 1e25efce54` | 1 | `-0 / +0` | `0 / 0` | `#20473` `MonCat/Colimits` remove smallness | EXCLUDED (single-file variable edit) |
| 19 | `1e25efce54 -> d2a3986af5` | 6 | `-0 / +0` | `0 / 4` | `#20467` remove adaptation notes | EXCLUDED (comment/note sweep) |
| **20** | **`d2a3986af5 -> a5ae6711d1`** | **3** | **`-5 / +15`** | **`0 / 0`** | **`#20383` shorthand lemmas for L1 norm** | **INCLUDED (`H4_pr20383_lp_norm`)** |
| 21 | `a5ae6711d1 -> 9837ca9d65` | 0 | `-0 / +0` | `0 / 0` | `#20478` CI bot validates `lean-toolchain` | EXCLUDED (CI-only, 0 `.lean` files) |

This yields a **100% census (`4/4`)** of qualifying `v4.15.0` multi-file structural commits with zero subjective selection.

---

## 2. Three Strictly Separated Benchmark Populations (`12` Independent Source Streams) + `2` Separate Zero-Demand Controls

Populations are NEVER pooled into an unqualified natural failure rate; all metrics and CIs are reported both **per population (`N = 4` each)** and **overall (`N = 12` independent streams)**.

### Population 1 — Historical Evolution (`4` streams)
1. **`H1_pr20242_archimedean`** (`Mathlib.Algebra.Order.Archimedean.Basic`, `Ring.Abs`, `Field.Basic`, `CompleteField`, `Pow.Real`): Mixed edit with import reorganization + `instance : Archimedean ℚ` + `exists_rat_gt` proof change (**tests mandatory conservative fallback on E1**), followed by localized post-migration refinement on E2.
2. **`H2_pr14265_ring_generators`** (`Mathlib.RingTheory.Generators`, `Presentation`, `Kaehler`, `Smooth`): Real `attribute [instance]` + `@[simp] algebraMap_apply` `rfl` -> tactic proof change (`isRflTheorem` bit flip!) on E1, followed by localized downstream proof refinement on E2.
3. **`H3_pr19888_ordinal_cancel`** (`Mathlib.SetTheory.Ordinal.Arithmetic`, `Ordinal.FixedPoint`): Real `IsLeftCancelAdd Ordinal` instance introduction + helper switch (`add_left_cancel` -> `add_left_cancel_iff`) on E1, followed by localized downstream update on E2.
4. **`H4_pr20383_lp_norm`** (`Mathlib.Analysis.Normed.Lp.PiLp`, `ProdLp`, `Analysis.Matrix`): Pure localized refactor (`imp = 0`, `env = 0`) adding `L1` shorthand lemmas and switching `linfty_opNorm_def` + updating `prod_dist_eq_of_L2` while leaving sibling `L2` norms untouched, plus alternate-route clients across modules.

### Population 2 — Interventional Mutations (`4` Mathlib entry modules at `9837ca9d`, `5` local modules per intervention)
5. **`I1_number_theory_primes`** (`Mathlib.Data.Nat.Prime.Basic`): 5-module cone (`Base`, `Div`, `Coprime`, `Factor`, `Clients`); E1 localized proof refactor + same-type `def_data` body edit + helper switch `a -> b`; E2 targeted `Factor` edit with staggered high-value release.
6. **`I2_order_lattices`** (`Mathlib.Order.Lattice`): 5-module cone (`Partial`, `Bounds`, `Sup`, `Inf`, `Clients`); E1 localized `Sup` refactor + partial quarantine of a broken route with surviving alternate independent route; E2 staggered tight-deadline `Inf`/`Clients` demand.
7. **`I3_algebra_groups`** (`Mathlib.Algebra.Group.Basic`): 5-module cone (`Defs`, `Cancel`, `Conj`, `Comm`, `Clients`); E1 localized `Cancel` branch edit leaving `Conj`/`Comm` untouched + competing high-value vs low-value staggered deadlines; E2 localized `Conj` edit.
8. **`I4_combinatorics_finset`** (`Mathlib.Data.Finset.Basic`): 5-module cone (`Mem`, `Card`, `Union`, `Erase`, `Clients`); E1 localized `Erase` edit + `def_data` body edit; E2 tight-budget demand surge across `Union`/`Clients`.

### Population 3 — Constructed Boundary & Stress Controls (`4` streams, `4–5` modules each)
9. **`C1_disjoint_sparse`**: 5 disjoint modules (`Mod0..Mod4`); E1 edits 1 base lemma in `Mod0` (`>= 80%` of declarations unaffected); E2 edits 1 base lemma in `Mod1`.
10. **`C2_dense_diamond_demand`**: 4-module dense diamond DAG with competing high-value vs low-value staggered release/deadlines, alternate independent routes, and partial quarantine (quantifying greedy vs exact opportunity loss via `Exact_small_DAG_ref`).
11. **`C3_noop_del_env_andrec`**: 4-module soundness & edge-case battery exercising: genuine no-op edit, declaration deletion, `@[simp]` `isRflTheorem` bit flip, exact **`And.rec` Version A (`⟨True.intro, True.intro⟩`) vs Version B (`fun h => h`)** same-type proof-body edit on `∀ h : True ∧ True, obs (t h) = 0`, and instance-priority swap.
12. **`C4_cache_friendly_revert`**: 4-module `v1 -> v2 -> v1` reverting edit sequence (`E0 = v1 -> E1 = v2 -> E2 = v1`) testing content-addressed K-certificate cache hits AND testing proactive-work waste under churn (`Lazy_demand_only` vs `G_11_formal`).

### Separate Zero-Demand Cost & Safety Controls (`2` streams, strictly outside the 180-cell utility grid)
- **`Z1_zero_demand_churn`**: Active 4-module edit churn with `Q = ∅` (0 external queries).
- **`Z2_expired_deadline_churn`**: Active 4-module edit churn occurring strictly after all query deadlines (`t_ddl < t_E1`).

---

## 3. Grid Arithmetic & Nested Scale Contract

- **Grid**: `12` independent source streams × `3` nested active-query scales ($M \in \{16, 32, 64\}$) × `5` per-epoch verification budgets ($b \in \{2, 4, 8, 16, \infty\}$) = **`180` cells per comparator** (**`144` finite-budget cells + `36` unlimited-budget cells**).
- **Strict Nesting**: For every stream $s$, $Q_{16}(s) \subset Q_{32}(s) \subset Q_{64}(s)$ with identical declaration sources, module assignments, and query parameters on shared nodes. Full supporting closure sizes $|V_M(s)|$ are published separately alongside $M$.

---

## 4. Mandatory Comparators & Service Scope Separation (`Blueprint §6.2`)

| Service Class | Arms | Equal-Service & G1 Gate Contract |
|---|---|---|
| **Full-Grid Sound K-Service Arms (`7`)** | `M3_full_wipe`, `F_01_inc_coarse`, **`Flat-CAS`**, `F_01_inc_decl_fifo`, `F_01_inc_decl_priority`, **`Lazy_demand_only`**, **`G_11_formal`** | `0` unsafe publications ($A_b \subseteq R_K$ across all `180` cells via cold `m14_oracle.audit_finite_budget`) AND **`36/36` unlimited-budget manifest parity at both E1 and E2** ($A_\infty = R_K$ via `m14_oracle.audit_unlimited_drain`). |
| **Crossed Diagnostic Ablations (`3`, Sound K)** | `G_11_conservative_reuse`, `G_11_no_cas_history`, `G_11_no_quarantine` | Same K safety and completeness checks at both edits. Amendment v1.1 defines each contrast. |
| **Unsound Negative Control (`1`)** | `M0_unchecked_stale` | Type-digest-only reuse (`delta_theta = 0` skip on unchanged types); excluded from sound-arm pass gates; MUST expose real soundness faults caught by `m14_oracle`. |
| **B-Service Build References (`2`)** | `Lake_cold`, `Lake_warm` | Real pinned `lake 5.0.0-1165156` / Lean `4.15.0` builds in read-only `bwrap` over `_m14_lean_env/.lake/packages` on all `36` `(stream, scale)` multi-module projects and the two controls; audited separately for B-service correctness & timing. |
| **Exact Scheduling Reference (`1`)** | `Exact_small_DAG_ref` | Offline exact branch-and-bound / DP optimal scheduler on the declared small-DAG subset (`M = 16` / `|V_pending| <= 20`), quantifying greedy opportunity loss $\widetilde{U}_b^* - \widetilde{U}_b(\text{G\_11\_formal})$. |

### Anti-Handicapping Equal-Service Guarantees
- **`Flat-CAS`** receives **identical** safe K reuse rights, **identical** arm-local content-addressed replay cache (`v1 -> v2 -> v1`), **identical** conservative fallback, **identical** alternate routes & quarantine, and the **identical** ex-ante demand-aware priority scheduler as `G_11_formal`. The sole difference is full $O(|V|+|E|)$ manifest content-address scanning vs reverse-indexed closure traversal.
- **`Lazy_demand_only`** receives **identical** safe K reuse rights, arm-local CAS cache, reverse index, conservative fallback, alternate routes & quarantine, and demand-aware scheduling over **currently released unpaid unexpired queries** ($t_{\mathrm{rel}}(q) \le t_{\mathrm{now}} \le t_{\mathrm{ddl}}(q)$), omitting only proactive lookahead for unreleased future queries on finite budgets.
- Every `(cell, arm)` begins with an isolated arm-local cache (seeded only from that stream/scale's verified `E0` base state; zero cross-arm or cross-cell cache leakage).
- Within every cell, all K-arms run sequentially in a deterministic **Latin-square balanced permutation order**; a dedicated single-threaded (`workers = 1`) timing audit at $M = 64$ validates relative wall-clock ratios under zero multi-worker contention.

---

## 5. Measurement, Statistical Inference & Locked G1 Adverse/Null Policy

- **Verification Op**: `1` op = `1` attempted declaration check (counting failures, prerequisites, edits, fallbacks; blocked/unstarted jobs logged separately).
- **End-to-End Wall-Clock**: Reconstructed from isolated extraction and online execution through in-memory publication. Stages include `extract_sec`, `index_build_sec`, `invalidate_or_scan_sec`, `schedule_sec`, `lean_verify_sec`, `journal_sec`, and `total_e2e_sec`; reporting warm & cold medians, p95, CPU time, peak RSS, and preprocessing amortization. Cold `m14_oracle.reference_k` time is completely isolated.
- **Evaluated Curves**:
  1. Normalized delivered external value at fixed verification ops: $\widetilde{U}_b = U_b / \sum_{q \in \mathcal{Q}} v_q$.
  2. Normalized delivered external value at fixed wall-clock horizons $T \in \{2, 4, 8, 16\}\text{s}$.
  3. Verification ops and end-to-end wall-clock at matched utility thresholds ($u \in \{0.50, 0.75, 1.00\} \cdot \widetilde{U}_{\max}$).
- **Stream-Clustered Inference**: Within each independent source stream $s \in \{1, \dots, 12\}$, compute equal-weight mean $\bar{U}_s(a)$ across the `4` finite budgets × `3` nested scales (`12` repeated observations/stream). Report paired differences (`G_11_formal` vs `Flat-CAS`, `G_11_formal` vs `Lazy_demand_only`, plus all secondary/ablation contrasts) with paired $t$ 95% CIs ($df = N - 1$), deterministic `10,000`-resample stream-clustered bootstrap 95% CIs, exact $2^N$ sign-flip permutation p-values, and stream-level win/tie/loss counts both per population (`N = 4`) and overall (`N = 12`).
- **Locked G1 Adverse / Null Rule (`Blueprint §7`)**: Any loss, tie, null, or inconclusive outcome on the primary paired contrasts (`G_11_formal` vs `Flat-CAS` or `Lazy_demand_only`) keeps ALL live M2-B work strictly on **HOLD** pending an explicit documented scope ruling. No comparator substitution and no automatic live spend.

---

## 6. Amendment v1.1 — Tier-1 Part A audit, 2026-12-18

The Tier-1 Part A audit (`workflow/02_execution/48_codex_m1_g1_audit_part_a_report.md`) triggered this amendment after the original v1 run and **before the clean M1 rerun**. The v1 observations prompted these corrections. They cannot serve as v1.1 results. The census, query schedule, budgets, two primary controls, clustering and adverse/null rule remain fixed. The new campaign requires fresh checkpoints and evidence. M2-B stays on hold.

### Stored expressions, builds and publication

At E0, verify declarations in topological order and freeze each successful replay receipt's exact `m14-expr-v1:<decl_kind>:<payload>`. At each edit, only explicit non-deletion entries authorize new expressions. Keep an intentionally failing input for independent rejection. Retain all other expressions byte for byte. Both the cold oracle and every arm receive the same frozen stream. Only the source build and the normal scheduler apply the registered source quarantines. The oracle always sees the raw edit log.

Combined checking excludes source references to `M14Goal`, `M14Certificate`, `M14Claim`, `M14Tagged`, `M14Prefix`, `M14Conclusion` and `BprrV2`. C3's E0 default stores `c3_inst_1`. The E2 priority swap makes fresh source choose `c3_inst_0`. The B build can succeed while K replay reports `source_mismatch` and blocks the corresponding clients. The default remains eligible for an actual attempt. C4's explicit revert must reproduce the E0 expression.

Audit containment after every publication. Unlimited arms drain remaining ready work at **each** edit, with demand and completeness operations recorded separately. Audit exact artifact and route equality at E1 and E2 independently. A layout passes only if both pass. This requires 36/36 layouts per sound arm, including each of the three ablations.

### Provenance registry

`PROVENANCE_REGISTRY` and the inventory's `provenance_registry` bind the following origins, full Git revisions, module maps and interventions. **Level A** comprises the inventoried local read-only overlay builds of the raw multi-file parent and child revisions on Lean 4.15.0. Both endpoints passed for 4/4 historical commits. **Level B** measures monomorphic, universe-specialized projections of selected declarations, edits and module dependencies from those diffs over the pinned final Mathlib import closure. Local module splits, generated clients and E2 refinements are controlled benchmark choices. Level B measures no upstream build times. Its historical interpretation is limited to those projections.

| Stream | Level A parent → child | Level B projection |
|---|---|---|
| H1 | `8d47a00443 → 464a3677e8` | Archimedean.Basic and Ring.Abs feed Field.Basic, CompleteField and Pow.Real. E0 uses the explicit natural upper bound from `Nat.lt_floor_add_one` to avoid implicitly selecting the rational instance. E1 changes the imports, rational instance and `exists_rat_gt` proof. |
| H2 | `0061a577b4 → a36b4f2f1d` | Generators, Presentation, Kaehler.JacobiZariski and Smooth.StandardSmooth model the algebra projection registration and change from `rfl` to a proof using `algebraMap_apply`. |
| H3 | `b43248be90 → 80fa5c2eaa` | Ordinal.Arithmetic and FixedPoint supply the cancellation and natural-cast clients. E1 introduces the local `IsLeftCancelAdd` instance and switches helpers. |
| H4 | `d2a3986af5 → a5ae6711d1` | PiLp, ProdLp and Matrix supply the row norm, product distance and matrix clients. E0 expands the independent row proof with `PiLp.nnnorm_eq_sum ENNReal.one_ne_top`, `div_one`, `NNReal.rpow_one` and `Finset.sum_congr`. Only E1 introduces `h4_L1` via `PiLp.nnnorm_eq_of_L1`. |

The parent-purity regression reads all four local Git diffs and checks E0 declaration sources and stored terms, including serialized constants. It excludes child-only identifiers and guards against using the revised spellings early. Some upstream edits moved declarations or revised their proofs, including the rational instance and the product distance theorem. Their names alone do not establish that the theorem first appeared in the child.

The interventions use `mathlib4 @ 9837ca9d65d9de6fad1ef4381750ca688774e608`. Each entry import supplies a real ambient closure. The inventory gives defining files and line numbers, including laws imported transitively. The five local modules per stream, specialized statements, helper compositions, alternate routes and edits are constructed for this benchmark. No claim of verbatim upstream module boundaries or independent ambient libraries follows.

| Stream and entry module under `Mathlib/` | Extracted laws used in the projection | Controlled mutations |
|---|---|---|
| I1 · `Data/Nat/Prime/Basic.lean` | `Nat.Prime.dvd_mul`, `Nat.Prime.coprime_iff_not_dvd`, `mul_comm`, `dvd_mul_right` | `prime_offset` data body, `prime_split` helper switch and `prime_factor` proof |
| I2 · `Order/Lattice.lean` | `le_trans`, `inf_le_left`, `le_sup_left` | `lat_pick` data body, `lat_sup`, `lat_inf` proofs and alternate-route repair |
| I3 · `Algebra/Group/Basic.lean` | `inv_mul_cancel_left`, `mul_left_cancel`, `inv_mul_cancel_right`, `mul_pow` | `group_cancel` and `group_conj` proof edits |
| I4 · `Data/Finset/Basic.lean` | `Finset.mem_insert_self`, `Multiset.card_pos_iff_exists_mem`, `Finset.mem_erase`, `Finset.mem_union_left` | `fs_window` data body and `fs_erase`, `fs_union` proofs |

The pre-rerun regression checks exposed a further consequence of the stored-expression rule in I4. The original `fs_hit` proof infers `Finset.range n` at E0. Enlarging `fs_window` at E1 leaves that argument frozen. Both subsequent K worlds reject the old proof and block its clients even though fresh source still elaborates. No replacement or quarantine is introduced.

### Timing, accounting and reference subsets

* Phase 0a freezes expressions, verifies E0 and runs the independent cold references across oracle workers. All workers join before Phase 0b measures extraction sequentially with one worker across the 38 layouts. No oracle or comparator runs during those measurements. Each arm is charged the same layout's measured E1 and E2 extraction times. The isolated single-worker audit remeasures extraction before its permutation. Report reconstructed service time, with E0 preprocessing separate.
* `in_memory_publish_sec` measures manifest creation, delivery and trace recording. `journal_sec` is an identical compatibility alias counted once. Durable checkpoint persistence follows the cell outside the arm timers. Report worker process peak RSS separately from `lean_peak_rss_kb`, the maximum child-scoped peak across that arm's attempted verifications, zero for no attempts. Record child CPU via `wait4`. At epoch end, distinguish missing-prerequisite jobs (blocked), ready unattempted jobs (unstarted) and explicitly withheld jobs (quarantined).
* The strict exact reference requires M = 16 and `initial_e1_pending_count <= 20` after safe E0 reuse and quarantine, before scheduling. Report the expanded 48 finite M = 16 cases separately. The exact solver can only schedule oracle-valid declarations.
* `G_11_no_cas_history` disables only historical certificate restoration, preserving declaration-level invalidation, reverse indexing, quarantine and demand priority. `G_11_conservative_reuse` jointly adds module-level invalidation and disables historical restoration. Comparing these two isolates the incremental module invalidation effect without history. `G_11_no_quarantine` removes the supplied quarantine decisions only.

### Matched utility and release policy

For each control and finite pair define `common = min(U_treat, U_ctrl)` using attained normalized utility. For each fraction 0.50, 0.75 and 1.00, use the first publication in each arm's trace reaching `fraction × common` within absolute tolerance `1e-12`. Compare operations and reconstructed wall seconds at these crossings. The **conditional primary estimand** includes pairs with `common > 0`. Report `n_excluded` at each threshold. A missing positive crossing is incomplete evidence for both estimands. Report it in `n_missing_crossings` and `n_excluded`, omit that pair and fail offline checks.

The **complete-grid sensitivity estimand** adds every zero-common pair as an exact tie. Both arms reach target zero at `(ops = 0, e2e_sec = 0.0)`. Complete observations yield **144/144 finite pairs, 0 excluded** per control and threshold. Apply the same paired stream-level inference to both estimands, averaging included cells equally within stream. The sensitivity analysis cannot replace a primary contrast.

Before and after execution, verify the full 66-asset freeze, the blueprint and both roadmap copies, and all 20 G0 deliverables against `22a7e0cbd`. Any incomplete or failed offline checks force `HOLD_INCOMPLETE_OR_FAILED_OFFLINE_CHECKS`. Complete adverse or null evidence requires `HOLD_PENDING_SCOPE_RULING`. Even complete favorable evidence stays at `HOLD_PENDING_EXPLICIT_AUTHORIZATION`. No live calls are authorized.

---

## 7. Amendment v1.2 — Tier-1 v1.1 Part A audit, 2026-12-18

The [v1.1 Part A audit](../../../workflow/02_execution/54_codex_m1_v1_1_audit_part_a_report.md) identified two corrections required before the clean v1.2 campaign.

**P1-R01.** The implicit binder order of `PiLp.norm_eq_of_L2` changed between H4's parent and child. The E0 proof of `h4_norm_L2` is now `fun _ x => (PiLp.norm_eq_of_nat (p := 2) 2 rfl x).trans (Real.sqrt_eq_rpow _).symm`. On Lean 4.15.0 the regression requires byte-identical `m14-expr-v1` expressions on each historical parent overlay and pinned final Mathlib for **283/283** distinct E0 declarations (H1 69, H2 69, H3 68, H4 77).

**P2-R01.** Every sound unlimited record in the main grid, ablations, zero-demand controls and single-thread audit must satisfy `unlimited_oracle_pass == True`, `unlimited_missing_by_epoch[E1] == 0` and `unlimited_missing_by_epoch[E2] == 0`. Either missing key or a nonzero count fails parity, K and offline checks and forces `HOLD_INCOMPLETE_OR_FAILED_OFFLINE_CHECKS`.

Lock `m14_m1_benchmark_inventory_v1_2` before rerunning with fresh checkpoints and `m14_m1_evidence_v1_2` evidence. The grid, primary contrasts and adverse/null rule remain unchanged. M2-B stays on HOLD with `M14_ALLOW_LIVE_LLM=0`. Complete adverse or null results still require an explicit scope ruling.
