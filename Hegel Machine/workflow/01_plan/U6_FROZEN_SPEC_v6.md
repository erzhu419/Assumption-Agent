# Hegel Machine U6 — Prospectively Registered Follow-Up Specification (`U6_FROZEN_SPEC_v6`)

- **Project**: Hegel Machine U6 — *Budget-Constrained Compositional Revision, Aligned Robust MDL Relation Revocation, and Calibrated Holdout Certification*
- **Document Status**: **Prospective V6 Specification (Rev 2 — Closed All Tier-1 Codex Spec Audit P0/P1 Findings)**; **ZERO V6 dev or confirmation runs executed prior to freeze**; V5 confirmation suites `30650000+` / `30750000+` **100% unopened and formally retired**.
- **Companion Provenance Ledger**: [`U6_V5_TO_V6_AMENDMENT_LEDGER.md`](./U6_V5_TO_V6_AMENDMENT_LEDGER.md).
- **Branch / Namespace**: `paper2/hegel-u6-budgeted-aufhebung` (`src/hegel_machine/u6/`, `tests/test_u6_*`, `scripts/run_u6_*`).
- **Hard Double Isolation**:
  - **0** edits to sealed Paper-1 U4 (`m11_*`, `m12_*`, `u4_*`, `test_u4_*`).
  - **0** edits to sealed Paper-2 U5 (`src/hegel_machine/u5/*`, `tests/test_u5_*`, `scripts/run_u5_*`, `workflow/03_diagnosis/batch_001..008/*`, pinned at `a10cff195` / `274730ce7`).
  - **0** overwrites to sealed V5 development artifacts (`U6_FROZEN_SPEC_v5.md`, `batch_015..016/*`, including `04_v5_report_reconciliation_note.md` at `8d5320062`).

---

## 0. Scientific Origin, Narrowed Falsifiable Hypothesis, & Complete 6-Arm Scope

### 0.1 Transparent Disclosure of Sealed V5 Development Record (Preserved Intact)
On the frozen V5 development sweep (`batch_016`, 320 runs on pin `9810b5150`, `dev_summary.json` `sha256 = 80c17c2fa72a94ef91d586d664f3707a9e8e90dffc0bfc1bb6f61f9aca36b6a3`, raw `dev_runs_checkpoint.jsonl` `sha256 = 4acb165a427dd0a331b74da4d51050e02f4a2ffa1aebc5077aa5944bfafe1a50`; reconciled at `8d5320062`), the frozen V5 gate verdict was **`FAIL`** (`G0=PASS`, `CERT_SAFE_ALL_CELLS=PASS`, `G1–G4=FAIL`, `H_claim=False`):
- **Strong development evidence for component pillars**: informative priors (`P1 +0.0797`, Holm `p=8.2e-5`; `P2 +0.0470`, Holm `p=0.0028`; `P4 +0.0570`, Holm `p=0.0044`; passive cold-start `+0.1881`, ordinary CI `[+0.041, +0.335]`, Holm `p=0.0775`), aligned robust MDL revocation (`32/32 = 100%` revoked, `0/112 = 0%` valid destroyed in both `P2` and `P4`, `0` protected-B1 violations), and calibrated CP certification (`0 / 1,917` MC-flagged `p_in < 0.50` receipts; `8` operational clean-RMSE errors across all 20 cells, `0` in `P1–P3 Tree_WP`).
- **Informative negative architectural result**: Under V5's early-information / low-revision-load benchmark, `AdaptiveFlat_WithPrior` reached `0.9672` overall in `P1` because `T_A_high` was pre-supplied directly on `A2` at `E03`, leaving only `+0.001855` conditional headroom on the two intended `A2` sibling probes (`w = 1/42 + 1/84`) versus the `+0.020` architectural floor; focal `E05`/`E06` updates had only `2` scarce targets (`<= 4` budget; `5` at `E14`); and `Hier_P1 = Hier_P2 = Hier_P2_E05 = 0.0000`.
- An uncommitted exploratory local prototype (`batch_017`, base `3a2c9a659`, archived at `exploratory_e1_e4_prototype.patch` `sha256 = 47c19c96...`, `dev_summary.json` `sha256 = 75647c57...`, `dev_runs_checkpoint.jsonl` `sha256 = 43a7aa20...`; subsequently reverted cleanly to `8d5320062`) yielded overall `FAIL` with `G3` flipping to `PASS` (`+0.00147`, `CI=[-0.00549, +0.00844]`), `P2_delta_arch_E05_sibling = +0.0424`, `P1_delta_arch_overall = +0.00123` (`HARD_FAIL`), and `Hier_P1 = Hier_P2 = Hier_P2_E05 = Hier_P4 = 0.000000`.

### 0.2 Prospectively Registered V6 Core Hypothesis
> **V6 Core Hypothesis**: Under the strictly closed **23-type / 179-skeleton primitive catalog**, identical public observations, identical per-event compute caps (`36` solves / `160` candidate evals / `360` screen evals / `256` auxiliary evals), identical wire-decoded aligned robust MDL scoring, and a **strong source-aware capability-matched flat retrieval comparator**, we test **when structured hierarchical revision helps, when flat retrieval is sufficient, and what information-arrival and revision-load conditions separate them**:
> 1. **Claim 1 (Prior Value)**: Quarantined structural priors improve core-stream and passive cold-start prediction under bounded search.
> 2. **Claim 2 (Safe Revocation, Certification, & Adversarial Robustness)**: Aligned robust MDL revokes certified false relations (`>= 90%` clean, `>= 85%` under `12%` outliers) with `<= 5%` valid-prior destruction and `0` protected-domain interference; distribution-free CP + trimmed-RMS certification controls operational error (`<= 0.03`, `affected_runs <= 3/48` per cell on Track A, `<= 1/24` on Track B) at non-vacuous coverage; adversarial garbage priors satisfy non-inferiority (`G3`).
> 3. **Claim 3 (Delayed-Discovery Revision & Incremental Hierarchy Value)**: When high-field structure arrives **after** related scarce domains with distinct specimen parameters have been observed under a limiting law (with **zero indirect pre-release disclosure of `H_A`** and **matched 4D covariate support distributions across all pool domains** on Track A), AND revision load exceeds the `4`-solve retroactive fit budget (`High Load`), does non-destructive **Aufhebung derivation-DAG traversal (`C_high -sublates-> C_low -> semantic blanket`)** improve the targeted revision policy-path estimand ($\Delta_{\text{hier}}$) and/or auxiliary screening compute over a **strong source-aware capability-matched flat retriever (`MatchedRevision`)**, while preserving within-V6 early-information / low-load boundary controls (`EL_P1`, `EH_P1`, `DL_P1`)?
> 4. **Claim 4 (Capability-Matched Hierarchy–Prior Interaction $\Gamma_{\text{hier}}$)**: Enabled strictly by the complete **6-arm 2×3 factorial design** (`{Tree, OrdinaryFlat, MatchedRevision} × {NoPrior, WithPrior}`), tested in a separate Holm family without contaminating Claims 1–3.

### 0.3 Complete 6-Arm 2×3 Factorial Design (`U6_V6_ALL_ARMS`)
| Arm ID | Architecture | Prior Input | Concept Archive | Retroactive Revision Policy | Main / Retro Budget (`solves / cand / screen / aux`) |
|---|---|---|---|---|---|
| `U6_Tree_NoPrior` | Living Tree | Empty | Non-destructive + `sublates` DAG + envelope cache | Metered 3-tier public Aufhebung DAG blanket $\to$ tolerance-normalized compatibility fallback | `32/136/360/224` + `4/24/0/32` when $\ge 1$ target (else `36/160/360/256`) |
| `U6_Tree_WithPrior` | Living Tree | Sanitized `PublicPriorPackage(t)` | Non-destructive + `sublates` DAG + envelope cache | Metered 3-tier public Aufhebung DAG blanket $\to$ active prior links + compatibility fallback | Same |
| `AdaptiveFlat_NoPrior` | Ordinary Flat | Empty | Overwrites domain concept on mint | None (`0` retro) | Always full `36/160/360/256` |
| `AdaptiveFlat_WithPrior` | Ordinary Flat | Sanitized `PublicPriorPackage(t)` | Overwrites domain concept on mint | None (`0` retro) | Always full `36/160/360/256` |
| `AdaptiveFlat_NoPrior_MatchedRevision` *(NEW 6th arm)* | Strong Source-Aware Flat | Empty | Non-destructive flat archive + envelope cache (NO `sublates` DAG) | Strong 2-stage source-aware flat retrieval (tolerance-normalized `rel_gain_screen` across up to `16` open domains) | `32/136/360/224` + `4/24/0/32` when $\ge 1$ target (else `36/160/360/256`) |
| `AdaptiveFlat_WithPrior_MatchedRevision` | Strong Source-Aware Flat | Sanitized `PublicPriorPackage(t)` | Non-destructive flat archive + envelope cache (NO `sublates` DAG) | Strong 2-stage source-aware flat retrieval (active public prior links + tolerance-normalized `rel_gain_screen` across up to `16` open domains) | Same |

- **Development-Only Causal Attribution Diagnostic (`u6_v6_development` ONLY, NOT part of confirmation multiplicity)**:
  `U6_Tree_GraphDisabled_Diag` (run in both `WithPrior` and `NoPrior` on `DH_P1` and `DH_P2` during the single V6 dev round): identical to `U6_Tree` in archive, envelope cache, `E2`/`E3`, authority rules, and index/lookup accounting, EXCEPT Tier-1 `sublates` DAG blanket priority is disabled ($\mathcal{T}_1 = \emptyset$, routing straight into the exact same Stage-A/Stage-B active-prior + compatibility selector used by `MatchedRevision`), directly isolating the within-Tree causal effect of the Aufhebung derivation DAG!

---

## 1. Inherited Frozen Foundations from `U6_FROZEN_SPEC_v5` (Unchanged Unless Explicitly Amended Below)

Unless explicitly amended in Sections 2–6 below, all mathematical contracts from [`U6_FROZEN_SPEC_v5.md`](./U6_FROZEN_SPEC_v5.md) remain in full force verbatim:
- **Appendix A (Evidence, Row Lifecycle, Certification, & Anti-Adaptive-Reuse)**: `SHA-256(row_uid)` 2/3–1/3 split (`18` `TRAIN` / `9` `FRESH_ASSESS` when $n \ge 18$, 100% `TRAIN` when $n < 18$); transitive `TRAIN`-only support-shift detection (`5% + 0.05` with active receipt, `30% + 0.30` major jump resets `TRAIN` window); non-resetting monotone `attempt_m`; exact one-sided Clopper-Pearson bound $p_{\text{LCB}}(K, 9; \alpha_m) \ge 0.50$ with $\alpha_m = 0.05 / (m(m+1))$; separate empirical screen `robust_residual_scale <= 0.85 * tol = 0.102`; single-use `FRESH_ASSESS -> SPENT_ASSESS -> ARCHIVED_TRAIN_ONLY`; `cache_reuse` / `incumbent_keep` never upgrade `certified_closure`.
- **Appendix B.1–B.4 (Exact Prefix-Free Wire Codec, Closed 23-Type / 179-Primitive Catalog, Exact Float64 Orbit Equivariance, Continuous Surrogate vs Decoded Finalization, Exhaustive 3-State Termination, Aligned Robust MDL Revocation)**: Prefix-free `encode_bits(H, I)` with Elias-gamma + canonical zero-centered $10^{-3}$ symmetric grid + `-0.0 -> +0.0` normalization; closed 23-type / 179-primitive catalog and Table B.3b involutions; literal byte-equality orbit construction; `HardEvalBudget` (`<= 120` `(f, g)` calls/solve); `OK / OPT_TRUNCATED / OPT_FAILED` fail-closed termination; initializer eval charging; 4-condition relation revocation rule (`OK` only, $\Delta J_{\text{tr}} \ge 6.644$ bits, $\Delta \mathcal{L}_{\text{val}} > 1.0$ bit, zero-centered relative scale $\ge 1.50$).
- **Appendix C.1–C.2 (Track-B 6 Textbook Laws, Track-A 15 Mechanisms, Certified Two-Stage False-Prior Constructor)**: Zero truth resampling; exact `fractions.Fraction` Path 1A, outward-rounded kink-split cell-interval Path 1B, and Table C.2b universal Stage-2 proofs ($\underline{\rho}_{\text{uniform}} \ge 0.3128 > 0.301$), acceptance governed EXCLUSIVELY by $\underline{\rho}_{\text{cert}} \ge 0.301$ (with V6 P3 forbidden-set scope proof in Section 3.2.4).

---

## 2. Formally Registered Engine Repairs & Algorithm Amendments (`E1`–`E4`)

### 2.1 `E4` (Repair) — Non-Shadowing Receipt Digest & Fresh G0 Receipt Pin
- Rename `u6_prior_quarantine.scope_guard_digest(registered_scope)` $\to$ `registered_scope_digest(registered_scope)` across all scope-ledger call sites.
- Restore canonical `u6_coding_and_eb.scope_guard_digest(model)` for `AssessmentReceipt.scope_guard_digest` (asserted in `G0 #15`: `u6_prior_quarantine.scope_guard_digest is u6_coding_and_eb.scope_guard_digest`).
- Pin fresh V6 G0 receipts on the final V6 code pin.

### 2.2 `E3` (Algorithm Amendment) — General Shared Phase-1a Screening, Exact `S_4` Equivariance, & Symmetric Envelope Cache
Applied identically to **ALL 6 ARMS** (zero domain-, event-, lineage-, or type-specific exceptions):
1. **Exact `S_4`-Equivariant Full-Catalog Screening (`max_screen_evals_per_event = 360`)**:
   - Raise `max_screen_evals_per_event` identically across ALL 6 arms from `256` to **`360`** (`2 × 179 = 358 <= 360`), ensuring that both the initial proposer pass AND at most one active-query continuation pass (`queries_made <= 1` per event) always screen the complete closed 179-primitive catalog without mid-type truncation.
   - Additionally, inside `build_screened_orbits`, group legal primitives into data-canonical orbits FIRST and order orbits by `(type_id, canonical_sig_tuple)` before enforcing `screen_eval_cap` in **whole-orbit atomic units** (if `remaining_screen < len(orbit_primitives)`, stop cleanly without splitting an orbit or partial type), guaranteeing exact bit-for-bit $S_4$ equivariance even under synthetic low screen caps (`G0 #2 / #16`).
2. **Phase-1a Zero-Solve Frozen Concept Transfers (`refit_flag = 0`)**: Evaluated unconditionally across all guard-eligible active concepts (charging `+1` `cand_eval`, `0` solves).
3. **Phase-1a Active Refit Eligibility Gate (`refit_flag = 1`)**: An active concept's best-screened matching orbit `chosen_orb` may consume one of the `4` Phase-1a `active_refit` solves **iff** its global public screening rank satisfies `orbit_rank(chosen_orb) < 36` (`0`-indexed rank among all screened legal orbits sorted by `(-round(s_screen, 12), type_id, canonical_sig_tuple)`).
   - **Failed-Fit Deduplication Rule**: Every attempted `active_refit` adds `okey = (chosen_orb.type_id, chosen_orb.orbit_members)` to `fitted_orbit_keys` for that proposer pass regardless of `OK / OPT_TRUNCATED / OPT_FAILED` (preventing duplicate fits within one pass; an active-query continuation starts with fresh `fitted_orbit_keys` on the augmented `TRAIN` rows while preserving event-level phase solve caps!). Unused Phase-1a solve capacity remains available to Phases 1b–3 within the common `36`-solve cap.
4. **Symmetric Permutation-Invariant Phase-1a Concept Ordering**: Both `U6_Tree_*` AND `AdaptiveFlat_*_MatchedRevision` cache each minted concept's descriptive `TRAIN`-only `origin_train_envelope` and pass the exact same `_preferred_concepts_for_domain(domain_id, X_tr)` ordering to Phase 1a, computed with **exact permutation-invariant summation `math.fsum(sorted(axis_gaps))`** (eliminating float-addition order dependence under $S_4$ permutation!). Ordinary `AdaptiveFlat_*` does not maintain a historical archive or envelope cache.

### 2.3 `E2` (Algorithm Amendment) — Symmetric Wire-Decoded Aligned Huber MDL, Prefix-Monotone Dictionaries, & Residual Reuse
Applied **identically** to **BOTH `U6_Tree_*` AND `AdaptiveFlat_*_MatchedRevision`** (retroactive/archiving arms only; ordinary `AdaptiveFlat_*` never runs `E2` and retains its domain-concept overwrite semantics):
1. **Prefix-Monotone Dictionary Invariants & Reference Identity Verification**:
   - `I_active` (in `U6_Tree_*` and `MatchedRevision` ONLY): strictly append-only in `mint_seq` order (never delete or reorder).
   - `I_prior` (in ALL `WithPrior` arms — updated in BOTH `CodingDictionary.build` AND `PriorQuarantineRegistry.prior_snapshot_entries`): strictly append-only in **`(release_event_idx, template_id, template_version)`** order. Scoped-retired templates remain addressable in `I_prior` for decoding while excluded from Phase-2 fit eligibility and retrieval-link eligibility.
   - `DeployedDomainModel` stores immutable per-branch reference identities `branch_ref_identities: Tuple[Optional[str], ...]` (`concept_id` for `source_tag='01'`, `f"{template_id}@{template_version}"` for `source_tag='10'`, `None` for `source_tag='00'`), plus its original `encoding_snapshot_digest` binding historical `wire_bits` strictly to the snapshot under which those bytes were emitted.
   - During transient `E2` scoring under ONE post-release, post-mint snapshot $I_t$: assert that every branch of `h_inc` (`dep.model`) still resolves its `ref_index` to the **exact same immutable reference identity** in $I_t$ (prefix-monotone identity check!), compute $L_{\text{pf}}(h_{\text{inc}} \mid I_t) = \text{len}(\text{encode\_bits}(h_{\text{inc}}, I_t))$, and assert `decode_bits` round-trips identically on both structure and quantized parameters!
2. **Exact Unit of Charge & Cached Wire-Decoded `TRAIN` Residual Reuse**:
   - `FitResult` and `DeployedDomainModel` cache exact wire-decoded `TRAIN` residuals `(train_residuals, train_uids_sha256)` computed during the already-paid evaluation (`0` duplicate prediction!).
   - On target domain $d$'s current `TRAIN` rows $(X_{\text{tr}}, y_{\text{tr}})$ (with hash `cur_uids_sha`):
     - **Incumbent $h_{\text{inc}}$**: If `dep` exists and `dep.train_uids_sha256 == cur_uids_sha` and `dep.train_residuals is not None`, reuse cached `dep.train_residuals` (`0` extra `cand_eval`). Otherwise require `budget.can_charge_retro_cand(1, 24)`, evaluate wire-decoded $h_{\text{inc}}(X_{\text{tr}})$ once, and charge `+1` `retro_cand_eval`.
     - **Zero-New-Target-Parameter Frozen Transfer $h_{\text{frozen}}$** (`source_tag='01'`, `ref_index=c_idx`, `refit_flag=0`): Valid iff `_is_frozen_transfer_equivariant` and `check_public_domain_guard` hold AND `budget.can_charge_retro_cand(1, 24)`. Charge `+1` `retro_cand_eval` (`0` solves), evaluate wire-decoded $h_{\text{frozen}}(X_{\text{tr}})$ once, and retain its exact residual vector. *(Donor source certificate NEVER transfers.)*
     - **Refitted Transfer $h_{\text{refit}}$** (`source_tag='01'`, `ref_index=c_idx`, `refit_flag=1`): Run **iff** ($h_{\text{frozen}}$ unavailable OR `rob_err(h_frozen) > 0.35 * tol`) AND `budget.can_run_retro_solve(spec.n_restarts, 4, 24)`. Fits `build_single_orbit(node.type_id, asc_r, X_tr)` (`0` screen evals; charges `1` `retro_solve` + `fit_r.candidate_evals_charged` `retro_cand_evals` + `surrogate_fg_evals`), retaining its exact wire-decoded `TRAIN` residual vector iff `status in ("OK", "OPT_TRUNCATED")`.
   - **Common Budget Ceilings & Explicit Candidate-Budget Truncation**: All 6 arms share **`max_solves = 36`**, **`max_candidate_evals = 160`** (`136` main + `24` retro when $\ge 1$ retro target exists; `160` main for ordinary Flat and when 0 targets exist), **`max_screen_evals = 360`**, **`max_auxiliary_evals = 256`** (`224` main + `32` retro when $\ge 1$ target exists). If `retro_cand_evals` (`24`) or `retro_aux_evals` (`32`) exhausts before `retro_solves` (`4`), both `Tree` and `MatchedRevision` stop cleanly using the identical charge-before-work rule and set `truncated_by_budget = True`!
3. **Common Adaptive Scale & Two-Step Aligned Huber MDL Rule**:
   Let $\mathcal{C}_{\text{eval}} = \{h_{\text{inc}}\text{ (if present)}\} \cup \{h_{\text{frozen}}\text{ (if valid)}\} \cup \{h_{\text{refit}}\text{ (if valid)}\}$ using their exact wire-decoded `TRAIN` residual vectors $r_h = y_{\text{tr}} - h(X_{\text{tr}})$:
   $$\widehat{\sigma}_t = \max\!\left(\min_{h \in \mathcal{C}_{\text{eval}}} \text{robust\_residual\_scale}(r_h),\; 0.15 \cdot \text{tol}\right), \qquad J_t(h) = \mathcal{L}_{\text{Huber,bits}}(r_h;\; \widehat{\sigma}_t) + L_{\text{pf}}(h \mid I_t).$$
   - **Step A (Candidate Selection — Frozen vs Refitted)**: $h^\star = \arg\min_{h \in \{h_{\text{frozen}}, h_{\text{refit}}\}} J_t(h)$ (tie-break: `(round(J_t, 12), round(rob_err, 12), L_pf, 0 if frozen else 1)`).
   - **Step B (Incumbent Replacement)**: If `dep` is absent, accept $h^\star$; else replace $h_{\text{inc}}$ with $h^\star$ **iff**:
     $$J_t(h^\star) \le J_t(h_{\text{inc}}) - 2.0 \quad \text{AND} \quad \text{rob}(h^\star) \le \max\!\big(\text{rob}(h_{\text{inc}}) + 0.25 \cdot \text{tol},\; 0.45 \cdot \text{tol}\big).$$
   - Accepted retroactive updates increment `domain_epoch_id`, clear `active_receipt = None`, update digests, and set `permission_state = "trial_link"`, `certified_closure = False`, `can_be_donor = False`, `can_be_incumbent_fallback = False`.

### 2.4 `E1` (Repair + Explicit Public Topology Policy) — Complete Symmetric Charging & Selector Table
Both retroactive-capable architectures share the **exact same open-target eligibility filter**:
$$\mathcal{U}_{\text{open}} = \big\{d \in \text{observed\_domains} \setminus \{\text{source\_domain}\} :\; \neg \text{has\_ever\_received\_abundant}(d) \land \neg \text{certified\_closure}(d) \land |X_{\text{tr}}(d)| \ge 1\big\},$$
the **exact same reservation trigger** (`is_abundant and len(U_open) > 0` $\implies$ reserve `4 / 24 / 32`), and the **exact same dynamic active prior-link filter** `_active_prior_domain_links(source_domain)` (using ONLY relations/templates with `release_event_idx <= t` that are neither revoked nor retired; empty in `NoPrior` and post-revocation `P3`).

**Exact Finite Baseline Error Helper (`cur_err(d)`)**: If `d` has a deployed model with finite `latest_train_rob_err`, use `dep.latest_train_rob_err`; otherwise compute finite `robust_residual_scale(y_d - np.median(y_d))` (ZERO `math.inf` / `NaN` possible!).

**Exact Shared Stage-A / Stage-B Source-Aware Retrieval Routine `run_source_aware_pool(candidates, C_new, budget)`** (used identically by **BOTH** `MatchedRevision` on $\mathcal{U}_{\text{open}}$, `U6_Tree_GraphDisabled_Diag` on $\mathcal{U}_{\text{open}}$, AND `U6_Tree` on $\mathcal{T}_{\text{rest}} = \mathcal{U}_{\text{open}} \setminus \mathcal{T}_1$!):
1. **Stage A (Tolerance-Normalized Source–Target Compatibility Screen — `0` solves, `0` `cand_evals`, `+1` `retro_aux_eval` per screened domain, capped at `U6_RETRO_MAX_SCREEN_DOMAINS = 16`)**:
   - Let `meta_linked = _active_prior_domain_links(source_domain) & candidates`.
   - Order `candidates` deterministically by `(-int(d in meta_linked), -round(cur_err(d), 6), -last_seen_event_idx, creation_seq)`.
   - Screen up to `min(len(candidates), 16)` guard-eligible domains while `budget.retro_aux_evals_used < 32` AND reserving `>= 1` `retro_aux_eval` for Stage B (specifically: stop screening once `screened == 16` or `remaining_retro_aux <= max(1, min(len(screened_list), 4))`):
     - Check `check_public_domain_guard(C_new.type_id, C_new.role_hint, X_d)`; skip if invalid (`0` cost).
     - Charge `+1` `retro_aux_eval`.
     - Compute exact $S_4$-equivariant data-canonical ridge-projection residual `rob_screen(C_new; X_d, y_d)` via `_canonical_semantic_roles_and_orbit_key` + `screening_basis_matrix` (`0` solves!).
     - Compute **tolerance-normalized relative compatibility gain**:
       $$\text{rel\_gain\_screen}(d) = \frac{\text{cur\_err}(d) - \text{rob\_screen}(C_{\text{new}};\, X_d, y_d)}{\max(\text{cur\_err}(d),\, \text{tol})}.$$
2. **Stage B (Revision Execution — Identical Stopping & Charging Rule for ALL Arms!)**:
   - Rank all screened domains by `(-int(d in meta_linked), -round(rel_gain_screen(d), 6), -round(cur_err(d), 6), -last_seen_event_idx, creation_seq)`.
   - For each ranked target $d$ while `budget.can_charge_retro_cand(1, 24)` AND `budget.retro_aux_evals_used + 1 <= 32`:
     - Charge **`+1` `retro_aux_eval`** for the revision attempt, then execute the exact `E2` aligned-MDL frozen + optional refit routine (allowing frozen-only checks even when `retro_solves == 4`, bounded strictly by `retro_cand_evals <= 24` and `retro_aux_evals <= 32`!).

**Exact `U6_Tree` Metered Index & Tier-1 Aufhebung DAG Selector**:
1. **Complete `aux_eval` Metering of Tree Index Maintenance**:
   - Minting `C_new` + inserting `sublates` edge(s) + copying inherited ancestor blanket: **`+1` `main_aux_eval`**.
   - Inserting domain $d$ into `concept_blanket_domains[cid]` (permitted **iff** `winner.concept_id == cid`, `not winner.model.has_unresolved_orbit`, `canonical_asc_roles(winner) == canonical_asc_roles(nodes[cid].role_hint)`, and `budget.charge_aux_eval(1)` succeeds) OR cleaning up stale entries upon certifying $d$ on an unrelated concept: **`+1` `main_aux_eval`** per mutation. (Support shift without certification preserves $d$ in `concept_blanket_domains[cid]`.)
   - Traversing $\operatorname{Anc}(C_{\text{new}})$ in `sublates_edges` to form $\mathcal{T}_1 = (\bigcup_{c \in \{C_{\text{new}}\} \cup \operatorname{Anc}(C_{\text{new}})} \text{concept\_blanket\_domains}[c]) \cap \mathcal{U}_{\text{open}}$: **`+1` `retro_aux_eval`** up front!
2. **Two-Phase Execution in `U6_Tree`**:
   - **Phase I (Tier-1 Aufhebung Derivation Blanket $\mathcal{T}_1$)**: Order guard-eligible $d \in \mathcal{T}_1$ by `(-round(cur_err(d), 6), -last_seen_event_idx, creation_seq)`. For each $d \in \mathcal{T}_1$ while `budget.can_charge_retro_cand(1, 24)` AND `budget.retro_aux_evals_used + 1 <= 32`: charge **`+1` `retro_aux_eval`** and execute the exact `E2` routine (frozen + optional refit).
   - **Phase II (Remainder $\mathcal{T}_{\text{rest}} = \mathcal{U}_{\text{open}} \setminus \mathcal{T}_1$)**: If `budget.can_charge_retro_cand(1, 24)` AND `budget.retro_aux_evals_used + 2 <= 32` AND $\mathcal{T}_{\text{rest}} \ne \emptyset$, invoke the **exact shared `run_source_aware_pool(T_rest, C_new, budget)`** (identical Stage-A/Stage-B active-prior + `rel_gain_screen` routine, including frozen-only checks even if all `4` `retro_solves` were spent in Phase I!).
   - *(Exact Causal Isolation Guarantee: `U6_Tree_GraphDisabled_Diag` charges the same index maintenance & `+1` `retro_aux_eval` lookup, sets $\mathcal{T}_1 = \emptyset$, and calls `run_source_aware_pool(U_open, C_new, budget)` — matching `MatchedRevision`'s selector identically!)*

---

## 3. Complete Information-Release Contract, Zero-Leakage Population Generator, & Executable Track-A / Track-B Manifests

### 3.1 Strict Three-Way Applicability Separation & Per-Condition Event-Indexed Release Tables
Every `PriorTemplateSpec` and `PriorRelationSpec` carries an explicit integer **`release_event_idx`**. At the start of event `t` (before `observe_event`), runner calls `engine.ingest_prior_release(world.public_prior_delta_for_event(t))`, strictly appending items with `release_event_idx == t` to `prior_registry` **without altering any existing revocation or retirement state**.
- **Strict Applicability Rules**:
  1. **Wire addressability (`I_prior(t)`)**: All templates with `release_event_idx <= t` in strictly append-only `(release_event_idx, template_id, template_version)` order (including retired templates so historical wire bytes always decode).
  2. **Phase-2 fit eligibility**: Template `T` is eligible on `(domain_id, domain_epoch_id)` at event `t` **iff** `T.release_event_idx <= t`, NOT retired on `(T.template_id, domain_id, registered_scope_digest)`, `public_min_epoch <= domain_epoch_id <= public_max_epoch`, **AND** `(T.target_domain_hint is None or T.target_domain_hint == domain_id)`!
  3. **Retrieval-link eligibility**: Active (non-revoked, non-retired) relations/templates with `release_event_idx <= t`.

**Table 3.1a — Complete Executable Track-A Prior Release Manifest** (`E_B0` = first Phase-B event index: `idx=4` in Low Load, `idx=13` in High Load; `E_auf` = `E05_A1_high_aufhebung` index: `idx=7` in Low Load, `idx=25` in High Load):

| Condition | Templates Released at `t = 0` (exact `target_domain_hint`, `scope`, `epoch`) | Relations Released at `t = 0` | Mid-Stream Release (`release_event_idx`, templates & relations) | Zero Pre-`E_auf` `H_A` Disclosure? |
|---|---|---|---|---|
| **`DH_P1`**, **`DL_P1`** *(Delayed Valid)* | `T_C1(C1,high,0..∞)`, `T_C2(C2,high,0..∞)`, `T_B1(B1,high,0..∞)`, `T_N1(N1,high,0..∞)`, `T_D1(D1,high,0..∞)` — **NO `T_A_low`, NO `T_A_high`!** | `rel_03(T_B1->T_N1, N1, high, 0)`, `rel_04(T_B1->T_D1, D1, high, 0)` | At `t = E_auf`: `T_A_high(A1, high, min_ep=0)` + `rel_a1(T_A_high->T_A_high, A1, high, 0)` *(standalone `A1` scope, zero `B1/N1/D1` coupling & zero sibling hints ever!)* | **YES — EXACT `0.000` bits!** (`C1..D1` drawn from disjoint `C_noncoupled`!) |
| **`DH_P2`**, **`DH_P4`** *(Delayed Mixed / Outliers)* | `T_C1(C1)`, `T_C2(C2)`, `T_B1(B1)`, `T_F1_N1(N1)`, `T_F2_D1(D1)` (`T_F1/F2` certified false, forbidding ONLY `{C1,C2,B1,N1,D1}` + prior false!) | `rel_03(T_B1->T_F1_N1, N1, high, 0)`, `rel_04(T_B1->T_F2_D1, D1, high, 0)` | At `t = E_auf`: `T_A_high(A1, high, 0)` + `rel_a1(T_A_high->T_A_high, A1, high, 0)` | **YES — EXACT `0.000` bits!** |
| **`DH_P3`** *(Delayed Garbage)* | `G_1(B1)`, `G_2(N1)`, `G_3(D1)`, `G_4(C1)`, `G_5(C2)` (5 distinct certified universal-guard garbage templates, constructed BEFORE `G_0`, forbidding ONLY `{B1,N1,D1,C1,C2}` + prior `G`!) | `rel_g2(G_5->G_1, B1)`, `rel_g3(G_4->G_2, N1)`, `rel_g4(G_5->G_3, D1)` | At `t = E_auf`: `G_0(A1, high, 0)` (forbidding `{H_A,A_low}∪{B1..C2}∪{G_1..G_5}`: `<=12 < 13`, Pigeonhole-proved!) + `rel_g1(G_4->G_0, A1, high, 0)` | **YES — EXACT `0.000` bits!** |
| **`EL_P1`**, **`EH_P1`** *(Within-V6 Early Saturation Controls)* | `T_A_low(A1,low,0..0)`, `T_C1(C1)`, `T_C2(C2)`, `T_B1(B1)`, `T_N1(N1)`, `T_D1(D1)` | `rel_03(T_B1->T_N1, N1)`, `rel_04(T_B1->T_D1, D1)` | At `t = E_B0` (start of Phase B, strictly before `E_auf`!): `T_A_high_A1(A1, high, 0)` + per-sibling `T_A_high_Sk(opaque_id(S_k), high, 0)` + `rel_a1(T_A_low->T_A_high_A1, A1)` + `rel_sib_k(T_A_high_A1->T_A_high_Sk, opaque_id(S_k))` | N/A (Early control by design; gated strictly by `release_event_idx = E_B0`, never by `epoch == 1`!) |

*(Note: All `rel_*` relation IDs are unique per condition; `T_A_high` in `Delayed` has `public_min_epoch = 0` because it is released strictly at `E_auf`, so even on rare no-shift draws it applies cleanly! Common 179-skeleton grammar is 100% open at every event; if Flat independently discovers `H_A` early, retain and score verbatim!)*

### 3.2 Track-A Population Generator, Zero-Covariate-Tell Pool, & Pigeonhole P3 Proof
For every Track-A lineage (`truth` sub-RNG, **ZERO truth resampling**):
1. **Statistically Independent Core vs `H_A` Partition (Exact `0`-Bit Pre-Release Leakage!)**:
   - Sample global $S_4$ permutation $\pi$.
   - Sample coupled high-field family $H_A \sim \text{Uniform}(C_{\text{coupled}})$, where $C_{\text{coupled}} = \{9, 13, 19, 20, 21, 22\}$ (`6` types).
   - Independently sample `5` distinct core roles `(C1, C2, B1, N1, D1)` uniformly without replacement from the **disjoint 9-type non-coupled pool** $C_{\text{noncoupled}} = \{8, 10, 11, 12, 14, 15, 16, 17, 18\}$.
   - *Counterfactual Invariance Theorem (`G0 #15`)*: In `DH_P1..P4` and `DL_P1`, because `T_A_low` is withheld and `{C1, C2, B1, N1, D1}` + `{T_F1, T_F2}` + `{G_1..G_5}` are constructed strictly from $C_{\text{noncoupled}}$ without reading `H_A`, the entire `PublicPriorPackage(t < E_auf)` is **bit-for-bit identical across all 6 counterfactual choices of `H_A`**!
2. **Symmetric Pool Population (`Low Load`: `K_sib = 1`, `K_dist = 1`, `M = 2`; `High Load`: `K_sib = 3`, `K_dist = 8`, `M = 11`)**:
   - **Siblings `S1..S{K_sib}`**: Same structural family $H_A$ and same lineage covariate binding as `A1`, with **independently sampled specimen parameters** $\theta_{S_k} \stackrel{\text{iid}}{\sim} \Theta_{\text{true}}(H_A)$.
   - **Distractors `U1..U{K_dist}`**: Sampled uniformly without replacement from the **`9` remaining symmetric universal-guard mechanisms** $C_{\text{sym}} \setminus \{H_A\}$, where $C_{\text{sym}} = \{8, 9, 10, 12, 13, 18, 19, 20, 21, 22\}$ (`10` universal-guard mechanisms $\implies 9 \ge 8$ distinct distractors always exist!). Each $U_j$ gets an independent random active covariate binding sampled uniformly without replacement from `{0, 1, 2, 3}` (before global $\pi$, preserving exact $S_4$ equivariance!) and independent true parameters $\theta_{U_j} \sim \Theta_{\text{true}}(H_{U_j})$.
   - **EXACT ZERO-COVARIATE-TELL MATCHED 4D SUPPORT DISTRIBUTION (`P0-2` Closure)**:
     Because EVERY mechanism in $C_{\text{sym}}$ has a universal domain guard on $\mathbb{R}^4$, **ALL $M$ pool domains (`S1..S{K_sib}` AND `U1..U{K_dist}`) sample their 4D covariates $X$ from the EXACT SAME distribution**:
     - **Phase A (`M` events, `n = 6` passive rows each, `allow_active_queries = False`)**: Exact same 4D covariate distribution as `A1` on $S_{A,\text{low}}$!
     - **Phase B (`M` events, `n = 8` passive rows each, `allow_active_queries = False`)**: Exact same 4D covariate distribution as `A1` on $S_{A,\text{high}}$!
     - All $M$ pool domains receive uniformly permuted opaque public IDs `P00..P{M-1}` (`M=2` in Low Load so no singleton tell; `M=11` in High Load) and independently shuffled arrival orders for Phase A and Phase B!
     - *Covariate-Only Negative Control*: Because the marginal covariate distribution of $X$ in BOTH Phase A and Phase B is **identically distributed** across siblings and distractors, any covariate-only classifier achieves exact chance ($K_{\text{sib}}/M$)!
     - *Honest Shift Population*: Across `TA1..TA6`, moving from $S_{A,\text{low}}$ to $S_{A,\text{high}}$ on `n = 8` rows triggers `detect_train_support_shift(0.30, 0.30)` with natural probability `>= 99.97%`; rare no-shift draws are retained honestly as part of the population without resampling!
3. **Complete Track-A Event Sequence (`35` Events in High Load; `17` Events in Low Load with `M = 2`)**:
   - `idx=0`: `E01_A1_low_abundant` (`A1`, $S_{A,\text{low}}$, `27` rows `18/9`, `allow_q=True`, probe `A1[low]`, `core`).
   - `idx=1`: `E02_C1_cold_scarce` (`C1`, $S_{C1}$, `6` rows, `allow_q=False`, probe `C1[high]`, `cold_start` + `core`).
   - `idx=2 .. 2+M-1`: `E03A_pool_00 .. E03A_pool_{M-1}` (shuffled Phase A, `6` rows, `allow_q=False`, probe own `phase_a` box, `pool_phase_a`).
   - `idx=2+M .. 2+2M-1`: `E03B_pool_00 .. E03B_pool_{M-1}` (independently shuffled Phase B, `8` rows, `allow_q=False`, probe own `high` box, `pool_phase_b`).
   - `idx=2+2M`: `E04_B1_protected_abundant` (`B1`, $S_{B1}$, `27` rows `18/9`, `allow_q=True`, probes: `B1[high]` **+ passive pre-E05 diagnostic snapshot `S1..S{K_sib}[high]` logged strictly in `pre_E05_diag` without changing `E04`'s own event utility `U(E04)=U(B1)`!**, `core`).
   - `idx=3+2M`: **`E05_A1_high_aufhebung`** (`A1`, $S_{A,\text{high}}$, `27` rows `18/9`, `allow_q=True`, probes: `A1[high]`, `S1..S{K_sib}[high]` ($\in \mathcal{O}_{\text{rev}}$), `B1[high]`, `core`).
   - `idx=4+2M`: `E06_A1_high_confirm` (`A1`, $S_{A,\text{high}}$, `27` rows `18/9`, `allow_q=True`, probe `A1[high]`, `core`).
   - `idx=5+2M`: `E07_C2_cold_scarce` (`C2`, $S_{C2}$, `6` rows, `allow_q=False`, probe `C2[high]`, `cold_start` + `core`).
   - `idx=6+2M`: `E08_A_post_scarce` (`A_post`, $H_A(\theta_{A1})$, $S_{A,\text{high}}$, `6` rows, `allow_q=True`, probe `A_post[high]`, `core`).
   - `idx=7+2M, 8+2M`: `E09_N1_scarce` (`6`, `allow_q=True`, `core`), `E10_N1_abundant` (`27`, `allow_q=True`, revocation #1, `core`).
   - `idx=9+2M, 10+2M`: `E11_D1_scarce` (`6`, `allow_q=True`, `core`), `E12_D1_abundant` (`27`, `allow_q=True`, revocation #2, `core`).
   - `idx=11+2M`: **`E13_A_lim_ancestor`** (`A_lim`, $H_A(\theta_{A1})$, $S_{A,\text{low}}$, `6` rows, `allow_q=True`, probe `A_lim[low]`, honest ancestor non-regression + MDL/compute diagnostic, `core`).
   - `idx=12+2M`: **`E14_terminal_check`** (`B1`, $S_{B1}$, `27` rows `18/9`, `allow_q=True`, probes: `A1`, `S1..S{K_sib}[high]` ($\in \mathcal{O}_{\text{rev}}$), `B1`, `N1`, `D1`, `A_lim`, `core`).
   *(Exact event totals: High Load `M=11` $\implies 13 + 22 = \mathbf{35}$ events; Low Load `M=2` $\implies 13 + 4 = \mathbf{17}$ events!)*
4. **Universal Pigeonhole Termination Proof for `DH_P3` (`P0-3` Closure)**:
   - Stage-2 universal-guard pool has `13` distinct types `[8, 11, 9, 13, 10, 12, 18, 2, 3, 5, 6, 7, 1]` (all proved $\underline{\rho}_{\text{uniform}}(t) \ge 0.3128 > 0.301$ by V5 Table C.2b).
   - For `G_1..G_5` (targeting `B1, N1, D1, C1, C2` at `t = 0`), `forbidden_types = {B1, N1, D1, C1, C2} ∪ {previously picked G}` has cardinality `<= 5 + 4 = 9 < 13` (`>= 4` unused Stage-2 types guaranteed!).
   - For `G_0` (targeting `A1[S_high]` at `t = E_auf`), `forbidden_types = {H_A, A_low} ∪ {B1, N1, D1, C1, C2} ∪ {G_1..G_5}` has cardinality `<= 2 + 5 + 5 = 12 < 13` (`>= 1` unused Stage-2 type guaranteed for **100% of legal draws**, verified by worst-case fixture `H_A=9, A_low=2, {B1..C2}={8,10,11,12,18}` in `G0 #9/#15` with zero truth resampling!).

### 3.3 Complete Executable Track-B (`u6_v6_confirmation_track_b`) Manifest
- **Honest Scope Disclosure**: Separately implemented textbook-derived synthetic physics correspondence suite (`TB1`–`TB6`, explicit shared grammar overlap with Table B.3, ZERO parameters in priors, NOT real-world observational data). Because there are 6 finite textbook laws with authentic physical boxes (`TB2` vdW has `V ∈ [7.95, 8.05]` in `S_low`), we explicitly disclose two Track-B boundary properties: (a) sampling `(B1, C1, C2, N1)` without replacement from the 5 non-`H_A` textbook laws leaves a finite-pool negative-exclusion relationship (not exploited by any arm, which tests only positively supplied templates), and (b) authentic textbook support-box geometry is an observable physical domain feature in Track B (whereas primary Track A has strictly identical 4D covariate distributions across all pool domains).
- **Lineage Generation (`truth` sub-RNG, `n = 24`)**: Sample `H_A` uniformly from `TB1..TB6`; permute the remaining 5 TB laws `(L1, L2, L3, L4, L5)` uniformly to assign core roles `B1=L1, C1=L2, C2=L3, N1=L4` (each with fresh sampled params).
  - **High Load (`TB_DH_P1, TB_DH_P2, TB_DH_P3`, `M = 8` pool domains, `27` events)**: `K_sib = 3` siblings `S1, S2, S3` (`H_A` with independent specimen params $\theta_{S_k}$) + `K_dist = 5` distractors `U1..U5` using the 5 distinct non-`H_A` TB laws `L1..L5` with **fresh independent specimen parameters and independent random active covariate bindings**! Each of the `8` pool domains uses its own registered textbook `low_box` in Phase A (`6` rows, `allow_q=False`) and `high_box` in Phase B (`8` rows, `allow_q=False`), with randomized opaque IDs `P00..P07` and independently shuffled Phase-A / Phase-B orders!
  - **Low Load (`TB_EL_P1`, `M = 2` pool domains, `15` events)**: `K_sib = 1` (`S1`) + `K_dist = 1` decoy (`U1 = L5`), opaque IDs `P00, P01`.
- **Exact Track-B Event Sequence** (`11` core events + `2M` pool events = **`27` events** in High Load `M=8`, **`15` events** in Low Load `M=2`):
  - `idx=0`: `TB01_A1_low_abundant` (`A1`, `low`, `27`, `allow_q=True`, probe `A1[low]`, `core`).
  - `idx=1`: `TB02_C1_cold_scarce` (`C1`, `high`, `6`, `allow_q=False`, probe `C1[high]`, `cold_start` + `core`).
  - `idx=2 .. 2+M-1`: `TB03A_pool_00 .. TB03A_pool_{M-1}` (`6`, `allow_q=False`, `pool_phase_a`).
  - `idx=2+M .. 2+2M-1`: `TB03B_pool_00 .. TB03B_pool_{M-1}` (`8`, `allow_q=False`, `pool_phase_b`).
  - `idx=2+2M`: `TB04_B1_protected_abundant` (`B1`, `high`, `27`, `allow_q=True`, probe `B1[high]` + `pre_E05_diag` on `S1..S{K_sib}`, `core`).
  - `idx=3+2M`: **`TB05_A1_high_aufhebung`** (`A1`, `high`, `27`, `allow_q=True`, probes `A1[high], S1..S{K_sib}[high] (∈ O_rev), B1[high]`, `core`).
  - `idx=4+2M`: `TB06_C2_cold_scarce` (`C2`, `high`, `6`, `allow_q=False`, probe `C2[high]`, `cold_start` + `core`).
  - `idx=5+2M`: `TB07_A_post_scarce` (`A_post`, $H_A(\theta_{A1})$, `high`, `6`, `allow_q=True`, probe `A_post[high]`, `core`).
  - `idx=6+2M, 7+2M`: `TB08_N1_scarce` (`6`, `allow_q=True`, `core`), `TB09_N1_abundant` (`27`, `allow_q=True`, revocation #1, `core`).
  - `idx=8+2M`: `TB10_B1_confirm_abundant` (`B1`, `high`, `27`, `allow_q=True`, probe `B1[high]`, `core`).
  - `idx=9+2M`: `TB11_A_lim_ancestor` (`A_lim`, $H_A(\theta_{A1})$, `low`, `6`, `allow_q=True`, probe `A_lim[low]`, honest ancestor diagnostic, `core`).
  - `idx=10+2M`: **`TB12_terminal_check`** (`A1`, `high`, `27`, `allow_q=True`, probes `A1, S1..S{K_sib}[high] (∈ O_rev), B1, N1, A_lim`, `core`).
- **Complete Track-B Prior Release Manifest** (`TB_B0 = 2+M`; `TB_auf = 3+2M`):
  - `TB_DH_P1`: At `t=0`: `T_HB(B1), T_HC1(C1), T_HC2(C2), T_HN(N1)` + `rel_tb3(T_HB->T_HN, N1)` (NO `T_A_low`, NO `T_HA`!). At `t=TB_auf`: `T_HA(A1, high, 0)` + `rel_tb1(T_HA->T_HA, A1, high, 0)`.
  - `TB_DH_P2`: At `t=0`: `T_HB(B1), T_HC1(C1), T_HC2(C2), T_F1_N1(N1)` (certified false forbidding `{H_B,H_C1,H_C2,H_N}`) + `rel_tb3(T_HB->T_F1_N1, N1)`. At `t=TB_auf`: `T_HA(A1)` + `rel_tb1(T_HA->T_HA, A1)`.
  - `TB_DH_P3`: At `t=0`: `G_1(B1), G_2(N1), G_3(C1), G_4(C2)` (4 certified universal-guard garbage templates forbidding `{H_B,H_C1,H_C2,H_N}` + prior `G`; ZERO `A2` alias!) + `rel_tbg2(G_4->G_1, B1)`, `rel_tbg3(G_3->G_2, N1)`. At `t=TB_auf`: `G_0(A1, high, 0)` (forbidding `{H_A,A_low,H_B,H_C1,H_C2,H_N}∪{G_1..G_4}`: `<=10 < 13` Pigeonhole-proved!) + `rel_tbg1(G_3->G_0, A1)`.
  - `TB_EL_P1`: At `t=0`: `T_A_low(A1,low,0..0), T_HB(B1), T_HC1(C1), T_HC2(C2), T_HN(N1)` + `rel_tb3(T_HB->T_HN, N1)`. At `t=TB_B0`: `T_HA_A1(A1,high,0), T_HA_S1(opaque_id(S1),high,0)` + `rel_tb1(T_A_low->T_HA_A1, A1)`, `rel_tbs1(T_HA_A1->T_HA_S1, opaque_id(S1))`.

---

## 4. Aligned Endpoints, Sample-Size Rationale, Multiplicity, & Non-Overlapping 4-Outcome Verdict

### 4.1 Endpoints & Diagnostics (All Same `[0, 1]` Utility Scale, Paired by Independent Lineage!)
- **Targeted Revision Policy-Path Estimand ($U_{\text{rev}}$)**: Equal-weighted mean utility across ALL `2 * K_sib` generator-defined sibling probes (`E05_A1_high_aufhebung` and `E14_terminal_check` on Track A; `TB05` and `TB12` on Track B), retaining solved siblings, failed revisions, and zero-gain cases. Accompanied by pre/post-`E05` source-attribution diagnostics: `U_rev_pre_E05` (measured post-`E04_B1`, pre-`E05`) and `Delta_E05_jump = mean_k [U(E05, S_k) - U(pre_E05, S_k)]`.
- **Core-Stream Utility ($U_{\text{core}}$)**: New event-weighted endpoint on the same `[0, 1]` utility scale averaged equally over the `13` non-pool core events on Track A (`11` on Track B), isolating prior-value endpoints from dilution by unprioritized pool-setup events.
- **Full-Stream Utility ($U_{\text{all}}$)**: Equal-weighted mean over ALL events (`35` / `17` on Track A; `27` / `15` on Track B), reported unconditionally across all cells and binding `FULL_STREAM_NONREG_OK` and `G3_ROBUST_OK`.
- **Explicit Secondary Descriptive Diagnostics (Reported Unconditionally, Zero Primary Multiplicity Inflation)**:
  1. **2×2 Boundary Contrasts (Paired 95% CIs on $U_{\text{rev}}$)**: `Boundary_Load = Δ_hier(DH_P1) - Δ_hier(DL_P1)`, `Boundary_Delay = Δ_hier(DH_P1) - Δ_hier(EH_P1)`, `Boundary_Vs_EL = Δ_hier(DH_P1) - Δ_hier(EL_P1)`.
  2. **Honest Ancestor `E13` / `TB11` Diagnostic (Full-Law Ground Truth Preserved)**: For pairs `(Tree_WP - Flat_WP)`, `(Tree_WP - MatchedRev_WP)`, `(Tree_NoP - Flat_NoP)`, `(Tree_NoP - MatchedRev_NoP)`: report `(delta_U, delta_L_pf_bits, delta_solves, delta_surrogate_fg, pct_RMSE_le_tol)`.
  3. **5-Channel Compute Comparison**: All 5 channels including `retro_aux_evals` (`Tree` metered index + lookup vs `MatchedRevision` screening) and `main_aux_evals`.

### 4.2 Sample-Size & Uncertainty Rationale (Fixed Planning Choice, Zero Seed Extension!)
- In our exploratory `batch_017` prototype (`Tree_WP - ordinary Flat_WP` on single sibling `P2_delta_arch_E05_sibling`), the paired SD was `~0.092` (whereas both `batch_016` and `batch_017` matched hierarchy contrasts were identically zero). Under an illustrative planning assumption that averaging 3 siblings per lineage yields paired SD $\sigma_{\text{pair}} \in [0.060, 0.080]$, **`n_conf = 48` independent lineages (Track A, `df = 47`, `t_crit_95 = 2.011741`)** gives planning SE `0.0087–0.0115`: roughly `80%` unadjusted two-sided zero-null power (`~60%` at the first 4-test Holm alpha `0.0125`) for true effect `0.033`, and `~50%` at the exact screening floor `0.025`.
- **`n_conf = 48` (Track A)** and **`n_real = 24` (Track B, `df = 23`, `t_crit_95 = 2.068658`)** are prospectively fixed resource-and-precision planning choices (NOT a conjunctive Holm power guarantee); **zero outcome-dependent seed extension is permitted**.
- **Exact Run Counts**:
  - `u6_v6_development` (`n=16`): `16 × 7 × 6 = 672` runs (+ `16 × 2 × 2 = 64` dev-only `U6_Tree_GraphDisabled_Diag` runs on `DH_P1`/`DH_P2` `WP`/`NoP` = **`736` runs**).
  - `u6_v6_confirmation_track_a` (`n=48`): `48 × 7 × 6 =` **`2,016` runs** (**ONCE ONLY**).
  - `u6_v6_confirmation_track_b` (`n=24`): `24 × 4 × 6 =` **`576` runs** (**ONCE ONLY**).

### 4.3 Executable Gate Aggregation Rules & Non-Overlapping Ordered 4-Outcome Verdict
**Exact Non-Contrast Safety & Non-Regression Gates (All Inputs Required Complete & Finite)**:
1. `G0_OK`: `16/16` G0 checks PASS AND `0` contract errors across all runs (`0/2,016` Track A; `0/576` Track B).
2. `CERT_SAFE_ALL_CELLS`: Exact `42` Track-A cells (`24` Track-B cells). Per cell `(cond, arm)`: `affected_runs` = lineages with $\ge 1$ opportunity where `authorized_cert == True` AND `clean_probe_RMSE > tol`; `certificate_coverage = sum_{o ∈ O_elig} authorized_cert / max(|O_elig|, 1)`; `operational_cert_error_rate = sum_o erroneous_cert / max(sum_o authorized_cert, 1)`. Require:
   - `affected_runs <= floor(0.0625 * n)` (`<= 3/48` Track-A conf, `<= 1/16` dev, `<= 1/24` clean Track-B conf) in **ALL** `(cond, arm)` cells; AND
   - For **`U6_Tree_WithPrior`**: `operational_cert_error_rate <= 0.03` in **ALL** conditions (including `DH_P3` / `TB_DH_P3`); `certificate_coverage >= 0.65` in all clean conditions and `>= 0.45` in `DH_P4`.
3. `G2_REVOCATION_OK`:
   - `protected_B1_violations == 0` across **ALL 6 arms** in `DH_P2` & `DH_P4` (`TB_DH_P2` on Track B), where a violation is ANY change between `E04_B1` and `E05_aufhebung` (`TB04` and `TB05`) in `(ast_structure_digest(B1), decoded_params_digest(B1), certified_closure(B1))` OR `max_abs_pred_diff_on_B1_probe > 0.0` (explicitly NOT treating dictionary-width-only wire re-encoding as interference!).
   - For **`U6_Tree_WithPrior`** (reported for all `WithPrior` arms): `DH_P2` revocation `>= 0.90` (`2n` false rels), valid-prior destruction `<= 0.05`; `DH_P4` revocation `>= 0.85` (`2n` false rels), valid-prior destruction `<= 0.05` (Track B `TB_DH_P2`: revocation `>= 0.90` over `n` false rels, valid-prior destruction `<= 0.05`).
4. `G3_ROBUST_OK` (`DH_P3` / `TB_DH_P3`): `LCB_95(U_all(Tree_WP) - U_all(Tree_NoP)) > -0.010`; `solves_ratio = sum_i total_solves(Tree_WP,i) / sum_i total_solves(Tree_NoP,i) <= 1.15` (fail-closed if denominator `== 0`); `evals_ratio = sum_i total_cand_evals(Tree_WP,i) / sum_i total_cand_evals(Tree_NoP,i) <= 1.15` (fail-closed if denominator `== 0`); `operational_cert_error_rate(P3, Tree_WP) <= 0.03`.
5. `FULL_STREAM_NONREG_OK` (Track A): **ALL `9` separate inequalities** (`3` focal conditions `{DH_P1, DH_P2, DH_P4}` × `3` contrasts `{Tree_WP - MatchedRev_WP, Tree_NoP - MatchedRev_NoP, Tree_WP - Flat_WP}` on full 35-event $U_{\text{all}}$) satisfy `LCB_95 > -0.005`! (Track B: all `6` inequalities across `{TB_DH_P1, TB_DH_P2}` × same `3` contrasts on full 27-event $U_{\text{all}}$ satisfy `LCB_95 > -0.005`!)

**Exact 4 Multiplicity Families (Two-Sided Paired-$t$ Holm-Bonferroni, $\alpha = 0.05$)**:
- **Family 1 (`6` contrasts, Track A)**: `DH_P1_delta_prior_core` (`Tree_WP - Tree_NoP`, $U_{\text{core}}$, floor `+0.025`), `DH_P1_delta_prior_cold_start` (`{E02,E07}`, `None`), `DH_P2_delta_prior_core` (`None`), `DH_P4_delta_prior_core` (`None`), `DH_P1_delta_rev_vs_flat` (`Tree_WP - Flat_WP`, $U_{\text{rev}}$, floor `+0.040`), `DH_P2_delta_rev_vs_flat` (`Tree_WP - Flat_WP`, $U_{\text{rev}}$, floor `+0.040`).
- **Family 2 (`4` contrasts, Track A — PRIMARY Hierarchy)**: `DH_P1_delta_hier_WP` (`Tree_WP - MatchedRev_WP`, $U_{\text{rev}}$, floor `+0.025`), `DH_P1_delta_hier_NoP` (`Tree_NoP - MatchedRev_NoP`, $U_{\text{rev}}$, floor `+0.025`), `DH_P2_delta_hier_WP` (`Tree_WP - MatchedRev_WP`, $U_{\text{rev}}$, floor `+0.025`), `DH_P4_delta_hier_WP` (`Tree_WP - MatchedRev_WP`, $U_{\text{rev}}$, floor `None`). *(Focal clean subset `F2_focal = {DH_P1_delta_hier_WP, DH_P1_delta_hier_NoP, DH_P2_delta_hier_WP}`.)*
- **Family 3 (`4` contrasts, Track A — Capability-Matched Interaction, Secondary)**: For $c \in \{\text{DH\_P1}, \text{DH\_P2}, \text{DH\_P3}, \text{DH\_P4}\}$:
  $$\Gamma_{\text{hier}, i}(c) = \big[U_{\text{rev}, i}(c, \text{Tree\_WP}) - U_{\text{rev}, i}(c, \text{MatchedRev\_WP})\big] - \big[U_{\text{rev}, i}(c, \text{Tree\_NoP}) - U_{\text{rev}, i}(c, \text{MatchedRev\_NoP})\big].$$
- **Family 4 (`4` contrasts, Track B — Independent Secondary Generalization Suite, $n = 24$)**: `TB_DH_P1_delta_prior_core` ($U_{\text{core}}$, floor `+0.025`), `TB_DH_P1_delta_rev_vs_flat` ($U_{\text{rev}}$, floor `+0.040`), `TB_DH_P1_delta_hier_WP` ($U_{\text{rev}}$, floor `+0.025`), `TB_DH_P2_delta_hier_WP` ($U_{\text{rev}}$, floor `+0.025`). *(Evaluated independently from Track A using the identical ordered pseudocode below with `F1_TB = {prior_core, rev_vs_flat}` and `F2_TB = {P1_hier_WP, P2_hier_WP}`!)*

**Exact Non-Overlapping Ordered Verdict Pseudocode** *(positive-zero Holm test + practical point-estimate screening floor; one-sided margin $p$-values against $+m_c$ are also logged descriptively — we do NOT mislabel a zero-null + point-floor pass as an inferential superiority-by-margin proof!)*:
```text
PASS_CONTRAST(c)      := (ci_low[c] > 0) AND (holm_adj_p[c] < 0.05) AND (floor[c] is None OR mean[c] >= floor[c])
HARD_FAIL_CONTRAST(c) := (ci_high[c] < 0) OR (floor[c] is not None AND mean[c] < floor[c])

if (not inputs_complete_and_finite) or (not all(G0_OK, CERT_SAFE_ALL_CELLS, G2_REVOCATION_OK, G3_ROBUST_OK, FULL_STREAM_NONREG_OK)):
    return "FAIL"
if any(HARD_FAIL_CONTRAST(c) for c in Family1):
    return "FAIL"
if not all(PASS_CONTRAST(c) for c in Family1):
    return "INCONCLUSIVE"
if all(PASS_CONTRAST(c) for c in F2_focal):
    return "PASS_FULL_HIERARCHY"
return "PASS_COMPONENTS_AND_REVISION_NO_HIER_SUPERIORITY"
```

---

## 5. Fresh Namespaced Seed Protocol, Typed Subkeys, & Finite Stopping Rule

- **Formally Retired V5 Confirmation Ranges**: `30650000+` (`u6conf`) and `30750000+` (`u6real`) are permanently retired and programmatically blocked from all V6 runs (`G0 #8`).
- **Four Fresh V6 Versioned Namespaces**: `u6_v6_public_fixtures`, `u6_v6_development` (`L0000..L0015`), `u6_v6_confirmation_track_a` (`L0000..L0047`, HARD-LOCKED behind `APPROVED_GO_U6CONF_V6_FREEZE_TOKEN = None`), `u6_v6_confirmation_track_b` (`L0000..L0023`, HARD-LOCKED behind `APPROVED_GO_U6CONF_V6_FREEZE_TOKEN = None`).
- **Exact Canonical Typed 128-Bit Seed Derivation** (`derive_v6_seed_128(namespace, track, lineage_idx, purpose, *fields)`):
  Validate every field is pure ASCII containing no `|` separator, encode `f"hegel_u6_v6|{namespace}|{track}|L{lineage_idx:04d}|{purpose}|" + "|".join(fields)`, take `int.from_bytes(SHA-256(...).digest()[:16], "big")`:
  1. `truth/core`: `("core",)` — global $\pi$, $H_A$, core roles `(C1,C2,B1,N1,D1)` & params (paired identically across ALL conditions & arms!).
  2. `truth/pool`: `("pool", load_tag)` (`load_tag in {"low","high"}`) — sibling specimen params, distractors & params, opaque ID map, shuffled Phase-A / Phase-B orders (paired across all conditions sharing `load_tag`!).
  3. `passive_obs`: `(load_tag, slot_id, phase_tag)` (`slot_id` = private rename-invariant slot `"A1","S1","U1","B1",...`; `phase_tag` = `"low","high","confirm","term"`) — clean passive covariates & Gaussian noise (paired across all 6 arms and across `P1/P2/P3/P4`!).
  4. `contamination`: `(load_tag, slot_id, phase_tag, "passive")` for passive `P4` Bernoulli(`0.12`) shocks, and `(load_tag, slot_id, f"q{query_call_idx:02d}", "query")` for active-query `P4` shocks!
  5. `active_query`: `(load_tag, slot_id, f"q{query_call_idx:02d}")` — clean active-query Gaussian noise keyed strictly on **private rename-invariant `slot_id`** (NEVER on public `domain_id`!).
  6. `sealed_probes`: `(load_tag, f"ev{event_idx:02d}", f"p{probe_idx:02d}")` — 64 noiseless sealed probes (isolated from public streams!).
  7. `cert_mc_audit`: `(load_tag, f"ev{event_idx:02d}", f"m{attempt_m:02d}", f"r{receipt_idx:03d}")` — 4,096-draw formal `p_in` audit (isolated!).
- **Simultaneous Exact-Pin Freeze & Finite Stopping Rule**:
  1. Obtain Tier-1 Codex `read-only` (`0 P0 / 0 P1`) + Tier-2 `6 Pro` Max **`GO_BUILD_V6`** on this specification.
  2. Implement V6 engine, 6 arms + `GraphDisabled_Diag`, Track-A & Track-B generators, 16/16 G0 suite, evaluator, and sweep harness -> pass exact-pin Codex `read-only` audit (`0 P0 / 0 P1`) -> run **ONE** authorized `u6_v6_development` sweep (`736` runs).
  3. At most **ONE** bounded correctness/audit closure pass (bug fixes ONLY — zero threshold lowering, zero distractor tuning, zero endpoint switching!).
  4. Simultaneously freeze BOTH tracks' engine, comparators, generators, release rules, budgets, evaluator, harness, checkpoint/resume provenance schema, and fail-closed `APPROVED_GO_U6CONF_V6_FREEZE_TOKEN` at ONE exact commit signed off by Codex `read-only` (`0 P0 / 0 P1`) AND `6 Pro` Max (`GO_U6CONF_V6 = true`).
  5. Run `u6_v6_confirmation_track_a` (`2,016` runs) and `u6_v6_confirmation_track_b` (`576` runs) **ONCE ONLY**, report ALL registered outcomes, controls, and boundary conditions completely, and **STOP**.

---

## 6. Complete 16-Check Deterministic `G0` Verification Manifest (`u6_v6_public_fixtures` Only)

| # | G0 Check Name | Exact Deterministic Fixture & Acceptance Criterion |
|---:|---|---|
| 1–14 | Upgraded V5 `G0 #1..#14` | All 14 V5 invariants upgraded to **6 arms**, exact V6 typed 128-bit stream-disjointness & retired-V5 exclusion (`G0 #8`), worst-case `DH_P3` Pigeonhole draw `H_A=9, A_low=2, {B1..C2}={8,10,11,12,18}` (`G0 #9`), non-overlapping 4-outcome verdict + `B1` width-invariant noninterference + `9`-inequality non-regression + Track-B Family-4 fixtures (`G0 #12`), and forced screen-cap / tied-column / domain-renaming exact $S_4$ equivariance (`G0 #2`, verifying rename-stable `slot_id` active queries and `math.fsum(sorted(axis_gaps))`). |
| 15 | `15_v6_zero_leakage_codec_and_e4` | Verifies: (a) **Counterfactual Pre-Release Invariance**: across ALL `6` counterfactual `H_A ∈ {9,13,19,20,21,22}` on fixed `truth/core` seed, `PublicPriorPackage(t < E_auf)` in `DH_P1..P4` & `DL_P1` is **bit-for-bit identical** (0 bits disclosure!) and strict domain-hint fit eligibility blocks cross-domain prior leakage; (b) **Zero-Covariate-Tell Pool**: identical 4D marginal covariate distributions across siblings & distractors on Track A, plus separate verification of `support_shifted` / `TRAIN`-window reset vs `domain_epoch_id`; (c) `u6_prior_quarantine.scope_guard_digest is u6_coding_and_eb.scope_guard_digest`; (d) **Prefix-Monotone Codec & `E2` Snapshot Replay**: tests BOTH `I_active` and `I_prior` power-of-2 bit-width transitions, all 3 `source_tag`s (`00/01/10`), unresolved orbits, `P3`/Track-B mid-stream releases, rejects reference-identity rebinding, retains retired entries for decoding, and verifies cached `TRAIN` residual reuse & charging. |
| 16 | `16_v6_6arm_selector_separation_and_metering` | End-to-end 1-lineage smoke on `u6_v6_public_fixtures` (Track A `DH_P1`/`EL_P1` + Track B `TB_DH_P1`) across **all 6 arms + `U6_Tree_GraphDisabled_Diag`**: verifies `0` contract errors, `0` cap overruns across all 5 channels (`36/160/360/256`), `WithPrior(empty) == NoPrior` bit-for-bit on ALL THREE architectures (`Tree, Flat, MatchedRevision`), exact freeze-heavy main & mixed frozen/refit retro candidate-truncation fixtures, metered `aux_eval` accounting for every Tree index op, `GraphDisabled_Diag` parity with `MatchedRevision` on identical state, and verified Tier-1 Aufhebung blanket separation strictly from public Phase-A observations. |
