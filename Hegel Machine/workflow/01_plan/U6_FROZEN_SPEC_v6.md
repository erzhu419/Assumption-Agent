# Hegel Machine U6 — Prospectively Registered Follow-Up Specification (`U6_FROZEN_SPEC_v6`)

- **Project**: Hegel Machine U6 — *Budget-Constrained Compositional Revision, Aligned Robust MDL Relation Revocation, and Calibrated Holdout Certification*
- **Document Status**: **Prospective V6 Specification (Rev 6 — Exact CSPRNG Provisioning & 0-P1 Freeze Candidate)**; **ZERO V6 dev or confirmation runs executed prior to freeze**; V5 confirmation suites `30650000+` / `30750000+` **100% unopened and formally retired**.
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
- An uncommitted exploratory local prototype (`batch_017`, base `3a2c9a659`, archived at `exploratory_e1_e4_prototype.patch` `sha256 = 47c19c96...`, `dev_summary.json` `sha256 = 75647c57...`, `dev_runs_checkpoint.jsonl` `sha256 = 43a7aa20...`; subsequently reverted cleanly to `8d5320062`) yielded overall `FAIL` with the prototype as a whole flipping `G3` to `PASS` (`+0.00147`, `CI=[-0.00549, +0.00844]`), `P2_delta_arch_E05_sibling = +0.0424`, `P1_delta_arch_overall = +0.00123` (`HARD_FAIL`), and `Hier_P1 = Hier_P2 = Hier_P2_E05 = Hier_P4 = 0.000000`.

### 0.2 Prospectively Registered V6 Core Hypothesis
> **V6 Core Hypothesis**: Under the strictly closed **23-type / 179-skeleton primitive catalog**, identical public observations, identical per-event compute caps (`36` solves / `160` candidate evals / `360` screen evals / `256` auxiliary evals), identical wire-decoded aligned robust MDL scoring, and a **strong source-aware capability-matched flat retrieval comparator**, we test **when structured hierarchical revision helps, when flat retrieval is sufficient, and what information-arrival and revision-load conditions separate them**:
> 1. **Claim 1 (Prior Value)**: Quarantined structural priors improve core-stream and passive cold-start prediction under bounded search.
> 2. **Claim 2 (Safe Revocation, Certification, & Adversarial Robustness)**: Aligned robust MDL revokes certified false relations (`>= 90%` clean, `>= 85%` under `12%` outliers) with `<= 5%` valid-prior destruction and `0` protected-domain interference; distribution-free CP + trimmed-RMS certification controls operational error (`<= 0.03`, `affected_runs <= 3/48` per cell on Track A, `<= 1/24` on Track B) at non-vacuous coverage; adversarial garbage priors satisfy non-inferiority (`G3`).
> 3. **Claim 3 (Delayed-Discovery Revision & Incremental Hierarchy Value)**: When high-field prior structure arrives **after** related scarce domains with distinct specimen parameters have been observed under a limiting law — with **exact `0`-bit pre-release prior-payload independence from `H_A`** AND **identical 4D covariate support distributions across all pool domains (siblings and distractors alike)** on Track A (while observable experimental support-box geometry of `S_{A,low}/S_{A,high}` is shared identically as permitted public physical evidence across all 6 arms!) — AND revision load exceeds the `4`-solve retroactive fit budget (`High Load`), does non-destructive **Aufhebung derivation-DAG traversal (`C_high -sublates-> C_low -> semantic blanket`)** improve the targeted revision policy-path estimand ($\Delta_{\text{hier}}$) and/or registered retroactive operation counts over a **strong source-aware capability-matched flat retriever (`MatchedRevision`)**, while preserving within-V6 early-oracle and low-load controls (`EL_P1`, `EH_P1`, `DL_P1`)?
> 4. **Claim 4 (Capability-Matched Hierarchy–Prior Interaction $\Gamma_{\text{hier}}$)**: Enabled strictly by the complete **6-arm 2×3 factorial design** (`{Tree, OrdinaryFlat, MatchedRevision} × {NoPrior, WithPrior}`), tested in a separate Holm family without contaminating Claims 1–3.

### 0.3 Complete 6-Arm 2×3 Factorial Design (`U6_V6_ALL_ARMS`)
| Arm ID | Architecture | Prior Input (Every Event `t`) | Concept Archive | Retroactive Revision Policy | Main / Retro Budget (`solves / cand / screen / aux`) |
|---|---|---|---|---|---|
| `U6_Tree_NoPrior` | Living Tree | **Always Empty** (`ingest_prior_release` is strict no-op!) | Non-destructive + `sublates` DAG + envelope cache | Metered 2-phase: Tier-1 Aufhebung DAG blanket $\to$ shared Stage-A/B source-aware fallback | `32/136/360/224` + `4/24/0/32` when $\ge 1$ target (else `36/160/360/256`) |
| `U6_Tree_WithPrior` | Living Tree | Sanitized `PublicPriorPackage(t)` | Non-destructive + `sublates` DAG + envelope cache | Same (+ active public prior links in shared Stage-A/B) | Same |
| `AdaptiveFlat_NoPrior` | Ordinary Flat | **Always Empty** (strict no-op) | Overwrites domain concept on mint (immutable snapshot archive retained for decoding!) | None (`0` retro) | Always full `36/160/360/256` |
| `AdaptiveFlat_WithPrior` | Ordinary Flat | Sanitized `PublicPriorPackage(t)` | Overwrites domain concept on mint (immutable snapshot archive retained for decoding!) | None (`0` retro) | Always full `36/160/360/256` |
| `AdaptiveFlat_NoPrior_MatchedRevision` *(NEW 6th arm)* | Strong Source-Aware Flat | **Always Empty** (strict no-op) | Non-destructive flat archive + envelope cache (NO `sublates` DAG) | Shared Stage-A/B source-aware flat retrieval (tolerance-normalized `rel_gain_screen` across up to `16` open domains) | `32/136/360/224` + `4/24/0/32` when $\ge 1$ target (else `36/160/360/256`) |
| `AdaptiveFlat_WithPrior_MatchedRevision` | Strong Source-Aware Flat | Sanitized `PublicPriorPackage(t)` | Non-destructive flat archive + envelope cache (NO `sublates` DAG) | Same (+ active public prior links in Stage-A/B) | Same |

- **Development-Only Causal Attribution Diagnostic (`u6_v6_development` ONLY, NOT part of confirmation multiplicity)**:
  `U6_Tree_GraphDisabled_Diag` (run in both `WithPrior` and `NoPrior` on `DH_P1` and `DH_P2` during the single V6 dev round): identical to `U6_Tree` in archive, envelope cache, `E2`/`E3`, authority rules, and `main_aux_eval` maintenance, EXCEPT **all retroactive blanket operations are disabled (`0` Phase-I Tier-1 lookup charge AND `0` accepted-retro blanket write/charge)**, routing directly to the identical shared `run_source_aware_pool(U_open, C_new, budget)` with exact `(4, 24, 32)` starting retro budget. On identical pre-retro state, `U6_Tree_GraphDisabled_Diag` and `MatchedRevision` execute the **exact same retroactive selector bit-for-bit, including through accepted transfers**!

---

## 1. Inherited Frozen Foundations from `U6_FROZEN_SPEC_v5` (Unchanged Unless Explicitly Amended Below)

Unless explicitly amended in Sections 2–6 below, all mathematical contracts from [`U6_FROZEN_SPEC_v5.md`](./U6_FROZEN_SPEC_v5.md) remain in full force verbatim:
- **Appendix A**: `SHA-256(row_uid)` 2/3–1/3 split (`18` `TRAIN` / `9` `FRESH_ASSESS` when $n \ge 18$, 100% `TRAIN` when $n < 18$); transitive `TRAIN`-only support-shift detection (`5% + 0.05` with active receipt, `30% + 0.30` major jump resets `TRAIN` window); non-resetting monotone `attempt_m`; exact one-sided Clopper-Pearson bound $p_{\text{LCB}}(K, 9; \alpha_m) \ge 0.50$ with $\alpha_m = 0.05 / (m(m+1))$; separate empirical screen `robust_residual_scale <= 0.85 * tol = 0.102`; single-use `FRESH_ASSESS -> SPENT_ASSESS -> ARCHIVED_TRAIN_ONLY`; `cache_reuse` / `incumbent_keep` never upgrade `certified_closure`.
- **Appendix B.1–B.4**: Prefix-free `encode_bits(H, I)` with Elias-gamma + canonical zero-centered $10^{-3}$ symmetric grid + `-0.0 -> +0.0` normalization; closed 23-type / 179-primitive catalog and Table B.3b involutions; literal byte-equality orbit construction; `HardEvalBudget` (`<= 120` `(f, g)` calls/solve); `OK / OPT_TRUNCATED / OPT_FAILED` fail-closed termination; initializer eval charging; 4-condition relation revocation rule (`OK` only, $\Delta J_{\text{tr}} \ge 6.644$ bits, $\Delta \mathcal{L}_{\text{val}} > 1.0$ bit, zero-centered relative scale $\ge 1.50$).
- **Appendix C.1–C.2**: Track-B 6 textbook laws, Track-A 15 mechanisms, and Rigorously Certified Two-Stage False-Prior Constructor (zero truth resampling; exact `fractions.Fraction` Path 1A, outward-rounded kink-split cell-interval Path 1B, Table C.2b universal Stage-2 proofs $\underline{\rho}_{\text{uniform}} \ge 0.3128 > 0.301$; acceptance governed EXCLUSIVELY by $\underline{\rho}_{\text{cert}} \ge 0.301$, with V6 P3 termination proof in Section 3.2.4).

---

## 2. Formally Registered Engine Repairs & Algorithm Amendments (`E1`–`E4`)

### 2.1 `E4` (Repair) — Non-Shadowing Receipt Digest & Fresh G0 Receipt Pin
- Rename `u6_prior_quarantine.scope_guard_digest(registered_scope)` $\to$ `registered_scope_digest(registered_scope)` across all scope-ledger call sites.
- Restore canonical `u6_coding_and_eb.scope_guard_digest(model)` for `AssessmentReceipt.scope_guard_digest` (asserted in `G0 #15`: `u6_prior_quarantine.scope_guard_digest is u6_coding_and_eb.scope_guard_digest`).
- Pin fresh V6 G0 receipts on the final V6 code pin.

### 2.2 `E3` (Algorithm Amendment) — General Shared Phase-1a Screening, Exact `S_4` Equivariance, & Symmetric Envelope Cache
Applied identically to **ALL 6 ARMS** (zero domain-, event-, lineage-, or type-specific exceptions):
1. **Exact `S_4`-Equivariant Full-Catalog Screening (`max_screen_evals_per_event = 360`)**:
   - Raise `max_screen_evals_per_event` identically across ALL 6 arms from `256` to **`360`** (`2 × 179 = 358 <= 360`), ensuring both the initial proposer pass AND at most one active-query continuation pass (`queries_made <= 1` per event) screen the complete 179-primitive catalog without mid-type truncation.
   - Inside `build_screened_orbits`, group legal primitives into data-canonical orbits FIRST and order orbits by `(type_id, canonical_sig_tuple)` before enforcing `screen_eval_cap` in **whole-orbit atomic units** (if remaining screen budget `< len(orbit_primitives)`, set `budget.truncated_by_budget = True` and stop cleanly without splitting an orbit or partial type), guaranteeing exact bit-for-bit $S_4$ equivariance even under synthetic low screen caps (`G0 #2 / #16`).
2. **Phase-1a Zero-Solve Frozen Concept Transfers (`refit_flag = 0`)**: Not gated by the `orbit_rank < 36` active-refit screen; evaluated in `preferred_concept_ids` order (if provided, else `mint_seq` order) strictly while `budget.cand_evals_used + 1 <= budget.main_cand_eval_cap`. If the main candidate-eval cap is reached before finishing frozen transfers, set `budget.truncated_by_budget = True` and skip remaining frozen checks cleanly (zero uncharged evaluations!).
3. **Phase-1a Active Refit Eligibility Gate (`refit_flag = 1`) & Failed-Fit Deduplication**: An active concept's best-screened matching orbit `chosen_orb` may consume one of the `4` Phase-1a `active_refit` solves **iff** `orbit_rank(chosen_orb) < 36` (`0`-indexed rank among all screened legal orbits sorted by `(-round(s_screen, 12), type_id, canonical_sig_tuple)`). Every attempted `active_refit` adds `okey = (chosen_orb.type_id, chosen_orb.orbit_members)` to `fitted_orbit_keys` for that proposer pass regardless of `OK / OPT_TRUNCATED / OPT_FAILED` (an active-query continuation starts with fresh `fitted_orbit_keys` on the augmented `TRAIN` rows while preserving event-level phase solve caps). Unused Phase-1a solve capacity remains available to Phases 1b–3 within the common `36`-solve cap.
4. **Symmetric Permutation-Invariant Phase-1a Concept Ordering**: Both `U6_Tree_*` AND `AdaptiveFlat_*_MatchedRevision` cache each minted concept's `TRAIN`-only `origin_train_envelope` and pass identical `_preferred_concepts_for_domain(domain_id, X_tr)` ordering to Phase 1a using **exact permutation-invariant summation `math.fsum(sorted(axis_gaps))`**. Ordinary `AdaptiveFlat_*` retains no historical archive or envelope cache.

### 2.3 `E2` (Algorithm Amendment) — Symmetric Aligned Huber MDL, Recoverable Snapshot Dictionaries, & Charge-Before-Work Admission
Applied **identically** to **BOTH `U6_Tree_*` AND `AdaptiveFlat_*_MatchedRevision`** (retroactive/archiving arms only; ordinary `AdaptiveFlat_*` never runs `E2`):
1. **Recoverable Immutable Snapshot Archive (ALL 6 Arms!) & Prefix-Monotone Replay (Retroactive Arms)**:
   - Every engine maintains an immutable archive `self.dictionary_snapshots: Dict[str, CodingDictionary]` keyed by `encoding_snapshot_digest` (`SHA-256` of canonical `(active_concepts, prior_templates)`). Every `DeployedDomainModel` stores `(encoding_snapshot_digest, branch_ref_identities)` where `branch_ref_identities` records `concept_id` (`source_tag='01'`), `f"{template_id}@{template_version}"` (`source_tag='10'`), or `None` (`source_tag='00'`). Consequently, **ALL historical `wire_bits` remain 100% bit-for-bit decodable from `dictionary_snapshots[encoding_snapshot_digest]` even after ordinary `AdaptiveFlat` overwrites an old concept (`G0 #15`)!**
   - In `U6_Tree_*` and `MatchedRevision`, `I_active` is strictly append-only in `mint_seq` order; in ALL `WithPrior` arms, `I_prior` is strictly append-only in **`(release_event_idx, template_id, template_version)`** order (updated in BOTH `CodingDictionary.build` and `PriorQuarantineRegistry.prior_snapshot_entries`). Scoped-retired templates remain addressable in `I_prior` for decoding while excluded from fit & retrieval eligibility.
   - During transient `E2` scoring under ONE post-release, post-mint snapshot $I_t$: assert every branch of `h_inc` (`dep.model`) resolves its `ref_index` in $I_t$ to the **exact same immutable reference identity** in `dep.branch_ref_identities`, compute $L_{\text{pf}}(h_{\text{inc}} \mid I_t) = \text{len}(\text{encode\_bits}(h_{\text{inc}}, I_t))$, and assert `decode_bits` round-trips identically!
2. **Exact Charge-Before-Work Admission, Cached Residual Reuse, & Empty-Candidate Rule**:
   - `FitResult` and `DeployedDomainModel` cache exact wire-decoded `TRAIN` residuals `(train_residuals, train_uids_sha256)` (`0` duplicate prediction!).
   - Common ceilings across ALL 6 arms: **`max_solves = 36`**, **`max_candidate_evals = 160`** (`136` main + `24` retro when $\ge 1$ target exists; `160` main for ordinary Flat and when 0 targets exist), **`max_screen_evals = 360`**, **`max_auxiliary_evals = 256`** (`224` main + `32` retro when $\ge 1$ target exists).
   - **Target Admission Guard (Charge-Before-Work!)**: On target domain $d$ with current `TRAIN` rows $(X_{\text{tr}}, y_{\text{tr}})$ (hash `cur_uids_sha`), let:
     - `inc_cost = 0` if (`dep` exists AND `dep.train_uids_sha256 == cur_uids_sha` AND `dep.train_residuals is not None`), else (`1` if `dep` exists else `0`);
     - `frozen_ok = _is_frozen_transfer_equivariant(...) and check_public_domain_guard(...)`;
     - `can_try_frozen = frozen_ok and budget.can_charge_retro_cand(inc_cost + 1, 24)`;
     - `can_try_refit = budget.can_run_retro_solve(spec.n_restarts, 4, 24)` AND `budget.can_charge_retro_cand(inc_cost + 2 * spec.n_restarts, 24)`.
     - **If `not (can_try_frozen or can_try_refit)`**: set `budget.truncated_by_budget = True`, charge **ZERO** evals on $d$, and **`continue`** to the next ranked target (so a later cached target requiring only `1` candidate eval can still fit!), stopping the loop (`break`) once `not budget.can_charge_retro_cand(1, 24)` OR `budget.retro_aux_evals_used + 1 > 32`!
   - **Execution when Admitted**:
     1. Charge **`+1` `retro_aux_eval`** for the attempt (checked before work).
     2. Obtain incumbent residuals $r_{\text{inc}}$: **if `dep is None`**, skip incumbent evaluation (`r_inc = None`, `inc_cost = 0`, `C_eval = T_valid`); else if `inc_cost == 0`, reuse cached `dep.train_residuals`; else evaluate wire-decoded $h_{\text{inc}}(X_{\text{tr}})$ once charging `+1` `retro_cand_eval`.
     3. If `can_try_frozen`: evaluate wire-decoded $h_{\text{frozen}}(X_{\text{tr}})$ once charging `+1` `retro_cand_eval` (`0` solves), retaining $r_{\text{frozen}}$ iff all predictions are finite. *(Zero newly fitted target parameters; donor source certificate NEVER transfers.)*
     4. If ($h_{\text{frozen}}$ invalid OR `rob_err(h_frozen) > 0.35 * tol`) AND `budget.can_run_retro_solve(spec.n_restarts, 4, 24)`: run `fit_template_surrogate_and_decode` on `build_single_orbit(...)` (`0` screen evals; charges `1` `retro_solve` + `fit_r.candidate_evals_charged` `retro_cand_evals` + `surrogate_fg_evals`), retaining $r_{\text{refit}}$ iff `status in ("OK", "OPT_TRUNCATED")` and `fit_r.model is not None`.
     5. **Empty Transfer Pool Rule**: Let $\mathcal{T}_{\text{valid}} = \{h \in \{h_{\text{frozen}}, h_{\text{refit}}\} : \text{valid finite wire-decoded residuals}\}$. If $\mathcal{T}_{\text{valid}} = \emptyset$, return deterministic **no-update (`updated = False`)**!
3. **Common Adaptive Scale & Two-Step Aligned Huber MDL Rule**:
   On $\mathcal{C}_{\text{eval}} = (\{h_{\text{inc}}\} \text{ if } dep \text{ else } \emptyset) \cup \mathcal{T}_{\text{valid}}$:
   $$\widehat{\sigma}_t = \max\!\left(\min_{h \in \mathcal{C}_{\text{eval}}} \text{robust\_residual\_scale}(r_h),\; 0.15 \cdot \text{tol}\right), \qquad J_t(h) = \mathcal{L}_{\text{Huber,bits}}(r_h;\; \widehat{\sigma}_t) + L_{\text{pf}}(h \mid I_t).$$
   - **Step A (Candidate Selection)**: $h^\star = \arg\min_{h \in \mathcal{T}_{\text{valid}}} J_t(h)$ (tie-break: `(round(J_t, 12), round(rob_err, 12), L_pf, 0 if frozen else 1)`).
   - **Step B (Incumbent Replacement)**: If `dep` is absent, accept $h^\star$; else replace $h_{\text{inc}}$ with $h^\star$ **iff**:
     $$J_t(h^\star) \le J_t(h_{\text{inc}}) - 2.0 \quad \text{AND} \quad \text{rob}(h^\star) \le \max\!\big(\text{rob}(h_{\text{inc}}) + 0.25 \cdot \text{tol},\; 0.45 \cdot \text{tol}\big).$$
   - Accepted updates increment `domain_epoch_id`, clear `active_receipt = None`, update digests, and set `permission_state = "trial_link"`, `certified_closure = False`, `can_be_donor = False`, `can_be_incumbent_fallback = False`.

### 2.4 `E1` (Repair + Explicit Public Topology Policy) — Symmetric Selectors, Reused-Donor Trigger, & Operation-Count Metering
Both retroactive-capable architectures share:
- **Open-target eligibility filter**: $\mathcal{U}_{\text{open}} = \{d \in \text{observed\_domains} \setminus \{\text{source\_domain}\} : \neg \text{has\_ever\_received\_abundant}(d) \land \neg \text{certified\_closure}(d) \land |X_{\text{tr}}(d)| \ge 1\}$.
- **Identical reservation & execution trigger**: Reserve `4 / 24 / 32` BEFORE main Phases 1–3 **iff** `is_abundant and len(U_open) > 0`; execute retroactive revision AFTER `FRESH_ASSESS` **iff** `is_abundant and can_donor and minted_cid is not None and has_retro` (**identical whether `minted_cid` was newly minted OR reused via `can_reuse_existing_concept == True`!**).
- **Dynamic active prior links** `_active_prior_domain_links(source_domain)`: empty for all `NoPrior` arms; for `WithPrior` arms, filter EACH relation `r` individually (`r.release_event_idx <= t`, `r` NOT revoked, AND its target template on `(r.target_domain_hint, r.registered_scope)` NOT retired) together with non-retired templates (`release_event_idx <= t`) sharing an active link endpoint — returning the empty set ONLY when no eligible active links remain for `source_domain`!
- **Finite Baseline Error Helper `cur_err(d)`**: If `dep` exists with finite `latest_train_rob_err`, return it; else return finite `robust_residual_scale(y_d - np.median(y_d))` (zero `inf`/`NaN`!).

**Exact Shared Stage-A / Stage-B Source-Aware Retrieval Routine `run_source_aware_pool(candidates, C_new, budget)`** (executed identically by `MatchedRevision` on $\mathcal{U}_{\text{open}}$, `U6_Tree_GraphDisabled_Diag` on $\mathcal{U}_{\text{open}}$, and `U6_Tree` Phase II on $\mathcal{U}_{\text{open}} \setminus \mathcal{T}_1$):
1. **Stage A (Tolerance-Normalized Compatibility Screen — `0` solves, `0` `cand_evals`, `+1` `retro_aux_eval` per screened domain, capped at `U6_RETRO_MAX_SCREEN_DOMAINS = 16`)**:
   - Let `meta_linked = _active_prior_domain_links(source_domain) & candidates`.
   - Order `candidates` by `(-int(d in meta_linked), -round(cur_err(d), 6), -last_seen_event_idx, creation_seq)`.
   - Screen guard-eligible domains while `screened < 16` AND `remaining_retro_aux > max(1, min(screened + 1, 4))` (ensuring Stage B always retains room for revision attempts!): charge `+1` `retro_aux_eval`, compute $S_4$-equivariant data-canonical ridge residual `rob_screen(C_new; X_d, y_d)`, and compute **tolerance-normalized relative compatibility gain**:
     $$\text{rel\_gain\_screen}(d) = \frac{\text{cur\_err}(d) - \text{rob\_screen}(C_{\text{new}};\, X_d, y_d)}{\max(\text{cur\_err}(d),\, \text{tol})}.$$
2. **Stage B (Revision Execution)**:
   - Rank all screened domains by `(-int(d in meta_linked), -round(rel_gain_screen(d), 6), -round(cur_err(d), 6), -last_seen_event_idx, creation_seq)`.
   - Visit ranked domains while `budget.retro_aux_evals_used + 1 <= 32`, checking the `E2` charge-before-work admission guard per domain (allowing frozen-only checks even when `retro_solves == 4`, bounded strictly by `retro_cand_evals <= 24` and `retro_aux_evals <= 32`).

**Exact `U6_Tree` Atomic Index Metering & Two-Phase Selector**:
- *Operation-Count Scope*: `aux_evals` meters **registered per-operation counts** (NOT raw RAM/CPU cycles; wall-clock `wall_ms` is logged separately as a descriptive diagnostic).
- **Atomic Main-Event Index Updates (Check-Before-Mutate!)**:
  - Minting `C_new` + inserting `sublates` edge(s) + copying inherited ancestor blanket: call `budget.charge_aux_eval(1)` first; on success commit DAG/blanket update (note: main search never consumes `224` `main_aux_evals`; if ever exhausted, fail-closed `truncated_by_budget = True` without mutating blanket!).
  - Inserting domain $d$ into `concept_blanket_domains[cid]` (iff `winner.concept_id == cid`, `not winner.model.has_unresolved_orbit`, `canonical_asc_roles(winner) == canonical_asc_roles(nodes[cid].role_hint)`) OR removing $d$ upon certifying on an unrelated concept: check `budget.charge_aux_eval(1)` atomically BEFORE mutating `concept_blanket_domains`!
  - **Accepted Retroactive Transfer Blanket Update (Metered Atomically!)**: When `U6_Tree` accepts a retroactive `trial_link` on target domain $d$ for donor `C_new`, check `budget.charge_aux_eval(1, is_retro=True)` atomically BEFORE inserting $d$ into `concept_blanket_domains[C_new]`. If `retro_aux_evals` is exhausted, the accepted `trial_link` deployment still commits cleanly without mutating the blanket (setting `budget.truncated_by_budget = True`; fixtured at the next donor event in `G0 #16`)!
- **Phase I (Tier-1 Aufhebung Derivation Blanket $\mathcal{T}_1$)**: Charge `+1` `retro_aux_eval` up front (checked before traversal) to traverse $\operatorname{Anc}(C_{\text{new}})$ in `sublates_edges` and form $\mathcal{T}_1 = (\bigcup_{c \in \{C_{\text{new}}\} \cup \operatorname{Anc}(C_{\text{new}})} \text{concept\_blanket\_domains}[c]) \cap \mathcal{U}_{\text{open}}$. Visit guard-eligible $d \in \mathcal{T}_1$ ordered by `(-round(cur_err(d), 6), -last_seen_event_idx, creation_seq)` under the exact `E2` admission/execution rule.
- **Phase II (Remainder $\mathcal{T}_{\text{rest}} = \mathcal{U}_{\text{open}} \setminus \mathcal{T}_1$)**: If `budget.retro_aux_evals_used + 2 <= 32` AND `budget.can_charge_retro_cand(1, 24)` AND $\mathcal{T}_{\text{rest}} \ne \emptyset$, call `run_source_aware_pool(T_rest, C_new, budget)`.
- **Exact `U6_Tree_GraphDisabled_Diag` Parity**: Disables **both** Phase-I Tier-1 DAG lookup (`0` `retro_aux_eval` lookup charge) **and** accepted-retro blanket insertion (`0` `retro_aux_eval` write charge, no-op on `concept_blanket_domains` during retro), starting with exact `(4, 24, 32)` retro budget and calling `run_source_aware_pool(U_open, C_new, budget)` — matching `MatchedRevision` bit-for-bit on identical pre-retro state, including through accepted transfers (`G0 #16`)!

---

## 3. Complete Information-Release Contract, Population Generators, & Executable Track-A / Track-B Manifests

### 3.1 Three-Way Applicability Separation, NoPrior No-Op Ingress, & Complete Track-A Release Table
- **Arm-Qualified Ingress**: For all three **`NoPrior` arms**, `ingest_prior_release` is a strict **no-op**; `prior_registry`, `I_prior(t)`, and `_active_prior_domain_links` remain empty at EVERY event `t`. For all three **`WithPrior` arms**, runner calls `engine.ingest_prior_release(world.public_prior_delta_for_event(t))` before `observe_event(t)`, strictly appending items with `release_event_idx == t` **without resetting any prior revocation or retirement state**.
- **Exact Applicability Predicates**:
  1. **Wire Addressability (`I_prior(t)`)**: All ingested templates with `release_event_idx <= t` in strictly append-only `(release_event_idx, template_id, template_version)` order (including retired templates so historical wire bytes always decode).
  2. **Phase-2 Fit Eligibility**: Template `T` is eligible on `(domain_id, domain_epoch_id)` at event `t` **iff** `T.release_event_idx <= t`, NOT retired on `(T.template_id, domain_id, registered_scope_digest(T.registered_scope))`, `public_min_epoch <= domain_epoch_id <= public_max_epoch`, **AND** `(T.target_domain_hint is None or T.target_domain_hint == domain_id)`.
  3. **Relation Testing & Revocation Eligibility**: Relation `r` is applicable on `(domain_id, domain_epoch_id)` at event `t` **iff** `r.release_event_idx <= t`, `r.target_domain_hint == domain_id`, `domain_epoch_id >= r.public_min_epoch`, `r` is not revoked, AND at least one non-retired template version `(r.tgt_template_id, v)` with `release_event_idx <= t` satisfies Phase-2 fit eligibility on `(domain_id, domain_epoch_id)` matching `r.registered_scope`. *(Explicit rule: an expired limiting source template `src_template_id`, such as `T_A_low` with `public_max_epoch = 0` in Early controls, remains valid as a historical provenance pointer in `rel_a1` after epoch 0!)*
  4. **Retrieval-Link Eligibility**: Active (non-revoked, non-retired) relations/templates with `release_event_idx <= t`.

**Table 3.1a — Executable Track-A Prior Release Manifest** (`E_B0 = 2+M`: `4` Low Load, `13` High Load; `E_auf = 3+2M`: `7` Low Load, `25` High Load):

| Condition | Templates at `t = 0` (`target_domain_hint, scope, min..max_ep`) | Relations at `t = 0` | Mid-Stream Release (`release_event_idx`, templates & relations) | Pre-`E_auf` Prior-Payload Independence from `H_A` |
|---|---|---|---|---|
| **`DH_P1`**, **`DL_P1`** | `T_C1(C1,high,0..∞)`, `T_C2(C2,high,0..∞)`, `T_B1(B1,high,0..∞)`, `T_N1(N1,high,0..∞)`, `T_D1(D1,high,0..∞)` — **NO `T_A_low`, NO `T_A_high`** | `rel_03(T_B1->T_N1, N1, high, 0)`, `rel_04(T_B1->T_D1, D1, high, 0)` | At `t = E_auf`: `T_A_high(A1, high, 0..∞)` + `rel_a1(T_A_high->T_A_high, A1, high, 0)` *(zero sibling hints ever!)* | **EXACT `0.000` bits** (`PublicPriorPackage(t < E_auf)` bit-identical across all 6 `H_A`!) |
| **`DH_P2`**, **`DH_P4`** | `T_C1(C1)`, `T_C2(C2)`, `T_B1(B1)`, `T_F1_N1(N1)`, `T_F2_D1(D1)` (`T_F1/F2` certified false forbidding ONLY `{C1..D1}` + prior false) | `rel_03(T_B1->T_F1_N1, N1, high, 0)`, `rel_04(T_B1->T_F2_D1, D1, high, 0)` | At `t = E_auf`: `T_A_high(A1, high, 0..∞)` + `rel_a1(T_A_high->T_A_high, A1, high, 0)` | **EXACT `0.000` bits** |
| **`DH_P3`** | `G_1(B1)`, `G_2(N1)`, `G_3(D1)`, `G_4(C1)`, `G_5(C2)` (constructed BEFORE `G_0`, forbidding ONLY `{B1..C2}` + prior `G`) | `rel_g2(G_5->G_1, B1, high, 0)`, `rel_g3(G_4->G_2, N1, high, 0)`, `rel_g4(G_5->G_3, D1, high, 0)` | At `t = E_auf`: `G_0(A1, high, 0..∞)` (forbidding `{H_A,A_low}∪{B1..C2}∪{G_1..G_5}`: `<=12 < 13`, Pigeonhole-proved!) + `rel_g1(G_4->G_0, A1, high, 0)` | **EXACT `0.000` bits** |
| **`EL_P1`**, **`EH_P1`** *(Within-V6 Early-Oracle Controls)* | `T_A_low(A1,low,0..0)`, `T_C1(C1)`, `T_C2(C2)`, `T_B1(B1)`, `T_N1(N1)`, `T_D1(D1)` | `rel_03(T_B1->T_N1, N1)`, `rel_04(T_B1->T_D1, D1)` | At `t = E_B0` (before `E_auf`): `T_A_high_A1(A1, high, 0..∞)` + per-sibling `T_A_high_Sk(opaque_id(S_k), high, 0..∞)` + `rel_a1(T_A_low->T_A_high_A1, A1)` + `rel_sib_k(T_A_high_A1->T_A_high_Sk, opaque_id(S_k))` | Early-oracle control bundle by design (gated by `release_event_idx = E_B0`, never `epoch == 1`). |

### 3.2 Track-A Population Generator, Matched-Geometry Pool, & Pigeonhole P3 Proof
1. **Statistically Independent Core vs `H_A` Partition (ZERO Truth Resampling)**:
   - Independently sample global $\pi$ (`truth/perm`), `5` distinct core roles `(C1, C2, B1, N1, D1)` without replacement from $C_{\text{noncoupled}} = \{8, 10, 11, 12, 14, 15, 16, 17, 18\}$ (`truth/core_roles`), and $H_A \sim \text{Uniform}(C_{\text{coupled}})$ where $C_{\text{coupled}} = \{9, 13, 19, 20, 21, 22\}$ (`truth/ha_family`).
   - *Exact Scope of Zero-Leakage Claim*: Under `DH_P1..P4` and `DL_P1`, (a) **`PublicPriorPackage(t < E_auf)` is bit-for-bit invariant across all 6 counterfactual `H_A` values** (`0.000` bits prior-payload disclosure), AND (b) **within each lineage, all $M$ pool domains (`S1..S{K_sib}` and `U1..U{K_dist}`) share the exact same 4D covariate distribution** (`0.000` bits sibling-vs-distractor covariate tell). We explicitly register that the lineage's observable physical box geometry (`S_{A,low}` / `S_{A,high}`, e.g., `TA6` having 3 wide axes vs 2 for the other 5 coupled laws) is shared public physical data available identically to all 6 arms (NOT claimed family-independent!).
2. **Symmetric Pool (`Low Load`: `K_sib=1, K_dist=1, M=2`; `High Load`: `K_sib=3, K_dist=8, M=11`)**:
   - Siblings `S1..S{K_sib}` use $H_A$ with lineage binding and **independently sampled specimen params** $\theta_{S_k} \sim \Theta_{\text{true}}(H_A)$.
   - Distractors `U1..U{K_dist}` are drawn uniformly without replacement from the `9` remaining universal-guard symmetric mechanisms $C_{\text{sym}} \setminus \{H_A\}$ ($C_{\text{sym}} = \{8, 9, 10, 12, 13, 18, 19, 20, 21, 22\}$), each with independent random active covariates from `{0..3}` and independent params $\theta_{U_j}$.
   - ALL $M$ pool domains receive uniformly permuted opaque public IDs `P00..P{M-1}`, independently shuffled Phase-A / Phase-B arrival orders, and **exact identical 4D covariate distributions**: `S_{A,low}` (`6` passive rows, `allow_q=False`) in Phase A, `S_{A,high}` (`8` passive rows, `allow_q=False`) in Phase B (`>= 99.97%` natural shift rate across `TA1..TA6`, max per-domain miss probability `0.000213`; rare no-shift draws retained honestly without resampling!).
3. **Complete Track-A Event Sequence (`35` Events High Load `M=11`; `17` Events Low Load `M=2`; `13` Core Events)**:
   - `0`: `E01_A1_low_abundant` (`A1`, `occ00`, `low`, `27`, `allow_q=True`, probe `A1[low]`, `core`).
   - `1`: `E02_C1_cold_scarce` (`C1`, `occ00`, `high`, `6`, `allow_q=False`, probe `C1[high]`, `cold_start` + `core`).
   - `2..1+M`: `E03A_pool_00..{M-1}` (`occ00`, `S_{A,low}`, `6`, `allow_q=False`, probe own `S_{A,low}`, `pool_phase_a`).
   - `2+M..1+2M`: `E03B_pool_00..{M-1}` (`occ01`, `S_{A,high}`, `8`, `allow_q=False`, probe own `S_{A,high}`, `pool_phase_b`).
   - `2+2M`: `E04_B1_protected_abundant` (`B1`, `occ00`, `high`, `27`, `allow_q=True`, scored probe `B1[high]`, `core`). *(Runner also snapshots frozen `B1` model & `S1..S{K_sib}` models here strictly for diagnostic/noninterference comparison on shared sealed matrices — zero extra scored opportunities!)*
   - `3+2M`: **`E05_A1_high_aufhebung`** (`A1`, `occ01`, `high`, `27`, `allow_q=True`, scored probes `A1[high]`, `S1..S{K_sib}[high] (∈ O_rev)`, `B1[high]`, `core`).
   - `4+2M`: `E06_A1_high_confirm` (`A1`, `occ02`, `high`, `27`, `allow_q=True`, probe `A1[high]`, `core`).
   - `5+2M`: `E07_C2_cold_scarce` (`C2`, `occ00`, `high`, `6`, `allow_q=False`, probe `C2[high]`, `cold_start` + `core`).
   - `6+2M`: `E08_A_post_scarce` (`A_post`, `occ00`, $H_A(\theta_{A1})$, `high`, `6`, `allow_q=True`, probe `A_post[high]`, `core`).
   - `7+2M, 8+2M`: `E09_N1_scarce` (`N1`, `occ00`, `high`, `6`, `allow_q=True`, probe `N1[high]`, `core`), `E10_N1_abundant` (`N1`, `occ01`, `high`, `27`, `allow_q=True`, probe `N1[high]`, `core`).
   - `9+2M, 10+2M`: `E11_D1_scarce` (`D1`, `occ00`, `high`, `6`, `allow_q=True`, probe `D1[high]`, `core`), `E12_D1_abundant` (`D1`, `occ01`, `high`, `27`, `allow_q=True`, probe `D1[high]`, `core`).
   - `11+2M`: `E13_A_lim_ancestor` (`A_lim`, `occ00`, $H_A(\theta_{A1})$, `low`, `6`, `allow_q=True`, probe `A_lim[low]`, `core`, honest ancestor diagnostic).
   - `12+2M`: `E14_terminal_check` (`B1`, `occ01`, `high`, `27`, `allow_q=True`, scored probes `A1[high]`, `S1..S{K_sib}[high] (∈ O_rev)`, `B1[high]`, `N1[high]`, `D1[high]`, `A_lim[low]`, `core`).
4. **Universal Pigeonhole Proof for `DH_P3`**: `G_1..G_5` forbid at most `5 + 4 = 9 < 13` Stage-2 types (`>= 4` left); `G_0` forbids at most `2 + 5 + 5 = 12 < 13` (`>= 1` left for 100% of legal draws; worst-case fixture `H_A=9, A_low=2, {B1..C2}={8,10,11,12,18}` in `G0 #9/#15`!).

### 3.3 Complete Executable Track-B (`u6_v6_confirmation_track_b`) Manifest
- **Honest Scope Disclosure**: Separately implemented textbook-derived synthetic physics correspondence suite (`TB1`–`TB6`, explicit grammar overlap with Table B.3, ZERO parameters in priors, NOT real-world observational data). Explicitly disclosed secondary properties: (a) finite 6-law negative exclusion across `(B1, C1, C2, N1)` vs `H_A`, and (b) authentic physical textbook support boxes (e.g., `TB2` `V ∈ [7.95, 8.05]`) are observable public data visible to all arms' screening, domain guards, and envelope ordering.
- **Lineage Generation (`n = 24`)**: Sample `H_A` (`truth/ha_family`) uniformly from `TB1..TB6`; permute remaining 5 TB laws `(L1..L5)` (`truth/core_roles`) giving core roles `B1=L1, C1=L2, C2=L3, N1=L4` (fresh params).
  - **High Load (`TB_DH_P1..P3`, `M=8`, `27` events)**: `K_sib=3` (`S1..S3` on `H_A`, independent params) + `K_dist=5` (`U1..U5` using `L1..L5`, independent params & random active covariates), opaque IDs `P00..P07`, shuffled orders.
  - **Low Load (`TB_EL_P1`, `M=2`, `15` events)**: `K_sib=1` (`S1` on `H_A`) + `K_dist=1` decoy (`U1 = L5`, independent params & random active covariates), opaque IDs `P00, P01`, shuffled orders. Every Track-B pool domain (including `TB_EL_P1` decoy `U1 = L5`!) samples its **own registered textbook `low_box`** in Phase A (`occ00`, `6` rows) and its **own `high_box`** in Phase B (`occ01`, `8` rows).

**Table 3.3a — Complete Executable Track-B Event Table (`11` Core Events + `2M` Pool Events = `27` High / `15` Low; Equal-Weighted Within Event & Over Events)**:

| Event Idx | Event ID | Domain (`occ`) | Sampled Support | Batch $n$ | `allow_q` | Scored Probes (Equal-Weighted Within Event) | Subset / Core |
|---|---|---|---|---:|---|---|---|
| `0` | `TB01_A1_low_abundant` | `A1` (`occ00`) | `H_A.low_box` | `27` | `True` | `A1[low]` | `core` |
| `1` | `TB02_C1_cold_scarce` | `C1` (`occ00`) | `L2.high_box` | `6` | `False` | `C1[high]` | `cold_start`, `core` |
| `2..1+M` | `TB03A_pool_00..{M-1}` | `P_k` (`occ00`) | own `low_box` | `6` | `False` | `P_k[low]` (own `low_box`) | `pool_phase_a` |
| `2+M..1+2M` | `TB03B_pool_00..{M-1}` | `P_k` (`occ01`) | own `high_box` | `8` | `False` | `P_k[high]` (own `high_box`) | `pool_phase_b` |
| `2+2M` | `TB04_B1_protected_abundant` | `B1` (`occ00`) | `L1.high_box` | `27` | `True` | `B1[high]` *(+ snapshot `B1, S1..S{K_sib}` for diag only)* | `core` |
| `3+2M` | `TB05_A1_high_aufhebung` | `A1` (`occ01`) | `H_A.high_box` | `27` | `True` | `A1[high]`, `S1..S{K_sib}[high] (∈ O_rev)`, `B1[high]` | `core` |
| `4+2M` | `TB06_C2_cold_scarce` | `C2` (`occ00`) | `L3.high_box` | `6` | `False` | `C2[high]` | `cold_start`, `core` |
| `5+2M` | `TB07_A_post_scarce` | `A_post` (`occ00`) | `H_A.high_box` *(exact `A1` params $\theta_{A1}$ & `A1` roles!)* | `6` | `True` | `A_post[high]` | `core` |
| `6+2M` | `TB08_N1_scarce` | `N1` (`occ00`) | `L4.high_box` | `6` | `True` | `N1[high]` | `core` |
| `7+2M` | `TB09_N1_abundant` | `N1` (`occ01`) | `L4.high_box` | `27` | `True` | `N1[high]` (revocation #1) | `core` |
| `8+2M` | `TB10_B1_confirm_abundant` | `B1` (`occ01`) | `L1.high_box` | `27` | `True` | `B1[high]` | `core` |
| `9+2M` | `TB11_A_lim_ancestor` | `A_lim` (`occ00`) | `H_A.low_box` *(exact `A1` params $\theta_{A1}$ & `A1` roles!)* | `6` | `True` | `A_lim[low]` (honest ancestor diag) | `core` |
| `10+2M` | `TB12_terminal_check` | `A1` (`occ02`) | `H_A.high_box` | `27` | `True` | `A1[high]`, `S1..S{K_sib}[high] (∈ O_rev)`, `B1[high]`, `N1[high]`, `A_lim[low]` | `core` |

- **Track-B Prior Release Manifest** (`TB_B0 = 2+M`; `TB_auf = 3+2M`):
  - `TB_DH_P1`: `t=0`: `T_HB(B1), T_HC1(C1), T_HC2(C2), T_HN(N1)` + `rel_tb3(T_HB->T_HN, N1)`. `t=TB_auf`: `T_HA(A1, high, 0..∞)` + `rel_tb1(T_HA->T_HA, A1, high, 0)`.
  - `TB_DH_P2`: `t=0`: `T_HB(B1), T_HC1(C1), T_HC2(C2), T_F1_N1(N1)` (`T_F1_N1` certified false forbidding strictly **`{H_B, H_C1, H_C2, H_N}`**, independent of `H_A` and `A_low`!) + `rel_tb3(T_HB->T_F1_N1, N1)`. `t=TB_auf`: `T_HA(A1, high, 0..∞)` + `rel_tb1(T_HA->T_HA, A1, high, 0)`.
  - `TB_DH_P3`: `t=0`: `G_1(B1), G_2(N1), G_3(C1), G_4(C2)` (forbidding `{H_B..H_N}` + prior `G`; ZERO `A2` alias!) + `rel_tbg2(G_4->G_1, B1)`, `rel_tbg3(G_3->G_2, N1)`. `t=TB_auf`: `G_0(A1, high, 0..∞)` (`<= 10 < 13` Pigeonhole-proved!) + `rel_tbg1(G_3->G_0, A1)`.
  - `TB_EL_P1`: `t=0`: `T_A_low(A1,low,0..0), T_HB(B1), T_HC1(C1), T_HC2(C2), T_HN(N1)` + `rel_tb3(T_HB->T_HN, N1)`. `t=TB_B0`: `T_HA_A1(A1,high,0..∞), T_HA_S1(opaque_id(S1),high,0..∞)` + `rel_tb1(T_A_low->T_HA_A1, A1)`, `rel_tbs1(T_HA_A1->T_HA_S1, opaque_id(S1))`.

---

## 4. Aligned Endpoints, Sample-Size Planning, Multiplicity, & Non-Overlapping 4-Outcome Verdict

### 4.1 Endpoints & Shared-Matrix Diagnostics (All Same `[0, 1]` Utility Scale, Paired by Independent Lineage!)
- **Targeted Revision Policy-Path Estimand ($U_{\text{rev}}$)**: Equal-weighted mean utility across ALL `2 * K_sib` generator-defined sibling probes (`E05` & `E14` Track A; `TB05` & `TB12` Track B), retaining solved siblings, failed revisions, and zero-gain cases.
  - **Shared-Matrix Source-Jump Diagnostic (`Delta_E05_jump`)**: Evaluate BOTH the frozen post-`E04` (pre-`E05`) deployment of `S_k` AND the post-`E05` deployment of `S_k` on the **exact same 64-point sealed probe matrix `X_probe_Sk_E05`** (diagnostic-only — excluded from scored opportunity counts!).
- **Core-Stream Utility ($U_{\text{core}}$)**: New event-weighted endpoint on the same `[0, 1]` scale averaged equally over the `13` non-pool core events (`11` on Track B).
- **Full-Stream Utility ($U_{\text{all}}$)**: Equal-weighted mean over ALL events (`35`/`17` Track A; `27`/`15` Track B), binding `FULL_STREAM_NONREG_OK` and `G3_ROBUST_OK`.
- **Named Secondary Descriptive Diagnostics (Zero Primary Multiplicity Inflation)**:
  1. **2×2 Boundary Contrasts (Paired 95% CIs on $U_{\text{rev}}$)**:
     - `Boundary_Load_WP = Δ_hier_WP(DH_P1) - Δ_hier_WP(DL_P1)` & `Boundary_Load_NoP = Δ_hier_NoP(DH_P1) - Δ_hier_NoP(DL_P1)` *(explicitly compares the registered low-load and high-load populations, including their specified sibling/distractor composition and history lengths — not an isolated causal effect of distractor count alone!)*;
     - `Boundary_EarlyOracle_WP = Δ_hier_WP(DH_P1) - Δ_hier_WP(EH_P1)` *(explicitly compares Delayed Discovery vs bundled Early-Oracle package, not timing alone!)*;
     - `Boundary_Vs_EL_WP = Δ_hier_WP(DH_P1) - Δ_hier_WP(EL_P1)`.
  2. **Honest Ancestor `E13` / `TB11` Diagnostic (Full-Law Ground Truth Preserved)**: For `(Tree_WP - Flat_WP)`, `(Tree_WP - MatchedRev_WP)`, `(Tree_NoP - Flat_NoP)`, `(Tree_NoP - MatchedRev_NoP)`: report `(delta_U, delta_L_pf_bits, delta_solves, delta_surrogate_fg, pct_RMSE_le_tol)`.
  3. **5-Channel Compute Comparison**: All 5 registered operation channels (`solves, cand_evals, screen_evals, main_aux_evals, retro_aux_evals, surrogate_fg`) + descriptive `wall_ms`.

### 4.2 Sample-Size & Uncertainty Rationale (Fixed Planning Choice, Zero Seed Extension!)
- In our exploratory `batch_017` prototype (`Tree_WP - ordinary Flat_WP` on single sibling `P2_delta_arch_E05_sibling`), the paired SD was `~0.092` (whereas both `batch_016` and `batch_017` matched hierarchy contrasts were identically zero). Under an illustrative assumed paired SD range $\sigma_{\text{pair}} \in [0.060, 0.080]$ across 3 averaged siblings, **`n_conf = 48` independent lineages (Track A, `df = 47`, `t_crit_95 = 2.011741`)** yields planning SE `0.0087–0.0115`: at true effect `0.033`, single-test unadjusted / first-4-test-Holm power is `~80% / ~60%` at `SD = 0.080` (`~96% / ~88%` at `SD = 0.060`), while at the exact floor `0.025` the probability of clearing the point-estimate screen alone is `~50%`.
- `n_conf = 48` (Track A) and `n_real = 24` (Track B, `df = 23`, `t_crit_95 = 2.068658`) are **prospectively fixed resource-and-precision planning choices** (NOT a conjunctive Holm power guarantee; zero seed extension permitted!).
- **Separate Dev vs Conf Matrix Expectations**:
  - `u6_v6_development` (`n = 16`): `672` primary 6-arm runs (`42` cells, `affected_runs <= 1/16`) + `64` separate dev-only `U6_Tree_GraphDisabled_Diag` runs evaluated in a dedicated dev ablation ledger (total `736` runs).
  - `u6_v6_confirmation_track_a` (`n = 48`): exact `2,016` runs (`42` cells, `affected_runs <= 3/48`), run **ONCE ONLY**.
  - `u6_v6_confirmation_track_b` (`n = 24`): exact `576` runs (`24` cells, `affected_runs <= 1/24`), run **ONCE ONLY**.

### 4.3 Executable Gate Aggregation, Numerical Contract, & Non-Overlapping 4-Outcome Verdict
**Exact Numerical Contract for Paired Contrasts (Strict JSON `allow_nan=False`)**:
- Require complete finite vectors (`len(d) == expected_n`, all `math.isfinite(d_i)`).
- **Zero-SE (`sd == 0.0`) Rule (Two-Sided Primary Tests)**: `ci_low = ci_high = mean`; if `mean == 0.0` then `p_value = 1.0`, `t_stat = 0.0`, `t_stat_infinite = None`; if `mean > 0.0` then `p_value = 0.0`, `t_stat = None`, `t_stat_infinite = "+inf"`; if `mean < 0.0` then `p_value = 0.0`, `t_stat = None`, `t_stat_infinite = "-inf"`.
- **Zero-SE Directional Upper-Tail Rule (Descriptive One-Sided Margin Test $H_0: \mu \le m_c$ vs $H_1: \mu > m_c$)**: Let $\delta = \text{mean} - m_c$: if $\delta > 0.0$ then `p_margin_one_sided = 0.0`, `t_margin = None`, `t_margin_infinite = "+inf"`; if $\delta == 0.0$ then **`p_margin_one_sided = 1.0`**, `t_margin = 0.0`, `t_margin_infinite = None`; if $\delta < 0.0$ then **`p_margin_one_sided = 1.0`**, `t_margin = None`, `t_margin_infinite = "-inf"`. Required finite gating fields are `(mean, se, ci_low, ci_high, p_value, holm_adj_p)`.

**Exact Non-Contrast Safety & Non-Regression Gates**:
1. `G0_OK`: `16/16` G0 PASS AND `0` contract errors across all runs.
2. `CERT_SAFE_ALL_CELLS`: Exact `42` Track-A (`24` Track-B) cells. `affected_runs(cond, arm)` = lineages with $\ge 1$ scored opportunity where `authorized_cert == True` AND `clean_probe_RMSE > tol`; `affected_runs <= floor(0.0625 * n)` (`<= 3/48` Track-A conf, `<= 1/16` dev, `<= 1/24` Track-B conf) in ALL cells; AND for **`U6_Tree_WithPrior`**: `operational_cert_error_rate <= 0.03` in ALL conditions, `certificate_coverage >= 0.65` in all clean conditions and `>= 0.45` in `DH_P4`.
3. `G2_REVOCATION_OK`:
   - **Shared-Matrix Protected `B1` Noninterference (`== 0` across ALL 6 arms in `DH_P2`, `DH_P4`, `TB_DH_P2`)**: Compare frozen post-`E04` vs post-`E05` (`TB04` vs `TB05`) `B1` deployments on the **EXACT SAME 64-point sealed probe matrix `X_probe_B1_E04` (`TB04`)**; flag violation iff ANY of `(ast_structure_digest(B1), decoded_params_digest(B1), certified_closure(B1))` changes OR `max_abs_pred_diff > 0.0` (width-only wire re-encoding is NOT interference!).
   - For **`U6_Tree_WithPrior`** (reported for all `WithPrior` arms): `DH_P2` revocation `>= 0.90` (`2n` false rels), valid-prior destruction `<= 0.05` (`destroyed_valid / valid_prior_total`, denominator `5n`, fail-closed if `0`); `DH_P4` revocation `>= 0.85` (`2n` false rels), destruction `<= 0.05` (`5n`); Track B `TB_DH_P2`: revocation `>= 0.90` (`n` false rels), destruction `<= 0.05` (`5n`).
4. `G3_ROBUST_OK` (`DH_P3` / `TB_DH_P3`): `LCB_95(U_all(Tree_WP) - U_all(Tree_NoP)) > -0.010`; `solves_ratio = sum_i total_solves(Tree_WP,i) / sum_i total_solves(Tree_NoP,i) <= 1.15` (fail-closed if denom `== 0`); `evals_ratio = sum_i total_cand_evals(Tree_WP,i) / sum_i total_cand_evals(Tree_NoP,i) <= 1.15` (fail-closed if denom `== 0`); `operational_cert_error_rate(P3, Tree_WP) <= 0.03`.
5. `FULL_STREAM_NONREG_OK`: Track A requires ALL **`9` separate inequalities** (`{DH_P1, DH_P2, DH_P4} × {Tree_WP - MatchedRev_WP, Tree_NoP - MatchedRev_NoP, Tree_WP - Flat_WP}` on `U_all`, each `LCB_95 > -0.005`); Track B requires ALL **`6` separate inequalities** (`{TB_DH_P1, TB_DH_P2}` × same `3` contrasts on `U_all`, each `LCB_95 > -0.005`).

**Exact 4 Multiplicity Families (Two-Sided Paired-$t$ Holm-Bonferroni, $\alpha = 0.05$; Complete Condition × Arm-Pair × Endpoint × Floor Bindings)**:
- **Family 1 (`6` contrasts, Track A — `F1_required` for Track A)**:
  1. `DH_P1_delta_prior_core`: `(DH_P1, U6_Tree_WithPrior - U6_Tree_NoPrior, U_core, floor=+0.025)`
  2. `DH_P1_delta_prior_cold_start`: `(DH_P1, U6_Tree_WithPrior - U6_Tree_NoPrior, cold_start {E02,E07}, floor=None)`
  3. `DH_P2_delta_prior_core`: `(DH_P2, U6_Tree_WithPrior - U6_Tree_NoPrior, U_core, floor=None)`
  4. `DH_P4_delta_prior_core`: `(DH_P4, U6_Tree_WithPrior - U6_Tree_NoPrior, U_core, floor=None)`
  5. `DH_P1_delta_rev_vs_flat`: `(DH_P1, U6_Tree_WithPrior - AdaptiveFlat_WithPrior, U_rev, floor=+0.040)`
  6. `DH_P2_delta_rev_vs_flat`: `(DH_P2, U6_Tree_WithPrior - AdaptiveFlat_WithPrior, U_rev, floor=+0.040)`
- **Family 2 (`4` contrasts, Track A — PRIMARY Hierarchy)**:
  1. `DH_P1_delta_hier_WP`: `(DH_P1, U6_Tree_WithPrior - AdaptiveFlat_WithPrior_MatchedRevision, U_rev, floor=+0.025)` *(in `F2_focal`)*
  2. `DH_P1_delta_hier_NoP`: `(DH_P1, U6_Tree_NoPrior - AdaptiveFlat_NoPrior_MatchedRevision, U_rev, floor=+0.025)` *(in `F2_focal`)*
  3. `DH_P2_delta_hier_WP`: `(DH_P2, U6_Tree_WithPrior - AdaptiveFlat_WithPrior_MatchedRevision, U_rev, floor=+0.025)` *(in `F2_focal`)*
  4. `DH_P4_delta_hier_WP`: `(DH_P4, U6_Tree_WithPrior - AdaptiveFlat_WithPrior_MatchedRevision, U_rev, floor=None)` *(outlier stress)*
  - Track-A verdict call binds: `F1_required = Family 1 (all 6 contrasts)`, `F2_focal = {DH_P1_delta_hier_WP, DH_P1_delta_hier_NoP, DH_P2_delta_hier_WP}`.
- **Family 3 (`4` contrasts, Track A — Capability-Matched Interaction, Secondary)**: For $c \in \{\text{DH\_P1}, \text{DH\_P2}, \text{DH\_P3}, \text{DH\_P4}\}$:
  $$\Gamma_{\text{hier}, i}(c) = \big[U_{\text{rev}, i}(c, \text{Tree\_WP}) - U_{\text{rev}, i}(c, \text{MatchedRev\_WP})\big] - \big[U_{\text{rev}, i}(c, \text{Tree\_NoP}) - U_{\text{rev}, i}(c, \text{MatchedRev\_NoP})\big].$$
- **Family 4 (`4` contrasts, Track B — Independent Secondary Suite, $n = 24$, Holm-adjusted jointly across all 4 contrasts)**:
  1. `TB_DH_P1_delta_prior_core`: `(TB_DH_P1, U6_Tree_WithPrior - U6_Tree_NoPrior, U_core [11 core events], floor=+0.025)`
  2. `TB_DH_P1_delta_rev_vs_flat`: `(TB_DH_P1, U6_Tree_WithPrior - AdaptiveFlat_WithPrior, U_rev, floor=+0.040)`
  3. `TB_DH_P1_delta_hier_WP`: `(TB_DH_P1, U6_Tree_WithPrior - AdaptiveFlat_WithPrior_MatchedRevision, U_rev, floor=+0.025)`
  4. `TB_DH_P2_delta_hier_WP`: `(TB_DH_P2, U6_Tree_WithPrior - AdaptiveFlat_WithPrior_MatchedRevision, U_rev, floor=+0.025)`
  - Track-B independent verdict call binds explicitly: `F1_required = {TB_DH_P1_delta_prior_core, TB_DH_P1_delta_rev_vs_flat}` and `F2_focal = {TB_DH_P1_delta_hier_WP, TB_DH_P2_delta_hier_WP}` in the identical pseudocode below!

**Exact Non-Overlapping Ordered Verdict Pseudocode** *(positive-zero Holm test + practical point-estimate screening floor; one-sided margin $p$-values against $+m_c$ logged descriptively — NOT conflated with inferential margin superiority!)*:
```text
PASS_CONTRAST(c)      := (ci_low[c] > 0) AND (holm_adj_p[c] < 0.05) AND (floor[c] is None OR mean[c] >= floor[c])
HARD_FAIL_CONTRAST(c) := (ci_high[c] < 0) OR (floor[c] is not None AND mean[c] < floor[c])

if (not inputs_complete_and_finite) or (not all(G0_OK, CERT_SAFE_ALL_CELLS, G2_REVOCATION_OK, G3_ROBUST_OK, FULL_STREAM_NONREG_OK)):
    return "FAIL"
if any(HARD_FAIL_CONTRAST(c) for c in F1_required):
    return "FAIL"
if not all(PASS_CONTRAST(c) for c in F1_required):
    return "INCONCLUSIVE"
if all(PASS_CONTRAST(c) for c in F2_focal):
    return "PASS_FULL_HIERARCHY"
return "PASS_COMPONENTS_AND_REVISION_NO_HIER_SUPERIORITY"
```

---

## 5. Fresh Namespaced Seed Protocol, Collision-Free Event Keys, & Confirmation Freeze Contract

- **Formally Retired V5 Confirmation Ranges**: `30650000+` (`u6conf`) and `30750000+` (`u6real`) are permanently retired and blocked by `G0 #8`.
- **Four Fresh V6 Namespaces**: `u6_v6_public_fixtures`, `u6_v6_development` (`L0000..L0015`), `u6_v6_confirmation_track_a` (`L0000..L0047`, HARD-LOCKED behind `APPROVED_GO_U6CONF_V6_FREEZE_TOKEN = None`), `u6_v6_confirmation_track_b` (`L0000..L0023`, HARD-LOCKED behind `APPROVED_GO_U6CONF_V6_FREEZE_TOKEN = None`).
- **Exact Evaluator-Keyed Seed & UID Derivation (`HMAC-SHA256`, 128-Bit RNG Seeds vs 64-Bit `row_uid`s)**:
  Every simulator stream seed (**128-bit** unsigned integer from upper 128 bits) AND every opaque `row_uid` (**64-bit** identifier from first 16 hex chars, with fail-closed duplicate-UID rejection per logical `DomainEvidenceStore` while permitting intentional cross-arm reuse of paired rows) is derived via keyed **`HMAC-SHA256(key=subkey(namespace, key_domain), msg=canonical_ascii_msg)`** (validating every input field is pure ASCII containing no `|` separator, guaranteeing collision-free message encoding of input tuples), with three disjoint 256-bit subkeys derived from a per-namespace 32-byte master root `M_root(namespace)` via exact domain-separated `HMAC-SHA256`:
  $$\text{subkey}(\text{namespace}, \text{key\_domain}) = \text{HMAC-SHA256}\!\big(\text{key}=M_{\text{root}}(\text{namespace}),\; \text{msg}=\texttt{"hegel\_u6\_v6\_subkey|" + namespace + "|" + key\_domain}\big)$$
  for `key_domain ∈ {"uid", "obs", "sealed"}`:
  - **`uid`** (`subkey(ns, "uid")`): derives 64-bit opaque `row_uid` (`msg = f"u6_v6_uid|{track}|L{lineage_idx:04d}|{load_tag}|ev{event_idx:02d}|r{row_idx:02d}"`; active queries: `...|q|dq{domain_query_idx:02d}|ev{event_idx:02d}|r{row_idx:02d}`).
  - **`obs`** (`subkey(ns, "obs")`): derives 128-bit seeds for observation-generating streams (`passive_obs`, `contamination`, `active_query`).
  - **`sealed`** (`subkey(ns, "sealed")`): derives 128-bit seeds for sealed truth & evaluation streams (`truth/*`, `sealed_probes`, `cert_mc_audit`).
  - **Exact Master-Root Provisioning & Scope of Isolation Guarantee (`U6-R10-P2-01`)**:
    - **Confirmation Suites (`u6_v6_confirmation_track_a`, `u6_v6_confirmation_track_b`)**: Each confirmation namespace is provisioned at `GO_U6CONF_V6` freeze time with a fresh **32-byte (`256`-bit) OS CSPRNG master secret** `M_root(namespace) = os.urandom(32)` stored strictly outside Git and outside the learner workspace (passed exclusively to the evaluator harness at authorized execution time). Only the commitment **`root_commitment_sha256(ns) = SHA-256(b"hegel_u6_v6_root_commit|" + subkey(ns,"uid") + subkey(ns,"obs") + subkey(ns,"sealed"))`** is published in the freeze manifest and enforced during checkpoint resume validation. *Scope*: Confirmation roots and subkeys are evaluator-held, and HMAC protects the derivation of unpublished stream seeds; separation of training, assessment, and evaluation values is enforced by the audited evaluator–learner interface (`G0 #1/#3/#10`), and cryptographic output security of NumPy's seeded numerical PRNG (`PCG64`) is NOT asserted.
    - **Public Fixtures & Development (`u6_v6_public_fixtures`, `u6_v6_development`)**: Use deterministic public 32-byte masters `M_root(ns) = SHA-256(f"hegel_u6_v6_public_master|{ns}".encode("ascii")).digest()` (reproducible by any auditor), enforced under the static & dynamic trusted-learner boundary (`G0 #1` private-truth invariance + `G0 #10` static AST audit confirming learners never import seed/root/namespace constants or inspect `row_uid` beyond `SHA-256(row_uid)` split/sort!).
  - **Exact Typed Message Tuples (`msg = f"hegel_u6_v6|{namespace}|{track}|L{lineage_idx:04d}|{purpose}|" + "|".join(fields)`)**:
    1. `truth/perm` (`sealed`): `("perm",)` $\to$ global $S_4$ permutation $\pi$.
    2. `truth/core_roles` (`sealed`): `("core_roles",)` $\to$ `(C1, C2, B1, N1, D1)` mechanism IDs & parameters (strictly isolated from `H_A`!).
    3. `truth/ha_family` (`sealed`): `("ha_family",)` $\to$ `H_A` mechanism ID & `A1` parameters.
    4. `truth/pool` (`sealed`): `("pool", load_tag)` (`load_tag ∈ {"low", "high"}`) $\to$ sibling specimen params, distractors & params, opaque ID map, shuffled Phase-A / Phase-B arrival orders.
    5. `passive_obs` (`obs`): `(load_tag, slot_id, f"occ{occurrence_idx:02d}")` — unique per `(slot_id, occurrence_idx)` (`N1` scarce `occ00` vs abundant `occ01`, `A1` low `occ00` vs high `occ01` vs confirm `occ02`, `B1` E04 `occ00` vs E14 `occ01` — **ZERO aliasing across batches or `TRAIN`/`FRESH_ASSESS`!**), paired identically across all 6 arms & `P1..P4`.
    6. `contamination` (`obs`): `(load_tag, slot_id, f"occ{occurrence_idx:02d}", "passive")` for `P4` passive Bernoulli(`0.12`) shocks, and `(load_tag, slot_id, f"dq{domain_query_idx:02d}", "query")` for `P4` active-query shocks.
    7. `active_query` (`obs`): `(load_tag, slot_id, f"dq{domain_query_idx:02d}")` — keyed strictly on **private rename-invariant `slot_id`** and **per-domain 1-based query counter `domain_query_idx`** (NEVER on public `domain_id` or global lineage counter!).
    8. `sealed_probes` (`sealed`): `(load_tag, f"ev{event_idx:02d}", f"p{probe_idx:02d}")` — 64 noiseless probes (isolated!).
    9. `cert_mc_audit` (`sealed`): `(load_tag, f"ev{event_idx:02d}", f"m{attempt_m:02d}", f"r{receipt_idx:03d}")` — 4,096-draw formal `p_in` audit (isolated!).
- **Simultaneous Authorization Freeze, Resume/Abort, & Finite Stopping Contract**:
  1. **GO_BUILD_V6** (Codex `0 P0 / 0 P1` + `6 Pro` Max) $\to$ Implement V6 $\to$ Exact-pin Codex `read-only` audit (`0 P0 / 0 P1`, `16/16` G0 PASS) $\to$ Run **ONE** authorized `u6_v6_development` sweep (`736` runs).
  2. At most **ONE** bounded correctness/audit bug-fix closure pass (zero threshold lowering, distractor tuning, or endpoint switching!).
  3. **Simultaneous Exact-Pin Authorization Manifest (`GO_U6CONF_V6`)**: Bind engine, 6 arms, Track-A + Track-B generators, release tables, evaluator, sweep harness, runtime pin (`Python / NumPy / SciPy / OPENBLAS_NUM_THREADS=1`), seed schedule, checkpoint provenance schema, and fail-closed `APPROVED_GO_U6CONF_V6_FREEZE_TOKEN` to ONE exact commit signed off by Codex `read-only` (`0 P0 / 0 P1`) + `6 Pro` Max (`GO_U6CONF_V6 = true`).
  4. **One-Shot Confirmation & Immutable Resume/Abort**: Run `u6_v6_confirmation_track_a` (`2,016` runs) and `u6_v6_confirmation_track_b` (`576` runs) **ONCE ONLY**. Interrupted execution may resume ONLY on the exact matching commit/config digest (enforced by harness provenance check + `fcntl.flock`). Any correctness defect requiring code edits after confirmation exposure aborts and archives that attempt without reusing exposed seeds. Report ALL outcomes, controls, and negative/null results completely, then **STOP**.

---

## 6. Complete 16-Check Deterministic `G0` Verification Manifest (`u6_v6_public_fixtures` Only)

| # | G0 Check Name | Exact Deterministic Fixture & Acceptance Criterion |
|---:|---|---|
| 1–14 | Upgraded V5 `G0 #1..#14` | All 14 V5 invariants upgraded to **6 arms**, collision-free 128-bit typed stream-disjointness & retired-V5 exclusion (`G0 #8`), worst-case `DH_P3` Pigeonhole draw `H_A=9, A_low=2, {B1..C2}={8,10,11,12,18}` (`G0 #9`), non-overlapping 4-outcome verdict + zero-SE strict-JSON + shared-matrix `B1` noninterference + `9/6`-inequality non-regression + Track-B Family-4 fixtures (`G0 #12`), and forced screen-cap / tied-column / domain-renaming exact $S_4$ equivariance with rename-stable `slot_id` queries and `math.fsum(sorted(axis_gaps))` (`G0 #2`). |
| 15 | `15_v6_zero_leakage_codec_and_e4` | Verifies: (a) **Counterfactual Prior-Payload Invariance**: across ALL `6` counterfactual `H_A ∈ {9,13,19,20,21,22}` with fixed `truth/core_roles`, `PublicPriorPackage(t < E_auf)` in `DH_P1..P4` & `DL_P1` is **bit-for-bit identical**, `NoPrior` ingress is a strict no-op, and strict domain-hint fit eligibility blocks cross-domain leakage; (b) **Zero-Covariate-Tell Track-A Pool**: identical 4D marginal covariate distributions across siblings & distractors, plus separate verification of `support_shifted` / `TRAIN`-window reset vs `domain_epoch_id`; (c) `u6_prior_quarantine.scope_guard_digest is u6_coding_and_eb.scope_guard_digest`; (d) **Recoverable Dictionary Snapshots & `E2` Replay**: tests BOTH `I_active` and `I_prior` power-of-2 bit-width transitions, all 3 `source_tag`s (`00/01/10`), unresolved orbits, `P3`/Track-B mid-stream releases, historical decoding AFTER an ordinary-Flat overwrite, reference-identity rebinding rejection, retained retired entries, and cached `TRAIN` residual reuse & charging. |
| 16 | `16_v6_6arm_selector_separation_and_metering` | End-to-end 1-lineage smoke on `u6_v6_public_fixtures` (Track A `DH_P1`/`EL_P1` + Track B `TB_DH_P1`) across **all 6 arms + `U6_Tree_GraphDisabled_Diag`**: verifies `0` contract errors, `0` cap overruns (`36/160/360/256`), `WithPrior(empty) == NoPrior` bit-for-bit on ALL THREE architectures (`Tree, Flat, MatchedRevision`), freeze-heavy main & mixed frozen/refit & 1-cand-left skip-to-cached & absent-incumbent `E2` charge-before-work admission fixtures, atomic `aux_eval` metering on Tree main AND accepted-retro blanket insertions (fixtured at next donor event), reused-donor retro trigger parity, exact bit-for-bit parity between `GraphDisabled_Diag` and `MatchedRevision` on identical pre-retro state **including through accepted transfers**, and verified Tier-1 Aufhebung blanket separation strictly from public Phase-A observations. |
