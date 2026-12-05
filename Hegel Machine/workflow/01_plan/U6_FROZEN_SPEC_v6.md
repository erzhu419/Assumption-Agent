# Hegel Machine U6 — Prospectively Registered Follow-Up Specification (`U6_FROZEN_SPEC_v6`)

- **Project**: Hegel Machine U6 — *Budget-Constrained Compositional Revision, Aligned Robust MDL Relation Revocation, and Calibrated Holdout Certification*
- **Document Status**: **Prospective V6 Specification** (Drafted after sealed V5 `u6dev` negative architectural finding; **ZERO V6 dev or confirmation runs executed prior to freeze**; V5 confirmation suites `30650000+` / `30750000+` **100% unopened and formally retired**).
- **Companion Provenance Ledger**: [`U6_V5_TO_V6_AMENDMENT_LEDGER.md`](./U6_V5_TO_V6_AMENDMENT_LEDGER.md) (records every repair, algorithm amendment, benchmark/endpoint amendment, and all previously inspected V5 `u6dev` artifacts including `batch_016` and exploratory `batch_017`).
- **Branch / Namespace**: `paper2/hegel-u6-budgeted-aufhebung` (`src/hegel_machine/u6/`, `tests/test_u6_*`, `scripts/run_u6_*`)
- **Hard Double Isolation**:
  - **0** edits to sealed Paper-1 U4 (`m11_*`, `m12_*`, `u4_*`, `test_u4_*`).
  - **0** edits to sealed Paper-2 U5 (`src/hegel_machine/u5/*`, `tests/test_u5_*`, `scripts/run_u5_*`, `workflow/03_diagnosis/batch_001..008/*`, pinned at `a10cff195` / `274730ce7`).
  - **0** overwrites to sealed V5 development artifacts (`workflow/01_plan/U6_FROZEN_SPEC_v5.md`, `workflow/03_diagnosis/batch_015..016/*`, including `04_v5_report_reconciliation_note.md` at `8d5320062`).

---

## 0. Scientific Origin, Narrowed Falsifiable Hypothesis, & Complete 6-Arm Scope

### 0.1 Transparent Disclosure of V5 Development Result (Preserved Intact)
On the frozen V5 development sweep (`batch_016`, 320 runs on pin `9810b5150`, `dev_summary.json` `sha256 = 80c17c2fa72a94ef91d586d664f3707a9e8e90dffc0bfc1bb6f61f9aca36b6a3`; reconciled in `04_v5_report_reconciliation_note.md` at `8d5320062`), the frozen V5 gate verdict was **`FAIL`** (`G0=PASS`, `CERT_SAFE_ALL_CELLS=PASS`, `G1=FAIL`, `G2=FAIL`, `G3=FAIL`, `G4=FAIL`, `H_claim=False`):
- **Strong development evidence for component pillars**: informative priors (`P1` `+0.0797`, Holm `p=8.2e-5`; `P2` `+0.0470`, Holm `p=0.0028`; `P4` `+0.0570`, Holm `p=0.0044`; passive cold-start `+0.1881`, raw CI `[+0.041, +0.335]`, Holm `p=0.0775`), aligned robust MDL revocation (`32/32 = 100%` revoked, `0/112 = 0%` valid destroyed in both `P2` and `P4`, `0` protected-B1 violations), and calibrated CP certification (`0 / 1,917` MC-flagged `p_in < 0.50` receipts; `8` operational clean-RMSE errors across all 20 cells, `0` in `P1–P3 Tree_WP`).
- **Informative negative architectural result**: Under V5's early-information / low-revision-load benchmark, `AdaptiveFlat_WithPrior` already reached `0.9672` overall in `P1` because `T_A_high` was pre-supplied directly on `A2` at `E03`, leaving only `+0.001855` conditional headroom on the two intended `A2` sibling probes (`w = 1/42 + 1/84`) versus the `+0.020` architectural floor; focal `E05`/`E06` updates had only `2` scarce targets (`<= 4` budget, `5` at `E14`); and `Hier_P1 = Hier_P2 = Hier_P2_E05 = 0.0000`.
- An exploratory local prototype patch (`batch_017`, `exploratory_e1_e4_prototype.patch` `sha256 = 47c19c96...`, `dev_summary.json` `sha256 = 75647c57...`) confirmed that repairing `E1–E4` flipped `G3` to `PASS` (`+0.00147`, `CI=[-0.00549, +0.00844]`) and lifted `P2_delta_arch_E05_sibling` to `+0.0424`, while `P1_delta_arch_overall` remained `+0.00123` (`HARD_FAIL`) and naive fallback deletion collapsed `Tree` onto `MatchedRevision` (`Hier_* = 0.000000`).

### 0.2 Prospectively Registered V6 Core Hypothesis
> **V6 Core Hypothesis**: Under the strictly closed **23-type / 179-skeleton primitive catalog**, identical public observations, identical per-event compute caps (`36` solves / `152` candidate evals / `256` screen evals / `256` auxiliary evals), identical wire-decoded aligned robust MDL scoring, and a **strong source-aware capability-matched flat retrieval comparator**, we test **when structured hierarchical revision helps, when flat retrieval is sufficient, and what information-arrival and revision-load conditions separate them**:
> 1. **Claim 1 (Prior Value)**: Quarantined structural priors improve overall and cold-start prediction under bounded search.
> 2. **Claim 2 (Safe Revocation, Certification, & Adversarial Robustness)**: Aligned robust MDL revokes certified false relations (`>= 90%` clean, `>= 85%` under `12%` outliers) with `<= 5%` valid-prior destruction and `0` protected-domain interference; distribution-free CP + trimmed-RMS certification controls operational error (`<= 0.03`, `affected_runs <= 3/48` per cell) at non-vacuous coverage; adversarial garbage priors satisfy non-inferiority (`G3`).
> 3. **Claim 3 (Delayed-Discovery Revision & Incremental Hierarchy Value)**: When high-field structure arrives **after** related scarce domains with distinct specimen parameters have been observed under a limiting law, AND revision load exceeds the `4`-solve retroactive fit budget (`High Load`), does non-destructive **Aufhebung derivation-DAG traversal (`C_high -sublates-> C_low -> semantic blanket`)** improve targeted revision utility ($\Delta_{\text{hier}}$) and/or auxiliary screening compute over a **strong source-aware capability-matched flat retriever (`MatchedRevision`)**, while preserving the V5 early-information / low-load boundary controls (`EL_P1`, `EH_P1`, `DL_P1`)?
> 4. **Claim 4 (Capability-Matched Hierarchy–Prior Interaction $\Gamma_{\text{hier}}$)**: Enabled strictly by the complete **6-arm 2×3 factorial design** (`{Tree, OrdinaryFlat, MatchedRevision} × {NoPrior, WithPrior}`), tested in a separate Holm family without contaminating Claims 1–3.

### 0.3 Complete 6-Arm 2×3 Factorial Design (`U6_V6_ALL_ARMS`)
| Arm ID | Architecture | Prior Input | Concept Archive | Retroactive Revision Policy | Main / Retro Budget (`solves / cand / screen / aux`) |
|---|---|---|---|---|---|
| `U6_Tree_NoPrior` | Living Tree | Empty | Non-destructive + `sublates` DAG + envelope cache | 3-tier public Aufhebung DAG blanket $\to$ compatibility fallback | `32/128/256/224` + `4/24/0/32` when $\ge 1$ target (else `36/152/256/256`) |
| `U6_Tree_WithPrior` | Living Tree | Sanitized `PublicPriorPackage(t)` | Non-destructive + `sublates` DAG + envelope cache | 3-tier public Aufhebung DAG blanket $\to$ active prior links $\to$ compatibility fallback | Same |
| `AdaptiveFlat_NoPrior` | Ordinary Flat | Empty | Overwrites domain concept on mint | None (`0` retro) | Always full `36/152/256/256` |
| `AdaptiveFlat_WithPrior` | Ordinary Flat | Sanitized `PublicPriorPackage(t)` | Overwrites domain concept on mint | None (`0` retro) | Always full `36/152/256/256` |
| `AdaptiveFlat_NoPrior_MatchedRevision` *(NEW 6th arm)* | Strong Source-Aware Flat | Empty | Non-destructive flat archive + envelope cache (NO `sublates` DAG) | Strong 2-stage source-aware flat compatibility retrieval (`rel_gain_screen` across all open domains up to `32` `aux_evals`) | `32/128/256/224` + `4/24/0/32` when $\ge 1$ target (else `36/152/256/256`) |
| `AdaptiveFlat_WithPrior_MatchedRevision` | Strong Source-Aware Flat | Sanitized `PublicPriorPackage(t)` | Non-destructive flat archive + envelope cache (NO `sublates` DAG) | Strong 2-stage source-aware flat retrieval (active public prior links + `rel_gain_screen` across all open domains up to `32` `aux_evals`) | Same |

- **Development-Only Causal Attribution Diagnostic (`u6_v6_development` ONLY, NOT part of confirmation multiplicity)**:
  `U6_Tree_GraphDisabled_Diag` (run in `DH_P1` and `DH_P2` during the single V6 dev diagnostic round): identical to `U6_Tree_WithPrior` / `U6_Tree_NoPrior` (identical archive, envelope cache, `E2`/`E3`, certification, budgets), except Tier-1 `sublates` DAG blanket lookup is disabled ($\mathcal{T}_1 = \emptyset$), verifying directly that any `Tree` vs `MatchedRevision` separation is driven specifically by the public Aufhebung derivation DAG!

---

## 1. Inherited Frozen Foundations from `U6_FROZEN_SPEC_v5` (Unchanged Unless Explicitly Amended Below)

Unless explicitly amended in Sections 2–6 below, all mathematical contracts from [`U6_FROZEN_SPEC_v5.md`](./U6_FROZEN_SPEC_v5.md) remain **in full force verbatim**:
- **Appendix A (Evidence, Row Lifecycle, Certification, & Anti-Adaptive-Reuse)**: `SHA-256(row_uid)` 2/3–1/3 split (`18` `TRAIN` / `9` `FRESH_ASSESS` when $n \ge 18$, 100% `TRAIN` when $n < 18$); transitive `TRAIN`-only support-shift detection (`5% + 0.05` with active receipt, `30% + 0.30` major jump resets `TRAIN` window); non-resetting monotone `attempt_m`; exact one-sided Clopper-Pearson bound $p_{\text{LCB}}(K, 9; \alpha_m) \ge 0.50$ with $\alpha_m = 0.05 / (m(m+1))$; separate empirical screen `robust_residual_scale <= 0.85 * tol = 0.102`; single-use `FRESH_ASSESS -> SPENT_ASSESS -> ARCHIVED_TRAIN_ONLY`; `cache_reuse` / `incumbent_keep` never upgrade `certified_closure`.
- **Appendix B.1–B.4 (Exact Prefix-Free Wire Codec, Closed 23-Type / 179-Primitive Catalog, `S_4` Exact Float64 Orbit Equivariance, Continuous Surrogate vs Decoded Finalization, Exhaustive 3-State Termination, Aligned Robust MDL Revocation)**: Prefix-free `encode_bits(H, I)` with Elias-gamma + canonical zero-centered $10^{-3}$ symmetric parameter grid + `-0.0 -> +0.0` normalization; exact 23-type / 179-primitive catalog and Table B.3b involutions; literal byte-equality orbit construction; `HardEvalBudget` (`<= 120` `(f, g)` calls/solve), `OK / OPT_TRUNCATED / OPT_FAILED` fail-closed termination, initializer eval charging; 4-condition relation revocation rule (`OK` only, $\Delta J_{\text{tr}} \ge 6.644$ bits, $\Delta \mathcal{L}_{\text{val}} > 1.0$ bit, zero-centered relative scale $\ge 1.50$).
- **Appendix C.1–C.2 (Track-B 6 Textbook Laws, Track-A 15 Mechanisms, Rigorously Certified Two-Stage False-Prior Constructor)**: Zero truth resampling; exact `fractions.Fraction` Path 1A, outward-rounded kink-split cell-interval Path 1B, and Table C.2b universal Stage-2 proofs ($\underline{\rho}_{\text{uniform}} \ge 0.3128 > 0.301$), acceptance governed EXCLUSIVELY by $\underline{\rho}_{\text{cert}} \ge 0.301$.

---

## 2. Formally Registered Engine Repairs & Algorithm Amendments (`E1`–`E4`)

### 2.1 `E4` (Repair) — Non-Shadowing Receipt Digest & Fresh G0 Receipt Pin
- Rename `u6_prior_quarantine.scope_guard_digest(registered_scope)` $\to$ `registered_scope_digest(registered_scope)` across all scope-ledger call sites.
- Restore canonical `u6_coding_and_eb.scope_guard_digest(model)` for `AssessmentReceipt.scope_guard_digest` (verified by `G0 #15`: `u6_prior_quarantine.scope_guard_digest is u6_coding_and_eb.scope_guard_digest`).
- Pin fresh V6 G0 receipts on the final V6 code pin.

### 2.2 `E3` (Algorithm Amendment) — General Shared Phase-1a Screening & Symmetric Envelope Cache
Applied identically to **ALL 6 ARMS** (zero domain-, event-, lineage-, or type-specific exceptions):
1. **Phase-1a Zero-Solve Frozen Concept Transfers (`refit_flag = 0`)**: Evaluated unconditionally across all guard-eligible active concepts (charging `+1` `cand_eval`, `0` solves).
2. **Phase-1a Active Refit Eligibility Gate (`refit_flag = 1`)**: An active concept's best-screened matching orbit `chosen_orb` may consume one of the `4` Phase-1a `active_refit` solves **iff** its global public screening rank satisfies:
   $$\text{orbit\_rank}(\text{chosen\_orb}) < K_{\text{refit\_screen}}, \qquad K_{\text{refit\_screen}} = 36$$
   (matching the common per-event solve budget `36`; `0`-indexed rank among all screened legal catalog orbits sorted by `(-round(s_screen, 12), type_id, canonical_sig_tuple)`). Unused Phase-1a solve capacity remains available to Phase 1b / Phase 2 / Phase 3 within the common `36`-solve cap. Event-level phase caps persist across active-query continuations.
3. **Symmetric Phase-1a Concept Ordering Between `Tree` and `MatchedRevision`**: Both `U6_Tree_*` AND `AdaptiveFlat_*_MatchedRevision` cache each minted concept's descriptive `TRAIN`-only `origin_train_envelope` and pass the **exact same** `_preferred_concepts_for_domain(domain_id, X_tr)` L1-gap ordering to Phase 1a (so Phase 1a introduces ZERO ordering confound into the primary `Tree` vs `MatchedRevision` contrast!). Ordinary `AdaptiveFlat_*` does not maintain a historical archive or envelope cache.

### 2.3 `E2` (Algorithm Amendment) — Symmetric Wire-Decoded Aligned Huber MDL Retroactive Selection & Replacement
Applied **identically** to **BOTH `U6_Tree_*` AND `AdaptiveFlat_*_MatchedRevision`** inside the retroactive revision loop on target domain $d$'s current `TRAIN` rows $(X_{\text{tr}}, y_{\text{tr}})$ and current dictionary snapshot $I_t$:
1. **Candidates Evaluated (Every Evaluation Charged!)**:
   - **Incumbent $h_{\text{inc}}$**: Current deployed model `dep.model` on domain $d$ (if present). Re-encode and round-trip verify under the **CURRENT dictionary snapshot $I_t$** to obtain its **current legal prefix-free bit length** $L_{\text{pf}}(h_{\text{inc}} \mid I_t) = \text{len}(\text{encode\_bits}(h_{\text{inc}}, I_t))$. **Prefix-Monotone Dictionary Ordering Invariant**: `I_active` is strictly append-only in `mint_seq` order AND `I_prior` is strictly append-only in **`(release_event_idx, template_id, template_version)`** order (replacing V5's pure lexicographic `I_prior` order so mid-stream event-indexed prior releases strictly append without shifting any historical `ref_index`!). Assert `decode_bits(encode_bits(h_inc, I_t), I_t)` preserves exact `ast_structure_digest` and `decoded_params_digest`. Evaluate $h_{\text{inc}}(X_{\text{tr}})$ charging **`+1` `retro_cand_eval`** (require `can_charge_retro_cand(2, 24)` before entering comparison).
   - **Zero-New-Target-Parameter Frozen Transfer $h_{\text{frozen}}$** (`source_tag = '01'`, `ref_index = c_idx`, `refit_flag = 0`): Valid iff `_is_frozen_transfer_equivariant` and `check_public_domain_guard` hold and `retro_cand_evals` allows `+1`. Evaluate wire-decoded $h_{\text{frozen}}(X_{\text{tr}})$ charging **`+1` `retro_cand_eval`**, `0` solves. *(Terminology note: "zero newly fitted target parameters" — donor's source-domain certificate NEVER transfers to target domain $d$.)*
   - **Refitted Transfer $h_{\text{refit}}$** (`source_tag = '01'`, `ref_index = c_idx`, `refit_flag = 1`): Run **iff** ($h_{\text{frozen}}$ unavailable OR `rob_err(h_frozen) > 0.35 * tol`) AND `can_run_retro_solve(spec.n_restarts, 4, 24)`. Fits `build_single_orbit(node.type_id, asc_r, X_tr)` (`0` screen evals; full `1` `retro_solve` + `fit_r.candidate_evals_charged` `retro_cand_evals` + `surrogate_fg_evals` charged!). Accepted into comparison pool iff `status in ("OK", "OPT_TRUNCATED")`.
   *(Exact candidate-eval headroom check: up to `4` targets × (`1` incumbent + `1` frozen + `4` max 2-restart refit = `6`) = `24` `retro_cand_evals`; combined with `32 * 4 = 128` main `cand_evals` gives `max_candidate_evals_per_event = 152` across ALL 6 arms, guaranteeing zero artificial candidate-eval starvation during either main search or retroactive revision!)*
2. **Common Adaptive Scale & Aligned Huber MDL Objective**:
   Let $\mathcal{C}_{\text{eval}} = \{h_{\text{inc}}\text{ (if present)}\} \cup \{h_{\text{frozen}}\text{ (if valid)}\} \cup \{h_{\text{refit}}\text{ (if valid)}\}$. Compute on $(X_{\text{tr}}, y_{\text{tr}})$:
   $$\widehat{\sigma}_t = \max\!\left(\min_{h \in \mathcal{C}_{\text{eval}}} \text{robust\_residual\_scale}\big(y_{\text{tr}} - h(X_{\text{tr}})\big),\; 0.15 \cdot \text{tol}\right),$$
   $$J_t(h) = \mathcal{L}_{\text{Huber,bits}}\!\left(y_{\text{tr}} - h(X_{\text{tr}});\; \widehat{\sigma}_t\right) + L_{\text{pf}}(h \mid I_t).$$
3. **Two-Step Decision Rule (Selection AND Replacement Both Use $J_t$)**:
   - **Step A (Candidate Selection — Frozen vs Refitted)**: Let $h^\star = \arg\min_{h \in \{h_{\text{frozen}}, h_{\text{refit}}\}} J_t(h)$ (deterministic tie-break: `(round(J_t, 12), round(rob_err, 12), L_pf, 0 if frozen else 1)`).
   - **Step B (Incumbent Replacement)**: If `dep` is absent, accept $h^\star$; otherwise replace $h_{\text{inc}}$ with $h^\star$ **iff** BOTH hold:
     $$J_t(h^\star) \le J_t(h_{\text{inc}}) - \tau_{\text{retro}} \quad (\tau_{\text{retro}} = 2.0\text{ bits}) \qquad \text{AND} \qquad \text{rob}(h^\star) \le \max\!\big(\text{rob}(h_{\text{inc}}) + 0.25 \cdot \text{tol},\; 0.45 \cdot \text{tol}\big).$$
4. **Authority & Epoch Invalidation**: Every accepted retroactive update increments `domain_epoch_id`, clears `active_receipt = None`, updates `routing_digest` / `dependency_digests`, and sets `permission_state = "trial_link"`, `certified_closure = False`, `can_be_donor = False`, `can_be_incumbent_fallback = False`.

### 2.4 `E1` (Repair + Explicit Public Topology Policy) — `U6_Tree` Aufhebung DAG Selector vs Strong Source-Aware `MatchedRevision`
Both retroactive-capable architectures share the **exact same open-target eligibility filter $\mathcal{U}_{\text{open}}$** on an abundant event on `source_domain`:
$$\mathcal{U}_{\text{open}} = \big\{d \in \text{observed\_domains} \setminus \{\text{source\_domain}\} :\; \neg \text{has\_ever\_received\_abundant}(d) \land \neg \text{certified\_closure}(d) \land |X_{\text{tr}}(d)| \ge 1\big\}.$$
Both reserve the **exact same** `4 / 24 / 32` retroactive sub-budget BEFORE main Phases 1–3 **iff** `is_abundant and len(U_open) > 0` (so BOTH `Tree` and `MatchedRevision` receive the exact same main-search budget on every event!). Both dynamically filter active prior links to exclude revoked relations and retired `(template_id, domain_id, registered_scope_digest)` entries (`_active_prior_domain_links(source_domain)` — empty in all `NoPrior` arms and after revocation in `P3`).

#### A. `U6_Tree` Explicit 3-Tier Public Topology-Priority + Bounded Fallback Policy (ZERO Hidden Labels, Full Index Metering!)
1. **Empirical Semantic Blanket Maintenance (Metered!)**:
   - Whenever any domain $d$ deploys a model with `winner.concept_id == cid` (whether `active_frozen` or `active_refit`), `U6_Tree` checks `canonical_asc_roles(winner) == canonical_asc_roles(nodes[cid].role_hint)` (strictly $S_4$-equivariant role-binding match). If equal, `U6_Tree` records $d \in \text{concept\_blanket\_domains}[cid]$ and charges **`+1` `main_aux_eval`** for index maintenance.
   - If domain $d$ later experiences a support shift (`support_shifted = True`) without yet obtaining certified closure on the new regime, $d$ **remains** in `concept_blanket_domains[cid]` as a historical empirical dependent of `cid` until certified on its new regime.
   - When `source_domain` certifies a new concept `C_new` superseding previously routed `C_prev` (`routing_table[source_domain] == C_prev`), `U6_Tree` adds acyclic edge `C_new -sublates-> C_prev` (preserving `C_prev` in `I_active`).
2. **3-Tier Retroactive Target Selection on Minting/Certifying `C_new` (Metered!)**:
   - **Graph Lookup Charge**: Charge **`+1` `retro_aux_eval`** to traverse $\operatorname{Anc}(C_{\text{new}})$ in `sublates_edges` and assemble Tiers 1–2.
   - **Tier 1 (Empirical Aufhebung Derivation Blanket — Hierarchical Structural Priority)**:
     $$\mathcal{T}_1 = \Big(\bigcup_{c \in \{C_{\text{new}}\} \cup \operatorname{Anc}(C_{\text{new}})} \text{concept\_blanket\_domains}[c]\Big) \cap \mathcal{U}_{\text{open}}.$$
     *(Strictly derived from public observations; works identically in `NoPrior` and `WithPrior`; zero hidden labels!)*
   - **Tier 2 (Active Public Prior Links — `WithPrior` only, empty in `NoPrior` and post-revocation `P3`)**:
     $$\mathcal{T}_2 = \big(\text{\_active\_prior\_domain\_links}(\text{source\_domain}) \cap \mathcal{U}_{\text{open}}\big) \setminus \mathcal{T}_1.$$
   - **Tier 3 (Bounded Compatibility Fallback)**:
     $$\mathcal{T}_3 = \mathcal{U}_{\text{open}} \setminus (\mathcal{T}_1 \cup \mathcal{T}_2).$$
   - **Execution**:
     1. Visit guard-eligible targets in **$\mathcal{T}_1$** (ordered by `(-round(latest_train_rob_err, 6), -last_seen_event_idx, creation_seq)`), then **$\mathcal{T}_2$** (same tie-break), applying the `E2` aligned-MDL revision routine (`+1` `retro_aux_eval` per target checked).
     2. ONLY if `retro_solves` and `retro_cand_evals` and `retro_aux_evals` remain after $\mathcal{T}_1 \cup \mathcal{T}_2$ AND $\mathcal{T}_3 \ne \emptyset$: screen remaining guard-eligible $d \in \mathcal{T}_3$ using the **exact same** cheap scale-invariant source–target compatibility function `rel_gain_screen(C_new; d)` below (charging `+1` `retro_aux_eval` per screened domain) and visit top-compatibility $\mathcal{T}_3$ targets until retro budget exhausts.
   - *(Note on `U6_Tree_GraphDisabled_Diag`: sets $\mathcal{T}_1 = \emptyset$, executing $\mathcal{T}_2 \to \mathcal{T}_3$ identically.)*

#### B. Strong Source-Aware Flat Retrieval Policy (`AdaptiveFlat_NoPrior_MatchedRevision` & `AdaptiveFlat_WithPrior_MatchedRevision`)
Retains ALL historical validated concepts + cached `origin_train_envelope`, with **NO** `sublates` DAG and **NO** ancestor-blanket table ($\mathcal{T}_1$ does not exist). When `C_new` is certified on `source_domain`:
1. **Stage A — Public Metadata + Affordable Scale-Invariant Source–Target Compatibility Screening (`0` solves, charged `+1` `retro_aux_eval` per screened domain!)**:
   - Compute `meta_linked = _active_prior_domain_links(source_domain) & U_open` (`WithPrior` only; empty in `NoPrior` and post-revocation `P3`).
   - Order $\mathcal{U}_{\text{open}}$ deterministically by `(-int(d in meta_linked), -round(latest_train_rob_err, 6), -last_seen_event_idx, creation_seq)`.
   - For each $d \in \mathcal{U}_{\text{open}}$ (stopping screen if `retro_aux_evals` reaches its `32`-eval cap, reserving at least `1` `retro_aux_eval` per top candidate or spending up to `min(len(U_open), 24)` screening evals so at least `8` `aux_evals` remain for actual revision attempts!):
     - Check `check_public_domain_guard(C_new.type_id, C_new.role_hint, X_d)`; skip if invalid (`0` cost).
     - Charge `+1` `retro_aux_eval`.
     - Compute `S_4`-equivariant data-canonical ridge-projection residual `rob_screen(C_new; X_d, y_d)` using `_canonical_semantic_roles_and_orbit_key` and `screening_basis_matrix(C_new.type_id, sem_roles, X_d)` (exact Table B.3 midpoint ridge, `0` solves!).
     - Compute **scale-invariant relative compatibility gain** (normalized against $d$'s current incumbent error `cur_err_d`, preventing bias toward low-variance distractors!):
       $$\text{rel\_gain\_screen}(d) = \frac{\text{cur\_err}_d - \text{rob\_screen}(C_{\text{new}};\, X_d, y_d)}{\max(\text{cur\_err}_d,\, \text{tol})}.$$
2. **Stage B — Source-Aware Revision Execution**:
   - Rank ALL screened guard-eligible domains by:
     `(-int(d in meta_linked), -round(rel_gain_screen(d), 6), -round(cur_err_d, 6), -last_seen_event_idx, creation_seq)`.
   - Visit domains in this ranked order (with **NO artificial 4-domain visit cap** on zero-solve frozen checks — bounded strictly by the shared `4` `retro_solves`, `24` `retro_cand_evals`, and `32` `retro_aux_evals` caps!), applying the **exact same `E2` aligned-MDL revision routine**!
   - *(Fairness check: When `M <= 24`, `MatchedRevision` screens 100% of open guard-eligible domains cheaply with `0` solves and `0` `cand_evals` wasted on incompatible distractors, uses public prior metadata identically to `Tree`, and can match or beat `Tree` whenever cheap source-target compatibility identifies the siblings!)*

---

## 3. Complete Information-Release Rule & 2×2 Factorial Benchmark Design

### 3.1 Strict Event-Indexed Information-Release Contract (Zero Indirect Leakage!)
Every `PriorTemplateSpec` and `PriorRelationSpec` carries an explicit integer **`release_event_idx`** (default `0`). At event `t`, **ALL `WithPrior` arms** receive ONLY the prefix view `public_prior_for_event(t) = {items with release_event_idx <= t}` (all `NoPrior` arms always receive `empty`):
- **Early Informative Structure (`I_early`: `EL_P1`, `EH_P1`, `TB_EL_P1`) — V5 Saturation Control**:
  - `T_A_high` (`release_event_idx = 0`, `public_min_epoch = 1` on `A1` and siblings `S_k` so it activates cleanly on Phase-B `S_high` shifts BEFORE `E_aufhebung` without contaminating Phase-A `S_low`!) + direct sibling relation(s) `rel_sib_k: (T_A_high -> T_A_high, target=opaque_id(S_k), scope="high", public_min_epoch=1, release_event_idx=0)` are supplied from `t = 0`, preserving V5's exact early-information control.
- **Delayed Informative Structure (`I_delayed`: `DH_P1..P4`, `DL_P1`, `TB_DH_P1..P3`)**:
  - At `t < E_aufhebung`: `T_A_high` and `rel_01(T_A_low -> T_A_high)` are **100% ABSENT** from `PublicPriorPackage` (zero template, zero relation, zero role binding, zero alias, zero `A_low -> A_high` metadata!). `T_A_low` targets **ONLY `A1[S_low]`** (NEVER `S1..S3`!). Cold-start priors (`T_C1, T_C2`), protected baseline (`T_B1`), and revocation targets (`T_N1, T_D1` + `rel_03, rel_04`) are released at `t = 0`, keeping cold-start prior value and revocation cleanly separable from delayed discovery!
  - At `t = E_aufhebung`: `(T_A_high, rel_01: T_A_low -> T_A_high)` is released strictly for **`A1[S_high]` ONLY** (ZERO sibling domain hints `S1..S3` at ANY event!). In `DH_P3` / `TB_DH_P3`, garbage template `G_0` and garbage relation `rel_01` targeting `A1[S_high]` likewise use `release_event_idx = E_aufhebung` so release timing carries zero regime signal!
  - **179-Skeleton Grammar Always Open**: All 6 arms always have full access to all 179 catalog skeletons at every event. If any Flat arm independently discovers `H_A` on a sibling before `E_aufhebung`, that lineage is retained and scored verbatim (zero rejection, replacement, or resampling!).
  - Programmatically enforced by **`G0 #15`**.

### 3.2 Explicit Population Generator for Revision Load & Symmetric Pool Structure (Track A)
For every lineage (`truth` sub-RNG, **ZERO truth resampling**):
1. Sample global $S_4$ covariate permutation $\pi$, coupled family $H_A \sim \text{Uniform}(\{9, 13, 19, 20, 21, 22\})$, and 5 distinct non-$H_A$ roles `(C1, C2, B1, N1, D1)` without replacement from `{8..22} \ {H_A}` (identical to V5).
2. **Sibling Domains (`Low Load`: `K_sib = 1` (`S1`); `High Load`: `K_sib = 3` (`S1, S2, S3`))**:
   - Each sibling $S_k$ uses the same structural law $H_A$ and same lineage covariate binding as `A1`, with **independently sampled specimen parameters** $\theta_{S_k} \stackrel{\text{iid}}{\sim} \Theta_{\text{true}}(H_A)$ (representing distinct physical specimens governed by the same law — e.g., different springs/gases/enzymes — so frozen transfer of $\theta_{A1}$ does not trivially shortcut revision and genuine refit solves are required!).
3. **Unrelated Scarce Distractors (`Low Load`: `K_dist = 0`; `High Load`: `K_dist = 8` (`U1..U8`))**:
   - Sample `8` distinct mechanisms without replacement from the `14` remaining Track-A mechanisms `{8..22} \ {H_A}` (explicit uniform population distribution — ZERO hand-picking against Flat!).
   - For each distractor $U_j$: sample its own independent active covariate binding uniformly without replacement from `{0, 1, 2, 3}` (before global $\pi$, preserving exact $S_4$ equivariance!), and sample true parameters $\theta_{U_j} \sim \Theta_{\text{true}}(H_{U_j})$.
4. **Symmetric Opaque Pool Protocol (Zero Structural Tells Between Siblings and Distractors!)**:
   - Assign all $M = K_{\text{sib}} + K_{\text{dist}}$ pool domains (`M = 1` in Low Load; `M = 11` in High Load) **randomly permuted opaque public domain IDs `P00..P{M-1}`** (mapping stored only in private evaluation ledger!).
   - Shuffle arrival order independently for **Phase A** and **Phase B** using the lineage `truth` RNG.
   - **Phase A (`M` scarce events, `n = 6` passive rows each, `allow_active_queries = False`)**:
     - Each sibling $S_k$ samples on $S_{A,\text{low}}$.
     - Each distractor $U_j$ samples on its own registered `low_box` if $H_{U_j} \in \{9, 13, 19, 20, 21, 22\}$, else on the deterministic inner `25%`-width sub-box `[lo + 0.125*span, lo + 0.375*span]` on each active axis of its `high_box` (strictly interior with positive singularity margins and guaranteed `> 30%` support shift into Phase B).
   - **Phase B (`M` scarce events, `n = 8` passive rows each, `allow_active_queries = False`)**:
     - Every pool domain (all `3` siblings AND all `8` distractors) shifts to its full `high_box` $S_{\text{high}}$, producing matched batch counts (`2`), matched row counts (`6 + 8`), and matched `support_shifted = True` / `domain_epoch_id = 1` across all `M` domains!
   - *(Any distractor $U_j$ that happens by chance to link to `C_low` at Phase A stays in the lineage and enters `C_low`'s blanket honestly — ZERO filtering!)*

### 3.3 Track-A 7-Condition Experimental Matrix (`35` Events in High Load; `15` Events in Low Load)
| Condition ID | Info Release | Load (`K_sib + K_dist`) | Prior & Noise | Events/Run | Role |
|---|---|---|---|---:|---|
| **`DH_P1`** | Delayed | High (`3 + 8 = 11`) | `P1` (clean, valid) | `35` | **Primary focal #1** (Prior + Rev + Hierarchy + $\Gamma_{\text{hier}}$) |
| **`DH_P2`** | Delayed | High (`3 + 8 = 11`) | `P2` (clean + `2` certified false rels `N1, D1`) | `35` | **Primary focal #2** (Hierarchy + Revocation + B1 safety) |
| **`DH_P3`** | Delayed | High (`3 + 8 = 11`) | `P3` (`6` certified garbage templates + `4` garbage rels) | `35` | **G3 adversarial garbage-prior non-inferiority** |
| **`DH_P4`** | Delayed | High (`3 + 8 = 11`) | `P4` (`P2` + independent `Bernoulli(0.12)` outliers) | `35` | **G4 outlier robustness stress** |
| **`DL_P1`** | Delayed | Low (`1 + 0 = 1`) | `P1` (clean, valid) | `15` | **2×2 Control: Delayed + Low Load (transfer control)** |
| **`EL_P1`** | Early | Low (`1 + 0 = 1`) | `P1` (clean, valid) | `15` | **2×2 Control: Early + Low Load (V5 saturation control!)** |
| **`EH_P1`** | Early | High (`3 + 8 = 11`) | `P1` (clean, valid) | `35` | **2×2 Control: Early + High Load** |

**Exact Track-A Event Sequence** (paired per lineage across conditions of the same load):
1. `E01_A1_low_abundant`: `A1` ($S_{A,\text{low}}$, `27` rows `18/9`, `allow_q=True`, probe `A1[low]`).
2. `E02_C1_cold_scarce`: `C1` ($S_{C1}$, `6` rows, `allow_q=False`, probe `C1[high]`, `cold_start`).
3. `E03A_pool_00 .. E03A_pool_{M-1}`: Shuffled Phase-A scarce pool (`6` rows, `allow_q=False`, probe own `phase_a` box, `pool_phase_a`).
4. `E03B_pool_00 .. E03B_pool_{M-1}`: Independently shuffled Phase-B scarce pool (`8` rows, `allow_q=False`, probe own `high` box, `pool_phase_b`).
5. `E04_B1_protected_abundant`: `B1` ($S_{B1}$, `27` rows `18/9`, `allow_q=True`, probe `B1[high]`, protected baseline).
6. **`E05_A1_high_aufhebung`**: `A1` ($S_{A,\text{high}}$, `27` rows `18/9`, `allow_q=True`, probes: `A1[high]`, **`S1..S{K_sib}[high]`** ($\in \mathcal{O}_{\text{rev}}$!), **`B1[high]`**).
7. `E06_A1_high_confirm`: `A1` ($S_{A,\text{high}}$, `27` rows `18/9`, `allow_q=True`, probe `A1[high]`).
8. `E07_C2_cold_scarce`: `C2` ($S_{C2}$, `6` rows, `allow_q=False`, probe `C2[high]`, `cold_start`).
9. `E08_A_post_scarce`: `A_post` ($H_A$ with $\theta_{A1}$, $S_{A,\text{high}}$, `6` rows, `allow_q=True`, probe `A_post[high]`, `post_rev_scarce`).
10. `E09_N1_scarce` (`6`, `allow_q=True`) & `E10_N1_abundant` (`27`, `allow_q=True`, revocation #1).
11. `E11_D1_scarce` (`6`, `allow_q=True`) & `E12_D1_abundant` (`27`, `allow_q=True`, revocation #2).
12. **`E13_A_lim_ancestor`**: `A_lim` ($H_A$ with $\theta_{A1}$, $S_{A,\text{low}}$, `6` rows, `allow_q=True`, probe `A_lim[low]`, **honest ancestor non-regression + MDL/compute efficiency diagnostic — ground truth remains $f_{\text{full}}$!**).
13. **`E14_terminal_check`**: `B1` ($S_{B1}$, `27` rows `18/9`, `allow_q=True`, probes: `A1`, **`S1..S{K_sib}[high]`** ($\in \mathcal{O}_{\text{rev}}$!), `B1`, `N1`, `D1`, `A_lim`).

### 3.4 Simultaneously Frozen Track-B (`u6_v6_confirmation_track_b`) Design
- **Honest Framing**: Separately implemented textbook-derived synthetic physics correspondence suite (`TB1`–`TB6`, explicit shared overlap with Table B.3 disclosed, ZERO parameters in priors, NOT real-world observational data).
- **4 Frozen Conditions × 6 Arms × $n = 24$ Lineages (`576` Confirmation Runs)**:
  - **`TB_DH_P1`** (Delayed + High Load `P1`), **`TB_DH_P2`** (Delayed + High Load `P2`, `1` certified false analogy on `N1`), **`TB_DH_P3`** (Delayed + High Load `P3`, `6` certified garbage priors), **`TB_EL_P1`** (Early + Low Load `P1` — V5 saturation control).
  - **High Load (`27` events/run)**: Sample `H_A` from `TB1..TB6`; remaining 5 TB laws provide both the 4 core roles `(B1, C1, C2, N1)` AND the **`5` unrelated physics distractors `U1..U5`** (independently sampled parameters & randomized covariates) alongside **`3` `H_A` siblings `S1, S2, S3`** (independently sampled specimen parameters) $\implies$ `M = 8` open scarce domains (`3` siblings + `5` distractors) competing for `4` retro solves! Every single one of the `8` pool domains uses its **exact registered textbook `low_box` in Phase A (`6` rows)** and shifts to its **`high_box` in Phase B (`8` rows)**, with randomized opaque IDs `P00..P07` and shuffled orders!
  - **Low Load (`13` events/run, `TB_EL_P1`)**: `1` sibling `S1` + `0` distractors, `T_HA` supplied at `t = 0`.

---

## 4. Aligned Endpoints, Sample-Size Rationale, Multiplicity Families, & Deterministic Gate Evaluator

### 4.1 Primary Revision Opportunity Endpoint ($\mathcal{O}_{\text{rev}}$) & Full-Stream Utility ($U_{\text{all}}$)
- **Utility per probe**: $U = 1 - \min(10, \text{RMSE}/\text{tol})/10 \in [0, 1]$ (`tol = 0.12`, 64 noiseless sealed probes).
- **Targeted Revision Opportunity Utility ($U_{\text{rev}}$)**: Prospectively defined strictly by generator structure (independent of any arm's performance; includes already-solved siblings, failed revisions, and zero-gain cases):
  $$U_{\text{rev}} = \frac{1}{2 K_{\text{sib}}} \sum_{k=1}^{K_{\text{sib}}} \Big(U(\text{E05\_aufhebung}, S_k) + U(\text{E14\_terminal}, S_k)\Big)$$
  (analogously `TB05_aufhebung` and `TB12_terminal` on Track B).
- **Core-Stream Utility ($U_{\text{core}}$)**: Equal-weighted mean over the `13` non-pool core events (`E01, E02, E04, E05, E06, E07, E08, E09, E10, E11, E12, E13, E14`; `11` non-pool core events on Track B) — directly comparable in scale and weight to V5's core stream without dilution from the `22` unprioritized Phase-A/Phase-B pool-setup events (`E03A/B`).
- **Full-Stream Utility ($U_{\text{all}}$)**: Equal-weighted mean of event utilities across ALL events in the condition (`35` in High Load, `15` in Low Load; `27` / `13` in Track B). **V6 freezes weights and practical thresholds together**:
  - $U_{\text{rev}}$ governs focal retroactive-revision & hierarchy endpoints ($\Delta_{\text{rev}}$ floor `+0.040`, $\Delta_{\text{hier}}$ floor `+0.025`, $\Gamma_{\text{hier}}$),
  - $U_{\text{core}}$ governs prior-value endpoints ($\Delta_{\text{prior}}$ floor `+0.025`), AND
  - $U_{\text{all}}$ (full 35-event stream) is reported unconditionally across every condition & arm AND enforces mandatory full-stream non-regression (`LCB_95 > -0.005`) and adversarial `G3` non-inferiority (`LCB_95 > -0.010`)!
- **Independent Inference Unit**: All events, domains, conditions, and arms from one lineage remain paired together. All CIs and two-sided $p$-values are paired-$t$ across independent lineages ($n = 48$ Track A, `t_crit_95 = 2.011741`; $n = 24$ Track B, `t_crit_95 = 2.068658`).

### 4.2 Sample-Size & Uncertainty Rationale (Prospectively Frozen, Zero Seed Extension!)
- From V5 `u6dev`, single-sibling paired SD on `E05_A2` was $\widehat{\sigma}_{\text{pair}} \approx 0.092$; averaging `3` siblings per lineage reduces within-lineage sampling variance to an anticipated planning range $\sigma_{\text{pair}} \in [0.060, 0.080]$.
- With declared practical floor **`m_hier = +0.025`** on $U_{\text{rev}}$:
  - **$n_{\text{conf}} = 48$ lineages (Track A)** yields planning $\text{SE} \approx 0.0087$–$0.0115$ (approximately `80%` two-sided power at $\alpha = 0.05$ for true effect `>= 0.029–0.033`, and `~50%` at exact floor `0.025`).
  - **$n_{\text{real}} = 24$ lineages (Track B)** serves as the secondary textbook-physics generalization suite.
  - **$n_{\text{dev}} = 16$ lineages (V6 `u6_v6_development`)** serves strictly for the single diagnostic & ablation check.
- **Total Run Counts**:
  - `u6_v6_development`: `16 × 7 × 6 = 672` runs (+ `16 × 2 × 2 = 64` dev-only `GraphDisabled_Diag` runs on `DH_P1`/`DH_P2` `WP`/`NoP` = `736` total).
  - `u6_v6_confirmation_track_a`: `48 × 7 × 6 = 2,016` runs (run **ONCE ONLY**).
  - `u6_v6_confirmation_track_b`: `24 × 4 × 6 = 576` runs (run **ONCE ONLY**).

### 4.3 Exact Multiplicity Families & Deterministic Verdict Hierarchy (Track A Confirmation, $n = 48$)
1. **Family 1 — Prior Value & Total Package Revision (`6`-contrast Holm-Bonferroni, $\alpha = 0.05$)**:
   - `DH_P1_delta_prior_core` (`Tree_WP - Tree_NoP` on $U_{\text{core}}$, floor `+0.025`)
   - `DH_P1_delta_prior_cold_start` (`Tree_WP - Tree_NoP` on `{E02, E07}`, floor `None`)
   - `DH_P2_delta_prior_core` (`Tree_WP - Tree_NoP` on $U_{\text{core}}$, floor `None`)
   - `DH_P4_delta_prior_core` (`Tree_WP - Tree_NoP` on $U_{\text{core}}$, floor `None`)
   - `DH_P1_delta_rev_vs_flat` (`Tree_WP - Flat_WP` on $U_{\text{rev}}$, floor `+0.040`)
   - `DH_P2_delta_rev_vs_flat` (`Tree_WP - Flat_WP` on $U_{\text{rev}}$, floor `+0.040`)
2. **Family 2 — PRIMARY Incremental Hierarchy vs Strong Source-Aware `MatchedRevision` (`4`-contrast Holm-Bonferroni, $\alpha = 0.05$)**:
   - `DH_P1_delta_hier_WP` (`Tree_WP - MatchedRev_WP` on $U_{\text{rev}}$, floor `+0.025`)
   - `DH_P1_delta_hier_NoP` (`Tree_NoP - MatchedRev_NoP` on $U_{\text{rev}}$, floor `+0.025`)
   - `DH_P2_delta_hier_WP` (`Tree_WP - MatchedRev_WP` on $U_{\text{rev}}$, floor `+0.025`)
   - `DH_P4_delta_hier_WP` (`Tree_WP - MatchedRev_WP` on $U_{\text{rev}}$, floor `None` — outlier stress)
3. **Family 3 — Capability-Matched Hierarchy–Prior Interaction (`4`-contrast Holm-Bonferroni, $\alpha = 0.05$)**:
   - `Gamma_hier_DH_P1`, `Gamma_hier_DH_P2`, `Gamma_hier_DH_P3`, `Gamma_hier_DH_P4` on $U_{\text{rev}}$ (secondary interaction family; reported independently).
4. **Non-Contrast Safety & Non-Regression Gates**:
   - `G0_OK`: `16/16` G0 checks pass & `0 / 2,016` contract errors.
   - `CERT_SAFE_ALL_CELLS`: `affected_runs <= 3 / 48` (`6.25%` empirical cap, matching V5's `2/32 = 6.25%`; scaled `floor(0.0625 * n)` = `1/16` in dev, `3/48` in conf) across ALL `42` `(condition, arm)` cells; plus `Tree_WP` coverage `>= 0.65` (`DH_P1, DH_P2, DL_P1, EL_P1, EH_P1`), `>= 0.45` (`DH_P4`), and `operational_cert_error_rate <= 0.03` in ALL `7` conditions (including `DH_P3`).
   - `G2_REVOCATION_OK`: `protected_B1_violations == 0` across all `DH_P2` & `DH_P4` runs; `DH_P2` revocation `>= 0.90`, valid-prior destruction `<= 0.05`; `DH_P4` revocation `>= 0.85`, valid-prior destruction `<= 0.05`.
   - `G3_ROBUST_OK` (`DH_P3`): `LCB_95(U_all(Tree_WP) - U_all(Tree_NoP)) > -0.010`, `solves_ratio <= 1.15`, `evals_ratio <= 1.15`, `p3_tree_wp_cert_error <= 0.03`.
   - `FULL_STREAM_NONREG_OK`: `LCB_95(U_all(Tree_WP) - U_all(MatchedRev_WP)) > -0.005` AND `LCB_95(U_all(Tree_NoP) - U_all(MatchedRev_NoP)) > -0.005` AND `LCB_95(U_all(Tree_WP) - U_all(Flat_WP)) > -0.005` across `DH_P1, DH_P2, DH_P4`.
   - `E13_ANCESTOR_DIAGNOSTIC` (Non-gate diagnostic reported unconditionally): `delta_U`, `delta_L_pf_bits`, `delta_solves`, and `RMSE <= tol` rate on `E13_A_lim_ancestor`.
5. **Explicit Exhaustive 4-Outcome Deterministic Verdict Function**:
   - **`PASS_FULL_HIERARCHY`**: `G0_OK`, `CERT_SAFE_ALL_CELLS`, `G2_REVOCATION_OK`, `G3_ROBUST_OK`, `FULL_STREAM_NONREG_OK` ALL `True`; ALL `6` Family-1 contrasts pass (`LCB_95 > 0`, floor met, Holm `adj_p < 0.05` on standalone claims); AND ALL `3` focal clean Family-2 contrasts (`DH_P1_delta_hier_WP`, `DH_P1_delta_hier_NoP`, `DH_P2_delta_hier_WP`) pass (`LCB_95 > 0`, `mean >= +0.025`, Holm `adj_p < 0.05`).
   - **`PASS_COMPONENTS_AND_REVISION_NO_HIER_SUPERIORITY`**: All non-contrast safety/revocation/G3/non-regression gates AND Family-1 (`Prior Value + Total Revision vs Ordinary Flat`) PASS, while Family-2 (`Tree vs Strong Source-Aware MatchedRevision`) does NOT establish `+0.025` superiority (honest boundary-condition result; compute/auxiliary-eval contrast reported alongside!).
   - **`INCONCLUSIVE`**: All non-contrast gates PASS and zero `HARD_FAIL_CONTRAST` (`U_c < 0` or `mean < floor`), with remaining uncertainty on one or more required contrasts.
   - **`FAIL`**: Any non-contrast safety/revocation/G3/non-regression gate fails OR any required Family-1 contrast has `HARD_FAIL_CONTRAST`.
6. **Track-B Secondary Generalization Multiplicity ($n = 24$, `4`-contrast Holm family, $\alpha = 0.05$)**:
   `TB_DH_P1_delta_prior_core`, `TB_DH_P1_delta_rev_vs_flat`, `TB_DH_P1_delta_hier_WP`, `TB_DH_P2_delta_hier_WP`; plus `TB_DH_P3` non-inferiority (`U_all`), `TB_DH_P2` revocation/destruction, `TB_DH_P1_delta_hier_NoP`, and `TB_EL_P1` early saturation control reported unconditionally.

---

## 5. Fresh Namespaced Seed Protocol, Purpose-Separated Streams, & Finite Stopping Rule

### 5.1 Retired V5 Streams & Fresh V6 Cryptographic Namespaces
- **Formally Retired V5 Confirmation Ranges**: `30650000+` (`u6conf`) and `30750000+` (`u6real`) are **permanently retired** (never opened, verified excluded from all V6 runs by `G0 #8`).
- **Four Fresh V6 Versioned Namespaces** (deterministic `SHA-256` $\to$ 128-bit `SeedSequence` entropy, ZERO candidate-seed searching or resampling):
  - `u6_v6_public_fixtures`
  - `u6_v6_development` (`lineage_idx = 0..15`)
  - `u6_v6_confirmation_track_a` (`lineage_idx = 0..47`, **HARD-LOCKED** behind `APPROVED_GO_U6CONF_V6_FREEZE_TOKEN = None`!)
  - `u6_v6_confirmation_track_b` (`lineage_idx = 0..23`, **HARD-LOCKED** behind `APPROVED_GO_U6CONF_V6_FREEZE_TOKEN = None`!)

### 5.2 Purpose-Separated Paired Randomness Streams
Every stochastic draw uses an independent 128-bit seed derived via `int.from_bytes(SHA-256(f"hegel_u6_v6|{namespace}|{track}|L{lineage_idx:04d}|{purpose}|{extra}".encode("ascii")).digest()[:16], "big")`:
1. `truth`: global $S_4$ permutation, mechanism selection, true parameters, distractor sampling, opaque pool ID & phase arrival order (**paired identically across all conditions & all 6 arms**).
2. `passive_obs`: per-`(load_tag, event_idx)` clean covariates and Gaussian observation noise (**paired identically across all 6 arms**; `P1/P2/P3/P4` share identical underlying clean draws on the same load!).
3. `contamination`: per-`(load_tag, event_idx)` independent Bernoulli(`0.12`) outlier indicators, signs, and magnitudes (`P4` only).
4. `active_query`: per-`(domain_id, query_call_idx)` observation noise & optional `P4` outliers (independent of arm name!).
5. `sealed_probes`: per-`(load_tag, event_idx, probe_idx)` 64-point noiseless probe draws (strictly isolated from public streams!).
6. `cert_mc_audit`: per-`(event_idx, attempt_m, receipt_idx)` 4,096-draw formal `p_in` audit draws (strictly isolated!).

### 5.3 Simultaneous Freeze & Finite Stopping Rule
1. **Single Registered V6 Development Round**: After `6 Pro` Max grants `GO_BUILD_V6` and Codex `read-only` clears implementation (`0 P0 / 0 P1`, `16/16` G0 PASS), run **ONE** authorized `u6_v6_development` diagnostic sweep (`672` runs + `64` `GraphDisabled_Diag` causal-attribution runs).
2. **Bounded Bug/Audit Closure Only**: At most ONE correctness/audit fix pass if a genuine code/contract defect is uncovered — **ZERO** benchmark redesigns, distractor tweaks, or threshold adjustments driven by effect sizes!
3. **Simultaneous Freeze of Both Confirmation Tracks**: Freeze engine, all 6 comparators, Track-A + Track-B generators, information-release rules, budgets, endpoints, multiplicity, harness, and seed schedule at ONE exact commit signed off by BOTH Codex `read-only` (`0 P0 / 0 P1`) AND `6 Pro` Max (`GO_U6CONF_V6 = true`).
4. **One-Shot Confirmation & Complete Reporting**: Run `u6_v6_confirmation_track_a` (`2,016` runs) and `u6_v6_confirmation_track_b` (`576` runs) **ONCE ONLY** (resuming an interrupted run on the exact immutable pin is permitted; zero engine/scoring edits after viewing any confirmation outcome!). Report **ALL** registered outcomes, controls (`EL_P1, EH_P1, DL_P1, TB_EL_P1`), negative/null results, and boundary conditions completely, then **STOP** and proceed to manuscript drafting.

---

## 6. Complete 16-Check Deterministic `G0` Verification Manifest (`u6_v6_public_fixtures` Only)

| # | G0 Check Name | Exact Acceptance Criterion |
|---:|---|---|
| 1–14 | Inherited V5 `G0 #1..#14` (upgraded to V6) | All 14 V5 invariants upgraded to **6 arms**, fresh V6 cryptographic stream-disjointness (`G0 #8`: disjoint from ALL U4, V5, retired `30650000+`/`30750000+`, and across all 6 sub-stream purposes + exact cross-arm pairing!), `E1–E4`, and V6 4-outcome gate evaluator fixtures (`G0 #12`). |
| 15 | `15_v6_delayed_release_e2_snapshot_and_e4` | Verifies: (a) ZERO `H_A.high_type_id` template/relation/role/alias exists in `PublicPriorPackage(t)` for any `t < E_aufhebung` in ALL `Delayed` conditions and ZERO sibling domain hints exist at any event; (b) symmetric opaque pool IDs, `(6+8)` batch counts, and matched Phase-A$\to$B support shifts across all siblings & distractors; (c) `u6_prior_quarantine.scope_guard_digest is u6_coding_and_eb.scope_guard_digest`; (d) prefix-monotone `(release_event_idx, template_id, template_version)` `I_prior` ordering guarantees zero historical `ref_index` shift across mid-stream releases, and `E2` recomputes incumbent $L_{\text{pf}}(h_{\text{inc}} \mid I_t)$ under current snapshot $I_t$ across a power-of-2 $|I_{\text{active}}|$ width boundary, selects frozen-vs-refit AND incumbent replacement via $J_t$, and charges every evaluation. |
| 16 | `16_v6_6arm_selector_separation_and_metering` | End-to-end 1-lineage smoke on `u6_v6_public_fixtures` (Track A `DH_P1`/`EL_P1` + Track B `TB_DH_P1`) across all **6 arms + `GraphDisabled_Diag`**: verifies `0` contract errors, `0` cap overruns, `WithPrior(empty) == NoPrior` bit-for-bit on ALL THREE architectures (`Tree`, `Flat`, `MatchedRevision`), exact `S_4` & domain-renaming equivariance of Tree's semantic blanket and MatchedRevision's scale-invariant `rel_gain_screen`, explicit `aux_eval` metering of Tree index insertions/lookups, and verified Tier-1 selector separation vs `GraphDisabled_Diag` strictly from public Phase-A observations. |
