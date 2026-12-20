# Hegel-Dual | Locked M0 Protocol Specification (v2.2 — Post-Tier-2 Final Closure)

**Date**: 2026-12-21  
**Branch / Namespace**: `feat/hegel-dual-rsi`, isolated namespace `hegel_dual/` and `tests/hegel_dual/`.  
**Legacy & Holdout Isolation**: **0 bytes** modified in `Hegel Machine/` or any pre-existing file; 400-target CTMR confirmation holdout (`cai_v3/holdout_v2_manifest.json`) remains **100% sealed and unread**.  
**Live Spend Authorization**: **`$0` / `0` live LLM calls**. M0 establishes mechanism feasibility, soundness, exact parity, and causal observability ONLY (no efficacy claim).

---

## 0. Explicit Development Amendment History (Transparent Versioning — Closes `T2-03`)

This protocol is a **versioned development specification**; prior revisions remain immutable in Git history and are NEVER presented as a single untouched prospective lock:

| Revision | Git Commit | Scope of Documented Amendment |
|---|---|---|
| `v2.1-initial` | `95276ec4d` | Initial post-Turn-2 M0 lock closing `A01–A05` (Arena A splits/aggregation, Lean `4.35.0` slices, 16-unit table, `P000..P111`, 60-node/56-edge replay, `D01–D11`). |
| `v2.1-amended` | `11b4d0aa7` (retained at `411785556`) | Added explicit uniform `NULL_PRIOR` leave-group-out `P000` calibration convention, unconditional transitive Lean constant-dependency quarantine, challenge-independent Arena B grammar, and Ed25519 decision-sheet signature binding. |
| `v2.2-final` | *(this document)* | Explicitly freezes: (1) `unverified_neg_proposal` priority placement & complete masking truth table (§1); (2) immutable experiment-wide statistical test descriptor $\mathcal{D}_j$ & allocation authority closing `T2-04A` + `T2-04B` (§2); (3) full numerical prediction & commitment-digest reconstruction inside `audit_predictions()` closing `T2-02` (§3); and (4) automated artifact-derived handoff generation closing `T2-01` (§4). All unamended provisions of `HEGEL_DUAL_M0_PROTOCOL_V2_1.md` remain binding in full. |

---

## 1. [T2-03] Frozen Policy Priority Order & Complete Masking Truth Table

Every fixed policy `P_{b0 b1 b2}` (`P000..P111`, where `b0 = probe_first`, `b1 = extend_first`, `b2 = late_defer`) is a **total deterministic function** from visible state features `x_{e,t}` to a canonical 5-tuple `ActionTuple(op, claim_id, witness_id, guard_id, probe_slot)`.

### 1.1 Exact Six-Level Priority Order (Binding Across `policies.py` AND `flat_exact.py`)

1. **Priority 1 — Initial Offer**: If `!prior_offered` and `budget >= 1`, emit `OFFER_PRIOR(pending_prior_or_null)` (`1` unit).
2. **Priority 2 — Prior-Verified Contravariant Negative Link (`z`-Coupled Branch)**: Fires **ONLY** when `checked_neg_link != None` (strictly requiring a live `T_MINUS_C0` source AND a matching LIVE verified map receipt ALREADY committed in `state.certified_maps` at an earlier step `t' < t`):
   - `b0 == 0` (`P0xx`, reuse-first) and `budget >= 1`: emit `REUSE_WITNESS(claim_id, witness_id, map_id)` (`1` unit cached certified map);
   - `b0 == 1` (`P1xx`, probe-first) and `next_probe_slot != None` and `budget >= 2`: emit `REQUEST_PROBE(next_probe_slot)` (`2` units); else fall through to `REUSE_WITNESS` if affordable.
3. **Priority 3 — Prior-Verified Covariant Positive Link (Never Masked)**: Fires when `checked_pos_link != None`:
   - `b0 == 0` and `budget >= pos_cost`: emit `REUSE_WITNESS(...)`;
   - `b0 == 1` and `next_probe_slot != None` and `budget >= 2`: emit `REQUEST_PROBE(...)`; else `REUSE_WITNESS` if affordable.
4. **Priority 3.5 — Unverified Transport Map Proposal (Non-`z`-Coupled Verification Step, Identical Across `P0xx` and `P1xx`)**: Fires when `unverified_neg_proposal != None` and `budget >= 2`:
   - Emit `REUSE_WITNESS(claim_id, witness_id, map_id)` (`2` units new map check, identical for all 8 policies!). Succeeding commits `T_MINUS_C0` AND caches the verified map receipt into `state.certified_maps`; failing debits `2` units and records `TRANSPORT_REFUSED`.
5. **Priority 4 — Failure Revision (`local_repair` vs `extend_first`)**: Fires when `needs_revision == True`:
   - `b1 == 0`: `RESTRICT_AND_REVERIFY` (`3` units) if guard available & affordable, else `EXTEND_ONCE` (`4` units) if unused & affordable;
   - `b1 == 1`: `EXTEND_ONCE` (`4` units) if unused & affordable, else `RESTRICT_AND_REVERIFY` (`3` units) if guard available & affordable.
6. **Priority 5 — Deferral vs Probing / Candidate Attempt**:
   - `b2 == 0` (early defer): emit `ABSTAIN_OR_STOP("EARLY_DEFER")` if `risk_flag` or (`budget <= 4` and fallback dominates unresolved attempt); else `ATTEMPT_CANDIDATE` (`2` units) / `REQUEST_PROBE` (`2` units) as legal;
   - `b2 == 1` (late defer): continue legal `ATTEMPT_CANDIDATE` / `REQUEST_PROBE` until `budget < 2` or no legal action remains, then emit `ABSTAIN_OR_STOP("NO_LEGAL_ACTION")`.

### 1.2 Complete Training-View Masking Truth Table (`View_z(x_{e,t})`, Exhaustive Over All 18 `VisibleFeatures` Fields)

| Exact `VisibleFeatures` Field (`hegel_dual/core/schema.py:235-253`) | `z = 1` (Full View) | `z = 0` (Masked Training View) | Runtime Execution / Safety Gate |
|---|---|---|---|
| `budget` | Visible | Visible (unchanged) | Unchanged |
| `prior_offered` | Visible | Visible (unchanged) | Unchanged |
| `pending_prior` | Visible | Visible (unchanged) | Unchanged |
| `claim_id` | Visible | Visible (unchanged) | Unchanged |
| `resolved` | Visible | Visible (unchanged) | Unchanged |
| `checked_neg_link` *(and any direct derived copies)* | Visible (live prior-verified `CheckedLink`, `cached=True`) | **`MASKED_NEG_LINK`** | Unchanged (online verifier & runtime never masked) |
| `checked_pos_link` | Visible | Visible (unchanged) | Unchanged |
| `unprobed_slot` | Visible | Visible (unchanged) | Unchanged |
| `needs_revision` | Visible | Visible (unchanged) | Unchanged |
| `guard_id` | Visible | Visible (unchanged) | Unchanged |
| `extension_id` | Visible | Visible (unchanged) | Unchanged |
| `extension_used` | Visible | Visible (unchanged) | Unchanged |
| `risk_flag` | Visible | Visible (unchanged) | Unchanged |
| `fallback_better` | Visible | Visible (unchanged) | Unchanged |
| `untried` | Visible | Visible (unchanged) | Unchanged |
| `statistical_status` | Visible | Visible (unchanged) | Unchanged |
| `raw_failures` | Visible | Visible (unchanged) | Unchanged |
| `unverified_neg_proposal` | Visible | **Visible (NEVER masked!)** | Unchanged |

---

## 2. [T2-04A + T2-04B] Experiment-Wide Statistical Allocation Authority & Immutable Descriptor $\mathcal{D}_j$

Closes BOTH cross-registry abandonment (`T2-04A` / `P1-03`) AND same-registry claim/context reassignment (`T2-04B`):

1. **Single Experiment-Wide Allocation Authority**: Every prospective statistical test is registered under ONE immutable `experiment_id` allocation authority created BEFORE any loss is observed. The authority spans all views, arms, episodes, forks, and restarts — a fresh episode state MUST NOT reset or substitute a foreign ledger!
2. **Immutable Test Descriptor $\mathcal{D}_j$ (Frozen Before First Observation)**:
   $$\mathcal{D}_j = (\text{experiment\_id},\; j,\; \text{variant\_id},\; m_j,\; \text{claim\_id},\; \text{claim\_version},\; \text{param\_scope},\; \text{context\_digest},\; \text{estimand},\; \text{bound},\; \text{units},\; p_j,\; \text{stake\_rule},\; \mathcal{B}_j,\; \text{reveal\_order},\; \text{missingness\_policy})$$
   - Every statistical submission — including the **first submission** for index `j` — MUST carry a descriptor matching the authority's registered $\mathcal{D}_j$ AND matching the active action's `(claim_id, claim_version, param_scope, context_digest)`.
   - Reassigning a process registered for `(q, v1)` to `(wrapper, v2)` MUST fail closed with `PROMOTION_DENIED` and `0` evidence writes!
   - A different claim/context/parameter scope requires its own distinct test index allocation (`j' != j`) with its own alpha spend $\alpha_{j'} = 0.05 / [j'(j'+1)m_{j'}]$.
3. **Append-Only Global Continuity Ledger**:
   - Tracks offered indices, globally consumed block IDs (preventing outcome-dependent dropping or renaming of a consumed block), declared pre-outcome unavailability, predictable next stakes, first-crossing persistence, alpha spending, and monotone head history per `j`.
   - Shared forks may advance the same ledger head once; stale forks, abandoned branches, duplicate checkpoint recoveries, newly constructed authorities reusing an already-registered `experiment_id`, foreign replacement ledgers (even on a previously unsubmitted index `j=2`!), changed scope/context, renamed consumed blocks, hidden deletions, and post-restart resets MUST ALL return `PROMOTION_DENIED` with `0` evidence writes.
4. **Independent Verification in `Flat-Exact`**: `hegel_dual/controls/flat_exact.py` MUST enforce all descriptor, experiment-authority, consumed-block, and monotone-head invariants via its **own independent flat relational tables** (NEVER merely delegating admission checks to `core/betting.py`'s mutable registry!).

---

## 3. [T2-02] Full Numerical Prediction & Commitment-Digest Reconciliation

`hegel_dual/runner/reconciliation.py` `audit_predictions(...)` MUST fail closed unless ALL of the following pass across EVERY Arena A execution:
1. Exact fit-lineage & training-group reconciliation (`pred.trained_on == fits[pred.fit_id].groups`, `group_key not in pred.trained_on`);
2. **Full independent numerical reconstruction** of every predicted value (all `19,556` rows) from raw verified dataset bytes, deterministic basis functions, and `205` SVD fits (`rcond=1e-12`, rounded `1e-12`), matching the logged predictions within `0` rounding ulp (exact float equality on rounded canonical outputs);
3. **Pre-reveal & terminal commitment-digest verification** (`221/221` paid probe commitment digests AND every unopened terminal group commitment digest verified against the reconstructed prediction vectors);
4. **Independent raw-input score recomputation** verifying all `88` Arena A episode returns $r_e$;
5. Mandatory negative control in `tests/hegel_dual/test_m0_full.py`: replacing a copied group's prediction vector with all `42.0` while preserving event history MUST be rejected by `audit_predictions(...)`!

---

## 4. [T2-01] Automated Artifact-Derived Handoff & Clean Revision Preservation

- Preserve the historical `411785556` signed artifacts unchanged in `workflow/m0_run_411785556_archive/`.
- Generate the canonical M0 handoff report (`workflow/m0_run/m0_handoff_summary.md`) **programmatically directly from the 9 verified signed artifact files + `m0_decision_sheet.json`** (zero manual number transcription).
- Re-run fresh clean offline M0 qualification on the committed `v2.2` revision (`git_tree_dirty == false`, `clean_revision == true`, `verify_decision_sheet(require_clean_git=True) == True`) without transferring the `411785556` signature to changed code.
