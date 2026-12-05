# Research Roadmap — Hegel Machine U6 (Budget-Constrained Compositional Revision, Aligned Robust MDL Revocation, & Calibrated Holdout Certification)

> **Hard Isolation Guarantee**:
> - **Paper-1 Sealed U4** (`m11_*`, `m12_*`, `u4_*`, `test_u4_*`) is **100% SEALED** (`0` edits ever).
> - **Paper-2 Sealed U5** (`src/hegel_machine/u5/*`, `tests/test_u5_*`, `scripts/run_u5_*`, `workflow/03_diagnosis/batch_001..008/*` pinned at `a10cff195` / `274730ce7` on branch `paper2/hegel-u5-tree-duality`) is **100% SEALED** (`0` edits ever).
> - **U6** is a prospectively registered, independent follow-up study on branch `paper2/hegel-u6-budgeted-aufhebung` in its own namespace (`src/hegel_machine/u6/`, `tests/test_u6_*`, `scripts/run_u6_*`) with provably disjoint seeds (`30450000+` smoke/calib, `30550000+` Track-A dev, `30650000+` Track-A conf, `30750000+` Track-B physics conf).

---

## 1. Scientific Origin & Trace-Supported Diagnoses from Sealed U5

In sealed **U5** (`512` locked confirmation runs, $n = 32$ paired lineages, dual-audited `CODE_STAGE_COMPLETE` at `a10cff195`), moving bidirectional external-prior docking to the living-tree layer established `G0 PASS`, `G3 PASS` (`delta_cum = -0.000283`, `LCB = -0.000860 > -0.01`), Holm-significant architectural contrasts (`P2` Event-4 `+0.25817`, `P1` `+0.01471`, `P2` `+0.00979`), and positive 2×2 additive interaction $\Gamma_{\mathrm{P1}} = +0.01235$ (`adj_p = 0.02731`), while honestly failing the preregistered conjunction (`G1 FAIL`, `G2 FAIL`, `G4 UNCERTAIN`).

Post-freeze read-only trace forensics yielded four working mechanism hypotheses motivating U6:
1. **Small-Library Compression**: U5's 17-skeleton library fit within its 48-solve cap ($17 < 48$); `Tree_NoPrior` reached `0.9041` (`0.9414` on 11/12 events), compressing incremental prior headroom.
2. **Absolute-Cutoff Revocation**: All 8 missed `P2` revocations (`24/32 = 75%`) occurred on `E08_N1_abundant` (`rel_03`), where the fixed cutoff `max(0.65*tol, winner_rob + 0.35*tol)` missed 3–4× relative error ratios below `0.65*tol`.
3. **Destructive High-Field Sublation**: Replacing low-field ancestor concepts during high-field revision coincided with a `-0.0490` (`P1`) / `-0.0532` (`P2`) deficit relative to `AdaptiveFlat_WithPrior` on limiting-case domain `E11`.
4. **Fast-Path Closure Promotion**: Deterministic traces confirmed all 32 `E12` `B1_protected_full` false closures occurred when `cache_reuse`/`incumbent_keep` certified closure without a fresh holdout gate.

---

## 2. U6 Core Scientific Thesis (Falsifiable & Scoped)

> **Thesis**: Under a prospectively fixed, strictly closed compositional catalog (`23` template types $\to$ `179` canonical $S_4$-symmetric skeletons vs identical `36`-solve budget) and common computational limits, we test whether (1) quarantined structural prior information improves prediction under budget constraints and pure 6-row passive cold-start shots, (2) non-destructive Aufhebung historical-model retention and blanket revision improve continual revision beyond both ordinary `AdaptiveFlat_WithPrior` and a capability-matched flat revision control (`AdaptiveFlat_WithPrior_MatchedRevision`), (3) an aligned robust MDL decision rule reliably revokes outdated relations without exceeding `5%` valid-prior destruction, and (4) an exact distribution-free holdout coverage certificate paired with an empirical trimmed-RMS screen controls erroneous certification at non-vacuous coverage.

---

## 3. Authoritative Specification & Execution Plan

- **Authoritative Spec**: `workflow/01_plan/U6_FROZEN_SPEC_v4.md` (standalone complete freeze: `U6-R1-P0-01` verified CLOSED in Round 2; Round-2 `P1-01/02/03/08` verified CLOSED in Round 3; final 4 Round-3 implementation-contract blockers `U6-R3-P1-01..04` + 5 precision notes `A–E` closed verbatim with certified two-stage universal-guard false-prior constructor, exact continuous-vs-decoded & 3-state termination contract, exact float64 orbit equality + `swap_bit` semantic transport + sorted-`fsum` output, and work-conserving common `36`-solve budget across all 5 arms).
- **Two Evaluation Tracks (Frozen Simultaneously Before Opening Either Confirmation Track)**:
  - **Track A (`u6dev` $n=16$ diagnostic; `u6conf` $n=32$ primary confirmation)**: `512` primary runs (`2×2` factorial) + `128` 5th-arm `MatchedRevision` runs = `640` runs across complete 14-event compositional streams (`E01`–`E14`, explicit 15-row generator manifest `types 8..22`, coupled Aufhebung pairs `TA1`–`TA6`, pure 6-row passive cold-start `E02`/`E07`, high-field Aufhebung `E05`, certified revocation `E10`/`E12`, and limiting-case ancestor return `E13`).
  - **Track B (`u6real_physics_suite`, $n=16$ secondary confirmatory generalization suite)**: Separately implemented, textbook-derived synthetic correspondence suite over 6 verified common-grammar physics correspondences (`TB1`–`TB6`, $\widehat{\sup}_{S_{\text{low}}} \le 0.042$, GL16 fixed-role LB $\ge 0.30$), `192` primary + `48` 5th-arm = `240` runs across complete 12-event streams (`TB01`–`TB12`).
- **Strict Workflow Governance (`research-relay-workflow`)**:
  - Round 4 (`batch_012_u6_frozen_spec_v4`): `U6_FROZEN_SPEC_v4.md` review by ChatGPT Web `6 Pro` Max -> **`GO_BUILD`**.
  - Build `src/hegel_machine/u6/` + `14/14` G0 checks -> Tier-1 Codex `read-only` audit + Tier-2 `6 Pro` audit -> `u6dev` diagnostic -> Exact-pin freeze (`0 P0, 0 P1`) + `GO_U6CONF` -> Single locked `u6conf` + `u6real` confirmation -> Honest final sign-off -> `paper-writing-relay`.
