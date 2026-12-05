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

## 3. Authoritative Specification & Execution Plan (Prospective V6 Amendment)

- **Sealed V5 Development Record (Preserved Intact, Never Overwritten)**:
  - `workflow/01_plan/U6_FROZEN_SPEC_v5.md` (`9d419b5461cfb6478...`), engine pin `9810b5150`, 14/14 G0 receipts `398cff534`, 320-run `u6dev` archive `3a2c9a659`, `6 Pro` Max Strategic Fork consultation & reconciliation note `8d5320062`.
  - V5 `u6dev` verdict: **`FAIL`** (`G0/CERT_SAFE` PASS; strong prior value, `100%` revocation with `0%` valid destruction in `P2`/`P4`, `0/1,917` MC-flagged `p_in` receipts; negative architectural result `P1_delta_arch_overall = -0.0003`, `Hier_* = 0.0000`, `G3` missed by `0.0005`). V5 confirmation seeds `30650000+` and `30750000+` remain **100% unopened and formally retired**.
- **Active Authoritative Specification (`U6_FROZEN_SPEC_v6`, PI-Approved Path B with 6 Arms)**:
  - Spec: `workflow/01_plan/U6_FROZEN_SPEC_v6.md`
  - Provenance Ledger: `workflow/01_plan/U6_V5_TO_V6_AMENDMENT_LEDGER.md` (discloses every change + `batch_016` and exploratory `batch_017` dev runs verbatim).
  - **6-Arm 2×3 Factorial Design**: `{U6_Tree, AdaptiveFlat, AdaptiveFlat_MatchedRevision} × {NoPrior, WithPrior}` + dev-only `U6_Tree_GraphDisabled_Diag` causal ablation.
  - **Core V6 Pillars**: Registered `E1–E4` (metered 3-tier public Aufhebung DAG selector vs strong scale-invariant `rel_gain_screen` source-aware `MatchedRevision`; symmetric `E2` wire-decoded aligned Huber MDL with prefix-monotone `I_prior` & current-snapshot incumbent re-encoding; general shared `E3` Phase-1a screening & symmetric envelope cache; `E4` non-shadowing `registered_scope_digest`); strict event-indexed `release_event_idx` 2×2 information × load matrix (`DH_P1..P4`, `DL_P1`, `EL_P1`, `EH_P1` on Track A; `TB_DH_P1..P3`, `TB_EL_P1` on Track B); honest `E13` ancestor non-regression + MDL/compute diagnostic; aligned $U_{\text{rev}}$ / $U_{\text{core}}$ / $U_{\text{all}}$ endpoints with 4-outcome deterministic verdict; fresh cryptographic V6 namespaces (`u6_v6_public_fixtures / development / confirmation_track_a / confirmation_track_b`, `n=48` Track A / `n=24` Track B) with 6-purpose paired randomness streams.
- **Strict Finite Stopping Rule & Workflow Governance (`research-relay-workflow`)**:
  - Round 10 (`batch_018_u6_v6_prospective_spec`): Codex `read-only` spec audit + ChatGPT `6 Pro` Max **`GO_BUILD_V6`**.
  - Implement V6 6-arm engine, 2×2 Track-A & Track-B generators, 16/16 G0 suite, and sweep harness -> Codex `read-only` exact-pin audit (`0 P0 / 0 P1`) -> **ONE** authorized `u6_v6_development` diagnostic sweep (`672` + `64` diag runs) + at most ONE bounded bug/audit closure pass -> Simultaneous Track-A + Track-B freeze (`0 P0 / 0 P1` Codex + `6 Pro` Max `GO_U6CONF_V6`) -> Single locked `u6_v6_confirmation_track_a` (`2,016` runs) + `u6_v6_confirmation_track_b` (`576` runs) -> Complete honest reporting -> `paper-writing-relay`.
