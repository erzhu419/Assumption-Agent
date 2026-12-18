# Milestone M1 (`G1`) Versioned Errata & Blueprint §7 Scope Ruling (`Hegel-2D-Formal / BPRR-2D`)

- **Date**: 2026-12-18
- **Branch**: `feat/hegel-2d-bprr`
- **Authoritative M1 v1.2 Preregistration Lock**: `f730573a5` (`M14_M1_PREREGISTRATION.md` SHA-256 `cbaba981debb800214d002eff968cd8b7573d9955354019dba602d51f5e59cf9`; `M14_M1_BENCHMARK_INVENTORY.json` SHA-256 `fdab281fff64ffbfdd65dfaea57e8251dd400d4f0a01a98fd78f35b9048c8aea`)
- **Authoritative M1 v1.2 Implementation & Evidence Commit**: `aaf475f1f3fb7cbf66943c6e401c398ed6c8ea50`
- **Authoritative v1.2 Evidence Run ID**: `8a2c3ba04e95113e35759a5cc6867684d32224928adcc288966b2c83c73891c6` (`schema_version = "m14_m1_evidence_v1_2"`, `M14_ALLOW_LIVE_LLM = "0"`, `experimental_dispatches = 0`)
- **Immutable Baseline Preserved**: `66/66` frozen assets (`M14_MARCH_MANIFEST.json`) and `20/20` M0 (`G0`) deliverables (`22a7e0cbd7d7ff3748462512ddc340d182b508da`) remain **0 bytes modified**.

*(This additive erratum and scope record intentionally leaves `M14_M1_PREREGISTRATION.md`, `M14_M1_BENCHMARK_INVENTORY.json`, `M14_BPRR_2D_ROADMAP.md`, `M14_BPRR_2D_HYBRID_BLUEPRINT.md`, and `Hegel Machine/docs/evidence/m14_m1/*` byte-for-byte immutable so all archived SHA-256 digests and `run_id` verification remain permanently reproducible.)*

---

## 1. Dual-Tier Gate `G1` Verification Record

- **Tier-1 Codex `gpt-6.3-astra @ ultra` (Part A, read-only)**: `P0 = 0`, `P1 = 0`, `P2 = 2` (non-blocking; see §2 Errata). Independently verified **283/283 (`100%`)** byte-identical serialized `m14-expr-v1` E0 expressions across all four historical parent-commit overlays (`H1` 69/69, `H2` 69/69, `H3` 68/68, `H4` 77/77) and pinned `mathlib4 @ 9837ca9d65d9de6fad1ef4381750ca688774e608`, plus all prior P0/P1/P2 closures.
- **Tier-1 Codex `gpt-6.3-astra @ ultra` (Part B, read-only)**: **`PART_B_VERDICT: PASS` (`P0 = 0`, `P1 = 0`, `P2 = 0`)**. Independently reconciled `19/19` source SHA-256s, `4/4` artifact SHA-256s, exact `run_id`, `2,210/2,210` cell accounting records (`1,980` main + `110` zero-demand + `120` single-thread audit), `0` unsafe publications across `2,020` sound records, `440/440` every-epoch (`E1` & `E2`) unlimited parity records, `405` main + `20` zero-demand negative-control faults, `120/120` stream means, `480/480` budget means, `1,332/1,332` paired contrasts, `48/48` `Exact_small_DAG_ref` cells (`0/480` violations), `190/190` Lake `5.0.0-1165156` builds (`0` failures), and `-W error` pytest suites.
- **Tier-2 ChatGPT Web `6.3 Astra Pro` (max) (`job_id = 83de15aa158e4da7`)**:
  - **`TIER2_G1_OFFLINE_VERDICT = PASS`** (`G1_OFFLINE_ENGINEERING_AND_RIGOR = PASS`, `M1_RERUN_REQUIRED = NO`).
  - **`M1_PRIMARY_SUPERIORITY = NOT_ESTABLISHED`** (`Flat-CAS`: utility/ops `TIE`, matched wall-clock `NULL_OR_INCONCLUSIVE`; `Lazy_demand_only`: utility `TIE`, matched ops & 75% wall-clock `LOSS`).

---

## 2. Versioned Errata for Archived M1 v1.2 (Two Non-Blocking Tier-1 P2 Findings)

Per Tier-2 ruling (`M1_P2_DISPOSITION = NONBLOCKING_ARCHIVED_ERRATA`), neither item affected any byte of the archived v1.2 benchmark data, so the immutable v1.2 evidence and hashes are preserved without a 4.5-hour rerun:

1. **Erratum E1 (`P2-R02` — Stale v1.1 header/metadata labels)**:
   - `Hegel Machine/docs/architecture/M14_M1_PREREGISTRATION.md` line 4 and `Hegel Machine/docs/architecture/M14_M1_BENCHMARK_INVENTORY.json` lines 565–570 still reference Amendment `v1.1` / audit report `48`.
   - **Authoritative Record**: Section 7 of `M14_M1_PREREGISTRATION.md`, `schema_version = "m14_m1_benchmark_inventory_v1_2"`, `schema_version = "m14_m1_evidence_v1_2"`, and Tier-1 v1.1 Part A report `54` / v1.2 reports `60` & `62` govern the archived v1.2 campaign (`run_id = 8a2c3ba04e95113e35759a5cc6867684d32224928adcc288966b2c83c73891c6`).
2. **Erratum E2 (`P2-R01` — Defensive strict-Boolean check in `m14_m1_stats.py:260`)**:
   - `_unlimited_row_passes` uses `bool(row.get("unlimited_oracle_pass"))` rather than literal `is True` and strict `type(v) is int and v == 0` checks.
   - **Verified Zero Data Impact**: Tier-1 Part A & Part B confirmed all `440/440` archived v1.2 sound unlimited records contain genuine Boolean `True` and two integer zeros.
   - **Required Cleanup Before Any Future Reuse**: Enforce literal `is True` and strictly typed integer zeros (`type(x) is int and x == 0`) with malformed-input regressions in any M2-B / downstream reuse of `m14_m1_stats.py`.

---

## 3. Mandatory Empirical Reporting Discipline (All Paper & Downstream References)

All downstream manuscripts, summaries, and design briefs citing archived M1 v1.2 MUST respect these four exact empirical boundaries:

1. **`G_11_formal` vs `Lazy_demand_only` Operation Accounting**:
   - Across all 180 cells, Proactive executes `3,307` demand + `470` completeness drain = `3,777` total checks vs Reactive's `2,853` demand + `891` drain = `3,744` total checks (`+33` net total checks; `421` of the `454` demand-op shift moved into unlimited completeness drains).
   - Across finite budgets (`144` cells), Reactive saves **`33` of `1,817` checks (`~1.82%`)** (`ops@0.75` `Δ = +0.340`, `p = 0.000977`; `ops@1.00` `Δ = +0.236`, `p = 0.00391`; `total_ops` `12.62 vs 12.39`, `p = 0.00391`) — statistically credible and operationally modest. Any causal churn attribution requires linked E1-verification / E2-invalidation trace proof.
2. **`G_11_formal` vs `Flat-CAS` Timing Boundary**:
   - The `255×` speedup (`0.0635 ms` vs `16.21 ms`) applies solely to `invalidate_or_scan_sec`. Including `index_build_sec` (`13.03 ms` vs `0.118 ms`) yields a net stage advantage of `~3.24 ms` against `~35 s` total elapsed time.
   - End-to-end matched-utility wall-clock differences (e.g., `e2e@1.00` `-0.384 s`, `95% CI [-0.978, +0.210]`, `p = 0.185`) are **inconclusive** — statistical equivalence is NOT proven.
   - Arm timers measure through in-memory publication (`in_memory_publish_sec`) and exclude durable checkpoint persistence; reserve durable-service latency claims for persistence-inclusive measurements.
3. **`Exact_small_DAG_ref` Scope Restriction**:
   - Mean normalized opportunity losses of `0.0173` (`~2.13%` of `0.8145`, strict `32`-cell subset `|V_pending| <= 20`) and `0.0160` (`~2.27%` of `0.7061`, full `M = 16` `48`-cell subset), with worst-case gap `0.0921`, apply ONLY to those `M = 16` subsets and MUST NOT be extrapolated to the full `144`-cell grid.
4. **Ablation & Sensitivity Nuance**:
   - `G_11_no_cas_history` conditional `e2e@1.00` (`132/144`) is `NULL_OR_INCONCLUSIVE` whereas complete-grid sensitivity (`144/144`) is `WIN` (`p = 0.0103`), while all primary verdicts agree between conditional and complete-grid estimands. Historical CAS utility gains concentrate entirely in `C4_cache_friendly_revert`.

---

## 4. Prospective Policy Pivot & Blueprint §7 Scope Ruling (`RULING_A_NARROWED_REACTIVE`)

- **Prospective Default Policy**: Formally adopt **`BPRR-2D-Reactive`** (`Lazy_demand_only`: declaration-level dependency-blanket invalidation, safe historical CAS, quarantine, active-demand prioritization, mandatory completeness checks, **speculative lookahead disabled**). Preserve all original M1 comparator identities and adverse outcomes transparently.
- **Blueprint §7 Scope Ruling (`RULING_A_NARROWED_REACTIVE`)**:
  - **Authorized Offline Next Step (Pending User Sign-Off)**: Offline M2-B design, frozen 8-family development suite, and 3-dispatch offline mock (`M14_ALLOW_LIVE_LLM = 0`). No additional M1 scaling or low-churn lookahead ablation is required first.
  - **Authorized M2-B Primary Research Question**: At fixed resource budgets, does marginal active downstream demand improve the allocation of proof and specification repair attempts across competing upstream failures while preserving formal semantic integrity?
    $$\Delta U = U(G_{11}^{\mathrm{formal,reactive}}) - U(G_{11}^{\mathrm{blind,reactive}})$$
    Both arms share the identical reactive scheduler, cache, eligibility rules, repair grammar, probability assumptions, tariffs, reservations, and verification rights; only the downstream-value signal used for repair selection may differ. If demand-blind ties or wins, relinquish the two-dimensional demand-coupling superiority claim under Blueprint §1.3 & §7.
  - **Live M2-B Execution Remains Strictly `HOLD` (`AUTHORIZED_LIVE_DISPATCHES = 0`)** until ALL 8 Tier-2 preconditions are satisfied:
    1. Reviewable immutable M1 archive & reporting errata (`aaf475f1f` + this document).
    2. Frozen reactive M2-B protocol & matched controls (explicitly distinguishing model-selected guards, model-generated proofs, and evaluator-supplied proofs beyond `m14_spec_revision.py`'s current `Nat` guard grammar).
    3. Eight disjoint development families with clean twins, controlled mutations, competing-demand forks, demand-reversal proof, leakage audit, and complete L1–L5 semantic protection.
    4. Full 3-dispatch offline mock passing rejection, timeout, insufficient reservation, crash recovery, and durable accounting.
    5. Fresh Tier-1 (`P0 = 0`) and Tier-2 live-release sign-off (retaining all 5 live arms, `NoLLM_Enum`, four-world attribution, and fixed zero-fit controller).
    6. Scale-safety tri-audit (`check-scale-safety` -> `record-scale-audit` -> `check-pre-experiment`).
    7. Single pinned account, CLI, and model (`gpt-6.3-astra`).
    8. Explicit user approval of scope, proposed future physical-call ceiling (`5 live arms × 8 families × max 3 physical dispatches = 120` max, zero extra allowance), and dollar budget.
  - **`M2-A` Status**: `DEFERRED`. **`M3` & Sealed Holdouts**: `SEALED_HOLD` (`0` bytes accessed).
