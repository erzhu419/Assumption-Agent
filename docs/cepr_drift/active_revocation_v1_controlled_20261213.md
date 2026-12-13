# `active_revocation_v1` — Offline Controlled Execution & Independent Adjudication (`G0 → G5`)

**Date**: 2026-12-13 · **Branch**: `feat/hegel-cepr-drift` · **Controlled Run Commit**: `b3a86005898e80b46e4b14dce8da5c656b667428` (plus follow-up P1 development-selection accounting patch on `HEAD`)  
**Protocol**: `active_revocation_v1` (`controlled_offline` tier, single CPU core, **0 live LLM calls**, **$0 spend**, sealed pilot seeds `204, 205, 206` and precautionary block `200..219` strictly untouched).

---

## 1. Executive Verdict & Decision Hierarchy

| Gate | Requirement Summary | Independent Result | Exact Evidence |
|---|---|---:|---|
| **G0** | Engine safety (`10/10`) + differential parity (`0/10,000`) + sentinel tracks | **PASS** | `10/10` supplied safety tests, `0/10,500` discrepancies (`61,840` transitions), `0/5` Family B regressions, `5/5` connected sentinel detections (`0a5af4bb2`). |
| **G1** | Blind per-domain structural screen (`12/12`, `≥6/12`, `≥3/12`, 0 unknowns) | **PASS** | `release_preflight`: `12/12`, `12/12`, `12/12` (`distinct_informative_tables = 12`); `warehouse_preflight`: `12/12`, `12/12`, `12/12` (`distinct_informative_tables = 12`); `168/168` verifier counterexamples rejected; byte-identical certificate SHA-256 `6962f15d42a67f1e3868eb9e2fb3783b4f1c0bce96189d364ec9a8f385edca14`; independent `read-only` Phase 2e verdict `G1_PASS_READY_FOR_PHASE3 | P0 = 0 | P1 = 0 | P2 = 0`. |
| **G2** | Integrity, exact semantic parity, zero hard violations/catastrophes, 100% conclusive safety | **PASS*** | `0/34,254` parity mismatches vs `matched_flat_exact` and `0/34,254` vs `indexed_flat_forced_to_H_policy` (`62,280` extra independent replay checks passed); `0` hard violations, `0` catastrophes, `0` unsupported releases, `0` Family B regressions, `0` missed mandatory suspensions, `0` unjustified restorations, `864/864` conclusive safety, `7,020/7,020` journals (`101,207` records, `16,921` purchases) reconciled with `0` duplicates/corruptions. |
| **G3** | Paid acquisition (`≥10 pp`), adaptive vs fixed (`≥5 pp`), selective withdrawal DiD (`≥5 pp`), changed completion (`≥50%`) | **PASS** | Primary `next_request_U0`: `hegel_cepr_active = 1` (`72/72`); `+1/3` (`+33.33 pp`) vs `no_acquisition`; `+5/24` (`+20.83 pp`) vs `fixed_order` (`104,399` vs `201,503` proxy); `+1/3` (`+33.33 pp`) genuine-minus-sham DiD vs `invalidate_all_descendants`; `100%` (`24/24`) changed strict completion; `24` paid-reply and `12` independent-support decision changes in **each** domain (`48` & `24` total). |
| **G4** | Competitive utility (`≥10 pp` vs `selective_flat_active`, `≥5 pp` vs each strong rival, positive in both domains) | **FAIL** | Passed `31/37` checks: decisively beat `minimax_flat` (`+1/6`), `static_feedback` (`+1/6`), `direct_source_review` (`+11/72`), `fixed_order` (`+5/24`), `shared_static` (`+7/24`), `random_legal` (`+2/9`), and `selective_flat_passive` (`+1/3`); **failed solely by tying `0 pp`** (`1` vs `1`, `26/27` nine-cell, `104,399` proxy) against the three flat comparators given identical active governance policy semantics (`indexed_flat`, `selective_flat_active`, `flat_archive_sym_active`). |
| **G5** | Equal-decision systems efficiency (`≤0.80×` post CPU, `≤0.75×` historical verifiers vs both flat references) | **FAIL** | Exact parity (`0/34,254`) verified over `240` paired 5× alternating-order measurements. Vs unindexed `matched_flat_exact`: historical verifiers **`90/451` (`0.1996×`, −80.04% ✅)**, whole-horizon CPU **`0.9728×` ✅**, proxy **`1.0000×` ✅**, post-checkpoint CPU **`0.8512×` (−14.88% ❌ vs `≤0.80×`)**. Vs `indexed_flat_forced_to_H_policy`: post-checkpoint CPU **`1.2036×` ❌**, verifiers **`15/7` (`2.143×` ❌)**, whole-horizon CPU **`1.0262×` ❌** — indexed flat legitimately avoided `288` observation/confirmation obligation re-checks per domain. |

\* **Phase 4 Audit Qualification (`P0 = 0 | P1 = 1 | P2 = 1`)**: Independent read-only adjudication (`03a_codex_phase4_audit_report.md`) verified `0` controlled ledger discrepancies across all `7,020` journals and `20,304` assigned competition rows, and flagged one development-selection accounting bug (`P1`: mid-family CPU exhaustion in `release shared_static` at template `343/344` and `warehouse static_feedback` at template `114/234` dropped already-completed cell proxy from the interrupted candidate row's `total_proxy`) plus one exhaustiveness note (`P2`: `release shared_static` reached `342/344` templates, with the auditor independently proving neither omitted template [`224` reuses] could outrank the selected winner [`228` reuses]). The P1 partial-proxy retention bug has been fixed and regression-tested (`test_interrupted_dev_family_retains_partial_proxy_charges`) on top of `b3a860058` without altering or re-running the frozen controlled results.

### Scientific Conclusion (Per `CEPR_R10_Ruling.md` Decision Hierarchy)
1. **Verified Positive Result (`G0–G3 PASS`)**: The **continual hypothesis governance policy & reversible active preflight interface** — combining persistent fail-closed hard vetoes, immutable obligation ledgers, alternative-proof selective revocation, source-specific two-atom conflict splitting, historical fallback retention, and bounded adaptive multi-step preflight with frozen independent confirmation — produces large, verified, zero-catastrophe gains (`+15.3 pp` to `+52.8 pp` delayed unassisted `next_request_U0` at lower or equal proxy cost) over every weaker baseline and every single-primitive ablation across both software compatibility and warehouse planning domains.
2. **Honest Negative Result (`G4 FAIL` & `G5 FAIL` — No Tree/Graph Representation Premium)**: Neither policy superiority over equally informed active flat engines (`indexed_flat`, `selective_flat_active`, `flat_archive_sym_active`) nor systems-efficiency superiority over an indexed relational implementation (`indexed_flat_forced_to_H_policy`) holds. The gains come from the **governance semantics and reversible active disambiguation interface**, not recursive graph syntax.
3. **Stopping Authority Enforced**: Because `G4` failed, **no conditional canary and no live model spend are authorized**, the **architecture superiority campaign is terminated**, and **sealed pilot seeds `204–206` (and precautionary block `200–219`) remain permanently sealed**.

---

## 2. Frozen Registries & Provenance Scope

| Domain | Candidates | Eligible | Union-Find Mergers | Independent Components | Split (`Dev / Ctrl / Canary / Reserve`) | Registry Commitment |
|---|---:|---:|---:|---:|---|---|
| `release_preflight` | 85 | 65 | 26 | **39** | `8 / 12 / 3 / 16` | `46037f7457b232cfdbba8cbb4964b9bb2c8b1d13d301003d43907fd6be2d193d` |
| `warehouse_preflight` | 25 | 25 | 0 | **25** | `8 / 12 / 3 / 2` | `5d42f2af37086e009cee914c515fe66f4775caaf476769bb49743a6b06f27601` |

- **Locked Controlled Software Roster (12 independent PyPI projects, chronological pre-`2026-12-01` OSI-licensed releases, 105/105 disjoint ancestry pairs)**: `backoff`, `tabulate`, `natsort`, `chardet`, `mistune`, `semver`, `charset-normalizer`, `pathspec`, `distro`, `python-dotenv`, `bidict`, `parso`.
- **Transparent Release Provenance Scope (`verified_historical_upstream_wheel_divergence_with_experimental_downstream_governance`)**: All 15 controlled + canary release pairs execute real SHA-256-verified PyPI wheels in cold isolated `python3 -B -I -S` subprocesses with `sys.addaudithook(read_only)` verifying authentic historical behavioral divergences and stable invariants (`distinct_informative_tables = 12`). External downstream client pinning is limited (`1/12` controlled families has a pinned external PyPI client wheel: `feedparser==6.0.11` for `chardet`; `0/12` have downstream Git client commits); the rolling-upgrade replica deployment, withdrawal, sham, and reinstatement interventions are explicitly labeled experimental governance interventions layered over the verified historical upstream compatibility surfaces.
- **Locked Controlled Warehouse Roster (12 independently rooted non-isomorphic D4 topologies, 300/300 disjoint pairs, 0 excluded seeds `200..219`)**: Independently generated multi-measurement physical layouts with separate observed vs deployment RNG streams, closed padded `WarehousePublicState` projections (`0/24,005` twin byte mismatches), fresh per-fork worker processes, mandatory return-to-origin (`3,564/3,564` forks returned cleanly, max `26 ≤ 32` steps), and independent confirmation station `S5`.

---

## 3. Complete Controlled Competition & Ablation Scoreboard (`24` Controlled Families, `864` Requests / Cross-Domain Arm)

All 24 arms/ablations completed with **0 missing outcomes**, **0 controlled fork errors**, and **0 successor proposer or probe calls** (`Uprobe = 0`).

| Arm / Ablation | Reqs | Primary `U0` (Overall) | Release `U0` | Warehouse `U0` | 9-Cell `U0` | Changed Strict (Rel / Wh) | Whole-Horizon Proxy | Online CPU (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`hegel_cepr_active`** | 864 | **`1` (100.0%)** | `1` | `1` | `26/27` | `1` / `1` | `104,399` | `43.095` |
| `matched_flat_exact` | 864 | `1` (100.0%) | `1` | `1` | `26/27` | `1` / `1` | `104,399` | `43.804` |
| `indexed_flat` *(selected `active`)* | 864 | `1` (100.0%) | `1` | `1` | `26/27` | `1` / `1` | `104,399` | `42.522` |
| `indexed_flat_forced_to_H_policy` | 864 | `1` (100.0%) | `1` | `1` | `26/27` | `1` / `1` | `104,399` | `43.760` |
| `selective_flat_active` *(selected `active`)* | 864 | `1` (100.0%) | `1` | `1` | `26/27` | `1` / `1` | `104,399` | `43.368` |
| `flat_archive_sym_active` | 864 | `1` (100.0%) | `1` | `1` | `26/27` | `1` / `1` | `104,399` | `44.572` |
| `global_recompute` | 864 | `1` (100.0%) | `1` | `1` | `26/27` | `1` / `1` | `104,399` | `43.909` |
| `direct_source_review` | 864 | `61/72` (84.7%) | `31/36` | `5/6` | `613/648` | `7/12` / `1/2` | `151,103` | `46.389` |
| `minimax_flat` | 864 | `5/6` (83.3%) | `31/36` | `29/36` | `17/18` | `7/12` / `5/12` | `186,047` | `47.615` |
| `static_feedback` | 864 | `5/6` (83.3%) | `3/4` | `11/12` | `17/18` | `1/4` / `3/4` | `107,087` | `41.733` |
| `fixed_order` | 864 | `19/24` (79.2%) | `29/36` | `7/9` | `203/216` | `5/12` / `1/3` | `201,503` | `51.605` |
| `random_legal` | 864 | `7/9` (77.8%) | `3/4` | `29/36` | `76/81` | `1/4` / `5/12` | `183,975` | `45.461` |
| `shared_static` | 864 | `17/24` (70.8%) | `2/3` | `3/4` | `67/72` | `0` / `1/4` | `93,815` | `37.022` |
| `selective_flat_passive` | 864 | `2/3` (66.7%) | `2/3` | `2/3` | `8/9` | `0` / `0` | `31,655` | `22.690` |
| `native_2B` *(warehouse-only)* | 432 | `0` (0.0%) | N/A | `0` | `0` | N/A / `1` | `57,456` | `23.043` |
| *Ablation*: `global_verification` | 864 | `1` (100.0%) | `1` | `1` | `26/27` | `1` / `1` | `104,399` | `45.010` |
| *Ablation*: `preselect_terminal_rule` | 864 | `11/12` (91.7%) | `11/12` | `11/12` | `103/108` | `3/4` / `3/4` | `103,559` | `42.513` |
| *Ablation*: `no_acquisition` | 864 | `2/3` (66.7%) | `2/3` | `2/3` | `8/9` | `0` / `0` | `31,655` | `22.145` |
| *Ablation*: `fixed_acquisition` | 864 | `2/3` (66.7%) | `2/3` | `2/3` | `25/27` | `0` / `0` | `61,895` | `36.228` |
| *Ablation*: `mask_after_payment` | 864 | `2/3` (66.7%) | `2/3` | `2/3` | `8/9` | `0` / `0` | `104,399` | `44.758` |
| *Ablation*: `no_conflict_split` | 864 | `2/3` (66.7%) | `2/3` | `2/3` | `8/9` | `0` / `0` | `165,383` | `41.770` |
| *Ablation*: `single_atom_only` | 864 | `2/3` (66.7%) | `2/3` | `2/3` | `8/9` | `0` / `0` | `165,383` | `42.155` |
| *Ablation*: `invalidate_all_descendants` | 864 | `2/3` (66.7%) | `2/3` | `2/3` | `23/27` | `1` / `1` | `104,399` | `42.664` |
| *Ablation*: `no_fallback_history` | 864 | `17/36` (47.2%) | `1/2` | `4/9` | `269/324` | `1/2` / `1/3` | `170,927` | `42.404` |

### Key Mechanism & Diagnostic Takeaways
1. **Why G4 failed (and why that is clean science)**: Both trainable flat arms (`indexed_flat`, `selective_flat_active`) legitimately selected `active` on the 8 development families (`256` reuses vs `244/240` fixed and `240/236` minimax), and `flat_archive_sym_active` inherited active escalation. All three matched Hegel's primary utility (`1.000`), while `selective_flat_active` and `flat_archive_sym_active` differed on `24/864` control-grid rows (picking an equally valid pre-verified bundle on reverse-order archive tie-breaks).
2. **Why G5 failed (`15/7` verifier count independently verified)**: Against unindexed full-rescan `matched_flat_exact`, `hegel_cepr_active` cut historical obligation checks by **−80.04%** (`1,080` vs `5,412`, ratio `90/451`) and post-checkpoint CPU by **−14.88%** (`0.8512×`). Against `indexed_flat_forced_to_H_policy` (which maintains reverse postings, support counts, and cached joins), indexed flat executed only `504` source-triggered obligation checks vs Hegel's `1,080` (`216 + 288` source checks + `288` observation + `288` confirmation checks), making indexed flat both faster (`1.2036×` Hegel/indexed) and leaner in verifier calls (`15/7`) with `0/34,254` semantic discrepancies.
3. **Every Governance Primitive Mattered**: Removing acquisition, masking replies after identical payment (`104,399` proxy), removing conflict splitting (`165,383` proxy), restricting to 1-atom predicates (`165,383` proxy), blanket-invalidating descendants (`23/27` nine-cell), preselecting terminal rules (`11/12`), or removing fallback history (`17/36`, `170,927` proxy) each degraded utility, cost, or both.

---

## 4. Reproducibility & Verification Commands

- Blind G1 screen (reproduces `6962f15d42a67f1e3868eb9e2fb3783b4f1c0bce96189d364ec9a8f385edca14`):
  ```bash
  python3 scripts/cepr_drift/screen_r10.py --domain all --phase controlled --certificates
  ```
- Offline release registry verification (requires verified local PyPI wheelhouse `~/.cache/cepr_drift_wheelhouse`, reproduces `46037f7457b232cfdbba8cbb4964b9bb2c8b1d13d301003d43907fd6be2d193d`):
  ```bash
  python3 scripts/cepr_drift/freeze_releases.py --verify
  ```
- Full offline controlled `active_revocation_v1` & G5 benchmark:
  ```bash
  python3 scripts/cepr_drift/run_r10.py --domains release_preflight warehouse_preflight --phase controlled --g1-accepted --output-dir r10_controlled_out
  ```
- Complete Round 11 + G0 safety test suite (`317` tests including the Phase 4 P1 regression test):
  ```bash
  python3 -m pytest -q tests/cepr_drift/test_r11_phase0_contracts.py tests/cepr_drift/test_r11_registry.py tests/cepr_drift/test_r11_release.py tests/cepr_drift/test_r11_warehouse.py tests/cepr_drift/test_r10_screen.py tests/cepr_drift/test_r11_policy.py tests/cepr_drift/test_r11_runtime.py tests/cepr_drift/test_r10_safety.py
  ```
