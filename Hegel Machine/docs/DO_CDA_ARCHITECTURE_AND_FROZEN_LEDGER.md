# Hegel Machine: Dual-Objective Certified Dialectical Architecture (DO-CDA) & Frozen Evidence Ledger

**Status**: P3 Architectural Closure Complete (following P0–P4 full empirical chain)
**Date**: 2026-12-07
**Branch / Worktree**: `feat/dpdt-v2-scoped-transport` (`.worktrees/hegel-dpdt-v2-transport`; Step-1 frozen clean at `8b4cfc328`, prior sealed worktrees `u4/u5/u6` untouched)

---

## 1. Executive Summary: What Survived Every Adversarial Test

Across **6 independent empirical campaigns** — spanning controlled symbolic discovery (`W1–W6`), high-dimensional structured inference (`G0-9`, `d=6..24`), internal continual scientific & program discovery (`sci4d` + `prog`, Step-1 & Stage-3 `N=48` + P1/P2 `N=48`), and an **independent, externally authored SyGuS-Comp 2019 `PBE_SLIA_Track` benchmark (`N=48` family-disjoint splits, 90 canonical FlashFill/StackOverflow task families, zero retuning)** — three architectural laws survived **every** stress test, while three tempting heuristics were **decisively falsified**:

### Permanently Verified Architectural Pillars (KEEP)
1. **L0 — Sound Certified Refutation Firewall (`C0`) is the Universal Dominator (`0` soundness conflicts across all benchmarks)**:
   - Internal `sci4d` (Step-1 `8b4cfc328`): `Full_NormReg` beats `S_SignedPrior` by **`+11.9 pp`**.
   - Internal `prog` (P2 `2b3d931d2`, `N=48`): `B01` (Hard `C0` online) beats `B00` (no `C0`) by **`+58.64 pp` (`48/0/0`)**, cutting `-793.5` verifier calls.
   - **External SyGuS-Comp 2019 `PBE_SLIA` (P4 `b60f4f92d`, `N=48`)**: `B01` (Hard `C0` + clean unrefuted learning) is **#1 overall (`0.0991`)**, beating `B00` (`0.0640`) by **`+3.51 pp` (`+54.8%` relative solve rate, `48/0/0`)** and beating pure static `NoLearn_C0` (`0.0362`) by **`2.74×` (`+6.29 pp`)** with **`0` false refutations** across `~85,000+` real SyGuS ASTs!
2. **Evidence–Action Separation with Typed Proof Accounting (Domain-Conditional Law)**:
   - Retaining raw *untyped* refuted candidates (`B11_Base`) actively **poisons** base-feature weights on dense fixed-catalog domains (`prog`: **`-4.22 pp`, `3/0/45` worse than `B01`**!).
   - Adding **typed proof-kind indicators (`proof_kind_vec`, `w0 = 0`)** triggers exact explaining-away on dense fixed-catalog domains (`prog`: **`+6.33 pp [48/0/0]`** over `B11_Base`, **`+2.11 pp [42/0/6]`** over `B01`) while remaining **safe and non-harmful** on sparse external grammar domains (`SyGuS-SLIA`: `0.0975` vs `B01 0.0991`, `-0.16 pp` tie).
   - **HARD ARCHITECTURAL BAN**: Uncalibrated fixed signed priors (`w0[-1] = -2.0`, `S_SignedPrior_plus_C0`) are **PROHIBITED as a global default**: although `w0[-1] = -2.0` added `+1.52 pp` (`0.8980`) on internal `prog`, it **catastrophically inverted** rankings on sparse external `SyGuS-SLIA` (**`-2.90 pp` vs `B01`, `4/1/43` losses!**) by injecting large positive imputed residuals (`x_base @ w_base ≈ +0.6`) onto refuted rows!
3. **Strict Objective Separation: Knowledge Building (`L2`) ≠ Satisficing Knowledge Usage (`L3`)**:
   - **Epistemic Knowledge Building (`L2`)**: Exact/Kronecker-WMC **DPDT v2 Scoped Symbolic Transport** excels when the objective is identifying shared vs exceptional conceptual boundaries (`W1`: `-80%` probes, `W2`: `-43.3%` with false-sharing veto `P(M=1)=0.0038`, `CrossBrier` `6.9×` shared-invariant preference, `d=24` sparse exact Kronecker WMC in `4.82 ms`).
   - **Finite-Budget Satisficing Search (`L3`)**: Finding *any* passing program within budget $B$ maximizes $J(\pi) = P(\exists t \le B: Y_{a_t}=1)$. Across BOTH internal `prog` (`N=48` × 2 sets) AND external `SyGuS-SLIA` (`N=48`), myopic epistemic exploration (`A10_Trans_BALD`, `A11_CrossBrier`) consistently paid a **satisficing exploration tax** (`prog`: `-0.59 pp` & `-1.03 pp`; `SyGuS-SLIA`: `-0.78 pp` vs `S_SignedPrior_plus_C0`, `-3.67 pp` vs `B01`).

### Decisively Falsified & Closed Routes (DO NOT REVIVE)
| Closed Route | Falsifying Evidence | Decision |
| :--- | :--- | :--- |
| Coarse Boolean CNF directly on native `prog` | `G0-10`: `coarse_14` `55.56%` realizability, `203` empty-clause contradictions (`MODEL_INADEQUATE`) | **KILLED** |
| `CrossBrier` / `Challenge` as native satisficing search bonus | Stage-3 `N=48` (`60e5310db`): `A11` vs `A10 = -0.44 pp (18/1/29)`; `A11` vs ctrl `= -1.03 pp (14/0/34)` | **KILLED** |
| In-step greedy Rank-1 failure reranking (`FTR_SignedPrior_C0`) | P1 `N=48` (`2b3d931d2`): `-0.755 pp (14/0/34, wilc_p=0.9995)`, lowers failure rescue `72.56% -> 70.61%` | **CLOSED** |
| Global hardcoded signed prior `w0[-1] = -2.0` | P4 External SyGuS-SLIA `N=48` (`b60f4f92d`): `-2.90 pp` vs `B01` (`4/1/43`), `-2.74 pp` vs `B11_ProofZeroW0` (`4/1/43`) | **BANNED AS DEFAULT** |
| RB-SMC as default exact high-D inference backend | `G0-9` (`da56594e2`): `d6_conflicting_sources` `max_q_err = 0.02048 > 0.02`; high-D exact error unestablished | **EXPERIMENTAL ONLY** |

---

## 2. Four-Layer DO-CDA Production Architecture

```text
+-----------------------------------------------------------------------------------+
| L0: TRUSTED EPISTEMIC BOUNDARY & PROOF FIREWALL (Non-Negotiable Safety Kernel)   |
| - Typed Evidence Ledger: (D+ pass witnesses, D-_emp failures, D-_cert proofs)    |
| - Sound Static Abstract Interpreters / Independent C0 Screeners (0 false refuts) |
| - Contract Versioning & Live Drift Cache Invalidation (92k+ verified T6 events)  |
| - Strict Authority Split: Empirical rankers NEVER mint proofs or hard-prune      |
+-----------------------------------------------------------------------------------+
                                        |
         +------------------------------+------------------------------+
         v                                                             v
+--------------------------------------------+  +-----------------------------------+
| L1: REPRESENTATION & EVIDENCE POLICY       |  | L2: EPISTEMIC KNOWLEDGE BUILDER   |
| - Safe Universal Default:                  |  | - DPDT v2 Scoped Symbolic Kernel  |
|   * Online Hard C0 Exclusion (A \ R_cert)  |  | - Hierarchical Sharing (Z, M, U)  |
|   * Offline Clean Unrefuted (`B01`) OR     |  | - Exact Connected-Component +     |
|     Zero-Magic Typed Proof Explaining-Away |  |   Kronecker WMC (k <= 12, <1e-12) |
|     (`B11_ProofZeroW0`, w0=0, NEVER -2.0!) |  | - Cross-Task Brier / BALD ONLY    |
| - G0-10 Representability Preflight Gate    |  |   when Objective == Epistemic     |
|   (blocks hard CNF when model inadequate)  |  |   Model Identification / Pivot    |
+--------------------------------------------+  +-----------------------------------+
                      |
                      v
+-----------------------------------------------------------------------------------+
| L3: FINITE-BUDGET SATISFICING SEARCH ENGINE (Knowledge Usage)                     |
| - Pure Exploitative Ranking over C0-Admitted Pool (A_search = A \ R_cert)         |
| - NO myopic UCB/CrossBrier bonus on satisficing trials                            |
| - NO un-typed single-failure Rank-1 reranking (prevents sibling over-penalizing)  |
| - Verifier-first soundness & retention audit after every committed state update   |
+-----------------------------------------------------------------------------------+
```

### Safe Default Selection Rule for L1 (`B01` vs `B11_ProofZeroW0`)
- **Universal Zero-Risk Default**: `B01_NoCertNeg_WithC0` (Online Hard `C0` Firewall + Clean Unrefuted Continual Learning) — #1 on `sci4d`, #1 on external `SyGuS-Comp 2019 PBE_SLIA` (`0.0991`, `48/0/0`), fast, zero magic constants.
- **Dense Shared-Catalog Opt-In**: `B11_ProofZeroW0_WithC0` (retain `D-_cert` **ONLY** with explicit typed `proof_kind_vec` and **`w0 = 0`**) — beats `B01` by `+2.11 pp` (`42/0/6`) on dense fixed-catalog `prog` and ties `B01` (`-0.16 pp`, zero crash!) on sparse external `SyGuS-SLIA`.
- **Prohibited**: Retaining untyped `D-_cert` (`B11_Base`, `-4.22 pp` poisoning on `prog`) OR uncalibrated fixed `w0[-1] = -2.0` (`-2.90 pp` inversion on external `SyGuS-SLIA`).

---

## 3. Complete Cryptographic Evidence Ledger (Immutable Provenance)

| Stage / Campaign | Branch & Commit | Artifact Path | SHA-256 | Headline Verified Outcome |
| :--- | :--- | :--- | :--- | :--- |
| **Step-1 Frozen (`sci4d` + `prog`)** | `feat/dir-a-certified-screening`<br>`8b4cfc328` | `docs/DIR_A_STEP1_FROZEN_EVIDENCE.md` | frozen | `Full_NormReg` wins `sci4d` `+11.9 pp`; `0` conflicts |
| **DPDT v2 Gate 0 & 0.5 (`W1–W6`)** | `feat/dpdt-v2-scoped-transport`<br>`2df868a2b` | `results/dpdt_v2_gate05_killscreen.json` | `b51cbab011ddecf2bc8201add00f8c34dc26a5d1c75171704f62352d1497e20a` | `18/18` PASS; `W1 -80%`, `W2 -43.3%`, `CrossBrier 6.9×` |
| **High-D Kronecker + RB-SMC (`G0-9`)** | `feat/dpdt-v2-scoped-transport`<br>`da56594e2` | `results/dpdt_v2_highd_g09_report.json` | `856fa358df02c3150b6eb61fd12916edbe1374c01a9c9d87bbe7c76fe7cbe7a8` | Kronecker `<1e-12`, `d=24` sparse `4.82ms`; `d6_conflict 0.02048 > 0.02` (recorded honestly!) |
| **Stage-3 Native `prog` (`N=48`, `s4000`)** | `feat/dpdt-v2-scoped-transport`<br>`c132db4f0` → `60e5310db` | `results/dpdt_v2_stage3_native_prog_confirm48_v2.json` | `c2dfe3aed75721f40bde8627944e11d19d13367183a376a59cceb68a331a5f79` | Transfer PASS (`47/0/1`, `48/0/0`); `S_SignedPrior_plus_C0 = 0.8976` > `A10 = 0.8917` > `A11 = 0.8873` (`Sci/Acq FAIL`) |
| **P1 (`FTR`) + P2 (`2×2` Waterfall) (`N=48`, `s5000`)** | `feat/dpdt-v2-scoped-transport`<br>`6a000f1aa` → `2b3d931d2` | `results/dpdt_v2_p1_p2_confirm48_s5000.json` | `e8cf89ba41aaa64cee2693c8e0358199d835a953373a96236450b5b933728a8e` | `P1 FTR`: `-0.755 pp` (`CLOSE_ROUTE`); `P2`: `B11_Base -4.22 pp`, `ProofZeroW0 +6.33 pp [48/0/0]`, `w0=-2 +1.52 pp`, `C0 -626.5 verif [48/0/0]` |
| **P4 External SyGuS-Comp 2019 `PBE_SLIA` (`N=48`, `s6000`)** | `feat/dpdt-v2-scoped-transport`<br>`10690e776` → `b60f4f92d` | `results/external_sygus_slia_p4_confirm48_s6000.json` | `b3e45d00e5088b949f28e38ab13ee71488679482361da728f15fdbb94d40cb4d` | `0` false refutations (~85k ASTs); `B01 = 0.0991` **#1** (`+3.51 pp [48/0/0]` vs `B00`, `2.74×` vs `NoLearn`); `w0=-2` **FAIL** (`-2.90 pp [4/1/43]`); `A10` `-0.78 pp` (`FAIL_FALLBACK_TO_P3`) |
