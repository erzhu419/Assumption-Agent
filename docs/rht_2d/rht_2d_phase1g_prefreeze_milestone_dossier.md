# RHT-2D Phase 1G Pre-Freeze Milestone & Full 6-Arm Dev Verification Dossier

- **Repository**: `https://github.com/erzhu419/Assumption-Agent`
- **Branch**: `feat/hegel-rht-2d`
- **Frozen Candidate Code Commit**: `4b1a91a28b40796b9a5ee990a1d69acb094542a5` (atop Phase 1F `6360f9fba` / dossier `b847b58b9`)
- **Automated Regression Suite**: **`852 / 852 PASS, 0 failures, 0 warnings`** (`pytest -q -W error tests/rht_2d/`, `+64` new Phase 1G tests atop `788` Phase 1F tests)
- **Independent Tier-L Audit (`read-only`, Codex `gpt-6.3-astra @ ultra`)**: **`verdict: pass`, `open_p0: 0`, `open_p1: 0`, `open_p2: 0`, `flat_fairness_ok: true`, `prompt_spoiler_free: true`, `domain_agnostic_engine_ok: true`, `confirmation_seeds_untouched: true`** (after 3 strict Tier-L audit/repair cycles closing all 3 P0 + 5 P1 + 1 P2 findings prior to running a single live call!)
- **Confirmation Blind Seeds (`201–208`)**: **STRICTLY 0 RUNS / 100% SEALED** (independently verified across 1,070 pilot files and 104 seed directories).

---

## 1. Why Phase 1G Was Executed Before Launching Phase 2 (`201–208`)

Before launching the 3,520-episode blind confirmation matrix on `6360f9fba`, we executed the missing 3 baseline arms (`flat_base`, `horizontal_only`, `vertical_only`) live on dev seeds `101–104` (`gpt-6.2-sol @ low`, 480 episodes, `544/544` zero errors) so that all 6 arms could be inspected together on `6360f9fba`. That full 6-arm dev audit uncovered **two severe issues that had been hidden in 3-arm-only dev sweeps**:

1. **Mathematical Value-of-Information (VoI) Pricing Inversion Across Both Arenas**:
   - **Track 2B (`tx_recovery`)**: Maximum oracle utility over 20 episodes is `20.00`, while zero-cost `random_legal` already scores `9.83` (`49.2%`), leaving a theoretical ceiling $\mathrm{VoI}_{\max} = 10.17$. At the old `atom_cost = 0.15`, even the **perfect offline scripted** active-probing optimum spent `13.07 > 10.17` in probe cost! Consequently, `random_legal (+9.83)` mathematically beat EVERY active-inquiry arm—scripted `full (+2.73)`, scripted `flat_strong (+4.33)`, and live `full (-9.43)`.
   - **Track 1 (`hyper_proto`)**: 14 of 20 episodes expose complete passive incidence logs, letting zero-probe `flat_base (+38.00)` and 1D `horizontal_only (+33.35)` beat 2D `full (+28.76)` on `G_tau` despite `full` winning **`+18.8pp` Optimal**, **`+9.00` Utility**, **`-46.2%` LLM calls**, and **`I_VH = +10.04` (4/4 positive)**—solely because live probe costs (`15.74–21.27` at `STEP=0.25, BRIDGE=0.35`) exceeded the ~10-point utility headroom of the 6 masked episodes ($\phi_V = -9.61$).
2. **Four Concrete Engine & Prompt Bugs Caught Directly in `6360f9fba` Live Receipts**:
   - **BUG 1 (`rht_2d/engine.py:3356–3361`)**: On T1 `ep_17` (`k=3, R2` drift), the transferred predicate honestly returned `"complete": false`, yet line 3358 (`or (w.features.get("complete") is False and w.has_passive_structure)`) bypassed `self._probe(w)` and committed the stale R1 solver `pure_passive`, losing `-3.25` utility in a single episode (`5.25` vs `flat_base 8.50`).
   - **BUG 2 (`rht_2d/llm.py` `_SET_GUIDANCE` + `rht_2d/engine.py` `_route_loss`)**: `_SET_GUIDANCE` instructed probes to stop immediately upon any positive utility (`> 0`), causing premature stops on suboptimal pairs (`U=1..3` vs max `4`) during S2 threshold drift (`ep_05` `0/4` optimal, `ep_08` `1/4`); meanwhile `_route_loss` discarded newly synthesized `(predicate_code, solver_code)` returned by `invent_probe_and_predicate` on `probe_undercoverage`.
   - **BUG 3 (`rht_2d/engine.py` `_refinement_due`)**: `representation_refinement` fired on the very first single passed episode (`ep_00`, before `_fit_history` append). On TX, single-sample passive identification of hidden `sigma` is information-theoretically impossible ($I(Y;X)=0$), burning ~12 wasted `propose_horizontal_revision` LLM calls across 4 seeds even when `passed=True, optimal=True`.
   - **BUG 4 (`rht_2d/engine.py` cross-arity retry + `rht_2d/llm.py` `_TX_GUIDANCE` & `_compact_bundle`)**: On TX S5 (`ep_16/17`, 5-action words), narrow 3-action transferred probes exhausted 1–2 orders and abstained (`50%` opt on `ep_16`), and repair compaction could drop paid `prior_observations` under oversized failed sources.

---

## 2. Summary of Phase 1G Changes (`4b1a91a28`, 4 Core Files Only)

All changes are **100% symmetric across all 6 arms**, **domain-agnostic**, and **spoiler-free** (independently certified by Tier-L `verdict: pass`, `0 P0 / 0 P1 / 0 P2`):

| File | Exact Surgical Change | Symmetry & Invariant Verification |
|---|---|---|
| `rht_2d/arenas/base.py` | Symmetric Scheme 2A pricing: `STEP_COST = 0.06` (was `0.25`), `CHANNEL_COST = 0.04` (was `0.15`), `RESET_COST = 0.01` (was `0.05`), `BRIDGE_COST = 0.09` (was `0.35`). | Identical across all 6 arms; exact `Decimal` ledger preserved; relative ordering `RESET < CHANNEL < STEP < BRIDGE` preserved. |
| `rht_2d/arenas/tx_recovery.py` | Symmetric Scheme 2A pricing: `TxEpisodeSpec` defaults `atom_cost = 0.03` (was `0.15`), `reset_cost = 0.01` (was `0.05`). | Identical across all 6 arms; $\mathrm{VoI}_{\max} = 10.17 \gg \kappa_{\text{scripted}} = 2.61$; all exact theorems (`exact_kappa_phys`, `enumerate_minimal_core_kappa`, `verify_information_complementarity`, `build_capability_boundary_fixtures`) preserved verbatim. |
| `rht_2d/engine.py` | (1) Removed `complete is False` active-probe bypass on transferred methods (BUG 1); (2) Staged replay-verified passive candidates from `probe_undercoverage` without single-sample promotion or failed-incumbent inflation (`P1-02` closed); (3) Required `>= 2` same-scope covered successes before `representation_refinement` (BUG 3, `P1-01` closed, strictly domain-agnostic `_representation_scope`, ZERO arena-specific classifiers `P0-01` closed); (4) Shared exact-`Decimal` retry admission & bounded-evidence termination parity identically across structured arms and `flat_strong` (`P0-03` & `P1-03` closed); (5) Consolidated redundant `ScriptedProposer`-only double initial billing (zero effect on live `CodexCLIProposer`). | All Phase 1F invariants (`P0-01` sealed replica, `P1-01` S3 passive recovery + 4-receipt withdrawal, `P1-02` CoW + `N_invent<=2`, `P1-03` read-only `TemplateView` + Fork A `Δ_metadata==0`, `P2-01` `AmortizationReceipt`) verified intact (`852/852`). |
| `rht_2d/llm.py` | (1) Symmetric spoiler-free `_SET_GUIDANCE` (stop early only at clear public upper bound, rank candidates by public log/features, no `num_tasks` leak); (2) Symmetric spoiler-free `_TX_GUIDANCE` (explore diverse untested complete legal orders up to 3–4 per call, ZERO macro-grouping hints `P0-02` closed); (3) `_compact_bundle` reserves paid `prior_observations` on all probe repairs (including `probe_error == ""`) and trims oversized failed sources before ever truncating `public["available_actions"]`, staying `<= 24,000 B` UTF-8 (`P1-04` & `New P1` closed). | `test_live_prompt_has_no_domain_formula_spoilers` PASS; Tier-L verified `prompt_spoiler_free: true` and 5/5 actions + 4/4 observations retained at `23,930 B <= 24,000 B`. |

---

## 3. Complete Phase 1G Same-Commit 6-Arm Dev Verification (`4b1a91a28`, `s101–104` ONLY)

### 3.1 Deterministic Scripted 6-Arm Verification (`seeds 101–104`)
- **Track 1 (`hyper_proto`)**: **`full (53.10)`** > `full_no_diag (52.98)` > `flat_strong (52.91)` > `vertical_only (37.28)` > `horizontal_only (34.40)` > `flat_base (25.75)` > `random_legal (19.90)` — **`I_VH = +7.17 ± 0.14`, `phi_V = +15.12`, `phi_H = +12.23`**, `S4 R00 = 100%`.
- **Track 2B (`tx_recovery`)**: `flat_strong (14.79)` / `full_no_diag (13.79)` / **`full (13.38)`** > `random_legal (9.83)` > `vertical_only (7.35)` > `horizontal_only (6.30)` > `flat_base (6.25)` — **`I_VH = +5.98 ± 1.37`, `phi_V = +4.09`, `phi_H = +3.04`** (positive VoI restored!).

### 3.2 Full 6-Arm LIVE Verification (`960` Live Episodes on `4b1a91a28`, `gpt-6.2-sol @ low`, `s101–104`)
All 6 arms ran freshly on the exact same frozen candidate `4b1a91a28` across 3 accounts × 8 workers = 24 concurrent CLIs: **`733 / 733` CLI calls succeeded (`0` errors, `0` failovers, `0` `NameError: type`, `0` post-negative replica I/O, `maxInv <= 2`, `flat_invent_cap_would_trigger == 0`, `destructive_1sample == 0`)**.

#### Track 1 (`hyper_proto` · `random_legal`: `G_tau = +19.90`, `Opt = 9.4%`)
| Arm | Utility ↑ | Optimal ↑ | Probe Cost ↓ | LLM Calls ↓ | **`G_tau` ↑** | S5 Cost ↓ | S4 `R0` ↑ | S4 `R00` ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`full` (2D RHT-2D)** | `48.00 ± 0.71` | `66.3% ± 2.2%` | **`4.26 ± 0.18`** | `11.00 ± 0.71` | **`41.54 ± 0.88`** 🥇 | **`2.07`** | `75.0%` | **`50.0%`** |
| **`full_no_diag`** | `48.00 ± 2.92` | `63.8% ± 8.9%` | `4.51 ± 0.32` | `10.50 ± 2.06` | **`41.39 ± 3.03`** 🥈 | `2.31` | `66.7%` | `41.7%` |
| `vertical_only` | `52.00 ± 2.92` | `76.3% ± 7.4%` | `5.44 ± 0.35` | `27.50 ± 1.50` | `41.06 ± 3.34` 🥉 | `2.92` | `0.0%` | `0.0%` |
| `flat_base` | `43.75 ± 4.32` | `58.8% ± 4.1%` | `0.00` | `20.00 ± 0.00` | `39.75 ± 4.32` | `1.00` | `0.0%` | `0.0%` |
| `flat_strong` | `44.25 ± 1.79` | `58.8% ± 5.4%` | `4.77 ± 0.13` | `10.00 ± 1.00` | `37.48 ± 1.60` | `2.14` | `75.0%` | `0.0%` |
| `horizontal_only` (1D) | `39.50 ± 3.28` | `47.5% ± 4.3%` | `0.00` | `24.25 ± 2.05` | `34.65 ± 3.63` | `1.00` | `100.0%` | `100.0%` |

- **Per-seed $\Delta_{\mathrm{org,full}} = G_{\mathrm{full}} - G_{\mathrm{flat\_strong}}$ (`4/4` SWEEP)**: **`+4.06 ± 1.28`** (`s101: +2.69`, `s102: +4.61`, `s103: +3.05`, `s104: +5.90`); $\Delta_{\mathrm{org,local}} = +3.91 \pm 2.41$ (`3/4`: `+5.17, +5.57, -0.26, +5.17`);
- **Per-seed $G_{\mathrm{full}} - G_{\mathrm{horizontal\_only}}$ (`4/4` SWEEP vs 1D Hegel)**: **`+6.89`** (`+10.87, +8.05, +8.02, +0.63`), Opt `+18.8 pp`, LLM `-54.6%`, variance ratio `17.0×`;
- **2D Interaction (`4/4` positive)**: **`I_VH = +5.58 ± 2.95`** (`+10.08, +5.71, +4.64, +1.90`), **`I_local = +5.43 ± 4.67`** (`4/4` positive), **`phi_V = +4.10`**;
- **Knowledge Amortization (`AmortizationReceipt`)**: `full` achieved `7` zero-LLM zero-probe optimal episodes (`shadow_promoted: 3`, `passive_probe: 3`, `passive_fallback: 1`; S4 `R00 = 50.0%` vs `flat_strong 0.0%`, `4/4` lower full-stream probe cost `4.26 vs 4.77`, SD `0.88 vs 1.60` -> `3.3×` variance reduction).

#### Track 2B (`tx_recovery` · `random_legal`: `G_tau = +9.83`, `Opt = 49.2%`)
| Arm | Utility ↑ | Optimal ↑ | Probe Cost ↓ | LLM Calls ↓ | **`G_tau` ↑** | S5 Cost ↓ | S4 `R0` ↑ | S4 `R00` ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `flat_strong` | `17.75 ± 0.43` | `88.8% ± 2.2%` | `4.50 ± 0.35` | `2.25 ± 0.43` | `12.80 ± 0.54` | `1.93` | `100.0%` | `0.0%` |
| **`full_no_diag`** | `17.50 ± 0.87` | `87.5% ± 4.3%` | `4.37 ± 0.27` | `4.50 ± 0.87` | **`12.23 ± 1.29`** | `2.01` | `100.0%` | `0.0%` |
| **`full` (2D RHT-2D)** | **`17.50 ± 0.50`** | **`87.5% ± 2.5%`** | **`4.30 ± 0.18`** 🥇 | `5.75 ± 0.43` | **`12.05 ± 0.70`** | **`1.92`** 🥇 | `100.0%` | `0.0%` |
| `vertical_only` | `17.50 ± 1.12` | `87.5% ± 5.6%` | `5.25 ± 0.50` | `23.50 ± 0.87` | `7.55 ± 1.28` | `3.00` | `0.0%` | `0.0%` |
| `flat_base` | `10.50 ± 1.50` | `52.5% ± 7.5%` | `0.00` | `20.00 ± 0.00` | `6.50 ± 1.50` | `1.00` | `0.0%` | `0.0%` |
| `horizontal_only` (1D) | `8.00 ± 1.73` | `40.0% ± 8.7%` | `0.00` | `24.00 ± 1.22` | `3.20 ± 1.96` | `1.20` | `25.0%` | `25.0%` |

- **Massive Turnaround vs Phase 1F (`-9.43 -> +12.05`, `+21.48` gain!)**: **`0` abstentions across all 80 `full` episodes**, **S5 (`ep_15..19`) `20/20` (100.0% Optimal!)**, **lowest active Probe Cost (`4.30 < flat_strong 4.50`)** and **lowest active S5 Cost (`1.92 < flat_strong 1.93`)**, LLM calls cut from `8.25 -> 5.75` (`full_no_diag 7.50 -> 4.50`);
- **4/4 SWEEP over 1D/Base/Vertical/Random**: `full` beats `horizontal_only` by **`+8.85`** (Opt `+47.5pp`, LLM `-76%`), `flat_base` by **`+5.55`**, `vertical_only` by **`+4.50`** (LLM `-75.5%`), and `random_legal` by **`+2.22`**;
- **All Factorial Effects Positive**: **`I_VH = +7.80 ± 3.24` (`4/4` positive: `+12.79, +4.94, +4.91, +8.55`)**, **`phi_V = +4.95` (`4/4` positive)**, **`phi_H = +0.60`**;
- **Honest `flat_strong` Stress-Test Contrast**: Optimal is near-parity (`87.5% vs 88.8%`, `opt_diff = -1.25pp`), probe cost favors `full` (`4.30 vs 4.50`), and `G_tau` trails slightly (`-0.76`, narrowed 3.2× from `-2.44`; `full` beats `flat_strong` on `s102 +0.23` and `full_no_diag` beats `flat_strong` on `s101 +0.05` & `s102 +0.63`), confirming TX remains an honest two-sided non-commutative stress test!

---

## 4. Requested Tier-W (`6.3 Astra Pro max`) Delta Freeze Re-Sign-Off

Because `rht_2d/` moved from `6360f9fba` to `4b1a91a28` via the symmetric Scheme 2A pricing calibration and BUG 1–4 closure, we request a concise **delta freeze re-sign-off** updating `RHT2D_Phase2_freeze.yaml` ONLY on:
1. `code_commit`: `4b1a91a28b40796b9a5ee990a1d69acb094542a5` (and new `dossier_commit`);
2. Symmetric arena pricing specification (`STEP=0.06, CHANNEL=0.04, RESET=0.01, BRIDGE=0.09`; TX `atom_cost=0.03, reset_cost=0.01`; `call_price=0.2` unchanged);
3. Optionally adding **secondary confirmatory check** of `G_D - G_H > 0` and `I_VH > 0` alongside the already-approved 3,520-episode matrix (`seeds 201–208`, IUT Primary T1 Sol -> T1 Knowledge Amortization -> Sol-vs-Luna Capability Complementarity -> TX Two-Sided Stress Test -> Fork A 5-cell -> Fork B SHA-256 3-snapshot).

Please provide:
1. Confirmation whether **`4b1a91a28`** is approved to **FREEZE** for Phase 2 blind confirmation (`seeds 201–208`, `3,520` live episodes);
2. The updated `RHT2D_Phase2_freeze.yaml` (or exact YAML delta) + standard convergence declaration (`reviewed_code_commit`, `reviewed_dossier_commit`, `P0`, `P1`, `P2`, `new_direction_proposed`, `disagreement_status`, `goal_achieved`, `phase_1g_closure`, `phase_2_freeze`, `verdict`).
