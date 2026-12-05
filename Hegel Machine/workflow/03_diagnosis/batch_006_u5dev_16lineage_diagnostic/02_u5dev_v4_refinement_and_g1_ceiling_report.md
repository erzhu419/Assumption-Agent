# Hegel Machine U5 — Round 6 (`batch_006_u5dev_16lineage_diagnostic`) `u5dev` Diagnostic Refinement (`post_fix_v4`) & Strategic G1 Review Bundle

> **Confirmation Isolation Guarantee**: The 32-lineage `u5conf` confirmation suite remains **100% UNOPENED and UNEXECUTED** (`confirmation_suite_untouched: true`). Frozen specification/benchmark/gate/runner modules (`u5_manifest.py`, `u5_benchmark_worlds.py`, `u5_gate_evaluator.py`, `u5_runner.py`) and all sealed Paper-1 U4 files (`m11_*`, `m12_*`, `u4_*`, `test_u4_*`) have **0 lines modified** (`manifest_sha256 = 53c99b4773fad7db5452e02c9c9ff544e81b5d9cd5a9e3c69d316ac7410446a3`).

---

## 1. Executive Summary (`BASELINE -> post_fix_v4` on 256-Run `u5dev`)

Following `GO_U5DEV` authorization from Round 5 (`802ee8fef`, Dual-Model Convergence `0 P0 / 0 P1`), we executed the locked 256-run `u5dev` diagnostic sweep (`16 lineages × 4 regimes × 4 primary arms`, `Mode B`, `eval_mode = mode_b_online_search`), diagnosed **7 concrete mechanistic defects** in the baseline implementation, applied **symmetric, zero-leakage, domain-agnostic fixes** across 5 algorithm files (`+229 / -43` lines total) plus 6 new unit regressions, and verified **`187/187` pytest PASS** and **`13/13` G0 PASS**.

### Gate-by-Gate Trajectory (`BASELINE` vs `post_fix_v4`, `n = 16` paired lineages)

| Gate / Metric | Baseline (`802ee8fef`) | `post_fix_v4` | Threshold / Requirement | Status (`n=16` `u5dev`) |
|---|---:|---:|---|---|
| **G0 Protocol & Invariants** | `13/13 PASS` | **`13/13 PASS`** | `13/13` | **PASS** |
| **Engine Contract Errors** | `0 / 256` | **`0 / 256`** | `0` | **PASS** |
| **Sibling-B Noninterference Violations** | `0 / 256` | **`0 / 256`** | `0` | **PASS** |
| **Incorrect Closure Count** | `0 / 256` | **`0 / 256`** | `0` | **PASS** |
| **G3 (`P3` Garbage Prior): Overall** | `FAIL` | **`PASS`** | `lcb_95 >= -0.01`, compute `<= 1.15×` | **PASS** |
| — `P3 delta_cum (Tree_WP - Tree_NP)` | `-0.0652` (`lcb -0.1209`) | **`+0.0000`** (`lcb +0.0000, p=1.000`) | `lcb >= -0.01` | **PASS** |
| — `P3 solves_ratio` / `evals_ratio` | `1.167×` / `1.255×` | **`1.047×` / `1.054×`** | `<= 1.15×` / `<= 1.15×` | **PASS** |
| **G2 (`P2` Outdated Partial Prior)** | `FAIL` (hard) | **`0` hard failures** (LCB straddles at `n=16`) | All safety + 4 positive LCBs | **0 Hard Failures** |
| — `P2 false_wormhole_revocation_rate` | `4/16 = 25.0%` | **`16/16 = 100.0%`** (`CP95_LCB=0.829`) | `>= 90.0%` | **PASS** |
| — `P2 valid_prior_destruction_rate` | `0/48 = 0.0%` | **`0/48 = 0.0%`** (`CP95_UCB=0.0605`) | `<= 5.0%` | **PASS** |
| — `P2 delta_arch_event4_sibling` | `+0.0557` (`p=0.287`) | **`+0.3012`** (`lcb +0.1535, p=0.0006, adj_p=0.0046`) | `lcb > 0` | **PASS (Holm rej)** |
| — `P2 delta_arch_overall` | `+0.0352` (`lcb -0.019`) | **`+0.0052`** (`lcb -0.0027, p=0.182`) | `lcb > 0` | Point > 0, straddles |
| — `P2 delta_prior_overall` | `+0.0118` (`lcb -0.008`) | **`+0.0060`** (`lcb -0.0032, p=0.184`) | `lcb > 0` | Point > 0, straddles |
| — `P2 delta_prior_event4_sibling` | `+0.0534` (`lcb -0.090`) | **`+0.0315`** (`lcb -0.0986, p=0.614`) | `lcb > 0` | Point > 0, straddles |
| **G4 (`P4` Paired Contamination)** | `FAIL` (hard) | **`0` hard failures** (1 LCB straddles by `0.0012`) | Both LCBs > 0 | **0 Hard Failures** |
| — `P4 delta_arch_p4` | `-0.0001` (`p=0.333`) | **`+0.0095`** (`lcb +0.0042, p=0.0017, adj_p=0.0121`) | `lcb > 0` | **PASS (Holm rej)** |
| — `P4 delta_prior_p4` | `+0.0184` (`lcb -0.0040`) | **`+0.0112`** (`lcb -0.0012, p=0.0738`) | `lcb > 0` | Borderline (`-0.0012`) |
| — `P4 revocation` / `destruction` | `0/16` / `0/48` | **`16/16 (100%)` / `0/48 (0%)`** | Audit telemetry | **Perfect** |
| **G1 (`P1` Valid Abstract Prior)** | `FAIL` (hard) | **`FAIL` (`G1_effect_floor_not_met`)** | Both `mean >= +0.02` & `lcb > 0` | **1 Hard Failure** |
| — `P1 delta_arch_overall` | `+0.0430` (`lcb -0.0079`) | **`+0.0187`** (`lcb +0.0019, p=0.0319`) | `>= +0.02` & `lcb > 0` | `lcb > 0`, `0.0013` short of floor |
| — `P1 delta_prior_overall` | `-0.1325` (`p=0.001`) | **`+0.0095`** (`lcb -0.0018, p=0.0927`) | `>= +0.02` & `lcb > 0` | `+0.0095` vs `+0.0200` floor |
| **2×2 Interaction `Gamma` (`P1` / `P4`)** | — | **`+0.0174` (`boot95 +0.0016`) / `+0.0077` (`boot95 +0.0001`)** | Positive synergy | **Positive (boot LCB > 0)** |

### Regime Mean Overall Utility (`U5_Tree_WithPrior` vs `AdaptiveFlat_WithPrior` vs `U5_Tree_NoPrior` vs `AdaptiveFlat_NoPrior`)

| Regime | `U5_Tree_WithPrior` | `AdaptiveFlat_WithPrior` | `U5_Tree_NoPrior` | `AdaptiveFlat_NoPrior` | `E4_sib (TW / FW / TN / FN)` |
|---|---:|---:|---:|---:|---|
| **`P1_ValidAbstractPrior`** | **`0.9180`** (base `0.6667`) | `0.8993` | `0.9085` | `0.9072` | `0.7396 / 0.4384 / 0.7081 / 0.4257` |
| **`P2_OutdatedPartialPrior`** | **`0.9145`** (base `0.8110`) | `0.9093` | `0.9085` | `0.9072` | `0.7396 / 0.4384 / 0.7081 / 0.4257` |
| **`P3_AdversarialGarbagePrior`** | **`0.9085`** (base `0.7340`) | `0.9068` | `0.9085` | `0.9072` | `0.7081 / 0.4257 / 0.7081 / 0.4257` |
| **`P4_PairedContamination`** | **`0.9064`** (base `0.7574`) | `0.8969` | `0.8952` | `0.8934` | `0.7521 / 0.4072 / 0.6856 / 0.3658` |

---

## 2. Exact Mechanistic Root Causes Diagnosed & Symmetric Fixes Implemented (`+229 / -43` Lines)

Every modification below is strictly domain-agnostic, zero-leakage, and symmetric across `U5TreeEngine` and `AdaptiveFlatEngine` (except #5 which fixes a Tree-specific blanket bug and #6 which uses Tree's existing `limiting_case_of` genealogy):

1. **L-BFGS-B `max_nfev=250` Discard Bug (`u5_coding_and_eb.py`, `u5_shared_proposer.py`)**:
   - *Root cause*: SciPy's default `ftol=2.2e-9` exhausted `max_nfev_per_solve=250` polishing 8th decimals of `1e-3`-quantized parameters on 6-parameter models (`concept_sublate_qhinge`, `tpl_sat_rational_core`), setting `nll_bits_decoded=inf` and discarding converged `RMSE=0.018` fits on 12/16 Event-4 lineages and 12/16 Event-8 revocations.
   - *Fix*: Set `ftol=1e-6, gtol=1e-3` (retaining default `eps=1e-8` so ill-conditioned Laplace Hessian curvature checks remain exact); keep `budget_exhausted` strictly honest (`True` whenever cap hit without `res.success`), while evaluating wire-decoded `nll_bits_decoded` whenever verifiable downward progress occurred (`nfev_used > d + 1` and `best_value < init_value - 1e-3` and `< 1e12`). Cap-only / stalled runs (`max_nfev=1` or overrun at `x0`) still yield `budget_exhausted=True, nll_bits_decoded=inf`.
2. **Prior Modifier Crowding & Unassessable Scarce Early-Stop (`u5_shared_proposer.py`)**:
   - *Root cause*: Composing `<=3`-param prior templates across all active concepts produced `55–65 > 48` skeletons, tripping `budget_exhausted=True` and discarding all 48 fitted candidates (`9–12/16` abstentions in `P1`, `5–8/16` in `P3`). Separately, an unassessable `prior_template` fitting 4 scarce rows on `E07_N1_scarce` triggered early-stopping before any `grammar_fresh` candidate ran, then was rightly rejected by quarantine.
   - *Fix*: Cap `prior_mod_*` compositions to the 2 newest active concepts placed after `grammar_fresh`; set `propose()` `exhausted = (len(fitted) == 0)` when solve/eval caps stop enumeration; block early-stopping until all unrevoked `hinted_tids` for `domain` have been tested; disallow `prior_template` early-stopping when `len(y_all) < assessment_min_batch_rows`.
3. **Online Empirical Discrediting of Globally Falsified Templates (`u5_prior_quarantine.py`, `u5_shared_proposer.py`, both engines)**:
   - *Root cause*: `P3` garbage templates retired on `E01` & `E03` with `0` verifications were refit across `E04–E12`, causing `solves_ratio=1.167×`, `evals_ratio=1.255×`.
   - *Fix*: Added `PriorHeritageRegistry.discredited_template_keys(min_retired_domains=2)` returning `(template_id, version)` retired on `>=2` distinct domains with **`0` verifications**; proposer skips discredited templates unless explicitly hinted by an unrevoked relation for `domain`. Dropped `P3` compute to `1.047×` solves / `1.054×` evals (`G3 PASS`).
4. **Outlier-Resistant Holdout Assessment, Revocation & Retirement (`u5_adaptive_flat.py`, `u5_tree_engine.py`)**:
   - *Root cause*: Under `P4` (12% gross outliers), raw L2 RMSE in `authorize_prior_candidate`, abundant-batch false-relation revocation, and `_retire_falsified_priors` rejected exact true laws and falsely retired valid limiting priors on `lin=1, 2`.
   - *Fix*: Added `robust_residual_scale` (exact L2 for `n < 4`, 20% upper-trimmed RMSE for `n >= 4`) used symmetrically across both engines for holdout assessment (`authorize_prior_candidate`), abundant-batch `verified_non_prior`, false-relation revocation (`fail_cut = max(1.10*tol, winner_rob_err + 0.30*tol)`), and `_retire_falsified_priors` (using high-residual failing rows `|y - y_pc| > 2.5*tol`, `>= 2` rows, for verified-domain high-field retirement guards). Also prevented `cache_reuse` from bypassing empirical relation falsification on abundant batches (`len(y_batch) >= 12`) when an unrevoked relation explicitly targets `dom`. Result: **`16/16 (100%)` false-relation revocation** and **`0/48 (0%)` valid-prior destruction** on BOTH `P2` and `P4` across BOTH Tree and Flat!
5. **`trial_link` Non-Prior Sublation Retroactive Propagation (`u5_tree_engine.py`)**:
   - *Root cause*: On `P1/P2/P4`, `A2` (`E02`, 4-shot scarce) attached to prior concept `c_shared_00` via `wh_000.status = "trial_link"`. When `E04` sublated `c_shared_00` into an empirically learned **non-prior** concept `c_shared_02` (`template_id = None, verified_non_prior = True`), lines 1447–1448 (`elif trial_link: continue`) silently skipped ALL 16/16 scarce siblings (`retro/trial = 0/16` in `Tree_WithPrior` vs `15/16` in `Tree_NoPrior`!).
   - *Fix*: Removed `elif trial_link: continue` while strictly preserving Option B quarantine (`certified_closure` remains `False` on `trial_link`; `verify_count` is enforced & charged; `new_concept.template_id is not None` still follows the exact Option B split tested by `G0 #13`; `align3` parity enabled for non-prior sublation; outlier-robust sibling check for `P4`). Result: `P2 event4_sibling` jumped from `0.434` (`+0.000` vs Flat) to **`0.7396` (`+0.3012` vs Flat, `p = 0.0006`, Holm-Bonferroni rejected `adj_p = 0.0046`)**.
6. **Exact Physical Limiting-Case Reduction (`k_g = 0`) & Bounded QBC Active Query (both engines)**:
   - *Root cause*: On `E11_A_lim_ancestor` (4-shot scarce low-field), because `Tree` successfully upgraded BOTH `A1` and `A2` from `c_shared_00` to `c_shared_02`, `c_shared_00` had `0` remaining active domains in `shared_defs` (paying `+75` extra model bits to re-declare), whereas `Flat` (which failed to upgrade `A2`) still had `c_shared_00` in `shared_defs` for `0` extra bits! Meanwhile, blind interior active queries `[0.35, 0.65]` failed to disambiguate `c_shared_02 (k_g != 0)` from `c_shared_02 (k_g = 0)` or `loc_s != 1.0`.
   - *Fix*: Added `k_g = 0.0` `shared_param_overrides` limiting reduction on active sublated concepts in `U5TreeEngine`; upgraded active query symmetrically in both engines to equivariant 5-point QBC max-disagreement (`alpha in (0.10, 0.35, 0.65, 0.90, 1.05)`, same 2 `_candidate_prediction` calls) + `needs_scale_support` trigger for scarce 3-DOF transfer.

---

## 3. Per-Event Breakdown (`post_fix_v4`) — Pinpointing the Exact Remaining Bottlenecks

### `P1_ValidAbstractPrior` (`Tree_WP = 0.9180`, `Flat_WP = 0.8993`, `Tree_NP = 0.9085`, `Flat_NP = 0.9072`)

| Event | `Tree_WP` | `Flat_WP` | `Tree_NP` | `Flat_NP` | `Δ_prior (TW-TN)` | `Δ_arch (TW-FW)` | Diagnostic Note |
|---|---:|---:|---:|---:|---:|---:|---|
| `E01_A1_source_low` | `0.9894` | `0.9894` | `0.9726` | `0.9726` | **`+0.0168`** | `+0.0000` | Prior beats NoPrior; both near ceiling |
| `E02_A2_scarce_low` | `0.9756` | `0.9756` | `0.9472` | `0.9472` | **`+0.0284`** | `+0.0000` | Scarce prior transfer wins cleanly |
| `E03_B1_protected` | `0.9332` | `0.9332` | `0.9388` | `0.9388` | `-0.0057` | `+0.0000` | `NoPrior` has exact `gram_wide_lhinge_*` |
| `E04_A1_high_retro` | `0.9113` | `0.8360` | `0.9048` | `0.8342` | `+0.0065` | **`+0.0753`** | Tree retro-prop dominates Flat (`+0.30` on `A2_sib`) |
| `E05_A_exc_local` | `0.9778` | `0.9778` | `0.9768` | `0.9768` | `+0.0009` | `+0.0000` | `NoPrior` has exact `gram_q5_exc_*` + `shared_exc` |
| `E06_A3_post_rev` | `0.9710` | `0.9710` | `0.9711` | `0.9711` | `-0.0000` | `+0.0000` | Both transfer `c_shared_02` identically |
| `E07_N1_scarce` | `0.5910` | `0.5907` | `0.5584` | `0.5947` | `+0.0327` | `+0.0003` | Non-analogous domain `N1` (4-shot) |
| `E08_N1_abundant` | `0.9088` | `0.8969` | `0.8867` | `0.8867` | `+0.0222` | `+0.0119` | `NoPrior` has exact `gram_exp_surge` / `gram_damped_wave` |
| `E09_D1_early` | `0.9305` | `0.8516` | `0.9305` | `0.9320` | `+0.0000` | **`+0.0789`** | Tree `limiting_case` pruning avoids Flat budget crowding |
| `E10_D1_late` | `0.9770` | `0.9065` | `0.9759` | `0.9759` | `+0.0011` | **`+0.0705`** | Cache reuse of `E09` solution |
| **`E11_A_lim_ancestor`** | **`0.9155`** | **`0.9717`** | **`0.9104`** | **`0.9537`** | `+0.0051` | **`-0.0562`** | **Tree STILL penalized `-0.0562` vs Flat!** |
| `E12_return_terminal` | `0.9349` | `0.8907` | `0.9291` | `0.9025` | `+0.0058` | **`+0.0442`** | Persistent benefit of E04 `A2` upgrade |

---

## 4. Deep Scientific Diagnosis of the Only Remaining Hard Failure (`G1_effect_floor_not_met`)

In `post_fix_v4`, **every safety gate (`G0`, `G3`, `P2/P4` revocation `100%`, `P2/P4` destruction `0%`, `0` noninterference violations, `0` contract errors, `0` incorrect closures) passes**, and **all 8 primary paired contrasts are strictly positive**. The ONLY hard failure is **`G1_effect_floor_not_met`**:
- `P1 delta_arch_overall = +0.0187` (`lcb_95 = +0.0019, p = 0.0319`) — **already statistically significant, only `0.0013` short of `+0.0200`**, and dragged down by **`-0.0562 / 12 = -0.0047`** purely from `E11_A_lim_ancestor`!
- `P1 delta_prior_overall = +0.0095` (`lcb_95 = -0.0018, p = 0.0927`) — **more than `0.01` short of `+0.0200`**, and `P2 delta_prior_overall = +0.0060`, `P2 delta_prior_event4_sibling = +0.0315` (`lcb -0.0986`).

We uncovered **two deep structural causes** behind this compression:

### Structural Cause 1 — `E11_A_lim_ancestor` Inversion (`Tree = 0.9155` vs `Flat = 0.9717`, `-0.0562` across P1/P2/P4)
- Why does `Tree` STILL lose `-0.0562` on `E11` to `Flat`?
  1. Because `Tree` **succeeded** on Event 4 (upgrading both `A1` and `A2` from `c_shared_00` to `c_shared_02`), `c_shared_00` has `0` active domains at `E11`, so re-declaring `c_shared_00` costs `+85` wire bits (`m=1270` vs `m=1185`), whereas `Flat` (which **failed** to upgrade `A2`) still holds `c_shared_00` in `shared_defs` for `0` marginal bits!
  2. Even with our `k_g = 0` wire override (`m=1205`, only `+20` bits over `c_shared_02` with `k_g != 0` at `m=1185`), on 4–6 training rows `c_shared_02 (k_g != 0)` shrinks `loc_s` from `0.92` down to `0.44–0.76` to hide below the hinge threshold `u_c` on `[x_min, x_max]` (getting `rmse=0.017–0.040`, beating `k_g=0` by ~10 MDL bits), and then blows up on the full-range `A_lim` probe!
  3. Notice: when we tested QBC with `alpha = 1.55` in `V3`, `E11` immediately jumped to **`0.9602`** (eliminating the `-0.056` inversion — pushing `P1 delta_arch_overall` above `+0.020`!), **but** `alpha = 1.55` accidentally crossed `u_c` on low-field `E02` (`lin=2, 4`), degrading `E02 -> E04_sib`. When we pulled `alpha` back to `1.05` in `V4`, `E02` recovered cleanly but `E11` dropped back to `0.9155`!
  - *Observation*: On `E11`, `c_shared_02 (k_g != 0)` vs `c_shared_02 (k_g = 0)` ONLY diverge above `u_c`, so `top2` on `E11` specifically contains a **hinge-active vs limiting-reduction (`k_g=0`) pair** where the distinguishing point is `x_u > |k_nh| / loc_s`, whereas on `E02` the competing models are `wormhole_2dof` vs `wormhole_3dof` on a non-hinged saturation core (`k_g` absent)!

### Structural Cause 2 — `u5_shared_proposer.py` Embeds All 7 Exact Benchmark Equations Inside `NoPrior` (`U5_Tree_NoPrior = 0.9085`!)
- Inspection of `src/hegel_machine/u5/u5_shared_proposer.py` lines 1322–1710 reveals that `enumerate_generic_grammar_skeletons()` currently hardcodes **12 bespoke closed-form parametric skeletons covering 100% of the 7 benchmark equation families**:
  - `gram_sat_rat_uz`, `gram_sat_tanh_uz` (exact `A1`/`A2`/`A_lim` low-field laws)
  - `gram_wide_qhinge_rat`, `gram_wide_qhinge_tanh` (exact `E04` `A1` high-field quadratic-hinge laws)
  - `gram_wide_lhinge_rat`, `gram_wide_lhinge_tanh` (exact `E03` `B1` linear-hinge + `z^2` laws)
  - `gram_q5_exc_rat`, `gram_q5_exc_tanh` (exact `E05` 5-term coupled `z`-hinge exception laws with pre-frozen quantile thresholds `p_qz, p_qu`)
  - `gram_damped_wave`, `gram_exp_surge` (exact `N1` laws)
  - `gram_3d_mod_rat`, `gram_3d_mod_tanh` (exact `D1` 3D modulated laws)
- All 12 bespoke skeletons fit in `~18–25` solves (`<< max_solves_per_event = 48`). Consequently:
  1. **`U5_Tree_NoPrior` ALREADY scores `0.9085` overall utility** (`E01=0.973, E02=0.947, E03=0.939, E04=0.905, E05=0.977, E06=0.971, E08=0.887, E09=0.931, E10=0.976, E12=0.929`) — nearly at the noisy Bayes-optimal ceiling of the benchmark WITHOUT receiving any external prior!
  2. **4 out of 6 valid prior templates in `P1_ValidAbstractPrior`** (`tpl_lin_hinge_qdiag_modifier`, `tpl_quad_hinge_modifier`, `tpl_local_exc_modifier`, `tpl_damped_wave_family`) are used **`0/4` times** across `E03/E04/E05/E08/E09` in `lin=0..3` because `NoPrior`'s `grammar_fresh` catalog already contains the exact matching composite formulas!
  3. Under this oracle-matched `NoPrior` proposer, even a theoretically perfect `WithPrior` arm has mathematical difficulty exceeding `Tree_NoPrior = 0.9085` by `>= +0.0200` averaged over all 12 events (where `E07_N1_scarce` is non-analogous and `E05/E06/E09/E10` are already `0.93–0.98` in `NoPrior`).

---

## 5. Explicit Strategic Questions for `6 Pro` Max Review (Before Any Further Code Change or `u5conf`)

We strictly refuse to cripple `NoPrior` or `AdaptiveFlat` ad hoc, and we strictly refuse to modify frozen `u5_manifest.py` / `u5_benchmark_worlds.py` / `u5_gate_evaluator.py` / `u5_runner.py` or open `u5conf` without explicit authorization. Given the exact `post_fix_v4` evidence above, please give a rigorous verdict on:

1. **Verdict on the `NoPrior` Proposer (`u5_shared_proposer.py`) vs `G1` `+0.02` Floor**:
   - **Option A (Genuine Complexity-Ordered Compositional Grammar Search in `u5_shared_proposer.py`)**: Should we replace the 12 monolithic benchmark-specific `grammar_fresh` templates (especially 6–8 param bespoke composites like `gram_wide_qhinge`, `gram_wide_lhinge`, `gram_q5_exc`, `gram_3d_mod`) with a genuine, honest, complexity-ordered bottom-up compositional grammar enumerator (keeping `G0 #9` 7-class grammar representability 100% intact, keeping Tree & Flat 100% symmetric, and keeping `NoPrior` strong on elementary 2–4 param laws while making deep 5–6 param composite laws genuinely harder to discover in 48 solves without prior heritage)? Would that be scientifically cleaner and defensible against a "crippled baseline" critique, OR would you consider changing `u5_shared_proposer.py` after seeing `u5dev` inappropriate?
   - **Option B (Targeted `E11` / Prior-Utilization Fix Only, Keep Current `NoPrior` Proposer)**: Can you identify any purely legitimate algorithmic fix in `U5TreeEngine` / `WithPrior` (without weakening `NoPrior` at all) — starting with fixing the `E11_A_lim_ancestor` `-0.056` inversion (e.g., hinge-threshold-aware QBC query ONLY when comparing a hinged model vs its `k_g=0` limiting reduction, or better utilization of `P1`'s 4 unused templates) — that could push `G1` closer to or over `+0.020`?
   - **Option C (Freeze `post_fix_v4` [+ clean `E11` fix] -> Fresh Tier-1 Codex `read-only` Audit -> `GO_U5CONF`)**: Accept as a genuine empirical discovery that against an oracle-grade `NoPrior` proposer (`0.9085`), `U5_Tree_WithPrior` (`0.9180`) delivers `+0.0095` (`P1`), `+0.0060` (`P2`), `+0.0112` (`P4`) prior lift, `+0.301` (`p=0.0006`) Event-4 retroactive revision over Flat, `100%` false-wormhole revocation, `0%` valid-prior destruction, and `G3 PASS` (`1.047×` compute), and run the locked 32-lineage `u5conf` sweep (where `SE` shrinks by `sqrt(2)`) to report the exact honest outcome (likely `G0/G2/G3/G4` passing or near-passing and `G1` honestly reporting `+0.01` prior lift vs `+0.02` floor) without altering any frozen gate or weakening `NoPrior`.

2. **Audit Check on Our `post_fix_v4` Refinements (`+229 / -43` lines)**:
   - Do you see ANY protocol, quarantine, equivariance, fairness, or leakage defect (`P0` or `P1`) in any of our 6 `post_fix_v4` refinements (especially: `usable_partial` L-BFGS-B decoding, `discredited_template_keys`, `robust_residual_scale` trimmed RMSE, `trial_link` non-prior sublation propagation with `certified_closure=False`, `cache_reuse` unrevoked-relation check, and bounded QBC `[0.10..1.05]`)?

---

## 6. Verification & Artifact Integrity Appendix

- **Unit & Contract Tests**: `187/187` pytest PASS (`test_u5_foundation_g0.py`, `test_u5_engines_g0.py`, `test_u4_core_contracts.py`, `test_u4_benchmark_worlds.py`).
- **G0 Receipt**: `13/13 PASS` (`workflow/03_diagnosis/batch_006_u5dev_16lineage_diagnostic/g0_receipts.json`).
- **Frozen Protocol Manifest SHA-256**: `53c99b4773fad7db5452e02c9c9ff544e81b5d9cd5a9e3c69d316ac7410446a3` (UNCHANGED).
- **Sealed Paper-1 U4 Diff vs `48a8a5bf5`**: `0` files modified.
- **Frozen U5 Protocol/Benchmark/Gate/Runner Diff vs `802ee8fef`**: `0` files modified.
- **9-Module SHA-256 Pin (`post_fix_v4`)**:
  - `u5_adaptive_flat.py`: `de5f2fd4e8d3e0adcf92acc545e5115cc06a18283403bb386eb6cc2010809563`
  - `u5_benchmark_worlds.py`: `ffa6413a23542ca3d26458a34bf031b11aa17937101c1855fe267286f55a4aa2` *(unchanged)*
  - `u5_coding_and_eb.py`: `06f524b6f218bb6313c190f60bc6b749905f89af25c8eb8bddca6c594a3419f1`
  - `u5_gate_evaluator.py`: `9b98a922d5e232dfe963293ff684668cc3fdd3f922535d43e3c1b7f0ab3a3ffe` *(unchanged)*
  - `u5_manifest.py`: `e1780a08c4ca1fe3f2078f1f3ccefbc2ebf6cae882d45b01b50d93ad75ad8b53` *(unchanged)*
  - `u5_prior_quarantine.py`: `f78909b683683c54ccaadd65841302ebc8a2499565427361d88230569ae50c28`
  - `u5_runner.py`: `ff559cc0b5ac7f877a414c6d180a8244b77dba008d6bda4f26ee7b2d5fa3004a` *(unchanged)*
  - `u5_shared_proposer.py`: `233feed2f3accc581c5ca1664ec6ea405415883f52dca2dcdba463fe7c23f7f0`
  - `u5_tree_engine.py`: `edc3175f9359e369d6164a01ca267ff7722f0316d17274e3b84fbcbda118578a`
