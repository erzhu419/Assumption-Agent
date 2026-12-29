# Tier-W Milestone Dossier — Dual-Prior Bidirectional Hegel Machine (`feat/hegel-2d-dualprior`)

**Date**: 2026-12-29  
**Pre-Send Decision (Reuse-First)**: Reusing canonical thread **`hegel-rrht-llm-code-gpt`** (only 1 prior turn, continuing the exact `DiscoverPhysics @ 33b7fa9` controller/architecture line).  
**Requested Verdict**: Respond in **English** with root-cause critique, solution ranking for the newly discovered **Dogma Catch-22**, and a clear publication-track recommendation (`TMLR` / `ICML` / `NeurIPS` / `JMLR` method vs. diagnostic/systems efficiency paper).

---

## 1. Repository, Branch, Pushed SHA & Reusable Asset Anchors (Anchor 1)

- **GitHub Repository**: `https://github.com/erzhu419/Assumption-Agent`
- **Active Branch**: `feat/hegel-2d-dualprior` (branched cleanly from frozen `feat/hegel-2d-hybrid @ 60ccfe5b4ed5f7c991e60fafd3db139d23230287`; pushed HEAD contains this dossier)
- **Prior Closed Zero-LLM Screen (on sibling branch `feat/hegel-rrht-geist @ ea5987c8d3a99a9ee82485b03c41a5735afc0b55`)**:
  - Executed the exact 5-world `DiscoverPhysics @ 33b7fa9` zero-LLM parameter-sharing ancestor-repair screen recommended in your prior review (`RRHT_LLM_01_SAC_Review.md`): `1,120` paired runs (`209.79s`, `22/22` pytest, `0` fit failures, `0` live LLM spend).
  - **Outcome — `STOP` honored (zero live LLM spend)**: `RRHT-Full` beat `Tree-FrozenAncestor` across both modes/targets (Replay `extra_dimensions` `+0.2791` [8/8], `yukawa` `+0.3281` [7/8]; Active `extra_dimensions` `+0.2375` [8/8], `yukawa` `+0.6449` [7/8]), **but failed stop-loss vs. `Flat-BMD-Open`** (Replay `extra_dimensions` `-0.9181` [0/8], `yukawa` `-0.2033` [3/8], `oscillator` pooled `-0.8812` [0/8]; Active `extra_dimensions` `-1.0517` [0/8], `yukawa` `-0.2433` [2/8], `oscillator` pooled `-0.6066` [0/8]). `Tree-GeistConserved` effectively tied `RRHT-Full`.
- **Zero-Touch Frozen Sibling Isolation (`0` bytes diff enforced)**:
  - `Hegel Machine/` (`feat/hegel-2d-hybrid @ 60ccfe5b4`, 61-page unified 2D monograph)
  - `feat/hegel-bidir-llm @ b10928cb5` (frozen `FROZEN_NEGATIVE` TMLR empirical study on prompt failure memory: `C=260/336`, `R=262/336`, `D=275/336`)
  - `feat/hegel-o2o-universal` (parallel ATMS + `Qwen3-4B` RLVR worktree on `node007`)
  - `feat/hegel-rrht-geist @ ea5987c8d` (archived Track A + Track B + `DiscoverPhysics` `STOP`)
- **Active Codebase Inventory on `feat/hegel-2d-dualprior`**:
  - `hegel_dualprior/{__init__,core,domain_a_interdiction,domain_b_discovery,runner}.py`
  - `tests/hegel_dualprior/test_dualprior.py` (`65/65` `pytest -W error`, `0` warnings, `0` skipped)
  - `docs/hegel_2d_dualprior_architecture.md`

---

## 2. Original Conception, Evolution Arc & Unified Boundary Law (Anchor 2)

Anchored in `Hegel Machine/paper/hegel_unified_2d/ORIGIN_GENESIS.md` (*scoped assumptions `(f, g, tau)` + two orthogonal axes: horizontal theory sublation & vertical contract-safe decision preservation*) and the user's core 3-part intuition:
1. **Reverse Feasibility Extracted From Forward Mechanisms**: Use cheap verifiable invariants or regime supports to prune infeasible hypothesis classes *before* expensive evaluation/simulation, and (in likelihood-free settings) build adaptive robustness sets.
2. **Soft Experience / Rationality Priors With Contradiction-Triggered Unloading**: Encode textbook physical laws / outside-option axioms strictly as soft priors (never hard zeros) that guide cold starts and automatically unload when contradicted by data.
3. **Properly Placed Policy Regularization**: Apply Geist-style KL + entropy regularization only to the **action/patrol policy** (never static belief simplices), ablated strictly against zero regularization.

**Key Pivot Informed by 4 Independent Negative/Positive Benchmarks**:
- Prompt-carried failure blacklists failed (`hegel-bidir-llm`, `C-R = -0.60 pp`).
- Counting-measure entropy on static beliefs causes clone inflation (`Track A`/`Track B`); fixed via clone-invariant cumulative ledger (`6.66e-16` max error across all 6 modes).
- Single-tree precision lost to flat Bayesian model averaging whenever the pool is small, exact likelihood is known, and compute suffices to fit all candidates (`Track A`: `Flat 59.43% vs 56.67%`; `DiscoverPhysics 10-law`: `Flat-BMD-Open` beat `RRHT-Full` `-0.9181 / -0.2033 / -0.8812`).
- **Pivot Hypothesis Tested Here**: Reverse feasibility + soft priors win precisely under **(A) likelihood-free high-scarcity sequential interdiction** OR **(B) tight-budget large compositional mechanistic discovery** (directly attacking `BMD`/`MDA`'s nested inference compute bottleneck).

---

## 3. Benchmark & Asset Anchors (Anchor 3)

- **Domain A (Negative Boundary Control — `results_v2/`, `1,650` episodes, `30` paired seeds, `26.31s`)**:
  - `N = 400` deterministic connected planar weighted road network (`highway`, `secondary`, `alley`; `residential`, `commercial_hub`, `corridor`, `industrial`; low-outside-option `hub_nodes`).
  - Defender observes ONLY public graph, attributes, and noisy incident nodes (10% 1-hop reporting noise; defender uses misspecified 15% emission). `T = 40` rounds, `B = 8` patrols/round (`2.0%` coverage).
  - `5` scenarios (`S1_RationalNormal`, `S2_AnomalousInsider`, `S3_RegimeSwitch`, `S4_NoisyDrifting`, `S5_OpenWorldCorridor`) × `11` arms (incl. matched `Flat-UniformBayes+Expansion` & `DualPrior-Full-NoExpansion`).
- **Domain B (Primary Positive Result — `results_v3/`, `3,720` records, `5` shuffle perms × `8` seeds × `5` worlds, `150.13s`)**:
  - Exact upstream `DiscoverPhysics` physics (`https://github.com/SampsonML/DiscoverPhysics/tree/33b7fa9df96de9c35744efd181ca7e5a8dd60ad5`): `yoshida4`, `dt = 0.005`, `softening = 0.05`, `noise_frac = 0.05`, `TIMES = [0.5, ..., 5.0]`, all 5 worlds (`gravity`, `fractional` [`alpha = 0.5 -> exponent = 2`], `extra_dimensions`, `yukawa`, `oscillator`).
  - Equal hard search compute cap **`B_total = 12,000` rollout equivalents** across checkpoints `t in {8, 12, 16, 20}` (including fitting, retained-model query scoring, and weak-form analytic evaluations charged honestly at `0.001`/point; external 6-cell × 8-trajectory noiseless panel `eval_rollouts` metered separately).
  - **Three Library Subsets** (zero world labels, zero pre-fitted constants, 5 deterministic shuffle seeds `4831..4835`):
    - **`full120`**: 120 unique compositional laws (`8` textbook anchors, `22` valid non-standard, `90` sign/power/growth/extreme variants).
    - **`plausible78`**: Removes all `42` extreme singular/explosive forms (`78` plausible laws, `8` textbook anchors).
    - **`dogma_stress160`**: `plausible78` + `28` classical textbook anchors (`36` total anchors!) + `54` plausible non-textbook compositions (`160` unique non-extreme laws; `inv_r`, `inv_r2` textbook; `kk_image_sum`, `yukawa_k1`, `cos_mod_inv_r` non-textbook).
  - **Two-Tier Reverse Screening (Post-F01 Fix)**:
    - Hard exclusions strictly for `nonfinite` (`NaN`/`Inf`) and `force_limit_exceeded` (`|f| > 1e6` at min amplitude): **`0 / 1,500` false hard exclusions** across all 5 worlds × seeds `0..299` on all 3 libraries (`960,000` checks on `dogma_stress160`).
    - Statistical weak-form integral rejections (`weakform_residual`) are **strictly reversible** (deferred queue re-evaluated each checkpoint, eligible after regular candidates finish; `3/1,500` cases temporarily deferred on `extra_dimensions` seeds `148, 235, 271`).
  - **Decoupled Prior (`core.py`, `results_v3`)**: `log q_t(m) = cum_score(m) + log h_base(m) + alpha_t * log h_dogma(m) - Z_t`, where `h_base = exp(-0.12 * complexity)` is persistent universal MDL simplicity and `h_dogma = 5.0 if textbook else 1.0` is unloadable dogma (`contradiction_group_best` compares `min_{h_dogma > 1} loss` vs `min_{active} loss` on fresh non-overlapping batches of `8, 4, 4, 4` trajectories; `delta_0 = 0.5, kappa_c = 1.5`).

---

## 4. Verified Prior-Work & Baseline Contrasts (Anchor 4)

1. **BMD** (*Bayesian Model Discovery with Language Models*, Yuh, Park, Choi et al., Oct 2026, `https://arxiv.org/abs/2610.25747`): Flat `model_id` pool with numerical Bayesian fitting, evidence weights, joint EIG, residual feedback, and `revive`. Does not incorporate cheap reversible weak-form invariant pre-screening or decoupled MDL + unloadable textbook priors under extreme simulation budgets.
2. **MDA** (*Model Discovery Agent*, Kevin Murphy, Aug/Sep 2026, `https://arxiv.org/abs/2608.09696`): Residual-triggered $\mathcal{M}$-open expansion + Bayesian VoI over mechanistic ODEs/SDEs using expensive nested SMC + SBI. Exposes the exact nested-inference compute bottleneck attacked by Domain B's `~0.5–0.7%`-cost reversible weak-form pre-screen (`10.7x–12.5x` cheaper than exhaustive fitting).
3. **DiscoverPhysics** (`https://arxiv.org/abs/2605.26087`): Public 2-body N-body benchmark providing exact `yoshida4` laws, noise calibration, and held-out trajectory scoring.
4. **DRO-BAS** (Dellaporta, O'Hara & Damoulas, Sep 2024, `https://arxiv.org/abs/2409.03492`): Posterior-informed Bayesian ambiguity sets for single-stage decision robustness; lacks discrete road-graph regime support extraction and contradiction-triggered prior unloading.
5. **Bayesian Ambiguity Contraction Adaptive Robust MDPs** (Choi & Li, Dec 2025, `https://arxiv.org/abs/2512.01660`): Sequential Bayesian ambiguity contraction for adversarial surveillance MDPs; assumes well-specified prior support without open-world regime expansion or anomalous-insider prior unloading.
6. **Adaptive DRO Optimal Control with Bayesian Ambiguity Sets** (Apr 2026, `https://arxiv.org/abs/2604.06936`): Episodic Bayesian ambiguity updates via Bellman-operator cutting planes for stochastic optimal control; does not address symbolic candidate pre-screening or discrete mobility-regime cuts.
7. **Geist, Scherrer & Pietquin** (*A Theory of Regularized MDPs*, ICML 2019, `https://arxiv.org/abs/1901.11275`): Policy-space KL + entropy regularization; tested cleanly on Domain A's patrol policy and pruned after yielding only `+0.13 pp` (CI `[-0.22, +0.45]`).
8. **Green Security Games / PAWS** (Fang, Tambe et al., `https://arxiv.org/abs/1605.00178`): Sequential bounded-rational defender-adversary patrol paradigm inspiring Domain A's public-graph interdiction setup.

---

## 5. Complete Tier-L Audited Empirical Results (`P0 = 0 | P1 = 0`)

### 5.1 Independent Forensic Audits Completed (All Read-Only Codex `gpt-6.3-astra @ ultra`)
- **`results/` (v1) -> `01_tierL_audit_report.md`**: Caught `F01 (P0: 3/1,500 kk_image_sum hard cuts)`, `F02 (P1: shuffle/extreme-law sensitivity)`, `F03 (P1: Flat failed-grid retries)`, `F04 (P1: gravity alpha collapse from heterogeneous mean loss)`, `F05 (P1: S5 expansion asymmetry)`, `F06-F08 (P2)`.
- **`results_v2/` (v2) -> `03_tierL_recheck_report.md`**: **`PASS_WITH_DISCLOSURES | P0=0 | P1=0 | P2=0`** (all `F01-F08` CLOSED; `43/43` pytest).
- **`results_v3/` (v3) -> `05_tierL_v3_audit_report.md`**: **`PASS_WITH_DISCLOSURES | P0=0 | P1=0 | P2=1`** (diagnostic-only `anchor_loss` logging in disabled controls; **`3,720/3,720`** exact full replay; **`0/1,500`** false hard exclusions across all 3 libraries; **`3,600/3,600`** capped searches `<= 12,000`; **`0`** repeated failed grids; clone invariance `6.66e-16`; C++/NumPy parity `<= 3.55e-15`; `65/65` pytest; `880/880` unchanged records vs v2).

### 5.2 Domain B Headline Table (`results_v3/`, Lower `L` Better; `DualPrior-Full` Minus Comparator, 10,000-Draw Paired Seed Bootstrap 95% CI, All 200 World×Seed×Perm Pairs)

| Library | Arm | Mean `L` | `Full − Arm` [95% CI] | `Full` W/T/L | Mean Search Cost (`Oracle/arm`) |
|---|---|---:|---:|---:|---:|
| **`full120`** | **`DualPrior-Full`** | **`-7.60259`** | — | — | `11,644.99` (`12.54x`) |
| `full120` | `Flat-BMD-Budgeted` | `-6.38717` | **`-1.21542`** `[-1.46159, -0.96789]` | `156/11/33` | `11,665.62` (`12.52x`) |
| `full120` | `DualPrior-NoReverseCut` | `-6.75251` | **`-0.85008`** `[-1.12337, -0.58242]` | `125/27/48` | `11,681.64` (`12.51x`) |
| `full120` | `DualPrior-NoPrior` | `-7.24108` | **`-0.36151`** `[-0.45232, -0.26907]` | `121/24/55` | `11,640.71` (`12.55x`) |
| `full120` | `DualPrior-MDLOnly` | `-7.49134` | `-0.11126` `[-0.24415, +0.01488]` | `99/24/77` | `11,652.55` (`12.54x`) |
| `full120` | `DualPrior-FixedPrior` | `-7.60227` | `-0.00032` `[-0.00097, +0.00000]` | `1/199/0` | `11,644.53` (`12.55x`) |
| `full120` | `Flat-BMD-UnlimitedOracle` | `-8.37352` | `+0.77093` `[+0.56767, +0.96630]` | `59/0/141` | `146,084.60` (`1.00x`) |
| **`plausible78`** | **`DualPrior-Full`** | **`-7.65186`** | — | — | `11,661.09` (`10.71x`) |
| `plausible78` | `Flat-BMD-Budgeted` | `-6.62938` | **`-1.02248`** `[-1.26496, -0.78270]` | `150/15/35` | `11,682.70` (`10.69x`) |
| `plausible78` | `DualPrior-NoReverseCut` | `-6.95648` | **`-0.69538`** `[-0.93990, -0.45029]` | `115/36/49` | `11,609.88` (`10.76x`) |
| `plausible78` | `DualPrior-NoPrior` | `-7.35880` | **`-0.29306`** `[-0.39354, -0.20705]` | `113/24/63` | `11,629.15` (`10.74x`) |
| `plausible78` | `DualPrior-MDLOnly` | `-7.56835` | `-0.08352` `[-0.21253, +0.03449]` | `93/22/85` | `11,661.45` (`10.71x`) |
| `plausible78` | `DualPrior-FixedPrior` | `-7.65154` | `-0.00032` `[-0.00097, +0.00000]` | `1/199/0` | `11,652.55` (`10.72x`) |
| `plausible78` | `Flat-BMD-UnlimitedOracle` | `-8.37352` | `+0.72166` `[+0.52492, +0.91256]` | `60/0/140` | `124,896.40` (`1.00x`) |
| **`dogma_stress160`** | **`DualPrior-Full`** | **`-6.78335`** | — | — | `11,637.50` (`24.18x`) |
| `dogma_stress160` | `Flat-BMD-Budgeted` | `-6.20149` | **`-0.58186`** `[-0.92548, -0.23812]` | `125/8/67` | `11,633.92` (`24.19x`) |
| `dogma_stress160` | `DualPrior-NoReverseCut` | `-6.06609` | **`-0.71726`** `[-1.06821, -0.37137]` | `94/77/29` | `11,609.60` (`24.24x`) |
| `dogma_stress160` | `DualPrior-NoPrior` | `-6.62150` | `-0.16185` `[-0.38910, +0.06556]` | `112/16/72` | `11,639.70` (`24.18x`) |
| **`dogma_stress160`** | **`DualPrior-MDLOnly`** | **`-6.95203`** | **`+0.16868`** `[-0.05498, +0.39503]` | `105/20/75` | `11,646.84` (`24.16x`) |
| `dogma_stress160` | `DualPrior-FixedPrior` | `-6.78335` | `0.00000` `[+0.00000, +0.00000]` | `0/200/0` | `11,630.92` (`24.19x`) |
| `dogma_stress160` | `Flat-BMD-UnlimitedOracle` | `-8.35013` | `+1.56678` `[+1.23940, +1.86551]` | `19/0/181` | `281,407.50` (`1.00x`) |

*(Note: exact per-arm costs and per-permutation breakdowns for all 3 libraries are attached in `results_v3/domain_b_summary.md`. On `full120`/`plausible78`, decoupling `h_base`/`h_dogma` completely eliminated the v2 `FixedPrior > Full` deficit [`1W/199T/0L`], and `DualPrior-Full` beat `Flat-BMD-Budgeted` on **15/15** library×permutation configs!)*

### 5.3 The Newly Discovered **Dogma Catch-22** on `dogma_stress160`
- Outside `oscillator`, **160/160** `Full` searches admitted **exclusively textbook anchors** (reaching only 26–29 fits by `t = 20`) because the 36 anchors outranked every non-anchor at `alpha_t = 1`.
- Consequently `best_anchor == best_active` across all `640/640` non-`oscillator` checkpoints, keeping `contradiction == 0` (`alpha_20 = 1.0`) even on `extra_dimensions` (`0/40` true-family fits!) and `yukawa` (`0/40` true-family fits!).
- On `oscillator`, weak-form deferrals let non-anchors enter, lowering `alpha_20 -> 0.3777`, yet `MDLOnly` beat `Full` significantly (`-6.26187` vs `-4.70198`, `30/40` vs `24/40` true-family fits, `+1.55989`, CI `[+0.46116, +2.67975]`).
- Moreover, all `72` differing-`alpha` checkpoints between `Full` and `FixedPrior` retained **zero** anchor posterior weight anyway — because by the time contradiction fired, likelihood evidence alone had already crushed the anchors!

### 5.4 Domain A Honest Negative Boundary Control (`results_v2/`, `1,650` episodes)
- Once expansion access was matched (`F05` fix): **`Flat-UniformBayes+Expansion` (`60.10%`, S5 `42.17%`)** and **`Flat-GraphKDE` (`56.92%`, S5 `43.19%`)** beat **`DualPrior-Full` (`55.65%`, S5 `40.14%`)**.
- Real localized signals retained: `S3` post-switch road-graph support `+8.27 pp` vs `NoReverseCut`; `S2` anomalous insider contradiction unloading `+1.00 pp` (CI `[+0.08, +1.92]`) vs `FixedPrior`. `PolicyReg` was `+0.13 pp` (CI `[-0.22, +0.45]`, pruned).

---

## 6. Falsification Criteria & Concrete Questions for `6.3 Astra Pro` (Anchor 5)

Please deliver a crisp, brutal, constructive review answering:
1. **Is Domain B's reversible weak-form screening + decoupled MDL compute-efficiency result genuinely publishable** (e.g., as a focused `TMLR` / `ICML` / `NeurIPS` systems-or-methods extension of `BMD 2610.25747` & `MDA 2608.09696`), and what **single strongest anti-strawman baseline** is still missing (e.g., `Flat-BMD` with weak-form screening? Wait — `DualPrior-NoPrior` IS `Flat-BMD` + weak-form screening! So what about a *Bayesian experimental design / residual-guided* or *adaptive UCB/TS* screening baseline, or testing on a **second public mechanistic benchmark** like `BoxingGym` / ODE ChemBench / `DiscoverPhysics` private-style nonlinear worlds)?
2. **How should we break the Dogma Catch-22 cleanly and minimally?** Contrast at least **2 concrete principled designs** — e.g.:
   - (a) **Self-contradiction absolute-chi2 trigger** (does `best_anchor` violate the calibrated noise floor `chi2/dof > 1 + z` *even without waiting for a fitted non-anchor challenger*?) vs.
   - (b) **Quota-protected challenger interleaving** (reserve e.g. `1 - rho` of fitting budget for `h_dogma` / MDL and `rho` for non-anchor/diverse structural challengers) vs.
   - (c) Dropping `dogma_prior` unloading entirely and keeping strictly **reversible weak-form pre-screen + persistent MDL + residual-triggered expansion**!
3. **Should we also evaluate Domain B with a *stronger* `weakform_residual` priority signal** (using the weak-form score itself as a cheap acquisition/ranking proxy rather than only binary regular-vs-deferred)? Analyze whether that risks overfitting/false deprioritization vs. massive compute gain.
4. **Portfolio decision across the repo**: Given our `ea5987c8d` `STOP`, `results_v2` Domain A boundary, and `results_v3` Domain B breakthrough, recommend the exact sharpest next 1–2 experiments to lock in a high-confidence paper — WITHOUT wasting compute on dead claims (e.g., should we formally retire `PolicyReg` and `Domain A` as a main method claim, and focus strictly on **budgeted mechanistic discovery with reversible weak-form screening**?).
