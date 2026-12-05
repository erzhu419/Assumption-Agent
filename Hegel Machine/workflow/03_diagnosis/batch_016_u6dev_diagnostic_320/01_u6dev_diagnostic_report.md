# Round 8 (`batch_016_u6dev_diagnostic_320`) — Complete 320-Run Track-A `u6dev` Diagnostic Report

## 1. Execution Provenance (Exact `GO_U6DEV`-Approved Engine Pin)
- **Executable Engine (`src/hegel_machine/u6/`)**: 100% byte-identical to `GO_U6DEV`-approved pin `9810b51506b9daff9ef3f0cdc21f96e4c9e1957e` (`u6_src_tree_sha256` verified by `run_u6_sweep.py`)
- **Pinned 14/14 G0 Receipts**: `398cff5349b775f291395fcdc0dae40fa9853f1b` (`sha256 = b598f55d3aa4a73df2dc81be96596ec634c28dda4771a700f5218d339074479b`, `manifest_sha256 = 86dcd7b640b7919aa628a85a3ded6a04d4862a9266e294bd5cdc9a2069c08895`)
- **Sweep Harness Commit**: `d6cac1b0df5e5bad71de7324ec38937671918441` (Codex `read-only` `0 P0 / 0 P1`, Scale-Safety Tri-Audit `CLEAR`)
- **Matrix Executed**: Track-A `u6dev` ONLY (`16` lineages `30550000 + 1009*i` × `4` regimes `P1..P4` × `5` arms = **320 runs**, `29.27s`, `OPENBLAS_NUM_THREADS=1`, full 4096-draw formal `p_in` MC audit on all `1,932` certified receipts)
- **Summary Artifact**: `workflow/03_diagnosis/batch_016_u6dev_diagnostic_320/u6dev_out/dev_summary.json` (`sha256 = 80c17c2fa72a94ef91d586d664f3707a9e8e90dffc0bfc1bb6f61f9aca36b6a3`)
- **Locked Boundaries**: `u6conf` (`30650000+`) and `u6real` (`30750000+`) remain **100% UNOPENED** (`APPROVED_GO_U6CONF_FREEZE_TOKEN = None`).

## 2. Headline Results — Three Major Breakthroughs + One Decisive Structural Finding

### A. Pillars That Succeeded Decisively on First Run
| Metric / Gate | Observed on `u6dev` (`n=16`, 320 runs) | Frozen V5 Target | Status |
|---|---|---|---|
| **G0 & Contract Errors** | `14/14` G0, **`0 / 320`** contract errors (`0` primary, `0` matched) | `0` errors | **PASS** |
| **`P1_delta_prior_overall`** (`Tree_WP - Tree_NoP`) | **`+0.0797`** (`CI=[+0.0535, +0.1058]`, `p=1.03e-5`, `holm=8.2e-5`) | `LCB>0`, floor `+0.025` | **PASS (3.2× floor)** |
| **`P1_delta_prior_cold_start`** (6-row passive `E02, E07`) | **`+0.1881`** (`CI=[+0.0413, +0.3350]`, `p=0.0155`) | `LCB>0` | **PASS** |
| **`P2_delta_prior_overall`** (mixed priors) | **`+0.0470`** (`CI=[+0.0249, +0.0692]`, `p=4.0e-4`, `holm=0.0028`) | `LCB>0` | **PASS** |
| **`P4_delta_prior_overall`** (12% outliers) | **`+0.0570`** (`CI=[+0.0283, +0.0856]`, `p=7.3e-4`, `holm=0.0044`) | `LCB>0` | **PASS** |
| **P2 False-Relation Revocation / Valid Destruction** | **`32/32 = 100.0%`** revoked · **`0/112 = 0.00%`** destroyed · **`0`** B1 violations | `>= 90%` / `<= 5%` / `0` | **PASS** |
| **P4 False-Relation Revocation / Valid Destruction** | **`32/32 = 100.0%`** revoked · **`0/112 = 0.00%`** destroyed | `>= 85%` / `<= 5%` | **PASS** |
| **`CERT_SAFE_ALL_CELLS` & Formal `p_in` Audit** | **ALL 20/20 cells PASS** (`<= 1/16` affected) · **`0 / 1,932`** formal false `p_in` receipts · `P1/P2/P3 Tree_WP` err = **`0.0000`** (`cov 96–100%`) · `P4 Tree_WP` err = **`0.0109`** (`cov 52.3%`) | `<= 2`, `err <= 0.03`, `cov >= 0.65 / 0.45` | **PASS** |
| **P3 Compute Overhead** | `solves_ratio = 1.057` · `evals_ratio = 1.020` · `P3 Tree_WP err = 0.0000` | `<= 1.15` · `err <= 0.03` | **PASS** |

### B. Gates That Failed & Exact Root Causes
1. **`G3` (`P3_delta_cum_vs_tree_noprior`: `mean = -0.0025`, `CI = [-0.0105, +0.0056]` vs `LCB > -0.010`) — Pure Engine Bug (`U6TreeEngine._blanket_retro_targets`)**:
   - Line 259 of `u6_tree_engine.py` only added open uncertified scarce domains (`A2`) to `A1`'s blanket when `self.prior_registry.package.is_empty == True`.
   - In `P3`, `package.is_empty` is `False` (garbage priors `G_0..G_5` with zero `A1-A2` link), so `Tree_WP` performed **`0` retroactive updates** (`E05->A2 = 0.7702`, `E14->A2 = 0.7771`), whereas `Tree_NoP` performed `4` updates (`E05->A2 = 0.8670`, `E14->A2 = 0.9135`) and `Flat_MR` performed `3` updates (`E14->A2 = 0.8779`).
   - Fixing this single blanket bug closes `G3` cleanly with wide margin.

2. **`delta_arch` (`Tree_WP - Flat_WP`: `P1 = -0.0003`, `P2 = -0.0016`, `P2_E05_sib = +0.0000`, `P4 = +0.0020`) & `H_claim` (`Hier_P1/P2/P2_E05 = 0.0000`) — Two Separate Causes**:
   - **Three Pure Engine Defects (Fixable Without Changing V5)**:
     1. *Blanket bug in `P3`/`P4`* (`u6_tree_engine.py:259`, above);
     2. *Raw-residual retro acceptance (`rob_new + 0.05*tol < cur_err`)* rejects 0-param certified `C_high` (`l_pf ≈ 11`b) in favor of overfitted 6-row `A2` models (`l_pf ≈ 66`b, e.g. `P1 L11 U=0.614`, `P1 L12 U=0.878`). Switching to aligned Huber MDL closes those retro updates;
     3. *Blind Phase-1a `active_refit`* wasted 1 solve refitting low-screening ancestor `C_low` on `P2 L04 E12_D1_abundant`, dropping `D1`'s true `type=18` from Phase-3 slot #22 (`Flat_WP = 0.9848`) off slot #21 (`Tree_WP = 0.7437`).
   - **Fundamental Mathematical Ceiling in V5's `P1`/`P2` Benchmark Design (Cannot Be Closed by Engine Fixes Alone!)**:
     - `AdaptiveFlat_WithPrior` ALREADY achieves **`0.9672`** in `P1` and **`0.9359`** in `P2` (against the `~0.992` observation-noise ceiling).
     - Why?
       1. `P1` & `P2` pre-supplied the exact high-field template `T_A_high` directly on `A2` at `E03` (`public_min_epoch=0`), so `Flat_WP` already solved `A2` to **`0.9486`** at `E03` BEFORE `E05` Aufhebung even occurred! Even if `Tree_WP` lifted `A2` to the `0.992` oracle ceiling on every lineage at `E05` and `E14`, the **maximum mathematically possible overall gain on `P1_delta_arch_overall` is `+0.0016`** — **12.5× below the frozen `+0.020` floor**!
       2. At `E13_A_lim_ancestor`, ground truth on `S_low` is literally `f_high(x)` (not a distinct regime where `C_low` beats `C_high`), so `Flat_WP`'s retention of `C_high` (`0.9954`) already outperforms preserving the $\varepsilon \le 0.042$ limiting approximation `C_low` (`0.9916`)!
       3. At `E08_A3_post_rev_scarce`, `Flat_WP` retains `A1`'s latest concept `C_high` (`0.9922 == 0.9922`).
       4. With at most `4` uncertified scarce domains in Track A and `max_retro_targets = 4`, unstructured `MatchedRevision` inspects `100%` of all uncertified domains, leaving zero capacity pressure for blanket-scoped prioritization (`Hier_* = 0.000`).
     - By contrast, when `E03` does NOT already solve `A2` (e.g., **`NoPrior`**: `E05->A2 = +0.1194`, `E14->A2 = +0.1627`; or **`P4` 12% outliers**: `E05->A2 = +0.0905`, `E14->A2 = +0.0966`), retroactive Aufhebung DOES deliver massive `+0.09` to `+0.16` sibling gains!

## 3. Strategic Fork (Requires User Decision Before Mutating Frozen Spec or Opening Locked Confirmation Seeds)
- **Path A (Strict Frozen V5 — Engine Fixes E1–E4 + P2-01 Only -> `GO_U6CONF` -> Locked `u6conf` + `u6real`)**: Keep V5 100% intact; fix engine bugs (`G3 -> PASS`), freeze and run locked `u6conf`/`u6real` ONCE, and publish an honest **mixed-result** paper: decisive wins on budget-constrained priors (`+0.080` / `+0.188`), aligned robust MDL revocation (`100% / 0%`), and calibrated CP certification (`0/1932` formal false), alongside an honest null architectural contrast in `P1`/`P2` (with positive sibling revision strictly under `NoPrior` and `P4` noise).
- **Path B (Prospective `U6_FROZEN_SPEC_v6` Revision with `6 Pro` Max Approval — Keeping `u6conf` & `u6real` 100% Unopened)**: Fix engine bugs E1–E4 + P2-01 AND prospectively redesign the V6 continual-revision benchmark so that (1) `T_A_high` is NOT pre-supplied to `A2` before `E05` Aufhebung (testing genuine discovery -> blanket retroactive propagation across multiple scarce siblings, giving non-vacuous headroom `> +0.04`), (2) `A_lim` tests genuine non-nested ancestor retention where overwriting `C_low` hurts `Flat`, and (3) `> 4` uncertified domains exist so blanket prioritization (`Tree` vs `MatchedRevision`) is genuinely tested — transparently archiving the V5 `u6dev` null diagnostic in provenance and seeking fresh `6 Pro` Max `GO_U6DEV` / `GO_U6CONF` sign-off before ever touching `u6conf`/`u6real`.
