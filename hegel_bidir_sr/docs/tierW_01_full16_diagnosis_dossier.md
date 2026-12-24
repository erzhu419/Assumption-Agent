# Tier-W Deep Diagnostic Dossier: Minimal Falsification Pilot of Soft Bidirectional Failure-Cliff Trees (`T-`) & Scientific Principle Alignment (`K_human`) on 16 Open Equation Discovery Benchmarks

> **Request to ChatGPT Web `6.3 Astra Pro` (Max)**: Please respond strictly in **English**. This is a **Constructive Research Diagnosis & Architectural Decision Review** following our complete, equal-budget, zero-leakage 16-problem live pilot (`84` live searches, `840` `gpt-6.3-astra @ low` calls). We want an unvarnished, first-principles root-cause attribution of why `arm4_bidir_prior` (`T-` + `K_human`) leaned positive over `arm0_base_pos` (`LLM-SR` style) yet **failed to beat `arm1_raw_reflect` (`ReEvo` style)** on blind OOD generalization, plus **≥2 concrete architectural solution paths** (or an explicit stop-loss verdict if frontier-LLM implicit reflection fundamentally subsumes explicit negative trees and priors in this regime).

---

## 1. Self-Contained Provenance & Repository Anchors

- **Public GitHub Repository**: `https://github.com/erzhu419/Assumption-Agent`
- **Active Branch**: `feat/hegel-bidir-align-sr` (branched cleanly from `feat/hegel-2d-hybrid @ 60ccfe5b4ed5f7c991e60fafd3db139d23230287`)
- **Evaluated Frozen Experiment Code SHA**: `c824f7886bb095359210cb3922aefca80e8ee83a` (`0` code edits between `CP1` `N=8` and prospective `NEW-8` `N=16`; `0` modified bytes in `Hegel Machine/` or any frozen sibling branch)
- **Frozen Sibling Branches (Untouched — Non-Overlap Context)**:
  - `feat/hegel-2d-hybrid @ 60ccfe5b4` (`https://github.com/erzhu419/Assumption-Agent/tree/feat/hegel-2d-hybrid`): 61-page camera-ready Unified Two-Axis Hegel Machine monograph (`Hegel Machine/`, Horizontal Theory Sublation × Vertical Contract Maintenance).
  - `feat/hegel-dual-rsi @ d0c3b34c1`: Negative empirical boundary showing hard LRAT-verified negative trees + 8-instance amortization fail to beat strong fixed solvers/shared-incumbent portfolios on `M-CFG` and `20x15` JSSP.
  - `exp/exit2-audit-toolkit @ 0f5d4a92b5fa841634e368e0d61e01cf410664e7`: Cycle 42 Exit-2 Pre-Experiment Audit Toolkit (independently accepted at Tier-2 Turn 24; kept frozen as a ready fallback paper).
- **Reusable Active Code Inventory (`hegel_bidir_sr/`, 99 `pytest -W error` tests passing, Tier-L read-only audited)**:
  - `hegel_bidir_sr/benchmarks.py`: Deterministic 16-problem anonymized loader (`x0..xk -> y`), strict disjoint `train/val/test_id/test_ood` indices (zero OOD coordinate overlap on `P14`/`P16`), 96-point train-only `0.30x` expanded `X_probe`, zero-spoiler `build_train_summary`.
  - `hegel_bidir_sr/evaluator.py`: Safe AST-whitelisted NumPy compiler (cap `150` nodes, `150` chars, `c0..c7`), fast multi-start `L-BFGS-B` fitter (median `2.04 ms`/candidate, frequency-aware init for `sin/cos`), 6 executable failure-cliff probes (`CLIFF_1..CLIFF_6`) operating strictly on `train/val/X_probe`.
  - `hegel_bidir_sr/cliff_tree.py`: Soft Bidirectional Failure-Cliff Tree (`T-`: `CliffType -> StructuralFamily -> CliffNode`), soft `< 3 ms` pre-fit risk scoring, equal-budget two-stage restart reallocation (`sum(restarts) <= 9/turn`, minimum `1` trial so no family is hard-banned), soft promotion gated by historical top-3, and cliff weakening on clean reversals.
  - `hegel_bidir_sr/prior_alignment.py`: 12 universal purely mathematical principles (`M01..M12`, zero benchmark names/equations), deterministic train-only empirical profiler, Turn-0 positive/negative alignment, and validation-based automatic falsifiable withdrawal.
  - `hegel_bidir_sr/llm_client.py`: Isolated `codex exec --sandbox read-only --skip-git-repo-check --json -m gpt-6.3-astra -c model_reasoning_effort="low"` client running from `cwd="/"`, strict allowlist tool-activity check (`tool_activity == 0`), durable per-attempt token ledger, error-aware syntax repair (`max_retries=2`).
  - `hegel_bidir_sr/runner.py` & `hegel_bidir_sr/analyze.py`: Resumable 5-arm + 1-control runner with durable pre/post-fit checkpointing, raw-response authentication, hard prompt cap (`<= 3000` chars), spoiler assertions, and paired Wilcoxon / `median_log10_ood_ratio` analysis.

---

## 2. Original Conception & Evolution Arc

From our genesis document (`Hegel Machine/paper/hegel_unified_2d/ORIGIN_GENESIS.md`):
- **Hegel Machine Core Sparks**: Replace flat winner-retaining search with a *Tree-as-a-Hypothesis* executing operational *Aufhebung* over scoped, falsifiable claims $(f, g, \tau)$—grounded in the duality *"a law is an assumption surviving testing within its domain; a delusion is a local hypothesis extrapolated past its domain where error explodes."*
- **User's Next-Generation Vision Beyond `Hegel-2D-Hybrid`**: Add two missing structural pillars so discovery neither searches blindly from scratch nor forgets its failure geometry:
  1. **Bidirectional Tree Growth (`T+` ↔ `T-`)**: Synthesize a structured negative failure-cliff tree (`T-`) from failing/infeasible hypotheses (inspired by stalactite–stalagmite search-space narrowing in the user's sibling `KG_op/Bidirectional_Meta_Pruner` MILP project) to steer positive tree (`T+`) growth away from recurring failure cliffs.
  2. **Alignment with Existing Human Scientific/Mathematical Principles (`K_human`)**: Align empirically observed data signatures to universal human mathematical/physical motifs so the tree warm-starts from prior human knowledge while retaining falsifiable withdrawal when a prior is misaligned.
- **Why We Pivoted Here (Route 2)**:
  - On `M-CFG` and `20x15` JSSP (`feat/hegel-dual-rsi @ d0c3b34c1`), hard formal LRAT proof taxes per negative rule and 8-instance cold-start amortization lost to strong fixed direct solvers and unlearned shared-incumbent portfolios—mirroring the exact amortization ceiling found in `KG_op/Bidirectional_Meta_Pruner` and Conformal Variable Fixing.
  - We therefore designed a **fast, lean, strictly equal-budget Minimal Falsification Pilot** in **open nonlinear scientific equation discovery**, where: (i) no fixed portfolio solves unseen nonlinear laws, (ii) evaluation + executable cliff probes cost `< 20 ms`, (iii) `T-` uses **soft bidirectional guidance & restart reallocation** (zero irreversible hard pruning), and (iv) `K_human` uses **zero-cost domain-general mathematical motifs** to attack cold-start amortization directly.

---

## 3. Verbatim External Benchmark URLs & Zero-Leakage Protocol (16 Problems)

All variables are strictly anonymized to `x0, x1, ... -> y`. Zero dataset names, filenames, or physical variable names appear in any prompt (`SPOILERS` assertion verified across all runs). Note: HuggingFace `nnheui/llm-srbench` is access-gated and excluded.

1. **Block A — Official `LLM-SR` (ICLR 2025 Oral, 4 problems)**:
   - URL: `https://github.com/deep-symbolic-mathematics/LLM-SR/tree/main/data`
   - Problems: `P01_llmsr_bactgrow` (4D, `n_tr=7500/n_id=2500/n_ood=15000`), `P02_llmsr_oscillator1` (2D, `10000/10000/10000`), `P03_llmsr_oscillator2` (3D, `10000/10000/10000`), `P04_llmsr_stressstrain` (2D, `2161/1442/738`).
   - Split: Deterministic stratified `400` train / `200` val carved strictly from official `train.csv`; final metrics evaluated on **100% full official `test_id.csv` and `test_ood.csv`**.
2. **Block B — `ODE-Strogatz` / SRBench Nonlinear Dynamical Systems (8 problems)**:
   - URL: `https://github.com/lacava/ode-strogatz`
   - Problems (`N=400`, 2D -> 1D each): `P05_ode_bacres1` (`d_bacres1.txt`), `P06_ode_barmag1` (`d_barmag1.txt`), `P07_ode_glider1` (`d_glider1.txt`), `P08_ode_glider2` (`d_glider2.txt`), `P09_ode_predprey1` (`d_predprey1.txt`), `P10_ode_shearflow1` (`d_shearflow1.txt`), `P11_ode_shearflow2` (`d_shearflow2.txt`), `P12_ode_vdp1` (`d_vdp1.txt`).
   - Split: Outer 25% largest standardized radial distance `r` (`100` rows) held out strictly as `test_ood`; inner 75% split `60/20/20` into `train/val/test_id`.
3. **Block C — Real Laboratory Experimental Physics (`NIST StRD`, 4 problems, read-only from `Hegel Machine/data/external_real_science/`)**:
   - URLs:
     - `P13_nist_hahn1` (1D, `N=236`): `https://www.itl.nist.gov/div898/strd/nls/data/LINKS/DATA/Hahn1.dat`
     - `P14_nist_chwirut1` (1D, `N=214`): `https://www.itl.nist.gov/div898/strd/nls/data/LINKS/DATA/Chwirut1.dat`
     - `P15_nist_enso` (1D, `N=168`): `https://www.itl.nist.gov/div898/strd/nls/data/LINKS/DATA/ENSO.dat`
     - `P16_nist_nelson` (2D, `N=128`): `https://www.itl.nist.gov/div898/strd/nls/data/LINKS/DATA/Nelson.dat`
   - Split: Outer 20% extreme domain tail held out strictly as `test_ood` with zero exact-coordinate overlap across the OOD boundary (`P14`/`P16` verified); inner 80% split `60/20/20` into `train/val/test_id`.

---

## 4. Prior-Work & Baseline Anchors (Concrete Mechanism & Limitation Contrast)

1. **LLM-SR** (`https://arxiv.org/abs/2404.18400`, `https://github.com/deep-symbolic-mathematics/LLM-SR`, Shojaee et al., ICLR 2025 Oral):
   - *Mechanism*: Treats equations as Python programs evolved via an island experience buffer storing top-scoring positive skeletons + scalar fit loss, paired with numerical BFGS parameter optimization.
   - *Limitation & Pilot Mapping*: Keeps only positive successes and scalar scores; ignores structured failure modes and explicit mathematical-law alignment. Directly represented by our equal-budget **`arm0_base_pos`**.
2. **ReEvo** (`https://arxiv.org/abs/2402.01145`, `https://github.com/ai4co/reevo`, Ye et al., NeurIPS 2024):
   - *Mechanism*: Reflective Evolution pairs evolutionary search with LLM verbal reflections ("verbal gradients") over high- and low-performing candidates to guide subsequent code mutations.
   - *Limitation & Pilot Mapping*: Uses unstructured raw candidate/loss reflection without hierarchical executable failure-cliff trees, pre-fit cliff screening, or falsifiable scientific prior alignment. Directly represented by our strong equal-budget baseline **`arm1_raw_reflect`** (showing top-4 best + bottom-5 worst expressions with validation NMSE).
3. **LA-MCTS** (`https://arxiv.org/abs/2007.00708`, Wang et al., NeurIPS 2020):
   - *Mechanism*: Meta-algorithm that recursively partitions continuous black-box search spaces into promising vs. unpromising regions via nonlinear classifiers inside MCTS, guiding local optimizers (BO/TuRBO).
   - *Limitation & Contrast*: Operates over numeric parameter vectors rather than symbolic AST expression spaces and lacks explicit failure-mode diagnostics or scientific-principle warm starts.
4. **ConPaS (Contrastive Predict-and-Search for MILP)** (`https://proceedings.mlr.press/v235/huang24m.html`, Huang et al., ICML 2024):
   - *Mechanism*: Contrasts positive feasible MILP solutions with low-quality/infeasible negative samples to predict and fix binary variables before handing a reduced sub-MILP to an exact solver.
   - *Limitation & Contrast*: Relies on hard variable fixing (which risks pruning optimal solutions and incurs high offline labeling/amortization costs); our `T-` adapts the contrastive negative-frontier idea into soft symbolic cliff guidance without irreversible banning.
5. **Hegel-2D-Hybrid** (`https://github.com/erzhu419/Assumption-Agent/tree/feat/hegel-2d-hybrid`, `60ccfe5b4`):
   - *Mechanism*: Unifies Horizontal Theory Sublation (scoped hypothesis trees with limiting-case retention and Generalized Wormholes) with Vertical Contract Maintenance (observation/decoder/policy calibration & margin certificates).
   - *Limitation & Contrast*: Hypothesis tree growth is positive-only (no structured negative cliff tree `T-`) and does not align an empirical data signature to an explicit universal mathematical principle library `K_human` at Turn 0.

---

## 5. Equal-Budget Protocol & Pre-Registered Falsification Criteria

- **Strict Parity Across All 5 Core Arms + 1 Control**:
  - Model: `gpt-6.3-astra @ low` (`codex exec --sandbox read-only --skip-git-repo-check --json`, `cwd="/"`), `10` turns/problem × `3` proposals/turn = `30` candidates/problem.
  - Hard prompt cap: `<= 3000` chars across all arms; billed input tokens nearly identical (`2.05M–2.10M` across 16 problems, ~83% cached).
  - Hard optimizer cap: `<= 9` BFGS restarts/turn (`<= 90` restarts/problem) across all arms (`arm2/arm4` reallocate within the same `9`-restart budget via soft two-stage screening; every candidate gets `>= 1` trial).
  - Tool activity: **`0` across all 840 live calls**; syntax exhaustion failures: **`0`**.
  - Final incumbent selection: strictly lowest `val_nmse` (blind to `test_id` and `test_ood`).
- **Pre-Registered Go / Prune / Stop Criteria (`workflow/ROADMAP.md`)**:
  - **Go**: At least one of `arm2`, `arm3`, or `arm4` beats **BOTH** `arm0_base_pos` AND `arm1_raw_reflect` on blind OOD (`>= +15 pp` / `>= +3` solved on Full-16, OR paired OOD wins `>= 10/16` with lower median OOD NMSE, OR `>= 25%` fewer turns/fits at equal-or-better OOD accuracy), without collapsing on the 4-problem `arm4_misaligned_ctrl`.

---

## 6. Complete Empirical Results (`c824f7886`, `N = 16` + `4` Controls = `84` Live Searches)

### 6.1 Aggregate Table (Full `N = 16` Core + `N = 4` Misaligned Control)

| Arm | N | OOD Solve `<1e-4` | OOD Solve `<1e-2` | Median OOD NMSE | Median ID NMSE | Mean Turns-to-Solve | Mean BFGS Restarts | Billed Input Tokens | Output Tokens | Tool Activity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm0_base_pos` (`LLM-SR`) | 16 | 12.5% (2/16) | 18.8% (3/16) | 0.4948 | 0.01149 | 1.00 | 84.0 | 2,052,048 | 32,456 | 0 |
| **`arm1_raw_reflect` (`ReEvo`)** | 16 | **25.0% (4/16)** | **25.0% (4/16)** | **0.3160** | 0.01147 | 3.50 | 78.4 | 2,071,797 | 31,236 | 0 |
| `arm2_bidir_cliff` (`T-` only) | 16 | 18.8% (3/16) | 18.8% (3/16) | 0.4949 | 0.01810 | 1.00 | 77.3 | 2,079,803 | 35,936 | 0 |
| `arm3_prior_align` (`K_human` only) | 16 | 12.5% (2/16) | 12.5% (2/16) | 0.5606 | 0.01283 | 1.00 | 83.1 | 2,058,326 | 31,634 | 0 |
| **`arm4_bidir_prior` (`T-` + `K_human`)** | 16 | **25.0% (4/16)** | **25.0% (4/16)** | 0.5014 | **0.00659** | **2.25** | 78.9 | 2,097,380 | 36,144 | 0 |
| `arm4_misaligned_ctrl` | 4 | 0.0% (0/4) | 0.0% (0/4) | 0.5964 | 0.39771 | — | 90.0 | 523,345 | 8,877 | 0 |

*(Note: Mean BFGS restarts `< 90` occurs only when exact 0-parameter expressions like `sin(x0)*(1-0.9*sin(x1)**2)` or `x0+c0*cos(x1)/x0` require 0 optimizer starts on some candidates.)*

### 6.2 Paired Head-to-Head OOD Win Matrix (`N = 16`, plus `CP1` vs Prospective `NEW-8`)

| Comparison (First vs Reference) | Full-16 W/T/L | Median OOD Δ (neg=better) | Median log10 OOD Ratio | Wilcoxon p | CP1 (`N=8`) W/T/L | Prospective `NEW-8` W/T/L |
|---|---:|---:|---:|---:|---:|---:|
| `arm4_bidir_prior` vs `arm0_base_pos` | **9 / 3 / 4** | `-0.0090` | `-0.0613` | `0.173` | 6 / 0 / 2 | 4 / 1 / 3 |
| `arm4_bidir_prior` vs `arm1_raw_reflect` | **7 / 3 / 6** | `0.0` | `0.0` | `0.650` | 6 / 0 / 2 | **2 / 1 / 5** |
| `arm2_bidir_cliff` vs `arm0_base_pos` | 5 / 2 / 9 | `+0.0263` | `+0.1602` | `0.826` | 3 / 0 / 5 | — |
| `arm2_bidir_cliff` vs `arm1_raw_reflect` | 6 / 3 / 7 | `0.0` | `0.0` | `0.753` | 5 / 0 / 3 | — |
| `arm3_prior_align` vs `arm0_base_pos` | 7 / 2 / 7 | `0.0` | `0.0` | `0.950` | 5 / 0 / 3 | — |
| `arm3_prior_align` vs `arm1_raw_reflect` | 5 / 2 / 9 | `+0.0396` | `+0.0655` | `0.363` | 4 / 0 / 4 | — |

- **Paired ID NMSE (`N = 16`)**: `arm4_bidir_prior` vs `arm0_base_pos` = **`10W / 2T / 4L`**; `arm4_bidir_prior` vs `arm1_raw_reflect` = **`8W / 3T / 5L`** (best Median ID NMSE of all 5 arms: `0.00659` vs `0.01149` / `0.01147`).

### 6.3 Per-Problem Blind OOD NMSE Breakdown (All 16 Problems)

| Problem | Split | `arm0_base_pos` | `arm1_raw_reflect` | `arm2_bidir_cliff` | `arm3_prior_align` | `arm4_bidir_prior` | `arm4_misaligned` |
|---|---|---:|---:|---:|---:|---:|---:|
| `P01_llmsr_bactgrow` | CP1 | `5.457e+06` | `1.386` | `676.8` | `33.69` | **`1.050`** | — |
| `P02_llmsr_oscillator1` | CP1 | `0.03397` | `0.3243` | `0.06084` | **`0.02451`** | `0.02608` | `0.1211` |
| `P03_llmsr_oscillator2` | NEW | `1e+300` | `0.5399` | **`0.08182`** | `0.6072` | `1e+300` *(ID best `0.141`!)* | — |
| `P04_llmsr_stressstrain` | NEW | **`0.07176`** | `0.08335` | `0.1396` | `0.1728` | `0.2140` | — |
| `P05_ode_bacres1` | CP1 | **`0.009325`** | `0.05902` | `0.03508` | `0.07096` | `0.9924` *(ID `5.1e-6`!)* | `0.3447` |
| `P06_ode_barmag1` | CP1 | **`0.7508`** | `10.11` | `5.729` | `25.39` | `10.31` *(ID best `0.0115`!)* | — |
| `P07_ode_glider1` | NEW | `2.52e-28` | `2.51e-28` | `2.52e-28` | `2.39e-28` | `2.52e-28` | — |
| `P08_ode_glider2` | NEW | `5.332` | **`4.74e-28`** | **`4.62e-28`** | `1e+300` | `0.4495` *(wd M06!)* | — |
| `P09_ode_predprey1` | CP1 | `106.6` | `15.47` | `1.347` | `1.032` | **`0.9033`** | — |
| `P10_ode_shearflow1` | NEW | `4.95e-29` | `5.00e-29` | `4.97e-29` | `4.95e-29` | `4.95e-29` | — |
| `P11_ode_shearflow2` | NEW | `0.01917` | **`1.71e-28`** | `1.078` | `0.1152` | **`1.71e-28`** | — |
| `P12_ode_vdp1` | CP1 | `0.4263` | `0.3076` | `0.9056` | `422.8` | **`6.70e-10`** *(T6 exact!)* | — |
| `P13_nist_hahn1` | CP1 | `2.161` | `1.564` | `0.8993` | **`0.4629`** | `0.8376` | `0.8482` |
| `P14_nist_chwirut1` | NEW | `17.91` | `46.34` | `160.8` | **`2.114`** | `3.256` | — |
| `P15_nist_enso` | CP1 | `0.5633` | `0.5819` | `0.8503` | **`0.5140`** | `0.5533` | `1.850` |
| `P16_nist_nelson` | NEW | **`0.08383`** | `0.09886` | `0.1161` | `0.7711` | `0.1272` | — |

### 6.4 Mechanism Activation & Control Audit (`activation_count > 0` Confirmed)

| Arm | `T-` Insertions | Risk Flags | Deprioritizations (`<3` starts) | Promotions | Weakenings | Prior Seeds | Prior Matches | Withdrawals / Initial Priors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm2_bidir_cliff` | 399 | 262 | 42 | 62 | 75 | 0 | 0 | 0 / 0 |
| `arm3_prior_align` | 0 | 0 | 0 | 0 | 0 | 0 | 290 | **23 / 36 (63.9%)** |
| `arm4_bidir_prior` | 375 | 272 | 56 | 81 | 97 | 32 | 353 | **24 / 36 (66.7%)** |
| `arm4_misaligned_ctrl` (4 prob) | 83 | 61 | 21 | 23 | 30 | 8 | 102 | 6 / 12 (50.0%, mean turn `3.17`) |

---

## 7. Forensic Root-Cause Evidence From Raw Traces (4 Concrete Mechanisms)

### Cause 1 (Smoking-Gun Mathematical Bug): `K_human` Self-Destructs Correct Priors When Usage Reaches 100%!
In `hegel_bidir_sr/prior_alignment.py` (`update_after_turn`):
```python
baseline = np.median(other) if other else self.best
if aligned and np.median(aligned) > 1.25 * baseline:
    # Marks principle status="withdrawn" -> prompt prints "FALSIFIED — do NOT rely on this motif"
```
**Fatal flaw**: When the empirical profiler picks the **TRUE physical motif** (e.g., `M06_periodic_trigonometric` on `P08_ode_glider2`, `P10_ode_shearflow1`, `P11_ode_shearflow2`, `P15_nist_enso`, or `M11_odd_antisymmetric_damping` on `P12_ode_vdp1`), the LLM adopts it on nearly **100% of proposals** -> `other` (unaligned candidates) is **EMPTY** -> `baseline` silently falls back to `self.best` (the single *minimum* validation NMSE of that very motif!) -> `median(aligned)` is mathematically almost ALWAYS `> 1.25 * min(aligned)`!
- **Verbatim Trace Proof (`P08_ode_glider2`, true law `x0 - cos(x1)/x0`, `arm4_bidir_prior`)**:
  - Turn 0 profiler accurately identified `M06_periodic_trigonometric` (`trust=0.45`).
  - Turns 1–5: all proposals used `sin/cos`, reaching `val_nmse = 0.0877` (T3) and `0.0968` (T5).
  - End of Turn 5: `other == []`, so `M06` was compared against its own `min = 0.0877` and **withdrawn (`"Median validation error exceeded the reference by over 25%"`)**, injecting `"FALSIFIED — do NOT rely on this motif (M06_periodic_trigonometric)"` into Turns 6–10!
  - Immediately on Turns 6–7, `arm4` abandoned trig and `best_val` **collapsed from `0.0968` to `0.3241` / `0.3278`** (final OOD `0.4495`), while `arm1_raw_reflect` and `arm2_bidir_cliff` solved `P08` to **`4.7e-28` / `4.6e-28`**!
  - Same self-destruct withdrew **23/36 (63.9%)** of initial priors in `arm3` and **24/36 (66.7%)** in `arm4`—including `M06` on `P15_nist_enso` (Turn 4), `M06` on `P10`/`P11`, and `M11` on `P12_ode_vdp1`!

### Cause 2: Rule-Based `CLIFF_1` / `CLIFF_2` Fire Falsely on Exact Ground-Truth Laws
- **`P08_ode_glider2`**: The exact ground-truth law `x0 + c0*cos(x1)/x0` (`val = 1.1e-27`, `ood = 4.74e-28`) triggered **`CLIFF_2_DOMAIN_SIGN_VIOLATION`** because `y_train > 0` while `x0 - cos(x1)/x0` crosses zero on the synthetic `0.30x` expanded `X_probe` near small `x0`.
- **`P12_ode_vdp1`**: The exact law (`val = 1.41e-11`, `ood = 6.70e-10`) triggered **`CLIFF_1_BOUNDARY_EXPLOSION`** because a cubic polynomial naturally grows `> 6x` on a `0.30x` expanded box.
- **Counterfactual Proof**: Post-hoc filtering out `CLIFF_1`/`CLIFF_2`-flagged candidates strictly on `train/val/X_probe` **HURT** OOD solve rate (`arm1`: `4/16 -> 3/16`; `arm2`: `3/16 -> 2/16`; `arm4`: `4/16 -> 3/16`) because true laws triggered those fixed thresholds!

### Cause 3: Best-in-Class ID Fit (`0.00659`) Turning Into OOD Blowup Due to Zero Complexity/Parsimony Penalty
- `arm4_bidir_prior` won ID NMSE `10/16` vs `arm0` and `8/16` vs `arm1`, yet lost OOD on `P03`, `P05`, `P06` because selection picked 7–8 parameter expressions solely by raw `val_nmse`:
  - `P03_llmsr_oscillator2` (`arm4`): `c0+c1*x2+(c2*sin(c3*arctan(20*x1+c4*x2/x0))+c5*sin(c6*arctan(20*x1-c7*x2/x0)))/x0` -> **best ID of all 5 arms (`0.141`)**, yet `/x0` hit `x0=0` in `test_ood` (`ood = 1e+300`)!
  - `P05_ode_bacres1` (`arm4`): `c0+c1*(x0-14)+c2*(x0-14)**2+c3*(x1-50)+c4*900/(x1**2+81)+c5*(900/(x1**2+81))**2+c6*(900/(x1**2+81))**3+c7*(x0-14)*(30/x1)**3` -> `id = 5.13e-6`, yet `(30/x1)**3` blew up to `ood = 0.992` when `x1` dropped from `23` to `9.8`!
  - `P06_ode_barmag1` (`arm4`): `id = 0.0115` (best of all 5 arms!), yet 8-param nested rational+sin² overfit to `ood = 10.31` vs `arm0`'s `0.751`.

### Cause 4: Structural Question About Frontier-LLM Implicit Reflection (`arm1_raw_reflect`)
- Simply showing `gpt-6.3-astra` the top-4 best + bottom-5 worst expressions with scalar `val_nmse` (`arm1_raw_reflect`) achieved `25.0%` OOD solve (`4/16`) and the best Median OOD NMSE (`0.3160`), beating `arm0_base_pos` (`12.5%`, `0.4948`) with **zero** cliff heuristics and **zero** prior templates—raising the fundamental scientific question below.

---

## 8. Specific Questions for Your Deep Analysis (`6.3 Astra Pro` Max)

Please give us a rigorous, non-evasive analysis addressing all 4 questions:
1. **Fundamental Mechanism Diagnosis (Bug Fixable vs. Paradigm Ceiling?)**:
   - In this `gpt-6.3-astra` scientific discovery regime, is the `arm4` vs `arm1_raw_reflect` tie (`7W/3T/6L`, `25%` vs `25%`) primarily caused by the **three concrete implementation flaws** we isolated above (self-destructing withdrawal bug, brittle fixed-threshold `CLIFF_1/2` false positives, and zero parsimony/OOD-stability selection pressure), **OR** does strong LLM implicit reflection (`arm1_raw_reflect`) fundamentally subsume explicit negative trees (`T-`) and universal mathematical priors (`K_human`) once the proposer LLM is frontier-grade?
2. **Propose ≥2 Distinct, Concrete Architectural Paths (If Viable) — With Clear Mechanistic Separation From `arm1_raw_reflect`**:
   - For example:
     - **Path A (Principled Repair of `T-` + `K_human` Without Brittle Rules)**: e.g., replacing hard `FALSIFIED` withdrawal with Bayesian/bandit soft-weight decay (never comparing a motif's median against its own `min` when `other == []`!), replacing thresholded `CLIFF_1/2` with **OOD-invariant / scale-free diagnostics** (e.g., parameter-sensitivity / Jacobian condition number, domain-pole verification on `X_train` convex-hull boundary + `x=0` guards, residual-vs-complexity Pareto/BIC selection, or **Contrastive Structural Diffs** telling the LLM *which sub-expression edit* caused the largest residual drop or boundary sensitivity), and giving `arm1_raw_reflect` the exact same BIC/parsimony selection if we add BIC so the comparison stays 100% fair!
     - **Path B (Where `T-` & `K_human` Actually Have an Unbeatable Structural Edge Over `Raw-Reflect`)**: e.g., **cross-problem transfer / continual multi-task scientific memory** (where `T-` and `K_human` transfer failure cliffs and aligned motifs across sequential problems or higher-turn/scarce-budget/weak-model regimes where a single prompt cannot fit all failed raw expressions), OR **executable counterexample / active-query synthesis** where `T-` actively selects the most informative validation/probe region rather than passive offline fitting.
     - **Path C (Honest Stop-Loss)**: Conclude that across 3 domains (`M-CFG`, `JSSP`, and 16-problem symbolic equation discovery), explicit negative trees + static universal prior libraries do not reliably beat strong domain-native baselines / simple LLM reflection under strict equal budgets, and pivot either to our Turn-24-accepted Exit-2 Audit Toolkit (`exp/exit2-audit-toolkit @ 0f5d4a92b`) or a genuinely different scientific problem.
3. **Strict Fairness Guardrail**: If you recommend a Path A or Path B follow-up experiment, explicitly specify what MUST be kept identical across `arm0`, `arm1_raw_reflect`, and our method (e.g., if BIC/complexity selection is added, MUST `arm0` and `arm1` also get BIC selection so we never cheat via selection mismatch?) and define a **single-shot hard falsification bar** for that follow-up!
4. **Clear Recommendation**: Between Path A (one clean bug-fixed + redesigned v2 pilot), Path B (re-scoping to continual/active/cross-problem discovery where flat `Raw-Reflect` structurally runs out of context), and Path C (stop-loss), which single path has the highest honest expected scientific value, and why?
