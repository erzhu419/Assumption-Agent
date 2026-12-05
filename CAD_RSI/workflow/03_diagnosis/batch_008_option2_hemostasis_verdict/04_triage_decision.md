# Round 8 Neon PI Triage Decision — Option 2 (`v2 Phase 1–2`) Dual-Model Verdict & Mandatory Human Checkpoint

- **Batch**: `03_diagnosis/batch_008_option2_hemostasis_verdict`
- **Frozen Audited Code Commit**: `1d0ea9737074c2adc3b47be862ba366e9be00c16` (`103/103` pytest)
- **Sealed 15,120-Run Experiment Archive**: `c14e6f480d41ff3f3fae5094b3decc1cb4ed0ecd` (`GLOBAL_INTEGRITY_GATE = PASS`)
- **Tier-2 Web Audit**: `03_web_diagnosis.md` (ChatGPT Web `6 Pro`, `model_downgrade_suspected = false`, `elapsed = 881.8s`, `16,694 chars`)
- **Dual-Model Verdict**: **`needs_targeted_fix`** (`Option 2 = Conditional Fix`; **Phase 3 NOT authorized**; frozen v1 `KILL` permanently preserved; Round 8 reaches `max_rounds = 8` -> mandatory human gate before any further compute or code changes).

---

## 1. Executive Synthesis & Local Fact-Check Verification

Neon PI **fully accepts** ChatGPT Web `6 Pro`'s Round 8 ruling:
1. **Engineering Hemostasis Made Real Progress, Scientific Claim Has NOT Passed**:
   - **Verified Win (Shared Infrastructure)**: 3-layer untouched `val_obs` certification slashed `FAR_global` ~30× across all 7 arms (`30.6%–33.3% -> 0.6%–1.2%`; `v2_B` `F`: `136/138` correct certifications = `1.45%` conditional error at `38.3%` coverage vs `A`: `134/136` at `37.8%` coverage). This is a **shared certification infrastructure win**, not an `F`-exclusive win, and `val_global_ucb` (trimmed mean + 1 SE) must be framed strictly as an empirical safeguard, not a distribution-free 95% UCB theorem.
   - **Unresolved Core Bottlenecks**:
     - Full 10,080-run `v2_A` (`N=48, b0=25%`) remains **`KILL` (4/4)** (`F` D/C `0.00538` vs `A` `0.00607`; `HIGH_q_fid` `-12.6%`, `LOW_q_fid` `-9.2%`).
     - `v2_B` (`N=72, b0=25%`, `STANDARD` only -> **`INCOMPLETE_SMOKE`**) ranks `F` and `F_minus` tied #1 on D/C point estimate (`0.00462` vs `A` `0.00436`, `+5.95%`, 95% CI `[-0.000214, +0.000752]`, Holm `p = 0.8321`; Discovery `51.39%` vs `A` `53.61%`, Cost `113.37` vs `124.35`, Evals `65.15` vs `27.73`), with all 3 positive orthogonal slices (`HIGH_q_fid +11.1%`, `LOW_q_id +18.2%`, `LOW_q_sel +15.3%`) still crossing zero.
     - `v2_C` (`N=72, b0=15%`, `STANDARD`) degrades across both axes (`HIGH_q_fid -9.1%`, `LOW_q_fid -21.7%`).
     - `F` vs `F_minus_trajectory` shows **`0.0000 [0.0000, 0.0000]`** difference — Layer 2 trajectory module has zero empirical support and must NOT be claimed as a validated contribution.
2. **Exact Local Fact-Check of Two Minor Forensic Queries Raised by GPT-6 Pro**:
   - **Check 1 (`0.094 -> 12.494` MSE field)**: Directly verified in raw `results.jsonl` (`world_a_dynamics | outdated | LH | low | standard | seed=2`, `F_bidirectional_full`):
     - `v1`: `mech = comp_a__cubic_restoring__linear_restoring__quadratic_drag` (global, NOT `piecewise:`), `train_mse = 0.1060`, **`heldout_mse_all = 0.0945`** (`disc = 1.0`).
     - `v2_A`: **exact same global `mech_id`**, `train_mse = 104.2312`, **`heldout_mse_all = 12.4943`** (`disc = 0.0`).
     - Thus `0.0945 -> 12.4943` **was** clean evaluator `heldout_mse_all` (true generalization collapse), NOT `train_mse`. However, we **fully accept** GPT-6 Pro's broader statistical critique (`R8-P1-4`): one cell example + contamination probability (`1 - 0.88^42 = 99.5%`) does NOT prove OLS lottery explains 100% of the `LOW_q_fid` drop — full causal attribution requires a controlled `L2 vs Huber` 2×2 on matched inputs.
   - **Check 2 (`all_train_obs` count & outlier distribution)**: Accepted (`P2`). With `n_val = 6` held out, exhausted budgets yield `42` (`N=48`) and `66` (`N=72`) training points (not `40`), and `data_matrix.py` generates signed `±Uniform(2.5, 4.5) * max(|y|, 1)` outliers (not constant `+4.5|y|`).

---

## 2. Accepted Issue Ledger Reconciliation (`0 P0`, `8 Open P1`)

| Issue ID | Severity | Status | Summary & Disposition |
| :--- | :---: | :---: | :--- |
| `V1-P1-4` | P1 | Open (Deferred) | Phase-3 `KG3` / `KG4` redesign — remains deferred; Phase 3 is NOT authorized. |
| `V1-P1-5` | P1 | Open | `F` vs `F_minus_trajectory` = exact `0.0000` across primary metrics & `KG4`; stop claiming Layer 2 trajectory module as empirically supported. |
| `R8-P1-1` | P1 | Open (Accepted) | **40-regime multiplicity bug (`metrics_and_gates.py`)**: `st["p_value"] < alpha_holm` applied uncorrected `p` instead of Holm across 40 regimes (`40 * 0.0078125 = 0.3125`, `0/5` `v2_B` `YES` regimes survive multiplicity -> exploratory only). Must fix before any confirmatory run. |
| `R8-P1-2` | P1 | Open (Accepted) | **`KG2` threshold correction**: Frozen `metrics_and_gates.py` requires per-bad-prior `Retention >= 0.70` and `Recovery >= 0.50` (NOT `RejRecall >= 70%`). In `v2_B`, `correct_out_of_scope` (`70.8%/52.8%`) and `outdated` (`70.8%/54.2%`) already pass; ONLY `wrong_plausible` fails (`68.1%/38.9%`). |
| `R8-P1-3` | P1 | Open (Accepted) | **Option B parameter-sharing collapse (`baselines.py:1962`)**: `len(distinct_b0) == 1` silently routes a same-formula per-scope-parameter `piecewise:` model to `_fit_global_hypothesis` (forced shared parameters), altering the hypothesis class. Must fix structural deduplication & refit routing before any `2×2`. |
| `R8-P1-4` | P1 | Open (Accepted) | **Controlled causal attribution for `LOW_q_fid`**: Retract "100% explained by OLS lottery" overclaim; quantify via matched-input `L2 vs Huber` comparison + `2×2` ablation before drawing final conclusions on `LOW_q_fid`. |
| `R8-P1-5` | P1 | Open (Accepted) | **Statistical phrasing discipline (`KG2` & noise model)**: Retract "`16%` proved minimax theorem" and "fully distribution-free" claims; accurately state Gaussian-inlier + `bias in [0, 0.30]` + `sd <= 0.30` + `contamination <= 0.18` envelope. Defer same-scope `E_t^persistent = inf_theta prod_{b<=t} e_b(theta)` and `H_0^{local}` vs `H_0^{transfer}` to separate future research (do NOT mix into capped `2×2`). |
| `R8-P1-6` | P1 | Open (Accepted) | **Certification framing boundary**: Report `FAR_global = 0.56%` (`2/360`), conditional error `1.45%` (`2/138`), and coverage `38.3%` together; state explicitly that `val_global_ucb` is an empirical safeguard (not a proved 95% distribution-free UCB) and benefits `A` and `F` equally. |

**Mandatory P0 Guardrails If Option A Proceeds**:
1. NEVER replace `minimize_null_ramp`'s worst-case null minimization with Huber fitting (would break Ville/supermartingale dominance).
2. NEVER allow untouched `val_obs` to participate in Top-3 selection or refit ranking.
3. NEVER grant `F` unbilled evaluations/fits; upgrade linear + nonlinear prediction fitters identically across ALL 7 arms.

---

## 3. Mandatory Human Decision Checkpoint (`max_rounds = 8` Reached)

Per `workflow/loop_state_code.json` (`max_rounds = 8`) and the User's Option 2 discipline, we pause cleanly here for the human PI to choose among three concrete paths:

1. **Option A (GPT-6 Pro Recommended — ONE Capped Final `2×2` Diagnostic + Fresh-Seed Confirmation Gate)**:
   - Fix `R8-P1-1` (true 40-regime Holm) & `R8-P1-3` (preserve per-scope vs shared parameter class in Option B), run ONE bounded `2×2` (`L2 vs fair Huber` × `Option B Top-1 vs Top-3`) on `STANDARD` (`N=48` and `N=72, b0=25%`) PLUS GPT-6 Pro's **Fair Coverage Control** (giving `A_pure_data` identical `B_0` balanced scope exploration & refit opportunity to test whether `F`'s gain is genuinely bidirectional or just generic coverage).
   - Run ONE fresh-seed confirmation under hard pre-registered stop/go criteria (`N=72, b0=25%` overall `F` vs best fair single-sided `D/C >= +10%` with CI > 0; non-inferior Discovery at `N=48` and `HIGH/LOW q_fid`; all `KG2` bad-prior `Retention >= 70% / Recovery >= 50%`; residual gain over Fair Coverage Control; no regression in certification or `FalseRev`).
   - **Hard Stop Rule**: If this single capped test fails -> **immediately stop patching and archive Paper 2**!
2. **Option B (Hard Stop & Archive Paper 2 Now)**:
   - After `25,200` audited runs (`10,080` v1 + `15,120` v2), stop further compute investment in Paper 2's bidirectional superiority claim, archive the verified negative results + 3-layer certification engineering package cleanly on branch `paper2/constructive-admissibility-rsi`, and terminate the two idle swarm workers.
3. **Option C (Freeze Code at `1d0ea9737` & Pivot to Honest Diagnostic / Negative-Result Paper)**:
   - No further architecture patching; frame an empirical/methodological study around (i) 3-layer certification eliminating winner's-curse `FAR` (`33% -> 0.6%`), (ii) composite-null identifiability vs per-batch reset (`E_t^persistent` theory), and (iii) honest negative results showing when naive bidirectional coupling underperforms pure data under equal budget.
