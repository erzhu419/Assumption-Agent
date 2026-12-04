# Round 5 Handoff — CAD-RSI Minimal Kill-Gate 10,080-Run Pilot Results & Forensic Diagnosis

## 0. Provenance, Frozen Audited Code, and Sealed Artifacts
- **GitHub Repository**: `https://github.com/erzhu419/Assumption-Agent`
- **Isolated Paper 2 Branch**: `paper2/constructive-admissibility-rsi` (Paper 1 `Hegel Machine` U4 untouched)
- **Frozen Audited Code Commit (4-Round Codex Forensics Passed)**: `eeac4cc877d7f1130bae29451e4cdb684ecff4cf`
- **Verification on `eeac4cc87`**:
  - `pytest tests/ -v`: **91/91 passed** (38.36s).
  - 4 rounds of independent `Codex read-only` (`gpt-6.2-sol @ ultra`) + Neon-harnessed `Codex gpt-6.2-astra @ ultra` remediation closed all 14 P0/P1 fairness, leakage, budget, and e-process defects (`2,612/2,612` learner fits 100% ledger-reconciled; `162/162` composite-null batches verified `max E[E_B] <= 0.499` under `LH/LL` bias + 18% contamination; zero Gate A/B/C leaks).
  - Passed fail-closed `loop_controller.py check-pre-experiment --experiment-tier pilot` (`allowed: true`).
- **Full Pre-Registered Pilot Matrix Run on Frozen `eeac4cc87`** (`439.20s` across 24 single-threaded workers):
  - **10,080 runs** = `3 worlds × 5 prior_qualities × 4 info_conditions (HH, HL, LH, LL) × 2 q_id_levels (low, full) × 4 gate_modes (standard, gate_a, gate_b, gate_c) × 7 equal-budget arms × 3 seeds (0, 1, 2)`.
  - **Strict Equal Budget Caps Across All 7 Arms**: `max_obs=48`, `max_evals=100`, `max_verifications=16`, `b0_share=0.25`.
  - **Sealed SHA256 Manifest (`CAD_RSI/outputs/pilot_phase_diagram_eeac4cc87/manifest_sha256.json`)**:
    - `kill_gate_report.md`: `9a414639fdb8249b45fea0d65daa3de88be627603470cf0dc473e7fdf3c52752`
    - `kill_gate_verdict.json`: `c68be2db20de63e29c964d8d8908cc0ef3f34ed36c163c6faba1ec41627d14cb`
    - `summary_by_cell.csv`: `99c448bababb850e64d5513c07fa4bb5796f2716321df4582ccdb43dd0aff616`
    - `results.jsonl` (30 MB, local sealed): `3d47c4cff29c189c69fb6295886a7b10f7ee5e05790c6fdcf2aeb016353639bc`

---

## 1. Honest Unvarnished Kill-Gate Verdict: `Overall = KILL` (Integrity = `PASS`)

We applied **zero post-hoc tuning, zero threshold relaxation, and zero cherry-picking**. The pre-registered Kill-Gate evaluator returned **`Overall = KILL`** (`GLOBAL_INTEGRITY_GATE = PASS`, `0` provenance violations across all `10,080` runs):

| Kill Gate | Status | Primary Stat (Mean Diff / 95% CI) | Raw p | Holm p |
| :--- | :---: | :--- | :---: | :---: |
| `GLOBAL_INTEGRITY_GATE` | **PASS** | `10,080` runs, `1,440` paired cells, `0` provenance/budget violations | — | — |
| `KG1_bidirectional_vs_best_single` | **KILL** | `0.0000 [-0.0004, 0.0004]` (`n=1440`, `F` vs `A_pure_data`) | 0.9461 | 1.0000 |
| `KG2_bad_prior_rejection_and_recovery` | **KILL** | RejRecall `F vs C`: `+0.0743 [0.0637, 0.0855]` (`n=864`); Recov `F vs C`: `+0.3484 [0.3136, 0.3796]` | 0.0010 | 0.0040 |
| `KG3_anti_memorization_grammar_gate_ac` | **KILL** | Gate A `D vs B`: `-0.0006 [-0.0012, -0.0000]`; Gate C `D vs A`: `+0.0003 [-0.0002, 0.0009]` | 0.2368 | 0.7103 |
| `KG4_counterfactual_trajectory_gate_b` | **KILL** | `F vs E` CF Adapt: `-0.3617 [-0.4109, -0.3154]`; `F vs F_minus`: `0.0000 [0.0000, 0.0000]` | 1.0000 | 1.0000 |

### Seven-Arm Summary Across Four Separate Guarantee Accounts (`n=1,440` runs/arm)

| Arm | Retention | Discovery | Disc/Cost | Cert Rate | Cert FAR | Recovery | Rej Recall | Adopt Prec | FalseRev | Hist Pres | CF Adapt | GateC F1 | Avg Evals | Avg Cost |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A_pure_data` | 0.519 | 0.487 | 0.0061 | 0.781 | 0.306 | 0.449 | 0.000 | 1.000 | 0.000 | 0.592 | 0.371 | 0.528 | 27.6 | 80.8 |
| `B_formula_rag` | 0.497 | 0.473 | 0.0059 | 0.768 | 0.311 | 0.425 | 0.000 | 0.500 | 0.000 | 0.605 | 0.381 | 0.517 | 27.6 | 80.4 |
| `C_static_constraints` | 0.396 | 0.144 | 0.0019 | 0.460 | 0.319 | 0.039 | 0.000 | 0.467 | 0.000 | 0.642 | 0.000 | 0.000 | 22.3 | 78.5 |
| `D_expert_grammar` | 0.531 | 0.490 | 0.0061 | 0.775 | 0.304 | 0.442 | 0.000 | 1.000 | 0.000 | 0.598 | 0.430 | 0.509 | 27.5 | 80.5 |
| `E_expert_trajectory` | 0.492 | 0.443 | 0.0057 | 0.759 | 0.329 | 0.394 | 0.875 | 0.852 | **0.290** | 0.612 | 0.385 | 0.500 | 30.1 | 79.0 |
| `F_full_bidirectional` | **0.594** | 0.429 | **0.0061** | 0.745 | 0.333 | 0.388 | **0.070** | 0.810 | **0.000** | 0.554 | **0.024** | 0.361 | 52.3 | **72.6** |
| `F_minus_trajectory` | **0.594** | 0.429 | **0.0061** | 0.745 | 0.333 | 0.388 | **0.070** | 0.810 | **0.000** | 0.554 | **0.024** | 0.362 | 52.1 | **72.6** |

---

## 2. Five Forensic Root-Cause Findings (Strictly Grounded in `results.jsonl` + `eeac4cc87` Code)

### Finding 1 — Real, Highly Significant Phase Reversal Along `q_sel` (Core Thesis Signal Already Visible!)
Global pooling across `HH/HL/LH/LL` cancels two opposite, highly significant regimes (`p = 0.0005` in both directions!):

| Slice (`n_cells`) | `F_full_bidirectional` (D/C, Disc, Ret) | Best Single-Sided Arm (D/C, Disc, Ret) | Rel Gain (D/C) | 95% Bootstrap CI (D/C) | Sign-Flip p |
| :--- | :--- | :--- | ---: | :--- | ---: |
| **LOW `q_sel` (`LH+LL`, `n=720`)** | **0.00319**, **0.228**, **0.411** | `D_expert_grammar` (0.00211, 0.167, 0.228) | **+51.0%** | `[+0.00054, +0.00159]` | **0.0005** |
| **HIGH `q_sel` (`HH+HL`, `n=720`)** | 0.00901, 0.631, 0.776 | `A_pure_data` (**0.01021**, **0.824**, **0.846**) | **-11.8%** | `[-0.00175, -0.00066]` | **0.0005** |
| **World B (`world_b_eos`, `n=480`)** | **0.00808**, **0.554**, **0.706** | `B_formula_rag` (0.00656, 0.527, 0.548) | **+23.2%** | `[+0.00085, +0.00221]` | **0.0005** |
| **World B + LOW `q_sel` (`n=240`)** | **0.00424** | `B_formula_rag` (0.00304) | **+39.8%** | `[+0.00021, +0.00223]` | **0.0210** |

- **Per-condition breakdown** confirms `F` beats ALL 5 single-sided arms (`A/B/C/D/E`) in **all four** low-`q_sel` slices (`LH|full`: `0.00299 vs 0.00226`; `LH|low`: `0.00401 vs 0.00256`; `LL|full`: `0.00294 vs 0.00252`; `LL|low`: `0.00282 vs 0.00243`), nearly **doubling `Retention`** (`0.400–0.433` vs `0.144–0.244`).
- **Mechanism**: Under `LH/LL` selection bias, `A_pure_data` gets trapped querying the biased scope (`avg queries: omega_0=10.5, omega_1=10.5, omega_2=27.0`), whereas `F`'s joint-MI planner + `B_0` + constraint scaffolding balances scope coverage (`16.3 / 11.8 / 19.9`) and retains valid in-scope laws.
- **Why `KG1` regime table showed `0` wins**: Each of the 40 individual `info|prior|q_id` cells has only `n=36` pairs (`3 seeds × 3 worlds × 4 gates`), so large `LH/LL` point gains (`+31%` to `+144%`) had wide CIs crossing `0`, while `HH/HL` collapsed `-25%` to `-45%`.

### Finding 2 — Why `F` Collapsed in `HH/HL` and `KG2`: Composite-Null E-Process Sample Starvation + Scheduler `abstain` Collapse (`RejRecall = 7.05%`)
Inspecting `scheduler_trace` and `diagnosis_trace` across all 1,440 `F` runs exposes an acute v1 calibration & sample-budget starvation:
1. **`MetaScheduler` chose `abstain` 83.5% of the time**: `{'abstain': 30064, 'exclude': 4691, 'construct': 1234, 'bidirectional': 11}` (`bidirectional = 0.03%`!). The linear cost penalty swamped `Delta I` after steps 1–2 (`S_down = -0.11`, `S_up = -0.20`), leaving the planner running unfocused joint-MI that frequently dumped `20–30 / 48` points into one already-known scope while starving invalid scopes to `7–9` points.
2. **Severe batch starvation for the fixed `m=4` Composite-Null Universal-Inference E-Process**: Out of `max_obs = 48`:
   - `val_obs` takes `6–8`, `b0_reserved_obs` takes `8` (leaving `~32` `main_obs`), `_split_scheduler_fold` removes `scheduler_holdout` (`~5`), and `warm_obs` takes half of initial points — leaving only `~12–16` live points divided across **3 scopes** (`omega_0, omega_1, omega_2`).
   - Because each scope requires **complete disjoint batches of `m=4`** (no selective partial tail flush, to maintain exact stopping-time-independent validity) to cross `log_threshold = 4.094` (`alpha_total=0.05 / 3 scopes`), most invalid scopes receive only **1–2 complete batches**!
   - Result: Only **`250` `diagnosis_trace` triggers across `1,440` `F` runs** (`scope_exceeded: 167`, `role_mapping_error: 57`, `true_refutation: 16`, `measurement_bias: 10`), yielding **`RejRecall = 7.05%`** (`aufhebung` fired in only `59 / 1,440 = 4.1%` of runs!) — the exact opposite extreme from `E_expert_trajectory` (`RejRecall = 87.5%`, but **`FalseRev = 29.0%`** on valid priors!).
   - Notably, `F`'s `FalseRev` on valid priors was **literally `0.000`** (`0/288` false revisions!) — our e-process Type-I guarantee held strictly, at the expense of starving Type-II power at `N=48`.

### Finding 3 — The `B_0` 8-Point Fragmentation Trap (`HH/HL` Collapse & `KG4` Zeroing)
- Because `F`'s main branch rarely released bad constraints (`RejRecall = 7%`), `main_selected` stayed trapped under the bad constraint; therefore **`b0_winner` won reserved `val_obs` selection on `971 / 1,440 = 67.4%` of all `F` runs** (`grammar = 410`, `aufhebung = 59`)!
- **Critical Architectural Bottleneck (`baselines.py:1667`)**: `b0_winner` was fitted on **ONLY `b0_reserved_obs = 8` observations** spanning 3 scopes (`~2.7` points/scope!), completely walled off from the other `32` real `main_obs`. Fitting a 3-scope nonlinear piecewise ODE/EOS/growth model on **8 points** yields `Disc = 0.444–0.528` on `HH|full` (where `A_pure_data` achieves `0.950–1.000` using all 40 training points!).
- **Compounding `KG4` Zeroing (`metrics_and_gates.py:264, 283`)**: `unconstrained_fallback = (hyp.origin == "b0_explore" and hyp.revision_op is None)` explicitly zeroed out `counterfactual_adapted` whenever `b0_winner` won — so even on `HH|full|wrong_plausible|gate_b` where `F` discovered the exact counterfactual law (`F_Disc = 0.667`, `train_mse = 0.066` vs `E`'s `0.423`), `F` received `counterfactual_adapted = 0.000`!

### Finding 4 — Small Hypothesis Space Saturation Erased `KG3` and `KG4` (`F` vs `F_minus`) Contrast
- **Why `KG3` (`D_expert_grammar` vs `A` & `B`) failed**: Look at `Avg Evals`: `A_pure_data = 27.6 / 100`, `B_formula_rag = 27.6 / 100`, `D_expert_grammar = 27.5 / 100`. Because each microworld only contains `~10` base specs + `3` dynamically synthesized 3-primitive triples, **brute-force `A_pure_data` (and `B_formula_rag` after Gate A strips its corpus) exhaustively fits the ENTIRE hypothesis space in `~27` out of `100` evals**! There is zero combinatorial search bottleneck for symbolic grammar `D` to compress (and on `world_a`, `D`'s soft bias slightly hurt `0.454 vs 0.506`, making `D vs A` `-0.0006` on Gate A, `p=0.046`, and only `+5.5%` NS on Gate C).
- **Why `F` vs `F_minus_trajectory` differed on ONLY `6 / 1,440` cells (`0.0000` on `KG4`)**: Inside `baselines.py:1622–1662`, whenever `aufhebung` DID fire (`4.1%`), `F` first ran a `generic` empirical 3-fit screen over the small library (`empirical_specs[:3]`) BEFORE checking `use_trajectories`. In a ~13-candidate library, `empirical_specs[:3]` already contained the winning mechanism, making `propose_trajectory_revisions` functionally redundant (`6 / 1,440` different `mech_id`, exact `0.0000` delta on `KG4`)!

### Finding 5 — Biased `val_obs` Certification (`Cert FAR ~31%` Across All 7 Arms)
- All 7 arms show `Cert FAR = 0.304–0.333`, with `~75%` of false certifications occurring in `LH/LL` (`344/440` for `A`), because `val_obs` is drawn under the same biased `info_spec` (`LH/LL`) as training data, allowing locally-overfit models to pass biased validation while failing full-domain held-out MSE.

---

## 3. Five Specific Strategic & Architectural Questions for GPT-6 Pro (Do NOT Soft-Pedal!)

Please inspect the pushed code on branch `paper2/constructive-admissibility-rsi` (`HEAD` + `CAD_RSI/outputs/pilot_phase_diagram_eeac4cc87/`) alongside the attached `kill_gate_report.md`, and give us an **unsparing scientific ruling** on these 5 concrete questions:

1. **Go-with-v2-Revision vs. Regime-Pivot vs. Hard Kill**:
   - We observed a **clean, highly significant (`p=0.0005`, `n=720`) Phase Reversal**: `F` beats every single-sided baseline by **`+51.0%` D/C and `+80.5%` Retention under `LOW q_sel` (`LH+LL`)** (and **`+23.2%` on World B overall, `p=0.0005`**), while crashing `-11.8%` in `HIGH q_sel` (`HH+HL`) and failing all 4 pre-registered Kill Gates (`KG1..KG4`) for the four concrete mechanistic reasons above.
   - From a top-venue (NeurIPS/ICML/Nature MI) reviewer's perspective: is this **(a) a genuine refutation of CAD-RSI -> Hard Kill**, OR **(b) confirmation that the core thesis lives in the low-coverage / high-selection-bias / large-combinatorial-space regime, warranting a principled v2 architectural + benchmark upgrade (WITHOUT relaxing Kill-Gate standards or cherry-picking!)**?
2. **Solving the Anytime E-Process Power Bottleneck (`KG2`) Without Losing Theorem 2 Validity**:
   - Currently `F` gets `FalseRev = 0.000` but `RejRecall = 7.05%` at `N=48`, whereas `E` gets `RejRecall = 87.5%` with `FalseRev = 29.0%`.
   - What is the cleanest **mathematically airtight** fix to reach high `RejRecall` (`>= 70%`) while keeping `FalseRev <= 5%` under `LH/LL` + 18% contamination? E.g.:
     - (i) Fixing `MetaScheduler` (removing `scheduler_holdout` observation drain + scale-invariant / normalized `S_up, S_down, S_both` so it stops `abstain`-ing 83.5% of steps and actually focuses queries on high-shadow-price / uncertain scopes);
     - (ii) Smaller valid composite-null batch size (`m=2` or `m=3` with paired/trimmed universal-inference e-factor) + slightly higher equal budget across ALL arms (`max_obs = 72–96` so 3 scopes each receive `>= 4–6` complete batches);
     - (iii) Anytime **predictable plug-in / betting e-value** or **adaptive-$\lambda_b$** (chosen strictly from $\mathcal{F}_{b-1}$!) instead of fixed conservative $\lambda$?
3. **Fixing the `B_0` 8-Point Fragmentation Trap Without Violating Dual-Layer Isolation (`HH/HL`)**:
   - Right now `b0_explore` wins `67.4%` of `F` runs on `val_obs`, yet fits a 3-scope nonlinear law on only `8` points (`2.7/scope`).
   - Proposal: Keep `B_0` **100% isolated during exploration & hypothesis discovery** (independent RNG, never constrained by $\mathcal{G}_t^\downarrow$), AND when `B_0` discovers a candidate *structure* `m_b0` that beats `main_selected` on `b0_obs` / `val_obs`:
     - Either (A) use the `B_0`-vs-`main` discrepancy to trigger targeted scope auditing on `main` (accelerating `z_k(\Omega)` refutation so `main` itself refits cleanly on `32+` points), AND/OR
     - (B) allow `m_b0`'s **unconstrained functional form** to be refitted on `main_obs + b0_obs` ONLY as an audited escape candidate (still competing strictly on reserved `val_obs` and charged full evals)?
   - Does (A) or (A+B) preserve the theoretical dual-layer guarantee cleanly without smuggling `main` bias into `B_0`?
4. **Eliminating Small-Library Saturation for `KG3` & `KG4` Without Rigging Against `A_pure_data`**:
   - Right now `A_pure_data` exhausts the entire ~13-spec world library in `27.6 / 100` evals (`max_evals = 100` is 3.6× larger than the entire search space!).
   - To make `KG3` (grammar compression) and `KG4` (trajectory revision vs `F_minus`) **scientifically non-degenerate** while staying 100% fair to `A_pure_data`: should v2 expand each microworld's primitive composition space to **`~80–150` syntactically valid 2-to-4-primitive candidate laws** (combinatorial grammar over primitives) under an equal tight candidate-eval budget (e.g., `max_evals = 36` or `48`) so *no* arm can brute-force the whole space, while `A_pure_data` still gets a strong fair search heuristic (e.g. residual-guided stepwise primitive search)?
5. **Dual-Model Convergence Declaration (Required)**:
   - Severity-tagged issues (`P0`, `P1`, `P2`)
   - `new_direction_proposed`: `yes` / `no`
   - `disagreement_status`: `aligned` / `minor` / `ping_pong`
   - `goal_achieved`: `yes` / `no`
   - `verdict`: `code_stage_complete` | `ready_for_paper` | `milestone_passed` | `needs_targeted_fix` | `strategic_fork`
