# Round 2 — Stage 0 + Stage 1A Core Build, Local Forensic Closure & Honest Dev Diagnostics

- **Branch**: `feat/hegel-autopilot-v2` (`https://github.com/erzhu419/Assumption-Agent/tree/feat/hegel-autopilot-v2`)
- **Code Commit**: `d54800c4eeea9079c33e3b436e2b0cc77974be2c` (all code & tests; this doc committed directly on top)
- **Contract Authority**: `docs/hegel_autopilot_v2/02_stage0_frozen_contracts.md` (`P0-01` – `P0-08`)
- **Verification**: **89 passed, 0 failed, 0 skipped** in `8.88 s` (`Python 3.10.12`, `pytest 9.0.3`, real `SUMO 1.27.1` / `libsumo 1.27.1` on RESCO `cologne8`)
- **Scope**: Simulation-only closed-loop autonomous driving research; sealed confirmation families (`ellipse_aniso`, `lon_priority`) remain strictly quarantined and untested.

---

## 1. Stage 0 + Stage 1A Code Inventory

Built in parallel across two disjoint worktrees and merged cleanly onto `feat/hegel-autopilot-v2`:

| Module / Script | Role | Contract Coverage |
|---|---|---|
| `hegel_ad/contracts.py` | Six frozen versioned (`1.0`) boundary messages + strict whitelist `validate_observation_packet` | P0-02 |
| `hegel_ad/bicycle2d.py` | 10-state dynamic single-track vehicle (`dt=0.05s`, `Δt_ctrl=0.20s`), fractional transport delay ring buffer, separate actuator lag + rate limits, low-speed kinematic blend, `nominal`/`box`/`circle` allocators + sealed-custody guard (`ellipse_aniso`, `lon_priority`), swept-OBB collision | P0-03, P0-07 |
| `hegel_ad/detection.py` | Fixed-$h$ wrapped-angle prequential innovation audit over contiguous windows `|I| ∈ {1,4,16}`, episode-level split-conformal calibration (`q_h = +∞` if $k > n$), 4-way router (`path1`/`path2`/`path3`/`undecidable`) | P0-05 |
| `hegel_ad/shield.py` | Reduced-order 2 s common-backup certificate enforcing $\exists\kappa\;\forall M$ (non-anticipative backup before model reduction), decision-relevant `information_gain` $I(C;Y)$, `choose_probe` | P0-05 |
| `hegel_ad/inheritance.py` | 3-level `PredicateVector` (Level-1 task capability, Level-2 4 hard outcomes, Level-3 independent nested clearance & TTC tiers), monotone high-water baseline, Hoeffding LCB admission gate, DAG `DependencyGraph` with recursive revocation & independent `replay()` verification | P0-06 |
| `hegel_ad/hegel_symbolic.py` | 16-model factorial operator DSL (`GRID`), causal `replay()`, `sensor_anomaly()` offset check (without altering physical law), `limit_subsumes()`, `SymbolicLibrary` (`flat=True` vs dependency-aware branching `flat=False`) | P0-04, P0-06 |
| `hegel_ad/baselines.py` | Budget-matched `Base-Nominal`, `Robust-MPC`, `Bayes-Nonlinear` (IMM/grid filter w/ hazard + jump reset), `Bayes-EKF`, `Flat-Same-Library`, `Hegel-AD-Symbolic` sharing identical observations, shield, candidates, and 1-step prediction budget | P0-04, P0-05 |
| `hegel_ad/sumo_adapter.py` | Real `libsumo 1.27.1` closed-loop adapter on RESCO `cologne8` (`speedMode=96`, `laneChangeMode=0`, `--collision.action warn --collision.mingap-factor 0`, multi-connector post-step red-entry detection, evaluator-side reciprocal follower + gap-corrected TTC, explicit `adapter_ego` vs `sumo_native_traffic` provenance, `CustomClosedLoopScore`) | P0-08 |
| `scripts/hegel_ad/run_stage1a_dev.py` | Seeded 6-stream paired cold/warm Dev Transfer Track runner (`n_cal=19` episodes/hypothesis under fixed shielded nominal policy) | P0-01, P0-02, P0-07 |
| `tests/hegel_ad/{test_stage0_contracts,test_stage1a_exit_criteria,test_sumo_adapter}.py` | **89 tests** (`24` contract + `41` closed-loop Stage 1A + `24` real `libsumo 1.27.1`) | P0-01 – P0-08 |

---

## 2. Independent Local Forensic Audit & 3-Cycle P0 Closure Ledger

Before requesting `6.3 Astra Pro` review, we ran three independent read-only adversarial audits via Codex `gpt-6.3-astra @ ultra` on `feat/hegel-autopilot-v2`, reproducing and closing every contract bug with dedicated regression tests:

| ID | Defect Reproduced Locally | Fix & Verified Regression (`d54800c4e`) |
|---|---|---|
| **P0-F1** | `PredicateVector` fused clearance and TTC with `and`, allowing low TTC (`1.0 s`) to conceal a clearance regression (`2.0 m → 0.1 m`) and pass `InheritanceGate.commit()`. | Split into independent nested clearance (`>=0.5, 1.5, 2.5 m`) and TTC (`>=1.5, 2.5 s`) vectors. Exhaustively checked across all `147,456` legal ordered pairs; both masking regressions rejected. |
| **P0-F2** | `EvalTruthRecord` dropped `wrong_way` and `red_light_violation`, leaving `direction_ok=True` on $\psi=\pi$ wrong-way episodes and `signal_compliant=True` on SUMO red-light runs. | Added strict boolean `wrong_way` & `red_light_violation` fields enforcing `utility_u == 0` on any hard violation; `predicates()` derives Level-2 bits directly from `EvalTruthRecord`. |
| **P0-F3 / P1-F3** | `Controller.finish_support()` did not refresh after withdrawal, leaving revoked hypotheses voting in `self.audit` when invalidated after final `observe()` (or after corrupt feedback). | `_refresh_after_withdrawal()` executes in `decide()`, `observe()`, and before the corrupted early return in `finish_support()`; verified exact match against fresh surviving-library replay. |
| **P0-F4 / P1-F4 / P2** | `Bayes-Nonlinear` & `Bayes-EKF` bypassed `path == "path2"` and used rejected-model weights in probe IG and probe costs (causing all 4 pre-fix warm Bayes probes on Path 1!). Branched Hegel also passed unnormalized posterior to `context()`. | All 4 adaptive methods probe strictly on certified `path2` using normalized conformal-compatible weights for IG, probe costs, and Hegel branch selection, with uniform fallback if surviving mass is zero. |
| **P0-F5 / P0-N1..N5** | Real `libsumo 1.27.1` edge cases: (1) multi-connector & 1-tick exit/arrival red crossings missed by first-`via` equality (`:26110729_19_0`); (2) same-lane followers omitted unless `just_changed` & collision left `min_ttc_s = inf`; (3) `getFollower("ego")` blind across connectors while `getLeader("rear")` sees ego; (4) `closing > 1e-6` dropped micro-gap TTC; (5) `getLeader` clipped connector gap at `0.0` flooring clearance at `minGap`; (6) pending target-lane follower masked across separate connectors; (7) fixed lookup horizon missed high-speed leaders. | Fixed all 7 inside `sumo_adapter.py`: BFS connector-chain + exit/arrival red check (verified across all `103` Cologne8 links, `206` red/green cases); evaluator-side `_evaluation_margins()` (strictly outside `_observe()` so hidden routes never leak into the observation firewall!) with reciprocal `getLeader`, `getDrivingDistance` 0.0-clipping guard, multi-connector target-lane reachability, `max(200 m, 5v)` lookup, `closing > 0.0`, and collision `clearance = TTC = 0.0` latch. `test_fresh_rerun_byte_determinism` stays exact in `0.31 s`. |

---

## 3. Honest Stage 1A Dev Results (Pre-Fix `070f3990f` → Post-Fix `d54800c4e`)

Exact paired cold ($U_0$) vs 1-support warm ($U_1$) Transfer Track across 6 stratified Dev families (`base_seed=419`, `traffic_seed=8128`, `n_cal=19` full calibration episodes/hypothesis under fixed shielded nominal policy; runtime `5.751 s`):

### 3.1 Aggregate Five-Way Comparator Table (Paired Deltas vs `Bayes-Nonlinear`)

| Method | $U_0$ (Cold) | $U_1$ (Warm) | $\Delta_{\text{total}}$ vs Bayes | $\Delta_{\text{learn}}$ vs Bayes | Contacts / Area Viol. | Warm Overrides | Mean Cert. Actions | Infeasible Ticks | Warm Probes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Base-Nominal** | **0.827343** | **0.827343** | **+0.004294** | −0.013042 | 0 / 0 | 12.222% (22/180) | 5.806 | 9 | 0 |
| Robust-MPC | 0.791024 | 0.791024 | −0.032025 | −0.013042 | 0 / 0 | 3.333% (6/180) | 6.389 | 13 | 0 |
| **Bayes-Nonlinear** | 0.810006 *(pre: 0.809396)* | **0.823048** *(pre: 0.821070)* | 0.000000 | 0.000000 | 0 / 0 | 10.556% | 5.906 | 13 | **1** *(pre: 4)* |
| Flat-Same-Library | 0.816973 | 0.817006 | −0.006043 | −0.013010 | 0 / 0 | 10.556% | 5.906 | 13 | 1 |
| Hegel-AD-Symbolic | 0.816973 | 0.817006 | −0.006043 | −0.013010 | 0 / 0 | 10.556% | 5.906 | 13 | 1 |

- Six-stream one-sided 95% zero-contact upper bound: `p_upper(6) = 0.393038` (iid reference only — NOT population safety proof).
- Fixing `P0-F4` (eliminating Bayes's 4 illegal Path-1 probes) **improved** `Bayes-Nonlinear` warm utility from `0.821070 → 0.823048` (`+0.001979`), confirming the Path-1 probes were actively harmful.

### 3.2 Per-Family Breakdown (Post-Fix `d54800c4e`, `[cold, warm]`)

| Family | Support Diagnosis (Hegel/Flat) | Base-Nominal | Robust-MPC | Bayes-Nonlinear | Flat-Same-Library | Hegel-AD-Symbolic |
|---|---|---:|---:|---:|---:|---:|
| `nominal` | `null` | `0.9591 / 0.9591` | `0.8370 / 0.8370` | `0.8961 / 0.9591` | `0.9591 / 0.9591` | `0.9591 / 0.9591` |
| `low_mu_box` | `recalibrate` | `0.8062 / 0.8062` | `0.8187 / 0.8187` | `0.8052 / 0.8062` | `0.8062 / 0.8062` | `0.8062 / 0.8062` |
| `low_mu_circle` | `recalibrate` | `0.8650 / 0.8650` | `0.8187 / 0.8187` | `0.8426 / 0.8650` | `0.8648 / 0.8650` | `0.8648 / 0.8650` |
| `aggressive_cutin` | `dimensional_lift` | `0.7368 / 0.7368` | `0.7270 / 0.7270` | `0.7353 / 0.7270` | `0.7270 / 0.7270` | `0.7270 / 0.7270` |
| `delay` | `recalibrate` | `0.7703 / 0.7703` | `0.7703 / 0.7703` | `0.7703 / 0.7703` | `0.7703 / 0.7703` | `0.7703 / 0.7703` |
| `sensor_bias` | `sensor_anomaly` | `0.8266 / 0.8266` | `0.7744 / 0.7744` | `0.8107 / 0.8107` | `0.7744 / 0.7744` | `0.7744 / 0.7744` |

---

## 4. Brutally Honest Root-Cause Diagnosis (Zero Spin)

Our local code-fact forensic analysis exposed **three critical scientific insights** that directly govern Stage 1B design:

1. **Why `Base-Nominal` (`0.8273`) beats ALL adaptive methods (`Bayes 0.8230`, `Hegel/Flat 0.8170`)**:
   - **Cause A — Shared 16-Model Shield Acts as a Free Oracle-Support Umbrella for `Base-Nominal`**: `shield.py` certifies actions over `_ENVELOPE = factorial_models()` (all 16 Dev parameter combinations + possible sensor acceleration offset). Because utility `U = min(1, progress/108)` penalizes hard violations only (`0`) and imposes **zero cost for shield overrides**, `Base-Nominal` aggressively pursues nominal progress while receiving `12.22%` worst-case shield interventions (`22/180` ticks) for free!
   - **Cause B — `sensor_bias` Accounts for 84.16% of Base's Edge over Hegel/Flat (`0.8266` vs `0.7744`)**: `hegel_symbolic.py` correctly diagnoses `sensor_anomaly` and refuses to corrupt physical law, **but installs no online measurement-bias compensator**. Thus raw biased telemetry keeps rejecting `nominal` at tick 1, locking Hegel/Flat into conservative Path 3 (`Robust-MPC`: `83.64 m` vs Base `89.28 m`).
   - **Cause C — `aggressive_cutin` Accounts for the Remaining 15.84% (`0.7368` vs `0.7270`)**: Adaptive downside risk aversion brakes earlier and hits 4 infeasible ticks (`13–16`) vs Base's 1 infeasible tick (`0`).
   - **Also note `low_mu_circle` support diagnosis**: The single support episode for `low_mu_circle` did not perform enough joint brake+steer excitation to falsify `low_mu_box`, so `replay()` returned an interval admitting both `box` and `circle` (`recalibrate` rather than `dimensional_lift`) — a real manifestation of on-axis unidentifiability!

2. **Why `Hegel-AD-Symbolic` and `Flat-Same-Library` Are 100% Identical Across All 360 Decisions**:
   - `run_stage1a_dev.py:transfer()` constructs a fresh controller per family with 1 support episode and **no formal commitment** (`gate.history == ()`). Therefore `conflicts == []`, Hegel's incompatibility-branching and dependency-revocation paths are **strictly unreachable** in the Stage 1A 6-stream table.
   - Stage 1A verifies plumbing, causal firewall, split-conformal detection, shield quantifier, inheritance gate, and SUMO telemetry, **but provides ZERO experimental discrimination for H2 (`Hegel` vs `Flat-Same-Library`)**.

3. **Known Remaining Non-P0 Limitations (`P1-F1..F4`, `P2`) Scoped Explicitly for Stage 1B**:
   - **`P1-F1` (Shield Surrogate vs 10-State Plant Gap)**: Quantifier $\exists\kappa\;\forall M$ is verified exact inside the 2 s reduced-order surrogate (398/398 warm Dev checks safe), **but** an adversarial plant trace (`low_mu_circle`, seed 22, 7 consecutive `left` ticks → `brake` backup) exceeds the `5.55 m` road boundary by `3.5 cm` (`5.585 m`) because the reduced-order surrogate omits full per-axle yaw dynamics. We must either tighten lateral boundary / yaw-slip margin in `shield.py` or explicitly scope the certificate as reduced-order surrogate only.
   - **`P1-F2 / P1-F4` (Sample Size & H2 Indistinguishability)**: 6 single-layout streams give `p_upper(6) = 39.3%` and empty committed history.
   - **`P1-F3` (Cross-Backend Controller Integration)**: `sumo_adapter.py` emits a 3-entry action mask vs `bicycle2d`'s 7-entry mask and omits `next_tls` from `ObservationPacket`.
   - **`P2` (Blind Custody Clarification)**: `sensor_bias` was used as a Dev negative control in `DEV_REGIMES`; therefore in Stage 1C Confirmation it is treated as an **exposed negative control**, while only `ellipse_aniso` and `lon_priority` remain sealed unseen tire families.

---

## 5. Proposed Stage 1B Plan & Key Strategic Questions for `6.3 Astra Pro` Max

Before building Stage 1B (neural 5-head $P_0$ planner + `EvoAD-Adapted` + `Residual-NN-MPC` + fair 3-track `Hegel-AD-LLM` + multi-shift continual H2 benchmark + SUMO cross-backend unification), we ask for ruthless critique and GO/NO-GO on **five concrete architectural decisions**:

1. **Q1 — Shield Envelope & Fair Adaptation Discriminability**:
   - Giving `Base-Nominal` a fixed shield containing the exact hidden shift grid (`factorial_models()`, including `low_mu=0.32`, `delay=0.25s`, `aggressive_cutin`, and `sensor_bias` offset) collapses adaptation value because the shield rescues `Base-Nominal` on 12.2% of ticks at zero utility penalty.
   - **Proposed Resolution**: Evaluate TWO clean, non-circular shield regimes in Stage 1B (never weakening safety unfairly for any single method):
     - **(a) Non-Clairvoyant P0-Calibrated Common Shield (Primary for Adaptation Discrimination)**: Certified over a realistic **nominal-uncertainty envelope** (dry/nominal physics + bounded disturbance, WITHOUT hardcoding the unseen hidden shift grid in advance), while every method shares that exact same shield — OR an **evidence-updated shield** that starts at P0 nominal envelope and expands its model set $\mathcal{M}^+$ ONLY from a method's own surviving/committed hypotheses (still identical $\exists\kappa\;\forall M$ shield code for every method!). Which is more scientifically rigorous and less gameable?
     - **(b) Full-Envelope Conservative Shield (Secondary Control / Efficiency & Override Endpoint)**: Keeps current `_ENVELOPE`, reporting both utility $U$ and an explicitly pre-registered secondary efficiency/comfort/intervention panel (override rate, infeasible-tick rate, headway/margin tiers) without sneaking overrides into primary $U$.
2. **Q2 — Multi-Shift Continual H2 Benchmark (`Hegel-AD-Symbolic` vs `Flat-Same-Library`)**:
   - To make H2 genuinely falsifiable (NOT rigged!), we propose a **stratified multi-shift continual Dev suite ($N \ge 32$ independent memory-reset streams)** containing:
     - Sequential distinct shifts with formal independent-validation commitments (populating `gate.history` so subsequent incompatible regimes actually exercise `evidence_incompatibility_branch` vs Flat's unstructured pool dilution);
     - **Retroactive evidence invalidation / delayed-corruption blocks** (e.g., an earlier support stream later flagged as sensor-corrupted or miscalibrated, testing Hegel's recursive dependency withdrawal & clean rollback vs Flat's non-revocable pool contamination);
     - Randomized dwell durations + no-shift & return-to-nominal blocks (preventing phase-order shortcuts).
   - Question: Under what exact multi-shift & revocation protocol does `Hegel-AD-Symbolic` vs `Flat-Same-Library` constitute an indisputable, non-strawman test of H2 (including what honest outcome we should accept if Flat matches Hegel on non-revocation streams and Hegel wins primarily on incompatible-history + revocation streams)?
3. **Q3 — Sensor-Bias Handling (`sensor_anomaly`)**:
   - Currently `sensor_anomaly` correctly declines physical-law revision, leaving Hegel/Flat stuck in conservative Path 3 (`0.7744` vs Base `0.8266`).
   - Should Stage 1B add a **validated measurement-layer bias-compensation node** (`kind="sensor_cal"` in the dependency graph, strictly separate from physical law revision, revocable if calibration fails!) OR keep `sensor_anomaly` strictly as safe conservative Path-3 refusal (and let the experiment honestly reflect that safety-first conservatism under uncalibrated sensor fault sacrifices speed)?
4. **Q4 — Shield Plant-Level Gap (`P1-F1`, 3.5 cm overshoot on `low_mu_circle` seed 22)**:
   - Should we tighten the reduced-order shield's lateral road-boundary margin (e.g., add a yaw/slip lateral clearance buffer verified on adversarial `low_mu_circle` stress seeds) while continuing to state honestly that formal invariance holds for the reduced-order envelope?
5. **Q5 — Stage 1B Scope & GO/NO-GO Order**:
   - Confirm whether Stage 1A (`d54800c4e`) is **GO to freeze** as our verified foundation, and confirm the Stage 1B build order:
     1. Multi-shift continual H2 benchmark + tightened shield margin + Q1/Q3 resolution;
     2. $P_0$-only 5-head neural trajectory planner + `EvoAD-Adapted` (with dedicated **same-scene Retry positive control** proving EvoAD works on retry!) + `Residual-NN-MPC` + 5 strengthened ablations (`A1..A5`);
     3. Fair 3-track `Hegel-AD-LLM` vs `Hegel-AD-Symbolic` (with `No-Data`, `Shuffled-Time`, and `Anonymous-Channel` leakage controls, gated by `check-pre-experiment`);
     4. Unified cross-backend `sumo_adapter` (`P1-F3`: shared action-mask/TLS contract) + SUMO Dev native-shift benchmark (before Stage 1C sealed confirmation & Stage 2 external SUMO validation).

**Verdict Requested**: Please provide an explicit **Stage 1A Verdict** (`pass` / `minor` / `needs_targeted_fix`), **Stage 1B GO/NO-GO**, prioritized `P0` / `P1` blockers (if any), and decisive answers to **Q1–Q5**.
