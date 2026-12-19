# Prospective Randomized Live-Hardware Preregistration Blueprint (Track B — Draft v2, Pilot-Ready)

**Working Title**: *When Is It Worth Interrupting a Physical Process to Diagnose a Fault?*  
**Protocol Identifier**: `HEGEL-TRACKB-PROSPECTIVE-MK2-V2`  
**Status**: Pre-Pilot Finalized Design Blueprint (Upgraded via Independent `6.3 Astra Pro` Pre-Pilot Review & Offline Power/Physics Verification; Strictly Decoupled from Frozen Paper 1 and Frozen TMLR Paper 2)  
**Date**: 2026-12-18  
**Target Platform**: ETH Zurich Causal Chamber Remote Lab — **Light Tunnel Mk2 (`standard`)** (Primary Apparatus) & **Wind Tunnel Mk2 (`full`)** (Conditional Cross-Physics Predictive Transfer) via official `causalchamber` Python API  
**Immutable Isolation Firewall**: **0 bytes diff** to frozen Paper 1 (`hegel_u4_arxiv/`, `hegel_unified_2d/`, `cognition/`) and frozen Paper 2 (`Hegel Machine/paper/hegel_dq_tmlr/`, Phase 1/2 code at `baeb0c993`, `PREREGISTRATION_PHASE2_EXTERNAL.md`).

---

## 1. Central Scientific Question & Headline General-Science Discovery

Our frozen retrospective study (*When Better Diagnostics Fail to Improve Decisions After Costs*, TMLR submission) demonstrated on public archives why better diagnostics frequently fail to improve cost-adjusted decisions and why unmonitored persistent caching beats bounded adaptive probing on stationary archives with `< 20` sessions.

**Track B asks and tests the complementary general physical law on live, closed-loop hardware:**
> **Central Hypothesis**: *The net economic return to interrupting a physical process to diagnose a fault is governed prospectively by the expected irreversible physical delivery loss accumulated before ordinary operation supplies decision-relevant feedback.*

Rather than relying solely on an average controller victory, Track B tests **two mutually reinforcing, falsifiable discoveries on real physical hardware**:
1. **Discovery 1 — Prospectively Predicted Physical Sign Reversal ($A(K)$ Crossover)**: Holding the physical workload fixed on Light Tunnel Mk2 and randomizing the **committed production batch size** $K \in \{K_{\rm short}, K_{\rm long}\}$ (e.g., $K \in \{1, 2, 4\}$ consecutive physical deliveries committed via real hardware batches before observations return — zero artificial post-hoc censoring!), we prospectively predict from Stage P0-Pilot calibration where net diagnostic value $A(K) = \E[J_{\rm defer} - J_{\rm probe}]$ reverses sign from negative ($A(K_{\rm short}) < 0$: passive dual control beats interruption) to positive ($A(K_{\rm long}) > 0$: interrupting to physically diagnose beats deferring).
2. **Discovery 2 — Closed-Loop Non-Stationary Phase Boundary vs. Dual Control, Caching, & Naive Triggers**: Across $N \ge 40$–$50$ genuinely independent randomized physical sessions (balanced Williams crossover design), we test whether a unified value-gated, scope-invalidated controller (`Hegel-Live`) simultaneously beats the **strongest no-extra-measurement Bayesian dual-control challenger** (`Joint-Bayes-NoExtra`, permitted legitimate informative operating actions), **persistent caching** (`Cache-Forever`, which wins or stays competitive under stationary negative control $\lambda = 0$), **pilot-optimized periodic probing** (`Periodic-Opt`), and a **strictly matched trigger-only ablation** (`Residual-Only`) — plus optional **cross-physics predictive transfer** of the frozen abstract decision rule to Wind Tunnel Mk2!

---

## 2. Upgraded Physical Mechanisms & Anti-Cheat Guarantees

### 2.1 Primary Apparatus: Light Tunnel Mk2 (`standard` configuration)

- **Imposed Physical Fault Classes** (explicitly labeled as imposed hardware perturbations, not claims of natural mount slippage):
  - **Fault A+ / A−** applies `pol_1_actual = pol_1_center_deg + p ± imposed_deg` to the controller's relative command $p$. The prior split $P(A+) = P(A-) = 0.25$ and $P(B) = 0.50$ eliminates the single-sided common-remedy shortcut $p = \theta - d/2$.
  - **Fault B (Imposed Downstream Detector Sensitivity Step $\alpha_{\rm hw}$)**: Blind Environment Orchestrator applies a real discrete `diode_vis_3` / `t_vis_3` hardware sensitivity decrement (holding `t_ir_3` and `diode_ir_3` permanently fixed; one downward step tested first in Pilot Block L1).
  - **Finite-Extinction Matching**: Using dark-corrected parallel/crossed transmissions $(T_p, T_c)$ with $k = T_c / T_p$, match the imposed angular offset directly to the measured hardware sensitivity step:
    $$d_{\rm match} = \arccos\!\sqrt{\frac{\alpha_{\rm hw} - k}{1 - k}} \qquad (k < \alpha_{\rm hw} < 1).$$
  - Freeze a **common feasible command domain** $|p|\le b=90^\circ-\max(d_{\rm match},d)-|c|$ for every controller and state. Here $c$ is the calibrated center and $d$ the quantized magnitude of $d_{\rm match}$. Require $b\ge35^\circ$. Both signs then stay strictly inside the motor limits of $\pm180^\circ$ without state-dependent clipping.
- **Calibrated Plane-3 Physical Transmission Reference (Evaluator-Only)**:
  - For the **preferred reference**, keep `t_ir_3` and `diode_ir_3` fixed and auxiliary emitters off. Fit a private monotone map from `ir_3` to nominal visible counts for each illumination. Validate on separate L2 measurements in both visible detector modes under the limits in §4.5.
  - **Conditional Fallback**: If `ir_3` fails cross-channel stability in Pilot Block L2, run an identical symmetric switching-and-flush audit sequence in EVERY state (including shams): public read $\to$ write nominal settings $\to$ validated wait $\to$ discard warm-up rows $\to$ reference read $\to$ restore operating settings $\to$ wait & flush (validated via randomized real-vs-sham contamination checks on the next 5 readings).
  - All claims report **calibrated plane-3 physical transmission** (never claiming absolute radiometric watts without radiometric calibration).
- **Cheapest Validated Physical Diagnostic Primitive**:
  - Benchmark BOTH a standardized two-sided crossed-angle macro ($\pm 45^\circ$ from fixed reference geometry, or full joint likelihood incorporating current $p$) AND a **one-sided physical diagnostic macro** ($+45^\circ$ alone, which separates ideal matched $45^\circ$ faults into $Y_{A+} \approx 1, Y_{A-} \approx 0, Y_B \approx 0.25$) in Pilot Block L3.
  - Give **every active arm** access to the cheapest validated diagnostic primitive so the study never artificially inflates the cost of physical diagnosis.
- **Anti-Leakage Whitelist & Strict Execution State Machine**:
  - **Permitted Public Optical Telemetry (identical for all arms)**: Own commanded inputs, task targets & schedule preview, released `vis_3` (plus `vis_1` and `current_ls` only after Pilot Block L2/L3 confirms zero cross-channel fault leakage).
  - **Strictly Private**: Actual `pol_1`, `angle_1*`, `pot_1_volts`, motor/supply currents, `vis_2`, `ir_3`, detector config parameters, timestamps/wall clocks, retries, and hidden fault state.
  - **Per-Request Frozen-State Machine**: Hidden state transitions occur on a prespecified per-request Markov kernel (frozen throughout any probe, restoration, and committed batch — including silent A$\leftrightarrow$B and sham non-transitions, never deterministic toggling). All controllers receive the true design prior/transition kernel (never forcing them to guess an experimenter-chosen hazard from pilot noise).
  - **Salted Cryptographic Blinding**: Before opening confirmatory sessions, publish the generator code, design prior, and a **salted SHA-256 commitment** to all hidden fault schedules, Williams allocations, and reserve sessions; reveal the master seed and salt ONLY after all raw confirmatory hardware outputs are sealed!

### 2.2 Secondary Cross-Physics Predictive Transfer: Wind Tunnel Mk2 (`full` configuration)

- **Physical Setup**: Start at `load_in = 0.50`, `load_out = 0.20`, `hatch = 0°` (verifying appreciable positive differential pressure after fan-off baseline), match signed pressure drops of `hatch` openings ($30^\circ, 45^\circ$) via interpolated `load_out` shifts, and keep `load_in` as the sole controller actuator while withholding `rpm_in`, `rpm_out`, fan currents, hatch encoder, microphone, and other pressure channels.
- **5-Condition Wind Advancement Gate (Upgraded from Single SNR)**: Wind Tunnel Mk2 unlocks confirmatory cross-physics transfer ONLY if Pilot Blocks W0–W2 verify ALL FIVE: (1) satisfactory initial observational overlap, (2) incremental discrimination beyond ordinary scored `load_in` adjustments, (3) distinct optimal physical remedies with material tracking loss separation, (4) acceptable complete probe-and-recovery time quantile, and (5) adequate budget/precision without undermining Light Tunnel Mk2 primary power.
- **High-Value Cross-Physics Test**: Freeze the abstract value-of-information decision rule after optical calibration; calibrate ONLY wind physical units, response curves, noise, and timing, and **prospectively predict which wind operating regimes favor interruption vs. deferral** before executing held-out paired trials!

---

## 3. Upgraded Five-Arm Core, Objective ($\gamma^*$), & Statistical Design

### 3.1 Unified Five-Arm Confirmatory Core (Exact 10-Session Williams Balance)

All five confirmatory arms share the **exact same belief-update engine, calibrated physical likelihood, feasible command set, task preview, and action optimizer**, isolating acquisition rules cleanly with **zero strawmen**:

| Arm | Acquisition & Update Rule | Scientific Role |
|---|---|---|
| **G · `Hegel-Live`** | Shared change/scope-invalidation trigger + prospective value gate: $\text{Probe}_t = \Ind\{\text{Eligible}_t\}\Ind\{Q_0(h_t) - Q_1(h_t) > 0\}$, where $Q_0(h_t)$ explicitly models **continued passive + dual-control learning and future probe options** | **Primary Controller (H1, H2)** |
| **P · `Joint-Bayes-NoExtra`** | **Zero extra measurements**; full online Bayesian belief update from ALL scored operating deliveries AND permitted legitimate **dual-control exploratory actions** (e.g., $\pm 2^\circ$ scored adjustments, with every delivery scored!) | **Strongest Challenger to Need for Active Probing (H1)** |
| **C · `Cache-Forever`** | Matched initial diagnostic probe, then persistent frozen fault identity (ordinary tracking feedback continues) | **Persistent Cache Benchmark (H1 & H3a Negative Control)** |
| **F · `Periodic-Opt`** | Fixed re-probing period & phase optimized offline on independent simulated pilot distribution; continues ordinary passive updating between probes | **Best Scheduled Probing Benchmark (H1)** |
| **R · `Residual-Only`** | **Identical** initialization, residual/eligibility trigger, belief update, action optimizer, and diagnostic primitive as `G`; probes whenever eligible (no value gate) | **Strictly Isolated Ablation for Value-Gating (H2)** |

*(Optional: keep `Always-Probe` and naive local `Never-Probe` as zero-credit Stage P0-Sim benchmarks, or add `Always-Probe` only if Pilot Block L4 verifies ample per-session time headroom; if `G` uses uncertainty alarms alongside residual alarms, `R` shares the exact same trigger set and is labeled `Trigger-Only`.)*

### 3.2 Operational Objective, Non-Double-Dipped $\gamma^*$, & Three Time Ledgers

- **Focal Conversion Rate $\gamma^* = q_0 / s_0$ (Zero Comparator Dependence)**:
  - Stipulate $q_0 = 1.0$ (the normalized loss of forfeiting one perfect unit-quality delivery, quality $1 - L$).
  - Measure $s_0$ strictly from repeated **fault-free routine operating sequences** in Pilot Block L4 (median productive duration per routine delivery, excluding evaluator audits, washouts, and extra probes).
  - Freeze $\gamma^* = q_0 / s_0$ in normalized loss units per second BEFORE evaluating any controller ranking!
- **Three Independent Time Ledgers**:
  1. **Diagnostic Time**: Hardware movement, settling, probe measurement, and return inside single interactive batches bracketed by verified timestamps.
  2. **Total Strategy-Dependent Operational Time ($S_{\rm op}$)**: All controller-dependent service + diagnostic durations (so a passive dual-control policy making heavy exploratory actuator sweeps pays its real hardware movement time!). Use $J_{\rm op} = (\sum_t L_t + \gamma^* S_{\rm op}) / T$ as the primary operational score alongside diagnostic-only $J_{\rm diag}$ and raw Pareto coordinates `(Mean Tracking Loss, Mean Operational/Probe Seconds)`.
  3. **Complete Remote Lab Billed Seconds**: Full wall-clock occupancy reconciled against Remote Lab wallet delta (including resets, audits, network overhead, and retries).
- Report fixed-policy repricing sensitivity across $\gamma \in \{0.25\gamma^*, 0.5\gamma^*, \gamma^*, 2\gamma^*, 4\gamma^*\}$ (explicitly labeled as fixed-policy repricing, distinct from retuned closed-loop trajectories).

### 3.3 Exact Statistical Testing Hierarchy, Randomization, & Missing Data

- **Within-Session Paired Williams Crossover (Conditional on Pilot Reset Challenge)**:
  - 5 arms $\implies$ exact **10-session Williams first-order balanced cycle** (controlling both period order and immediate predecessor carryover!).
  - Challenge candidate washouts (`1 s`, `3 s`, `6 s`) in Pilot Block L4 after hottest illumination, longest probe chain, and opposite mechanical directions; lock the shortest washout keeping next-delivery bias within tolerance (fallback: paired/between-session matched blocks if memory persists).
  - Distribute sessions across **multiple calendar days, time slots, and available chamber units** (recording hardware IDs and provider maintenance logs; reporting day-cluster sensitivity).
- **Locked Hierarchical Testing Sequence**:
  - **H1 (Intersection-Union Primary Conjunction on Non-Stationary Sessions)**:
    - Test $D_{sb} = J_{sb} - J_{sG}$ for $b \in \{P, C, F\}$ via 10,000-draw studentized whole-block bootstrap (cross-checked by design-respecting Monte Carlo randomization inference).
    - Intersection-union test: $p_{\rm IUT} = \max_{b \in \{P, C, F\}} p_b < 0.05$ and $\text{LCB}_{95}(\Gamma_{\rm H1}) = \min_{b \in \{P, C, F\}} \text{LCB}_{95}(\Delta_b) > 0$.
  - **H2 (Fixed Sequence Following H1 — Multi-Condition Mechanistic Proof)**:
    - Require ALL THREE: (1) $\text{LCB}_{95}(\overline{J}_R - \overline{J}_G) > 0$ overall; (2) $\text{LCB}_{95}(\overline{\tau}_R - \overline{\tau}_G) > 0$ (reduced diagnostic time) in the prospectively defined low-value ($K_{\rm short}$) stratum; and (3) upper one-sided 95% bound on $\overline{L}_G - \overline{L}_R$ below a predeclared noninferiority margin $\delta_{\rm NI}$ in the high-value ($K_{\rm long}$) stratum.
  - **H0-Crossover (Prospective Physical Sign-Reversal Estimand, Paired Forced Probe vs. Defer)**:
    - Using identical common ambiguous prehistories and common continuation algorithm across randomized $K_{\rm short}$ vs. $K_{\rm long}$ hardware batches, require BOTH $\text{UCB}_{95}(A(K_{\rm short})) < 0$ AND $\text{LCB}_{95}(A(K_{\rm long})) > 0$ (where $A(K) = \E[J_{\rm defer} - J_{\rm probe}]$).
  - **H3a (Stationary Negative Control, $N = 10$ sessions)**: Treated as an explicit falsification & noninferiority check (upper bound on $J_C - J_G$ below predeclared margin), never claiming equivalence from mere non-significance.
- **Missing Data & Failure Accounting**: Freeze a safe fallback action for saturation/timeout/inadmissible states; never silently delete policy-caused failures; distinguish verified Remote Lab infrastructure outages (replaced from pre-seeded reserve queue) from policy failures and publish a missing-outcome tipping-point sensitivity analysis.

---

## 4. Verified Power, Revised Budget Options, & Exact Stage P0 Execution Plan

### 4.1 Offline Power & Budget Reality (Verified via `TrackB_Design_Checks.py`)
- Under 5-arm Williams balance (`10`-session exact cycles), Gaussian sensitivity checks (`100,000` replicates, correlation $\rho = 0.5$):
  - **`N = 30` changing + `10` stationary (`40` sessions)**: `83.2%` joint H1+H2 power when all paired effects $d_z = 0.60$ (`63.6%` at $d_z = 0.50$).
  - **`N = 40` changing + `10` stationary (`50` sessions — PREFERRED)**: **`80.1%` joint H1+H2 power even at $d_z = 0.50$**, rising to **`93.8%` at $d_z = 0.60$**!
- **Revised Conditional Budget Plans** (accounting for real probe/audit/washout durations + mandatory **15% contingency reserve** at `~$0.016/credit` academic rate, pre-VAT):

| Plan Option | Scope | Paid Credits | Base USD | Budget incl. 15% Reserve |
|---|---|---:|---:|---:|
| **Option A (Preferred — Max Optical Power)** | **`50` Light (`40` changing + `10` stationary) $\times 240\text{ s}$** | `12,000` | `$192.00` | **`$225.88`** |
| **Option B (Lean Optical + Wind Crossover)** | `40` Light (`30`+`10`) $\times 240\text{ s}$ + `20` Wind paired crossover $\times 180\text{ s}$ | `13,200` | `$211.20` | **`$248.47`** |
| **Option C (Tight Budget — Optical Only)** | `40` Light (`30`+`10`) $\times 240\text{ s}$ | `9,600` | `$153.60` | **`$180.71`** |

*(Final selection among Options A/B/C is locked at Stage P1 by a prewritten precision-and-cost rule using Stage P0-Pilot measured durations and post-pilot Stage P0-Sim joint power $\ge 80\%$ — NEVER by peeking at policy rankings!)*

### 4.2 Exact Stage P0-Sim (`0` Credits, `$0`) & Stage P0-Pilot (`<= 1,000` Free Starter Credits, `$0`) Roadmap

1. **Stage P0-Sim (Local Offline Engineering — `0` Credits, Ready Immediately)**:
   - Install `causalchamber` locally in an isolated branch/directory (`track_b_prospective/`, 0 bytes diff to frozen Paper 1 & Paper 2).
   - Build the complete `BlindChamberProxy`, finite-extinction optical + noise/drift simulator, all 5 core arms (`G`, `P`, `C`, `F`, `R`) + forced-crossover comparator, Williams generator, salted commitment module, and 10,000-trial Monte Carlo power & type-I-error verifier (`type-I <= 0.055`, joint power LCB $\ge 0.80$).
2. **Stage P0-Pilot (Live Zurich Hardware Calibration — `1,000` Free Starter Credits, `$0`)**:
   - **L0 (`110 s`, amendment L0-v2.1)** covers dark offsets, red and white sweeps, Malus screens, clock validation and motor timing.
   - **L1 (`110 s`)**: Discrete `diode_vis_3` $\times$ `t_vis_3` sensitivity grid, Malus curve & finite extinction $k$, encoder backlash; freeze matched $(d_{\rm match}, \alpha_{\rm hw})$.
   - **L2 (`130 s`)**: Randomized ABBA/BAAB reference challenge qualifying fixed evaluator-only `ir_3` vs. symmetric `vis_3` switching fallback + contamination audit on next 5 rows.
   - **L3 (`120 s`)**: Fresh randomized realizations of `A+`, `A-`, `B`, sham: test initial ambiguity, passive $+35^\circ$ separation, dual-control $\pm 2^\circ$ micro-perturbation, one-sided vs. two-sided diagnostic macros, and remedy loss separation.
   - **L4 (`160 s`)**: `>= 3` complete fault-free 16-delivery routine traces locking $s_0 \implies \gamma^* = q_0 / s_0$; `1/3/6 s` washout challenge; compact end-to-end timed batch trial.
   - **W0–W2 (`290 s`: `100 + 100 + 90 s`)**: Wind `full` signed pressure matching (`load_in=0.50, load_out=0.20, hatch=0°` vs. `30°/45°`), intake-step dynamics (`0.50->0.80->0.50`), and held-out discrimination/remedy check (if W0 fails signed match, immediately redirect W1/W2 credits to optical reserve!).
   - **Reserve (`100 s`)**: Strictly for unresolved optical timing/reference/carryover checks.
3. **Stage P1 (Public Time-Stamped Lock)**: Freeze `pilot_calibration.json`, post-pilot P0-Sim power report, locked $\gamma^*$, analytical crossover prediction $K^*$, salted schedule commitment, and chosen Option A/B/C budget on OSF/Zenodo/GitHub before spending a single paid confirmatory credit!

### 4.3 Amendment L0-v2.1

Run 1 on `lt-aeon-dlpv` remains sealed. Its low-duty red response and first-frame deficit motivate this prospective change. Layout A links a new directory to the verified parent checkpoint and its custody manifest. Record the parent chamber, runner SHA-256, session IDs and reason for amendment. Run 1 reserved 90 credits and spent 34 after a 56-credit refund. The expected wallet is 966. The shared locked ledger limits gross reservations and net expenditure separately to 1,000 credits each, leaving 910 gross for the new generation. Block caps are upper bounds. The ledger permits one L0 reservation for revision `L0-v2.1` across all generations, including siblings. Failed final wallet reconciliation preserves the evidence and gross reservations, interrupts the run and blocks checkpoint promotion, resumption and use as a parent.

Use one 110-second interactive reservation including boot, with additive request, sampling, motion, wait and custody costs and six seconds for cleanup. The full mandatory sequence takes 15 submissions. Start with ten dark frames in the same batch as the RGB-off and fixed-setting writes. Clear unused RGB channels before raising any emitter. Check all six optical channels on every raw frame against 95% of 65,535. Reaching that limit in the opening dark stops acquisition before illumination. Reaching it in either dark disqualifies L0.

Ascend in two red batches (64, 96, 128) and (160, 192). For balanced white, group 64 and 96, then submit 128, 160 and 192 individually. Check each six-frame cell in order before authorizing the next batch. Record the first clipped level, exclude it and any later cells in that batch from the safe levels, and stop escalation for that spectrum. Preserve every raw row. For each spectrum with safe 160, repeat 160 on descent and by a separate sham submission. Use rows 1–5 of each six-frame cell and report first-frame deficit and row 1 versus the tail.

Freeze the operating levels at 128, 160 and 192. Require six-channel headroom, increasing settled visible and IR means, net visible signal at 128 of at least 80 counts with the raw mean above the dark maximum plus three dark SDs, visible CV ≤3% and both repeats within 3%. Report relative SEM separately. Fit an affine response at 96, 128, 160 and 192 only. Require positive visible slope, $R^2\ge0.995$ and maximum relative residual ≤5%. Report the IR fit and use the measured visible lookup.

After red, compare three pairs each at 0, 100 and 500 ms against median no-wait cadence (±35 ms). Screen each spectrum at its highest safe level over 0°, 45°, 90°, 0°, −45°, 0°. Fit the second harmonic to encoder angle 2 minus angle 1 and cross-check commanded angles. Run 2 used positive visible amplitude, crossed flux above dark and $0<\hat k_{VIS}<0.35$. Section 4.5 supersedes that gate prospectively. In one final mandatory batch, time three stationary trips of polarizer 1 (rows 0–8), three 45° round trips (rows 9–17) and acquire six closing dark frames (rows 18–23). Blue 192 is a single optional diagnostic batch. At probe admission, at least 12 seconds must remain after reserving the six seconds for cleanup. The estimated probe duration must independently fit within that available time.

Record acquisition completion separately from qualification. Prefer qualified white, then red. A valid clock, three qualified levels and a selected spectrum are required before L1–L4. Use that spectrum throughout, validate the private IR reference by level on independent measurements, and test longer washouts only if a shorter one fails. Downstream live work remains on hold pending review.

### 4.4 Amendment `L0-DC-v1`

Run 2 found duty-dependent noise. Test whether fractional noise falls at full scale and whether the visible detector gain ratio transfers across colors. The electrical mechanism remains open. Preserve Run 2’s failed qualification and inherit only its verified clock and polarizer 1 timing. The locked registry permits one interactive L0 reservation of 60 credits with zero retries. Prior gross and net are 200 and 117, the expected wallet is 883, and cumulative gross and net may reach at most 260 and 177. Check both submissions on opening and B again after A, keeping six seconds for cleanup. Retain A alone if only A fits.

Hold both polarizers at 0°, auxiliary emitters off and IR mode at (2,3). Lower outgoing RGB values first. A takes six nominal (1,3) dark frames, then eight each at G255, B224, B254, B255 and C255. B takes six reduced (0,3) frames each at dark, C255, B255 and G255, then repeats A in reverse at nominal gain. C255 sets both green and blue to 255. Keep all 116 rows. Check all six channels including dark and warm-up frames against 95% of 65,535. A hit in A cancels B. Report the first two rows separately and use each cell’s remaining four or six rows for statistics. Average nominal opening and closing dark means and use the reduced dark for reduced readings.

Report gain ratios for G255, B255 and C255, their spread against 0.05 and 0.02, and IR ratios against unity (3% diagnostic tolerance). For the three candidates together and B255 alone, take the maximum pooled within-cell CV across the six channels. At ≤1.5% with replicate agreement within 3%, propose one frame. Up to 3% require stronger L2 validation, up to 5% evaluate 4 or 6 frames, up to 8% evaluate 6 or 9, and above 8% reconsider the recipe. Project averaging under independence and estimate lag one within settled cells only. Screen qualification requires both valid submissions, headroom, all nominal replicate differences within 3% of their pair means and a reconciled wallet. All downstream blocks remain held regardless of the outcome.

**Traceable retry `L0-DC-v1.1`.** ETH Remote Lab refunded all 60 credits (0 net) after a server-side chamber reset `LabError` interrupted `L0-DC-v1` session `01c5785d-73ce-4dc9-86a9-2728def43f90`. The original reservation stays locked.
The retry authorized one separately locked interactive L0 session for the same two submissions and 116 frames, capped at 60 credits with zero automatic retries and `l0_ready = False`. Prior gross/net were 260/117, the expected wallet was 883, and the cumulative gross/net limits were 320/177.

### 4.5 Turn 4 optical calibration and refund accounting

Sealed L0 outcomes stand. Downstream live work remains on hold. Offline Run-2 replays test timing against the caps in §4.2. They cannot establish hardware qualification.

The **Malus screen** reports unconstrained harmonics and nonnegative Malus fits for VIS and IR against encoder and commanded angles. Also report dark-corrected crossed/aligned ratios and normalized VIS minus IR in percentage points at ±45° and 90°. In L0 and at each L1 illumination, require a rank-three VIS encoder design and a finite fit with positive peak, nonnegative trough, $0\le\hat k_{VIS}<0.10$ and RMS residual at most 25% of peak. The fitted peak minus trough must reach both 10 counts and half the measured net aligned VIS signal. Use the direct aligned mean in L0 and the nominal detector grid in L1. Report fitted contrast as undefined for a trough below $10^{-7}$ counts.

In **L0**, require the dark-corrected aligned VIS mean to reach 80 counts and exceed the dark maximum plus three dark SDs. Allow zero raw counts at extinction provided the dark-corrected crossed mean is at least $-\max(3\sigma_{\rm dark},5)$ counts.

For **L1–L4**, freeze `frames_per_observation` at $m\in\{1,4,6,9\}$ (default 1) for all arms and paths. Average $m$ consecutive frames per delivery or probe, charge all acquisition time and retain every raw frame in custody. Use the same centered geometry and observation unit for L3 diagnostics and L4 routine, washout and paired timing trials. Offline recipe IDs such as `G255`, `B255` and `C255` distinguish colors at equal duty. Lower outgoing channels before raising incoming ones. IR ordering across colors is unrestricted.

**L1** tests nominal (1,3), reduced diode (0,3) and reduced exposure (1,2) by default. The eight-mode grid is optional. Fit both angular models on bidirectional sweeps and report encoder offsets, both phases and their difference. With `x = angle_2_digital - angle_1_digital` and polarizer 2 at zero, round $c=-\theta_{0,\rm VIS}$ to the 0.1125° grid. Report each gain ratio $\alpha_\ell$ and the spread against 0.02 and 0.05. Require spread below 0.05 and use the median ratio to select one common quantized $d$. From both approaches, remeasure nominal transmission at $c$ and $c\pm d$ and reduced gain at $c$. Report $f_\ell(\pm d)-\alpha_\ell$, their maximum absolute value and $f_\ell(+d)-f_\ell(-d)$ for every recipe.

Before L1 can release the detector mode, require both mean signed residuals at each level to have magnitude at most 0.10. On each mechanical approach, both transmission ratios must be below 0.95 and within 0.10 of $\alpha_{\rm hw}$. Average the two dark-corrected nominal readings at $c$ for each level to obtain its centered baseline.

**L2** reports mean bias and maximum error separately by sign at ±35°, ±45° and $\pm d$ for A and B. Use the centered L1 baselines for the symmetric visible fallback audit and the high level’s centered baseline for the normalization scale $S$. Count plane-3 floor readings at intentional extinction ($|a|\ge85^\circ$ from center) and bound normalized error by $\max(|\text{floor}-\text{prediction}|,|\text{observation}-\text{prediction}|)/S$. Estimate each of the six optical floors from the settled dark training rows. Reject fixed IR for any illuminated channel at or below its floor at $|a|<85^\circ$, any channel reaching 62,258.25 counts or any reading outside calibrated IR support. Require bias and switch transients below $\epsilon_L/4=0.01$ and prediction error including the floor bound below $\epsilon_L=0.04$. The symmetric visible fallback requires its own successful audit.

Every live generation uses a shared registry, including launches without a parent. The default is `pilot_global_budget.json` beside the output directory. When the workflow registry exists, the CLI requires an explicit `--global-budget-file` for output outside its directory.

Count **provider reset refunds** only from digest-verified generations with sealed `interrupted` status, `LabError`, reconciled zero wallet delta and zero raw frames. The two resets account for 120 credits, giving 200 effective gross from 320 gross and 117 net spent. Effective gross is informational. Enforce the 1,000-credit ceiling independently on gross reservations and net spend. Both DC revisions remain locked at their original gross limits of 260 and 320.
