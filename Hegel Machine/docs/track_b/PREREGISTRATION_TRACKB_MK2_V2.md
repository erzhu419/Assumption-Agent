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

Track B separates the physical prediction from the controller comparisons.

1. **Primary prediction.** Holding the physical workload fixed on Light Tunnel Mk2, vary the number $K$ of consecutive deliveries committed before feedback returns. Use calibration to predict where the value of a forced diagnostic, $A(K)=\mathbb E[J_{\rm defer}-J_{\rm probe}]$, changes sign. C3 tests $K=1,4,12$ with real hardware batches. Deferral should win at 1 and probing at the high horizon.
2. **Secondary controller comparisons.** In changing sessions with a balanced Williams design, compare `Hegel-Live` with passive dual control, persistent caching, periodic probing and a matched trigger-only ablation. Evaluate stationary protection and excess probing separately under concealed stationarity. Cross-physics transfer to Wind Tunnel Mk2 is conditional on §2.2.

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
  - For the **preferred C3 reference**, keep `t_ir_3` and `diode_ir_3` fixed and auxiliary emitters off. Fit a private monotone map from `ir_3` to nominal visible counts for each illumination and encoder branch. Validate on separate L2 measurements in both visible detector modes under §§4.5–4.6.
  - **Conditional fallback.** Use symmetric VIS only after the paired-cycle challenge in §4.6 passes. Apply the same sequence in every state, including shams. Take a public reading, write nominal settings, wait, flush, read the reference, restore operating settings, wait and flush again.
  - All claims report **calibrated plane-3 physical transmission** (never claiming absolute radiometric watts without radiometric calibration).
- **Cheapest Validated Physical Diagnostic Primitive**:
  - Benchmark two-sided and one-sided diagnostic macros in L3 at $\pm35^\circ$ and $+35^\circ$ for C3. Retain $45^\circ$ for legacy replay.
  - Give **every active arm** access to the cheapest validated diagnostic primitive so the study never artificially inflates the cost of physical diagnosis.
- **Anti-Leakage Whitelist & Strict Execution State Machine**:
  - **Permitted Public Optical Telemetry (identical for all arms)**: Own commanded inputs, task targets & schedule preview, released `vis_3` (plus `vis_1` and `current_ls` only after Pilot Block L2/L3 confirms zero cross-channel fault leakage).
  - **Strictly Private**: Actual `pol_1`, `angle_1*`, `pot_1_volts`, motor/supply currents, `vis_2`, `ir_3`, detector config parameters, timestamps/wall clocks, retries, and hidden fault state.
  - **Per-request state.** Hidden states follow a prespecified Markov kernel between requests and stay fixed throughout each probe, restoration and committed batch. Allow silent A$\leftrightarrow$B changes and sham non-transitions. Controllers always receive the usual deployment prior and transition kernel. Conceal the stationary control sessions described in §3.3.
  - **Salted Cryptographic Blinding**: Before opening confirmatory sessions, publish the generator code, design prior, and a **salted SHA-256 commitment** to all hidden fault schedules, Williams allocations, and reserve sessions; reveal the master seed and salt ONLY after all raw confirmatory hardware outputs are sealed!

### 2.2 Secondary Cross-Physics Predictive Transfer: Wind Tunnel Mk2 (`full` configuration)

- **Physical Setup**: Start at `load_in = 0.50`, `load_out = 0.20`, `hatch = 0°` (verifying appreciable positive differential pressure after fan-off baseline), match signed pressure drops of `hatch` openings ($30^\circ, 45^\circ$) via interpolated `load_out` shifts, and keep `load_in` as the sole controller actuator while withholding `rpm_in`, `rpm_out`, fan currents, hatch encoder, microphone, and other pressure channels.
- **5-Condition Wind Advancement Gate (Upgraded from Single SNR)**: Wind Tunnel Mk2 unlocks confirmatory cross-physics transfer ONLY if Pilot Blocks W0–W2 verify ALL FIVE: (1) satisfactory initial observational overlap, (2) incremental discrimination beyond ordinary scored `load_in` adjustments, (3) distinct optimal physical remedies with material tracking loss separation, (4) acceptable complete probe-and-recovery time quantile, and (5) adequate budget/precision without undermining Light Tunnel Mk2 primary power.
- **High-Value Cross-Physics Test**: Freeze the abstract value-of-information decision rule after optical calibration; calibrate ONLY wind physical units, response curves, noise, and timing, and **prospectively predict which wind operating regimes favor interruption vs. deferral** before executing held-out paired trials!

---

## 3. Upgraded Five-Arm Core, Objective ($\gamma^*$), & Statistical Design

### 3.1 Five-Arm Controller Comparisons (Exact 10-Session Williams Balance)

The five arms share a calibrated physical likelihood, feasible command set, task preview and action optimizer. Their acquisition and updating rules differ as follows.

| Arm | Acquisition & Update Rule | Scientific Role |
|---|---|---|
| **G · `Hegel-Live`** | Shared change trigger and prospective value gate, $\text{Probe}_t = \Ind\{\text{Eligible}_t\}\Ind\{Q_0(h_t) - Q_1(h_t) > 0\}$, where $Q_0(h_t)$ includes continued passive and dual-control learning and future probe options | Focal controller in secondary comparisons |
| **P · `Joint-Bayes-NoExtra`** | **Zero extra measurements**; full online Bayesian belief update from ALL scored operating deliveries AND permitted legitimate **dual-control exploratory actions** (e.g., $\pm 2^\circ$ scored adjustments, with every delivery scored!) | **Strongest Challenger to Need for Active Probing (H1)** |
| **C · `Cache-Forever`** | Initial diagnostic probe, then persistent frozen fault identity with ordinary tracking feedback | Cache benchmark in H1, H3a and H3b |
| **F · `Periodic-Opt`** | Fixed re-probing period & phase optimized offline on independent simulated pilot distribution; continues ordinary passive updating between probes | **Best Scheduled Probing Benchmark (H1)** |
| **R · `Residual-Only`** | Shares G’s eligibility trigger, belief update, action optimizer and diagnostic primitive. Probes whenever eligible without the value gate | Trigger-only comparator for G vs R and long-batch safety |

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
- **Sole primary confirmatory endpoint — Forced Crossover.** Let $J=J_{\rm op}$ and $A(K)=\mathbb E[J_{\rm defer}-J_{\rm probe}]$. Require both one-sided 95% bounds to pass the intersection–union test, $U_{95}\{A(1)\}<0$ **and** $L_{95}\{A(K_{\rm high})\}>0$. Freeze $K_{\rm high}$ before confirmation (12 for C3). Treat the intermediate horizon and the magnitude of the interaction as secondary.
  - Randomize the six paths within each paired block. Hold the fault, assigned prefix conditions, information available by design and continuation algorithm fixed. Each physical execution has fresh measurement and timing noise. Retain the resulting differences in observed prefixes.
  - Bootstrap whole paired blocks. For fault-stratified trials resample within A+, A− and B with fixed weights 0.25, 0.25 and 0.50. Use studentized limits with the safeguard widths frozen on separate planning data. Validate both sign boundaries independently of fitting.
- **Key secondary endpoints in changing sessions.** For **G vs P** require $L_{95}(J_P-J_G)>0$. For **G vs R** require both $L_{95}(J_R-J_G)>0$ overall and $L_{95}(\tau_R-\tau_G)>0$ for short-batch diagnostic time. Here and below, bounds on controller contrasts refer to population means of paired session differences.
- **Secondary H1 conjunction.** In the five-arm design, require $L_{95}(J_b-J_G)>0$ for every $b\in\{P,C,F\}$. Use a 10,000-draw studentized whole-block bootstrap for controller comparisons and cross-check with design-respecting randomization inference.
- **Long-batch safety.** In each changing session $i$, compute the difference in mean long-batch tracking loss $D_i=L^{\rm long}_{G,i}-L^{\rm long}_{R,i}\in[-1,1]$ (both $K=10$ batches for C3). Report frequency and mean separately.
  - **Exact binomial tail risk.** Count sessions with $D_i>0.10$. Test $H_0\colon p_{0.10}=\Pr(D_i>0.10)\ge0.10$ against $p_{0.10}<0.10$ at one-sided 5%. Report the lower-tail exact binomial p-value at 0.10 and the one-sided 95% Clopper–Pearson upper limit. Before lock, justify both thresholds and verify independent, equal-risk session indicators under the allocation design. If these assumptions fail, calibrate inference for that design before claiming protection.
  - **Secondary mean noninferiority (NI).** Retain the Maurer–Pontil empirical Bernstein bound and require $U_{95}(\mathbb E[D_i])<0.03$. Passing the frequency test alone establishes no mean NI claim.
- **Mechanistic negative controls.** Use ten physically stationary sessions. Conceal stationarity from all controllers by supplying the ordinary deployment transition prior and observation model.
  - **H3a, deployment protection.** G applies its value gate at the initial step. Require $U_{95}(J_G-J_C)<0.02$.
  - **H3b, matched initialization.** Give G, C and `G_no_renewal` the same initial probe and information. The ablation keeps G’s passive Bayesian updating and dual control while disabling all later probes. Compare post-initial probe counts and diagnostic seconds alongside tracking loss and $J_{\rm op}$.
- **Missing Data & Failure Accounting**: Freeze a safe fallback action for saturation/timeout/inadmissible states; never silently delete policy-caused failures; distinguish verified Remote Lab infrastructure outages (replaced from pre-seeded reserve queue) from policy failures and publish a missing-outcome tipping-point sensitivity analysis.

---

## 4. Verified Power, Revised Budget Options, & Exact Stage P0 Execution Plan

### 4.1 Power and budget planning

The following Gaussian H1+H2 calculations and cost options document the earlier controller study. They omit the forced blocks and cannot qualify the primary endpoint.
- Under 5-arm Williams balance (`10`-session exact cycles), Gaussian sensitivity checks (`100,000` replicates, correlation $\rho = 0.5$):
  - **`N = 30` changing + `10` stationary (`40` sessions)**: `83.2%` joint H1+H2 power when all paired effects $d_z = 0.60$ (`63.6%` at $d_z = 0.50$).
  - **`N = 40` changing + `10` stationary (`50` sessions — PREFERRED)**: **`80.1%` joint H1+H2 power even at $d_z = 0.50$**, rising to **`93.8%` at $d_z = 0.60$**!
- **Revised Conditional Budget Plans** (accounting for real probe/audit/washout durations + mandatory **15% contingency reserve** at `~$0.016/credit` academic rate, pre-VAT):

| Plan Option | Scope | Paid Credits | Base USD | Budget incl. 15% Reserve |
|---|---|---:|---:|---:|
| **Option A (Preferred — Max Optical Power)** | **`50` Light (`40` changing + `10` stationary) $\times 240\text{ s}$** | `12,000` | `$192.00` | **`$225.88`** |
| **Option B (Lean Optical + Wind Crossover)** | `40` Light (`30`+`10`) $\times 240\text{ s}$ + `20` Wind paired crossover $\times 180\text{ s}$ | `13,200` | `$211.20` | **`$248.47`** |
| **Option C (Tight Budget — Optical Only)** | `40` Light (`30`+`10`) $\times 240\text{ s}$ | `9,600` | `$153.60` | **`$180.71`** |

For Stage P1, require a safeguarded one-sided 95% lower confidence bound of at least 80% on joint forced-crossover power and a Type I error rate at most 5.5% at each sign boundary. Validate under independent execution for nominal conditions, doubled noise and drift, slow-tail timing and 5% exogenous failure. Use pilot timings to compare joint p95 cost across qualifying designs, including forced blocks, changing and stationary sessions, evaluator time and the reserve. If no design meets all gates, keep Stage P1 on hold.

### 4.2 Exact Stage P0-Sim (`0` Credits, `$0`) & Stage P0-Pilot (`<= 1,000` Free Starter Credits, `$0`) Roadmap

1. **Stage P0-Sim (Local Offline Engineering — `0` Credits, Ready Immediately)**:
   - Install `causalchamber` locally in an isolated branch/directory (`track_b_prospective/`, 0 bytes diff to frozen Paper 1 & Paper 2).
   - Build the complete `BlindChamberProxy`, finite-extinction optical + noise/drift simulator, all 5 core arms (`G`, `P`, `C`, `F`, `R`) + forced-crossover comparator, Williams generator, salted commitment module, and 10,000-trial Monte Carlo power & type-I-error verifier (`type-I <= 0.055`, joint power LCB $\ge 0.80$).
2. **Stage P0-Pilot (Live Zurich Hardware Calibration — `1,000` Free Starter Credits, `$0`)**:
   - **L0 (`110 s`, amendment L0-v2.1)** covers dark offsets, red and white sweeps, Malus screens, clock validation and motor timing.
   - **L1 (`110 s`)**: Discrete `diode_vis_3` $\times$ `t_vis_3` sensitivity grid, Malus curve & finite extinction $k$, encoder backlash; freeze matched $(d_{\rm match}, \alpha_{\rm hw})$.
   - **L2 (`130 s`)** qualifies the private branch-aware `ir_3` reference or tests the standalone symmetric `vis_3` fallback under §4.6. Retain fixed IR for legacy replay.
   - **L3 (`120 s`)**: Fresh randomized realizations of `A+`, `A-`, `B`, sham: test initial ambiguity, passive $+35^\circ$ separation, dual-control $\pm 2^\circ$ micro-perturbation, one-sided vs. two-sided diagnostic macros, and remedy loss separation.
   - **L4 (`160 s`)**: `>= 3` complete fault-free 16-delivery routine traces locking $s_0 \implies \gamma^* = q_0 / s_0$; `1/3/6 s` washout challenge; compact end-to-end timed batch trial.
   - **W0–W2 (`290 s`: `100 + 100 + 90 s`)**: Wind `full` signed pressure matching (`load_in=0.50, load_out=0.20, hatch=0°` vs. `30°/45°`), intake-step dynamics (`0.50->0.80->0.50`), and held-out discrimination/remedy check (if W0 fails signed match, immediately redirect W1/W2 credits to optical reserve!).
   - **Reserve (`100 s`)**: Strictly for unresolved optical timing/reference/carryover checks.
3. **Stage P1 (Public Time-Stamped Lock)**. Freeze `pilot_calibration.json`, the post-pilot P0-Sim power report, $\gamma^*$, the crossover prediction $K^*$, the selected design and full budget, and the salted schedule commitment before spending any paid confirmatory credits. Publish the lock on OSF, Zenodo or GitHub.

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

**L2 IR validation** reports mean bias and maximum error separately by sign at ±35°, ±45° and $\pm d$ for A and B. Both reference schedules use the high level’s centered L1 signal for the normalization scale $S$. Count plane-3 floor readings at intentional extinction ($|a|\ge85^\circ$ from center) and bound normalized error by $\max(|\text{floor}-\text{prediction}|,|\text{observation}-\text{prediction}|)/S$. Estimate each of the six optical floors from the settled dark rows. Reject IR for any illuminated channel at or below its floor at $|a|<85^\circ$, any channel reaching 62,258.25 counts or any reading outside calibrated IR support. Require bias and switch transients below $\epsilon_L/4=0.01$ and prediction error including the floor bound below $\epsilon_L=0.04$. The symmetric visible fallback requires its own successful audit.

Every live generation uses the authoritative campaign history, including launches without a parent. The default registry is `pilot_global_budget.json` beside the output directory. An explicit `--global-budget-file` must preserve every digest-bound campaign generation and the original registry binding of any registered parent.

### 4.6 Turn 5 release conditions and C3 calibration

**L0-DC-v1.2** permits one interactive 60-credit L0 reservation on `lt-aeon-dlpv` after confirmed ETH recovery. Require the sealed Run-2 parent, a fresh wallet check at 883, live authorization and an affirmative `--provider-recovery-note` in both the event log and calibration. A ready poll alone is insufficient. Keep the identical 116 frames in two submissions, six seconds for cleanup, zero automatic retries and `l0_ready = False`. Cumulative limits are **380 gross and 177 net**. The 260 and 320 generations stay locked. Reservation locks v1.2 across siblings even if opening fails.

**Refund accounting.** Verify sealed interrupted opening, `LabError`, no dispatch or raw frames, reconciled zero wallet delta and a fresh full debit and matching reset refund for one unique provider session. Count each pair once. Only the two pinned historical seals may use their verified session IDs and transaction counts (5→7 and 7→9). Pre-charge failures, client errors, early releases and partial acquisitions do not qualify. The two refunds give 320 gross, 120 refunded, 200 effective gross and 117 net. Effective gross is informational. Raw reservations retain the 1,000-credit global ceiling regardless of refunds.

**Operating contract.** Promote G255/B255/C255 to a `DC-RGB-v1` candidate only after a qualified screen with headroom, replicate agreement within 3% and worst pooled CV ≤1.5%. Live named recipes and downstream release remain on hold. The DC screen excludes two settling rows per cell. Freeze the operational wait and discarded rows per group of writes (both default to zero) and average the next $m$ frames. This defines the first operational observation for both 35° and 45° signed verification. Retain and charge every row, including shams. Before discarding any illuminated rows, check six-channel headroom, the operational floors away from extinction and IR support wherever calibrated IR is used. Include all L3 and L4 acquisitions.

**C3.** In L1 compare each signed slip with the dark-corrected B ratio from the same recipe and approach. Report uncertainty and asymmetry. Keep the 0.10 stop and flag passive ambiguity as clean only when every residual is ≤0.02 in magnitude and below 0.50 operational SD.

**L2 branch-aware IR.** The private evaluator chooses the positive curve exactly when `angle_2_digital - angle_1_digital - theta_0_ir_deg >= 0`. Fit separate monotone IR-to-VIS knots per recipe and branch. Reject unsupported readings. Neither commands, latent labels nor arm IDs select a branch. Controllers receive no IR, encoder or branch timing signal. Validate on fresh A/B readings from both approaches at 0°, ±35°, ±45°, ±d and ±90°.

For each recipe, signed angle and detector mode, take the first operational observation on each approach. Require the absolute mean error across approaches below 1% and every absolute first-observation error below 4% of $S$. Require the absolute mean first-to-tail difference across approaches below 1% in **each** cell. Report later IR readings separately as settling diagnostics. Use the last $\max(2,m)$ of $\max(4,2m)$ retained frames for the transient comparison, disjoint from the first $m$. Apply the floor and headroom checks in §4.5.

**L2 symmetric VIS fallback.** For every recipe at each of 0°, −35° and +35°, randomize real-switch and sham-switch cycles against their corresponding no-switch controls. For each pair, subtract the control’s five-row resumed mean from the switched five-row resumed mean and divide by $S$. Require the absolute paired mean difference **for every recipe, position and switch type** below 1%. Report the individual rows to show random variation.

Compare each nominal reference read with its contemporaneous nominal no-switch control at the same recipe and position, including alignment. Normalize by $S$ and require every absolute reference error below 4%. Separately for real and sham switches, require the pooled 95% bound $|\bar x|+t_{0.975,n-1}s/\sqrt n$ below 1% for both paired differences and reference errors, where $n$ counts pairs. Retain the raw clipping checks.

Admit the full signed challenge only if it fits within the 130-second L2 cap including startup and six seconds for cleanup. When IR already qualifies and time is insufficient, record the skipped challenge and leave VIS unqualified. Select `--reference-mode vis_fallback` before L2 to run only the dark baseline and the full signed challenge within the same cap. The six paired cycles retained for historical fixed-IR replay cannot qualify C3.

L3 times +35° and ±35° through restoration. L4 uses ±35° probe histories and matched deliveries at K = 1, 10 and 12 (or 1 and 12), including actual feedback submissions, reference acquisition and restoration. Keep the legacy 45° and K = 1, 4 defaults for historical replay. Price the complete schedule offline including boot, request latency and teardown. Require six seconds of cleanup headroom before dispatch.

### 4.7 Turn 17 prospective amendment — P0 closure and B255-only 30.0375° designs A and B

**Offline engineering only. P0 optical acquisition is closed. P1 remains on hold.** This amendment defines two prospective experiments under `P1-B255-30p0375-v1`. Neither has a preregistration lock, spending authority or release for hardware access. Historical 35° and 45° replays and their original qualification rules remain unchanged.

**Evidence and release conditions (§4.6).** The append-only `p0_optical_closure_v1.json` indexes ten generations and three offline certificates. C3-v1 L1 was partial with all 248 raw frames, subsequently certified offline. L2 failed, its qualified reference remains null, and the C3-v3 entry check failed. C3-v4 qualified L3 for B255 alone. C3-v5 remains interrupted, partial and engineering-only. The fourth request returned no validated histories. Its `UserError` remains unattributed without provider logs. Splitting or removing waits changes the experiment and cannot establish a washout. The one-second washout, evaluator overhead and paired feedback timing remain unknown. Reset is pending review, L4A is incomplete and the production loader must reject the child.

Use the three valid 17-row routine traces only for planning. Keep the common mixed-recipe price $\gamma^*=1/s_0=1.4048947448370854$ with $s_0=0.7117970963126936$ s. Charge a service intercept of 0.1568189740506568 s plus actual angular travel at 0.009853960278754433 s/°. Keep diagnostics, operational time and reconciled billing separate under §3.2. The one-sided macro through restoration takes 0.8439178155022091 s at the L3 median. The two-sided sensitivity takes 1.563023772501765 s. Physical and observed-remedy benefits per delivery are 0.2729307021394084 and 0.2764989310480681. The one-sided physical crossing is 4.344017344988377 deliveries. Charging the additional remedy move against continued alignment shifts that benchmark to 5.291263417571583. Neither benchmark establishes adaptive policy performance.

**Optical contract (§2.1).** Use B255, nominal VIS (1,3), reduced VIS (0,3), fixed IR (2,3), one frame per observation, zero discards and zero extra settling wait. Charge path conditioning separately. Quantize the requested 30° once to 267 × 0.1125° = 30.0375°. Fix $c=-1.9125°$, $\alpha_{\rm hw}=0.4006779661016949$ and $k=1.4392198856970999\times10^{-21}$. Retain the continuous fit 50.7288395017782° separately. Use imposed $d_{\rm match}=d=50.7375°$ and public $d_{\max}=90°-b=52.65°$. Validate $|p|\le b=37.35°$ before rounding and again before hidden slip. Apply $c+p\pm d$ for A± and $c+p$ for B. Restore the starting command after each diagnostic. Check both approaches and signs, including the 80.775° adverse probe and 88.0875° wrong-sign remedy.

Release only commanded inputs, targets, permitted preview and released `vis_3`. Keep evaluation private. Retain unsupported or saturated observations and floor hits (VIS ≤2 or IR ≤5 counts) with loss interval $[0,1]$. The exploratory simulation imputes ideal transmission and zero extra evaluator time, charging full loss for scored VIS floor hits. Label these assumptions and all synthetic sensor, conditioning and timing scenarios. Before release, require held-out B255 reference validation in both modes and independent challenge and sham histories with simultaneous equivalence bounds on first-delivery and endpoint contamination.

**Two distinct estimands (§3.3).** Hold the fault fixed within each matched unit with A+, A− and B weights 0.25, 0.25 and 0.50. Each path starts with its own scored aligned prefix and fresh execution noise.

- **Design A** (`adaptive_A_K`) retains the default question $A(K)=E[J_{\rm defer}-J_{\rm probe}]$ with $J=(\sum L+\gamma^*S_{\rm op})/16$. Replace the six-path schedule prospectively with four randomized fresh sessions per block, crossing $K=1,12$ with DeferNow and ProbeNow. Use 24 blocks (6, 6, 12) and balance periods and predecessors. After the forced assignment and committed batch, release feedback for $15-K$ singleton decisions under the same continuation rule, including later probes. Budget at least 16 and 17 requests at 1, and 5 and 6 at 12, in DeferNow and ProbeNow order. Preserve the adaptive task menu.
- **Design B** (`locked_D_lock_K`) compares continued alignment with one diagnostic followed by a single remedy chosen by the nearest predicted response. Hold each command for 12 deliveries without further updates. Define $D_{\rm lock}(K)$ as the expected paired difference in cumulative loss plus charged operational time through delivery $K$, aligned minus probe, including prefix and intervention, divided by 16 for display. Randomize path order. Read both endpoints at 1 and 12 on the same paths. Keep 4, 5 and 6 descriptive. These prefixes cannot supply adaptive counterfactuals.

For B, balance 48 pairs (12, 12, 24). Here $m$ counts pairs per booking. Use a fresh booking per pair at $m=1$, one signed A and one B with balanced signs at $m=2$ (default), a randomized A+, A−, B, B quartet at $m=4$, and two quartets at $m=8$ for stress only. Keep five requests per pair. A four-request comparator may combine the assigned probe and prefix only when no intervening safety or eligibility decision is required. Preserve the release boundary before the locked deliveries.

**Inference and funding (§4.1).** Resample both endpoints jointly by whole matched adaptive block or whole locked booking, preserving fault weights and balance. Resample whole balanced days for day dependence. Fit safeguards independently. Require the bootstrap-t upper 95% limit at 1 below zero and the lower 95% limit at 12 above zero. Test both zero boundaries, the joint corner and marginal size. Include noise, drift, slow tails, period trends, signed decaying carryover, direction errors, latency bursts, slot loss, partial sessions and day effects. Retain partial observations. Count incomplete trials as unsuccessful for power and allow no automatic retry. A fast conditional screen cannot establish the ≥0.80 joint power lower bound and ≤0.055 size gates for release. Require independent validation, including regenerated nulls, before selection. Reject evidence mismatching the calibration or the fingerprint of optics, estimand, release boundary, priors, likelihood, eligibility, controller, calendar, reset, request count, abort rules, costs or safeguards.

For B, price $n=48/m$ bookings at $C=\lceil38+m(8+2w+d_{\rm pair}+qh)\rceil$ each, with incremental wait $w$ per path, physical and evaluator seconds $d_{\rm pair}$, $q$ requests and nonoverlapping overhead $h$ per request. Keep the 4.48349292103012 s planning floor. Use the 95th percentile $f$ of failures before $n$ successes at booking success probability 0.95 or $0.95^m$ for whole-slot loss after any pair failure. Fund $\lceil((n+f)C+\text{bridge})/0.85\rceil$. The 400 and 520 credit bridges are alternatives. These sensitivities exclude the five-arm and Wind studies and cannot validate a booking cap or joint campaign cost.

P0 used all 1,000 gross credits. Net spending was 516, with 120 reset refunds giving 880 effective gross for audit only. The reported wallet of 484 grants no authority. The separate P1 ledger remains inactive with zero reservations and no P0 transfer. The inactive 400-credit bridge allocates B1 90 for conditioning and predecessor checks, B2 and B3 110 each for reversed B255 reference checks on separate days, and B4 90 for a timed locked pair and feedback boundary. It requires 471 credits including reserve. Any future authorization must separately verify exact plans, margin below the 60 s request watchdog and six seconds for cleanup. Stop on failure and leave missing measurements unresolved.
