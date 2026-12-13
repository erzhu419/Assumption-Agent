# Round 6 — Locked Stage 1C & Stage 2 One-Shot Execution Results and Final Dual-Readback Exit Package

- **Branch**: `feat/hegel-autopilot-v2` (`https://github.com/erzhu419/Assumption-Agent/tree/feat/hegel-autopilot-v2`)
- **Execution Pin (Clean Tree at Both Launches)**: `30d5d1a0646d04eb4c89dd385a05aed45a6ef9b3` (executable code pin `eb5ff444f2f4f644fb4098b4da9eab0897eb3eb6`; this readback report is the sole commit added on top — zero source, test, or preregistration changes)
- **Frozen Stage 1A Reference Pin**: `4c6af5b0854ab0731ce40c7ae0d01f4507a6b75e` (`36b6226c6`)
- **Reviewer 1 Independent Final Readback (`02_codex_r6_final_readback.md`, Codex `gpt-6.3-astra @ ultra`, `--sandbox read-only`)**:
  - **`Verdict — pass | Verified HEAD 30d5d1a0646d04eb4c89dd385a05aed45a6ef9b3 | P0 = 0 | P1 = 0`**
  - **Maximum independent numerical discrepancy across all reconstructed counts, thresholds, CIs, and Clopper-Pearson bounds**: **`6.939 × 10⁻¹⁷`** (`< 1e-13`; `0` flag mismatches)
  - **Independent Test Suites (Real `SUMO 1.27.1`)**: Frozen reference **`293/293 PASS`** + Amended HEAD **`438/438 PASS`**
  - **`Reviewer 1 code_stage_complete sign-off: YES`** (pending Reviewer 2 matching readback sign-off)

---

## 1. Custody, Launch & Frozen Ledger SHA-256 Receipts

Both authorized one-shot commands executed cleanly once (`exit_code = 0`, zero retries, zero seed extensions, zero retuning, zero code modifications). All raw artifacts are bundled losslessly inside `round6_frozen_ledgers.zip` (`10,561,865 bytes`, `SHA-256: 391522cc65652a7bf95342491f163a1972df19fc16a4d19fdada2933db93b398`):

| Artifact | Size (bytes) | Frozen SHA-256 |
|---|---:|---|
| `stage1c_h1_confirm.json` | `24,928,840` | `150d9f865238f0ee587cdb03f60e386d6e21b59a592b75494b5a4ab4747b5fd7` |
| `stage2_sumo_external.json` | `26,604,205` | `d51ea99cf1fe24db4e99910222943e9c48823aec4aa0b96730f87342379e757b` |
| `launch_receipt_stage1c.json` | `1,238` | `2359761ed401cb36976828e7747e9619b0b6ae1a928e6b6071fbbd9249ebc53a` |
| `stage1c_run.log` | `237` | `f42663de13e73ff4c8663e2b1ce6c9cc424086c4ce006a278e5753ffc3f990fd` |
| `launch_receipt_stage2.json` | `1,237` | `a43cade3af4e951fb18d4c6920e139caa8d87f3ef74c3fda1c34294b3d76792a` |
| `stage2_run.log` | `131` | `2a153c458db511c62a441d9189693db067a56a775881973d9f4c8bca6b4d895c` |
| `02_codex_r6_final_readback.md` | `30,779` | `6b88d4ed5182bd95c7451a8483d53905f1e261290f8f5f076e34c57e1ad63154` |
| `stage1b0_h2_pilot.json` *(preserved R3 Dev)* | untouched | `06944fa6919a16fa474a890e5c3b390df35b1d833464cd63cf687d2769e66be1` |
| `stage1b2_h1_screen.json` *(preserved R4 Dev)* | untouched | `f1aac3082c4aa9a9d22b7d09f2eea617832f17ce74b17133959637c9a89cd8db` |
| `stage1b2_controls.json` *(preserved R4 Dev)* | untouched | `c5b3d5759f2eb608da61fd4e66eac5a9de6b63a7bbbd5492cb3e353be4589725` |

**Round 5 P2 Clarifications Recorded (Zero Edits to Frozen Files)**:
- **`P2-01` (Procedural One-Shot Custody)**: Both launch receipts & logs are preserved with matching SHA-256 digests (`exit_code = 0`, `git_clean_at_launch = true`). Reviewer 1 noted a nonblocking metadata discrepancy between monotonic `perf_counter()` (`436.305 s` / `104.384 s`) and UTC wall-clock spans (`405.268 s` / `97.225 s`) under WSL2; neither affects any simulation input, output, or statistic.
- **`P2-02` (Stage 2 Reporting)**: Blocked starts (`55`) are kept strictly separate from `registered_runs` (`2,663`; total simulator starts = `2,718`). Lane-specific nominal FAR counts are reported explicitly below alongside pooled IID-reference binomial intervals.
- **`P2-03` (Documentation Precision)**: Exact Stage 2 calibration lane allocation is **`500` lane 0 / `499` lane 1** (`999` total); exact size of `06_r4_erratum_and_r5_r6_preregistration.md` is **`21,792` bytes** (`SHA-256: 914e3573...`).

---

## 2. Stage 1C Sealed Confirmation (`bicycle2d`, `15,999 / 16,000 / 1,024`)

- **Custody & Frozen Inputs**: `5/5` R4 weight hashes & `5/5` §2.2 pins matched; `0.0 / 0.0` scale drift; `33,023` assignments (`67,070` confirmation seeds, `0` collisions, `0` Dev overlap); `1,024 / 1,024` matched prefixes (`0` pre-onset terminals, `1,024` exposed to onset, `432` physically excited against same-command nominal shadow: `251` `ellipse_aniso`, `181` `lon_priority`). Setup `23.03 s`, collection+inference wall time `401.72 s` on 24 workers.

### 2.1 Calibration (`n = 15,999`, Exact Rank `15,520`) & Nominal FAR Screen (`n = 16,000` — **PASSED**)

| Detector | Role | Threshold (Rank 15,520) | Nominal FA (`n=16,000`) | Empirical FAR | Two-Sided 95% CP CI |
|---|---|---:|---:|---:|---|
| **`P` (`Physics-Conformal-Residual`)** | Primary | `3.200072` | **`418`** | **`2.6125%`** | `[2.371%, 2.872%]` |
| **`S` (`Neural-Ensemble-Surprise`)** | Primary | `12.262797` | `426` | `2.6625%` | `[2.419%, 2.924%]` |
| **`D★` (`Neural-Disagreement-Star`)** | Primary | `2.884815` | `499` | `3.1188%` | `[2.855%, 3.400%]` |
| `D` (`Neural-InterHead-Disagreement`) | Sensitivity | `2.794045` | `495` | `3.0938%` | `[2.831%, 3.374%]` |

- **Empirical FAR Gate (`<= 800` each, `max − min <= 160`)**: **`far_gate_passed = TRUE`** (`max = 499 <= 800`, range `499 − 418 = 81 <= 160`).

### 2.2 Sealed Holdout Performance (`512` `ellipse_aniso` + `512` `lon_priority` = `1,024`)

| Detector | `ellipse_aniso` `hit@5` (`251` excited) | `lon_priority` `hit@5` (`181` excited) | Overall `hit@5` (`n=1,024`) | Pre-Onset FA / Censored | Mean Delay (hits) | Restricted Delay (miss=6) |
|---|---:|---:|---:|:---:|---:|---:|
| **`P` (`Physics-Conformal-Residual`)** | **`250/512` (`48.83%`)** | **`105/512` (`20.51%`)** | **`355/1,024` (`34.67%`)** | `3 / 0` | **`1.45`** | **`4.42`** |
| **`S` (`Neural-Ensemble-Surprise`)** | `214/512` (`41.80%`) | `98/512` (`19.14%`) | `312/1,024` (`30.47%`) | `0 / 0` | `2.09` | `4.81` |
| **`D★` (`Neural-Disagreement-Star`)** | `213/512` (`41.60%`) | `81/512` (`15.82%`) | `294/1,024` (`28.71%`) | `7 / 0` | `2.30` | `4.94` |
| `D` *(R4 sensitivity)* | `193/512` (`37.70%`) | `78/512` (`15.23%`) | `271/1,024` (`26.46%`) | `5 / 0` | `2.97` | `5.20` |

*(Secondary fixed pre-onset low-spread stratum `n = 1,017` [`511` `ellipse_aniso` + `506` `lon_priority`]: `P = 349 [34.32%]`, `S = 306 [30.09%]`, `D★ = 294 [28.91%]`, `D = 267 [26.25%]`. Terminal failures: `136` total [`102` `ellipse_aniso`, `34` `lon_priority`], all occurring after `hit@5` window or after detection -> `0` censored.)*

### 2.3 Paired Stratified Clopper-Pearson Contrasts ($\alpha_s = 0.0125$/tail) & Registered Verdict

| Contrast | `ellipse_aniso` (`w / l`) | `lon_priority` (`w / l`) | Mean `hit@5` Diff | Heterogeneity Gap | Stratified CP LCB $L_{AB}$ | Registered Decision |
|---|:---:|:---:|---:|---:|---:|:---:|
| **`P − D★`** *(primary leg 1)* | **`37 / 0`** (`+7.23 pp`) | **`25 / 1`** (`+4.69 pp`) | **`+5.96 pp`** | `2.54 pp` | **`+0.028887`** (`> 0`) | **Leg 1 PASS** |
| **`S − D★`** *(primary leg 2)* | `4 / 3` (`+0.20 pp`) | `18 / 1` (`+3.32 pp`) | `+1.76 pp` | `3.13 pp` | **`-0.005095`** (`<= 0`) | **Leg 2 FAIL** |
| `P − S` *(NI gated on primary)* | `36 / 0` (`+7.03 pp`) | `7 / 0` (`+1.37 pp`) | `+4.20 pp` | `5.66 pp` | *not tested* *(descriptive)* | **Untested (`h1c_ni_tested = false`)** |

- **Official Preregistered Stage 1C Verdict**:
  - `far_gate_passed = TRUE`
  - **`h1c_primary_passed = FALSE`** *(strict conjunctive rule: Leg 2 `S − D★` failed)*
  - **`h1c_ni_tested = FALSE`**, **`h1c_ni_passed = FALSE`**
- **Honest Scientific Takeaway (Zero Spin)**: The broad conjunctive claim that *both* realized-error monitors (`P` and `S`) outperform `D★` on subtle anisotropic tire-coupling holdouts is **falsified**. Whereas Dev's loud `delay` shift hid the gap between `P` and `S`, sealed tire coupling exposes neural ensemble-mean approximation inflation (`q_S = 12.26` vs `q_P = 3.20`), collapsing `S` to `D★` parity on `ellipse_aniso` (`214` vs `213`), while **simulator-matched `P`** cleanly separated from both (`62–1` vs `D★`, `L = +2.89 pp`; descriptive `43–0` vs `S`, catching `250/251` physically excited `ellipse_aniso` shifts at `2.61%` nominal FAR).

---

## 3. Stage 2 Native Cologne8 SUMO External Validation (`120 / 32 / 999 / 1,000 / 256`)

- **Execution & Custody Integrity (`SUMO 1.27.1`, 3/3 Cologne8 hashes matched, `91.87 s` on 20 workers)**:
  - `2,407` filled primary slots (`120` train / `32` scale / `999` cal [`500` L0 + `499` L1] / `1,000` nom [`500/lane`] / `256` pairs [`128/lane`]), **`0` missing slots**, `incomplete_execution = false`.
  - **`registered_runs = 2,663`** + **`55` logged pre-intervention blocked departures** (all Lane 1: `25` cal, `16` nom-eval, `9` pair-eval, `5` train) = **`2,718` total simulator starts**.
  - `0` collisions, `0` arrivals, `0` partial-substep (`actual_substeps < 2`) transitions; **`256 / 256` identical visible prefixes**; **`256 / 256` exact onset & final `setTau` readbacks** (`0.65 s` native / `1.0 s` sham) + **`1,168` subsequent entrants set identically**.
  - **Paired Behavioral Divergence (`divergence_5`)**: **`159 / 256`** pairs diverged within 5 decisions — **`128 / 128` (`100%`) on Lane 1** (median `dgap = 0.831 m`, median `drelv = 1.077 m/s`, `0` leader turnovers) and **`31 / 128` on Lane 0** (max `dgap = 20.662 m`, max `drelv = 2.709 m/s`, `126` native / `128` sham leader turnovers).

### 3.1 Stage 2 Calibration (Rank `970/999`) & Lane-Specific Nominal FAR (`n = 1,000` — **FAILED**)

| Detector | Role | Threshold (Rank 970) | Lane 0 FA (`n=500`, `498` turnovers) | Lane 1 FA (`n=500`, `0` turnovers) | Pooled FA (`n=1,000`) | Pooled FAR & IID-Ref 95% CP CI *(P2-02)* |
|---|---|---:|---:|---:|---:|---|
| **`P`** | Primary | `8.688035` | `27` (`5.4%`) | `2` (`0.4%`) | `29` | `2.9%` `[1.95%, 4.14%]` |
| **`S`** | Primary | `9.278506` | `18` (`3.6%`) | `4` (`0.8%`) | `22` | `2.2%` `[1.38%, 3.31%]` |
| **`D★`** | Primary | `7.611792` | `37` (`7.4%`) | `10` (`2.0%`) | `47` | `4.7%` `[3.47%, 6.20%]` |
| `D` | Sensitivity | `3.615935` | `39` (`7.8%`) | `9` (`1.8%`) | `48` | `4.8%` `[3.56%, 6.31%]` |

- **Empirical FAR Gate (`<= 50` each, range `<= 10`)**: **`far_gate_passed = FALSE`** (each `<= 50`, but range `47 − 22 = 25 > 10`; stark lane asymmetry driven by Lane 0 organic leader turnovers!).

### 3.2 Stage 2 Paired Contrasts (`128` Pairs/Lane, $\alpha_s = 0.0125$/tail) & Registered Verdict

| Contrast | Lane 0 (`w / l`) | Lane 1 (`w / l`) | Mean `hit@5` Diff | Stratified CP LCB $L_{AB}$ | Registered Gate (`> 0`) |
|---|:---:|:---:|---:|---:|:---:|
| **`P − D★` (native)** | `6 / 6` (`0.00 pp`) | `0 / 0` (`0.00 pp`) | `0.00 pp` | `-0.063157` | **FAIL** |
| **`S − D★` (native)** | `10 / 2` (`+6.25 pp`) | `0 / 0` (`0.00 pp`) | `+3.13 pp` | `-0.030776` | **FAIL** |
| **`P` (native − sham)** | `3 / 1` (`+1.56 pp`) | `0 / 0` (`0.00 pp`) | `+0.78 pp` | `-0.039372` | **FAIL** |
| **`S` (native − sham)** | `14 / 0` (`+10.94 pp`, L0 LCB `+2.22 pp`) | `0 / 0` (`0.00 pp`) | `+5.47 pp` | `-0.005727` | **FAIL** |
| `D★` *(native − sham, desc.)* | `4 / 2` (`+1.56 pp`) | `0 / 0` (`0.00 pp`) | `+0.78 pp` | `-0.044339` | *(descriptive)* |
| `D` *(native − sham, desc.)* | `7 / 2` (`+3.91 pp`) | `0 / 0` (`0.00 pp`) | `+1.95 pp` | `-0.038152` | *(descriptive)* |

- **Official Preregistered Stage 2 Verdict**: **`far_gate_passed = FALSE`**, **`stage2_external_passed = FALSE`** *(faithful negative external replication preserved untouched)*.
- **Honest Scientific Takeaway (Zero Spin)**: Even though `setTau(0.65)` cleanly altered car-following trajectories on `128/128` Lane-1 scenes (`+1.08 m/s` median relative-speed shift), organic Cologne8 lane-changing on Lane 0 (`496/500` cal, `498/500` nom, `126/128` pairs) introduced discrete leader-turnover gap discontinuities (`scale_phys[lead_gap] = 2.34 m`), inflating pooled conformal thresholds (`q_P=8.69, q_S=9.28, q_D*=7.61`) so heavily that continuous headway shifts on turnover-free Lane 1 fell entirely below threshold (`0/128` hits across all 4 detectors). This identifies **leader-turnover scale/threshold contamination** as a concrete open bottleneck for whole-episode conformal monitors in real multi-lane traffic simulators!

---

## 4. Complete Engineering Stage Closure & Request to Reviewer 2 (`6.3 Astra Pro` Max)

All prior negative and limited Dev evidence remains preserved untouched alongside Round 6's two honest negative confirmatory outcomes (`stage1b0_h2_pilot.json` autonomous H2 stop + graphless independent-branch tie, `stage1b2_h1_screen.json` Dev FAR failures, `stage1b2_controls.json` exploratory Retry costs + provisional Transfer diagnostics + inactive ablations `A2/A3/A5`, isolated `sensor_cal` clearance prohibition, closed `1B.3` LLM track).

**Request to Reviewer 2 (`6.3 Astra Pro` max)**:
Please unpack `round6_frozen_ledgers.zip`, independently verify all frozen SHA-256 digests and reconstruct all Stage 1C & Stage 2 counts, order statistics, FAR gates, Clopper-Pearson bounds, and claim flags against Reviewer 1's signed readback (`02_codex_r6_final_readback.md`), and return your formal Exit Ruling:
1. **Verdict** (`pass | minor | needs_targeted_fix`) + P0 / P1 / P2 ledger.
2. **Formal Dual-Model Exit Sign-Off**: Confirm **`code_stage_complete = true`** (allowing us to record Round 6, freeze the engineering & experimental ledger, and hand off cleanly to paper writing around the exact verified evidence!).
