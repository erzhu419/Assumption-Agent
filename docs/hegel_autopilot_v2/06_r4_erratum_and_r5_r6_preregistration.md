# Round 4 Dev Erratum & Round 5–6 Preregistration (Stage 1C Confirmation & Stage 2 Native Cologne8 SUMO External Validation)

- **Contract Authority**: `stage0_contract_v2.2` (`docs/hegel_autopilot_v2/02_stage0_frozen_contracts.md`)
- **Stage 1A Frozen Reference Pin**: `4c6af5b0854ab0731ce40c7ae0d01f4507a6b75e` (code `36b6226c6b273aeb87512746d9f6e609955e8a77`, `293/293` PASS with real `SUMO 1.27.1`)
- **Preserved Untouched Dev Ledgers (Zero Retroactive Edits)**:
  - `stage1b0_h2_pilot.json` — SHA-256 `06944fa6919a16fa474a890e5c3b390df35b1d833464cd63cf687d2769e66be1`
  - `stage1b2_h1_screen.json` — SHA-256 `f1aac3082c4aa9a9d22b7d09f2eea617832f17ce74b17133959637c9a89cd8db`
  - `stage1b2_controls.json` — SHA-256 `c5b3d5759f2eb608da61fd4e66eac5a9de6b63a7bbbd5492cb3e353be4589725`

---

## 1. Round 4 Dev Erratum (Published Alongside Untouched Dev Ledgers)

Following `Hegel_AD_v2_R4_Review.md` (`SHA-256: ff009f5c49ca231f0033fa16b8e8a272a05ec0cd46004ba12dc939cfdc933db5`), we record the following six corrections to `05_r4_stage1a_freeze_h1_controls_and_sensor_cal.md` without modifying any saved Dev ledger:

1. **H1 Consensus-Error Conditioning & Table Row Typo**:
   - In `hegel_ad/h1_screen.py:236-245`, `unanimous_neural_consensus_error` requires $\max_{t \in W_5} D_t \le q_D$, which **mathematically guarantees** `Neural-InterHead-Disagreement` scores `0/40` in that subgroup. Accordingly, `24/40` (`P`) and `23/40` (`S`) are retained **strictly as descriptive recovery among `D`-silent cases**, NEVER as a comparative superiority test.
   - **Table Typo Correction**: In Section 2.2 of the Round 4 report, the `low_mu_circle` consensus `hit@5` row is **`1 / 0 / 0`** (`P / S / D`, matching `stage1b2_h1_screen.json`), not `1 / 1 / 0`.
   - **Delay Concentration & Clock Sensitivity**: `delay` supplied `22/25` (`88%`) of `P`'s additional Dev detections (`29/32` vs `7/32`; non-delay families `47/96` vs `44/96`). Post-hoc evaluation of earliest-available multiscale disagreement (`D★`) raised Dev disagreement `hit@5` from `51/128` to `59/128` (`FAR = 25/400`), shrinking `P − D★` from `19.53 pp` to `13.28 pp`. All three R4 FAR gates remain `UNMATCHED / false`.
2. **Physics Prior Description & Terminology**:
   - `P` (`Physics-Conformal-Residual`) uses the simulator-matched nominal state-update equation plus fitted scales (`32` scale episodes) and split-conformal calibration. Describe `P` accurately as requiring **no neural fitting under a known nominal simulator model** (not "zero prior/data"), and report setup time, fitted parameters, scale/calibration data, and inference time separately.
   - Replace *"lead time"* with **detection delay** ($\tau - o$ on post-onset hits; restricted detection delay assigns `6` to every miss).
3. **Transfer Attribution & Retry-vs-Transfer Interpretation**:
   - **Hegel Cold Deficit**: With an empty library, cold `Hegel-AD-Symbolic` assigns **unit nominal prior mass** (`baselines.py:310-320`), NOT a `10%/90%` prior. Once nominal is rejected, `Hegel` switches to **Path 3 minimax routing** (`baselines.py:409-414`), whereas `Base-Nominal` retains nominal scoring — that explains the cold gap (`0.7865` vs `0.8359`).
   - **Warm Gain Concentration**: Stream 13's single avoided road departure accounts for `0.97258 / 0.98101 = 99.14%` of `Hegel`'s aggregate warm-minus-cold gain (`+0.0307`). `Hegel` recorded `25` provisional proposals and `0` formal admission attempts across the `32` supports; `Base-Nominal` remains the warm point leader (`0.8359`).
   - **Retry vs Transfer Scope**: `EvoAD-Adapted` Retry passes offline best-of-four selection (`+0.1441`, parent included, scripted maneuver bonuses on exact resets), while the mean of all four attempts is `0.6049` (vs parent `0.7409`), the final attempted round loses `0.2421`, and `16/32` scenes incur exploratory contact. Because layout, search, and selection all change between Retry and Transfer, this Dev diagnostic **verifies offline best-of-four recovery** and does **not** isolate a causal Retry-vs-Transfer generalization gap or replicate original NAVSIM EvoAD.
   - **Residual-NN-MPC**: Self-delta is `-0.02758 [-0.08781, +0.00576]` (includes zero); the `low_mu_box` interval (`N=8`) is an exploratory subgroup interval across multiple comparisons, not confirmatory significance.
4. **Ablation Labels**:
   - Refer to `A1` as **always-trigger**, `A3` as **guard-off** (`Hegel-No-Guard`, branch construction retained), and `A4` as **last-tick reinterpretation**. `A2`, `A3`, and `A5` are unexercised in single-support Transfer; the 8-stream provisional contamination fixture remains strictly separate from the stopped autonomous H2 pilot.
5. **Phase `1B.1` `sensor_cal` Node Counts & Autonomous Clearance Prohibition**:
   - Synthetic revocation tests (`test_either_monitor_revokes_every_descendant_at_first_crossing`) revoke **5 dependent nodes** (`{"offset-v1", "forecast", "plan", "downstream", "direct"}`) at ticks **`21`** (`linear_drift`), **`18`** (`intermittent`), and **`18`** (`grip_limit`).
   - Matched `S1-Full` closed-loop runs (`compare_sensor_cal_vs_refusal`) revoke **8 dependent nodes** at tick **`20`** (`intermittent` and `linear_drift`).
   - **Boundary & Scope**: Under weak excitation (`stream=12`, or noiseless `+0.6` acceleration-only tie), `explain_and_validate()` can still activate calibration despite a better or tied joint delay model. Therefore `sensor_cal` is restricted to **isolated offset correction and reversibility demonstrations only** and is **explicitly prohibited for autonomous physical clearance or nominal Path 1 restoration**. Any reused graph must attach content-bound validation IDs (`val_cal:<sha256[:12]>`).
6. **Closed Tracks**: `1B.3` LLM, `1B.0b` H2 retest, further Transfer confirmation, and any third hidden shift family are permanently closed for this paper.

---

## 2. Stage 1C Confirmation Preregistration (`bicycle2d`, Round 5 Build -> Custody Check -> Round 6 One-Shot Run)

### 2.1 Confirmatory Question & Claim Boundary
> Conditional on the single frozen Round 4 5-head nominal ensemble (`5/5` preserved weight hashes), frozen scale vectors, and `S0-Fixed` nominal policy, do both realized-error monitors (**`P`**: simulator-matched nominal residual; **`S`**: neural ensemble-mean standardized residual) achieve higher all-assigned `hit@5` detection rates across the two registered, previously unexecuted tire-allocation shifts (`ellipse_aniso`, `lon_priority`) than the causally earliest-available multiscale predictive-disagreement monitor (**`D★`**), under a common empirical nominal alarm budget?

- **Explicitly Excluded**: Blind discovery, unanimous-consensus superiority, general driving-safety claims, or a third hidden shift family.

### 2.2 Frozen Inputs & Exact Preserved Fingerprints
- **Environment & Policy**: `bicycle2d`, `HORIZON = 30`, `CONTROL_DT = 0.20 s`, `7` candidate actions, `nominal_step(..., shield_regime="s0_fixed")` with carried backup, **zero detector takeover**.
- **Frozen 5-Head Neural Ensemble (`hegel_ad/neural_heads.py`, `N_TRAIN=120`, `N_SCALE=32`, deterministic CPU single-thread rebuild verified against exact R4 SHA-256)**:
  - `head 0`: `3e2a911839ae6c9c2dd55637ec90f76fc2db71dd740c770498605f148d7ad7dc`
  - `head 1`: `86ff3e33aa50dd4347fdb12ba968634b1af90dc3821639a8080d3f0812d3f85c`
  - `head 2`: `5904c281cc40d14fd51d7c1dad9dbe87a717d9009d7ee916c29d211c1d49800b`
  - `head 3`: `eb08ac1d7a5320739ae7d636522555bd8108f44edb8954d803dbdefad8ba96fc`
  - `head 4`: `13dd491c3d5b1cccf2b186070d5fad2d2e25236cd487e6872e0b76659cf50f99`
- **Frozen Scale Vectors**:
  - `scale_phys`: `[0.025247674583786548, 0.01671509821269812, 0.0008159322612622207, 0.03219772369062656, 0.011902469501948296, 0.0019941015319948087, 0.000590922028456422, 0.0240660883630843, 0.02613880229878394]`
  - `scale_ens`: `[0.026903025300556084, 0.016699908527249382, 0.0008628887702071098, 0.03228633152301423, 0.012271620534848135, 0.0026515258781393343, 0.0008343987898058126, 0.030617793646429532, 0.04912213015529653]`
  *(Any weight hash mismatch or scale drift `> 1e-12` aborts immediately before scoring.)*

### 2.3 Exact Detector Formulas & Causal Clocks
At decision index $t \in \{0, \dots, 29\}$ (after the common policy command $a_t$ is chosen and BEFORE environment stepping to arrival $t+1$):
1. **`D★` (Primary Disagreement Control — Earliest Causal Availability + Multiscale)**:
   - Compute 5-head one-step forecasts from `(packet_t, a_t, history_t)`, center each head on the ensemble mean (circular mean + wrapped difference on yaw channel `j=2`), and divide channel `j` by `scale_ens[j]` to obtain $b_{mtj}$.
   - For complete windows $w \in \{1, 4, 16\}$ ending at decision $t$ (requiring $t + 1 \ge w$):
     $$D^*_t = \max_{j \in \{0..8\}} \max_{w \in \{1, 4, 16\},\; w \le t+1} \sqrt{\frac{1}{5w} \sum_{m=1}^{5} \left( \sum_{r=t-w+1}^{t} b_{mrj} \right)^2}.$$
   - **Causal Release Timestamp**: Issued at decision $t$ BEFORE stepping (never inspecting arrival $t+1$). First alarm timestamp $\tau_{D^*} \in \{0, \dots, 29\}$ is the earliest decision $t$ with $D^*_t > q_{D^*}$.
   - *(Note on alignment with `hit@5`: For hidden onset $o \in \{6, 8, 10, 12\}$ where dynamics switch after $a_o$ is frozen, $D^*_o$ is computed from the nominal prefix before the shifted transition occurs; the first post-onset decision seeing a shifted state is $t = o+1$, so $o < \tau \le o+5$ covers decisions $t \in \{o+1, o+2, o+3, o+4, o+5\}$ identically!)*
2. **`P` & `S` (Realized-Error Monitors)**:
   - Incorporate ONLY outcomes already arrived by arrival timestamp $t \in \{1, \dots, 30\}$ via `EpisodeAudit` (`WINDOWS = (1, 4, 16)`). First alarm timestamp $\tau \in \{1, \dots, 30\}$ is the earliest arrival $t$ with $S_t > q$.
3. **`D` (Original R4 Sensitivity Control)**:
   - Retained on its original R4 arrival-clock one-step definition (`tau ∈ {1..30}`) as a prespecified secondary sensitivity only; NEVER enters the primary FAR gate or primary claim.

### 2.4 Split Sizes, Seed Manifest, Calibration Rank & FAR Screen
All confirmation split keys are strictly disjoint from every Dev split (`h1-train`, `h1-scale`, `h1-cal`, `h1-nom-eval`, `h1-shift`) and verified for **0 collisions** across all `2 × (15,999 + 16,000 + 1,024) + 1,024 = 67,070` derived seeds (plus Dev `1,758` seeds):
- **`h1c-cal` (`n_cal = 15,999` nominal episodes)**: For each of `P`, `S`, `D★`, `D`, take the exact **`15,520`th** smallest whole-episode maximum (1-indexed; `sorted_max[15519]`, targeting `3%` nominal FAR under strict exceedance `score > q`).
- **`h1c-nom-eval` (`n_nom = 16,000` nominal episodes)**: Empirical FAR match screen for primary detectors `{P, S, D★}`:
  - Each of `P`, `S`, `D★` has at most **`800`** false alarms (`<= 5.0%`), AND
  - `max(fa_P, fa_S, fa_D*) - min(fa_P, fa_S, fa_D*) <= 160` (`<= 1.0 pp`).
  - *(Beta-binomial sizing: under continuous IID scores, each detector lands in `[400, 560]` with probability `0.991585`, giving `>= 97.47%` joint union-bound pass probability without assuming detector independence. `D` is reported separately with uncertainty intervals.)*
- **`h1c-shift` (`n_shift = 1,024` shifted episodes = `512` `ellipse_aniso` + `512` `lon_priority`)**:
  - Exact equations from `hegel_ad/bicycle2d.py` with `mu = 0.32`, `delay = 0.05`, `confirmation = True`, otherwise nominal settings.
  - Hidden onset $o$ drawn independently and uniformly from `{6, 8, 10, 12}` via domain-separated `derive_seed("h1c-shift-onset", family, idx, "clock", "onset")`.
  - Commands frozen before switching; matched nominal prefixes through onset verified on `100%` of episodes; every assigned episode kept (including nonbinding shifts and failures); achieved physical excitation against the same-command nominal shadow reported separately (zero retrospective filtering).
  - First alarm only: hit requires $o < \tau \le o+5$ strictly before any terminal failure arrival (early alarms, missing alarms, and earlier failures count as misses). Report per-family discordant counts $(w_f, l_f)$, absolute rates, censoring, restricted detection delay (miss = `6`), and a secondary low-spread stratum using a fixed **pre-onset** criterion only (`max_{t <= o} D*_t <= q_D*`, completely independent of post-onset alarms!).

### 2.5 Exact Decision Rule & Accepted Non-Inferiority Margin
For paired contrast $A - B$ over $F = 2$ families (`ellipse_aniso`, `lon_priority`, $n_f = 512$ each), let $w_f$ be $A$-only hits and $l_f$ be $B$-only hits in family $f$. Define the exact one-sided 95% conservative Clopper-Pearson lower bound with per-stratum union-bound tail $\alpha_s = 0.05 / (2F) = 0.0125$:
$$L_{AB} = \frac{1}{F} \sum_{f=1}^{F} \left[ \mathrm{CP}_{\mathrm{lo}}(w_f, n_f;\; \alpha_s) - \mathrm{CP}_{\mathrm{hi}}(l_f, n_f;\; \alpha_s) \right]$$
with $\mathrm{CP}_{\mathrm{lo}}(0, n; \alpha_s) = 0$ and $\mathrm{CP}_{\mathrm{hi}}(n, n; \alpha_s) = 1$, computed via exact Beta inverse CDF (`Beta(w, n-w+1)` / `Beta(l+1, n-l)`).
1. **Conjunctive Primary Claim (`h1c_primary_passed`)**: Requires ALL THREE:
   - Empirical FAR gate passed for `{P, S, D★}`, AND
   - $L_{P, D^*} > 0$, AND
   - $L_{S, D^*} > 0$.
   *(No partial confirmatory victory if either fails.)*
2. **Secondary Non-Inferiority Claim (`h1c_ni_passed`)**: Tested **only after `h1c_primary_passed == True`**:
   - We **formally accept before release** the practical non-inferiority margin **$\Delta_{\mathrm{NI}} = -0.03$** ($L_{P, S} > -0.03$, tolerating at most 3 extra misses per 100 shifts in exchange for requiring no neural training/fitting under a known nominal simulator model).
   - Check per-family heterogeneity before making any family-specific claim.

### 2.6 Permitted Evaluator Imports & Custody Firewall
- Only `hegel_ad/h1_confirm.py` and `scripts/hegel_ad/run_stage1c_h1_confirm.py` may instantiate `Model(..., confirmation=True)` for `ellipse_aniso` and `lon_priority`, guarded behind an explicit `--release-confirmation` CLI flag (default OFF; unit tests exercise only synthetic/Dev/mocked families and NEVER invoke `ellipse_aniso` or `lon_priority`!).

---

## 3. Stage 2 External Validation Preregistration (Real `SUMO 1.27.1` Cologne8, Round 5 Build -> Custody Check -> Round 6 One-Shot Run)

### 3.1 Simulator Pin, Route & Native Car-Following Layout
- **Pinned Environment**: `SUMO 1.27.1` / `libsumo 1.27.1`; Cologne8 SHA-256 hashes verified at startup:
  - `cologne8.sumocfg`: `cb042af478605473ad3fb063b619a6f8825ff84846c145b06bdd22eb9430a8f3`
  - `cologne8.net.xml`: `51194519fd4d69726612d38b44606637c31389b86079f909139ba8f1aaffd2a8`
  - `cologne8.rou.xml`: `25cab1cc0d98d91bc12176743b57bc9710cd18d712f46c221b54131ee35ca646`
- **Decision Clock & Policy**: `30` decisions of `0.2 s` (`control_substeps = 2`, two `0.1 s` SUMO substeps/decision), common frozen `nominal_step(..., shield_regime="s0_fixed")` ego command policy on all arms, **zero detector takeover**.
- **Separately Registered Native Car-Following Layout (`DEFAULT_ROUTE = ("-186623965#18", "-186623965#16", "-186623965#14")`)**:
  - `begin_time = 25200`, `warmup_steps = 150` (`15.0 s` live Cologne8 background traffic with all non-ego `tau = 1.0 s`).
  - On the assigned departure lane (`0` or `1`, balanced `50/50` in every split), spawn three stock vehicles along `DEFAULT_ROUTE` with sampled nominal initial conditions drawn strictly from domain-separated episode seeds (identical across calibration, nominal eval, sham, and shift prefixes):
    - `ego` (`pkw`, `speedMode=96`, `laneChangeMode=0`, `speedFactor=1.0`): `depart_pos_m ∈ [16.0, 24.0]`, `depart_speed_mps ∈ [7.5, 9.5]`.
    - `nat_lead` (stock `pkw`, native SUMO car-following & lane-change models untouched, `tau = 1.0 s`): ahead of `ego` by sampled bumper gap `∈ [16.0, 24.0] m` (center-to-center `+ EGO_LENGTH`), matching initial `depart_speed_mps`.
    - `nat_front` (stock `pkw`, native SUMO car-following & lane-change models untouched, `tau = 1.0 s`, urban cruise `speedFactor ∈ [0.62, 0.72]` -> `~8.6..10.0 m/s` so `nat_lead` genuinely car-follows `nat_front`): ahead of `nat_lead` by sampled bumper gap `∈ [12.0, 18.0] m`, matching initial `depart_speed_mps`.
  - **Pre-Intervention Recruitment & Reserve List**: An episode slot passes the fixed pre-intervention validity test iff `ego`, `nat_lead`, and `nat_front` all insert cleanly without blocked departure or tick-0 collision/arrival, and `obs_0.lead.present == True`. Blocked starts consume the next preordered candidate from a deterministic reserve list capped at **`2×`** the planned count per split, recording a complete exclusion log. Identical recruitment rule in train, scale, calibration, nominal eval, and paired evaluation (never replace for weak response, alarm, or post-insertion event; if reserve exhausts, report incomplete execution).

### 3.2 Native Intervention & Observable Channels
- **Single Simulator-Native Intervention**: Paired nominal sham vs native shift on identical episode seed. Hidden onset $o$ sampled uniformly from `{6, 8, 10, 12}` via domain-separated seed. After decision $o$'s common command is frozen and BEFORE the next simulation step, call `sumo.vehicle.setTau(vid, 0.65)` on ALL present non-ego vehicles and on every subsequent non-ego entrant (`tau = 1.0 s` throughout prefix and entire sham run). Do NOT combine with adapter delay, impatience, lane-change, or sensor modifications. Record parameter readback (`min/max getTau` over non-ego), SHA-256 hash of the visible prefix through decision $o$ (asserted 100% equal between native and sham!), and paired behavioral divergence. Keep all simulator IDs and labels strictly out of detector observations.
- **Common Observable Target (`7` Channels, Identical for `P`, `S`, `D★`, `D`)**:
  - Ego: `(distance_m, lane_center_m, speed_mps, accel_mps2)`
  - Fixed-role leader: `(lead_present [0.0 or 1.0], lead_gap_m [clipped to [0, 120], 120.0 when absent], lead_rel_speed_mps [clipped to [-30, 30], 0.0 when absent])`.
  - **`P` Predictor**: Exact 2-substep nominal ego command integration (with `1e-9` SI numerical tolerance zeroing) PLUS constant absolute leader velocity prediction: if `lead_present == 1`, let `v_lead = v_ego + lead_rel_speed`, integrate 2 substeps (`0.1 s` each) with nominal ego speed `v1 = max(0, v_ego + 0.1*a)`, `v2 = max(0, v1 + 0.1*a)`, `dx_ego = 0.1*(v1 + v2)`, and constant-velocity leader displacement `dx_lead = 0.2 * v_lead`, predicting `lead_present = 1.0`, `lead_gap_pred = clip(lead_gap + dx_lead - dx_ego, 0, 120)`, and `lead_rel_speed_pred = clip(v_lead - v2, -30, 30)`; if absent, predict `(0.0, 120.0, 0.0)`. Incomplete control intervals (e.g., terminal collision during substep 1 of 2, duration `0.1 s < 0.2 s`) preserve the episode and terminal event in the denominator while being excluded from fixed-`0.2 s` innovations, scale errors, and training targets.
  - **`S` & `D★` Ensemble**: Retrain 5 bootstrapped nominal-only PyTorch MLPs (`120` nominal SUMO train episodes, `32` nominal SUMO scale episodes, deterministic CPU single-thread training, same `SiLU` architecture adapted to SUMO feature/output dimensions). Record leader turnover and missingness without removing any episode.

### 3.3 Exact Stage 2 Package, Gates & Faithful Null Rule
- **Splits (all distinct domain-separated split keys, 0 seed collisions)**:
  - `s2-train`: `120` nominal episodes (`60/lane`)
  - `s2-scale`: `32` nominal episodes (`16/lane`)
  - `s2-cal`: **`999`** nominal episodes (`500` lane 0 + `499` lane 1), exact rank **`970`** (`sorted_max[969]`, `3%` target, strict exceedance)
  - `s2-nom-eval`: **`1,000`** nominal episodes (`500/lane`); empirical FAR screen requires each of `{P, S, D★}` `<= 50` (`<= 5%`) and `max - min <= 10` (`<= 1 pp`)
  - `s2-pair-eval`: **`256`** paired native/sham scenes (`128/lane`, `512` runs total); assert `100%` identical pre-intervention prefixes and successful `setTau(0.65)` readback.
- **Conjunctive External Directional Replication Claim (`stage2_external_passed`)**: Using the exact Round 5 Clopper-Pearson stratified lower bound $L_{AB}$ with lanes `F = 2` (`n_f = 128` each, $\alpha_s = 0.0125$), require ALL FIVE:
  1. Nominal FAR screen passed (`<= 50` each, range `<= 10`), AND
  2. $L_{P, D^*} > 0$ (on native-shift `hit@5`), AND
  3. $L_{S, D^*} > 0$ (on native-shift `hit@5`), AND
  4. $L_{P_{\text{native}}, P_{\text{sham}}} > 0$, AND
  5. $L_{S_{\text{native}}, S_{\text{sham}}} > 0$.
- **Faithful Null Rule**: Parameter readback failure or unequal prefixes are engineering failures (abort/fix). A cleanly applied `setTau(0.65)` shift with weak or unexercised response, or failed FAR/superiority gate, is preserved untouched as a valid negative external finding — **zero seed extensions, zero retuning, zero restarts**.

---

## 4. Dual-Review Exit Contract (`code_stage_complete = true`)

1. **Round 5 Pre-Release Gate**: Commit `stage0_contract_v2.2`, this preregistration & erratum, all P1 closures (`SUMO 1e-9` tolerance, `sensor_cal` boundary & clearance prohibition, provenance role separation / high-water / snapshot checksum), Stage 1C builder + dry-run/synthetic tests, and Stage 2 builder + nominal/synthetic tests — with **ZERO execution of `ellipse_aniso`, `lon_priority`, or Stage 2's registered `256` pairs**. Obtain independent pre-release custody sign-off from BOTH local read-only Codex `gpt-6.3-astra @ ultra` AND ChatGPT Web `6.3 Astra Pro` max.
2. **Round 6 Locked Execution & Final Dual Readback**: Execute Stage 1C (`15,999 / 16,000 / 1,024`) and Stage 2 (`120 / 32 / 999 / 1,000 / 256`) ONCE, freeze all raw rows & SHA-256 digests, and have both independent reviewers recompute every count, Clopper-Pearson bound, FAR gate, and claim flag from saved rows -> set **`code_stage_complete = true`** independent of positive scientific outcomes.
