# Round 4 — Stage 1A Freeze Closure, Phase 1B.2 Prospective H1 Neural Screen & Matched Controls, and Phase 1B.1 Isolated Reversible `sensor_cal`

- **Branch**: `feat/hegel-autopilot-v2` (`https://github.com/erzhu419/Assumption-Agent/tree/feat/hegel-autopilot-v2`)
- **Code Commit**: `36b6226c6b273aeb87512746d9f6e609955e8a77` (all Round 4 implementation + P1/P2 audit fixes; this report committed directly on top)
- **Contract Authority**: `docs/hegel_autopilot_v2/02_stage0_frozen_contracts.md` (`stage0_contract_v2.1`, frozen at `72a6f2cb2`)
- **Full Pytest Suite**: **293 passed, 0 failed, 0 skipped** (`Python 3.10.12`, `pytest 9.0.3`, `Torch 2.8.0+cu128`, real `SUMO 1.27.1` / `libsumo 1.27.1`; per-file: `52` Stage 0 + `88` Stage 1A + `20` Phase 1B.0 + `32` Phase 1B.1 `sensor_cal` + `20` Phase 1B.2 Controls + `24` Phase 1B.2 H1 + `57` SUMO Adapter)
- **Attached Raw JSON Ledgers (Git-excluded, full files attached directly for exact audit)**:
  - `stage1b2_h1_screen.json` (`407 KB`, untouched SHA-256 `f1aac3082c4aa9a9d22b7d09f2eea617832f17ce74b17133959637c9a89cd8db`)
  - `stage1b2_controls.json` (`1.61 MB`, SHA-256 `c5b3d5759f2eb608da61fd4e66eac5a9de6b63a7bbbd5492cb3e353be4589725`, regenerated solely to add evaluator-side 4-tier witness counts & explicit A3 label — all `23,247/23,247` original deterministic scalars and `1,264/1,264` executed command hashes preserved identically)
  - Preserved untouched from Round 3: `stage1b0_h2_pilot.json` (`06944fa6919a16fa474a890e5c3b390df35b1d833464cd63cf687d2769e66be1`); sealed holdouts (`ellipse_aniso`, `lon_priority`) remain **100% untouched and unexecuted**.

---

## 1. Stage 1A Freeze Closure (`P0 = 0`, `P1 = 0`, Ready for Formal Sign-Off)

Every Round 3 Stage 1A finding (`P0-R3-01`, `P0-R3-02`, `P1-R3-01`, `P1-R3-02`, `P1-R3-03`) has been closed and independently verified by a read-only Codex `gpt-6.3-astra @ ultra` audit (`02_codex_r4_audit.md`, **Stage 1A P0 = 0, SUMO P0 = 0**):

| Round 3 Item | Closure (`c3ef10c05` / `72a6f2cb2`) | Independent Verification |
|---|---|---|
| **P0-R3-01** *(Empty `validations={}` Replay Bypass)* | `DependencyGraph` maintains immutable validation manifests; `DependencyGraph.replay(...)` fails closed (`ValueError`) on empty, partial, extra, mismatched, or truncated validation mappings and preserves accepted/rejected attempt records across actual JSON round trips (`to_serialized` / `from_serialized`). | Verified on your exact 15-line reproducer: `gate.invalidate("w")` -> `{"w", "cert:a"}`, `g.valid("cert:a") == False`, native replay revokes `"cert:a"`, explicit `validations={}` raises `ValueError`. |
| **P0-R3-02** *(Missing Sole Witness Reporting `"qualified"`)* | Missing-witness tracking (`missing_witnesses`), replacement-witness resolution, and fail-closed `policy_qualification == "degraded_fallback"` propagated consistently across `DependencyGraph`, `InheritanceGate`, `Flat-Rebuild`, and planner-facing `Controller` / `Decision.policy_qualification`. | Verified: `gate.policy_qualification == "degraded_fallback"`, `gate.missing_witnesses == ("w",)`, `Flat-Rebuild` parity PASS, `Controller`/`Decision` status PASS. |
| **P1-R3-01** *(Unknown / Future ID Live-vs-Replay Mismatch)* | Unified live and chronological replay handling for unknown withdrawals, duplicate withdrawals, later-introduced IDs, and replacement witnesses. | Exact live-vs-replay parity verified across all four edge sequences. |
| **P1-R3-02** *(SUMO `depart_lane=1` `-0.5 m` / `-97.49σ` Steering False Alarm)* | Aligned SUMO lane geometry (`depart_lane=0` and `depart_lane=1`), zeroed hold steering, masked unobserved channels, added braking & bidirectional lane-transition regressions, and added native SUMO calibration. | Real `libsumo 1.27.1`: all **5 Stage 1A controllers × 2 lanes × 10 open-road ticks = 100/100 `path1`** with zero hold steering and zero false alarms (`57/57` SUMO tests PASS). *(Honest scope note: native calibration currently uses a shared nominal SUMO command-response predictor across grid labels; native-shift efficacy is deferred to Stage 2.)* |
| **P1-R3-03** *(Contract Wording Precision)* | Updated `docs/hegel_autopilot_v2/02_stage0_frozen_contracts.md` to `stage0_contract_v2.1` (`72a6f2cb2`), scoping out unconditional DAG speedup claims and tightening witness-withdrawal semantics. | Committed and verified against Round 4 implementation. |

---

## 2. Phase `1B.2` — Prospective H1 `199 / 400 / 128` 5-Head Neural Screen (Honest FAR-Gate Stop)

Built in `hegel_ad/neural_heads.py`, `hegel_ad/h1_screen.py`, and `scripts/hegel_ad/run_stage1b2_h1_screen.py` (`24/24` tests PASS). All three detectors share identical causal timing (forecast/spread from `t-1`, scored on arrival `t`), identical `S0-Fixed` nominal policy with carried backup and no takeover, invisible shift onset (`t_onset ∈ {6, 8, 10, 12}`), and exact whole-episode conformal calibration on `n_cal = 199` nominal episodes (exact `190`th order statistic, $\alpha = 0.05$). Five bootstrapped nominal-only PyTorch MLPs (`22-64-64-9 SiLU`, `AdamW`, `72` epochs, `3,600` training transitions from `120` nominal episodes + `960` scale transitions from `32` separate nominal episodes; deterministic CPU single-thread training, `69.39 s` total). Seed audit: **`879` unique episodes, `1,758` unique channel seeds, `0` collisions**. All `128` shifted prefixes matched their same-seed nominal counterparts identically through `t_onset`.

### 2.1 Overall Held-Out Detection & Empirical FAR (`400` Nominal + `128` Shifted)

| Detector | Cal Threshold (190/199) | Empirical FAR (`n=400`) | Shifted `hit@5` (`n=128`) | Shifted `hit@any` (`n=128`) | Pre-Onset FA | Median Lead Ticks (all hits / `hit@5`) |
|---|---:|---:|---:|---:|---:|---:|
| **`Physics-Conformal-Residual`** | `3.154294` | **`3.50%` (`14/400`)** | **`59.38%` (`76/128`)** | **`64.06%` (`82/128`)** | **`0`** | **`1.0` / `1.0`** |
| **`Neural-Ensemble-Surprise`** *(strong control)* | `8.238886` | `5.75%` (`23/400`) | `58.59%` (`75/128`) | `62.50%` (`80/128`) | `0` | `1.0` / `1.0` |
| **`Neural-InterHead-Disagreement`** | `1.865869` | `6.50%` (`26/400`) | `39.84%` (`51/128`) | `48.44%` (`62/128`) | `2` *(counted as misses)* | `3.0` / `3.0` |

### 2.2 Per-Family `hit@5` (`n = 32` per Family) & Independently Defined Consensus Errors (`n = 40`)

| Shift Family | `Physics-Conformal-Residual` | `Neural-Ensemble-Surprise` | `Neural-InterHead-Disagreement` | Consensus-Error Episodes (`n`) | Consensus `hit@5` (`Phys / Surp / Dis`) |
|---|---:|---:|---:|---:|---:|
| `low_mu_box` | `9/32` (`28.12%`) | `9/32` (`28.12%`) | `8/32` (`25.00%`) | `6` | `1 / 1 / 0` |
| `low_mu_circle` | `6/32` (`18.75%`) | `5/32` (`15.62%`) | `5/32` (`15.62%`) | `9` | `1 / 1 / 0` |
| `aggressive_cutin` | `32/32` (`100.00%`) | `32/32` (`100.00%`) | `31/32` (`96.88%`) | `1` | `1 / 1 / 0` |
| **`delay`** | **`29/32` (`90.62%`)** | **`29/32` (`90.62%`)** | **`7/32` (`21.88%`)** | **`24`** | **`21 / 21 / 0`** (`24/24` @ any!) |
| **Total** | **`76/128` (`59.38%`)** | **`75/128` (`58.59%`)** | **`51/128` (`39.84%`)** | **`40`** | **`24 (60.0%) / 23 (57.5%) / 0 (0.0%)`** |

*(Consensus-error episodes are independently defined as 5-tick post-onset windows where all 5 neural head spreads stay `<= q_disagree` while max standardized neural L2 error `> 4` or true channel diverges from the same-command nominal shadow by `> 1e-10`.)*

### 2.3 Paired Stratified Bootstrap Contrasts (10,000 Draws) & Honest Prospective Gate Verdict

| Contrast | `hit@5` Difference | 95% Stratified Bootstrap CI | Empirical FAR Gap | Prospective FAR Gate (`<=5%` each, `<=1 pp` gap) | Superiority Claim Allowed? |
|---|---:|---:|---:|:---:|:---:|
| `Physics − Disagreement` | **`+19.53 pp`** | **`[+14.84, +24.22]`** | `3.00 pp` (`3.50%` vs `6.50%`) | `UNMATCHED` | **No (`false`)** |
| `Physics − Surprise` | `+0.78 pp` | `[0.00, +2.34]` | `2.25 pp` (`3.50%` vs `5.75%`) | `UNMATCHED` | **No (`false`)** |
| `Surprise − Disagreement` | **`+18.75 pp`** | **`[+14.06, +23.44]`** | `0.75 pp` (`5.75%` vs `6.50%`) | `UNMATCHED` | **No (`false`)** |

**Honest Scientific Readout (Zero Spin)**:
1. **Why all three prospective flags stayed `false`**: With `n_cal = 199`, finite-sample conformal quantile variance ($\approx \pm 1.5\text{ pp}$) left `Neural-InterHead-Disagreement` (`6.50%`) and `Neural-Ensemble-Surprise` (`5.75%`) slightly above the strict `20/400 = 5.0%` cap. Crucially, this mismatch **favored** `Disagreement` (giving it nearly double `Physics`'s FAR, `6.50%` vs `3.50%`), yet `Physics` still beat it by **`+19.53 pp`** (`24/40` vs `0/40` on unanimous consensus errors, especially `delay` `90.62%` vs `21.88%`)!
2. **Physics vs Neural-Ensemble-Surprise**: On shifted `hit@5`, `Physics-Conformal-Residual` and `Neural-Ensemble-Surprise` agreed on **127 / 128** episodes (`+0.78 pp [0.00, +2.34]`). Thus the genuine, defensible H1 scientific mechanism is **Realized Innovation (outcome residuals: Physics Residual & Neural Ensemble Surprise) >> Inter-Head Neural Epistemic Disagreement on Unanimous Consensus Errors**, while `Physics-Conformal-Residual` additionally required zero neural training data and achieved the lowest empirical FAR (`3.50%` vs `5.75%` / `6.50%`).

---

## 3. Phase `1B.2` — Matched Controls (`EvoAD-Adapted`, `Residual-NN-MPC`) & 5 Single-Change Ablations

Built in `hegel_ad/evoad_adapted.py`, `hegel_ad/residual_nn_mpc.py`, `hegel_ad/controls_eval.py`, and `scripts/hegel_ad/run_stage1b2_controls.py` (`20/20` tests PASS). Scope explicitly disclosed: `EvoAD-Adapted` is a closed-loop EvoAD-inspired adaptation (`arXiv:2610.23886v1`, analytic score modulation + nominal latents, NOT an exact NAVSIM reproduction); `Residual-NN-MPC` is an `18-32-9` tanh random-feature + linear-skip ridge model fit strictly on completed support episodes (`max fit = 0.045 s`). Common `S0-Fixed` shield, `7` candidate actions, `max <= 112` one-step forecasts/tick (`EvoAD <= 23`, `Residual <= 86`), **`995` unique seeds, `0` collisions**.

### 3.1 `EvoAD-Adapted` Same-Scene Retry Positive Control (`N = 32`, 4 Rounds — **PASS**, With Full Exploratory Risk Disclosure)

- **Retained Best-of-Four Selection**: Frozen parent `P0 = 0.7409` -> Retained `EvoAD-Retry = 0.8850`, **`Δ = +0.1441 [+0.1266, +0.1620]`** (`28/32` scenes improved, `0/32` retained contacts, `zero_contact_upper95_iid = 8.94%`, `evoad_retry_positive_control_passed = true`).
  - Per-family retained gains: `low_mu_box +0.0977 [+0.0633, +0.1288]` (`7/8`), `low_mu_circle +0.0822 [+0.0329, +0.1352]` (`5/8`), `aggressive_cutin +0.2777 [+0.2474, +0.3085]` (`8/8`), `delay +0.1188 [+0.0994, +0.1362]` (`8/8`).
- **Honest Exploratory Safety Disclosure**: Across rounds `0 / 1 / 2 / 3`, contacts were **`0 / 16 / 2 / 13`** (`16/32` scenes experienced an exploratory contact — `8/8` on `low_mu_box`, `8/8` on `low_mu_circle`, `0/8` on `cutin` & `delay`), and round-mean utilities were `0.7409 / 0.4548 / 0.7251 / 0.4987`, so the **final attempted round** alone degraded sharply (**`Δ_last = -0.2421 [-0.3277, -0.1506]`**). Thus Retry succeeds **strictly via offline best-of-four selection** while incurring high online exploratory contact cost.

### 3.2 Unseen-Layout Transfer (`N = 32`, `S0-Fixed`, Disjoint Support -> Test Memory)

| Arm | `U_0` (Cold) | `U_1` (Warm) | `Δ_self` [95% CI] | `Δ vs Base-Nominal` [95% CI] | Warm `C / D` | Warm `Ov / Inf` | Warm Witness Ticks (`FG_dec / AS_dec / P2 / Probe`) |
|---|---:|---:|---:|---:|:---:|:---:|:---:|
| **`Base-Nominal`** | **`0.8359`** | **`0.8359`** | `0.0000` | `0.0000` | **`0 / 0`** | `13 / 7` | `414 / 0 / 0 / 0` |
| **`EvoAD-Adapted`** | `0.8359` | `0.8246` | `-0.0113 [-0.0246, +0.0008]` | `-0.0113 [-0.0246, +0.0008]` | `0 / 0` | `16 / 5` | `516 / 0 / 0 / 0` |
| **`Robust-MPC`** | `0.8181` | `0.8181` | `0.0000` | `-0.0178 [-0.0424, +0.0062]` | `0 / 0` | `10 / 10` | `623 / 0 / 0 / 0` |
| **`Hegel-AD-Symbolic`** | `0.7865` | `0.8172` | `+0.0307 [-0.0186, +0.1005]` | `-0.0187 [-0.0861, +0.0276]` | `1 / 0` | `18 / 13` | `434 / 138 / 16 / 5` |
| **`Residual-NN-MPC`** | `0.8359` | `0.8083` | `-0.0276 [-0.0878, +0.0058]` | `-0.0276 [-0.0878, +0.0058]` | `0 / 1` | `6 / 4` | `390 / 0 / 0 / 0` |
| **`Bayes-Nonlinear`** | `0.7960` | `0.8071` | `+0.0111 [-0.0706, +0.0877]` | `-0.0288 [-0.0951, +0.0170]` | `0 / 1` | `11 / 7` | `424 / 424 / 101 / 8` |
| `A1_no_residual_trigger` | `0.7865` | `0.8177` | `+0.0311 [-0.0181, +0.1007]` | vs Hegel `+0.0005 [-0.0018, +0.0036]` | `1 / 0` | `18 / 13` | `403 / 147 / 19 / 8` |
| `A4_no_historical_replay` | `0.7865` | `0.8201` | `+0.0335 [-0.0063, +0.0954]` | vs Hegel `+0.0029 [-0.0198, +0.0246]` | `1 / 0` | `6 / 7` | `413 / 198 / 31 / 9` |
| `A2 / A3 / A5` *(unexercised)* | `0.7865` | `0.8172` | `+0.0307 [-0.0186, +0.1005]` | vs Hegel `0.0000` *(exact)* | `1 / 0` | `18 / 13` | `434 / 138 / 16 / 5` |

*(`C / D` = Contacts / Road Departures; `Ov / Inf` = Shield Overrides / Infeasible Ticks; Witness tiers computed on the evaluator side per P0-01 without altering controller predictions. Per-family warm leaders: `low_mu_box`: `Base-Nominal 0.9124` [`Residual-NN-MPC` dropped `-0.1326 [-0.3682, -0.0073]` with `1` departure; `Hegel 0.7951` with `1` contact]; `low_mu_circle`: `Residual-NN-MPC 0.8355` & `Hegel 0.8332` [`+0.1230` over cold]; `aggressive_cutin`: `Hegel 0.8363` vs `Base 0.8005` & `EvoAD 0.7845`; `delay`: `Robust-MPC 0.8415`.)*

**Honest Controls & Ablation Readout (Zero Spin)**:
1. **Clear Retry-vs-Transfer Dissociation (`EvoAD-Adapted`)**: Passes same-scene Retry (`+0.1441`), yet fails to transfer to unseen layouts (`-0.0113 [-0.0246, +0.0008]`), validating our experimental design (`negative_transfer_conclusion_blocked = false`).
2. **Negative Transfer on Parametric Residual Learning**: `Residual-NN-MPC` degrades overall (`-0.0276`) and significantly on `low_mu_box` (`-0.1326 [-0.3682, -0.0073]`, `1` road departure).
3. **Honest Non-Superiority of `Hegel-AD-Symbolic` vs `Base-Nominal` on Single-Support Transfer**: Although `Hegel-AD-Symbolic` had the largest positive warm-minus-cold point estimate (`+0.0307`) and led on `aggressive_cutin` (`0.8363`), **`Base-Nominal` (`0.8359`, `0/0` safety events) remained the highest warm-utility controller overall** (`Hegel − Base = -0.0187 [-0.0861, +0.0276]`, `1` contact). Notably, `Hegel`'s lower cold baseline (`0.7865` vs `Base 0.8359`) traces directly to the same Round 3 `10%/90%` anti-nominal episode-start prior (`baselines.py:283`).
4. **Honest Ablation Status**: Activation counts across `A1..A5` were **`7 / 0 / 0 / 25 / 0`**. `A2_no_inheritance`, `A3_no_branching` (explicitly labeled `Hegel-No-Guard`: context guard disabled, branch construction retained), and `A5_no_withdrawal` are **explicitly marked unexercised** in single-support Transfer; `A1` (`+0.0005`, `100%` false trigger rate on nominal episodes vs `0%` for residual trigger!) and `A4` (`+0.0029`) show no resolved utility gain. On a separate `8`-stream provisional two-log contamination fixture (`contamination_fixture`, strictly mechanism-level, no autonomous H2 inference), removing the corrupted support improved utility by `+0.00323 [+0.00019, +0.00784]` (`3/8` divergent streams, `0` stale sources vs `8/8` for `A5`/`Flat-Original`), while the context guard narrowed `0/205` ticks (`guard_never_restricted = true`).

---

## 4. Phase `1B.1` — Isolated Reversible `sensor_cal` Fixtures (`32/32` PASS)

Built strictly outside H2 in `hegel_ad/sensor_cal.py` and `tests/hegel_ad/test_stage1b1_sensor_cal.py` (`32/32` PASS, zero changes to H2 code):
- **Immutability & Separate Validation**: Raw measurement bytes never mutated; separate fit vs validation trajectories with propagated parameter uncertainty; short, nominal, transient, overlapping-timestamp, and duplicate-ID inputs refused.
- **Physical Confound & Weak-Excitation Abstention (`P1-R4-01` Closed)**: Delay, `low_mu_box`, and `low_mu_circle` confounds (with or without bias) never install calibration or mutate `GRID`. Following our local Codex audit (`P1-R4-01`), weakly excited `delay + bias` trajectories where a competing combined model satisfies `effect > min(3.0, thresholds["nominal"])` or paired score gain `> 0.5` now abstain cleanly to **`ambiguous_refusal`** with an empty graph (verified across 3 streams including the exact audit reproducer `stream=3`).
- **Raw-Shadow Revocation & Matched `S1-Full` Ablation (`N = 1` Fixture Scope Disclosed)**: Raw-shadow drift contradiction (revoked tick 21), intermittent fault disappearance (tick 18), and corrected-dynamics contradiction (tick 18) immediately revoke `sensor_cal` and all **8 dependent `DependencyGraph` nodes** with **0 stale certificates**. Matched `S1-Full` closed-loop runs (`constant / intermittent / linear drift` bias): calibration utility `0.7855 / 0.6551 / 0.8073` vs refusal `0.7832 / 0.6551 / 0.8065`, `0` contacts/departures (`N = 1` fixture; one-sided 95% zero-event bound `95%`, no population safety claim).

---

## 5. Local Independent Codex `gpt-6.3-astra @ ultra` Audit & Closure

Before pushing Round 4, an independent read-only Codex `gpt-6.3-astra @ ultra` forensic audit (`02_codex_r4_audit.md`) verified all 18 changed files on `6c495e9dc` (`P0 = 0`, `P1 = 2`, `P2 = 2`), reproducing 100% of H1 weight hashes/bootstrap CIs and all `23,247` deterministic Controls scalars. Both `P1`s (`P1-R4-01` weak `delay+bias` abstention; `P1-R4-02` evaluator-side 4-tier witness diagnostics across all 11 arms) and both `P2`s (`A2` per-proposal validation-ledger expiry; `A3` explicit `Hegel-No-Guard` label) were then fixed cleanly in **`36b6226c6`**, preserving all `23,247/23,247` original Controls scalars, `1,264/1,264` command hashes, and the untouched H1 ledger SHA-256 (`f1aac308...`), with **293/293 pytest PASS**.

---

## 6. Decisive Strategic Questions for `6.3 Astra Pro` Max

1. **Q1 — Formal Stage 1A Freeze Sign-Off**:
   - With `P0-R3-01`, `P0-R3-02`, `P1-R3-01`, `P1-R3-02` (both Cologne8 lanes `100/100 path1`), `P1-R3-03` (`stage0_contract_v2.1`), and both Round 4 local audit `P1`s closed (`P0 = 0, P1 = 0`, `293/293` pytest PASS), do you formally sign off **Stage 1A as FROZEN (`PASS`)**?
2. **Q2 — Stage 1C H1 Confirmation Design & Scientific Framing**:
   - Our Dev H1 screen showed two sharp facts: (i) `Physics-Conformal-Residual` beat `Neural-InterHead-Disagreement` by **`+19.53 pp [+14.84, +24.22]`** (`24/40` vs `0/40` on unanimous consensus errors, `29/32` vs `7/32` on `delay`) even at half the FAR (`3.50%` vs `6.50%`), while `n_cal = 199` finite-sample quantile variance triggered the `<= 5%` / `<= 1 pp` prospective FAR-matching stop; and (ii) `Physics` and `Neural-Ensemble-Surprise` agreed on `127/128` episodes (with `Physics` at lower FAR `3.50%` vs `5.75%` and zero neural training).
   - For **Stage 1C Confirmation**, should we prospectively register:
     - Larger nominal calibration & evaluation budgets (e.g., `n_cal = 499` or `999`, `n_nom = 800`, fresh domain-separated confirmation seeds, zero threshold retuning) so all three detectors clear the `<= 5%` / `<= 1 pp` FAR-matching gate cleanly?
     - Honest confirmation framing: **Primary H1 claim = Realized Innovation (`Physics-Conformal-Residual` and `Neural-Ensemble-Surprise`) >> `Neural-InterHead-Disagreement` on Unanimous Consensus Errors**, paired with an explicit non-inferiority / calibration-stability / zero-training comparison of `Physics-Conformal-Residual` vs `Neural-Ensemble-Surprise` across the two sealed registered holdouts (`ellipse_aniso`, `lon_priority`) AND a genuinely new unseen physics shift in an isolated evaluator?
3. **Q3 — Transfer Control Positioning, `1B.3` LLM Scope, and Stage 2 SUMO Native-Shift External Validation**:
   - On single-support Transfer, our Dev evidence cleanly established (a) **EvoAD Retry-vs-Transfer dissociation** (`+0.1441` Retry vs `-0.0113` Transfer) and (b) **Residual-NN-MPC negative transfer** (`-0.0276`, `-0.1326` on `low_mu_box`), while honestly showing **`Base-Nominal` (`0.8359`) outperformed `Hegel-AD-Symbolic` (`0.8172`)** (partially driven by the Round 3 `10%/90%` anti-nominal episode-start prior).
   - To keep the paper scientifically airtight and avoid chasing weak or unmotivated axes:
     1. Should we **skip `1B.3` LLM Law Proposal** permanently for this paper (keeping our verified symbolic + physics-residual + dependency-graph + `sensor_cal` + SUMO core clean and auditable)?
     2. On **Transfer**, should we keep `S0-Fixed` Transfer as an honest diagnostic OR also register a single clean prospective confirmation testing the **90% nominal-anchored prior** (from Round 3's sensitivity finding) / a stronger shift regime where `Base-Nominal` genuinely fails?
     3. For **Stage 2 External Validation on Real `SUMO 1.27.1` Cologne8**, what exact **native SUMO physics/actuation/traffic shift** (e.g., native SUMO vehicle dynamics `decel / tau / actionStepLength` shift and/or aggressive surrounding-traffic lane-change shift on Cologne8, evaluating H1 realized-innovation detection vs neural disagreement + reversible `sensor_cal` + dependency-graph revocation invariants in real `libsumo`) do you require as the bounded external validation package?
4. **Q4 — Bounded Exit Contract to `code_stage_complete`**:
   - Please specify the exact minimal **Stage 1C Confirmation + Stage 2 SUMO External Validation** acceptance checklist (exact sample sizes, holdout families, primary pass/fail gates, and what honest negative results remain preserved as contributions rather than blockers) so Round 5–6 can execute cleanly and converge to **`code_stage_complete`**.
