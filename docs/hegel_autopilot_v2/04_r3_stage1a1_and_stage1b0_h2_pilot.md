# Round 3 — Phase 1A.1 Contract Erratum Closure & Phase 1B.0 Non-Strawman H2 Pilot (Honest Stop-Rule Readout)

- **Branch**: `feat/hegel-autopilot-v2` (`https://github.com/erzhu419/Assumption-Agent/tree/feat/hegel-autopilot-v2`)
- **Code Commit**: `7ae46f9263373dc221c5f06c30c9bc255401f7bf` (all code & tests; this doc committed directly on top)
- **Contract Authority**: `docs/hegel_autopilot_v2/02_stage0_frozen_contracts.md` (`stage0_contract_v2` erratum)
- **Verification**: **181 passed, 0 failed, 0 skipped** (`Python 3.10.12`, `pytest 9.0.3`, real `SUMO 1.27.1` / `libsumo 1.27.1`; all three local RESCO Cologne8 SHA-256 hashes match your Round 2 `sumo-rl` hashes!)
- **Full Pilot Ledger SHA-256 (preserved untouched)**: `06944fa6919a16fa474a890e5c3b390df35b1d833464cd63cf687d2769e66be1` (`stage1b0_h2_pilot.json`, 7.1 MB; compact summary attached as `stage1b0_summary_compact.json`)

---

## 1. Phase 1A.1 Closure Ledger (Every Round 2 P0 & P1 Closed + Locally Re-Audited)

Following your Round 2 review (`Hegel_AD_v2_R2_Review.md`), we froze `stage0_contract_v2`, implemented Phase `1A.1` across two disjoint worktrees, built Phase `1B.0`, and ran two rounds of independent `read-only` Codex `gpt-6.3-astra @ ultra` forensic audits (catching and fixing every subtle edge case before pushing):

| Round 2 Item | Implementation (`7ae46f926`) | Verified Closure |
|---|---|---|
| **P0-R2-01** *(Validation Provenance)* | `DependencyGraph` is now the single authoritative owner of `"val"` & witness provenance, bound re-evaluation, chronological `revocation_log`, and `replay()`. Both `gate.invalidate("v0")`, `gate.graph.invalidate("v0")`, and `DependencyGraph.replay(...)` agree identically. Converted logs (`list(graph.log)`) without `validations` raise `ValueError`. Rejected well-formed validation attempts record `"val"` nodes; witness invalidation revokes dependents; `Flat-Rebuild` honors validation/witness withdrawals. | Verified on BOTH Hoeffding (`32×0.491`) & Mixture (`13×0.5`) counterexamples, chronological two-withdrawal sequences (`pos` then `neg`), and the `w/6/0` behavioral rollout (`mild_brake`, `10.374 m` clearance on all paths). |
| **P0-R2-02** *(Raw Persistence, Rebuild & Rollback Qualification)* | Raw traces persist in `raw_traces` separately from derived `law/memo/cert` artifacts. Selective rebuild tracks ONLY surviving raw traces of previously live revoked certificates (accumulating across duplicate/unrelated notices; never resurrecting unrelated rejected/expired proposals!). Rollback checks surviving ancestors against irreversible `gate.baseline` and flags `policy_qualification == "degraded_fallback"` + `outstanding_obligations` when unqualified. | Verified on delay->circle `obs_1` withdrawal (`obs_2` preserved, exact `h6` provisional rebuild), ancestor rollback `degraded_fallback`, and duplicate/unrelated notice regressions. |
| **P0-R2-03** *(Domain-Separated Seeding)* | Pure-stdlib BLAKE2b `hegel_ad/seeding.py` (`derive_seed`, `episode_seeds`) used across `continual_stream()` and all Phase `1B.0` domains. Legacy 6-stream `run_stage1a_dev.py` replay explicitly documented as archived baseline protocol. | **0 collisions** across all `311,050` pilot channel seeds (`155,525` episodes, including unused validation slots) and `1,800` continual seeds. |
| **P0-R2-04** *(Prospective Gate Power)* | Prospectively registered exact permutation-invariant, finite-sample **Mixture-Supermartingale LCB** (`mixture_martingale_lcb`, fixed 10-point grid $\mathcal{U} \subset (0,1)$) with prospective attempt-budget alpha spending, exact rational alpha reciprocal (`Fraction`), and 60-digit `Decimal` conservative boundary verification (eliminating float64 false admission at `alpha=0.00625` & `max_attempts=29`, and preserving near-`-1` roots). `hoeffding_lcb` remains available as immutable constructor option. | Required zero-change sample count at $\alpha=0.00625$ drops from `> 20,000` (Hoeffding) to **`333`** (`-0.019960 >= -0.02`); exact `1.11e-16` match against direct-product verification. |
| **P0-R2-05** *(Holdout Custody)* | Contract v2 honestly distinguishes registered unexecuted holdouts (`ellipse_aniso`, `lon_priority`) from open-world blind discovery (reserved for a separate private evaluator module). | Both holdouts remain untouched and unexecuted. |
| **Shield P0** *(Finite Surrogate Scope, `-5 m/s²`, Backup Persistence)* | Scoped explicitly to finite reduced-order surrogate feasibility. Added `S0-Fixed` (`Model()`, traffic `(0, -2)`) vs `S1-Full` (16 models, traffic `(0, -2, -5)`) with isolated cache keys and separate pre-alarm calibrations. Live `Controller` retains previous certified backup and executes `backup_action(...)` on infeasibility, logging `fallback_source` (`certified_backup` vs `minimum_risk`). | Cache isolation, `-5 m/s²` coverage, and backup execution verified; seed-22 overshoot (`5.585 m`) honestly retained as finite-surrogate limitation. |
| **P1-01 – P1-04** | Split 4-tier witness counters (`full_grid`, `active_set`, `eligible_path2`, `executed_probes`); explicit `finite_noise_ambiguity` field; `social_mode_selection` separated from tire `dimensional_lift`; calibration prior explicitly disclosed. | Reproduced in `stage1a1_dev_summary.json` and `stage1b0_h2_pilot.json`. |
| **P1-05 & P1-06** *(SUMO Conformance & Blocked Departure)* | 7-entry action mask, `next_tls`, `lane_max_speed_mps`, typed `CommandReceipt`s, portable `HEGEL_SUMO_CFG` + `sumo_map_hashes()`, `valid_trial = not departure_blocked` (raising `ValueError` in `predicates()` on real Cologne8 `warmup=295`). Missing adjacent vehicle masked to exact `0.0` innovation (no `-18.99σ` phantom-car false alarm!); mismatched `duration_s` raises `ValueError` before actuation. | All 5 Stage 1A controllers complete 10-tick real Cologne8 closed-loop runs with `path1` on open road and zero corruption (`33` SUMO tests PASS; `test_fresh_rerun_byte_determinism` stays `0.34 s` with identical SHA-256). |

*(Also corrected the Round 2 brief's per-file pytest count typo: Round 2 was 24/44/21 = 89; current Round 3 suite is **33 Stage 0 + 70 Stage 1A + 20 Phase 1B.0 + 33 SUMO + 25 new Cycle 1–2 regressions = 181/181 PASS**.)*

---

## 2. Phase 1B.0 — Experiment A: Matched 5-Comparator H2 Mechanism Fixtures

All 5 non-strawman H2 comparators (`Flat-Original`, `Flat-Grouped`, `Flat-Rebuild`, `Hegel-No-Guard`, `Hegel-Full`) received identical independently certified multi-shift histories (`1, 3, 4, 5` disjoint shifts; synthetic positive admission confined strictly to Experiment A) and the identical revocation notice for the **first** support source (`obs-0`), benchmarked under unrestricted compute (`None`) and equal replay-budget deadlines (`30`, `60` transitions):

### 2.1 Replay Work & Equal-Deadline Compliance (`unrestricted / 30 / 60`, `✗` = deadline exceeded)

| History | Clean Survivors | Flat-Original | Flat-Grouped | Flat-Rebuild | Hegel-No-Guard | Hegel-Full |
|---|---:|---:|---:|---:|---:|---:|
| 1 shift | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| 3 shifts | 2 | 0 / 0 / 0 | 0 / 0 / 0 | 60 / 30✗ / 60 | 0 / 0 / 0 | 0 / 0 / 0 |
| 4 shifts | 3 | 0 / 0 / 0 | 0 / 0 / 0 | 90 / 30✗ / 60✗ | 0 / 0 / 0 | 0 / 0 / 0 |
| 5 shifts | 4 | 0 / 0 / 0 | 0 / 0 / 0 | 120 / 30✗ / 60✗ | 0 / 0 / 0 | 0 / 0 / 0 |

### 2.2 Correctness & Unrestricted Wall-Clock Latency (`ms`)

| Comparator | Corrupted Source Eliminated | Stale Certs | Clean Raw Traces Retained | Compatible Recovery | 3-Shift Latency (ms) | 5-Shift Latency (ms) |
|---|---|---:|---|---|---:|---:|
| `Flat-Original` | No | 1 | 100% | No | 0.013 | 0.013 |
| `Flat-Grouped` | No | 1 | 100% | No | 0.010 | 0.013 |
| `Flat-Rebuild` | **Yes** | 0 | 100% | When budget permits *(provisional)* | **52.555** | **95.510** |
| `Hegel-No-Guard` | **Yes** | 0 | 100% | **Yes** *(unaffected certs preserved)* | **0.057** | **0.068** |
| `Hegel-Full` | **Yes** | 0 | 100% | **Yes** *(unaffected certs preserved)* | **0.050** | **0.055** |

- **Honest Scope Qualification**: Zero-replay retention holds strictly for **independently certified branches** (`independent=True`). On ordinary **cumulative** histories where `obs-1..obs-4` causally depended on `obs-0`, our local audit verified that revoking `obs-0` revokes all 4 dependent certificates and requires `120` transitions of provisional reconstruction (just like `Flat-Rebuild`). Thus Experiment A proves a real ~**1,700×** computational & deadline advantage for **selective subgraph withdrawal on independent branches**, and ZERO autonomous efficacy advantage by itself.

---

## 3. Phase 1B.0 — Experiment B: Autonomous Dual-Shield Continual Pilot (`STOP_RULE_TRIGGERED = TRUE`)

We ran the full autonomous continual pilot with **ZERO synthetic commitments** — every comparator started empty with identical 8-witness baselines and had to earn every commitment through real closed-loop validation (`n_nom = 360`, `n_target = 160`, `max_attempts = 4`, `per_bound_alpha = 0.00625`, `bound = "mixture_martingale"`, `0` collisions across `311,050` channel seeds):

- **Execution**: `32` independent streams (`8/stratum`) under `S0-Fixed` + `16` independent streams (`4/stratum`, activated per runtime fallback) under `S1-Full` — `141,440` distinct closed-loop validation episodes, `3,000` formal admission decisions (all 3,000 independently audited), total runtime `744.79 s` on 32 CPU cores.
- **Primary Result — HONEST NULL RESULT (`STOP_RULE_TRIGGERED = TRUE` under BOTH shields!)**:

| Metric (per method-clone, all streams in denominator) | `S0-Fixed` (`N=32`) | `S1-Full` (`N=16`) |
|---|---:|---:|
| Formal commit attempts (`sham/irrel` \| `timely/delayed`) | `81` \| `75` | `48` \| `46` |
| **Formal commitments accepted** | **0** | **0** |
| **Different executed actions (`Hegel-Full` vs any `Flat`)** | **0** | **0** |
| **$\Delta_{\text{withdraw}}$ [95% paired stream bootstrap CI]** (all 4 Flat contrasts) | **`0.0 [0.0, 0.0]`** | **`0.0 [0.0, 0.0]`** |
| All-stream utility (`sham / timely / delayed / irrelevant`) | `0.821796` | `0.725521` |
| Return-to-nominal utility (`28` / `14` streams) | `0.827104` | `0.724828` |
| First-2-post-notice utility | `0.809428` | `0.719985` |
| Contacts / Road departures | **`6` / `1`** | **`0` / `0`** *(upper95 = 17.07%)* |
| Shield overrides / Infeasible ticks | `32` / `15` | `776` / `704` |
| Full-grid / Active-set / Eligible-Path-2 / Executed-Probe ticks | `3,314` / `0` / `0` / `0` | `94` / `0` / `0` / `0` |
| **`stop_rule_triggered`** | **`TRUE`** | **`TRUE`** |

**Per your Round 2 stop rule, we immediately halt autonomous H2 efficacy claims and preserve this honest null result untouched.**

---

## 4. Verified Code-Fact Root-Cause Diagnosis of Experiment B's Zero Admissions

Our independent `read-only` Codex forensic audit verified **three concrete structural mechanisms** explaining why `formal_commits_accepted == 0`:

1. **Root Cause 1 — `S0-Fixed` Anti-Nominal `10%/90%` Episode-Start Prior vs Strict `clearance_tier_3` (`2.5 m`) Witness Bit**:
   - Out of `75` timely `Hegel-Full` attempts under `S0-Fixed`, **`11` passed `target_lcb > 0.01`** (up to `+0.0689`), and **`10` of those `11` ALSO passed 360-episode nominal non-inferiority** (with `nominal_lcb = +0.034..+0.041` — actually *improving* nominal utility while preserving 100% of contacts, drivable area, `clearance >= 0.5 m`, `clearance >= 1.5 m`, and `TTC >= 1.5 s`!).
   - ALL `10` failed **solely** on nominal witness `clearance_tier_3` (`>= 2.5 m`, 28 losses) and `ttc_tier_2` (`>= 2.5 s`, 4 losses)!
   - **Code-Fact Proof (Post-Hoc Sensitivity Check by Independent Audit — NOT Used to Alter Results)**: `baselines.py:283` initializes every new episode with **10% prior on `nominal` and 90% on shifted hypotheses**! On ticks 0–4 of a 100% nominal witness (identical prefix to `aggressive_cutin`), the candidate acts on the 90% shifted prior and performs an early pass, dropping passing clearance slightly below `2.5 m`!
   - Rerunning those exact 11 candidates in memory with a **90% nominal-anchored initial prior** eliminated witness losses on 6/11 attempts, and **4 isolated attempts passed ALL THREE gate checks simultaneously** (`nominal_lcb`, `target_lcb`, AND all 8 witnesses!):

   | Stream / Slot | Nominal LCB (90% nom prior) | Target LCB (90% nom prior) | Passes All 3 Checks? |
   |---|---:|---:|:---:|
   | `10 / support/2` | `-0.006779` | **`+0.047697`** | **Yes** |
   | `10 / support/12` | `-0.006625` | **`+0.029935`** | **Yes** |
   | `13 / support/12` | `-0.001185` | **`+0.023391`** | **Yes** |
   | `23 / support/8` | `-0.017081` | **`+0.011885`** | **Yes** |

   *(Strictly labeled post-hoc sensitivity evidence — NOT a valid efficacy test without prospective registration on fresh streams!)*

2. **Root Cause 2 — Injected Corruption (`a_meas + 0.10`) Never Entered Retained Evidence (`0/48` Eligible Sources)**:
   - The `a_meas + 0.10 m/s²` (`4.3σ`) corruption was below `sensor_anomaly()`'s `5σ` threshold YET rejected all 16 physical models in `GRID` -> `100%` (`48/48`) diagnosed as `unexplained` and discarded before entering `raw_traces`!
   - Therefore the eligible withdrawal denominator in Experiment B was **literally `0`**, leaving autonomous source-removal correctness undefined and notice-triggered replay work `0` for every comparator. (Removing the offset restored grid compatibility on `46/48` traces.)

3. **Root Cause 3 — `S1-Full` (`16` Models × `-5 m/s²` Braking) Collapses the Feasible Set**:
   - Under `S1-Full`, all `46` timely attempts passed nominal non-inferiority and witnesses, yet **all `46` failed target gain** (`best target_lcb = -0.0408`, largest mean gain `+0.00029`, only `106/7,360` target utilities differed!).
   - Cross-checking the `704` scored infeasible packets across shield envelopes proved the exact cause:
     - Nominal + `(0, -2)` -> `0` infeasible ticks
     - Nominal + `(0, -2, -5)` -> `0` infeasible ticks
     - Full 16-model + `(0, -2)` -> `113` infeasible ticks
     - Full 16-model + `(0, -2, -5)` -> **`704` infeasible ticks**!
   - Meanwhile `S0-Fixed` had `6` contacts and `1` road departure because its `(0, -2)` braking bound excludes `-5 m/s²` plant emergency braking — showing a real safety-vs-adaptability trade-off! Note that **`Nominal + (0, -2, -5)`** had **`0` infeasible ticks** on those 704 packets while covering full plant emergency braking!

---

## 5. Decisive Strategic Questions for `6.3 Astra Pro` Max

1. **Q1 — Stage 1A (`1A.1`) Formal Freeze Sign-Off**:
   - With `P0-R2-01..05`, Shield P0, `P1-01..06`, and all local Round 3 audit findings (`P0-01`, `P0-A/B`, `P1-01..04`, `P1-A/B`, `P2`) closed and **181/181 pytest PASS** (including real `SUMO 1.27.1` cross-backend 5-controller closed loop), is **Stage 1A now PASS / GO to freeze** as our verified foundation?
2. **Q2 — Strategic Crossroads After Phase `1B.0` Stop-Rule Trigger**:
   We see two clean, scientifically honest paths forward — which do you authorize (or both in sequence)?
   - **Option A — Accept the Null Autonomous H2 Efficacy Result & Pivot Directly to Stage 1B.2 (H1 + EvoAD-Adapted + Residual-NN-MPC + SUMO Native Shift)**:
     - Narrow our H2 claim strictly to **Experiment A's proven provenance-integrity & ~1,700× selective-withdrawal computational efficiency** (plus honest reporting of Experiment B's null autonomous H2 utility result!).
     - Immediately build Phase `1B.2`: $P_0$-only 5-head neural trajectory planner + **H1** (split-conformal realized kinematic innovation vs inter-head neural disagreement — still completely untested!) + **`EvoAD-Adapted`** (with dedicated same-scene Retry positive control vs unseen Transfer!) + **`Residual-NN-MPC`** + 5 ablations + Phase `1B.4` SUMO native-shift Dev benchmark!
   - **Option B — One Prospectively Registered Phase `1B.0b` Fresh-Stream H2 Re-Test (BEFORE Closing H2), Fixing ONLY the 3 Pre-Identified Structural Defects (ZERO Gate Weakening!)**:
     1. Replace the buggy `10%/90%` anti-nominal episode-start prior (`baselines.py:283`) with a **nominal-anchored `90%/10%` prior** (justified from first principles: nominal operation is the default prior until innovation evidence shifts posterior mass!).
     2. Use **`S0-Emergency` (`Model()`, traffic braking `(0, -2, -5)`)** as primary `S0-Fixed` shield — covering full plant `-5 m/s²` braking (addressing `S0-Fixed`'s 6 contacts!) while preserving `0` infeasible-tick collapse!
     3. Use a **plausible-model-fit corruption** (e.g., transient miscalibrated actuator/wheel-speed gain or misattributed sensor scale that genuinely fits an alternative hypothesis in `GRID` and enters retained evidence!) on a **fresh, disjoint 32-stream seed split (`split="h2-v2"`)**, keeping the exact same `mixture_martingale_lcb` + 8-witness gate unchanged!
     - If `1B.0b` STILL produces zero autonomous `Hegel` vs `Flat-Rebuild` utility gain, close autonomous H2 efficacy permanently and pivot immediately to `1B.2`!
3. **Q3 — Execution Order & Gate Authorization**:
   - Confirm exact GO/NO-GO for the next Round (Round 4): `1B.0b` vs direct `1B.2` (H1 5-head neural + `EvoAD-Adapted` Retry/Transfer + `Residual-NN-MPC`) + `1B.1` (`sensor_cal`) + `1B.4` (SUMO native-shift Dev), keeping `1B.3` (LLM) and `1C/2` (Confirmation) strictly on HOLD until cleared.

Please deliver a crisp, direct verdict (**Stage 1A Verdict**, **P0/P1 remaining if any**, and explicit ruling on **Q1–Q3**).
