# Turn-3 Architectural Upgrade Dossier (V4): Restoring the Offline-to-Online Hegel Contingency Tree (`T_0 -> T_1 -> ... -> T_K`)

> **Thread Context**: Direct Turn-3 continuation on canonical thread `hazard-contingency-carla-code-gpt` (`6.3 Astra Pro Max`), building directly on Turn 1 (83 KB), Turn 2 (`APPROVE_DAY1_DAY2_IMPLEMENTATION_WITH_REVISED_CONTRACTS`, 72 KB), and our verified live codebase on `feat/hazard-contingency-carla`.
> **Mandate**: Constructive, breakthrough-oriented engineering & scientific audit. Identify real blind spots, anti-leakage pitfalls, and kill-arguments while helping us make the **Offline-to-Online Hegel Contingency Tree** work cleanly on CARLA 0.9.15 + Bench2Drive + Bilibili (`https://space.bilibili.com/539418077?spm_id_from=333.337.0.0`). Respond strictly in **English**.

---

## 1. Verified Implementation & Live Smoke Status on `feat/hazard-contingency-carla`

All Day-1, Day-2, Gate 0A, Gate 0B, and Track N (`VAD`) primitives approved in Turn 2 have been built, audited (`18/18` Tier-L Codex `gpt-6.3-astra @ ultra` P0s closed), and verified:

- **Repository & Branch**: `https://github.com/erzhu419/Assumption-Agent/tree/feat/hazard-contingency-carla` (0 bytes diff outside `Hegel Machine/{src,tests,scripts,docs}/hegel_contingency/` verified via `check_freeze.py` against sealed V1 parent `516823d672d61e7826fe8b6e9247c83d1c335c98`).
- **Automated Test Suite**: **`239/239` unit tests PASS** (`check_freeze.py` PASS; `226/226` verified on remote Python 3.11 with real `ffmpeg/ffprobe`; `27/27` Track N `VAD` parity tests verified on native Python 3.8.20 `carla_b2d` matching Bench2DriveZoo `vad_b2d_agent.py` + `pid_controller.py`).
- **Live CARLA 0.9.15 Hardened `F01–F08`**: **`8/8` PASS** on `Town10HD_Opt` (`DAY1_CARLA_8FIXTURES_RECEIPT.md`), boundary kernel `p99 = 1.625 ms < 2.0 ms`, full `G6` plan `p99 = 2.116 ms < 5.0 ms` (0 deadline misses), `AdditionalMaps_0.9.15` extracted.
- **Sealed Firewalled DEV12 Roots (`dev12_roots.json`, `sha256 = 32afc6f9d62b9c90...`)**: Pure-CPU `.xodr` OpenDRIVE discovery across 4 crash-free maps (`Town06, Town15, Town12, Town13` — `Town11` excluded due to UE4 `Signal 11`; small towns `Town01–05/07/10HD` have 0 corridors `>= 150 m` from official routes), yielding **12 disjoint paved multi-lane roots** (`>= 150.0 m` clearance from all 220 official + val Bench2Drive routes; 3 roots per mechanism across `occ_ped_dart`, `adj_cut_in`, `lead_hard_brake`, `occ_cross_emerg`).
- **Bilibili Gate 0A Real-Data Matching & Decoder Optimization**:
  - Strict causal `0.5 s` opportunity grid + `N2` matching (`caliper = 0.35 s`, reuse cap `<= 2`, exact `clip_id` BVID resolution) yielded **`5,762` matched pairs (`11,524` windows; `4,694 train / 532 dev / 536 holdout`)** and **PASSED `Position-only AUROC <= 0.55`**.
  - Just merged exact PTS-verified (`<= 4 ms` tolerance, `max_pixel_diff = 0` verified on real MP4 `0330_BV1Pb4y197kN.mp4`, automatic sequential fallback) keyframe-seek + 6-thread bounded prefetch (`run_bilibili_gate0a.py`), cutting full YOLO extraction from ~14 h to ~10 min.
- **First Live `Town06` Gate 0B Smoke Diagnosis (Just Fixed & Merged)**:
  - Live `Town06` rollout caught 4 concrete sim-to-execution gaps — all 4 now fixed with regression tests:
    1. `Town06` `30 km/h` (`8.33 m/s`) speed limit vs `13.0 m/s` launch caused `B0` tick-0 phantom braking (`brake = 0.27`), prematurely firing the rear follower's `1.3 s` delay timer -> fixed via `Episode.min_speed_limit_mps = 13.0` on DEV12 while keeping `_Episode.observe is fixtures.Episode.observe`.
    2. Parked adjacent van (`lateral_m = +3.5 m`) entering `visible_side_tracks` tripped `_side_clear` on `+1e-5` lane-keeping micro-steer (`side_blocked` for 193 ticks) -> fixed via steering-delta (`proposed.steer - base_plan.steer`) deadband check.
    3. Post-reveal emergency braking gap: `G6`/`B5` saw the darting pedestrian at `k = 33` (`lateral_m = +2.4 m`), yet waited 12 ticks (`0.60 s`) for `TrackSPlanner`'s `|lateral_m| <= 2.0` threshold -> fixed via purely causal `_imminent_visible_threat()` post-reveal full braking (`brake = 1.0`) matching `lattice.py`'s assumption (zero activation on benign `N`/`R` occluder-only frames).
    4. UE4 `Signal 11` after ~34 repeated `sensor.camera.depth` spawn/destroys -> fixed via per-server `(town, root_id)` caching of `verify_corridor_transparent_triggers()` cleared on every map change.

---

## 2. The Missing Architectural Soul: Why Current V3 Needs to Become a True Offline-to-Online Hegel Contingency Tree

Honest code-level reflection by the PI identified a **major structural gap** between our original *Hegel Machine* conception (`md/Discuss_with_supervisor_self_drive.md` + `ORIGIN_GENESIS.md`) and the current Turn-2 implementation:

1. **Current V3 flattened the Hegel Tree into a single-layer formula**:
   - Currently, Bilibili wild crash videos ONLY train a flat scalar risk-score classifier (`B3ResidualModel`: $p(\text{peak in 2 s})$).
   - "How to operate more safely" is 100% hard-coded in advance inside `lattice.py` (fixed 24-contract grid + fixed analytical formula).
   - `conflict.py` (`detect_joint_conflict` + `rank_predicate_splits`) only runs as a **passive post-hoc offline diagnostic** in `aggregate_jsonl()` — it never recursively splits tree nodes, never invokes residual hypothesis synthesis, and never feeds back into `contingency_arms.py`!
   - `guard.py` (`RegularizedKnowledgeGuard`) currently defaults to 2 hand-specified flat ellipsoids (`occluded`, `visible`) instead of per-leaf certified support domains of an evolving tree.

2. **What We ALREADY Have on Disk in Bilibili (`g5a_triage_full` + `g5b_geom_v1`) to Initialize `T_0`**:
   - Beyond raw MP4s, `g5a_triage_full` + `g5b_geom_v1` across `1,334` episodes already contain structured crash-process decompositions:
     - `1b.jsonl`: `scene_mechanism` (`1`: same-lane lead brake / rear-end `[259]`, `2`: adjacent-lane cut-in / sideswipe `[148]`, `3`: intersection cross `[133]`, `4`: oncoming `[26]`, `5`: pedestrian crossing `[130]`, `6`: two-wheeler/e-bike `[354]`, `7`: single-vehicle loss of control `[1,095]`), `partial` (occlusion/truncation bit), `actors` (`[{label_zh, partial}]`), and `observed_event_summary_zh` (visible pre-crash action narrative);
     - `ground.jsonl`: grounded `t_pre` vs `t_critical` object boxes with `label`, `occluder`, `truck_side`, `crop_left/right`, and `contact_type`;
     - Gate 0A `causal_dets.jsonl`: exact 16-frame `10 Hz` causal locus histories + `B3-residual` temporal model.

---

## 3. Proposed V4 Upgrade: Offline-to-Online Hegel Contingency Tree (`T_0 -> T_1 -> ... -> T_K`, Scheme A)

We keep **100% of our verified Turn-2 modules** (`locus_features.py`, `boundary.py`, `lattice.py`, `triggers.py`, `conflict.py`, `guard.py`, `certification.py`, `track_s.py`, `track_n_vad.py`, `firewall.py`) as the **verified physical primitives, execution leaves, conflict engine, and Aufhebung release gate**, and restore the true **Offline-to-Online Hegel Tree** on top of them:

```text
[PHASE 1: OFFLINE HEGEL PRIOR TREE SYNTHESIS — Bilibili train-split -> T_0]
  Input (STRICTLY Bilibili train-split only; ZERO CARLA / Bench2Drive leakage):
    - Structured G5a/G5b crash-process decompositions (t_pre -> t_critical narratives,
      scene_mechanism, occluder/truck_side grounding, partial visibility)
    - Gate 0A 16-frame causal locus features & B3-residual temporal precursor scores
  Synthesizer (Offline LLM/VLM — Scheme A):
    - Root Node = Frozen Base Planner B0 ("normal traffic assumptions")
    - Level-1 Precursor Branches = recurring real-world hazard regimes induced from
      Bilibili crash clusters (observable front-channel predicate + temporal prior)
    - Initial Leaf Hypotheses H_0(leaf) = qualitative/parameterized defensive action
      proposals ("how to operate more safely", mapped into our Verified Action DSL)
      + explicit `suspected_conflict_axes` (human-like "mental caveats": e.g.
      close rear follower, occupied adjacent side lane, far benign lookalike)
    - Every leaf in T_0 is explicitly tagged `status = UNVERIFIED_OFFLINE_PRIOR`
      (offline front-only video NEVER certifies 360° metric control!)

                                 │
                                 ▼  Deploy T_0 into closed-loop CARLA 0.9.15 DEV

[PHASE 2: ONLINE HEGEL RESIDUAL & CONFLICT SUBLATION — T_0 -> T_1 -> ... -> T_K]
  For iteration k = 0, 1, ..., K-1 on DEV-Discover roots (E, N, R, E_R, T):
    1. Paired Closed-Loop Rollout of T_k vs B0 (generating exact causal traces,
       raw collisions, rear gaps, VoP curves, and active leaf IDs).
    2. Residual & Conflict Diagnosis (THE REAL HEGEL ENGINE):
       - Type A Residual (Missed Rescue / Under-Action, like our real Town06 smoke!):
         B0 crashed AND active leaf in T_k still crashed ->
         Scheme A LLM Proposer reads structured failure trace summary (launch/reveal/
         brake timing, velocity/lateral clearance, contact impulse) and proposes a
         leaf revision strictly within the Verified Action DSL (e.g., stronger dv,
         lateral offset away from occluder, post-reveal emergency takeover, tighter
         entry threshold).
       - Type B Residual (Joint Conflict / Harm / Conservatism):
         `conflict.py:detect_joint_conflict()` proves empty policy intersection or
         excess minimax regret among worlds landing in the same leaf (e.g., E needs
         strong braking while R gets rear-ended, or N suffers benign burden) ->
         Scheme A LLM Proposer (grounded on `conflict.py:rank_predicate_splits()`
         and conflict witness summaries) proposes SPLITTING the conflicting leaf on
         an online-observable 360° / boundary predicate from the Verified Predicate DSL:
           * Rear stopping-tail margin (`boundary.py`: `min_rear_gap(q, tail) >= b`)
           * Urgency / steepest boundary gradient (`lattice.py`: `VoP_d > gamma_D`)
           * Side clearance (`side_clear(lat)`)
           * Temporal locus dynamics (`locus_features.py`)
         and assigns differentiated child leaf maneuvers (e.g., clear-rear -> brake+shift;
         tight-rear -> pure lateral/fallback; low-VoP benign -> stay B0).
    3. Leaf Support Binding (`guard.py`) + Aufhebung Gate (`certification.py`):
       - Fit regularized Mahalanobis support (`fit_regularized_support`) per leaf
         using DEV-Discover roots ONLY.
       - Run paired non-regression check (`certify_composed_policy`) on held-out
         DEV-Certify roots across all 5 regimes (E, N, R, E_R, T):
           * ACCEPT `T_k -> T_{k+1}` ONLY if residual failures or harms strictly drop
             without regressing previously certified leaves/regimes (strict Aufhebung).
           * REJECT otherwise and archive the counterexample in the falsified ledger!
    4. Frozen Runtime Deployment (`T_K` at 20 Hz, < 2 ms, ZERO LLM at inference):
       - Deterministic traversal of frozen JSON `hegel_tree_tk.json` -> unique leaf ->
         leaf `KnowledgeGuard` + `lattice.py` contract + `RecoveryStateMachine` ->
         cryptographic Tree-Path Proof Certificate (`root -> branch -> splits -> leaf`).
```

### Key New Scientific Payoffs & Controlled Comparisons
1. **Direct Offline-to-Online Pareto Evolution Curve (`T_0 -> T_1 -> ... -> T_K`)**: Empirically shows what wild Bilibili videos alone already initialize (`T_0` rescues `E` but incurs `R`/`N` conflicts due to missing 360° signals) and how each online Hegel residual repair / conflict split monotonically pushes the safety frontier outward.
2. **Sharp Isolation of Real-Video Tree Initialization (`T_0^video -> T_K` vs `T_0^empty -> T_K`)**: Compares identical Online Hegel Refinement starting from Bilibili-initialized `T_0^video` vs. starting from scratch (`T_0^empty` = single `B0` root, CARLA-only!) vs. flat `G6` (no tree) vs. `Bretrieval` (`Adversa-Plan`) vs. `Bsim` (`VLAAD`).

---

## 4. Five Focused Turn-3 Stress-Test Questions for `6.3 Astra Pro Max`

Please diagnose blind spots, kill-arguments, and give concrete, executable contracts for:

1. **Strict Anti-Leakage & Genuine Value of `T_0^video` vs `T_0^empty` (Online-Only) and Flat `G6`**:
   - How do we construct `T_0^video` purely from Bilibili `G5a/G5b` train-split crash decompositions so that reviewers cannot accuse us of "secretly hand-authoring CARLA's 4 scenario rules into `T_0`"?
   - What concrete measurable advantages (sample efficiency in online rounds `K`, unseen mechanism transfer on official Bench2Drive 220 & `Halos-366`, or lower conflict count) should we pre-register to test whether `T_0^video -> T_K` genuinely beats both `T_0^empty -> T_K` and flat `G6`?
2. **Exact Minimal Verified DSL Grammar for Scheme A (LLM Proposer + Deterministic 20 Hz Execution)**:
   - Please specify the tightest, cleanest JSON schema & Verified DSL (`PredicateExpr` + `LeafActionSpec` + `TreeRevisionPatch`) so the offline/online LLM Proposer has genuine expressive power to propose novel splits and maneuver repairs from real residual traces, while guaranteeing (a) 100% deterministic `< 2 ms` 20 Hz runtime execution with ZERO LLM at inference, (b) zero malformed/unsafe proposals, and (c) full cryptographic `PolicySeal` hashability of `hegel_tree_tk.json`.
3. **DEV-Discover vs DEV-Certify Split & Anti-Overfitting Across $K$ Tree Iterations**:
   - Currently we have 12 sealed firewalled DEV roots across `Town06/15/12/13` (out of 29 discovered firewalled corridors; and we can expand to 24 firewalled DEV roots across those same 4 maps while keeping Official Bench2Drive 220 + val + `Halos-366` 100% sealed!).
   - How should we partition DEV roots into `DEV-Discover` vs `DEV-Certify` (e.g., 12 discover / 12 certify, or 16 / 12 from the 29 corridors), cap tree depth / branching / rounds $K$, and handle adaptive multiple-testing across `T_0 -> T_K` so `T_K` does not overfit DEV before touching Official Bench2Drive 220 + `Track N (VAD)`?
4. **Clean Integration of Gate 0A `B3-Residual` Temporal Prior Into `T_0` Branches**:
   - Should Level-1 branches of `T_0` share the single trained `b3-residual/1` model (with branch-specific observable precursor predicates + per-branch thresholds refined online), or fit mechanism-conditioned residual heads? What is the exact clean fallback/honest framing if Gate 0A's empirical temporal lift on Bilibili is modest vs. strong?
5. **Immediate Parallel Execution Sanity Check**:
   - While you review this Turn-3 dossier, we are running in parallel on `jtl110gpu2`:
     - GPU 1: Accelerated full real-data Gate 0A (`5,762` matched Bilibili pairs -> `b3_residual_model.json`, all 10 placebo probes, exact empirical HUD survival count);
     - GPU 0: Fast 4-mechanism live CARLA 0.9.15 verification smoke (`roots 0,1,2,3` across `Town06/15/12/13` on our newly fixed controller) to validate live rescues/harms and capture real residual trajectories.
   - Please confirm whether any extra telemetry field should be logged in our CARLA JSONL shards right now so they directly feed `T_0 -> T_K` residual & conflict diagnosis with zero re-collection!
