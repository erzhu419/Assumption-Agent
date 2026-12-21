# Stream 2 Live CARLA 0.9.15 Integrity Fixture Receipt (`Gate D1-C & D2-B: 8/8 PASS — Post-Tier-L Hardened`)

**Host:** `jtl110gpu2` (RTX 3080 Ti GPU0, `-RenderOffScreen -nosound -graphicsadapter=0 -carla-rpc-port=20000 -quality-level=Low`)
**Simulator:** `CARLA 0.9.15` (`Town10HD_Opt`, `fixed_delta_seconds = 0.05` / `20 Hz`, `seeds = 419, 420`)
**Process Isolation Verified:**
- **Evaluator Process:** Python 3.8.20 (`carla_b2d`, `carla==0.9.15`) owning `carla.World`, `CollisionLog`, semantic line-of-sight `cast_ray`, evaluator-side pre-transmission `validate_step`, and per-frame world snapshots;
- **Planner/Policy Worker Process:** Isolated Python 3.11 (`crash_media_det`, launched via `python3 -I -B -u track_s_worker.py` with a sanitized minimal `env` stripping `PYTHONPATH`/`PYTHONHOME`) communicating strictly via canonical JSON-lines `hc-ipc/1`.
**Raw Receipt Path on Host:** `/mnt/data/erzhu419/carla_bench2drive/live_carla_8fixtures_report.json`
**Unit Tests on Host (`jtl110gpu2`, including real `ffmpeg/ffprobe`):** **`132/132` PASS (`0` skipped, `5.240 s`)**

---

## 1. Live 8/8 Hardened Acceptance Table (`all_passed = True`, Exit Code `0`)

| ID | Fixture | Live CARLA 0.9.15 (`Town10HD_Opt`) Result | Status |
| :---: | --- | --- | :---: |
| **F01** | Stationary ego (`0.0 m/s`) rear strike + 2-pair front/rear chain | `rear_frame = 9142`, `front_frame = 9155`, `pre_impact_speed_mps = 0.0` (`stopped_before_impact = True`, `contact_frame_speed_mps = 2.683 m/s`, `official_filter_outcome = "unobserved"` — independent raw `CollisionLog` captures both distinct pairs) | **PASS** |
| **F02** | Disabled wrapper equivalence across **repeated full world reloads** (`seeds = 419, 420`, 40 ticks each) | `max_pose_error_m = 0.0` on BOTH reloaded seeds (`419` and `420`), identical `collision_sequence = []`, bitwise identical applied controls & `controller_memory_digest` | **PASS** |
| **F03** | Suffix & terminal metadata mutation invariance | `identical_prefix_ticks = 25` bitwise identical prior to suffix actor spawn & metadata change | **PASS** |
| **F04** | Rear/side traffic substitution (`clear` vs `8 m` tailgater) | `front_prior_score = 0.7346535010229095` (exact IEEE-754 hex match), while `rear_min_gap_m = -9.987 m` flips `rear_feasible` (`True -> False`) and binds rear veto | **PASS** |
| **F05** | Hidden occluded pedestrian present vs absent twin (strict semantic labels, vehicle-only mirror margin, **zero post-tick-10 relaxation**) | `identical_prefix_ticks = 27`, `first_los_frame = 9730`; ALL 7 silhouette rays prove full-van `'Truck'` occlusion across ALL 27 pre-reveal ticks, followed by genuine `'Pedestrians'` hit on reveal; third-party `NONE` blockers retained & all `raw_hits` logged | **PASS** |
| **F06** | Native ego-distance (`< 22 m`) vs exogenous fixed-world-time (`t = 1.5 s`) onset twin | Full monotone timelines logged (`construction -> origin -> launch -> first_los -> first_actuation -> clearance`), `skipped = False`, `timeout = False` for both clocks | **PASS** |
| **F07** | Live TrafficManager follower brake-pulse calibration (`brake = 0.65`, separated brake vs decel onset) | `brake_onset_tick = 3` (`rho_f_brake_est = 0.20 s`), `decel_onset_tick = 4` (`rho_f_decel_est = 0.25 s`), peak `b_f_est = 26.84 m/s^2`, zero contact | **PASS** |
| **F08** | Live full-horizon stopping-tail calibration (**`+8.555 m @ 2 s -> -1.817 m @ 4.1 s`** tight `18 m` vs `+15.183 m` loose `35 m`) | Both arms calibrated to `ego = (13 m/s, 6 m/s^2, 0.3 s)`, `follower = (14 m/s, 5 m/s^2, 1.3 s)` (`follower_brake_tick = 26` exact, `follower_mean_decel = 4.980 m/s^2`, `max_speed_error = 0.058 m/s`). Tight arm (`+8.555 m @ 2 s` passes truncated 2 s verifier!) vetoed by full-horizon verifier (`-1.817 m`); loose arm (`+15.183 m`) executes `applied_brake = 1.0` (`measured_min_gap = 19.03 m`, 0 crash) | **PASS** |

---

## 2. Four Live CARLA 0.9.15 Engine Behaviors Verified & Handled

1. **Async `apply_control()` 1-Tick RPC Lag -> Synchronous `apply_batch_sync(..., do_tick=True)`**: Eliminates 1-tick control lag and non-determinism (`F02 max_pose_error_m = 0.0`).
2. **Synchronous `reload_world(False)` UE4 `SIGSEGV` -> `reload_world(True)` Before Synchronous Settings**: Prevents CARLA 0.9.15 UE4 crash during repeated world reloads (`F02` passes across both seeds `419` and `420`).
3. **`world.cast_ray()` `CityObjectLabel.NONE` Self-Colliders vs Third-Party Blockers**: CARLA 0.9.15 emits `NONE` returns on `ego`'s own camera mount (`0–4 cm`) and a walker's own UE4 `CapsuleComponent` (`~5 cm` ahead of its `'Pedestrians'` mesh). Skipping `NONE` only outside third-party spawned actors (`a.id not in (ego.id, actor.id)`) while preserving all `raw_hits` and requiring `compatible_label` (`Pedestrians` / vehicle classes) keeps third-party untagged blockers opaque without false self-occlusion (`F05`, `F06`, `F08` all PASS).
4. **UE4 PhysX Static Wheel-Sleep Clamp on Stationary Braking Ego**: Holding `F01` ego in neutral coast (`brake=0.0, hand_brake=False`, still `0.000 m/s < 0.1 m/s` on flat road) allows genuine two-pair chain collision upon truck rear impact.
