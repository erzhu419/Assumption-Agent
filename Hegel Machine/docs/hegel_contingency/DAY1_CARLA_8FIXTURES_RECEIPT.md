# Stream 2 Live CARLA 0.9.15 Integrity Fixture Receipt (`Gate D1-C & D2-B: 8/8 PASS`)

**Host:** `jtl110gpu2` (RTX 3080 Ti GPU0, `-RenderOffScreen -nosound -graphicsadapter=0 -carla-rpc-port=20000 -quality-level=Low`)
**Simulator:** `CARLA 0.9.15` (`Town01`, `fixed_delta_seconds = 0.05` / `20 Hz`, `seed = 419`)
**Process Isolation Verified:**
- **Evaluator Process:** Python 3.8.20 (`carla_b2d`, `carla==0.9.15`) owning `carla.World`, `CollisionLog`, line-of-sight `cast_ray`, and per-frame world snapshots;
- **Planner/Policy Worker Process:** Isolated Python 3.11 (`crash_media_det`, launched via `python3 -I -B -u track_s_worker.py` so `PYTHONPATH` and any `carla` egg are physically stripped) communicating strictly via canonical JSON-lines `hc-ipc/1`.
**Raw Receipt Path on Host:** `/mnt/data/erzhu419/carla_bench2drive/live_carla_8fixtures_report.json`

---

## 1. Live 8/8 Acceptance Table (`all_passed = True`, `30 s` wall-clock)

| ID | Fixture | Live CARLA 0.9.15 Result | Status |
| :---: | --- | --- | :---: |
| **F01** | Stationary ego (`0.0 m/s`) rear strike + 2-pair front/rear chain | `rear_frame = 53946`, `front_frame = 53959`, `pre_impact_speed_mps = 0.0 < 0.1` (`would_drop = True` under Bench2Drive's `CollisionTest` filter, proving raw `CollisionLog` is mandatory!) | **PASS** |
| **F02** | Disabled wrapper equivalence (`base` vs `disabled_wrapper`, 40 ticks) | `max_pose_error_m = 0.0` (exact bitwise identity of applied controls, `controller_memory_digest`, and ego trajectory across all 40 ticks) | **PASS** |
| **F03** | Suffix & terminal metadata mutation invariance | `identical_prefix_ticks = 25` bitwise identical prior to suffix actor spawn & metadata change | **PASS** |
| **F04** | Rear/side traffic substitution (`clear` vs `8 m` tailgater) | `front_prior_score = 0.7346310372091545` (exact IEEE-754 hex match), while `rear_min_gap_m = -9.987 m` flips `rear_feasible` (`True -> False`) and binds rear veto | **PASS** |
| **F05** | Hidden occluded pedestrian present vs absent twin (behind Sprinter van) | `identical_prefix_ticks = 24`, `first_los_frame = 54375`; positive full-van occlusion proof across hidden prefix, zero pre-reveal divergence | **PASS** |
| **F06** | Native ego-distance (`< 22 m`) vs exogenous fixed-world-time (`t = 1.5 s`) onset twin | Full monotone timelines logged (`construction -> origin -> launch -> first_los -> first_actuation -> clearance`), `skipped = False`, `timeout = False` for both clocks | **PASS** |
| **F07** | Live TrafficManager follower brake-pulse calibration (`brake = 0.65`) | Measured `reaction_ticks = 5` (`rho_f_est = 0.25 s`), peak `b_f_est = 22.87 m/s^2`, zero contact | **PASS** |
| **F08** | Live delayed rear-impact rejection (`10 m` tight vs `35 m` loose follower) | Tight: `rear_feasible = False`, sharp brake vetoed (`brake = 0.20`), `measured_min_gap = 9.50 m` (0 crash); Loose: `rear_feasible = True`, preventive brake executed (`brake = 1.0`), `measured_min_gap = 20.51 m` (0 crash) | **PASS** |

---

## 2. Three Live CARLA 0.9.15 Engine Traps Caught & Fixed on Day 1

1. **Async `apply_control()` 1-Tick RPC Lag (Fixed via `apply_batch_sync`)**: Individual `vehicle.apply_control()` RPCs in CARLA 0.9.15 can land 1 tick late depending on timing, causing non-deterministic `F02` drift and delayed `F07`/`F08` feedback reads. Switching all vehicle commands to synchronous `client.apply_batch_sync([ApplyVehicleControl(...)], do_tick=True)` eliminated the lag completely (`F02 max_pose_error_m = 0.0`).
2. **Invisible `CityObjectLabel.NONE` Trigger Volumes in `world.cast_ray()`**: CARLA 0.9.15 `cast_ray` returns non-solid trigger/nav volumes tagged `NONE` in front of real vehicles and pedestrians. Filtering `[p for p in points if str(p.label) != "NONE"]` and extending silhouette rays `+0.35 m` past target centers restored true physical line-of-sight occlusion (`F03`, `F05`, `F06` all PASS).
3. **UE4 PhysX Static Wheel-Sleep Clamp on Stationary Braking Ego**: Holding a stationary ego with `hand_brake=True` or `brake > 0` pins it under PhysX static clamp even under a `78.7 kN·s` truck rear impact; switching `F01` ego to neutral coast (`brake=0.0, hand_brake=False`, still `0.000 m/s < 0.1 m/s` on flat `Town01`) reproduces the true 2-pair chain collision cleanly.
