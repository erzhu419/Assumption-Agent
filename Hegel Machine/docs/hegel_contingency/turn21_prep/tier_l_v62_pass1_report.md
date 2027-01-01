# Verdict — `FAIL_P0`

**2 P0 findings, 2 P1 findings, 2 P2 findings.**

Audited the ten requested files on `feat/hazard-contingency-v6-urban`, HEAD `e6b64dbe1`, including all five untracked files. Both blocking findings reproduced through the production VAD `run_step` path using Python 3.8 and native CARLA 0.9.15 `VehicleControl` objects with replayed observations.

## P0 — Blocking findings

### P0-01 — Geometric commitment can miss an occupied crossing

**Evidence:** `crossing_clearance.py:120–128,225–241`; `preparation_value.py:678–691,964–976`.

The half-cell midpoint approximation can move crossing entry beyond the stopping distance. The controller then skips all three non-blocking constraints.

Reproduced with ego speed 8.04 m/s, a straight 30 m VAD trajectory, a stationary van at `(5,4)`, and a crossing vehicle at `(13.07,-31.2)` moving at `(0,12)` m/s.

| Measurement | Result |
|---|---:|
| Actual geometric entry | 9.670 m |
| Inflated entry | 9.520 m |
| Stopping distance | 9.705 m |
| Computed crossing entry | 9.750 m |
| Selected action | `yield/dv4.5` |
| Issued brake | 1.0 |

At 2.6 seconds, the candidate trajectory reaches x=11.841 m while the crossing vehicle reaches `(13.07,0)`. Their footprints overlap. Native reaches x=28.509 m and clears the crossing.

Moving the crossing vehicle just 3 cm upstream to x=13.04 correctly produces `crossing_clearance/overlap` and selects `a_base`.

**Required fix:** Conservatively bound crossing entry and exit using continuous geometry or enclosing sample intervals.

### P0-02 — Comfort alone can trigger immediate preparation over equally safe waiting

**Evidence:** `preparation_value.py:608–615,733–756,974–976`; `b2d_v6_vad_agent.py:256–300,324–345`.

`_safety_gain` permits an infeasible emergency reference M alone to establish safety gain, even when both admissible waiting policies have identical safety outcomes to immediate preparation.

Reproduced with speed 7 m/s, six VAD displacements `[0,4]`, local command `[0,15]`, and a stationary van at `(17,5)`.

| Policy | Objective | Feasible | Contact severity |
|---|---:|---|---:|
| Immediate | 0.263173 | Yes | 0 |
| Wait 0.25 s | 0.326922 | Yes | 0 |
| Wait 0.50 s | 0.320190 | Yes | 0 |
| M | 10.205880 | No | 13.630697 |

All three preparation policies use `yield/dv2.5`.

- Default VoP = **0.057018**, exceeding η = 0.05. Full braking is issued.
- Removing only comfort changes VoP to **−0.039223**.
- Removing comfort and progress changes VoP to **0**.
- `waiting_loses_feasibility=False`, `delta_a_max=0`, `critical_deadline=False`.

I classify this as blocking under the explicit prohibition on pure-comfort activation, evaluated against the alternative defining VoP. There is a genuine safety improvement over M, but none over either waiting policy.

**Required fix:** Require the safety witness to establish an improvement against the relevant admissible comparator.

## P1 — Scientific evidence defects

| Finding | Exact evidence | Reproduction |
|---|---|---|
| **P1-01 — Duplicate executable `viscap` mass** | `preparation_value.py:75–108,697–700,716,728–729,952–954` | At 4.75 m/s with vans at `(4,3)` and `(13.5,3.7)`, `offset/-0.35` and `viscap` both preview `(0.75,0,0)`. Both receive mass despite being rejected as unchanged. Removing duplicate `viscap` changes ΔA from 0.335291 to 0.571429. The issued control remains unchanged. |
| **P1-02 — G3 accepts incomplete or incorrectly paired witnesses** | `b2d_v6_vad_agent.py:214–225,351–352,386–394`; `b2d_v6_release_gate.py:235–250,267–280` | An authentic first-tick telemetry checkpoint was accepted as zero divergence, although the same episode diverged at step 2. G3 also accepted the Full witness for `EMG - VAD` and returned `pilot16_pass=True` when the actual EMG shadow never diverged. |

Neither reproduction required forged JSON or disk tampering.

## P2 — Nonblocking findings

- **P2-01 — Misleading rejection accounting.** `preparation_value.py:1030–1034`; `b2d_v6_vad_agent.py:128–129`. A successfully selected preparation records `first_rejection_stage="waiting_loses_feasibility"` when WLF is false. EVAL-03 itself remains valid.
- **P2-02 — Python 3.8 test collection incompatibility.** `test_v62_adapters_and_shadows.py:23` imports a shared fixture that transitively requires `dataclasses.KW_ONLY`. Production adapter imports and execution succeed on Python 3.8.

## Verification results

| Audit item | Result |
|---|---|
| Six specified frozen files | **PASS — zero diff** |
| `check_freeze.py` | **PASS** |
| Route, scenario, town and steering-threshold hacks | **PASS — none found** |
| Supported crossing-path truncation | **PASS** |
| Explicit `delay_ticks=` on every crossing rollout call | **PASS** |
| Single-tail joint continuation and Turn-22 split-tail rejection | **PASS** |
| Post-emergence confirmation and censoring | **PASS** |
| Nonanticipativity and nested-information monotonicity | **PASS** |
| Noncommitting M and exactly one PID commitment | **PASS** |
| EVAL-03 with WLF false and selected true | **PASS** |
| Three V6.2 ablation bindings | **PASS** |
| Live paired shadow isolation and first-divergence stopping | **PASS** |
| Independent G4 recomputation and failed/empty-G4 rejection | **PASS** |
| G3 fail-closed behavior | **FAIL — P1-02** |
| `Turn21_Prelock_Readback.py "Hegel Machine" --require-follower-fix` | **PASS — exit 0, 4/4 side cases, 12/12 controls** |
| Scoped tests, Python 3.10 | **135 passed** |
| Collectable scoped tests, Python 3.8 | **101 passed** |

Two qualifications apply. Information monotonicity holds for nested observation groups. Fractional latency increases can split previously tied observation ticks, as permitted by `preparation_value.py:469–479`. Crossing clearance respects native path support, although the separate Path B objective retains its 200 m tangent extension at `preparation_value.py:147–161,709–713`.

Native CARLA quantization and paired replay were tested without a running simulator. The crossing finding establishes a modeled planning failure, not an observed simulator collision.

**Tier-L Pass 1 remains blocked.** Both P0 findings require correction and regression coverage before a zero-P0 verdict.

No working-tree files were modified.