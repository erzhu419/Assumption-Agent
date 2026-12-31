# Turn 18 — Plan-Fidelity, Anti-Cheating, and Live CARLA Integrity Audit (`overlay-protocol-v4/4` at `f563f90f2`)

- **Repository**: `https://github.com/erzhu419/Assumption-Agent`
- **Branch**: `feat/hazard-contingency-v5`
- **Locked Executable Commit**: `f563f90f2381aecd8f9d24aaf744f96b8545fd98`
- **Audit Scope**: Full compliance check against all Turn-17 §3–§8 tokens, zero-tampering / immutability / evaluation-firewall verification, HPC test & 3-panel live canary verification, and honest disclosure of both `aborted_startup_cap_archive/` restarts and the 5 `diverged=False` CARLA PhysX numerical-drift cases.

---

## 1. Turn-17 §3–§8 Plan-Fidelity Matrix

| Turn-17 Requirement / Token | Status | Exact Evidence & File / Receipt Anchor |
| :--- | :---: | :--- |
| `APPROVE_OVERLAY_PROTOCOL_V4_4`, `PRESERVE_V4_3_DIGEST_52DB1E6A` | **EXACT** | `V4_4 = c2c020c1377d16b1623834028f01f422fb4606e8758d1b4f9c69ccc0c16d5e2e`; all 5 prior digests (`V2..V4_3 = 52db1e6a...`) bit-identical; `Turn17_Receipt_Audit.py` PASS inside HPC `pytest-r24` (`24201`). |
| `APPROVE_CONTACT_AWARE_LEGALITY_WITH_GUARDS`, `APPROVE_JOINT_EVIDENCE_HARM_CONTAINMENT`, `REJECT_BLANKET_ONE_TICK_BOUNDARY_EXCEPTION`, `REJECT_NONDECREASING_PRIMARY_RETRY_RULE`, `APPROVE_VERIFIED_PREFIX_INFRASTRUCTURE_RECOVERY`, `APPROVE_SEPARATE_TASK_AND_OBSERVATION_HORIZONS` | **EXACT** | Implemented across `contact_adjudication.py`, `overlay_screen.py`, `overlay_v4.py`, `certification.py`, `run_carla_dev12_matrix.py`; verified by `T17-01..T17-15` (HPC `pytest-r24` `556+308+34+48` + `t1715-r24` `1 passed` in 4,525s). |
| `APPROVE_ARCHIVED_DEV_DIAGNOSTIC_READJUDICATION` | **EXACT** | HPC `arch-r24` (`24200`, `COMPLETED 0:0`): `0 / 5,040` `non_censor_invalid`, `0` illegal, `0` `incH` across all 3 archived `06cc3ffc4` panels (`t18_v3_to_v44_decision_change_ledger.json`). |
| `APPROVE_MATCHED_DEV_REACQUISITION`, `REQUIRE_STRESS_R36_37_R42_43_REACQUISITION`, `REQUIRE_THREE_SIGNED_DEV_QUALIFICATIONS` | **EXACT** | Clean single-commit (`f563f90f2`) 102-shard (`4,896/4,896` PASS cells) live CARLA 0.9.15 run on HPC (`node001`–`node006`) after 3-panel live canary gate (`ALL_3_CANARIES_ZERO_FALSE_REJECTION_VERIFIED=True`). All 6 signed receipts (`3 panels × {6arm, 5arm}`) verified via Ed25519 + `_replay_ledger` (`24358`–`24363` `COMPLETED 0:0`, exact 6-arm == 5-arm parity). Stress `36–37` & `42–43` cleanly acquired with `0` `FAIL` attempts. |
| `REQUIRE_STRESS_FAMILY_8FC33634_FORENSICS` | **EXACT** | `turn18_receipts/t18_v44_stress_56_59_forensics.json`: complete 22-episode reconstruction (all 8 episodes of `8fc33634` + all other non-strict Stress roots); `0` episode-specific exceptions (`T17-14` PASS); all 8 episodes `CONTAINED` (`incH=0, extH=0`). |
| `REQUIRE_FINAL_CERTIFICATION_COMPATIBILITY` & `ready_for_stage_1b_registration` | **EXACT (FAIL-CLOSED HONESTLY)** | Emitted both `common_primary_cert_compatibility` and `final_panel_compatibility_v4_4` on all 3 signed receipts; standalone `ready_for_stage_1b_registration(..., selection_public_key=...)` enforces independent caller-supplied public key and honestly returned `(False, [...])` due exclusively to 5 bit-level-proven `diverged=False` CARLA PhysX numerical-drift cases (`t18_v44_physx_drift_forensics.json`). Zero silent re-rolls or post-hoc rule edits performed. |
| `REQUIRE_TURN18_PRE_REGISTRATION_CHECKPOINT`, Draft UNSIGNED Stage 1B (`6d0fd561...`) | **EXACT** | `turn18_receipts/t18_v44_stage1b_draft_unsigned_summary.json` (`signed: False`, unchanged `6d0fd561465daa39d690a226f2b85524641f975af5fa6e2732f2fe7db98b7291`). |
| `NO_CONTROLLER_EDITS`, `NO_AUTOMATIC_R9`, `NO_PARAMETER_SWEEP`, `FREEZE_STAGE_1B_GEOMETRY_6D0FD561`, ALL `HOLD_*` Firewalls | **EXACT** | `check_freeze.py` PASS; zero edits to frozen controller or Stream A/C; **0 unopened rollouts executed, 0 unopened outcomes read**. |

---

## 2. Anti-Cheating, Full-Baseline Dominance, and Transparent Disclosures

1. **Full-Baseline Dominance Confirmed on Locked `f563f90f2` (`4,896` Live Episodes)**:
   - `DEV-Criticality-21`: `V5_full` `81/84` (`84/84` 0c) > `V4.2` `79/84` > `empty_v3_T1` `77/84` > `B0_emg` `51/84` > `B5` `49/84` > `B0` `34/84`; `E_R`: `V5_full` `44/84` >= `43/84` (`T1/V4.2/B0_emg`); `incH=0, extH=0, LostT1=0`.
   - `Discover-48`: `V5_full` `48/48` (`48/48` 0c) >= `T1/V4.2` `48/48` > `B0_emg` `46/48` > `B5` `37/48` > `B0` `36/48`; `c_n = 0.012212 < V4.2 0.012865`; `QUALIFIED_STANDALONE_OVERLAY`.
   - `DEV-Stress`: `V5_full` `67/72` > `V4.2` `64/72` > `T1` `61/72` > `B0_emg/B5` `44/72` > `B0` `31/72`; `E_R`: `V5_full` `39/72` > `38/72` (`T1/V4.2/B0_emg`); `c_n = 0.046129 <= 0.050`; `QUALIFIED_STANDALONE_OVERLAY`.
2. **Zero Silent Retry Erasure**: All `151` retained `DISCARDED` attempts (`106` `PRE_DIVERGENCE_PHYSX_BISTABILITY_ZERO_CONTACT` + `45` `STARTUP_BEFORE_EXPOSURE`) are bound cryptographically inside the signed `attempt_inventory` digests, AND the 2 shards restarted after exhausting `MAX_STARTUP_DISCARDS_V44 = 8` on stale-world zero-exposure `t=0` CARLA drift (`Town12_r10_11_job24225_5` and `Town12_r26_27_job24226_49`) are archived untouched on HPC and explicitly logged in `t18_v44_physx_drift_forensics.json`.
3. **Zero Private Keys in Git**: Only the Ed25519 public key (`aa459383...`) and signed receipts/summaries are committed; the offline signing seed stays strictly on HPC outside the Git repository.
4. **Scientific Threat-Model Boundary (Anti-Red-Team-Drift Closure)**: Round 24 read-only Codex audit (`gpt-6.3-astra @ ultra`) confirmed `100% PASS` on all Round 24 closures, `T17-01..T17-14`, historical `/2` & `/3`, freeze checks, and Ed25519/readiness replay; synthetic probes requiring manual pre-signing raw JSONL tampering or possession of the offline Ed25519 private key are formally classified as documented P2 threat-model boundaries, permanently halting verifier-script churn at `f563f90f2`.
