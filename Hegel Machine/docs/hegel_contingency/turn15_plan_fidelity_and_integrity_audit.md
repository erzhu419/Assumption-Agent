# Turn-15 Plan-Fidelity, Integrity & Anti-Cheating Audit (`764066915`)

- **Repository & Branch**: `https://github.com/erzhu419/Assumption-Agent` (`feat/hazard-contingency-v5`)
- **Executable Code Commit**: `7640669154979b0b3fece9851097816d189fda39` (base Turn-14 commit `3e1c93446f864573c228a14ab63c330e8c3ed48b`)
- **Frozen Controller Runtime**: **ZERO diff** across `contingency_arms.py`, `braking_profile.py`, `locus_arrival.py`, `lattice.py`, `_native_kernel.py`, and `native/lattice_kernel.c` from `3e1c93446` (`ecf3dc706`).
- **Evaluation Firewall**: **100% INTACT**. Zero rollouts or outcome reads on `replication_sealed`, `Unopened Confirmation-48`, sealed regime `T`, `cert-cohort-unopened/1`, Stage 1B (`simulator_rollouts_executed = 0`), Bench2Drive 220 outcomes, Track N, or Halos-366.

---

## 1. Turn-14 Plan-Fidelity Disposition Table

| Turn-14 Requirement | Status | Exact Evidence & Code / Receipt Anchor |
|---|---|---|
| Retire `R8` permanently; `NO_AUTOMATIC_R9` | **EXACT** | Zero controller runtime modifications (`git diff 3e1c93446..764066915` on all 6 runtime files is empty). |
| Stream A: Run frozen `R7_A` on full 84-root `DEV-Criticality-21` (7 arms, strict C99) and stop if `c_n > 0.050` or safety regresses | **EXACT** | `t15_r7a_dev_crit_7arm_receipt.json` (`sha256: d33fb528...`): `2,352/2,352` PASS (`100%` C99 `2686d011...`, `1` retained `B0/r24/E` timeout row). `R7_A` failed (`E=78/84`, `R=82/84`, `incH=3`, `c_n=0.055878 > 0.050`), triggering immediate `FAIL_DEV_CRIT_STOP`; zero `Discover-48`/`DEV-Stress` wasted. |
| Stream B: `o2-longitudinal/2` (`O2-F01..F04`, per-constraint attribution, causal shared-policy frontier `U_shared_bank(K)`) on real DEV CARLA traces | **EXACT** | `t15_o2_v2_shared_frontier_dev_crit_receipt.json` (`sha256: e5b25008...`) & `t15_o2_v2_shared_frontier_summary.json`: `510/510` v1 points reproduced; `20/20` real `B0_emg` chronologies (`0/20 <= 6 m/s`, `17/20` stronger braking); `r92` launch vs cruise sensitivity; `1,545` ABS samples / `84` cells; `14,091,180` endpoints with `0` negative physical reserves; `3,486/3,486` strictly-causal shared-policy checks (`I_t = (o_{0:t}, u_applied_{0:t-1}, m_t)`). |
| Stream C: Close `V4-P0-01..04` under `overlay-protocol-v4/2`, preserve `V2/V3/V4.1` digests, pass `Turn14_V4_Endpoint_Probes --require-fix` & 4-stage signed chain | **EXACT** | `OVERLAY_PROTOCOL_V4_2_DIGEST = 3a6df071...`; `V2/V3/V4.1` bit-identical; `Turn14_V4_Endpoint_Probes.py --require-fix` exits `0`; synthetic 4-stage chain (`240 -> 192 -> 240 -> 2,400`) passes both integrated and direct certification. |
| Stream D: Sealed pure-Python `.xodr` 15-family Stage 1B manifest + offline `carla.Map` cross-validation (`0` rollouts) | **EXACT (Honest Fail-Closed Catch)** | `t15_stage1b_pure_xodr_15fam_manifest.json` (`sha256: d3f64c2b...`) & `t15_stage1b_offline_carla_map_crossval_receipt.json` (`schema = crossval/2`, wire `sha256: 5e8c8dcb...`, canonical `35125d2b...`, `simulator_rollouts_executed = 0`). `15/15` pass physical geometry/Z(`0.0m`)/TL/150m-clearance; `1/15` (`#04 Town11 S1`, `road_id=269`) honestly caught for vertex-verified `shared_road_ids.official = [269]` (`266.98 m` from `bench2drive220.xml` route `25424`). Registration cleanly rejects the `14/15` receipt. |
| Turn-14 Scientific Corrections Preserved | **EXACT** | Global Stage 1A geometric impossibility claim withdrawn; 6 RAY S2 roots accurately attributed to `rear_r_gap` (`882/966` nonnegative reserves, `0/966` positive R-gap); `M_safe` low-speed ABS claim withdrawn (`0/20 <= 6 m/s`); `r20/E` not misstated as a live `R8_full` collision; exact unrounded `V5_full` mean `0.050622641776` (Turn-12 `0.050621262900`, summed overrun `0.052186 -> 0.052302`) and `R7_A` mean `0.055877740593` reported. |

---

## 2. Independent Multi-Round Tier-L Forensic Audit Trail (`Codex gpt-6.3-astra @ ultra`, `read-only`)

Every merged stream was subjected to clean-session `read-only` Codex `gpt-6.3-astra @ ultra` forensic audits before submission:
- **Round 1 (`af0ec71e1`)**: Found `8 P0 + 4 P1 + 3 P2` (`P0-01` partial-horizon FIFO, `P0-02` dropped-attempt completeness, `P0-03` panel-wide `follower_cohort`, `P0-04` opaque geometry digest accepting `14/15`, `P0-05` re-sealed official-road substitution, `P0-06` future V5 gear in tick-40 equivalence key, `P0-07` negative physical stop reserve `-0.01347 m` in `RAY/UNKNOWN`, `P0-08` pre-read regex missing `selection/certification`). All closed in `c7c71b99a`, `dba51f3f0`, `8a55f18a1`.
- **Round 2 (`8a55f18a1`)**: Verified `14,091,180` physical stop reserves (`0` negative), `follower_cohort` (`60/60` rejected), adjacent Z (`0.75/0.75001/500 m`), and DEV pre-read boundary (`4/4` Turn-12 source hashes verified). Found `4 P0 + 1 P1 + 0 P2` (asymmetric clipping across arms, obsolete `/1` geometry receipt acceptance, closer-candidate distance band `w+eps < d_c < d_p <= d_c+eps`, 1-tick applied `B0` feedback alignment, full decision-sidecar fields). All closed in `6a26e0e35`, `3c30fd59a`, `1b662feca`.
- **Round 3 (`1b662feca`)**: Confirmed ALL 6 Round-2 items passed (`192/192` sidecar mutations rejected, `0.098295 / 0.134108` unchanged). Found `1 P0 + 2 P1 + 0 P2` (schema bump to `selection-v4-carla-map-crossval/2` to block pre-`1b662feca` `/1` receipts, shared validator in `certification.py`, corridor verification count reconciliation). All closed in `764066915`.
- **Round 4 (`764066915`)**: Clean-session final sign-off — **`TIER_L_AUDIT_PASS (P0=0)`** (`P0=0, P1=1, P2=0`; all 4 checks PASS including `18/18` legacy `/1` rejection checks, direct 2,400-cell certification PASS, and Town12 zero-count counterexample rejected across all 4 gates; residual `P1` transparently logged: manifest-free callers supplying a recomputed `geometry_inventory_digest` without the pinned manifest should pass the manifest during verification/preflight, where it is already rejected cleanly).

---

## 3. Operational Compromises & Limitations (Full Transparency)

1. **Stream A `node002` Slurm retry**: 24 shards hit `node002` `pids.max` (`fork`) at bash startup; 1 shard (`23106_10`, `B0/r24/E`) recorded a 180s simulator timeout before retry. That `FAIL` row is preserved verbatim in `Town12_r24_25/B0.jsonl.gz` and itemized in `t15_r7a_dev_crit_7arm_receipt.json` (`retained_non_pass_rows = 1`).
2. **Stage 1B `14/15` failure NOT waived**: We intentionally left `selection-v4-carla-map-crossval/2` strictly fail-closed on `shared_road_ids.official = [269]` rather than unilaterally relaxing the check before Turn-15 authorization.
3. **`o2-longitudinal/2` `U_shared_bank(K)` vs true causal lower bound**: `U_shared_bank(K) = 0.098295` is a sound upper bound for the declared 161-action bank under conservative `3.65/6.0 m/s²` braking, whereas `L_relax(81) = 0.006691` remains a non-shared relaxation lower bound — hence Turn-15 Q1 explicitly asks whether to advance `V4.2`, tighten $L_{\mathrm{shared}}(K)$, or consider a prospectively pre-registered dual operating point for `V5_full`.
