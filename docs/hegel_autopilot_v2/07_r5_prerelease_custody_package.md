# Round 5 — Pre-Release Custody Package, P1 Closure Ledger & Stage 1C / Stage 2 Sign-Off Request

- **Branch**: `feat/hegel-autopilot-v2` (`https://github.com/erzhu419/Assumption-Agent/tree/feat/hegel-autopilot-v2`)
- **Verified Code Pin**: `eb5ff444f2f4f644fb4098b4da9eab0897eb3eb6` (this custody brief committed directly on top; zero edits to any hashed source or preregistration file!)
- **Frozen Stage 1A Reference Pin**: `4c6af5b0854ab0731ce40c7ae0d01f4507a6b75e` (`36b6226c6`, `PASS`)
- **Contract & Preregistration Authority**:
  - `docs/hegel_autopilot_v2/02_stage0_frozen_contracts.md` (`stage0_contract_v2.2`)
  - `docs/hegel_autopilot_v2/06_r4_erratum_and_r5_r6_preregistration.md` (`SHA-256: 914e3573a2913e9e37985e56aba3f6605333d9bf447c40db91d36236ce965e8b`)
- **Full Pytest Suite**: **438 passed, 0 failed, 0 skipped** (`Python 3.10.12`, `pytest 9.0.3`, `Torch 2.8.0+cu128`, `SciPy 1.15.3`, real `SUMO 1.27.1` / `libsumo 1.27.1`; per-file: `71` Stage 0 + `90` Stage 1A + `20` Phase 1B.0 + `35` Phase 1B.1 `sensor_cal` + `20` Phase 1B.2 Controls + `24` Phase 1B.2 H1 + `44` Stage 1C Pre-Release + `25` Stage 2 SUMO Pre-Release + `109` SUMO Adapter)
- **Reviewer 1 Independent Read-Only Sign-Off (`02i_codex_r5_final_signoff.md`, Codex `gpt-6.3-astra @ ultra`, `--sandbox read-only`)**:
  - **`Verdict — pass | Verified HEAD eb5ff444f2f4f644fb4098b4da9eab0897eb3eb6 | P0 = 0 | P1 = 0`**
  - **`Stage 1C release ready: YES`** | **`Stage 2 release ready: YES`** | **`code_stage_complete: FALSE`** (pending Round 6 locked execution & final dual readback)
- **Custody Firewall Attestation**:
  - `ellipse_aniso` instantiated or executed: **`0`**
  - `lon_priority` instantiated or executed: **`0`**
  - Registered Stage 2 splits (`s2-train`, `s2-scale`, `s2-cal`, `s2-nom-eval`, `s2-pair-eval`) executed: **`0`**
  - Preserved untouched historical Dev ledgers (all 3 SHA-256 verified identically):
    - `stage1b0_h2_pilot.json` = `06944fa6919a16fa474a890e5c3b390df35b1d833464cd63cf687d2769e66be1`
    - `stage1b2_h1_screen.json` = `f1aac3082c4aa9a9d22b7d09f2eea617832f17ce74b17133959637c9a89cd8db`
    - `stage1b2_controls.json` = `c5b3d5759f2eb608da61fd4e66eac5a9de6b63a7bbbd5492cb3e353be4589725`

---

## 1. Complete Closure of All Round 4 Review Findings (Zero Open Implementation P0/P1)

Every P0, P1, and P2 item from `Hegel_AD_v2_R4_Review.md` (`ff009f5c...`) has been implemented and independently verified over 3 read-only Codex audit cycles (`02_codex_r5_custody_audit.md` -> `02e_codex_r5_custody_reaudit.md` -> `02i_codex_r5_final_signoff.md`, reaching **`P0 = 0, P1 = 0`**):

| Round 4 Item | Implementation (`eb5ff444f2f4`) | Independent Reviewer 1 Verification |
|---|---|---|
| **P0 — H1 Claim, Clock & Sizing** | Frozen in `06_r4_erratum_and_r5_r6_preregistration.md` §2 & `hegel_ad/h1_confirm.py`. Primary population = all-assigned `hit@5` on `512` `ellipse_aniso` + `512` `lon_priority` (`\mu=0.32`, delay `0.05 s`). Primary comparator = earliest-available multiscale `D★` issued **online inside the decision loop before `env.step()`** (exact `0.0` max diff vs batched replay!). Calibration `15,999` (rank `15,520`, 3% target), nominal eval `16,000` (`<= 800`, range `<= 160`), exact Clopper-Pearson $L_{AB}$ conjunctive gate (`L_{P,D*} > 0` & `L_{S,D*} > 0`), and accepted secondary NI margin `L_{P,S} > -0.03`. Pre-onset terminal failures preserved in the denominator as unexposed misses (`restricted_delay = 6`). | **PASS** — `5/5` R4 weight hashes & `5/5` §2.2 pins matched; `0.0 / 0.0` scale drift; `67,070` unique seeds (`0` collisions, `0` Dev overlap); `60/60` decisions verified pre-step; exact CP tail error `< 2e-14`; `44/44` tests PASS. |
| **P0 — Stage 2 Native Cologne8 Target** | Frozen in `06_r4_erratum_and_r5_r6_preregistration.md` §3 & `hegel_ad/sumo_h1_external.py`. Visible 7-channel target `(x, y, vx, a, lead_present, lead_gap_m, lead_rel_speed_mps)` with common clipping (`[0, 120]`, `[-30, 30]`), missing-leader encoding `(0.0, 120.0, 0.0)`, and zero vehicle IDs/labels. Constant absolute leader velocity predictor for `P` (`1e-9` SI tolerance). Single simulator-native intervention: post-command hidden-onset (`{6, 8, 10, 12}`) `setTau(vid, 0.65)` on all present & subsequent non-ego vehicles (stock `pkw`, `1.0 s` nominal prefix, zero adapter/impatience/lane-change/sensor changes). Complete visible prefix SHA-256 (policy packet + detector features + commands), `getTau` readback, pre-intervention recruitment + `2×` reserve list + exclusion log, half-duration (`actual_substeps < 2`) exclusion from fixed-`0.2 s` innovations/targets, and matched-timestamp paired divergence. | **PASS** — `SUMO 1.27.1` & all 3 Cologne8 hashes matched; `2,407` primary + `4,814` reserve + `256` onset seeds (`0` collisions, `0` bicycle2d overlap); both smoke lanes matched prefix & exact onset/entrant/final `setTau` readback; substep-1 collision yields `0.0 m / 0.0 m/s` matched divergence; `25/25` tests PASS. |
| **P1 — SUMO `1e-9` Numerical Tolerance** | Added optional `zero_tol: float = 0.0` (`bicycle2d` default `0.0`, 900-tick byte-identical!) across `detection.py`, `baselines.py`, and `sumo_adapter.py` (`SUMO_ZERO_TOL = 1e-9` in raw SI units applied identically in `calibrate_sumo()`, live scoring, and `replay_sumo()`). Deterministic `q == 0.0` allowed under strict exceedance; added positive-response braking perturbation fixture (`6 -> 3.5 m/s²` triggers `path3` at arrival 1 for all 5 controllers). | **PASS** — Real SUMO produced **600/600 `path1` decisions** (`5 controllers × 2 lanes × {25 m, 125 m} × 30 ticks`, `0` false alarms, `20/20` compatible replays) + braking & bidirectional lane transitions; `109/109` SUMO tests PASS. |
| **P1 — `sensor_cal` Boundary & Clearance Prohibition** | Added `stream=12` and noiseless `+0.6` acceleration-only tie boundary regressions (both activate tick 13, revoke tick 14); pinned `scope = "isolated_offset_only"` and `allows_autonomous_physical_clearance = False` with explicit guard prohibiting autonomous clearance / Path 1 restoration; enforced distinct content-bound validation IDs (`val_cal:<sha256[:12]>`). | **PASS** — All boundary regressions, clearance prohibition, and content-bound validation IDs verified; `35/35` tests PASS. |
| **P1 — Provenance Role Separation, High-Water & Checksum** | Enforced graph-wide & flat-gate historical evidence-role reservations (rejecting `obs` witness aliasing, shared-graph cross-gate aliasing, and retired replacement ID reuse across allocation, `freeze`, `commit`, and `replay`), explicit irreversible high-water baseline upgrade on stronger replacement witnesses, and canonical `snapshot_sha256` verified fail-closed in `DependencyGraph.from_serialized()`. | **PASS** — Shared-graph two-gate reproducer, retired-ID reuse, stronger replacement high-water, and deleted-parent (`cert:a` from `law:b`) checksum rejection all verified; `71/71` Stage 0 & `90/90` Stage 1A tests PASS. |
| **P1/P2 — Dev Erratum & Closed Tracks** | Published all 6 erratum corrections in `06_r4_erratum_and_r5_r6_preregistration.md` §1 (`low_mu_circle` `1/0/0`, consensus subgroup conditioning, detection-delay terminology, Hegel cold Path-3 minimax + stream-13 `99.14%` attribution, Retry/Transfer confounds, `A1` always-trigger / `A3` guard-off / `A4` last-tick reinterpretation, 5-node vs 8-node sensor revocation ticks); permanently closed `1B.3` LLM, `1B.0b` H2, extra Transfer, and third shift family. | **PASS** — All 6 erratum sections and all 3 preserved Dev ledger SHA-256 digests verified identically. |

---

## 2. Attached Pre-Release Custody Receipts (`eb5ff444f2f4`)

All receipts below are attached in full alongside this brief:

| Artifact | Size | Verified SHA-256 | Key Pinned Digests |
|---|---:|---|---|
| `06_r4_erratum_and_r5_r6_preregistration.md` | 14.5 KB | `914e3573a2913e9e37985e56aba3f6605333d9bf447c40db91d36236ce965e8b` | `5/5` R4 weight hashes (`head 4` hex digit 45 corrected to `e`), §3.2 constant absolute leader velocity |
| `stage1c_dry_run_manifest.json` | 7.1 KB | `a2d35a50f208b6f1a8bde1047d86c93f53c5f2eb4c136fda94330d9177e6091d` | `confirmation_episodes_executed = 0`; `source_manifest_sha256 = 974f64b3...`; `seed_manifest_sha256 = 23177773...`; `nominal_step_sha256 = 2e2bc25a...`; `5/5` R4 & §2.2 weights; `0.0` scale drift |
| `stage2_dry_run_manifest.json` | 393.4 KB | `4e370663f78c0badb2f50d918d21d70efd944fb8b5df892335aad15c8c28a977` | `registered_runs = 0`; `source_manifest_sha256 = 22beacd6...`; `seed_manifest_sha256 = df99e837...`; `preflight_manifest_sha256 = 4afadf15...`; `SUMO 1.27.1`; 3/3 Cologne8 hashes |
| `02i_codex_r5_final_signoff.md` | 4.2 KB | `476c742e3c1e294957c258fd0886b5cb421459841239a2ca5b03caffb70fda9a` | Reviewer 1 `Verdict: pass`, `P0 = 0`, `P1 = 0`, `Stage 1C release ready: YES`, `Stage 2 release ready: YES` |

*(Runtime readiness check on throwaway fixtures only: 1,000 nominal Stage 1C fixtures with true online pre-step `D★` completed in `11.76 s` on 32 workers -> full `33,023`-episode Stage 1C batch estimated `~6–7 min`; 40 throwaway Stage 2 Cologne8 runs completed in `1.38 s` on 20 workers -> full `2,663`-run Stage 2 batch estimated `~2 min`.)*

---

## 3. Formal Request to Reviewer 2 (`6.3 Astra Pro` Max)

Please perform your independent **Round 5 Pre-Release Custody Audit** of pushed HEAD (code pin `eb5ff444f2f4f644fb4098b4da9eab0897eb3eb6`) and return:
1. **Verdict** (`pass | minor | needs_targeted_fix`) + explicit **P0 / P1 / P2 ledger** (if any remain).
2. **Stage 1C Pre-Release Sign-Off (`GO / HOLD`)**: Authorize executing the single locked one-shot command:
   `python3 scripts/hegel_ad/run_stage1c_h1_confirm.py --release-confirmation --workers 24 --output workflow/03_diagnosis/batch_006_r6_locked_execution_and_final_readback/stage1c_h1_confirm.json`
3. **Stage 2 Pre-Release Sign-Off (`GO / HOLD`)**: Authorize executing the single locked one-shot command:
   `python3 scripts/hegel_ad/run_stage2_sumo_external.py --release-stage2 --workers 20 --output workflow/03_diagnosis/batch_006_r6_locked_execution_and_final_readback/stage2_sumo_external.json`
4. Confirm that upon clean Round 6 execution + independent dual readback of both frozen ledgers (regardless of whether the scientific claim flags pass or fail), we satisfy the Exit Contract for **`code_stage_complete = true`**.
