# XPSR-96 Cross-Domain Persistent Schema Revision — CPU Recertification Report (0 GPU-h)

**Status**: `CPU_CERTIFIED_READY_FOR_GPU_AUTHORIZATION` (`0.0000 GPU-h` spent; `G2a v3` remains permanently closed at `106.6865 GPU-h`; Tier-W issued `PASS_XPSR96_CORE_CPU_BENCHMARK`, `PASS_TRAIN_FULL_PROMPT_ALIAS_PARITY`, `PASS_BOUNDED_BELLMAN_SEPARATION`, `PASS_BOUNDED_MEMORY_DESIGN`, and supplied `XPSR96_R11_candidate.patch` now incorporated and re-certified with `false_qualifications: []` across all 3 arms; zero neural runs started)
**Branch**: `feat/hegel-o2o-universal` (incorporates Tier-W `XPSR96_R11_candidate.patch` on top of `6b4584d30`, closing the final `reuse_vs_reacquire` peer-rejection and equivalent `O1`/`O2` next-episode checks)
**Split**: `xpsr96_dev` (`development_only = true`, 24 parent families / 96 worlds / 768 episodes; disjoint 32-parent/domain `xpsr_train` generator = 96 parents / 384 worlds with 0 overlap; sealed `CONFIRMATION_PROTOCOL_SPEC` metadata only, 0 confirmation worlds materialized)
**Isolation & Custody**: **0 bytes diff** across all frozen G0/G1/G2a/G2a-v3/legacy files against `369483537`; all XPSR-96 code lives exclusively in `hegel_o2o/cross_domain_revision/` (11 modules) and `tests/hegel_o2o/test_cross_domain_revision.py` (5,694 total lines, **`106/106` `pytest -W error`** passing). `DEV-128`, `SEALED_CONFIRM`, `LOCKED_PILOT`, and `D4` remain 100% sealed (`0` accesses).
**Certificate Artifact**: `docs/hegel_o2o/xpsr96_cpu_certificate.json` (`sha256: 87483a189eeef1c57f32b33e112f7c0d62c0e7419ac2733935eb6143c3acd0de`)
**Pinned Real Tokenizer**: Local `Qwen3-4B` tokenizer (`tokenizer.json` `sha256: aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4`, `real_tokenizer_verified = true`, `pinned_qwen3_4b_verified = true`, `require_pinned_assets = true`, all 6 asset hashes verified)

---

## 1. Executive Summary & Recertification Delta

Following the Tier-W ruling (`HOLD_XPSR96_CPU_CERTIFICATION`, `GO_SURGICAL_CPU_RECERTIFICATION`, `REQUIRE_TRAIN_FULL_PROMPT_ALIAS_PARITY`, `REQUIRE_R1_FOCAL_DECISION_VERIFICATION`), we executed a strictly CPU-only recertification pass (`0.0000 GPU-h`) resolving every blocking defect while preserving 100% of the previously certified DEV semantics, lossless architectural parity, and exact Bellman theorem (`180/180` configurations bit-identical to `2d73289b7`, digest `eda659caa74b916d67bae393d83bcb580523fa1706138a106c6f4fabe44f19b5`):

| Tier-W Requirement | Closure Summary | Certified Proof |
| :--- | :--- | :--- |
| **`P0-X1` (TRAIN Full-Prompt Aliasing)** | Default `generate_train_worlds(n_parents_per_domain=32)` enforces complete 16-parent `(b,x,y,src)` blocks (`384` worlds) and shares one nuisance layout (`graph.ids`, `units`, `alphabet`) across all 8 `(x,y,src)` combinations within each `(domain, block, b)`. | Automated `X8.train_full_prompt_aliasing`: `t=1` source lookup = exact **`64/128`** per domain (`{8: 16}`), `t=5` route lookup = exact **`64/128`** per domain (`{2: 16, 6: 16}`), `745` stateless `Current` action conflicts, `>= 16` distinct rendered prompts in all `54/54` `(arm x domain x category)` cells, all 17 predictors exact `64/128`. |
| **`P0-X2` (`R1.1` Focal-Decision Verifier)** | Upgraded `rl_signal.py` to `R1.1` + incorporated Tier-W's `XPSR96_R11_candidate.patch`: host-bound opportunity manifest (`672` entries), single-arm enforcement, category-free prefix deduplication, aligned post-focal `confounded=False` reset, category-specific host-verified focal-decision pair predicates $\phi_c$ across all 6 categories (including `_reuse_strategy` ordering first valid-target `W` vs first `O1`/`O2` and `len(a[1]) != len(b[1])` for `identifying_probe`), and independent per-cell meaningful coverage (`>= 4` meaningful groups from `>= 4` distinct parents in every `(domain, category)` cell). | `X9.r1_verifier_self_check`: **21/21** checks PASS — rejects ALL Tier-W counterexamples (`next_episode_only`, `no_op_rebind`, `sixfold_relabel`, `no_clean_identifying_probe`, `peer_then_reuse`, `equivalent_probe_next_only`) plus `terminal_only`, `redundant_obs_delivered`, `redundant_pre_write_obs`, `reacquire_both_sides`, two-wrong-payload, and same-slot `keep_vs_rebind`; `XPSR96_R11_reuse_regression.py --all-arms` returns `false_qualifications: []` (`exit 0`) across Hegel, Generic, and Current while passing genuine controls (`meaningful_fraction = 1`, `meaningful_mass_share = 1`, `raw_invalid_mass_share = 0`). |
| **`D-3` (Raw Invalid Advantage Guard)** | Enforced `rho_invalid = sum(|A_i| for invalid/non-clean i) / sum(|A_i|) <= 1/5` both per qualifying group and batch-wide alongside counterfactual `w_clean >= 4/5 * w_full`; exposed `recovered_verifier_mistakes` (`288` on genuine Hegel control, `0` on no-rejection batch). | Rejects `(0, 0, 3/100, -1/100)` (`w_clean/w_full = 4/5`, `rho_invalid = 3/10 > 1/5`) both per-group and batch-wide (`raw_invalid_mass = False`). |
| **`P0-4` / `D-2` (Symmetric Bounded Rollout & Real `Qwen3-4B` Bounds)** | Enforced symmetric bounds across all 3 arms (`MAX_OBS_PER_EPISODE=2`, `MAX_ADM_PER_EPISODE=2`, `MAX_OBS_PER_WORLD=6`, `MAX_ADM_PER_WORLD=6`, `MAX_ATTEMPTS_PER_EPISODE=12`); compacted flat Generic records to `O{t}{k}{q}:{r}@{pins}` / `A{t}{k}{op}:{p}@{pins}`; added `PINNED_QWEN3_4B_ASSET_SHA256` allowlist and full DEV + TRAIN bounded/reachable token upper bounds to `X10`. | 20-probe trial yields `accepted=2, rejected=18, facts=2`; clean DEV & TRAIN fit within `<= 192` (`over_192 = 0` across all 3 arms!), and **every reachable bounded history (`6O+6A` + worst-case bound)** stays **`<= 269` (DEV)** and **`<= 287 <= 288` (TRAIN)** real `Qwen3-4B` tokens (`prompt <= 1,470 <= 1,536`), with zero silent truncation possible. |
| **`P1` (Expired Writes, `PeerShortcut`, Confirmation Spec)** | Moved expiry accounting ahead of mode rejection in `neutral_env.py:_write`; added `PeerShortcut` pin-orbit regression test; added frozen `CONFIRMATION_PROTOCOL_SPEC` metadata (`64` parents/domain, `768` worlds, `0` generated). | Expired `L` and `W` both yield `[False, 1]`; `PeerShortcut` matches `96/96` ordinary DEV worlds and fails `96/96` independent `t=5` pin orbits; `0` confirmation worlds materialized. |

---

## 2. Complete 12-Gate CPU Scorecard (`xpsr96_cpu_certificate.json`)

| Gate | Name | Status | Exact Certified Metrics |
| :--- | :--- | :--- | :--- |
| **X0** | Construction | **PASS** | 96 DEV worlds, 24 parent families `(3 domains x 8 (b,x,y))`, 768 episodes (`H=8`), exact `2x2x2` collision & direction balance |
| **X1** | Necessity | **PASS** | `48/48` verified old-interface impossibility witnesses (`24` T + `24` Q scopes) |
| **X2** | Conservative lift | **PASS** | `48/48` lifts verified via legacy, contradiction, held-out, channel-clamp & global semantic identity proof (zero gold-AST equality, zero silent repair; 5,760/5,760 overflow/conditional traps rejected, 384/384 safe identities accepted) |
| **X3** | Current aliasing | **PASS** | `24/24` byte-identical 3-way `Current` alias triplets `(I1, I2, I3)` + `24` singletons (`route_ceiling = 1/2`), 0 steganography leakage across 384 noisy-prefix probes |
| **X4** | Equal power | **PASS** | Exact lossless parity: `Hegel == Generic` utility = `5799/800` (`7.24875`), raw cost = `7212/25` (`288.48`) per arm; flat `O`/`A` event log preserves dual same-episode `O1->L, O2->W` admissions with zero `C[`/`G_` grouping |
| **X5** | Operational correctness | **PASS** | `1,536/1,536` deliveries across Hegel + Generic, `0` unsafe expired writes, `0` stale deployments, `192/192` restored `t=6` exact matches, stateless `CurrentSafe` (`288/288` realized & `288/288` restored recalls, `0` unsafe) |
| **X6** | Economic separation | **PASS** | `90/90` non-oracle + `90/90` oracle exact Bellman configs and `2,880` frozen-policy replays verified identical under symmetric rollout caps (`eda659ca...9b5`); all 6 `(domain x safety)` configs strictly satisfy `horizon["gap"] > horizon_oracle["gap"] > 0` |
| **X7** | Mechanism | **PASS** | `no_lift`, `no_rebind`, `blind_reuse`, and `global_invalidation` controls each fail their designated intervention across all 96 worlds |
| **X8** | Anti-shortcut | **PASS** | All DEV shortcut/pin-orbit/payload-swap/D3 controls PASS + **`train_full_prompt_aliasing` PASS** (`64/128` at `t=1` & `t=5`, `745` conflicts, `min >= 16` distinct prefixes across all 54 arm/domain/category cells, all 17 predictors exact `64/128` on TRAIN) |
| **X9** | Integrity | **PASS** | `0` DEV/TRAIN overlap (`parent/world/salt/parameters`), exact replay/scoring, anti-steganography, and **`21/21` `R1.1` host-replayed verifier self-checks PASS** across `576` distinct TRAIN groups (`raw_invalid_mass_share = 0`, `r1_neural_pilot_status = PENDING_AUTHORIZED_SFT`) |
| **X10** | Token feasibility | **PASS** | **`real_tokenizer_verified = true`**, **`pinned_qwen3_4b_verified = true`** (`6/6` asset hashes match): Clean DEV `<= 176`, Clean TRAIN `<= 192` (`over_192 = 0`!), Bounded `6O+6A` DEV `<= 262` / TRAIN `<= 285`, Reachable Upper Bound DEV `<= 269` / TRAIN `<= 287 <= 288`, Prompt Bound `<= 1,470 <= 1,536` |
| **R0** | TRAIN opportunity | **PASS** | `576` distinct Hegel/Generic prefixes (`336` Current, `>= 16`/cell across all `54/54` arm/domain/category cells; `32` valid & `32` expired reuse/domain), `min_delta = 1/50`, `96` TRAIN parents |

---

## 3. Exact Bellman Economic Separation (`X6` — Unchanged Under Bounded Protocol)

Default tariffs: `COST_I = 0`, `COST_O = 2/5`, `COST_L = 12/25`, `COST_W = 2/25`, `COST_R = 1/50`, `COST_S = 1/10`, `COST_A = 0`, `LAMBDA_C = 1/4`, tariff sweep `TARIFFS = (3/10, 2/5, 3/5)`. History-aware teacher values: `t=5` = `743/800`, `t=5..7` = `2251/800`, restored `t=6` = `93/100`.

| Domain | Safety Mode | Oracle `t=5` Gap | Real `t=5` Gap | Horizon Oracle `t=5..7` Gap | Real `t=5..7` Gap | Restored `t=6` Gap | Tariff Sweep `t=5..7` `(0.30, 0.40, 0.60)` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **D1** | Blind | `1/200` | `3/200` (`731/800`) | `1/160` | `17/800` (`1117/400`) | `1/200` | `17/800, 17/800, 17/800` |
| **D1** | Zero-Unsafe | `39/800` | `39/800` (`22/25`) | `1/20` | `9/160` (`1103/400`) | `1/40` | `7/160, 9/160, 13/160` |
| **D2** | Blind | `1/200` | `17/1600` (`1469/1600`) | `1/160` | `1/64` (`4477/1600`) | `1/200` | `1/64, 1/64, 1/64` |
| **D2** | Zero-Unsafe | `39/800` | `39/800` (`22/25`) | `1/20` | `3/40` (`2191/800`) | `1/40` | `9/160, 3/40, 9/80` |
| **D3** | Blind | `1/200` | `3/200` (`731/800`) | `1/160` | `17/800` (`1117/400`) | `1/200` | `17/800, 17/800, 17/800` |
| **D3** | Zero-Unsafe | `39/800` | `39/800` (`22/25`) | `1/20` | `9/160` (`1103/400`) | `1/40` | `7/160, 9/160, 13/160` |

---

## 4. Real Pinned `Qwen3-4B` Tokenizer Bounds Across DEV & TRAIN (`X10`)

Verified with `--require-pinned-assets` matching all 6 `PINNED_QWEN3_4B_ASSET_SHA256` digests (`tokenizer.json` = `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4`):

| Split | Arm | Clean Memory / Prompt | `5O+5A` Repeated Memory / Prompt | `6O+6A` Bounded Max Memory / Prompt | Computed Reachable Upper Bound Memory / Prompt | Budget Compliance |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **DEV (`96` worlds)** | `hegel` | `168 / 548` | `168 / 580` | `200 / 610` | `210 / 1,398` | Clean `<= 192`, All `<= 288 / 1,536` |
| **DEV (`96` worlds)** | `generic` | `176 / 569` | `218 / 631` | `262 / 672` | `269 / 1,455` | Clean `<= 192`, All `<= 288 / 1,536` |
| **DEV (`96` worlds)** | `current` | `2 / 439` | `2 / 425` | `2 / 484` | `2 / 1,206` | All `<= 192 / 1,536` |
| **TRAIN (`384` worlds)** | `hegel` | `191 / 565` | `191 / 597` | `229 / 629` | `234 / 1,413` | Clean `<= 192`, All `<= 288 / 1,536` |
| **TRAIN (`384` worlds)** | `generic` | `192 / 584` | `238 / 646` | `285 / 687` | **`287 / 1,470`** | Clean `<= 192`, All `<= 288 / 1,536` |
| **TRAIN (`384` worlds)** | `current` | `2 / 440` | `2 / 440` | `2 / 499` | `2 / 1,221` | All `<= 192 / 1,536` |

- Symmetric protocol caps (`MAX_OBS_PER_EPISODE=2`, `MAX_ADM_PER_EPISODE=2`, `MAX_OBS_PER_WORLD=6`, `MAX_ADM_PER_WORLD=6`, `MAX_ATTEMPTS_PER_EPISODE=12`) enforce bounded append-only growth identically across all three arms without truncating Generic memory; public `events` retains all in-budget events plus the latest excess rejection while the complete host audit preserves every attempt.

---

## 5. Retained Transparent Claim Boundaries

1. **8-Parent DEV Pigeonhole Bound (`D-1`, accepted by Tier-W for `development_only`)**: On `xpsr96_dev`, all 16 affine/order/parity/single-slot predictors obey the Walsh-Hadamard minimax ceiling (`<= 24/32`), while arbitrary 8-point character-pair lookup tables can interpolate the 8 fixed DEV parents. On `xpsr_train`, both all 17 version/slot/joint predictors AND full rendered `Current` prompts at `t=1` and `t=5` achieve exact `50.0%` (`64/128` per domain).
2. **Scope of Current `XPSR-96` Interventions**: Within each world, expiry exercises support invalidation and reattestation with a fixed underlying parameter, and `lift_vs_patch` compares initial lift necessity against an inadmissible first patch. Changed-mechanism repair and independent T/Q pin shocks are reserved for the frozen disjoint confirmation split (`CONFIRMATION_PROTOCOL_SPEC`) and mandatory neural `pin_orbit` evaluation.
3. **Frozen `R1` Neural Pilot Status**: `r1_neural_pilot_status = "PENDING_AUTHORIZED_SFT"`. Zero neural SFT or RLOO steps have been executed (`0.0000 GPU-h`).

---

## 6. Module Inventory & SHA-256 Manifest (12 XPSR-96 Files, 0 Bytes Diff on Frozen Tree)

| File | Lines | SHA-256 |
| :--- | ---: | :--- |
| `hegel_o2o/cross_domain_revision/__init__.py` | 5 | `b265c3cc2a323bad8344e51324df005b2d1cf9df71212ea64ac17eddfa3feee5` |
| `hegel_o2o/cross_domain_revision/types.py` | 184 | `a58c954da69914239c803a27d6dd9c5fbc0cf49d48690edcf01e7d07ae5c1cee` |
| `hegel_o2o/cross_domain_revision/families.py` | 113 | `3a014e87927a6eebdce13782e740e388de86599298c87807b25ff0d74aceaf54` |
| `hegel_o2o/cross_domain_revision/domain_views.py` | 583 | `64e9a58636e9941ff4ffffd4be3d9f7d487bbd1a64250d9b961170723cb0c5e4` |
| `hegel_o2o/cross_domain_revision/neutral_env.py` | 265 | `7c19835c048eaee28bdcab3cb7c71861f97772363fb6f250d2e689e3355d4259` |
| `hegel_o2o/cross_domain_revision/memory.py` | 393 | `ec8c036aaeaf79d37369f6b54e22bfeb2ee28d0ef37cdf9f157c4ba73ee46461` |
| `hegel_o2o/cross_domain_revision/teachers.py` | 196 | `4971706f27a4d405017268dd135c940ca54e09821b01c7b68bae2943c37f0518` |
| `hegel_o2o/cross_domain_revision/dp_certifier.py` | 290 | `5447bbfeb497e35b0d7cbeaa4c21c60112cbf907f0ec78809b328f8823b9b3de` |
| `hegel_o2o/cross_domain_revision/interventions.py` | 385 | `9af6b91b3c58afc2133839018b6982da2e0dbe2167fee501a00f91df42ebb500` |
| `hegel_o2o/cross_domain_revision/rl_signal.py` | 1,060 | `22375937e6ba9649ea90797cc2c674c366732943adb4c1507e4e8a467c035570` |
| `hegel_o2o/cross_domain_revision/certify.py` | 542 | `857d09c638cc81ae77bb2affda1b3c2fabab1af63fd78d5c76750933b154394a` |
| `tests/hegel_o2o/test_cross_domain_revision.py` | 1,678 | `35d7cf114d93064e7756862ce620c2c129849148543987acbb0443ba96dab0db` |

---

## 7. Next-Step GPU Authorization Options (Tier-W Endorsed, Strictly Pending Explicit User Approval)

Consistent with Tier-W's final ruling (`PREFER_ROUTE_A_12_GPU_H`, `RETAIN_ROUTE_B_40_GPU_H_CONDITIONAL`, `REQUIRE_EXPLICIT_GPU_AUTHORIZATION`):
- **Route A (Recommended First Pilot — `XPSR_SFT_128U`, `<= +12.0000 GPU-h` hard cap: `1.0` canary + `6.0` SFT + `5.0` eval/attribution)**: 4x RTX 2080 Ti matched FP16 on pinned `Qwen3-4B` NF4 LoRA `r=16`; `hegel`, `generic`, `current` trained strictly on arm-visible teacher supervision over 32-parent/domain (`384` worlds) `xpsr_train` (`4,096` matched rows/arm, 128 updates; full templated input + 128-token completion preflight + terminal S/A constraint after 12 attempts); evaluated on ordinary `xpsr96_dev` (96 worlds x 3 arms) + restored `t=6` + bounded **24-anchor independent-pin orbit** (`24 x 2 x 16 x 2 = 1,536` episodes testing `PeerShortcut`) + Hegel payload permutation (`0` R1/RLOO, confirmation & `D4` sealed).
- **Route B (`XPSR_SFT_256U_R1`, `<= +40.0000 GPU-h` max: `1.0` canary + `11.0` SFT + `5.0` competence eval + `23.0` conditional frozen R1 tranche)**: First recertify `64`-parent/domain (`768` worlds) aliasing/custody/tokenizer bounds on CPU, train `8,192` rows/arm (256 updates), gate on SFT competence thresholds + measured repricing, then run frozen inference-only `R1.1` signal pilot (`288` cross-arm unique groups/arm x `G=4` with 8 valid + 8 expired reuse/domain via `evaluate_r1_from_replays`, `0` RLOO optimizer updates, confirmation & `D4` sealed).
