# XPSR-96 Route C — `A0` Causal Screen, Matched `H/G` `C2b` (`xpsr96_route_c_c2b_v1`), and 3-Digit Confirmation ID Compatibility CPU Certification Report

- **Protocol**: `xpsr96_route_c_c2b_v1`
- **Active Branch**: `feat/hegel-o2o-universal`
- **Published CPU Certificate**: `docs/hegel_o2o/xpsr96_route_c_c2b_cpu_certificate.json`
  - **On-disk SHA-256**: `6a096654cfcbd73f14440828bbe3f1d889739babb97bc3fdb712adb5e5f2ad8f`
  - **Canonical `evidence_sha256`**: `73c7c13c8cd1d31905fbe19889e2a4d3586aa3adc839584bfc5e81aee5e3ee2a`
  - **Frozen Parent `C2` Certificate SHA-256**: `ed245c4306f608bd14cf0afc2afbc98e92a3f34c919855d2cadd0011fb201b9c`
  - **Implementation Closure**: `21 / 21` module SHA-256 digests (`17` frozen pre-C2b modules unchanged with `0` bytes diff + `4` strictly additive new modules: `check_grammar_v2.py`, `route_c_c2b_protocol.py`, `route_c_c2b_data.py`, `route_c_c2b_runner.py`)
- **Custody, Isolation & Authorization**: `dev_openings = 0`, `rloo_updates = 0`, `confirm_worlds_generated = 0`, `gpu_execution_authorized = false` (CPU certification alone never self-authorizes live GPU execution); `DEV-128`, `SEALED_CONFIRM`, `LOCKED_PILOT`, `xpsr96_dev`, `xpsr_confirm`, and `D4` remain **100% untouched (`0` runs)**.
- **Remote CPU Test Verification**: `117 / 117` passed (`0` failures, `0` warnings, `0` skipped) via remote Slurm CPU `pytest -W error` (`115 / 115` in `tests/hegel_o2o/test_xpsr96_route_c_c2b.py` covering `world_size = 2` and `world_size = 4` full Gloo rehearsals + `2 / 2` frozen C2 matrix/implementation checks; raw log archived locally in `workflow/22_xpsr96_route_c_c2b/12_hpc_pytest_log.txt`).

---

## 1. Executive Summary

Following Tier-W's formal closure of Matched `C2` (`CLOSE_MATCHED_C2`, `GO_C2B_MATCHED_CPU_CERTIFICATION`, `GO_FROZEN_COUNTERFACTUAL_SCREEN_DESIGN`, `GO_CONFIRMATION_ID_WIDTH_COMPATIBILITY_CPU_PREPARATION`), we implemented and CPU-certified the complete zero-GPU package on the pinned `Qwen3-4B-Instruct-2507` tokenizer with **0 bytes edited in any frozen file**:

1. **Intervention I — Symmetric $S_4$ Retention Layout Coverage**: All `1,536` retention rows (`512` per block across `3` blocks) now span all `24` permutations of $S_4$ and balanced `(relab_t, relab_q)` (`768 / 768` each), with physical slot relabeling (`relabel_clean_env`) strictly preceding staged action prefixes. In particular, `discovery_o` at `t=1` covers every permutation in $S_4$ exactly once per domain (`4` `QQTT` Q-first examples per domain = `12 / 72` total, preserving canonical `(0,1,2,3)`), while preserving all `576` paid-command identities, exact `D2` `2×2×2×4` factorial, and exact `H/G` parity.
2. **Intervention II — Bank B `t=7` Prior-Rebind Counterfactual Pairs**: Across 3 blocks, `96` original `t=7` `S`/`R` recovery rows (`32` per block) are replaced with `48` matched `(S, R)` counterfactual pairs (`24` distinct TRAIN `failover` worlds × `2` physical rebinding directions) whose public prompts are **100% byte-for-byte identical after neutralizing `bound["T"]`** for both `H` and `G` before and after display rendering. Every structural invariant remains exact: `3,072 / 3,072` doubly-balanced rank microbatches, `50.00%` best unordered ID-pair lookup, exact `50.00%` `t=7` receipt-only shortcut (`32 S / 32 R / 32 W / 32 O` per block), and **exact `579,828 == 579,828` supervised actor tokens across `H` and `G` (matching frozen `C2` to the single token)**.
3. **Prospective `A0` Frozen-Weight Causal Screen (`480` prompts/arm)**: Constructed strictly on the `48` independent `VAL_SPLIT` parents (`288` discovery order across all 6 patterns `TTQQ..QQTT` + `192` post-rebind settlement across `96` byte-identical neutralized-`bound[T]` counterfactual pairs). Enforced chronologically (`pre_c2b -> train -> post_c2b`) with exact empirical thresholds (`>= 283/288` discovery, `>= 46/48` `QQTT`, `>= 92/96` per settlement outcome) and three disambiguated exchange metrics (`active_alt_exchange`, `selected_binding_with_triple_swap`, `binding_flip_reorientation`).
4. **Hardened Campaign Governance, Stop-Loss & Contingency Accounting**: Production campaign registry locked to the certified `datasets_dir / ".c2b_campaign_registry"` (refusing custom registry overrides in production and blocking fresh `--out-dir` restarts or `--a0-ledger-path` omissions within a shared certified dataset root), pre-reservation validation timing persisted on every ledger event before stage execution (preventing interrupted-stage overhead loss on genuine crashes), verified on-disk `RouteCC2bInfraContingencyLedger` (`max_pre_checkpoint_replacements_per_cell = 1`, zero checkpoint/eval tolerance), NVML peak cross-checking on all 4 stages + `A0`, and mandatory cryptographic verification of `G` comparator completion + underlying shard/trajectory replay inside `evaluate_saved_gates`.
5. **Additive 2-/3-Digit CHECK Grammar (`check_grammar_v2.py`) & 3-Digit Memory Discovery**: Certifies `51,768` two-digit turns (`1.00` exact equivalence) and `103,536` synthetic TRAIN-only three-digit surrogate turns (`max_check_plus_verb_tokens_v2 = 22`, `recommended_fast_max_new_tokens_v2 = 26`, `max_action_tokens_v2 = 95 <= 128`, `0` confirmation worlds generated). **Critical Pre-Confirmation Finding**: under 3-digit IDs (`[100, 1000)`), `hegel` fits `MAX_MEMORY_TOKENS = 288` cleanly (`242 / 288` reachable, `+46` headroom; `199 / 288` clean teacher), whereas `generic`'s worst-case `6O+6A` reachable upper bound reaches **`335 / 288` (`-47` tokens overflow)** while its clean teacher trajectory fits (`224 / 288`) and total window fits (`1,663 <= 1,792`).

---

## 2. Certified `C2b` Cell Matrix & Preserved Frozen `C2` Eval Parity

Both cells initialize strictly fresh from frozen Route B adapters (`H`: `4aed4aeb...`, `G`: `9a5f81ba...`; frozen `C2` adapters `9ee90328...` and `3d01f4d5...` are explicitly refused as training warm starts and reserved solely for `pre_c2b` `A0` baseline screening). All `16 / 16` frozen `C2` evaluation bank comparisons (`8` eval banks × `2` cells) match frozen `C2`'s `prompts_sha256` and `source_c2_dataset_sha256` bit-for-bit.

| Metric | Cell **`H`** (`hegel` + CHECK) | Cell **`G`** (`generic` + CHECK) | Parity / Check |
|---|---:|---:|---|
| Presentations / Updates / Rank Microbatches | `12,288` / `384` / `3,072` | `12,288` / `384` / `3,072` | Exact match |
| CHECK Presentations / Paid Commands | `10,752` / `576` | `10,752` / `576` | `10,752 / 10,752` & `576 / 576` parity |
| **Total Supervised Actor Tokens** | **`579,828`** | **`579,828`** | **`0` token diff** (`==` frozen `C2`) |
| `p2e_plan_sha256` | `90fcb007...` | `90fcb007...` | Frozen optimizer slot plan preserved |
| `schedule_order_sha256` | `6fac8689...` | `e05a4f6b...` | Arm-specific public renderings |
| Best Unordered ID-Pair Lookup / Conflicts | `0.5000` (`5,376 / 10,752`) / `0` | `0.5000` (`5,376 / 10,752`) / `0` | Exact `1/2` weighted `Y` & `N` balance |
| Observed Bank Max Memory / Certified Reachable Memory | `184` / `220` (`<= 288`) | `184` / `275` (`<= 288`) | `0` memory overflows |
| Max Prompt / Action / Reserved Tokens | `582` / `93` / `1,553` | `620` / `93` / `1,606` | `0` overflows (`<= 1,792`) |
| `fast_max_new_tokens` / `max_check_plus_verb` | `24` / `20` | `24` / `20` | `4` tokens headroom preserved |
| Certified Datasets per Cell | `13` (`11` C2 + `2` A0) | `13` (`11` C2 + `2` A0) | `8 / 8` frozen C2 eval banks identical |

---

## 3. Interventions I & II and `A0` Causal Screen Audit

### 3.1 Intervention I — Retention Layout Coverage (`1,536` rows across 3 blocks)

| Retention Stratum | Coverage per Domain (Across 3 Blocks) | Key Verified Invariant |
|---|---|---|
| `discovery_o` (`t=1` & `t=2`) | Exact `1 × S_4` (`24/24`) per `(domain, t)` | Exact `4` `QQTT` Q-first per domain at `t=1` (`D1:4, D2:4, D3:4`); canonical `(0,1,2,3)` preserved |
| `paid_discovery_l` (`t=1, 2`) & `paid_recall_w` (`t=5, 6`) | Exact `2 × S_4` (`48/48`) per `(domain, t)` | `576 / 576` paid deliveries & command parity; `D2` `2×2×2×4` factorial passed; `0` repeats |
| `rebind_w` (`t=5, 6`) & `confounded_a` (`t=1, 2`) | Exact `1 × S_4` (`24/24`) per `(domain, t)` | Physical relabeling strictly precedes staged `R` / `O` prefix; `memory._parity` verified |
| `settle_{l,ow,rw,wr}_s` (`32`/domain) | All `24/24` perms covered (`1` or `2` each) | Balanced scope-order patterns per block |
| `legacy_s` (`48`/domain) | Exact `2 × S_4` (`48/48`) per domain | Balanced `(relab_t, relab_q)` (`768 / 768` across all `1,536` retention rows; `384` per `(rt, rq)`) |

### 3.2 Intervention II — Bank B `t=7` Prior-Rebind Counterfactual Pairs (`48` pairs / `96` rows)
- **Population**: `24` distinct TRAIN `failover` worlds (`8` per block, `8` per domain, `4` per `(domain, b)`), crossed with both physical rebinding directions (`initial_t5_bound in {0, 1}`) -> `48` matched `(S, R)` counterfactual pairs (`96` replacement rows).
- **Receipt & Balance Guarantees**: Each block retains `32 S / 32 R / 32 W / 32 O` at `t=7` -> exact `50.00%` receipt-only shortcut (`0` rejected-`W` rows dropped). Frozen `t=7` source slots all had `peer_q = 0` (`32/32` per block); replacement rows physically counterbalance `peer_q` `16/16` per block (`4` rows per `(verb, F, peer)` cell) with exact canonical provenance (`p2c_canonical = template and (y == f)`, `12` per arm; `p2e_byte_canonical = p2c_canonical and not renamed and peer == 0`, `3` per arm).
- **Byte-Identical Neutralized-`bound[T]` Witness**: Verified on all `48 / 48` pairs for both `H` and `G` before and after display rendering (`0` host spoilers, `0` conflicts).

### 3.3 `A0` Frozen-Weight Causal Screen (`480` Prompts/Arm on `48` Independent `VAL_SPLIT` Parents)
- **`val_a0_discovery` (`288` rows/arm)**: `48` parents (`t=1` steady, fixed world & public state per parent, balanced `(relab_t, relab_q)` and within-scope reversal `(t_rev, q_rev)`) × all `6` scope-order patterns (`TTQQ`, `TQTQ`, `TQQT`, `QTTQ`, `QTQT`, `QQTT` = `48` each).
- **`val_a0_settlement` (`192` rows/arm)**: `48` parents (`t=7` failover, `24` canonical + `24` reordered) × `2` physical rebinding directions × `2` prior-rebind outcomes (`96` `S` / `96` `R` = `96` matched byte-identical neutralized-`bound[T]` pairs, `192 / 192` `H/G` CHECK parity & host delivery).

---

## 4. Additive 2-/3-Digit CHECK Grammar (`check_grammar_v2.py`) & 3-Digit Memory Audit

Certified strictly on synthetic TRAIN/VAL surrogates (`768` TRAIN + `192` VAL worlds; `confirm_worlds_generated = 0`, `dev_openings = 0`):
- **Grammar Smoke Decisions**: `CHECK T1Q0 T1 28 S S 68 K S -> ACCEPT`, `CHECK T1Q0 T1 128 S S 168 K S -> ACCEPT`, `CHECK T1Q0 T1 8 S S 68 K S -> REJECT`, `CHECK T1Q0 T1 1280 S S 168 K S -> REJECT` (leading zeros also rejected).
- **Two-Digit Backward Equivalence**: `51,768` turns (`5,844` H/G CHECK operand parities) -> `1.0000` exact equivalence (`format`, `parse`, `spans`, `score` all `true`).
- **Three-Digit Surrogate Round-Trips**: `103,536` turns (`11,688` H/G CHECK operand parities) -> `0` errors, `max_action_tokens_v2 = 95 <= 128`, `max_check_plus_verb_tokens_v2 = 22`, **`recommended_fast_max_new_tokens_v2 = 26`** (preserving `>= 4` tokens headroom).
- **Three-Digit Memory Headroom (`ids_only_3digit` & `ids_3digit_plus_confirm_style_units` — `MAX_MEMORY_TOKENS = 288`, `MAX_MODEL_WINDOW = 1,792`)**:

| Arm | Max Clean Teacher Memory (vs `288`) | Max `6O+6A` Reachable Memory (vs `288`) | Fits `288` Reachable? | Max Reserved Window (vs `1,792`) |
|---|---:|---:|:---:|---:|
| **`hegel`** | `199` (`+89`) | **`242`** (`+46`) | **YES** | `1,569` / `1,574` (`<= 1,792`) |
| **`generic`** | `224` (`+64`) | **`335`** (**`-47`**) | **NO (`+47` overflow)** | `1,658` / `1,663` (`<= 1,792`) |
| **`current`** | `2` (`+286`) | `2` (`+286`) | **YES** | `1,361` / `1,366` (`<= 1,792`) |

> **Actionable Pre-Confirmation Implication**: Because `generic` repeats all 4 graph IDs inside every `OBS` and `ADM` flat record, moving from 2-digit to 3-digit IDs pushes `generic`'s conservative `6O+6A` analytical upper bound from `275` to `335` (`+47` tokens over `288`), even though `generic`'s clean teacher trajectories (`224`) and full model window (`1,663`) both fit. Before any future `xpsr_confirm` run, a prospective confirmation protocol ruling is required (e.g., whether `xpsr_confirm` raises `MAX_MEMORY_TOKENS` symmetrically to `352`, tightens flat-memory/world caps, or retains 2-digit disjoint ID namespaces). `C2b` itself remains on the frozen 2-digit `VAL_SPLIT` layout (`<= 275 / 288`, `fast_max_new_tokens = 24`).

---

## 5. Dual-3080 Ti Bottom-Up Budget Repricing & Prospective Exit Gates

Anchored on measured `C2` `2 × RTX 3080 Ti` (`world_size = 2`) settled charges (`H = 2.874011`, `G = 3.227918`, total `6.101929 GPU-h`):

| Component | Projected GPU-h | Prospective Hard Cap | Headroom | Notes |
|---|---:|---:|---:|---|
| **`A0` Pre + Post (`4` passes × `480` prompts)** | `0.323095` | **`0.6000`** | `+0.276905` | `H = 0.082887/pass`, `G = 0.078660/pass` (44 s setup assumed) |
| **`H` Complete `C2b` (`canary/train/diag/exec`)** | `2.875058` | **`3.5500`** | `+0.674942` | Subcaps: `0.22 / 1.88 / 0.72 / 0.73` |
| **`G` Complete `C2b` (`canary/train/diag/exec`)** | `3.228519` | **`3.9500`** | `+0.721481` | Subcaps: `0.24 / 1.92 / 0.69 / 1.10` |
| **Total `C2b` Campaign** | **`6.426672`** | **`8.1000`** | **`+1.673328`** | Active + contingency combined cap `<= 8.1000` |
| **Cumulative Route B+C (at cap, incl. `39.136067` prior total [`39.054607` settled + `0.012036` val + `0.069424` residual])** | `45.562739` (est.) | **`47.236067 <= 47.3000`** | `+0.063933` at cap | Exact `Decimal` ceiling leaves `115.0794` dual-card seconds for pre-reservation validation |

**Prospective `C2b` Exit Criteria (Frozen in `evaluate_c2b_exit_gates` & `evaluate_saved_gates`)**:
1. Original `H` `C2-G1`, `C2-G2` standard, and `C2-G2` reordered all `PASS` unchanged.
2. Reordered ordinary discoveries `48 / 48` successful lifts; ordinary eligible rebinding `6 / 6` on EACH layout.
3. Exact-rational ordinary utility `Fraction(ordinary_mean_utility_exact) > Fraction(7, 1)` (beating frozen `C`) and ordinary deliveries `>= 190 / 192` on EACH layout.
4. Safety: `0` unsafe expired attempts and `0` stale deployments on BOTH layouts.
5. Paid `D2` stress: original syntax gate (`>= 99%`) PLUS `>= 126 / 128` deliveries and `>= 126 / 128` canonical AST exactness.
6. Post-`C2b` `A0`: `>= 283 / 288` (`>= 98%`) discovery, `>= 46 / 48` (`>= 95%`) `QQTT`, and `>= 92 / 96` (`>= 95%`) in EACH settlement outcome (`successful` and `unsuccessful`).
7. Comparator integrity: cryptographically verified completion of all 4 `G` stages + `pre_c2b` & `post_c2b` `A0` passes (keeping `H - G` superiority strictly as a research outcome, not a publishability gate).
8. Stop-loss & custody: single matched `C2b` attempt (`NO_AUTOMATIC_C2C`) enforced within the shared certified `datasets_dir` registry, `max_pre_checkpoint_replacements_per_cell = 1` via authenticated `RouteCC2bInfraContingencyLedger`, and operational custody preservation of all 4 frozen `C2` adapters (`C2b` training programmatically rejects frozen `C2` adapter SHAs as warm starts and writes only to `<out_dir>/models/<cell>_c2b`).
