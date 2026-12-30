# XPSR-96 Route C — Matched 4-Cell Comparative `C2` (`xpsr96_route_c_c2_v1`) CPU Certification & Bottom-Up Repricing Report

- **Protocol**: `xpsr96_route_c_c2_v1`
- **Authorization State**: **`CPU_CERTIFIED_0_GPU_H`** | **`HOLD_C2_GPU_PENDING_EXPLICIT_SIGNOFF`** (`gpu_execution_authorized: false`)
- **Active Branch**: `feat/hegel-o2o-universal` (strictly additive: 6 brand-new files, `0` edits to any existing tracked file)
- **GPU Hours Spent on `C2`**: **`0.000000 GPU-h`** (cumulative settled Route B+C remains **`26.789676 / 40.0000 GPU-h`** -> **`13.210324 GPU-h`** remaining)
- **Custody**: `dev_openings = 0`, `rloo_updates = 0`, `30 / 30` zero custody intersections; `DEV-128`, `SEALED_CONFIRM`, `LOCKED_PILOT`, `CONFIRMATION_PROTOCOL_SPEC`, `xpsr96_dev`, and `D4` remain **100% sealed (`0` runs)**
- **Published CPU Certificate**: `docs/hegel_o2o/xpsr96_route_c_c2_cpu_certificate.json`
  - On-disk file SHA-256: `7065e2cba30170a124f0f9132048f4d442197ab3d055fa4c99cfbb7ddeb3ff95`
  - Canonical `evidence_sha256`: `6596ca6718e5397b40ed0425407239344e795459fd0cd4d6b28b35fb9636e721`
  - Bound implementation modules (`17/17` verified on-disk SHA-256 match, including all 14 frozen P2e modules + 3 new C2 modules):
    - `route_c_c2_protocol.py`: `327c01ee5192edee2094f74d9c77ee57768f874c01c2c67444483b362ab85eb6`
    - `route_c_c2_data.py`: `bd96a8f20e1832260885e8190a7ad17dfd033b4bb7aafad8e87ac224300a4b71`
    - `route_c_c2_runner.py`: `a3eeb65e1b3b1962f6f26931f4975cb086698240d3217f7d34c9c99a9e309d50`
- **Verification**:
  - Remote pinned-Qwen3-4B 4-cell CPU certification: **PASS** (`passed: true`, 44/44 dataset manifests consistent, `0` conflicts/overflows)
  - Remote `pytest -W error`: **`87 / 87`** PASS (`tests/hegel_o2o/test_xpsr96_route_c_c2.py`, `643.10s`, incl. 4-rank Gloo checked & bare rehearsals) + **`34 / 34`** PASS (`tests/hegel_o2o/test_xpsr96_route_c_c3p2e.py`, `484.17s`) = **`121 / 121` PASS**
  - Independent static read-only Tier-1 Codex `gpt-6.3-astra @ ultra` forensic audit (3-round closure: Round 1 caught 5 P0 + 5 P1 -> Round 2 verified 5/5 P0 closed, caught 3 P1 -> Round 3 verified 3/3 P1 closed): **`VERDICT: PASS (P0=0, P1=0)`**

---

## 1. Frozen 4-Cell Comparative Matrix & Matching Proof

All four cells initialize **freshly** from the frozen Route B Stage-1 adapters under parent ledger SHA-256 `904e2b5ae9b4637bc74b51eca494704d03964c2f31640b986f5b04849e4e382a` (the archived `C3-P2e` adapter `6d8dbd77...` is NOT reused). All four cells share the exact 3-block `384`-update schedule (`12,288` presentations, batch `32`, microbatch `4`, `lr = 5e-5`, `warmup = 16`, `constant_until = 320`, cosine to `1e-5`, `fp16`, `grad_diag_steps = (1, 64, 128, 192, 256, 320, 384)`).

| Cell | Interface (`arm`) | Frozen Route B Source Adapter SHA-256 | CHECK Mode | Loss Objective | Supervised Actor Tokens | Delta vs `H` |
|---|---|---|---|---|---:|---:|
| **`H`** | `hegel` (structured certificates) | `4aed4aebcc2ffe9c7da2738c3affc2e1750a16a3f451e92858fe0be7a1226da8` | 9-field `CHECK` | `0.35 check + 0.40 verb + 0.25 wire` | **579,828** | `0` |
| **`G`** | `generic` (lossless flat log) | `9a5f81ba69e09e27063007669d5439fb3849aa188d449a1c078159eb918d07cb` | 9-field `CHECK` | `0.35 check + 0.40 verb + 0.25 wire` | **579,828** | `0` |
| **`C`** | `current` (stateless view) | `ced2fb78df2b54f3d60edec160f2a5b50d04e4d1743eec06f63d01f07dae592b` | 9-field `CHECK` (`old_a="?"`, `old_b="?"`) | `0.35 check + 0.40 verb + 0.25 wire` | **322,907** | `-256,921` |
| **`H_minus`** | `hegel` (structured certificates) | `4aed4aebcc2ffe9c7da2738c3affc2e1750a16a3f451e92858fe0be7a1226da8` | Disabled (bare JSON) | `(8/13) verb + (5/13) wire` | **386,292** | `-193,536` |

### Certified Cross-Cell Matching Invariants (`matching_audit.passed = true`)
- **`H` vs `H_minus`**: **`12,288 / 12,288`** identical semantic presentations, **`12,288 / 12,288`** byte-identical prompts, **`12,288 / 12,288`** identical wire commands, identical `semantic_order_sha256` (`bdaf7c2e6c8aafb20840b42c91a89fc37e9222361feb555464e7ba9ad827bcef`), and identical compact-wire validation on CHECK-eligible turns (`P0-5`). Exact actor-token difference is **`-193,536`** (`-18` CHECK tokens across all `10,752` CHECK-eligible slots).
- **`H` vs `G`**: **`10,752 / 10,752`** exact 9-field CHECK operand parity and **`579,828 == 579,828`** identical supervised actor token volume. `Generic` layout reordering preserves within-scope chronological order (including same-timestamp `OBS`/`ADM` order required by frozen `GenericPublicTeacher`) while permuting cross-scope flat-event interleaving and all four `@id+pin` pairs per flat event. `Hegel` layout reordering preserves untied frozen P2e displays byte-for-byte (`source_p2e_eval_prompt_sha256s` exact match) while preserving same-`(scope, t)` relative order for legal off-policy dual-admission histories (`P0-3`).
- **`C` (`current`)**: Supervised strictly by stateless `B1bPublicTeacher("current")` (`old_a = "?"`, `old_b = "?"`, **`0`** hidden-history label conflicts across all `12,288` training presentations and all evaluation banks). Both `?` placeholders are explicitly scored; unobservable peer-mask invariance (`G1` and `val_paid_d2_stress`) and zero-denominator historical rebind metrics are marked `None` / `"N/A"`.
- **Pinned Qwen3-4B Reachable Token Bounds (`192` TRAIN-val worlds, `0` Overflows Across All Interfaces)**:

| Interface | Max Reachable Memory (Cap `288`) | Max Reachable Prompt | Max Reserved (`+128`, Window `1792`) | Preflight Conflicts / Overflows |
|---|---:|---:|---:|---:|
| `hegel` | `220` | `1,425` | `1,553` | `0 / 0` |
| `generic` | `275` | `1,478` | `1,606` | `0 / 0` |
| `current` | `2` | `1,229` | `1,357` | `0 / 0` |

---

## 2. Certified Balanced 512-Row Retention, Reordered Closed-Loop Execution & Paid D2 Stress

### 2.1 Balanced 512-Row Retention Per Block (Rotating Across Blocks `0, 1, 2`)
Exact port of `XPSR96_C2_paid_replay.py` integrated into the 64 mixed updates per block (`64 × 8 = 512` slots/block, `1,536` total retention presentations), preserving **100%** of the frozen `C3-P2e` CHECK curriculum (`p2e_plan_sha256 = 90fcb007...`, `384 / 384` balanced updates, `3,072 / 3,072` doubly balanced rank microbatches, exact `5,376 / 10,752 = 50.00%` best unordered ID-pair lookup):
- **Paid phases**: `paid_recall_w = 96/block` (`32`/domain, exact D2 `2 times × 2 outer_rank × 2 bindings × 4 peer_masks = 32`), `paid_discovery_l = 96/block` (`32`/domain, exact D2 `2 times × 2 outer_rank × 2 bindings × 4 examples = 32`), **`192` distinct TRAIN parents per block**, `paid_parent_phase_t_repeats = 0` across all 3 blocks, and **`576 / 576` identical delivered paid commands** across `hegel`, `generic`, and `current`.
- **Non-paid phases (`320/block`)**: `discovery_o = 48`, `rebind_w = 48`, `legacy_s = 48`, `confounded_a = 48` (`16`/domain each), and `settle_{l,ow,rw,wr}_s = 32` each (rotating `10/11/11` across blocks for exact `32/32/32` per domain across 3 blocks), with `nonpaid_parent_phase_repeats = 0`.

### 2.2 Independently Frozen Reordered Closed-Loop Execution (`val_reordered_exec_subset`)
- Covers all `288` episodes (`24` ordinary worlds × `8` episodes = `192` + `96` pin-orbit episodes) under independently frozen physical-slot relabeling (`relabel_clean_env` on `T` and `Q`), non-identity display-vector permutation, and deterministic header permutation preserved across **every turn** of the multi-turn episode, continuing strictly from the **model's own actual previous actions** (`0` teacher forcing, `0` host operand interventions).
- Turn 0 of all `96` reordered pin-orbit episodes matches `reordered_val_cubes` **byte-for-byte** (`96/96`), enabling exact `96/96` fast-vs-full parity on BOTH standard and reordered layouts.
- Certified teacher replay across all 4 cells: **`288 / 288` deliveries**, `0` integrity errors, `30` frozen initial-state `eligible_rebind_opportunities` (`30/30` delivered rebind reuse on `H`, `G`, `H_minus`; `0` / `N/A` on stateless `C`).

### 2.3 Separately Balanced Paid D2 AST Invariance Stress Battery (`val_paid_d2_stress`)
- **`128` rows** (`64` `paid_discovery_l` + `64` `paid_recall_w`) built exclusively from the 16 TRAIN-val D2 parents (`0` DEV worlds, `0` TRAIN prompt overlap, `0` lexical unit overlap with TRAIN/VAL/DEV).
- Independently varies **4 novel lexical unit pairs** (`K7_0/M7_0`, `X9_0/Z9_0`, `P5_1/Q5_1`, `A8_1/B8_1`, assigned strictly independently of target `outer_rank` conditional on `(t, b, peer_mask)` — `P0-4`) and **4 irrelevant peer masks** while keeping the canonical D2 AST identical (`8` distinct targets = `2 phases × 2 scopes × 2 outer_ranks`).
- Evaluated on **single-attempt greedy generation (`MAX_NEW_TOKENS`, zero retries, zero host repair)**, scoring both semantic canonical AST normalization (`normalize_ast`) and literal wire equality separately (`P1-3`), alongside neutral-host admission and settlement delivery (`128 / 128` certified teacher deliveries across all 4 cells).

### 2.4 Prospective Gates & Distinct Exchange Metric Naming
- **Distinct exchange names**: `binding_flip_reoriented_rate` (frozen P2b metric requiring an accompanying binding flip) is strictly separated from `unordered_triples_correct_rate` (P2e metric permitting correct binding with swapped triples).
- **`C2-G1`**: Retains all applicable frozen diagnostic criteria for `H`, `G`, `C` (plus `?` placeholder fidelity on `C` and N/A for unobservable `Current` peer invariance), and restores all 7 applicable frozen routing/sensitivity/worst-domain criteria + original verb/NLL thresholds on `H_minus` (`P0-2`).
- **`C2-G2`**: Gates standard and reordered layouts **separately** (`ordinary_episodes == 192`, `pin_orbit_episodes == 96`, `parity_count == 96`, `syntax_valid_rate >= 99%`, `exec_valid_rate >= 95%`, `discovery_lift_rate >= 95%`, `delivered_rebind_reuse_rate_of_eligible >= 90%` on `30` frozen initial-state opportunities for `H`/`G`/`H_minus` — explicitly allowing delayed recovery without conflating eligible vs aggregate numerators — `paid_d2_first_attempt_ast_syntax_rate >= 99%` pooled on `128` stress rows, `0` unsafe/stale/host-intervention/replay/integrity errors).
- **Comparative Unlock & Production Custody**: `diag_eval` signs an HMAC receipt binding `diag_completed=true` and `c2_g1` so comparative controls (`G`, `C`, `H_minus`) still yield complete closed-loop operational comparisons even if a control misses `C2-G1` (optional `--require-g1-pass` supported). Production `_checked_banks()` enforces byte-identical SHA-256 against the published C2 certificate as independent regular files (`P0-1`), and `RouteCC2Ledger` enforces single-use stage locks, closed-prefix rejection (`c3p1..c3p2e`), preliminary-vs-settled pricing separation (`P1-4`), and 48× preparation extrapolation in canary repricing (`P1-C`).

---

## 3. Bottom-Up Per-Cell Token Census & GPU-Hour Repricing (4 × RTX 2080 Ti Anchor)

Anchored directly to the settled `C3-P2e` 4 × RTX 2080 Ti run (`2.964399 GPU-h`: `canary = 0.157704`, `train = 1.883558` at `4,886,711` prompt + `571,005` actor tokens, `diag_eval = 0.539888` across `500` batches, `exec_eval_288ep = 0.383249` across `618` turns / `19,968` actor tokens, `setup = 44.0s`/stage) and scaled by each cell's certified prompt tokens, actor tokens, diagnostic batches (`512`, adding width-4 parity batches for the 96 reordered orbit prompts), and closed-loop teacher-trajectory turns (`standard 288 ep + reordered 288 ep + paid D2 stress 128 turns`):

| Cell | Train Prompt Tok | Train Actor Tok | Exec Turns (Std + Reord + D2) | Canary GPU-h | Train GPU-h | Diag Eval GPU-h | Exec Eval GPU-h | **Projected Cell Total GPU-h** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`H`** | `4,897,021` | `579,828` | `618 + 618 + 128` | `0.187629` | `1.889990` | `0.551672` | `0.807332` | **`3.436623`** |
| **`G`** | `5,120,949` | `579,828` | `618 + 618 + 128` | `0.190004` | `1.965266` | `0.559525` | `0.816017` | **`3.530811`** |
| **`C`** | `3,930,964` | `322,907` | `720 + 720 + 128` | `0.177429` | `1.478873` | `0.513309` | `0.799950` | **`2.969561`** |
| **`H_minus`** | `4,897,021` | `386,292` | `618 + 618 + 128` | `0.172302` | `1.824931` | `0.281166` | `0.692254` | **`2.970652`** |

### Campaign Matrix Totals vs Reconciled Remaining Envelope (`13.210324 GPU-h`)

| Campaign Matrix | Expected Total GPU-h | Delta vs `13.210324` | With `+15%` Reserve GPU-h | Delta With Reserve | Fits Remaining `13.210324`? |
|---|---:|---:|---:|---:|---|
| **3-Cell (`H + G + C`)** | **`9.936995`** | `-3.273329` | **`11.427545`** | `-1.782779` | **YES (incl. 15% reserve)** |
| **4-Cell (`H + G + C + H_minus`)** | **`12.907648`** | **`-0.302676`** | **`14.843795`** | **`+1.633471`** | **Expected YES; +15% reserve needs `+1.64 GPU-h` amendment** |

> **Key Operational Finding**: Because `C` (`322,907` actor tokens) and `H_minus` (`386,292` actor tokens, `7,808` fast-diag actor tokens vs `78,080`) are substantially cheaper than `H`/`G`, the **expected** 4-cell campaign (`12.907648 GPU-h`) is `0.302676 GPU-h` *below* the remaining `13.210324 GPU-h` envelope (`0.483 GPU-h` below the earlier rough `13.39 GPU-h` planning estimate), while preserving a full 15% safety reserve (`14.843795 GPU-h`) requires a modest explicit envelope amendment of **`+1.65` to `+2.00 GPU-h`** (bringing the Route B+C ceiling from `40.0000` to `41.65–42.00 GPU-h`).

---

## 4. Requested Sign-Off & Explicit GPU Hold Boundary

All CPU design, 4-cell certification, remote `121 / 121` `pytest -W error` verification, and independent 3-round static forensic auditing (`P0 = 0, P1 = 0`) are **100% COMPLETE**. **Zero `C2` GPU jobs have been launched** (`gpu_execution_authorized = false`).

We request Tier-W verification of the certified 4-cell CPU release and ruling on the exact GPU execution authorization & budget envelope to present to the user:
1. **Option 1 (Recommended — Full 4-Cell `H + G + C + H_minus` With Explicit `+1.80 GPU-h` Reserve Amendment -> `15.00 GPU-h` C2 Cap / `41.80 GPU-h` Route B+C Envelope)**: Run all 4 matched cells sequentially (`H` -> `G` -> `C` -> `H_minus`, each gated by its live 4-card canary repricing before `train-c2`), preserving the full `+15%` safety buffer (`14.8438 <= 15.00 GPU-h`) and answering BOTH architectural (`H` vs `G` vs `C`) and mechanism (`H` vs `H_minus`) questions cleanly.
2. **Option 2 (Sequential 3-Cell First `H + G + C` Within Existing `13.210324 GPU-h` -> Conditional `H_minus` From Measured Underspend)**: Authorize `H`, `G`, and `C` first (`9.9370` expected / `11.4275` with 15% reserve, strictly inside `13.210324 GPU-h` with zero amendment), then evaluate after `H+G+C` settle whether remaining live balance covers `H_minus` (`~2.97 GPU-h`) directly or needs a tiny top-up.
3. **Option 3 (Strict 3-Cell Only `H + G + C`, Cap `11.50 GPU-h`, Defer `H_minus`)**: Keep strictly inside `13.210324 GPU-h` with `~1.7–3.3 GPU-h` reserve preserved for post-C2 diagnostics.

---

## 5. Addendum — Mathematically Equivalent `world_size in (2, 4)` Execution Release & User Option-1 Authorization

Following Tier-W's formal `PASS_MATCHED_C2_CPU_CERTIFICATION` / `RECOMMEND_OPTION_1_FULL_FOUR_CELL` ruling on `657608fbb61f05d2e8336a58f9cca083a526fed7` (`15/15` independent checks PASS, `0` blocking defects), the user explicitly authorized **Option 1 (Full 4-Cell `H + G + C + H_minus`, `+1.8000 GPU-h` reserve amendment -> `15.0000 GPU-h` C2 hard cap / `41.8000 GPU-h` cumulative Route B+C ceiling)** and directed LLM GPU execution onto dual-card `RTX 3080 Ti 12 GB` hosts.

- **Additive Execution Compatibility Patch (3 `C2` files only; `0` edits to `route_c_c2_data.py` or any frozen pre-C2 file)**:
  - `route_c_c2_runner.py` (`52887c0c3551128caa3f0084acf7c5c1c6317c527762335ff7e41f7b94c3dbee`): Exact 2-rank vs 4-rank mathematical equivalence in `_update()` (mapping `rank in (0, 1)` to lanes `(rank, rank + 2)`, preserving all 8 certified 4-row `(Y, N)` microbatches, scaling loss by `world_size` for identical 32-row DDP full-batch gradients, and inverting lane permutation for exact 32-row metric reconstruction), plus `_c2_production_monitor` enforcing `world_size` distinct valid physical GPU UUIDs and `nvml_peak_bytes <= 9.50 GB` while setting `nt._MONITOR` for clean adapter restoration.
  - `route_c_c2_protocol.py` (`b6feb38ca59faabb8bff48529fc3efbaf4384c5ce3efb106adbabb9ecce8cadf`): Locks `world_size in (2, 4)` inside `RouteCC2Ledger` across all 4 stages (`1800 s/GPU-h` on 2 GPUs, `900 s/GPU-h` on 4 GPUs), rejecting mixed 2/4-GPU stages while keeping frozen Route B source SFT verification at `PROD_WORLD_SIZE = 4`.
  - `tests/hegel_o2o/test_xpsr96_route_c_c2.py`: Expanded to **`96 / 96`** remote `pytest -W error` PASS (`739.48s`), directly verifying 2-rank vs 4-rank update equivalence, 2-rank checked campaign, 4-rank checked & bare campaigns, `world_size`-bound ledger metering, and 2-rank NVML monitor enforcement.
- **Re-Certified Published CPU Certificate (`docs/hegel_o2o/xpsr96_route_c_c2_cpu_certificate.json`)**:
  - Updated on-disk file SHA-256: `ed245c4306f608bd14cf0afc2afbc98e92a3f34c919855d2cadd0011fb201b9c`
  - Updated canonical `evidence_sha256`: `c6930420df7d0c3ad40dfcee89e5d5d01dc418c28230305af256b9794c1e94a6`
  - All `44/44` dataset manifests, `30/30` zero custody overlaps, token counts, and bottom-up repricing remain byte-identical to `657608fbb`.
  - Independent read-only Codex `gpt-6.3-astra @ ultra` audit (`17_codex_c2_2gpu_audit_report.md`): **`P0 = 0`** (stale cert `P1-2` closed by `ed245c43...`; card-name relaxation `P1-1` triaged as non-blocking P2 so `RTX 3080 Ti` runs with full UUID + NVML logging).
- **Authorized Execution Plan (All 4 Live Canaries First)**:
  - Exact Tier-W `--stage-caps-json` (identical across all 4 stages of each cell):
    - `H`: `{"canary": 0.30, "train": 2.30, "diag_eval": 0.80, "exec_eval": 1.60, "total": 3.99}`
    - `G`: `{"canary": 0.30, "train": 2.40, "diag_eval": 0.80, "exec_eval": 1.70, "total": 4.10}`
    - `C`: `{"canary": 0.30, "train": 1.90, "diag_eval": 0.75, "exec_eval": 1.60, "total": 3.46}`
    - `H_minus`: `{"canary": 0.30, "train": 2.25, "diag_eval": 0.50, "exec_eval": 1.60, "total": 3.45}`
  - Policy: Run all 4 live canaries first (`G`, `H`, `C`, `H_minus`; max `<= 1.20 GPU-h`), verify `repricing_passed == true` in every **settled** ledger before ANY `train-c2`, run comparative `exec-eval-c2` WITHOUT `--require-g1-pass` (preserving any scientific `C2-G1` FAIL as evidence), and keep `DEV-128`, `SEALED_CONFIRM`, `LOCKED_PILOT`, `CONFIRMATION_PROTOCOL_SPEC`, `xpsr96_dev`, `D4`, and `RLOO` 100% sealed (`0` runs).

