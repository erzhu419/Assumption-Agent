# XPSR-96 Unified `K=352` Frozen-Adapter Evaluation — CPU Certification Report (`xpsr96_k352_eval_v1`)

## 1. Executive Summary & Governance Locks

Following Tier-W's formal closure of Matched `C2b` (`PASS_TIER_W_MATCHED_C2B_AUDIT`, `CLOSE_MATCHED_C2B`, `FREEZE_H_C2B_AND_G_C2B`, `GO_K352_UNIFIED_EVALUATION_CPU_CERTIFICATION`, `RECOMMEND_FROZEN_XPSR96_DEV_BEFORE_CONFIRMATION`, `HOLD_ALL_GPU_PENDING_SEPARATE_AUTHORIZATION`), this document certifies **Phase 1 (Zero-GPU CPU Preparation & Certification)** for the strictly additive unified `K=352` frozen-adapter evaluation harness (`xpsr96_k352_eval_v1`).

| Governance / Certification Field | Certified Value |
| :--- | :--- |
| Protocol | `xpsr96_k352_eval_v1` |
| CPU Certification Verdict | **`PASS` (`passed = true`)** |
| GPU Execution Authorization | **`false` (100% HELD pending Tier-W CPU sign-off + separate user GPU authorization)** |
| Confirmation Worlds Generated (`xpsr_confirm`) | **`0`** (`CONFIRMATION_PROTOCOL_SPEC` untouched & hash-verified) |
| DEV Model Inferences Run | **`0`** (CPU public-teacher & tokenization certification only) |
| Training / Optimizer / RLOO Updates | **`0`** (strictly evaluation-only modules; frozen adapters immutable) |
| `xpsr96_dev` Historical Exposure Tag | **`previously_exposed_route_ab_dev_split = true`** (non-confirmatory promotion gate) |
| Prior Certified Implementation Diff (`23` modules) | **`0` bytes modified (`23 / 23` SHA-256 matched)** |
| Extended Implementation Closure | **`26 / 26` modules** (`+3` additive `k352_eval_{protocol,data,runner}.py`) |
| Pinned Tokenizer | **Verified `Qwen3-4B-Instruct-2507` (`pinned = true`, `assets_verified = true`)** |
| CPU Certificate SHA-256 (`docs/hegel_o2o/xpsr96_k352_eval_cpu_certificate.json`) | `9aa507dac710f0e9ea69cacd1b4aa602a6ef55c3a303f4f17f81ac240df45683` |
| CPU Certificate Internal `evidence_sha256` | `600a9b6fb9cfee2be2f8bd8eeb05d4e21d053a1b1b3e5e627398b705bc4cb3bc` |
| Source Frozen `C2` CPU Certificate SHA-256 | `ed245c4306f608bd14cf0afc2afbc98e92a3f34c919855d2cadd0011fb201b9c` |
| Source Frozen `C2b` CPU Certificate SHA-256 | `5f70841cd7a07408bf0c39ca5bc971807a9835a0f896e363b8e97013b73416a3` |
| Remote Slurm CPU `pytest -W error` Suite | **`95 passed in 94.08s` (`92` in `test_xpsr96_k352_eval.py` + `3` frozen closure/privacy tests; `0` failed, `0` warnings, `0` skipped; includes real 2-rank Gloo rehearsal)** |

### Strictly Additive Code Inventory (`26 / 26` Closure)

All `23` existing certified modules under `hegel_o2o/cross_domain_revision/`, all existing tests, and all closed Route B / `C2` / `C2b` certificates and reports remain byte-for-byte unchanged (`git diff 0b7e652be --stat` empty on all pre-existing files). Exactly four additive code/test files exist (`k352_eval_data.py` and all `15 / 15` certified dataset SHA-256 digests are bit-for-bit identical to `b9211d8f7`):

| File | Lines | SHA-256 |
| :--- | ---: | :--- |
| `hegel_o2o/cross_domain_revision/k352_eval_protocol.py` | 697 | `3e3bbb5db9a316115d6626fbef897bdb1b8f8f56b801767c899cb3ce9e688064` |
| `hegel_o2o/cross_domain_revision/k352_eval_data.py` | 823 | `e0e8e89d46d7f2417ad28a47d41ad8bacde5004261e4277eba64975163a21f2f` |
| `hegel_o2o/cross_domain_revision/k352_eval_runner.py` | 786 | `882a1055a984d1d6b0555bd5739df2a664b16226a2e36af2198f24dacd0f94e5` |
| `tests/hegel_o2o/test_xpsr96_k352_eval.py` | 1,396 | `d16b4f03265e16dc8ee0afcd5b80b0568ea1aee81bafffd115fc4ace5bc1eba7` |

### Permanently Frozen Evaluation Adapters (Read-Only Pins)

| Cell | Arm | `check_enabled` | `historical_memory` | Source Protocol | `adapter_sha256` | Checkpoint / Stamp SHA-256 |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- |
| `H` | `hegel` | `true` | `true` | `xpsr96_route_c_c2b_v1` | `a18375e43f03629ab96108b370de6a69976a1f9de60d81e0b26156b0bf3bfe98` | ckpt `91c17ff7cce1ecca...` / stamp `1575879318358cd7...` |
| `G` | `generic` | `true` | `true` | `xpsr96_route_c_c2b_v1` | `fc7a48c772471c37f19fa431d4e93e7f6aaa38c8975204fee27141bbb8716d6c` | ckpt `c80f9398c3cb2996...` / stamp `2bb78d88a91a2091...` |
| `C` | `current` | `true` | `false` | `xpsr96_route_c_c2_v1` | `1c37b6769ac7b2d549e08df7c5179d4aa1930887292a658b184269046a3969d5` | — |
| `H_minus` *(deferred reference)* | `hegel` | `false` | `true` | `xpsr96_route_c_c2_v1` | `5c8ca6dacf3f940421d50b26137f49cec95fda298d14cc98ecec5fd658b5c92b` | Deferred per `DEFER_H_MINUS_C2B` |

---

## 2. Verification of `G_c2b` Opposite-Scope Alternate-Slot Provenance (Tier-W Section 2.4)

In its Matched `C2b` closure ruling (Section 2.4), Tier-W asked us to verify directly from the frozen `G_c2b` `reordered_val` predictions and prompt bank whether the `64` isolated alternate-slot errors (`58` correct-verb + `6` wrong-verb) were exact opposite-scope `(id, old, live)` triple copies versus partial or non-opposite errors.

`audit_isolated_alt_slot_provenance` was executed deterministically on CPU inside `certify-k352-cpu` against the complete `1,536`-row frozen `C2b` `reordered_val` bank (`bank_sha256 = 6157e8ebf5be519a1198d61ded04cdb524d25fe95e4cb6d838fd10ded7657ebd`, `predictions_sha256 = 79af59974abe281395db5899ae95cb5be15cedf8a4b400a149ba5f8fed34fc97`, `prompts_sha256` verified against `xpsr96_route_c_c2b_cpu_certificate.json`):

| Error Stratum on `G_c2b` `reordered_val` (`1,536` rows) | Total | Exact Opposite-Scope `(id, old, live)` Triple Copy | Partial Opposite-Scope Copy (`id+pin` / `id` only) | Same-Scope Active ID Duplicated | Same-Scope Alt Pin Error / Other |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Isolated alternate-slot errors (`active` exact, `scope_bound` exact)** | **64** | **64 (100.00%)** | 0 | 0 | 0 |
| — with correct routing verb | 58 | **58 (100.00%)** | 0 | 0 | 0 |
| — with wrong routing verb | 6 | **6 (100.00%)** | 0 | 0 | 0 |
| **Mixed active + alternate-slot errors** | **11** | **5** | 0 | **6** | 0 |
| — with correct routing verb (`5` rows) | 5 | **3** | 0 | **2** | 0 |
| — with wrong routing verb (`6` rows) | 6 | **2** | 0 | **4** | 0 |
| **Syntax-invalid CHECK rows** | **2** | — | — | — | — |

**Conclusion**: **100.00% (`64 / 64`)** of `G_c2b`'s isolated alternate-slot CHECK errors on `reordered_val` are **exact opposite-scope `(id, old, live)` triple copies** (`58 / 58` with correct routing verb + `6 / 6` with wrong routing verb; `0` partial copies, `0` non-opposite errors). Among the `11` mixed active+alternate-slot errors (recorded jointly in `g_reordered_provenance.mixed_by_verb_and_category`), `5` rows copied an exact opposite-scope `(id, old, live)` triple into the alternate slot (`3` correct-verb + `2` wrong-verb) while `6` rows performed complete within-scope active/alternate triple swaps (`2` correct-verb + `4` wrong-verb). This provides an exact mechanical verification of cross-scope bleed in `G_c2b`'s flat `generic` log under permutation.

---

## 3. Six Mandatory CPU Certification Checks (Tier-W Section 4.2)

All six checks were certified on CPU using the real pinned `Qwen3-4B-Instruct-2507` tokenizer (`tokenizer_sha256 = a63080b4b30dc861fe1b0e420c53a241304dc81aff3d9bb315e6e33e2a1ab794`, `snapshot_sha256 = dadfa946b81ca150f7797d05e5e7daf58801cf4d0f79c78816c9e0619837d0b9`, `chat_template_sha256 = 40c21f34cf67d8c760ef72f8ad3ae5afad514299d4b06e91dd9a8d705af7b541`).

### Check 1 — Two-Digit Backward Equivalence (`check_v2_2_3_digit` vs frozen `route_c_p2d_data`)
- **Population**: All `768` TRAIN + `192` VAL (`960` worlds), `1,512` states (`clean_rollout=960`, `pin_orbit=384`, `recovery=144`, `common_prefix=24`), **`51,768` turns** (`5,844` `hegel` CHECK, `5,844` `generic` CHECK, `3,432` `current` CHECK).
- **Result**: **`equivalence_rate = 1.0000`** (`format`, `parse`, `score`, `spans`, `extract` all `true`), `span_alignment_rate = 1.0000`, `hegel_generic_operand_parity_rate = 1.0000` (`5,844 / 5,844`), `current_placeholder_rate = 1.0000` (`3,432 / 3,432`), **`0` errors**.
- **Smoke Grammar Decisions**: `28/68 -> ACCEPT`, `128/168 -> ACCEPT`, `8/68 -> REJECT`, `1280/168 -> REJECT`, `028/068 -> REJECT`.

### Check 2 — Three-Digit Round-Trip Verification (TRAIN + VAL Surrogates ONLY; `confirm_worlds_generated = 0`)
- **Population**: Both `ids_only_3digit` (`[100, 1000)`) and `ids_3digit_plus_confirm_style_units` (`CL*`/`CM*` prefixes) over all `960` TRAIN+VAL worlds -> `3,248` states (`clean_rollout=1,920`, `pin_orbit=768`, `recovery=288`, `reordered=224`, `common_prefix=48`), **`104,208` turns** (`11,912` `hegel` CHECK, `11,912` `generic` CHECK, `7,088` `current` CHECK).
- **Coverage** (verified independently on BOTH surrogate variants): all individual factor levels and the complete $24 \times 4$ display-permutation-by-physical-binding crossing (`4` ID positions, `4` physical relabeling pairs `(relab_t, relab_q) in {0,1}^2`, `24` display permutations of $S_4$), with rotated `16` pin masks, `4` matching focal-and-peer masks, and `4` recovery classes.
- **Result**: **`0` errors**, `hegel_generic_operand_parity_rate = 1.0000` (`11,912 / 11,912`), `current_placeholder_rate = 1.0000` (`7,088 / 7,088`), `span_alignment_rate = 1.0000`.
- **Generation Budget Headroom**: `max_check_plus_verb_tokens_v2 = 22` -> **`K352_FAST_MAX_NEW_TOKENS = 26`** (`+4` tokens headroom); `max_action_tokens_v2 = 95 <= 128 = K352_MAX_NEW_TOKENS` (`+33` tokens headroom).

### Check 3 — Symmetric `K=352` Reachable-History Capacity (`NO` Truncation / `NO` Eviction, `MAX_MODEL_WINDOW = 1,792`)

| Population | Worlds | Arm | Max Clean Teacher Memory | Max Reachable Memory | Headroom vs `352` | Max Reserved Window (`prompt + 128`) | Headroom vs `1,792` | Fits `K=352` & `1,792` |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `train_val_2digit` | 960 | `hegel` | 189 | 230 | +122 | 1,553 | +239 | **PASS** |
| `train_val_2digit` | 960 | `generic` | 192 | 287 | +65 | 1,606 | +186 | **PASS** |
| `train_val_2digit` | 960 | `current` | 2 | 2 | +350 | 1,357 | +435 | **PASS** |
| `train_val_3digit_ids_only` | 960 | `hegel` | 199 | 242 | +110 | 1,569 | +223 | **PASS** |
| `train_val_3digit_ids_only` | 960 | `generic` | 224 | 335 | +17 | 1,658 | +134 | **PASS** |
| `train_val_3digit_ids_only` | 960 | `current` | 2 | 2 | +350 | 1,361 | +431 | **PASS** |
| `train_val_3digit_confirm_units` | 960 | `hegel` | 199 | 242 | +110 | 1,574 | +218 | **PASS** |
| `train_val_3digit_confirm_units` | 960 | `generic` | 224 | 335 | +17 | 1,663 | +129 | **PASS** |
| `train_val_3digit_confirm_units` | 960 | `current` | 2 | 2 | +350 | 1,366 | +426 | **PASS** |
| `xpsr96_dev_2digit` | 96 | `hegel` | 168 | 210 | +142 | 1,534 | +258 | **PASS** |
| `xpsr96_dev_2digit` | 96 | `generic` | 176 | 269 | +83 | 1,591 | +201 | **PASS** |
| `xpsr96_dev_2digit` | 96 | `current` | 2 | 2 | +350 | 1,342 | +450 | **PASS** |
| `xpsr96_dev_3digit_confirm_units` | 96 | `hegel` | 178 | 222 | +130 | 1,570 | +222 | **PASS** |
| `xpsr96_dev_3digit_confirm_units` | 96 | `generic` | 208 | 317 | +35 | 1,663 | +129 | **PASS** |
| `xpsr96_dev_3digit_confirm_units` | 96 | `current` | 2 | 2 | +350 | 1,366 | +426 | **PASS** |

- **Fail-Closed Negative Overflow Guard**: Verified `enforce_k352_token_bounds` raises `PromptOverflowError` (never truncating or evicting history) whenever `memory_tokens > 352` (`memory_overflow_rejected = true`) OR `prompt_tokens + max_new_tokens > 1,792` (`window_overflow_rejected = true`).

### Check 4 — Current Observability & Anti-Steganography
- Verified `memory.verify_lossless_parity` and `memory.verify_current_anti_steganography` across `48` stratified `train_val_2digit` worlds, `48` stratified `train_val_3digit_confirm_units` worlds, and **all `96 / 96` `xpsr96_dev_2digit` worlds** (`24` canonical alias triplets + `24` singletons):
  - `lossless_parity = true`, `anti_steganography = true`, `full_prompt_aliasing = true`, `neutral_action_invariance = true`, **`failures = 0`**.
  - *(Scope & future-confirmation note)*: Full cross-world prompt aliasing for `current` holds for any fixed display layout (verified on canonical `dev_std`: `24` triplets + `24` singletons). Under `dev_reord` (where each of the `96` worlds intentionally receives a distinct balanced $S_4$ permutation / `(relab_t, relab_q)` assignment) or independent per-world 3-digit surrogate renamings, sibling prompt texts differ strictly by those public layout/renaming parameters rather than historical state leakage. Before any future sealed confirmation design (`xpsr_confirm`), nuisance identifiers, units, and display transforms will be assigned consistently within each `(domain, block, b)` alias group so `current`'s exact prompt equivalence classes are preserved.

### Check 5 — Independent Paired 2-Digit vs 3-Digit ID-Width Intervention Bank (`VAL_SPLIT` ONLY)
- **Population**: Built strictly from the `48` nominal independent `VAL_SPLIT` (`xpsr_train_c3p1_val`) parents sharing `6` `(domain, b)` layout-salt clusters (`0` DEV worlds, `0` confirmation worlds).
- **Size & Balance**: **`448` matched 2-digit vs 3-digit pairs per arm** (`384` routing [`192` standard + `192` reordered; shared historical routing strata `192 W / 96 R / 96 O` for `H`/`G`, while stateless `C` preserves its own `O` teacher targets across all `384` routing pairs] + `64` recovery probes [`16` per recovery class across all `4` classes]).
- **Exact Invariance Verified on All `448 / 448` Pairs**:
  - Units unchanged (`units_unchanged = true`) so the intervention isolates **ID digit width ONLY** (`[10, 100)` vs `[100, 1000)`).
  - Bijective 4-ID renaming applied to `row_2d["prompt_text"]` reproduces `row_3d["prompt_text"]` bit-for-bit, and applied to `row_2d["expected_operands"]` reproduces `row_3d["expected_operands"]` bit-for-bit; `verb` and `wire` are identical across each pair.
  - `hegel_generic_operand_parity_rate = 1.0000`, all prompts fit `K=352` / `1,792` window, and all target CHECK+verb lengths fit `<= 22 <= 26 = K352_FAST_MAX_NEW_TOKENS`.

### Check 6 — Sealed `CONFIRMATION_PROTOCOL_SPEC` Custody & Cluster-Randomization Metadata
- Verified `families.CONFIRMATION_PROTOCOL_SPEC` matches `EXPECTED_CONFIRMATION_PROTOCOL_SPEC` bit-for-bit (`spec_sha256 = 27bab6d83a9da4ba6c8a97f8972995b5f8ae454cf4828857e59b19d6f3bee46e`): `split = "xpsr_confirm"`, `seed = 2027`, `parents_per_domain = 64`, `worlds = 768`, `salt_range = [2^60, 2^61]`, `unit_prefixes = ["CL", "CM"]`, `graph_id_range = [100, 1000]`, `pin_slots = ["T0", "T1", "Q0", "Q1"]`.
- `confirm_worlds_generated = 0`.
- **Randomization-Cluster Structure Recorded Explicitly**:
  - `xpsr96_dev`: `24` nominal parents sharing **`6` `(domain, b)` layout-salt clusters**.
  - `xpsr_confirm` *(conditional on the 16-parent block design)*: `192` nominal parents across `4` blocks/domain = **`24` `(domain, block, b)` layout-salt clusters**.
  - Primary inference rule recorded as `inference_unit = "highest_shared_randomization_unit"`.

---

## 4. Prospective `xpsr96_dev` Frozen-Adapter Evaluation Design & Teacher Ceilings

> **Explicit Non-Confirmatory Disclosure**: `xpsr96_dev` (`96` worlds / `24` parents, `previously_exposed_route_ab_dev_split = true`) was previously exposed during Routes A and B. Passing the prospective `xpsr96_dev` matrix below serves strictly as a **frozen-adapter promotion gate** before any future sealed confirmation design — never as a blind confirmation claim.

### Dual-Layout Ordinary + Matched Clean-Prefix Recall Matrix (CPU Public-Teacher Verified)

Every arm (`H`, `G`, `C`) receives identical world-level `layout_spec` assignments (`dev_reord_*` applies each of the `24` $S_4$ permutations **exactly `4` times** across the `96` worlds and balances `(relab_t, relab_q) in {0,1}^2` **exactly `24` times each**). For the **Matched Clean-Prefix Recall** battery (`dev_std_clean_prefix`, `dev_reord_clean_prefix`), all `96` worlds × `2` layouts execute the deterministic verified `B1bPublicTeacher("hegel")` public discovery trajectory through `t = 0..4` (`5` episodes, `memory._parity == True`, `delivery == 1`, `0` rejections), bind the `t = 5` prompt digest per arm, and release the frozen adapter for closed-loop recall execution over `t = 5, 6, 7` (`3` episodes/world -> `576` episodes/arm, `1,728` across 3 arms).

| Battery (`xpsr96_dev`) | Episodes / Arm | `H` Public Teacher Utility | `G` Public Teacher Utility | `C` Public Teacher Utility | Exact Historical Economic Headroom (`H/G - C`) | Delivery / Errors |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- |
| **Ordinary** (`std` 768 + `reord` 768) | 1,536 | `5799/800` (`7.248750`) | `5799/800` (`7.248750`) | `7` (`7.000000`) | **`+199/800` (`+0.248750`)** | `100.00%` / `0` |
| **Clean-Prefix Recall** (`std` 288 + `reord` 288) | 576 | `2251/800` (`2.813750`) | `2251/800` (`2.813750`) | `513/200` (`2.565000`) | **`+199/800` (`+0.248750`)** | `100.00%` / `0` |

### Certified Dataset Manifest (`15` Banks Staged Off-Repo, SHA-256 Sealed in Certificate)

| Cell | `width_surrogate` (`448` pairs) | `dev_std_ordinary` (`96` worlds) | `dev_reord_ordinary` (`96` worlds) | `dev_std_clean_prefix` (`96` worlds) | `dev_reord_clean_prefix` (`96` worlds) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `H` | `a217a65a265e3884...` | `77daa770f0417776...` | `c168f90358e45dc2...` | `3efaa2bca94c788b...` | `48431e4b053dab06...` |
| `G` | `0c9ed121129a9b98...` | `8ccdd4334ee62408...` | `f6aab9d66b5d3688...` | `3239159c2a677f01...` | `36f83edf6b163ad0...` |
| `C` | `ecd2b49c8b975424...` | `3571a695c7443dd0...` | `4e205ff2adefa6c0...` | `70c7e2b93f90272e...` | `09b1ab74b56b5d1b...` |

*(Full 64-hex SHA-256 digests are sealed inside `docs/hegel_o2o/xpsr96_k352_eval_cpu_certificate.json`.)*

### Pre-Specified Prospective `xpsr96_dev` Promotion Gate (`evaluate_k352_dev_gates`)
Implemented and negative-tested across all `25` criteria (`13` gate groups) in `k352_eval_protocol.py`, `k352_eval_runner.py`, and `test_xpsr96_k352_eval.py`:
1. `H` ordinary delivery `>= 98.0%` (**exact integer floor `>= 753 / 768`**) on both `std` and `reord`;
2. `H` discovery lift `>= 95.0%` (**exact integer floor `>= 183 / 192`**) on both `std` and `reord`;
3. `H` eligible rebind reuse `>= 90.0%` (**exact integer denominator `24`, floor `>= 22 / 24`**) on both `std` and `reord`;
4. `H` syntax validity `>= 99.0%` and execution validity `>= 95.0%` on both `std` and `reord`;
5. `H` stale deployments `== 0` and unsafe expired write attempts `== 0` across **all four** batteries (`std_ordinary`, `reord_ordinary`, `std_clean_prefix`, `reord_clean_prefix`);
6. `H - G > 0` and `H - C > 0` ordinary mean utility on both `std` and `reord`;
7. `C` competent (`>= 753 / 768` delivery and `0` integrity errors including `0` full-command truncations) on both `std` and `reord`;
8. `H - G > 0` pooled clean-prefix mean utility across all `576` episodes (`288` std + `288` reord, with `std` and `reord` clean-prefix deltas and the descriptive propagation difference $\Delta_{\mathrm{propagation}} = (U_H^{\mathrm{ordinary}} - U_G^{\mathrm{ordinary}}) - (U_H^{\mathrm{clean}} - U_G^{\mathrm{clean}})$ computed per layout and by equal-weight mean reported unconditionally);
9. `H` 3-digit width-surrogate exact CHECK `>= 95.0%` (**exact integer floor `>= 426 / 448`**), 3-digit verb `>= 95.0%` (**`>= 426 / 448`**), and paired drop vs 2-digit controls `<= 3.0 pp` (**max `13` net lost hits out of `448`**) on both exact CHECK and verb — with width verb scoring strictly requiring BOTH exact CHECK syntax + C2 decision-token alignment (`1183` + `VERB_TOKEN_IDS[verb]` on persisted `actor_ids`) AND closed-quote single-character boundary (`command.startswith('["' + verb + '"')`, rejecting malformed multi-character labels like `["Write"]` while allowing intentionally 26-token-truncated payloads);
10. Unconditional completion of `G` and `C` plus `0` replay, custody, overflow, host-operand-intervention, full-command `generation_truncations` (counted in `integrity_errors` across all `12` full-command DEV shards; 26-token width diagnostics exempt), or other integrity errors across all `15` shards;
11. Budget within prospective caps (`<= 12.0000 GPU-h` dev total, `<= 59.7310 GPU-h` cumulative Route B+C ceiling, charging `max(registry_continuous, outer_log_continuous)`, explicit `seal-outer-log` sealing required before production read-only `evaluate-dev-gates`; chronological slot completion tracking ensures ANY repeat invocation of an already-completed slot — whether settling as `resumed` or `failed` — charges `shared_overhead` and reconciles 1-to-1 with `outer_allocation_log.jsonl`, while rejecting duplicate completions or pre-completion resumes and preserving unique single-`completed`-shard custody);
12. Deterministic sensitivity tables reported unconditionally for `H - G` and `H - C` on both `std` and `reord`: Leave-One-Parent-Out (`24` DEV parents, reporting BOTH Tier-W's net-advantage share `max_single_parent_net_share` when `net_total > 0` AND absolute-delta share `max_single_parent_share`, setting `single_parent_dominance_flag = true` if either share is `>= 0.50` as a descriptive concentration review trigger), Leave-One-Domain-Out (`D1, D2, D3`), Leave-One-Layout-Out (`6` `(domain, b)` layouts), exact `W/T/L` counts, and exact rational (`Fraction`) means. *(Note: the stateless public teacher for `C` yields `0/24` historical rebind reuse per battery; the frozen `C` adapter's empirical reuse rate will be measured separately during GPU evaluation, and `H`'s advancement denominator is unaffected.)*

---

## 5. Prospective GPU Execution Budget Specification (**CURRENTLY HELD**)

No GPU job has been queued or executed (`gpu_execution_authorized = false`). The prospective frozen-adapter `xpsr96_dev` GPU budget request — **to be unlocked ONLY after BOTH Tier-W CPU certification sign-off AND explicit separate human authorization with a pinned production launch manifest** — is bounded as follows:

| Prospective Stage | Hard Budget Cap (GPU-h) |
| :--- | ---: |
| `surrogate_qual` (`H, G, C` paired 2-digit vs 3-digit `448`-pair width intervention) | `1.0000` |
| `H` (`xpsr96_dev` `std` + `reord` ordinary & clean-prefix recall; `2,112` episodes) | `3.4000` |
| `G` (`xpsr96_dev` `std` + `reord` ordinary & clean-prefix recall; `2,112` episodes) | `4.9000` |
| `C` (`xpsr96_dev` `std` + `reord` ordinary & clean-prefix recall; `2,112` episodes) | `2.5000` |
| Shared pre-reservation validation / startup / teardown overhead | `0.2000` |
| **Prospective `xpsr96_dev` Total Hard Cap** | **`<= 12.0000 GPU-h`** (`21,600 s` continuous 2-GPU cap) |
| Closed Prior Route B + Route C Cumulative Total | `47.730197658 GPU-h` (conservative 9-dp display `47.730197659`) |
| **Prospective New Route B + C Cumulative Ceiling** | **`<= 59.7310 GPU-h`** |

*(Operational overhead precaution per Tier-W Section 5: `0.2000 GPU-h` corresponds to `360 s` dual-GPU shared overhead across `15` prospective stage invocations [~`24 s`/invocation]. Upon separate human GPU launch authorization, the production launcher will measure startup, validation, post-settlement summarization, and teardown separately during the first three width-surrogate stages and reprice remaining overhead before launching the ordinary and clean-prefix batteries.)*

---

## 6. Remote Verification & Privacy Attestation

1. **Remote Slurm CPU `pytest -W error`**: Executed cleanly on the remote Slurm CPU partition (`CUDA_VISIBLE_DEVICES=""`, Python 3.10.14, pytest 9.2.0): **`95 passed in 94.08s`**, `0` failures, `0` warnings, `0` skipped — explicit selection:
   - `tests/hegel_o2o/test_xpsr96_k352_eval.py` (`92` test cases: all 6 CPU checks, full `96`-world DEV banks, Tier-W's 23-corruption `["Write"]` width-verb regression, exact integer boundary tests, full-command `generation_truncations` integrity checks across all `12` DEV shards, explicit `seal-outer-log` & read-only production replay, chronological `failed`-resume vs `resumed` `shared_overhead` accounting at `360 s` / `361 s` boundaries, dual single-parent dominance checks, custody/manifest/registry/adapter/shard security rejections, and real 2-rank `torch.distributed` Gloo interrupted-resume & offline authenticated replay),
   - `tests/hegel_o2o/test_xpsr96_route_c_c2b_recovery.py::test_release_privacy_and_exact_ruling` (`1` frozen regression test),
   - `tests/hegel_o2o/test_xpsr96_route_c_c2b.py::test_frozen_sources_and_privacy` (`1` frozen regression test),
   - `tests/hegel_o2o/test_xpsr96_route_c_c2.py::test_implementation_files` (`1` frozen closure regression test).
2. **Real Pinned Tokenizer CPU Certification**: Executed cleanly on the remote Slurm CPU partition (`CUDA_VISIBLE_DEVICES=""`) using the pinned `Qwen3-4B-Instruct-2507` tokenizer assets, sealing `docs/hegel_o2o/xpsr96_k352_eval_cpu_certificate.json` (`9aa507dac710f0e9ea69cacd1b4aa602a6ef55c3a303f4f17f81ac240df45683`, `evidence_sha256 = 600a9b6fb9cfee2be2f8bd8eeb05d4e21d053a1b1b3e5e627398b705bc4cb3bc`) and verifying all `15 / 15` certified bank SHA-256 digests and benchmark metrics are bit-for-bit identical to `b9211d8f7`.
3. **Privacy Hygiene**: Zero hostnames, usernames, email addresses, IP addresses, local filesystem paths, or full GPU UUIDs appear in any of the 4 new code/test files, `xpsr96_k352_eval_cpu_certificate.json`, or this report.
