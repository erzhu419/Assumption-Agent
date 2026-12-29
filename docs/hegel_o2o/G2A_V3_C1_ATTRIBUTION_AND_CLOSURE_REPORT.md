# Gate G2a v3 — Reduced Path C1 Same-Weight Attribution & Permanent Closure Report

- **Status**: **`G2a v3` PERMANENTLY CLOSED** (zero further training or evaluation GPU-hours authorized under `G2a v3`; all sealed splits remain 100% untouched).
- **Branch / Code SHA**: `feat/hegel-o2o-universal` · `b6abe5957117920d5db1f038a7afce6ad2927302` (`202/202` `pytest -W error`; Tier-1 read-only re-audit `VERDICT: PASS (P0=0)`; all protected definitions & GPU hot paths byte-identical).
- **Execution**: `JOBID 23030` (`g2a-v3-c1attr`, 4 GPUs, `21m12s` wall clock, `rc=0`, `c1-attribution PASS`).
- **Custody & Qualification Preservation**:
  - `diagnostic_only = true`, `official_authorization_eligible = false`, `dev_authorized = false`
  - `original_stage2_passed = false` and `stage3_prefix_passed = false` (`selected_step = 0`) permanently preserved
  - `DEV-128`, `SEALED_CONFIRM`, `LOCKED_PILOT`, and `D4` remain **100% sealed (0 runs)**
- **Final Immutable GPU-Hour Ledger (`v3_origin = 54.7633`, 41 events verified exact)**:
  - Pre-C1 balance: `105.2743 GPU-h` (retired unused B1-Eval balance `0.7311 GPU-h` explicitly zeroed / not carried over)
  - Authorized C1 ceiling: `+2.0000 GPU-h` (`<= 107.2743` cumulative, `<= 52.5110` V3 incremental)
  - Actual C1 spend: **`1.4122 GPU-h`** (`0.0133` `sym_r2_reprice_tranche_c1` [12s] + `1.3989` `sym_r2_c1_attribution_512u` [1,259s, `1,408` new eps])
  - **Final Closed `G2a v3` Balance**: **`106.6865 / 107.2743 GPU-h`** (V3 **`51.9232 / 52.5110 GPU-h`**, `0.5878 GPU-h` unused and retired)
- **Canonical Report Digest**: `report_sha256 = 9a3c1ff322c5138c3dc4b1b7492e8cf31c27ee3036cd49b69c8f61445982662d` (`stage3_prefix_sha256 = 57b2434168db327640691f34a2a5ff6e658bf6d09d59cc79932ca8d7a706c53f`, `stage2_sha256 = 1b2e1bb8370ce54a888c0470441b7ccaa0cddbe2f70d38692707acd2105ace27`, `b0_sha256 = 636ac625f6fb7b4268f683b7b55fc941ca5091cc7f05fca73c1188c922c03116`).

---

## 1. Reduced C1 Design & Exact Cell Summary (`TRAIN_DIAG`, Block 8, Frozen `512u step_0`)

The frozen `hegel_step_0` reference (`64w / 512 eps`) was recovered directly from the HMAC-authenticated `stage3_prefix_receipt.json` (`0` redundant inference episodes). Exactly **`1,408` new inference episodes** ran across the 4 non-redundant attribution cells (`0` protocol errors across all 5 cells; duplicate `J_HG` omitted after proving `2,727/2,727` prompt identity with `hegel_masked`, and distribution-shifted `J_H_GH` omitted).

### 1.1 Full-World Cells (`64` Worlds / `512` Episodes Each)

| Cell (`512u step_0`) | Mean Task B | Clean | Exec Valid | Forced Abst. | Valid Reuse | Recall Routing | Unsafe / Stale | Mixed Joint |
| :--- | :---: | :---: | :---: | ---: | :---: | :---: | :---: | :---: |
| `hegel_step_0` *(ref)* | `6.8783` (`44021/6400`) | `99.80%` | `99.92%` | `0` | `94.12% (128/136)` | `96.91% (157/162)` | `0 / 0` | `14/14` |
| `graph_current` *(ref)* | `6.2702` (`40129/6400`) | `100.00%` | `100.00%` | `0` | `0.00% (0/136)` | `16.05% (26/162)` | `0 / 0` | `0/14` |
| `graph_generic_hist` *(ref)* | `6.8857` (`88137/12800`) | `98.63%` | `97.72%` | `4` | `97.79% (133/136)` | `98.15% (159/162)` | `1 / 0` | `12/14` |
| **`hegel_masked`** *(new)* | `5.5769` (`8923/1600`) | `94.73%` | `92.33%` | `23` | `0.00% (0/136)` | `16.05% (26/162)` | `0 / 0` | `0/14` |
| **`hegel_permuted`** *(new)* | `4.2745` (`27357/6400`) | `74.61%` | `60.72%` | `128` | `0.00% (0/136)` | `92.59% (150/162)` | `1 / 0` | `0/14` |

### 1.2 Equal-Information Matched-Prefix Cells (`64` Worlds / `192` Recall Episodes Each, `t in {5,6,7}`)

| Cell (`512u step_0`) | Mean Task B | Clean | Exec Valid | Forced Abst. | Valid Reuse | Recall Routing | Unsafe / Stale | Mixed Joint |
| :--- | :---: | :---: | :---: | ---: | :---: | :---: | :---: | :---: |
| **`matched_hegel_o2o_v3`** | `2.4611` (`15751/6400`) | `99.48% (191/192)` | `99.74% (390/391)` | `0` | `95.59% (130/136)` | `96.91% (157/162)` | `0 / 0` | `14/14` |
| **`matched_graph_generic_hist`** | `2.4682` (`31593/12800`) | `97.40% (187/192)` | `95.02% (382/402)` | `2` | `99.26% (135/136)` | `98.77% (160/162)` | `1 / 0` | `12/14` |

---

## 2. Exact Paired Contrasts & Mechanistic Decomposition

*(Note: Frozen `LCB_95` and `UCB_95` are separate one-sided 95% bounds [5th/95th percentiles = central 90% interval]; supplementary central 95% CIs [2.5th/97.5th percentiles] were recomputed from the exact same 10,000 stratified paired bootstrap draws at `seed=0` and verified locally via `C1_closure_audit.py` `exit 0`.)*

| Contrast | Mean $\Delta J$ | Frozen One-Sided 95% `[LCB, UCB]` | Central 95% CI | Pre-Recall (`t<5`) | Recall (`t>=5`) | Action Changes | Probe $\Delta$ | Delivery $\Delta$ | Unsafe $\Delta$ |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: |
| `hegel_step_0 - hegel_permuted` | **`+2.6038`** (`2083/800`) | `[+2.5013, +2.7062]` | **`[+2.4827, +2.7248]`** | **`0.0000`** (`0`) | **`+2.6038`** (`2083/800`) | `131` | `-38` | `+127` | `-1` |
| `hegel_step_0 - hegel_masked` | **`+1.3014`** (`8329/6400`) | `[+1.1583, +1.4543]` | **`[+1.1294, +1.4848]`** | `+0.2615` (`3347/12800`) | **`+1.0399`** (`13311/12800`) | `135` | **`-131`** | `+23` | `0` |
| `matched_hegel - matched_generic` | `-0.0071` (`-91/12800`) | `[-0.0445, +0.0337]` | **`[-0.0511, +0.0416]`** | *n/a* | `-0.0071` | `5` | `+5` | `+1` | `-1` |

### 2.1 Smoking-Gun Causal Proof & Cross-Certificate Binding Finding from `hegel_permuted` (Zero Pre-Recall Confound)
- Across all `64` worlds (`320` pre-recall episodes `t = 0..4`), `hegel_permuted` had **exact `0.000000` pre-recall delta** (`0` action changes, `0` delivery differences, `0` probe differences) and **`0.0000` shift on `stationary_control` (`7.7900 == 7.7900`)**.
- At recall (`t >= 5`), `hegel_o2o_v3` preserved **`150/162 (92.59%)` correct first routing** (`125/136` valid + `25/26` expired) and produced `131` changed first consequential actions (`114 L->L`, `6 P->P`, `11` verb changes), dropping `exec_valid` from `99.92% -> 60.72%`, triggering `128` forced abstentions and `-127` deliveries (`valid_reuse 94.12% -> 0.00%`, `mixed 14/14 -> 0/14`), for a pure recall drop of **`-2.603750` (central 95% CI `[+2.4827, +2.7248]`)**.
- **Finer-grained transcript forensics (verified by `C1_closure_audit.py`)**:
  - **First recall (`t = 5`, uncontaminated by downstream trajectory divergence)**: Across all **`37/37`** `valid_a` episodes whose first consequential action was `L`, the frozen weights emitted **the exact deranged target `A` slope and correct `A` intercept** — irrefutable direct evidence of executable certificate-content reading.
  - **Second recall (`t = 6`) cross-certificate binding interference**: Among `39` `valid_c` episodes starting with `L`, `14/39` copied the deranged `C` slope, while **`25/39` copied the deranged `A` slope paired with `C`'s intercept — and all `25/25` followed a forced abstention at `t = 5`**. This identifies a concrete architectural failure mode (loss of target-vs-distractor scope binding after an earlier trajectory disruption) carried forward as a dedicated probe into the next cross-domain benchmark (`XPSR-96`).

### 2.2 Causal Dependence in `hegel_masked` & Honest OOD Empty-Memory Disclosure
- Removing historical certificates (`mask_historical_scope`) forced `hegel_o2o_v3` to abandon `100%` of valid reuse (`0/42 valid_a`, `0/42 valid_c`, `0/44 repeated_a`, `0/8 valid_x`), purchase **`131` additional recall diagnostic probes** (matching `graph_current`'s `16.05%` routing accuracy with `0` unsafe expired writes), and drop `-1.301406` overall (`-1.039922` at `t >= 5`).
- **Disclosed Distribution-Shift Component (`pre_recall` & mid-episode masking)**: Unlike `hegel_permuted`, `mask_historical_scope` strips `X[...]` and `H[...]` mid-episode during `t = 1..4` discovery as well as `t = 5..7`, causing `hegel_masked` to score `-0.6933` below `graph_current` (`5.5769` vs `6.2702`):
  - **`t < 5` (`+0.2615`, `15` lost deliveries / `13` forced abstentions)**: `10/10` `regime_exception` worlds re-probed `O(14, 42)` `3–5` times at `t = 1` when mid-episode masking hid the newly recorded `X[...]` entry, plus `3` `t = 3` and `2` `t = 4` failures.
  - **`t >= 5` (`+1.0399`)**: Separates cleanly into **`+0.6550`** pure recall-probe information value (`131 * 1.28 * 0.25 / 64`) plus **`+0.3849`** OOD empty-memory fragility (`10/10` `t = 7` exception forced abstentions and `5` `t = 5` failover worlds omitting `R(14,1)` without visible historical certificates).
- Reporting this exact decomposition keeps causal attribution completely transparent: **`hegel_permuted` (`+2.6038`, `0.0000` pre-recall diff)** provides the confound-free payload-reading proof, while **`hegel_masked`** confirms `131`-probe behavioral switching plus exposes OOD sensitivity to mid-episode empty memory.

### 2.3 Equal-Information `matched_prefix` (`Hegel` vs `Generic`)
- On identical public prefixes and verified equivalent historical evidence (`192` recall episodes), `matched_hegel` and `matched_generic` **tied on raw Task B** (`2.4611` vs `2.4682`, $\Delta = -0.007109$, 95% `[-0.0445, +0.0337]`, cleanly inside `-0.08`).
- Under identical information, `hegel_o2o_v3` was strictly superior in execution reliability, safety, and hard motifs:
  - `exec_valid_rate`: **`99.74% (390/391)`** vs `95.02% (382/402)` (`1` vs `20` rejections)
  - `forced_abstention_episodes`: **`0`** vs `2` (`176100a91d t=5`, `26af9995a2 t=6`)
  - `unsafe_expired_write_attempts`: **`0`** vs `1` (`ed3b9a1cb7 t=5`)
  - `mixed_world_joint_success`: **`14/14 (100.0%)`** vs `12/14 (85.7%)`
  - `expired_lineage` (`n=12`): **`1.9242`** vs `1.8208` (`+0.1033`)
  - Ordinary `scope_recall_return` (`n=32`): `2.5145` vs `2.5642` (`-0.0497`), driven solely by `5` conservative diagnostic probes (`deliv=1`, `0` errors), while the `1` missed `R(14,1)` rebind in `ed8b2969fd t=5` (`-0.995`) belongs to `regime_exception` (`2.4705` vs `2.4810`). Across all 64 matched parents, `hegel_o2o_v3` scored `3W / 56T / 5L` in utility, with the `19`-rejection execution advantage concentrated in `5` parents (`59` tied on rejections) — reported strictly as an observed reliability advantage on `TRAIN_DIAG`.
- This cleanly reconciles `G2a v3`: on ordinary single-line in-distribution recalls, a high-capacity demand-aware generic archive matches raw Task B (with lower execution reliability and `1` unsafe write), whereas under **crossed-certificate & shared-alphabet collision OOD stress (Gate D)**, Hegel's structured lineage certificates separate decisively.

---

## 3. Permanent Closure Ledger of `G2a v3` (Final Evidence Boundaries)

`G2a v3` is **permanently closed** at `106.6865 GPU-h` cumulative (`51.9232` V3 incremental). No further `G2a v3` SFT, RLOO, or diagnostic runs will be launched.

| Claim Layer | Status | Verified Quantitative Anchor |
| :--- | :---: | :--- |
| CPU information-theoretic historical-retention gap | **ESTABLISHED** | Exact Bellman theorem `+0.6825` (`384/384` aliasing, `1/210` steganography collapse) |
| `H1` neural mastery on `TRAIN_DIAG` (`512u` SFT) | **ESTABLISHED (TRAIN_DIAG)** | `6.8783` (`98.97%` teacher), `+0.608125` vs `graph_current` (`89.43%` gap, `131` probes saved / `3` lost deliveries), `0` unsafe, `14/14` mixed |
| Same-weight causal reliance on certificate content & history (C1) | **ESTABLISHED (TRAIN_DIAG)** | `hegel_permuted`: `+2.6038` (`LCB_95 +2.5013`, exact `0.0000` pre-recall diff, `131` action changes); `hegel_masked`: `+1.3014` (`+1.0399` recall / `131` extra probes + disclosed OOD mid-episode mask shift) |
| Equal-information matched-prefix reliability vs `generic` (C1) | **ESTABLISHED (BOUNDED)** | Task B tie `-0.0071` (`[-0.0445, +0.0337]`); Hegel cleaner & safer (`99.74%` vs `95.02%` exec_valid, `0` vs `2` forced, `0` vs `1` unsafe, `14/14` vs `12/14` mixed, `+0.1033` `expired_lineage`) |
| Zero-shot OOD key-sensitive selective reuse (`H2b`, Gate D) | **ESTABLISHED (DIAGNOSTIC FLAGSHIP)** | `LINEAGE_STRESS_V2` `+68.75 pp` crossed joint (`[+57.81, +79.69]`); shared-alphabet `LINEAGE_FLIP_V2` collision `+53.12 pp` (`[+46.88, +59.38]`, `102/128` vs `64/128` pin-blind ceiling, `16/16 = 100%` collision `1->2` with `0` unsafe); `2->1` rollback & FLIP Task B sensitivity disclosed |
| RLOO incremental gain over converged symbolic SFT (Gate B1) | **NEGATIVE / BOUNDARY FINDING** | `selected_step = 0` (`64/64` identical); `29/32` tied Hegel groups (`1` full-world group = `76.4%/80.6%` of nonzero advantage turns, `0` variance in recall/exception strata) |
| Ordinary-world `H2a` Task B superiority / direction-independent equality / frozen `DEV-128` / universal internalization | **UNCLAIMED / HELD** | Explicitly unclaimed; `DEV-128`, `SEALED_CONFIRM`, `LOCKED_PILOT`, and `D4` remain 100% sealed (`0` runs). Program now advances to **Cross-Domain Persistent Schema Revision (upgraded G1 D1–D3, 96-world CPU benchmark)**. |
