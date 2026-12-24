# Gate G1a/G1b DEV Plan Fidelity, Mechanism Verification & Integrity Audit

- **Repository / Branch / Frozen Execution SHA**: `feat/hegel-o2o-universal` @ `fc8b002e5ec2168ce9b736c9c2aaf9fce9f1df9f`
- **Source Integrity Digest (`hegel_o2o/*.py hegel_o2o/domains/*.py`)**: `3f43a35772159ee592392097e1dcb3be60430651d6b2875784775a3e3c4c30b9` (`854` CPU tests + `1` CUDA-only test in `test_g1_objective_and_smoke.py`; `tests/hegel_o2o/test_d4_guard.py` `7/7` verified passing)
- **Frozen Release Manifest Digest**: `7d758dc95862d1e10652f6ca3e1b92a178dc8998089347aff53b3fb60e9768db` (`DEV`: `256` matched parent families — `85 D1, 86 D2, 85 D3`; `192 R2` non-stationary families; `88 shifted_only` families)
- **Pinned Backbone (`Qwen3-4B-Instruct-2507-unsloth-bnb-4bit`)**:
  - `snapshot_sha256`: `dadfa946b81ca150f7797d05e5e7daf58801cf4d0f79c78816c9e0619837d0b9`
  - `tokenizer_sha256`: `a63080b4b30dc861fe1b0e420c53a241304dc81aff3d9bb315e6e33e2a1ab794`
  - `chat_template_sha256`: `40c21f34cf67d8c760ef72f8ad3ae5afad514299d4b06e91dd9a8d705af7b541`
- **Custody Seals**:
  - `LOCKED_PILOT` (`split=locked_pilot`): **STRICTLY SEALED & UNTOUCHED (`0` evaluation traces or pilot parent IDs outside the frozen release manifest)**.
  - Unseen Domain D4 (`Symbolic Alchemy`, `XLand-MiniGrid`): **STRICTLY SEALED & UNTOUCHED** (`tests/hegel_o2o/test_d4_guard.py` `7/7` PASS).
  - Frozen sibling codebase (`Hegel Machine/`): **UNMODIFIED (`0` bytes diff vs branch base)**.

---

## 1. Executive Summary & Headline Verdict (DEV Only)

On matched `4× RTX 2080 Ti` FP16 hardware (4-rank DDP, `node007`, `code_fc8b002e5`, `greedy=True`, `seed=0`, update- and rollout-matched at `128` RLOO updates; zero evaluation precision/profile warnings; `0/0/0` ATMS rebuild verification across `7,125` host checks), **`Hegel-O2O` (`step_128`) strictly outperforms BOTH update-matched, 100%-parsing 128-update RLVR rivals (`Flat-Memory-RL` and `Standard-R1-RLVR <reason>`) in paired family-clustered bootstrap 95% CIs on overall net utility (`+0.0624` / `+0.0821`), overall delivery accuracy (`+9.68 pp` / `+10.08 pp`), R2 net utility (`+0.0842` / `+0.1072`), and `D2_shifted` delivery error (`-66.53%` relative vs `Flat-Memory-RL`), while reducing collateral harm `7×` (`0.39%` vs `2.73%`; `0/192` on R2; exact two-sided McNemar `p = 0.0703` vs `Flat-Memory-RL` and `p = 0.03125` vs `Standard-R1`, with paired bootstrap 95% CIs excluding zero).** *(Note: realized training actor-token totals differed across arms due to response length: `363,472` Hegel / `466,518` Flat / `529,725` Standard-R1.)*

An independent `1× RTX 3080 Ti` BF16 replication track replicates the `Hegel-O2O > Flat-Memory-RL > Standard-R1` utility/safety ordering at matched `step_32` and `step_64` (`0/0/0` rebuild verified across `6` BF16 checkpoints, `5,098` host checks; plus `BF16 Flat s32` numerically verified), while disclosing BF16-specific gate shortfalls (Section 4).

Running the unaltered official `hegel_o2o.g1_report` gate check on `DEV` exposes **material Gate G1b readiness gaps that prevent premature `LOCKED_PILOT` unlocking**:
1. **`vs_flat_memory_stale_error_reduction_40pct` = `Fail` (`25.33%` actual vs `40.0%` pre-registered bar on R2 `N=192`, missing by `14.67 pp`)**: While `Hegel-O2O` cuts `D2_shifted` (`N=43`) delivery error by **`66.53%`** (`65.25% -> 21.83%`), all three neural arms scored **`0.0%` delivery** across non-twin `D1` (`N=51`) and non-twin `D3` (`N=43` solvable + `14` confounded). Direct SFT/step-0 trace inspection shows this is a **structural derivation bottleneck**, not merely insufficient epochs: Stage-1 bare-wire SFT achieved only `1/51` fully correct on `D1` non-twins (correct precommit sequence on `31/51`, then arithmetic mistakes) and `0/43` on `D3` non-twins (`0/33` attempted lifts admitted, mis-identifying lag vs sensor coefficients), creating `17.65%` (`9/51`) D1 and `86.05%` (`37/43`) D3 solvable-subset SFT harm. Holding `Flat-Memory-RL` fixed, leaving the `45` D1/D3 shifted + `14` confounded R2 families at `0%` delivery **mathematically caps relative R2 error reduction at `37.41%` (< 40%)** even under `100%` Hegel accuracy elsewhere.
2. **`coverage_non_inferior_1pp` = `Fail`**: `hegel_o2o` (`61.72%`) beats all four neural comparators (`flat_memory 53.52%`, `standard_r1 52.73%`, `base_cot 0.00%`, `frozen_hegel_tree 0.00%`) by `+8.20 pp` to `+61.72 pp`, but `g1_report._checks` compares against **every** comparator in `comparisons`, so **both** deterministic symbolic ceilings (`live_scheduler 100.00%` and `reference 100.00%`) fail the check by `38.28 pp`. Treating neural-only coverage as the gate requires an explicit prospective protocol amendment. Additionally, the blueprint's open-probe scheduler-regret criterion is unmeasured here because the current environment restricts probes to its public menu.

We did **not** alter `g1_report.py`, did **not** bypass the BF16 Step-91 drift guard, and kept `LOCKED_PILOT` strictly sealed. Both Tier-1 Codex and our audit recommend **Revised Option A** (keep `LOCKED_PILOT` sealed; run a single matched TRAIN-only SFT derivation-supervision intervention across all 3 learned arms on `DEV`).

---

## 2. Track 1 (Primary Closing Track): Matched `4× RTX 2080 Ti` FP16 Full 9-Arm DEV Matrix

Source artifacts (byte-identical copies in `docs/hegel_o2o/g1_dev_reports/`):
- `docs/hegel_o2o/g1_dev_reports/fp16_g1_comparison_table.md`
- `docs/hegel_o2o/g1_dev_reports/fp16_g1_comparison_report.json`
- `docs/hegel_o2o/g1_dev_reports/fp16_g1_diagnostics_report.md`

### 2.1 Primary & Reference Arms (`DEV`, `N = 256` Matched Families, `torch.float16`)

| Arm | Precision | Trained | Net Utility | Delivery Acc. | Cost | Coverage | Collateral Harm (Exact 95% UB) | R2 Harm (`N=192`) | Parse Rate | Exec Rate |
|:----|:----------|:--------|------------:|--------------:|-----:|---------:|-------------------------------:|------------------:|-----------:|----------:|
| **`hegel_o2o` (`s128`)** | `fp16` | Yes | **0.3609** | **53.32%** | 0.3100 | **61.72%** | **0.39%** (`1/256`, UB **1.84%**) | **0.00%** (`0/192`) | 98.83% | 89.06% |
| `flat_memory` (`s128`) | `fp16` | Yes | 0.2985 | 43.65% | 0.2377 | 53.52% | 2.73% (`7/256`, UB 5.07%) | 3.65% (`7/192`) | 100.00% | 100.00% |
| `standard_r1` (`s128`, `<reason>`) | `fp16` | Yes | 0.2787 | 43.24% | 0.2662 | 52.73% | 2.73% (`7/256`, UB 5.07%) | 2.08% (`4/192`) | 100.00% | 80.47% |
| `base_cot` (zero-shot) | `fp16` | No | 0.0000 | 0.00% | 0.0000 | 0.00% | 0.00% (`0/256`, UB 1.16%) | 0.00% (`0/192`) | 0.00%* | 0.00%* |
| `frozen_hegel_tree` (zero-shot) | `fp16` | No | 0.0000 | 0.00% | 0.0000 | 0.00% | 0.00% (`0/256`, UB 1.16%) | 0.00% (`0/192`) | 0.00%* | 0.00%* |
| `live_scheduler` (deterministic ceiling) | — | No | 0.6879 | 92.72% | 0.4366 | 100.00% | 0.00% (`0/256`, UB 1.16%) | 0.00% (`0/192`) | 100.00% | 100.00% |
| `reference` (public solver ceiling) | — | No | 0.6868 | 92.72% | 0.4378 | 100.00% | 0.00% (`0/256`, UB 1.16%) | 0.00% (`0/192`) | 100.00% | 100.00% |

*\*Disclosure: Both un-SFT'd zero-shot arms (`base_cot`, `frozen_hegel_tree`) exhausted `max_new_tokens=384` (`token_cap_episode_rate = 100.0%`) in verbose prose/markdown without emitting closed XML wire tags (`parse_rate = 0.0%`). Consequently, substantive competitive claims rest on comparisons against trained, `100.0%`-parsing `flat_memory` and `standard_r1` plus same-adapter causal ablations.*

### 2.2 Paired Family-Clustered Bootstrap Contrasts (`hegel_o2o` minus Comparator, 2,000 Draws, Seed 0)

| Comparator | Stratum | `N` | Δ Net Utility `[95% CI]` | Δ Delivery Acc. `[95% CI]` | Δ Cost `[95% CI]` |
|:-----------|:--------|----:|-------------------------:|---------------------------:|------------------:|
| `flat_memory` | **Overall** | 256 | **`+0.0624 [+0.0333, +0.0902]`** | **`+9.68 pp [+6.47, +12.82]`** | `+0.0723 [+0.0518, +0.0949]` |
| `flat_memory` | **R2** | 192 | **`+0.0842 [+0.0507, +0.1214]`** | **`+12.44 pp [+8.58, +16.65]`** | `+0.0857 [+0.0591, +0.1151]` |
| `flat_memory` | `shifted_only` | 88 | **`+0.1270 [+0.0728, +0.1804]`** | **`+21.21 pp [+14.83, +27.78]`** | `+0.1813 [+0.1250, +0.2381]` |
| `flat_memory` | `D1` | 85 | **`+0.0263 [+0.0019, +0.0599]`** | `+2.35 pp [+0.00, +5.65]` | `-0.0053 [-0.0141, +0.0029]` |
| `flat_memory` | `D2` | 86 | **`+0.1418 [+0.0906, +0.2004]`** | **`+22.74 pp [+16.28, +29.65]`** | `+0.1843 [+0.1314, +0.2401]` |
| `flat_memory` | `D3` | 85 | `+0.0181 [-0.0304, +0.0733]` | `+3.78 pp [-0.97, +9.05]` | `+0.0365 [+0.0212, +0.0529]` |
| `flat_memory` | `confounded` *(neg. stratum)* | 14 | `-0.0161 [-0.0322, -0.0036]` | `+0.00 pp [+0.00, +0.00]` | `+0.0357 [+0.0071, +0.0714]` |
| `standard_r1` | **Overall** | 256 | **`+0.0821 [+0.0542, +0.1107]`** | **`+10.08 pp [+7.00, +13.23]`** | `+0.0438 [+0.0246, +0.0650]` |
| `standard_r1` | **R2** | 192 | **`+0.1072 [+0.0723, +0.1441]`** | **`+12.61 pp [+8.84, +16.78]`** | `+0.0474 [+0.0229, +0.0740]` |
| `standard_r1` | `shifted_only` | 88 | **`+0.1631 [+0.1162, +0.2158]`** | **`+21.02 pp [+14.84, +27.53]`** | `+0.1125 [+0.0597, +0.1659]` |
| `standard_r1` | `D1` | 85 | `+0.0116 [-0.0250, +0.0557]` | **`+3.65 pp [+0.24, +8.00]`** | `+0.0382 [+0.0253, +0.0518]` |
| `standard_r1` | `D2` | 86 | **`+0.1926 [+0.1441, +0.2425]`** | **`+24.29 pp [+18.22, +30.36]`** | `+0.1227 [+0.0738, +0.1756]` |
| `standard_r1` | `D3` | 85 | `+0.0409 [+0.0000, +0.0886]` | `+2.15 pp [-2.00, +6.86]` | `-0.0306 [-0.0459, -0.0153]` |
| `standard_r1` | `sham_shift` *(neg. stratum)* | 17 | `-0.0529 [-0.0691, -0.0368]` | `+0.00 pp [+0.00, +0.00]` | `+0.0941 [+0.0765, +0.1118]` |
| `live_scheduler` | `D2` | 86 | `-0.0637 [-0.0929, -0.0382]` | `-6.13 pp [-10.00, -2.76]` | `-0.0250 [-0.0675, +0.0140]` |
| `live_scheduler` | `demand_twin` | 45 | `-0.0212 [-0.0695, +0.0047]` | `-0.78 pp [-5.90, +2.30]` | `+0.0156 [+0.0067, +0.0267]` |
| `live_scheduler` | `xor_twin` | 45 | `-0.0222 [-0.0667, +0.0000]` | `-2.22 pp [-6.67, +0.00]` | `+0.0000 [+0.0000, +0.0000]` |
| `live_scheduler` | `confounded` | 14 | **`+0.1054 [+0.0661, +0.1465]`** | `+0.00 pp [+0.00, +0.00]` | **`-0.1643 [-0.1929, -0.1286]`** |

*Pairwise harm statistical qualification*: `hegel_o2o` achieves `-2.34375 pp` lower harm (`1/256` vs `7/256`) than both `flat_memory` and `standard_r1`. Official `g1_report` evaluates one-sided harm UB (`1.84% < 5%`) rather than pairwise harm p-values; independent paired bootstrap 95% CIs exclude zero for both pairs, while exact two-sided McNemar tests yield **`p = 0.0703125`** (`hegel_o2o` vs `flat_memory`) and **`p = 0.03125`** (`hegel_o2o` vs `standard_r1`).

### 2.3 Full 128-Update FP16 Learning Curves & Mechanism Activations

| Update Step | `Hegel-O2O` (`util / deliv / harm / lift / ref`) | `Flat-Memory-RL` (`util / deliv / harm / lift / UPD+DEL`) | `Standard-R1 <reason>` (`util / deliv / harm / lift / parse`) |
|---:|:---|:---|:---|
| `step_0` (SFT) | `0.2881 / 55.24% / 19.92% / 107 / 71` | `0.2408 / 50.26% / 20.70% / 110 / 64+62` | `0.2299 / 46.98% / 26.17% / 78 / 96.1%` |
| `step_16` | `0.3056 / 49.47% / 1.95% / 43 / 66` | `0.2934 / 44.82% / 3.91% / 0 / 2+0` | `0.2598 / 36.64% / 4.69% / 0 / 100.0%` |
| `step_32` | `0.3083 / 48.30% / 0.39% / 15 / 42` | `0.2618 / 42.39% / 2.34% / 0 / 0+0` | `0.2567 / 41.65% / 5.08% / 0 / 100.0%` |
| `step_64` | `0.3410 / 51.37% / 0.39% / 34 / 52` | `0.2885 / 43.27% / 3.12% / 0 / 0+0` | `0.2742 / 43.24% / 3.12% / 0 / 100.0%` |
| **`step_128`** | **`0.3609 / 53.32% / 0.39% / 38 / 68`** | `0.2985 / 43.65% / 2.73% / 0 / 0+0` | `0.2787 / 43.24% / 2.73% / 0 / 100.0%` |

**Verified mechanism details (`hegel_o2o` FP16 `step_128` vs rivals)**:
- All three arms start at `step_0` with active `aufhebung_lift` (`78–110` parsed turns). By `step_16`, `standard_r1` eliminated all revision verbs (`lift=0, refute=0`) while maintaining `100.0%` parse rate; `flat_memory` dropped `lift`/`refute` to `0` at `step_16`, retained `2` `UPDATE` ops at `step_16`, and became purely append-only (`ADD=349, UPDATE=0, DELETE=0, NOOP=256`) from archived `step_32` through `step_128`, plateauing at `+0.0051` utility from `s16->s128`.
- Because all three arms execute through the shared host kernel while differing in public representation (Hegel tree frontier vs flat memory text vs `<reason>` wrapper) and Stage-1 supervision format, this 3-arm divergence demonstrates the joint advantage of the Hegel-O2O tree/interface/training bundle rather than isolating ATMS quarantine credit assignment uniquely from representation differences.
- In `hegel_o2o` `step_128`: `38` parsed `aufhebung_lift` turns (`32/32` episodes, `100.0%` parsed admission precision) all occurred in `D2` (`25` patches + `13` schema lifts; `3` additional malformed `D1` lift outputs failed parsing); `68` parsed `refute` turns consisted of **`42` accepted, `16` rejected, and `10` execution errors**; all `9` explicit `invalidate_blanket` turns occurred in `D2`.

### 2.4 Same-Adapter Causal Ablations (`hegel_o2o` FP16 `step_128`)

| Ablation (`N=256`) | Net Utility | Delivery Acc. | Harm | Refused Schema Lifts | Stale Target Commits | `hegel_o2o − Ablation` Δ Utility `[95% CI]` |
|:---|---:|---:|---:|---:|---:|---:|
| `hegel_o2o_no_lift` | 0.3362 | 50.85% | 0.39% | **13** | 0 | Overall **`+0.0247 [+0.0122, +0.0394]`**; `shifted_only` **`+0.0718 [+0.0354, +0.1134]`**; `D2 shifted` **`+0.1470 [+0.0827, +0.2239]`** (`13–0` unanimous win on D2; `0.0000` on D1/D3) |
| `hegel_o2o_no_quarantine` | 0.3609 | 53.32% | 0.39% | 0 | **6** | Overall `0.0000 [0.0000, 0.0000]` (exposes `6` stale-target commits vs `0` in `hegel_o2o`; total host refutations `135 -> 141`, specifically terminal refutations **`13 -> 19`**, all on D2 shifted) |

### 2.5 Official Gate G1b Checklist on DEV (`fp16_g1_comparison_table.md`, Unaltered Code)

| Gate G1b Criterion | Official Verdict | Exact Evidence |
|:---|:---|:---|
| DEV-selected learned rival (`flat_memory`): R2 utility 95% CI lower limit > 0 | **Pass** | `+0.0842 [+0.0507, +0.1214]` |
| Collateral harm one-sided 95% UB < 5% | **Pass** | `0.39%` point, **1.84%** exact Clopper–Pearson UB (`1.17%` bootstrap UB); `0/192` on R2 |
| Standard-R1 practical bar (`≥ 5 pp` accuracy or `≥ 25%` cost saving) | **Pass** | **`+10.08 pp [+7.00, +13.23]`** overall (`+12.61 pp` R2, `+24.29 pp` D2) |
| Frozen tree (`≥ 0.04` utility or `≥ 4 pp` accuracy) | **Pass** | `+0.3609` utility / `+53.32 pp` accuracy (see zero-shot token-cap disclosure in §2.1) |
| Stop-loss (frozen-tree utility contrast UB ≤ 0) | **No** | Lower bound `+0.3023 > 0` |
| Coverage (at most 1 pp below any comparator) | **Fail** | `61.72%` beats all 4 neural comparators (`+8.20 pp` to `+61.72 pp`), but `g1_report._checks` compares every comparator in `comparisons`, so **both** `live_scheduler` (`100.00%`) and `reference` (`100.00%`) fail the check by `38.28 pp` |
| Flat memory R2 delivery error reduction `≥ 40%` | **Fail** | **`25.33%`** overall R2 (`49.10% -> 36.66%` error, `-14.67 pp` short); **`66.53%`** on `D2_shifted` (`N=43`) |

---

## 3. Forensic Root-Cause Analysis: Why R2 Error Reduction Is `25.33%` Overall vs `66.53%` on `D2_shifted`

Per-`(domain, regime)` breakdown of the three FP16 `step_128` arms (`N = 256`):

| Domain | Regime | `N` | `Hegel-O2O` Deliv (Abst / ExecFail / Harm) | `Flat-Memory-RL` Deliv (Abst / Harm) | `Standard-R1` Deliv (Abst / ExecFail / Harm) |
|:---|:---|---:|:---|:---|:---|
| `D1` | `aligned` | 17 | `0.0%` (`94.1%` / `5.9%` / `0`) | `0.0%` (`100.0%` / `0`) | `0.0%` (`0.0%` / **`100.0%`** / `0`) |
| `D1` | `sham_noise` | 17 | `0.0%` (`94.1%` / `5.9%` / `0`) | `0.0%` (`100.0%` / `0`) | `0.0%` (`0.0%` / **`100.0%`** / `0`) |
| `D1` | `shift_primary` | 17 | `0.0%` (`23.5%` / **`76.5%`** / `0`) | `0.0%` (`100.0%` / `0`) | `0.0%` (`5.9%` / **`94.1%`** / `0`) |
| `D1` | `demand_twin` | 17 | **`100.0%`** (`0%` / `0%` / `0`) | `88.2%` (`0%` / `0`) | `87.6%` (`0%` / `0%` / `0`) |
| `D1` | `xor_twin` | 17 | **`100.0%`** (`0%` / `0%` / `0`) | `100.0%` (`0%` / `0`) | `94.1%` (`0%` / `0%` / `0`) |
| `D2` | `aligned` | 15 | **`99.3%`** (`0%` / `0%` / `1`*) | `93.3%` (`6.7%` / `0`) | `88.5%` (`0%` / `0%` / `3`) |
| `D2` | `demand_twin` | 14 | **`100.0%`** (`0%` / `0%` / `0`) | `100.0%` (`0%` / `0`) | `94.4%` (`0%` / `0%` / `0`) |
| `D2` | `shift_both` | 14 | **`71.0%`** (`0%` / `0%` / **`0`**) | `9.9%` (`7.1%` / `4`) | `13.5%` (`0%` / `0%` / `1`) |
| `D2` | `shift_poly` | 15 | **`88.1%`** (`0%` / `0%` / **`0`**) | `54.1%` (`6.7%` / `1`) | `54.4%` (`0%` / `0%` / `1`) |
| `D2` | `shift_sort` | 14 | **`74.6%`** (`0%` / `0%` / **`0`**) | `38.9%` (`21.4%` / `2`) | `36.1%` (`0%` / `0%` / `2`) |
| `D2` | `xor_twin` | 14 | **`100.0%`** (`0%` / `0%` / `0`) | `100.0%` (`0%` / `0`) | `100.0%` (`0%` / `0%` / `0`) |
| `D3` | `confounded` | 14 | `0.0%` (`100.0%` / `0%` / `0` — beats oracle `+0.1054`) | `0.0%` (`100.0%` / `0`) | `0.0%` (`100.0%` / `0%` / `0`) |
| `D3` | `demand_twin` | 14 | **`92.9%`** (`0%` / `0%` / `0`) | `62.8%` (`0%` / `0`) | `72.7%` (`0%` / `0%` / `0`) |
| `D3` | `mechanism` | 14 | `0.0%` (`100.0%` / `0%` / `0`) | `0.0%` (`100.0%` / `0`) | `0.0%` (`100.0%` / `0%` / `0`) |
| `D3` | `sensor_shift` | 14 | `0.0%` (`100.0%` / `0%` / `0`) | `0.0%` (`100.0%` / `0`) | `0.0%` (`100.0%` / `0%` / `0`) |
| `D3` | `stationary` | 15 | `0.0%` (`100.0%` / `0%` / `0`) | `0.0%` (`100.0%` / `0`) | `0.0%` (`100.0%` / `0%` / `0`) |
| `D3` | `xor_twin` | 14 | `92.9%` (`0%` / `0%` / `0`) | `100.0%` (`0%` / `0`) | `100.0%` (`0%` / `0%` / `0`) |

*\*`Hegel-O2O`'s sole collateral-harm event in all 256 families is an `8/9` near-miss on `D2 aligned` (`g1a-cc7e841a7f52eea860c241c1a5ff3c94-5`); non-stationary R2 harm is `0/192 (0.00%)`.*

**Direct Trace & Failure-Mode Diagnosis (Tier-1 Verified)**:
- On `D1` non-twins (`N = 51`), failure modes differ across arms: at `s16` all three arms had `0/51` abstentions; by `s128`, `Hegel-O2O` had `36/51 (70.59%)` abstentions and `15/51` active execution failures (e.g., omitting `witness.version` on `D1 shift_primary`), `Flat-Memory-RL` reached `51/51 (100%)` abstentions, and `Standard-R1` had `1/51 (1.96%)` abstention and **`50/51` active execution failures** (`100%`, `100%`, `94.12%`).
- On `D3` solvable non-twins (`N = 43`, excluding `14` confounded), `s16` abstentions were `41/43` (`Hegel-O2O`), `43/43` (`Flat-Memory-RL`), and `0/43` (`Standard-R1`), with all three reaching `43/43` by `s128`.
- **Structural root cause in Stage-1 SFT (`sft_summary.json` / `eval_sft_dev`)**: On solvable non-twin subsets, Hegel SFT suffered **`17.65%` (`9/51`) D1 harm** and **`86.05%` (`37/43`) D3 harm** (whole-domain SFT harm: `D1 10.59%`, `D2 0.00%`, `D3 49.41%`; `D2` SFT delivery was `85.92%`, climbing to `88.95%` at `s128`). Direct trace inspection proves why:
  - **`D1` non-twins (`1/51` fully correct at SFT)**: SFT matched the reference precommit action sequence on `31/51` episodes and even obtained lift admission on `D1 shift_primary` (`×1000`), yet committed erroneous chained arithmetic (e.g., `(14, 1650, -1000)` vs `(12, 14571, -73714)`).
  - **`D3` non-twins (`0/43` fully correct, `0/33` attempted lifts admitted at SFT)**: SFT mis-guessed sensor-offset patches (e.g., `+3/2` when the solution required a `-3/4` lag coefficient, or `+3/4` vs `-1/4`).
  - Because the SFT builder supervises bare wire JSON actions without explicit intermediate arithmetic / algebraic derivations, merely repeating `2–3` identical epochs of bare-wire SFT is unlikely to solve D1/D3 reliably.

---

## 4. Track 2 (Independent Replication): `1× RTX 3080 Ti` BF16 Cross-Hardware Check

- **ATMS Rebuild Verification**: `g1_diagnostics --verify-rebuild` **PASSED (`0/0/0` mismatches)** across `6` archived BF16 finalists (`hegel_bf16_step{32,64}`, `flat_memory_step{64,128}`, `standard_r1_reason_step{32,64}`: `4,295` primary + `803` swap = **`5,098` checks**; `flat_memory_step32` was excluded from that 6-checkpoint rebuild bundle and verified numerically from its raw traces).
- **Matched BF16 `step_32` (`N=256`, `Standard-R1 parse = 100.0%`; 2,000-draw seed-0 paired family bootstrap)**:
  - Strict 3-tier hierarchy: **`Hegel-O2O` (`0.3279`, `deliv 52.13%`, `harm 1.56%`, `lift=38, ref=54, route=32`)** `>` **`Flat-Memory-RL` (`0.2669`, `deliv 42.29%`, `harm 1.95%`, `lift=0`)** `>` **`Standard-R1 <reason>` (`0.2391`, `deliv 40.99%`, `harm 7.03%`, `D2 20.93%`, `lift=0`)**.
  - `Hegel-O2O − Standard-R1`: **`util +0.0888 [+0.0563, +0.1225]`**, **`deliv +11.15 pp [+7.61, +14.68]`**, **`harm -5.47 pp [-8.98, -1.95]`**.
  - `Hegel-O2O − Flat-Memory-RL`: **`util +0.0611 [+0.0321, +0.0902]`**, **`deliv +9.85 pp [+6.93, +12.86]`**.
- **Matched BF16 `step_64` (`N=256`, `Standard-R1 parse = 99.6%`, `docs/hegel_o2o/g1_dev_reports/bf16_s64_g1_comparison_table.md`)**:
  - **`Hegel-O2O` (`0.3199`, `deliv 46.05%`, `harm 0.00% (0/256, UB 1.16%)`, `lift=12, ref=30`)** beats BOTH **`Flat-Memory-RL` (`0.2813`, `deliv 41.32%`, `harm 1.95%`, `lift=0`)** (`util +0.0387 [+0.0127, +0.0647]`, `deliv +4.73 pp [+1.97, +7.50]`, `harm -1.95 pp [-3.91, -0.39]`) AND **`Standard-R1 <reason>` (`0.2763`, `deliv 43.06%`, `harm 6.25% (D2 18.60%)`, `lift=0`)** (`util +0.0436 [+0.0180, +0.0664]`, `deliv +2.99 pp [+0.51, +5.32]`, `harm -6.25 pp [-9.38, -3.52]`).
  - **BF16 `step_64` Official Gate Shortfalls (Disclosed)**: Under `g1_report`, BF16 `s64` has `confirmatory_eligible=False` (missing `base_cot`, `frozen_hegel_tree`, `live_scheduler`), `Flat` R2 error reduction is **`11.33%`** (`< 40%`), `Standard-R1` delivery advantage is **`2.99 pp`** (`< 5 pp`) and cost saving is **`9.25%`** (`< 25%`). Additionally, default DEV rival selection without `--selected-rival flat_memory` selects `standard_r1` (`R2 util 0.346940`) over `flat_memory` (`R2 util 0.340315`).
- **Full 128-Update BF16 `Flat-Memory-RL` (`steps=128, overflow=0, max_drift=1.6028`)**: Replicates the FP16 append-only plateau (`util=0.2888`, `deliv=42.57%`, `harm=1.17%`, **`ADD=349, UPDATE=0, DELETE=0, NOOP=256`**, `144/112` commit/abstain wire attempts yielding `140` committed / `112` abstained / `4` active episode outcomes, `s16->s128` delta `-0.0053 [-0.0210, +0.0110]`), beaten by BF16 `Hegel-O2O` `s32` (`+0.0391`) and `s64` (`+0.0311`).

---

## 5. Complete Integrity, Stability & Deviation Disclosures

1. **ATMS Rebuild & Seal Verification**: `7,125` FP16 checks (`6,104` primary + `1,021` swap) across all 9 arms + `5,098` BF16 checks across 6 replication checkpoints passed `g1_diagnostics --verify-rebuild` with **`0/0/0` mismatches**. All `8,960` primary traces across `33` evaluation summaries declare `split=dev` and match DEV parent IDs/strata.
2. **FP16 vs BF16 Precision Bridge & Replay-Drift Audit**:
   - Pre-training 4-step precision bridge (`precision_bridge_comparison.json`): `0` overflow mismatches, `max_abs_param_delta_l2_diff = 3.54e-5`, `max_abs_rloo_loss_diff = 5.85e-5`, `max_abs_grad_norm_diff = 0.001710`, alongside non-trivial per-token logprob divergence: **`max_abs_kl_diff = 0.937301`**, **`max_abs_actor_logprob_diff = 0.859322`**, **`max_abs_post_update_probe_logprob_diff = 0.592707`**.
   - Across all `3 × 128 = 384` FP16 4-rank DDP updates (`node007`), `overflow_count = 0`, while replay drift warning steps (`>= 0.05`) were frequent (`81/128` FP16 Hegel, `max_drift = 0.302234` @ Step 113; `84/128` FP16 Flat, `max_drift = 0.404862` @ Step 46; `98/128` FP16 Standard-R1, `max_drift = 0.371889` @ Step 4; `128/128` BF16 Flat, `max_drift = 1.602783` @ Step 94). `Hegel-O2O` FP16 recorded one audited resume override: `replay_limit_overrides: [{'at_step': 112, 'from_limit': 0.25, 'to_limit': 1.0}]`.
   - On BF16 (`jtl110gpu`), `Hegel-O2O` ran cleanly under `drift <= 1.0` through Step 88 (`s0/16/32/64` archived), aborted at Step 89 (`1.303 > 1.0`), resumed from Step 80 under `--max-replay-logprob-diff 2.5 --allow-replay-limit-override` reproducing byte-identical `SCHEDULEURM_PROGRESS` records across all overlapping Steps 81–88, cleared Step 89 (`1.302981`), and aborted at Step 91 on **`19.91 > 2.5`** (`lora_dropout = 0.0` verified; sanitized verbatim logs archived in `docs/hegel_o2o/g1_dev_reports/bf16_hegel_drift_halt_evidence.txt`). We deliberately refused to raise the guard above `2.5` to prevent off-policy gradient corruption.
3. **Anti-Strawman `Standard-R1` Fix (`ff9e4dfd6`)**: Switched `<think>` wrapper to `<reason>` before all final `Standard-R1` runs, achieving `100.0%` parse rate at FP16 `s16/32/64/128` (`99.6–100.0%` BF16).
4. **Additional Honest Limitations**:
   - `demand_swap_crossover` is `2.22%` (`1/45`) on `Hegel-O2O` FP16 `s128` (`44` failed pairs: **`21` original-only + `23` swap-only** wrong first-bit errors), `2.22%` on `Flat-Memory-RL`, `0.00%` on `Standard-R1`, despite `97.78%` (`44/45`) accuracy on `xor_twin`.
   - `route_tree` pruned to `0` at FP16 `s64/s128` (after `34` turns at `s16` and `14` at `s32`), while `aufhebung_lift` (`38`), `refute` (`68` parsed / `42` accepted), and `invalidate_blanket` (`9`) remained active in `D2`.
   - `hegel_o2o_no_quarantine` exposes `6` stale-target commits (`0 -> 6`) and increases terminal refutations `13 -> 19` (total host refutations `135 -> 141`) with `0.0000` utility/harm delta because the sealed terminal scorer rejects invalid deliveries at seal time.
   - Stage-1 SFT (`sft_summary.json`): `1` epoch (`225` steps, `7,169` rows, `256` Design B pairs, `0` overflow skips, `264,415` tokens) supervised bare wire JSON without intermediate arithmetic/rational derivations.

---

## 6. Decision Request for Tier-W ChatGPT Web (`6.3 Astra Pro`)

Before touching `LOCKED_PILOT` (`0` runs to date), we request explicit adjudication between:
- **Revised Option A (Recommended by both Tier-1 Codex & Neon — Targeted DEV-Only SFT Derivation-Supervision Upgrade Before Single-Shot `LOCKED_PILOT`)**: Keep `LOCKED_PILOT` sealed and preserve the frozen `code_fc8b002e5` checkpoints and unaltered gate definitions (`40%` R2 error reduction). Run one matched, TRAIN-only Stage-1 SFT intervention identically across all 3 learned arms (`Hegel-O2O`, `Flat-Memory-RL`, `Standard-R1`) that adds compact, explicit arithmetic / rational-coefficient / demand-weight derivation supervision (fixing the `1/51` D1 and `0/43` D3 SFT structural bottleneck that mathematically caps R2 error reduction at `37.41%`), then re-run matched 128-update FP16 RLOO on `node007` and measure D1/D3 non-twin solving, D1/D3 `aufhebung_lift` admission, `demand_swap_crossover`, and overall R2 error reduction on `DEV`. Also obtain prospective sign-off on whether `coverage_non_inferior_1pp` should be reported both officially (including deterministic ceilings) and neural-only, and how to handle the unmeasured open-probe scheduler-regret clause.
- **Option B (Unlock `LOCKED_PILOT` Now with Frozen `code_fc8b002e5` Checkpoints)**: Run single-shot `LOCKED_PILOT` immediately on the current FP16 `step_128` checkpoints (`0.3609` vs `0.2985` vs `0.2787`, `0/192` R2 harm, `66.53%` D2-shifted error reduction) and accept an official Gate G1b partial-pass / D2-only mechanism claim (`25.33%` overall R2 error reduction) before scaling in Gate G2.
