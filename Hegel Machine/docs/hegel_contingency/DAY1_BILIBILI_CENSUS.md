# Stream 1 Day-1 Real-Data Bilibili Census & Anti-Leakage Placebo Report (`Gate D1-A: PASS`)

**Host:** `jtl110gpu2`
**Source Channel:** `https://space.bilibili.com/539418077?spm_id_from=333.337.0.0` (`215 GB`, `1,499` episodes)
**Host Provenance Receipt:** `/mnt/data/erzhu419/carla_bench2drive/stream1_day1_census/source_receipt.json`
**Host Ledgers:** `/mnt/data/erzhu419/navsim_evoad/exp/{g1_full_v1, g5a_triage_full, g5_dual_queue_v1, fast_gate3_e6_v1}`
**Upstream Pipeline Scripts:** `/mnt/data/erzhu419/navsim_evoad/code_repo/data_pipelines/crash_extract/{g1_media_audit, g2_vision_geom, g3_calibration}`

---

## 1. Exact Cohort Reconciliation (Zero Double-Counting)

| Cohort | Records | Unique Events | Independent `split_groups` | Notes |
| --- | ---: | ---: | ---: | --- |
| Raw G1 audit (`g1_full_v1`) | 42,932 | 42,225 | 40,425 | 1,499 episodes, 19,090,835 frames (all `ffprobe` PTS) |
| G5a non-dev triage (`g5a_triage_full`) | 42,900 | — | — | `42,900` 1a + `4,617` 1b rows (`32` `dev_ep1990` separate) |
| Canonical `ego_front` traffic (`non-intro`) | 26,938 | **26,646** | **25,395** | Matches `manifest_rep_pop_n = 26,973` (35 intro/dev delta) |
| Selected dual-queue (`selected_3933`) | 3,933 | 3,933 | 3,902 | Exact identity: `3,500` priority + `500` rep − `67` overlap = `3,933` (`3,926` non-intro; `dev_ep1990 = 32` is disjoint and stored separately outside `selected_record_ids.json`) |
| Representative sample (`rep_500`) | 500 | 500 | 500 | `8` overlap with historical R2 |
| Historical V1 E6 R2 (`r2_109`) | 109 | 109 | 109 | 100% contained in `selected_3933` |
| Hard-negative index (`hard_neg_24881`) | 24,881 | — | — | `24,664` overlap with `ego_front_traffic` |

---

## 2. Exact `2s / 3s / 4s` Clean-Shot Survival & Strict 16-Frame 10 Hz PTS Grid (`hegel_contingency.prefix_audit`)

Anchor: `event_peak_sec`. Required uninterrupted `NORMAL_CANDIDATE` pre-peak footage for `1.5 s` (`16` endpoint-inclusive frames at `10 Hz`) causal history: `3.5 s / 4.5 s / 5.5 s`.

| Cohort | Lead `h` | Media-1× Normal Clips (`uniq_groups`) | With Visible HUD Clock (`uniq_groups`) | Strict `16`-Frame `10 Hz` `grid_ok` (`40/60/80 ms`) | Worst-Case `[0.5, 1.5]` Duration Definite |
| --- | :---: | ---: | ---: | ---: | ---: |
| `ego_front_traffic` (26,646 canon events) | **2 s** | 10,692 (**10,375**) | **7,874** | **10,611** (0 loss 40→80 ms) | **3,551** |
| `ego_front_traffic` | **3 s** | 8,370 (**8,174**) | **6,213** | **8,310** (0 loss 40→80 ms) | **1,756** |
| `ego_front_traffic` | **4 s** | 6,174 (**6,058**) | **4,605** | **6,129** (0 loss 40→80 ms) | **849** |
| `selected_3933` (3,933 canon) | **2 s** | 1,649 (**1,643**) | **1,588** | **1,640** | **541** |
| `selected_3933` | **3 s** | 1,272 (**1,269**) | **1,226** | **1,264** | **273** |
| `selected_3933` | **4 s** | 940 (**938**) | **905** | **935** | **125** |
| `rep_500` (500) | **2 / 3 / 4 s** | 205 / 155 / 121 | 150 / 112 / 88 | — | 70 / 35 / 16 |
| `r2_109` (109) | **2 / 3 / 4 s** | 40 / 26 / 18 | 40 / 26 / 18 | — | 8 / 7 / 4 |

**Key Diagnostic Finding (Clock Precision Inequality):** Under blanket unverified G1 `rate_bounds = [0.5, 1.5]`, a `2 s` media lead maps to a `2.0 s` wide physical interval `[1.0, 3.0] s >> 0.08 s`, yielding `strict_phys_pts grid_ok = 0` despite `3,551` duration-definite clips. Moreover, passing `prefix_audit`'s strict `80 ms` physical grid at the oldest `L = h + 1.5 = 3.5 s` target mathematically requires total interval width $(r_+ / r_- - 1) \cdot L < 0.08\text{ s}$ (uniform rate uncertainty strictly tighter than **`±1.1%`**; note that uniform `±2%` yields `≥ 142.9 ms > 80 ms` and still fails the `80 ms` grid). Therefore, we make **zero projected physical-grid count claims** until multi-second HUD integer-clock regression on the `7,874` HUD-clock groups (`1,588` in `selected_3933`) empirically passes `prefix_audit` on disk. Meanwhile, speed-up-invariant relative emergence phase ($\phi$) and ordinal temporal cues can train immediately on all **`10,611`** `40 ms`-verified `media_1x_pts` events.

**Live `media_pts.py` FFprobe Parity:** Verified 5 full-episode raw `.mp4` files (`0001_BV1Da411r7NP.mp4` through `0006_BV1ML4y1b78C.mp4`, `10,730–12,071` frames each): all 5 passed with `t0 = 0.0` and `strictly_monotone = True`. All `26/26` v0.1.0 tests (including `test_local_pts`) passed on `jtl110gpu2` (`0.168 s`).

---

## 3. Anti-Leakage `N1/N2` Matched Risk-Set Overlap & Position-Only Placebo Verification (`<= 0.55`)

Root-disjoint partitions (`train / dev / holdout` hashed by `split_group` BEFORE matching), symmetric clean follow-up `h + 0.5 s` in BOTH arms, and `1.0 s` pre-peak quiet guard:

| Lead `h` | Eligible Cases (`sym. followup`) | `N1 >= 1` | `N2 >= 1` Distinct Root | `N2 >= 2` Distinct Roots | `N2 >= 4` Distinct Roots |
| :---: | ---: | ---: | ---: | ---: | ---: |
| **2 s** | 2,669 | 1,996 | **1,778** | **1,525** | **1,145** |
| **3 s** | 2,161 | 1,713 | **1,474** | **1,254** | **907** |
| **4 s** | 1,651 | 1,247 | **1,056** | **881** | **614** |

### Operational Placebo Probe — 5-Fold Root-Grouped Logistic Regression on Pure Nuisance/Position Features (`lead = 2 s`)

*Denominator reconciliation note:* The table above (`1,778` `N2 >= 1` cases) used a single-interval post-peak `clean_end` (`2,669` symmetric-followup eligible cases) and `max_q = 6` quiet windows/clip. The caliper sweep below walks across contiguous `NORMAL_CANDIDATE` intervals past the peak (`clean_bounds`), yielding `9,382` symmetric-followup eligible cases (`max_q = 8` quiet windows/clip, finer 9-edge position bins, and distinct-root control reuse cap `<= 2`), from which `0.35 s` caliper matching selects `1,997` matched 1:1 pairs (`3,994` windows).

| Matching Regime | Matched Pairs (`1:1`, reuse cap `<= 2`) | Position-Only 3-Feat AUROC (`elapsed, remaining, clip_num`) | All-5 Nuisance AUROC (`+ ep, hud_clk`) | Turn-2 Gate (`<= 0.55`) |
| --- | ---: | ---: | ---: | :---: |
| Naive Unmatched (NO `N2` matching) | 38,558 windows (9,382 pos) | **`0.8366`** | — | **FAIL** (severe clip-position shortcut!) |
| Coarse `N2` bins only | 4,009 pairs | `0.5773` | `0.5771` | FAIL (within-bin edge shift) |
| `N2` + `0.50 s` caliper | 3,319 pairs | `0.5560` | `0.5548` | BORDERLINE |
| **`N2` + `0.35 s` caliper (LOCKED DEFAULT)** | **1,997 pairs (3,994 windows)** | **`0.5129`** | **`0.5063`** | **PASS (`<= 0.55`)** |
| `N2` + `0.25 s` caliper (strict sensitivity) | 1,392 pairs (2,784 windows) | `0.4761` | `0.4670` | **PASS (`<= 0.55`)** |
| `N2` + `0.15 s` caliper | 822 pairs | `0.4696` | `0.4456` | **PASS (`<= 0.55`)** |

**Decision:** **`Gate D1-A: PASS`**. Lock `N2` + `0.35 s` caliper matching as the primary anti-leakage matching panel (`1,997` matched distinct-root pairs at 2 s lead, `AUROC = 0.5063`, ~4× the 500-event Day-1 greenlight floor).
