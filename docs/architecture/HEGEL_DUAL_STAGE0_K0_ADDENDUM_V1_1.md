# Hegel-Dual | Stage-0 `K0` Prospective Admission, Single-Writer & One-Shot Census Addendum (§1.5, v1.1)

**Date**: 2026-12-21  
**Status**: **PROSPECTIVELY LOCKED PRIOR TO ANY STAGE-0 DATA DOWNLOAD OR EXTERNAL LEAN LINEAGE ACQUISITION** (`0` Stage-0 bytes downloaded, `0` external Lean packages fetched, `0` sealed holdout reads, `$0` / `0` live LLM calls).  
**Parent Revision & Immutable Bindings**:
- Historical closed M0 v2.2 revision: `feat/hegel-dual-rsi @ 9198ddab2b5d5c98a1258fddf2c2acfc5aaaf5b6` (preserved untouched; signed bundle archived unchanged in `workflow/m0_run_9198ddab2_archive/`).
- Applies to `docs/architecture/HEGEL_DUAL_STAGE0_PROTOCOL_V1.md` (`SHA-256: 275a2d74cc9d3882aab7058a6e7ce19d753e154c5074a2feddb4782d82b3f98b`, preserved untouched).
- Resolves ALL Turn-4 preconditions (`FREEZE_PROSPECTIVE_ADMISSION_AND_ONE_SHOT_CENSUS_ADDENDUM`, `ENFORCE_SINGLE_WRITER_NO_COLD_RECOVERY`, plus `T4-01`, `T4-02`, ex-falso map ban, coherent finite-population $N$, and `DIAG-REPEAT`).

---

## §1.5A — Pre-Acquisition Selection Procedure (Public Catalog Metadata Only)

### A.1 Arena A: Resolved Primary Targets, Grouping Keys, Challenge Rules & Exclusions

Uses the 8 named primary projects (`#1..#8`) and reserves (`R1`, then `R2`) from Stage-0 v1 §1.1 in strict rank order. Every schema ambiguity noted in Turn 4 is resolved below BEFORE fetching bytes:

| Rank | Source Project & Version / Component Rule | Primary Response | Grouping Key (Disjoint Outer & Block Splits) | Challenge Regime ($D_1^{\mathrm{reg}}$) | Mandatory Exclusions |
|---:|---|---|---|---|---|
| 1 | **Sandia PV-IV-EL** (OpenEI / DOE latest release; tabular `AnonDB.csv` + `IV Data.zip` ONLY; exclude `EL Data.zip` images) | Measured forward-sweep current $I$ (A) at voltage $V$ (V) | Module **Model ID** (ordered field rule: `Model` $\to$ `Module_Model` $\to$ `Brand` if model absent), keeping all repeats of a physical module together | High-voltage knee (`V > 0.75 * V_max_cal_median`) | All full-curve summaries (`Isc`, `Voc`, `Pmp`, `Imp`, `Vmp`, `FF`) |
| 2 | **UConn–ISU–ILCC Battery Aging** (Digital Commons @ UConn v1; `CyclingParameters.csv` + `rpt_data.zip` RPT capacity tests) | Measured remaining discharge capacity $Q_{\mathrm{rem}}$ (Ah) | **Operating condition ID (`Condition_ID`, 11 conditions) × Cell ID** (hold out operating conditions; keep all cycles of a cell together) | Late aging (`cycle_index > median_cal_cycle`) | Future capacity tests, realized EOL cycle, full-life degradation summaries |
| 3 | **UCI Concrete Compressive Strength** (UCI ID 165, CC BY 4.0) | Compressive strength (MPa) | Deterministic recipe cluster of the 7 ingredient columns (exact `<= 1e-6` mixes merged first, then deterministic Ward clustering into `K = 24` recipe clusters) | Late curing age (`age_days > 28`) | Any split placing the same mix recipe across train and eval at different ages |
| 4 | **UCI Hydraulic Systems** (UCI ID 447, CC BY 4.0) | Late-cycle measured temperature **`TS1` (°C)** (mean over seconds `50..59`; resolved strictly over pressure) | Complete component-state tuple **`(cooler, valve, pump_leak, accumulator)`** + non-overlapping cycle runs | Degraded fault states (`cooler < 100 ∨ valve < 100 ∨ pump_leak > 0 ∨ accumulator < 130`) | Seconds `20..59` of all channels, virtual efficiency (`CE, CP, SE`), overlapping windows |
| 5 | **UCI Gas Sensor Array Drift** (UCI ID 270, CC BY 4.0) | Steady-state resistance response **`S1_f1`** (feature index 1 of **Sensor #1**; resolved strictly to Sensor #1) | Chronological drift batch (**`Batch 1..10`**) | **Temporal drift (`Batch >= 7`)** (resolved strictly to drift over dose) | All other Sensor-1 derived features (`S1_f2..S1_f8`), later-batch calibration transforms |
| 6 | **UCI Fan Accelerometer** (UCI ID 846, CC BY 4.0) | Windowed RMS vibration magnitude $\sqrt{\overline{x^2+y^2+z^2}}$ per complete `(wconfid, pctid)` record | Complete **`(wconfid, pctid)`** configuration–speed record | High fan speed (`pctid >= 75`) | Splitting windows from the same `(wconfid, pctid)` record; single-fan scope (no cross-device claim) |
| 7 | **UCI Beijing Multi-Site Air Quality** (UCI ID 501, CC BY 4.0) | **24-hour-ahead `PM2.5`** ($\mu g/m^3$) at $t+24\text{h}$ from causal lagged history $[t-23\text{h}..t]$ | **Station cluster** (3 deterministic 4-station clusters ordered lexicographically) × non-overlapping forward calendar year blocks | Winter haze season (`month in {11, 12, 1, 2}`) | Contemporaneous `PM10/SO2/NO2/CO/O3`, future weather, cross-station imputation |
| 8 | **CAMELS-GB v2** (EIDC DOI `10.5285/9a46d428-958f-4ac1-86eb-94eee70c0955`, OGL; **daily** hydrometeorological CSVs + static landscape attributes ONLY) | Observed daily specific river discharge **`discharge_spec`** (mm/day) at $t+1\text{d}$ from causal lagged history | **Hydrometric drainage region / nested basin cluster** (keeping nested catchments together) × forward hydrological water-year blocks (`Oct–Sep`) | Wet / high-flow season (`month in {11, 12, 1, 2, 3}`) | Modeled discharge (`simulated_*`), full-period target-derived hydrology signatures (`q_mean`, `q95`, `baseflow_index`) |
| R1 *(reserve)* | **UCI ElectricityLoadDiagrams** (UCI ID 321, CC BY 4.0) | Next-day peak load (kW) at $t+1\text{d}$ | Held-out client ID clusters (16 deterministic clusters) × non-overlapping forward quarter blocks | Peak-demand season (`month in {6, 7, 8, 12, 1, 2}`) | Pre-activation zero periods, DST transition days |
| R2 *(reserve)* | **UCI UJIIndoorLoc** (UCI ID 310, CC BY 4.0) | Observed RSSI (dBm) of highest-coverage active WAP per building | Complete `(BUILDINGID, FLOOR, SPACEID, PHONEID)` cell | Upper floors (`FLOOR >= 3`) | Non-detection sentinel `+100` (removed prior to modeling, never treated as physical RSSI) |

- **Ordered Field-Selection Fallback**: Where an archive's exact column header varies in casing/whitespace, normalize to lowercase ASCII snake_case and apply the ordered alias list frozen in the admission parser (`k0_admission.py`) prior to first download; if no alias matches, reject with `REJ_SCHEMA_MISSING`.
- **Permanent Exclusions**: `TU Delft Yacht` and `NASA Airfoil` (M0 exposed), `NASA C-MAPSS FD003` (simulated, `0` credit), `SciLaws-Real Type II` (unpushed provenance).

### A.2 Arena B: Finite Metadata-Only External Lean `4.35.0` Catalog & Selection Rule

- **Single Lean Pin**: Lean `4.35.0` (`eb6cafb7290e8bd5f2937522d8d804f58f02bafc`) + `bwrap 0.6.1`.
- **External Provenance Guarantee (Zero CTMR Overlap by Construction)**:
  - **Primary External Catalog**: **`leanprover-community/batteries` @ exact release tag `v4.35.0`** (Apache-2.0, independent community package outside Lean core `Init`/`Std` used by CTMR).
  - **Reserve External Catalog**: **`leanprover-community/mathlib4` @ exact release tag `v4.35.0`** (Apache-2.0, strictly non-`Init`/non-`Std` leaf data modules ONLY if a `batteries` class fails objective eligibility).
  - **CTMR Confirmation Isolation**: `cai_v3/holdout_v2_manifest.json` (400 targets) remains **unmounted and NEVER queried** (not even for deduplication or overlap checks!).
- **Finite Candidate List, Deterministic Ordering, Tie-Break & Candidate Limit (`<= 3` modules per class, take FIRST eligible independent lineage per class, count any shared module/import lineage ONCE)**:
  1. **Class 1 (`Sequence indexing & bounds`)**: (1) `Batteries.Data.Array.Lemmas`, (2) `Batteries.Data.Vector.Lemmas`, (3) `Batteries.Data.List.Lemmas` (reserve: `Mathlib.Data.List.GetD`).
  2. **Class 2 (`Finite-map updates & lookup`)**: (1) `Batteries.Data.RBMap.Lemmas`, (2) `Batteries.Data.AssocList`, (3) `Batteries.Data.HashMap` (reserve: `Mathlib.Data.Finmap`).
  3. **Class 3 (`Integer division & remainder`)**: (1) `Batteries.Data.Int.Lemmas`, (2) `Batteries.Data.Nat.Gcd`, (3) `Batteries.Data.Rat.Lemmas` (reserve: `Mathlib.Data.Int.ModEq`).
  4. **Class 4 (`Fixed-width shifts & conversions`)**: (1) `Batteries.Data.BitVec.Lemmas`, (2) `Batteries.Data.UInt`, (3) `Batteries.Data.ByteArray` (reserve: `Mathlib.Data.ZMod.Defs`).
  5. **Class 5 (`Interval & order reasoning`)**: (1) `Batteries.Data.Fin.Lemmas`, (2) `Batteries.Data.Range.Lemmas`, (3) `Batteries.Data.Ord.Basic` (reserve: `Mathlib.Order.Interval.Finset.Nat`).
- **Tie-Break**: Exact catalog rank `(1 -> 2 -> 3 -> reserve)`, then lexicographic module path. Any declaration definitionally equivalent to M0's `Nat/MinMax` or `Char/Lemmas` targets is excluded objectively before slicing.

### A.3 Objective Admission / Rejection Codes, Minimums & Append-Only Admission Log

- **Objective Eligibility Criteria ONLY**: license verification, URL/tag availability (max `3` retries with exponential backoff; resumable `.part` downloads), immutable SHA-256 identity, measured-data provenance (A) / external repository provenance (B), schema parsing, minimum group/region support (`>= 8` disjoint groups with nonempty core & challenge per Arena A source; `>= 16` independent theorems per Arena B family: `2 Cal / 4 D1 / 4 D2 / 4 Eval / 2 Regression`), dependency separation, clean Lean `4.35.0` elaboration, and offline challenge-type equivalence.
- **Frozen Rejection Codes**: `ELIG_PASS`, `REJ_LICENSE`, `REJ_UNAVAILABLE`, `REJ_HASH_MISMATCH`, `REJ_NON_MEASURED`, `REJ_SCHEMA_MISSING`, `REJ_INSUFFICIENT_GROUPS`, `REJ_EMPTY_REGION`, `REJ_DEPENDENCY_OVERLAP`, `REJ_ELAB_FAIL`, `REJ_CHALLENGE_TYPE_MISMATCH`, `REJ_EXHAUSTED_ROSTER_HOLD`.
- **Append-Only Log**: Every attempted candidate (primary and reserve), exact version/URL, SHA-256, and rejection code is appended to `workflow/stage0_k0/admission_log.jsonl`.
- **Hard Anti-Cherry-Picking Ban**: Selection on residuals, policy gains, proof tractability, discovered transport counts, or achieved statistical power is strictly prohibited. Exhausting reserves without meeting `8` Arena A sources + `5` Arena B families returns **`HOLD`**.
- **Deterministic Bundle & Fold Assignment**: Sort admitted groups/theorems canonically (numeric decimal / source index), assign `Cal / D1 / D2 / Eval` and leave-one-project/family-out folds via fixed modular hashing of immutable source IDs before observing outcomes; determine missingness eligibility strictly BEFORE any randomization.

### A.4 Single-Writer Statistical Authority & Cold-Recovery Ban (Closes `T4-01` + `DIAG-REPEAT`)

- **Single Serialized Paired Authority**: For all zero-LLM Stage-0 runs, **ONE** serialized paired Core/Flat coordinator process owns the experiment from its first statistical allocation across all folds, arms, and workers.
- **OS-Level Exclusive Lock & Cold-Recovery Disabled**: `hegel_dual/stage0/authority.py` enforces an exclusive non-blocking OS file lock (`fcntl.flock(LOCK_EX | LOCK_NB)`) bound to `experiment_id` and **disables cold checkpoint recovery** for live Stage-0 statistical runs. A second process attempting to start or recover the same `experiment_id` is rejected fail-closed with `0` evidence writes. Loss of the authoritative process returns **`HOLD`** (zero post-crash reconstruction!).
- **Diagnostic Isolation (`DIAG-REPEAT`)**: Synthetic diagnostic runs generate unique per-invocation diagnostic-only `experiment_id`s (e.g., `diag:<name>:<uuid4>`) and NEVER clear or reset the live experiment authority table.

---

## §1.5B — Pre-Census Lock & Coherent Finite-Population Sampling

After provenance admission passes and **BEFORE** running the single blinded census:
1. Freeze final roster membership (`8` A sources, `5` B families), all raw/decompressed/parsed SHA-256s, exclusion lists, bundle identities, outer folds, corruption-generator partitions, neutral enumerator version, search budget, ordering, normalization, and deduplication rules into `workflow/stage0_k0/k0_frozen_panel_manifest.json`.
2. Freeze null $p_j$, design alternative $q_j$, multiplicity $m_j$, alpha allocation $\alpha_j$, and cost plan for every statistical-only case, and verify $\ge 90\%$ prospective crossing power under Stage-0 v1 §1.3 (any budget revision applies equally to all arms prospectively; power failure NEVER triggers replacing a source or case; unfixable under-power returns **`HOLD`**).
3. **Coherent Finite-Population Without-Replacement Design**: Whenever the finite-archive randomized exception (`u_i = min(1, (N*p - sum_{k<i} Z_k) / (N - i + 1))`) is invoked, **first remove all declared unavailable blocks** to freeze the coherent eligible finite population size $N$ and fixed bounded losses under a **frozen** predictor (strictly separate from fitting data), and **then** randomize its reveal order on a precommitted tape. Adaptive fitting on the same confirmation sequence is prohibited without a separately justified conditional model.

---

## §1.5C — Anti-Vacuity Positive Structural Map Rule & One-Shot Blinded Census

1. **Positive Structural Transfer-Map Requirement (Eliminates Ex-Falso $\neg B \vdash B \Rightarrow \tau(A)$)**:
   - A standalone target refutation $\neg B$ can trivially prove $B \Rightarrow \tau(A)$ by contradiction without any genuine transfer. Therefore, **every** qualifying transfer map $B \Rightarrow \tau(A)$ in BOTH Arena A and Arena B MUST be produced by a **frozen positive structural map grammar** (domain inclusion, scope restriction, algebraic/unit identity, or compositional structural translation) verified **independently of BOTH $\neg A$ and $\neg B$** and without invoking any direct target solver on $B$!
   - The target exclusion $\neg B$ is then derived solely by applying the independently verified structural map $B \Rightarrow \tau(A)$ to a live revalidated source refutation $\neg \tau(A)$. A separately verified direct target denial may serve only as an offline audit check.
2. **One-Shot Blinded Neutral Census**:
   - An independent custodian runs the frozen neutral enumerator **ONCE** over the locked panel and returns aggregate counts only (retaining a full auditor-only log).
   - Distinct counting unit: normalized `(source_claim, target_claim)` pair with provenance across **different client origins**, collapsing duplicate wrappers, aliases, renamings, retries, intervention copies, and fold repetitions, where `target_claim` arose independently and was committed BEFORE frontier lookup.
   - Required minima: **$\ge 10$ qualifying opportunities per arena across $\ge 3$ groups (including $\ge 2$ on unmodified streams)** plus **$\ge 1$ prospective transition candidate per arena**.
   - **Hard One-Shot Stop Rule**: If the census fails ANY minimum, return **`HOLD`** for this protocol version immediately. Zero post-census source substitution, extra candidate search, grammar revision, or renewed eligibility query is permitted under v1.1!

---

## §1.5D — Entry-Point Single-Writer Gate Before Admitting Statistical Evidence

Before any prospective statistical evidence is admitted in Stage-0:
1. Run a real two-process simultaneous entry-point test (modeled on `Hegel_Dual_T4_Recovery_Probe.py`) against the Stage-0 single-writer coordinator: under two fresh Python interpreters starting simultaneously against the same `experiment_id`, **at most one** process may acquire ownership or publish an admission (the second MUST fail closed with `0` Core and `0` Flat writes, and cold recovery remains disabled!).
2. Re-run all same-process tests (`T2-04A`, `T2-04B`, `100/100` concurrent races) AND repeated in-process diagnostic invocations (`DIAG-REPEAT` verified fixed without clearing live experiment authorities!).
