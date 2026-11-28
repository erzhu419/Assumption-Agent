# Hegel `M10.1.1` Contract Review & `M10.2` De-Scaffolded Selective Bounded DAG Discovery (`H = 16`) Report (with `M10.2.1` Audit Calibration)

> **Protocol Disclosure & Dual-SHA Provenance Banner (`M10.2.1` Zero-LLM Audit Calibration)**
> - `usage_completeness`: **`partial_unknown_usage`** (`14` / `3,309` confirmation logical calls with unknown usage: `Mono=0, Eager=8, Hegel=6`)
> - `execution_completeness`: **`contains_infrastructure_interruptions`** (`13` UUID-matched external `codex-router` `ACCOUNT_SWITCH_QUIET_WINDOW_DEFAULT_SEC` `NameError` calls + `1` planner call `dcc91322d0494a07aabe6e1fbd0c4863` without preserved `stderr`; `4` episodes affected; `H = 12` is NOT a clean pre-fault checkpoint)
> - `equal_pre_llm_probe_cap_verified`: **`false`** (configured cap `4`, but `Eager` `68` episodes and `Hegel_Selective` `54` episodes executed an uncounted extra pre-LLM health CV probe after `4` counted pre-probes before the first paid LLM call; conservative novel-code-map lower bound `Eager >= 11`, `Selective >= 2`)
> - `primary_quality_claim`: **`observed_pipeline_outcome_with_protocol_deviations`**
> - `reported_original_score_preserved`: **`true`** (original `run_id = m102_confirmation_20261128T145036Z_a032935b`, protocol SHA `bd6cb66f0f505253de8a01b237d801745f051b8e7e0d8b6f422dbbb18289fa43`, summary SHA `dfc0ab5a40e3014e9eaaecf97e91768acee1dce0df65192132e53ad5b9f14172`, and raw scores/ledgers preserved untouched)
> - **Execution Freeze vs Delivery HEAD SHA**: Paid execution commits (`5001ba914` dev & `d8d15a8ab` confirmation, `2,727` `.py` files) shared `source_tree_sha256 = 4a086673a3bbab4b85d403b24a6ec2c439a76246484743f9204f32c134e2a8a9`; post-run delivery anchor `7195c936c` has `source_tree_sha256 = 8bc79da8d20f96c935d73caac8530aa5aff3ccf196470269c8f9eace97d40a3d` (external `codex-router` outside repo tree hash). See companion errata [docs/58b_M10_2_1_Audit_Closure_and_Errata.md](58b_M10_2_1_Audit_Closure_and_Errata.md).

## 1. Executive Summary, Activity-Aligned Cost Identity, & Verdicts (`H = 16` Primary Endpoint)

1. **Design & Scope Calibration (`U02 / U05 / U06` + `V01 / V08 / V09`)**: All 3 arms (`Flat_MonolithicArchive_Online`, `Eager_BoundedDAG_Online`, `Hegel_SelectiveBoundedDAG_Online`) remove explicit `panel_a/b/c` splitting recipes, use role-blind `stat_00..stat_17` observables (while symmetrically retaining auxiliary public calibration sub-tables and statistical grouping priors; `inspect_monolithic_code_ast_separability` is a bounded syntactic heuristic), enforce `_TrackedPayloadDict` runtime edge-access tracking (not causal edge necessity proof), and share `0`-LLM guard pre-checks (`M10.1` had `86` unadopted post-overlap guard calls = `1,663,837 v2`, with `10/64` step-end snapshots matching the production skip predicate = `249,347 v2`, no counterfactual savings claimed). Configured pre-LLM probe cap was `4`, with `68` Eager and `54` Selective episodes executing an uncounted extra pre-LLM health CV probe in the sealed run (unified into the hard `4`-probe budget in `M10.2.1`).
2. **Primary Economic Endpoint (`Hegel_Selective − Flat_Monolithic`, `n = 8, H = 16`)**: Steelmanned `Flat_Monolithic` achieved **`125/128` (`97.7%`)** at `23,536,248 v2`; `Hegel_Selective` achieved **`120/128` (`93.8%`)** (diff `-3.90625pp`, unrounded cluster Bootstrap 95% CI `[-10.9375pp, +0.78125pp]`, paired-`t` 95% CI `[-11.7750pp, +3.9625pp]`), with known `Scope-1` delta **`+4.75%`** (`+1,117,083 v2`, `3/8` clusters cheaper, exact sign-flip `p = 0.453125`, unknown-usage lower bound `>= +1,117,083 v2`). Pooled verdicts: `cost_superiority_supported = False`, `quality_noninferiority_bootstrap_supported = False`, `finite_observed_break_even_reached = False` (`K* = unknown_partial_usage`).
3. **Activity-Aligned Cost Identity (`V03`, Retiring Conditional Pure-Solve Bucketing)**: All solving / node synthesis / monolithic fallback delta **`-634,956 v2` (`-3.08%`)** + all structure proposals **`+1,418,662 v2`** + guard induction delta **`+333,377 v2`** = **`+1,117,083 v2`** (algebraic free-proposal counterfactual is only `-301,579 v2` / `-1.28%`).
4. **Comparison vs Eager DAG & Stratum `B1` vs `B2` Substructure**: Observed `Hegel_Selective` vs `Eager_BoundedDAG` passed **`120/128` (`93.8%`) vs `114/128` (`89.1%`)** (`+4.6875pp`, unrounded Bootstrap 95% CI `[-3.90625pp, +15.625pp]`, paired-`t` `[-7.7246pp, +17.0996pp]`), with `7` vs `14` failed-search events and **`-4.93%`** (`-1,277,984 v2`, `p = 0.851562`, `K* = unknown_partial_usage`). On **Stratum B (`n = 4`: `B1` `2` held-out static topologies + `B2` `2` shift-order/regime-switch clusters)**: `Hegel − Mono` tied `63/64` vs `63/64` (unrounded Bootstrap CI `[-4.6875pp, +4.6875pp]` vs paired-`t` `[-8.1202pp, +8.1202pp]`; exact `0` unknowns, `-437,377 v2` / `-3.49%`, `p = 0.625000`; `B1` `[0pp, 0pp]` is a degenerate `n=2` zero-variance interval).
5. **Complete `M10.2` R&D Ledger**: Dev (`n=4, H=16`) `1,540` calls / `37,005,845 v2` (`0` unknown) + Confirmation `3,309` calls / `76,272,930+x v2` (`14` unknown) = **`4,849` calls / `113,278,775+x v2`** (`14` unknown attempts).

## 2. Confirmation (`n = 8, H = 16`, `128` Episodes/Arm) Raw Master Table (Scores Preserved)

| Arm | Strict Pass | Solver-Free Pass | **All-Role Zero-Call Pass** | Comp. Reuse | Max(Tot+ExtraHealth) Pre-Probes | Total Calls | Solver Turns | Scope-1 v2 | stream_solve | dag_prop | dag_synth | dag_failed | dag_merge | guard_ind | Container Sec | Max K/d/fo |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Flat_MonolithicArchive_Online` | **125/128 (97.7%)** | 43/128 | **38/128** | 0 | 4 (346) | 1020 | 943 | **23,536,248** | 20,624,120 | 0 | 0 | 0 | 0 | 2,912,128 | 1,376.68s | 1/1/0 |
| `Eager_BoundedDAG_Online` | **114/128 (89.1%)** | 49/128 | **37/128** | 13 | 4 (367 (+68 extra_health_cv)) | 1119 | 953 | **25,931,315** | 0 | 1,319,768 | 13,191,856 | 3,756,943 | 4,965,954 | 2,696,794 | 1,697.80s | 4/3/2 |
| `Hegel_SelectiveBoundedDAG_Online` | **120/128 (93.8%)** | 46/128 | **39/128** | 5 | 4 (366 (+54 extra_health_cv)) | 1080 | 928 | **24,653,331** | 4,660,314 | 1,276,275 | 10,908,073 | 2,162,214 | 2,400,950 | 3,245,505 | 1,752.35s | 4/3/2 |

## 3. Activity-Aligned 2D Cost Decomposition (`V03`)

| Actual Computation Activity (Invariant to Outcome Retagging) | `Flat_Monolithic` (`v2`) | `Eager_BoundedDAG` (`v2`) | `Hegel_Selective` (`v2`) | `Hegel − Mono` Delta |
|---|---:|---:|---:|---:|
| **All solving / node synthesis / monolithic fallback** (incl. Selective failed node synth `2,019,827`, rewire synth `495,713`, mono fallback `1,905,237`) | `20,624,120` | `21,682,817` | **`19,989,164`** | **`-634,956` (`-3.08%`)** |
| **All structural proposals** (completed `1,276,275` + failed `142,387`; `Eager` incl. `231,936` failed) | `0` | `1,551,704` | **`1,418,662`** | **`+1,418,662`** |
| **Feasible-domain guard induction (`guard_induction`)** | `2,912,128` | `2,696,794` | **`3,245,505`** | **`+333,377`** |
| **Total Known `Scope-1` (Exact Conservation)** | **`23,536,248`** | **`25,931,315`** | **`24,653,331`** | **`+1,117,083` (`+4.75%`)** |

## 4. Nested Horizon Trajectory (`H = 4, 8, 12, 16`; Note: `H = 12` Includes `Eager b02/S10, Eager b02/S11` Router Faults)

### 4.1 `Hegel_SelectiveBoundedDAG_Online − Flat_MonolithicArchive_Online`

| Horizon | Pair Pre-Fault Clean? | Campaign Pre-Fault Clean? | Passes | Unrounded Quality Boot 95% CI (`t` 95% CI) | Scope-1 % (Total Δv2) | Cluster Wins | Cost `p` | Cost Mean Boot 95% CI | Cost Sup / Boot NI (`t` NI) |
|---|---|---|---|---|---:|---:|---:|---|---|
| `H = 4` | `YES` | `YES` | `32/32` vs `31/32` | `[0pp, +9.375pp]` (`t`: `[-4.2645pp, +10.5145pp]`) | **`-8.65%`** (`-576,140`) | `5/8` | `0.515625` | `[-257,771.65, +117,541.12]` | `False` / `True` (`t`: `True`) |
| `H = 8` | `YES` | `YES` | `62/64` vs `61/64` | `[-3.125pp, +6.25pp]` (`t`: `[-5.1348pp, +8.2598pp]`) | **`+10.89%`** (`+1,226,547`) | `3/8` | `0.429688` | `[-113,349.54, +451,512.60]` | `False` / `True` (`t`: `False`) |
| `H = 12` | `YES` | `NO (Eager b02 S10/S11)` | `93/96` vs `93/96` | `[-4.1667pp, +4.1667pp]` (`t`: `[-5.2664pp, +5.2664pp]`) | **`+4.72%`** (`+837,258`) | `4/8` | `0.531250` | `[-154,231.24, +388,607.89]` | `False` / `True` (`t`: `False`) |
| `H = 16` **(Primary)** | `NO (unk=6+0)` | `NO (Eager b02 S10/S11, Hegel a03 S14/S15)` | `120/128` vs `125/128` | `[-10.9375pp, +0.78125pp]` (`t`: `[-11.7750pp, +3.9625pp]`) | **`+4.75%`** (`+1,117,083`) | `3/8` | `0.453125` | `[-120,070.25, +448,518.60]` | `False` / `False` (`t`: `False`) |

### 4.2 `Hegel_SelectiveBoundedDAG_Online − Eager_BoundedDAG_Online`

| Horizon | Pair Pre-Fault Clean? | Campaign Pre-Fault Clean? | Passes | Unrounded Quality Boot 95% CI (`t` 95% CI) | Scope-1 % (Total Δv2) | Cluster Wins | Cost `p` | Cost Mean Boot 95% CI | Cost Sup / Boot NI (`t` NI) |
|---|---|---|---|---|---:|---:|---:|---|---|
| `H = 4` | `YES` | `YES` | `32/32` vs `32/32` | `[0pp, 0pp]` (`t`: `[0pp, 0pp]`) | **`+5.55%`** (`+319,640`) | `3/8` | `0.781250` | `[-187,994.25, +277,265.75]` | `False` / `True` (`t`: `True`) |
| `H = 8` | `YES` | `YES` | `62/64` vs `57/64` | `[0pp, +15.625pp]` (`t`: `[-1.7612pp, +17.3862pp]`) | **`-13.03%`** (`-1,871,405`) | `5/8` | `0.437500` | `[-718,646.83, +157,184.32]` | `False` / `True` (`t`: `True`) |
| `H = 12` | `NO (unk=0+8)` | `NO (Eager b02 S10/S11)` | `93/96` vs `86/96` | `[+1.0417pp, +15.625pp]` (`t`: `[-2.1568pp, +16.7401pp]`) | **`-3.36%`** (`-646,952`) | `4/8` | `0.679688` | `[-530,825.08, +318,185.38]` | `False` / `True` (`t`: `True`) |
| `H = 16` **(Primary)** | `NO (unk=6+8)` | `NO (Eager b02 S10/S11, Hegel a03 S14/S15)` | `120/128` vs `114/128` | `[-3.90625pp, +15.625pp]` (`t`: `[-7.7246pp, +17.0996pp]`) | **`-4.93%`** (`-1,277,984`) | `3/8` | `0.851562` | `[-840,276.26, +337,730.62]` | `False` / `True` (`t`: `False`) |

## 5. Unrounded Full-Precision Stratified Primary Endpoint (`H = 16`, `V10 / V11`)

| Comparison | Stratum | Passes | Unrounded Quality Boot 95% CI (`t` 95% CI) | Cost % (Total Δv2) | Cost `p` | Cost Sup / Boot NI (`t` NI) |
|---|---|---|---|---:|---:|---|
| Hegel − Monolithic | Pooled all clusters (n=8) | `120/128` vs `125/128` | `[-10.9375pp, +0.78125pp]` (`t`: `[-11.7750pp, +3.9625pp]`) | **`+4.75%`** (`+1,117,083`) | `0.453125` | `False` / `False` (`t`: `False`) |
| Hegel − Eager DAG | Pooled all clusters (n=8) | `120/128` vs `114/128` | `[-3.90625pp, +15.625pp]` (`t`: `[-7.7246pp, +17.0996pp]`) | **`-4.93%`** (`-1,277,984`) | `0.851562` | `False` / `True` (`t`: `False`) |
| Eager DAG − Monolithic | Pooled all clusters (n=8) | `114/128` vs `125/128` | `[-17.96875pp, -1.5625pp]` (`t`: `[-19.3882pp, +2.2007pp]`) | **`+10.18%`** (`+2,395,067`) | `0.437500` | `False` / `False` (`t`: `False`) |
| Hegel − Monolithic | Stratum A seen families (n=4) | `57/64` vs `62/64` | `[-18.75pp, 0pp]` (`t`: `[-26.6384pp, +11.0134pp]`) | **`+14.12%`** (`+1,554,460`) | `0.250000` | `False` / `False` (`t`: `False`) |
| Hegel − Eager DAG | Stratum A seen families (n=4) | `57/64` vs `58/64` | `[-9.375pp, +6.25pp]` (`t`: `[-16.4802pp, +13.3552pp]`) | **`+4.51%`** (`+542,774`) | `0.625000` | `False` / `False` (`t`: `False`) |
| Eager DAG − Monolithic | Stratum A seen families (n=4) | `58/64` vs `62/64` | `[-10.9375pp, -1.5625pp]` (`t`: `[-14.3702pp, +1.8702pp]`) | **`+9.19%`** (`+1,011,686`) | `0.250000` | `False` / `False` (`t`: `False`) |
| Hegel − Monolithic | Stratum B1 held-out static topology (n=2) | `32/32` vs `32/32` | `[0pp, 0pp]` *(deg n=2)* (`t`: `[0pp, 0pp]`) | **`-1.33%`** (`-94,883`) | `1.000000` | `False` / `True` (`t`: `True`) |
| Hegel − Eager DAG | Stratum B1 held-out static topology (n=2) | `32/32` vs `25/32` | `[+6.25pp, +37.5pp]` (`t`: `[-176.6594pp, +220.4094pp]`) | **`-24.96%`** (`-2,347,261`) | `0.500000` | `False` / `True` (`t`: `False`) |
| Eager DAG − Monolithic | Stratum B1 held-out static topology (n=2) | `25/32` vs `32/32` | `[-37.5pp, -6.25pp]` (`t`: `[-220.4094pp, +176.6594pp]`) | **`+31.49%`** (`+2,252,378`) | `0.500000` | `False` / `False` (`t`: `False`) |
| Hegel − Monolithic | Stratum B2 shift order/regime switch (n=2) | `31/32` vs `31/32` | `[-6.25pp, +6.25pp]` (`t`: `[-79.4138pp, +79.4138pp]`) | **`-6.37%`** (`-342,494`) | `1.000000` | `False` / `False` (`t`: `False`) |
| Hegel − Eager DAG | Stratum B2 shift order/regime switch (n=2) | `31/32` vs `31/32` | `[0pp, 0pp]` *(deg n=2)* (`t`: `[0pp, 0pp]`) | **`+11.69%`** (`+526,503`) | `0.500000` | `False` / `True` (`t`: `True`) |
| Eager DAG − Monolithic | Stratum B2 shift order/regime switch (n=2) | `31/32` vs `31/32` | `[-6.25pp, +6.25pp]` (`t`: `[-79.4138pp, +79.4138pp]`) | **`-16.17%`** (`-868,997`) | `1.000000` | `False` / `False` (`t`: `False`) |
| Hegel − Monolithic | Stratum B combined (B1+B2) (n=4) | `63/64` vs `63/64` | `[-4.6875pp, +4.6875pp]` (`t`: `[-8.1202pp, +8.1202pp]`) | **`-3.49%`** (`-437,377`) | `0.625000` | `False` / `True` (`t`: `False`) |
| Hegel − Eager DAG | Stratum B combined (B1+B2) (n=4) | `63/64` vs `56/64` | `[0pp, +28.125pp]` (`t`: `[-17.6278pp, +39.5028pp]`) | **`-13.09%`** (`-1,820,758`) | `0.750000` | `False` / `True` (`t`: `False`) |
| Eager DAG − Monolithic | Stratum B combined (B1+B2) (n=4) | `56/64` vs `63/64` | `[-29.6875pp, +3.125pp]` (`t`: `[-40.6345pp, +18.7595pp]`) | **`+11.04%`** (`+1,383,381`) | `0.625000` | `False` / `False` (`t`: `False`) |
| Hegel − Monolithic | Monolithic negative control (n=1) | `15/16` vs `16/16` | `[-6.25pp, -6.25pp]` (`t`: `N/A`) | **`-4.08%`** (`-36,840`) | `1.000000` | `False` / `False` (`t`: `False`) |
| Hegel − Eager DAG | Monolithic negative control (n=1) | `15/16` vs `16/16` | `[-6.25pp, -6.25pp]` (`t`: `N/A`) | **`+8.53%`** (`+68,164`) | `1.000000` | `False` / `False` (`t`: `False`) |
| Eager DAG − Monolithic | Monolithic negative control (n=1) | `16/16` vs `16/16` | `[0pp, 0pp]` *(deg n=1)* (`t`: `N/A`) | **`-11.62%`** (`-105,004`) | `1.000000` | `False` / `True` (`t`: `False`) |
| Hegel − Monolithic | Multi-node non-monolithic (n=7) | `105/112` vs `109/112` | `[-11.6071pp, +1.7857pp]` (`t`: `[-12.9259pp, +5.7831pp]`) | **`+5.10%`** (`+1,153,923`) | `0.406250` | `False` / `False` (`t`: `False`) |
| Hegel − Eager DAG | Multi-node non-monolithic (n=7) | `105/112` vs `98/112` | `[-2.6786pp, +17.8571pp]` (`t`: `[-7.9088pp, +20.4088pp]`) | **`-5.36%`** (`-1,346,148`) | `0.828125` | `False` / `True` (`t`: `False`) |
| Eager DAG − Monolithic | Multi-node non-monolithic (n=7) | `98/112` vs `109/112` | `[-20.5357pp, -2.6786pp]` (`t`: `[-22.2444pp, +2.6015pp]`) | **`+11.05%`** (`+2,500,071`) | `0.406250` | `False` / `False` (`t`: `False`) |

## 6. Per-Cluster Confirmation Table, All-Solve Activity Diff, & Structured `K*`

| World ID | Stratum | Hidden Topology | Mono Pass (v2) | Eager Pass (v2) | **Hegel Pass (v2)** | H−M % | H−M All-Solve Δ (%) | H−E % | Solver-Free / **All-Zero** | Max K/d/fo | Structured `K*` (vs M / vs E) |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| `conf_m102_a01` | `stratum_a_seen_topology` | `monolithic_coupled` | 16/16 (903,879) | 16/16 (798,875) | **15/16 (867,039)** | `-4.08%` | `-36,781 (-4.14%)` | `+8.53%` | 13 / **13** | K=1,d=1,fo=0 | `not_reached (complete) / not_reached (rob=True)` |
| `conf_m102_a02` | `stratum_a_seen_topology` | `chain_k3_variable_cut` | 15/16 (4,008,657) | 14/16 (4,512,756) | **15/16 (4,126,278)** | `+2.93%` | `-168,775 (-4.84%)` | `-8.56%` | 2 / **2** | K=2,d=2,fo=1 | `not_reached (complete) / 1 (rob=True)` |
| `conf_m102_a03` | `stratum_a_seen_topology` | `chain_k3_reversed_cut` | 15/16 (3,483,986) | 13/16 (3,685,399) | **11/16 (4,497,667)** | `+29.10%` | `+738,747 (+23.91%)` | `+22.04%` | 2 / **2** | K=3,d=3,fo=2 | `not_reached (partial_unknown_usage_hegel_arm_only) / not_reached (rob=True)` |
| `conf_m102_a04` | `stratum_a_seen_topology` | `diamond_k4_shared_prefix` | 16/16 (2,613,706) | 15/16 (3,024,884) | **16/16 (3,073,704)** | `+17.60%` | `+227,646 (+10.73%)` | `+1.61%` | 6 / **4** | K=4,d=3,fo=2 | `not_reached (complete) / not_reached (rob=True)` |
| `conf_m102_b01` | `stratum_b1_unseen_static_topology` | `chain_k4_deep_cascade` | 16/16 (3,161,534) | 15/16 (3,258,012) | **16/16 (3,198,362)** | `+1.16%` | `-275,748 (-10.25%)` | `-1.83%` | 6 / **3** | K=2,d=2,fo=1 | `not_reached (complete) / 15 (rob=True)` |
| `conf_m102_b02` | `stratum_b1_unseen_static_topology` | `asymmetric_skip_dag_k4` | 16/16 (3,990,261) | 10/16 (6,146,161) | **16/16 (3,858,550)** | `-3.30%` | `-518,540 (-15.58%)` | `-37.22%` | 3 / **2** | K=4,d=3,fo=2 | `9 (complete) / 5 (rob=True)` |
| `conf_m102_b03` | `stratum_b2_shift_order_and_regime_switch` | `diamond_k4_coupled_first` | 15/16 (2,845,083) | 16/16 (1,904,919) | **16/16 (2,378,898)** | `-16.39%` | `-604,777 (-21.83%)` | `+24.88%` | 6 / **6** | K=2,d=2,fo=1 | `1 (complete) / not_reached (rob=True)` |
| `conf_m102_b04` | `stratum_b2_shift_order_and_regime_switch` | `hybrid_mono_to_split_shift` | 16/16 (2,529,142) | 15/16 (2,600,309) | **15/16 (2,652,833)** | `+4.89%` | `+3,272 (+0.15%)` | `+2.02%` | 8 / **7** | K=2,d=2,fo=1 | `not_reached (complete) / not_reached (rob=True)` |

## 7. Pre-Registered Structural Verification Gates & Scope (`U06 / U11 / V07 / V08`)

| Gate ID | Criterion | Observed & Scope Note | Verdict |
|---|---|---|---|
| `G1_monolithic_economic_non_fragmentation` | On `monolithic_coupled`, `Hegel_SelectiveBoundedDAG_Online` retains `max_K == 1` via 0-LLM investment gate with non-inferior quality vs Monolithic. | conf_m102_a01: max_K=1, passes=15/16 vs Mono 16/16 | **`FAIL`** |
| `G2_descaffolded_multi_stage_and_shared_fanout_discovery` | Under de-scaffolded prompts & `stat_00..stat_17`, discover `K >= 3` on `>= 4` clusters, shared fan-out `exec_count == 1` on `>= 1` cluster, and `>= 1` solver-free compositional reuse pass. | K>=3 clusters=['conf_m102_a03', 'conf_m102_a04', 'conf_m102_b02'] (3), shared_fanout_exec_1=['conf_m102_a03', 'conf_m102_a04', 'conf_m102_b02'] (3), compositional_reuse_passes=5 | **`FAIL`** |
| `G3_strict_semantic_withdrawal_and_runtime_edge_consumption` | 100% traced episodes satisfy `all_exec_count_eq_1 == True` & `all_declared_edges_consumed == True`; 100% issued `CutWithdrawalMergeReceipt` pass v2 4-way semantic FK. | all_traced_exec_1_and_edges_consumed=True, verified_v2_withdrawals=2 | **`PASS`** |
| `G4_step14_cold_hydration_and_plain_dict_parity` | 100% cold-hydration FK verification and 100.0% plain-dict SHA-256 routing parity on frozen Step-14 checkpoints across S15 & S16. | hydrated=8/8, parity=16/16 (100.0%) | **`PASS`** |

## 8. Dev Calibration (`n = 4, H = 16`) Summary

| Arm | Strict Pass | Solver-Free Pass | **All-Role Zero-Call Pass** | Comp. Reuse | Max(Tot) Pre-Probes | Total Calls | Solver Turns | Scope-1 v2 | stream_solve | dag_prop | dag_synth | dag_failed | dag_merge | guard_ind | Container Sec | Max K/d/fo |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Flat_MonolithicArchive_Online` | **60/64 (93.8%)** | 25/64 | **20/64** | 0 | 4 (168) | 477 | 435 | **11,254,822** | 9,724,995 | 0 | 0 | 0 | 0 | 1,529,827 | 638.66s | 1/1/0 |
| `Eager_BoundedDAG_Online` | **61/64 (95.3%)** | 24/64 | **19/64** | 5 | 4 (186 (+36 extra_health_cv)) | 531 | 446 | **12,615,482** | 0 | 934,332 | 7,390,166 | 969,120 | 1,646,342 | 1,675,522 | 844.62s | 4/4/2 |
| `Hegel_SelectiveBoundedDAG_Online` | **59/64 (92.2%)** | 27/64 | **21/64** | 3 | 4 (177 (+26 extra_health_cv)) | 490 | 417 | **11,849,513** | 2,273,021 | 703,721 | 4,918,832 | 952,326 | 1,391,541 | 1,610,072 | 753.23s | 3/3/2 |

## 9. Supported Claims vs Narrowed/Withdrawn Claims (`01_Targeted_Closure_Plan_ZH.md` §4I)

| Topic ID | Evidence-Supported Claim Retained | Narrowed or Withdrawn Claim |
|---|---|---|
| `C1_prescribed_interface_m10_0` | Under a prescribed 2-stage interface (`M10.0`), confirmed `-33.32%` Scope-1 cost reduction vs monolithic (`8/8` clusters cheaper, `p = 0.0078125`), while plain-dict substrate parity is `16/16`. | Does NOT prove arbitrary modularization or graph containers beat plain modular tables (`-9.94%`, `p = 0.21875` vs `Flat_PlainModuleRegistry_Online` was not statistically significant). |
| `C2_descaffolding_and_ast_heuristic_v09` | Prompts remove explicit `panel_a/b/c` splitting recipes (`a03/S3` initial request SHA verified), and `M10.2` discovers genuine multi-node DAGs (`K=3,4`, shared fan-out `exec_count==1`) with `5` solver-free compositional passes. | Withdrawn any claim of zero domain priors or formal AST separability proofs: public `study` dicts retain symmetric auxiliary calibration sub-tables, investment-gate `stat_00..stat_17` groups encode domain structure, and `inspect_monolithic_code_ast_separability` is a bounded syntactic heuristic with known dead-code/alias false positives and false negatives. |
| `C3_pooled_unknown_cut_economics_v03` | Against an equal-info monolithic baseline that copies helper functions in-code, known pooled `M10.2` `Scope-1` cost is `+4.75%` (`+1,117,083 v2`, `p = 0.4531`), decomposed by actual activity into `-634,956 v2` (`-3.08%`) all solving/synthesis/fallback + `1,418,662 v2` proposals + `333,377 v2` guards. | Retired conditional pure-solve vs external-shell-tax bucketing (which excluded failed node synthesis and fallback solves); conversely, does NOT claim no unknown-cut method could ever amortize. |
| `C4_selective_vs_eager_and_protocol_deviations_v01_v02` | Observed `Hegel_Selective` (`120/128`) incurred fewer failed-surgery/fallback paths than `Eager_BoundedDAG` (`114/128`, `7` vs `14` failed-search events, `-4.93%` known `Scope-1`). | Withdrawn clean single-factor Equal-4-Probe causal confirmation claim on the sealed run: `Eager` (`68` eps, `>=11` novel) and `Selective` (`54` eps, `>=2` novel) ran an uncounted extra pre-LLM health CV probe (`V01`), external `codex-router` `rc=2` interrupted `4` episodes (`V02`), and `H = 12` is NOT pre-fault. |
| `C5_stratum_b_sublayers_v10_v11` | On held-out Stratum B (`n=4`), `Hegel_Selective` tied `Mono` `63/64` vs `63/64` (unrounded bootstrap 95% CI `[-4.6875, +4.6875]pp`, exact `0` unknown attempts, `-437,377 v2` / `-3.49%`, `p = 0.625`). | Paired-`t(df=3)` 95% CI is `[-8.1202, +8.1202]pp`, `B1` (`n=2`) `[0, 0]` is a degenerate zero-variance sample interval rather than population equivalence, and `B` splits into `B1` (`n=2` static topologies) + `B2` (`n=2` shift order/regime switch). |
| `C6_runtime_access_hydration_and_guards_v05_v06_v07_v08_v12` | `1,526/1,526` external probe receipts and `2/2` real `M10.2` withdrawal tickets (`runtime_interface_healthy`) pass FK checks; `_TrackedPayloadDict` enforces runtime edge-access tracking; `M10.2.1` code closes `V01/V02/V04/V05/V06/V07` wiring gaps. | Runtime key-read + novel-numeric checks verify edge execution/access rather than causal edge necessity (`V08`); original `M10.2` `G4` verified graph/receipt loading + routing parity while full online policy state (`consecutive_failed_dag_searches`, archive) was completed in `M10.2.1` (`V07`); `U02` `86` calls are historical post-overlap waste (`10` step-end skip matches = `249,347 v2`, `0` counterfactual savings claimed, `V06`); `T05/T06` leave `alpha_m100_c03/S1` and dependency-restored `alpha_m100_c03/S4` passing the public schema. Dependency-restored `beta_m100_c04/S5` is rejected by the empirical KKT uncertainty gate (`V12`). |
