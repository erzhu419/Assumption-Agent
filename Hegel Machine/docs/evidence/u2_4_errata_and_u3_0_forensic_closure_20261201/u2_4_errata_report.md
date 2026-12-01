# Stage U2.4 Errata & U3.0 Two-Trajectory Forensic Closure (read-only, zero-token)

- **Anchor commit**: `6f172aedd`; schema `u2_4_errata_and_u3_0_forensic_closure_v1`; live LLM calls: `0`.
- **Sealed inputs** (8 dirs) verified against their own `SHA256SUMS.txt` before AND after; file listings unchanged: `True`.
- **Episodes**: `784` = `16` dev smoke + `6 x 32 x 4` confirmation. All six confirmation cells share one `world_observation_digest`: `True`.
- **Status**: the original N=32 results remain authoritative and untouched. Everything below is an append-only disclosure / post-hoc sensitivity, not a re-confirmation.

## E1. Smoke-world overlap and N=28 sensitivity

Dev smoke4 worlds `u24live_00, u24live_08, u24live_20, u24live_24` (runner `select_worlds('smoke4')`) all re-entered every confirmation cell; dev distinct observation digests present per cell: `gpt61_terra_high` 17/17, `gpt62_astra_high` 17/17, `gpt62_sol_high` 17/17, `gpt62_sol_medium` 17/17, `gpt6_astra_high` 17/17, `gpt6_luna_high` 17/17.

### `novel_ood_pass_rate` (D minus comparator; exact Wilcoxon two-sided p; Holm families disclosed)

| Cell | Cmp | N32 delta | N32 p | N32 Holm within(3) | N32 Holm cross(18) | N28 delta | N28 p | N28 Holm within(3) | N28 Holm cross(18) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpt61_terra_high` | D_vs_B | +0.1458 | 0.015625 | 0.046875 | 0.234375 | +0.1548 | 0.031250 | 0.062500 | 0.468750 |
| `gpt61_terra_high` | D_vs_C | +0.1510 | 0.039062 | 0.078125 | 0.420406 | +0.1845 | 0.015625 | 0.046875 | 0.281250 |
| `gpt61_terra_high` | D_vs_A | +0.1354 | 0.188660 | 0.188660 | 1.000000 | +0.1548 | 0.139069 | 0.139069 | 1.000000 |
| `gpt62_astra_high` | D_vs_B | +0.0625 | 0.031250 | 0.093750 | 0.420406 | +0.0595 | 0.062500 | 0.187500 | 0.812500 |
| `gpt62_astra_high` | D_vs_C | +0.0521 | 0.109375 | 0.109375 | 0.875000 | +0.0476 | 0.187500 | 0.292969 | 1.000000 |
| `gpt62_astra_high` | D_vs_A | +0.1146 | 0.032715 | 0.093750 | 0.420406 | +0.0833 | 0.146484 | 0.292969 | 1.000000 |
| `gpt62_sol_high` | D_vs_B | +0.1042 | 0.007812 | 0.023438 | 0.140616 | +0.1071 | 0.015625 | 0.046875 | 0.281250 |
| `gpt62_sol_high` | D_vs_C | +0.0417 | 0.185547 | 0.185547 | 1.000000 | +0.0476 | 0.171875 | 0.171875 | 1.000000 |
| `gpt62_sol_high` | D_vs_A | +0.1250 | 0.009644 | 0.023438 | 0.154304 | +0.1190 | 0.027344 | 0.054688 | 0.437504 |
| `gpt62_sol_medium` | D_vs_B | +0.0938 | 0.007812 | 0.023438 | 0.140616 | +0.0714 | 0.031250 | 0.093750 | 0.468750 |
| `gpt62_sol_medium` | D_vs_C | +0.0625 | 0.031250 | 0.060059 | 0.420406 | +0.0595 | 0.062500 | 0.125000 | 0.812500 |
| `gpt62_sol_medium` | D_vs_A | +0.1250 | 0.030029 | 0.060059 | 0.420406 | +0.1190 | 0.069336 | 0.125000 | 0.812500 |
| `gpt6_astra_high` | D_vs_B | +0.0417 | 0.125000 | 0.250000 | 0.875000 | +0.0357 | 0.250000 | 0.500000 | 1.000000 |
| `gpt6_astra_high` | D_vs_C | +0.0729 | 0.031250 | 0.093750 | 0.420406 | +0.0714 | 0.062500 | 0.187500 | 0.812500 |
| `gpt6_astra_high` | D_vs_A | -0.0208 | 0.495968 | 0.495968 | 1.000000 | -0.0238 | 0.537933 | 0.537933 | 1.000000 |
| `gpt6_luna_high` | D_vs_B | +0.0104 | 0.906250 | 1.000000 | 1.000000 | +0.0000 | 1.000000 | 1.000000 | 1.000000 |
| `gpt6_luna_high` | D_vs_C | +0.0208 | 0.500000 | 1.000000 | 1.000000 | +0.0119 | 1.000000 | 1.000000 | 1.000000 |
| `gpt6_luna_high` | D_vs_A | +0.0104 | 0.984375 | 1.000000 | 1.000000 | +0.0357 | 0.531250 | 1.000000 | 1.000000 |

#### E2. Holm family disclosure (`novel_ood_pass_rate`) — cells with D vs B adjusted p < 0.05

| Family | N32 | N28 |
| --- | :---: | :---: |
| within_cell_3 | 3 | 1 |
| cross_cell_primary_D_vs_B_6 | 2 | 0 |
| cross_cell_all_18_D_vs_B_only | 0 | 0 |
| cross_cell_all_18_any | 0 | 0 |

### `normalized_probe_loss` (D minus comparator; exact Wilcoxon two-sided p; Holm families disclosed)

| Cell | Cmp | N32 delta | N32 p | N32 Holm within(3) | N32 Holm cross(18) | N28 delta | N28 p | N28 Holm within(3) | N28 Holm cross(18) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpt61_terra_high` | D_vs_B | -1.4789 | 0.000763 | 0.002289 | 0.013734 | -1.5702 | 0.002319 | 0.006958 | 0.041742 |
| `gpt61_terra_high` | D_vs_C | -0.9314 | 0.111058 | 0.222116 | 1.000000 | -1.0858 | 0.089767 | 0.179535 | 1.000000 |
| `gpt61_terra_high` | D_vs_A | -0.6260 | 0.689320 | 0.689320 | 1.000000 | -0.7080 | 0.622068 | 0.622068 | 1.000000 |
| `gpt62_astra_high` | D_vs_B | -0.7068 | 0.026855 | 0.080566 | 0.456535 | -0.6878 | 0.064453 | 0.193359 | 1.000000 |
| `gpt62_astra_high` | D_vs_C | -0.5104 | 0.233398 | 0.271056 | 1.000000 | -0.4633 | 0.375000 | 0.750000 | 1.000000 |
| `gpt62_astra_high` | D_vs_A | -0.7776 | 0.135528 | 0.271056 | 1.000000 | -0.5092 | 0.392584 | 0.750000 | 1.000000 |
| `gpt62_sol_high` | D_vs_B | -0.7093 | 0.120544 | 0.361633 | 1.000000 | -0.6933 | 0.176270 | 0.528809 | 1.000000 |
| `gpt62_sol_high` | D_vs_C | -0.1384 | 0.963226 | 0.963226 | 1.000000 | -0.1614 | 0.903198 | 0.903198 | 1.000000 |
| `gpt62_sol_high` | D_vs_A | -0.8871 | 0.128027 | 0.361633 | 1.000000 | -0.8636 | 0.190687 | 0.528809 | 1.000000 |
| `gpt62_sol_medium` | D_vs_B | -1.0065 | 0.038635 | 0.115906 | 0.579525 | -0.8930 | 0.094238 | 0.282715 | 1.000000 |
| `gpt62_sol_medium` | D_vs_C | -0.4324 | 0.357544 | 0.357544 | 1.000000 | -0.3755 | 0.469727 | 0.469727 | 1.000000 |
| `gpt62_sol_medium` | D_vs_A | -1.0546 | 0.075480 | 0.150959 | 1.000000 | -1.0543 | 0.146517 | 0.293034 | 1.000000 |
| `gpt6_astra_high` | D_vs_B | -0.4154 | 0.125000 | 0.202193 | 1.000000 | -0.3566 | 0.250000 | 0.250000 | 1.000000 |
| `gpt6_astra_high` | D_vs_C | -0.5442 | 0.031250 | 0.093750 | 0.500000 | -0.5038 | 0.062500 | 0.187500 | 1.000000 |
| `gpt6_astra_high` | D_vs_A | +0.8837 | 0.101096 | 0.202193 | 1.000000 | +1.0169 | 0.103214 | 0.206429 | 1.000000 |
| `gpt6_luna_high` | D_vs_B | -0.4977 | 0.463745 | 1.000000 | 1.000000 | -0.3450 | 0.951538 | 1.000000 | 1.000000 |
| `gpt6_luna_high` | D_vs_C | -0.1795 | 1.000000 | 1.000000 | 1.000000 | +0.0411 | 0.501587 | 1.000000 | 1.000000 |
| `gpt6_luna_high` | D_vs_A | -0.1492 | 1.000000 | 1.000000 | 1.000000 | -0.2248 | 0.817581 | 1.000000 | 1.000000 |

#### E2. Holm family disclosure (`normalized_probe_loss`) — cells with D vs B adjusted p < 0.05

| Family | N32 | N28 |
| --- | :---: | :---: |
| within_cell_3 | 1 | 1 |
| cross_cell_primary_D_vs_B_6 | 1 | 1 |
| cross_cell_all_18_D_vs_B_only | 1 | 1 |
| cross_cell_all_18_any | 1 | 1 |

Primary D vs B cross-cell (6) Holm p, OOD: `gpt61_terra_high` N32 0.062500 / N28 0.156250; `gpt62_astra_high` N32 0.093750 / N28 0.187500; `gpt62_sol_high` N32 0.046872 / N28 0.093750; `gpt62_sol_medium` N32 0.046872 / N28 0.156250; `gpt6_astra_high` N32 0.250000 / N28 0.500000; `gpt6_luna_high` N32 0.906250 / N28 1.000000.

- N=32 recomputation reproduces every sealed `paired_inference` block: `True`.
- N=28 D vs B OOD cross-check vs the GPT-6 Pro table: `gpt61_terra_high` match, `gpt62_astra_high` match, `gpt62_sol_high` match, `gpt62_sol_medium` match, `gpt6_astra_high` match, `gpt6_luna_high` match.
- The sealed runner's Holm family was **within cell (D-B, D-C, D-A)** only. Cells share worlds and related models, so six same-sign cells are not six independent confirmations.

## E3. Runtime commit / recovery map

- Policy: Per-episode runtime commit = a recorded field if one exists; otherwise exactly 'unknown_pre_binding'. The final seal SHA is NEVER back-filled as the execution identity.
- Episodes with a recorded commit field: `0` / `784` (all others are `"unknown_pre_binding"`).

| Commit | Committer date | Subject |
| --- | --- | --- |
| `e95014d19` | 2026-11-30T23:49:24+08:00 | fix(os-isolation): disable Codex plugins and remote_plugin in ephemeral bwrap profiles to stop 38MB/call downloads |
| `87eaabed1` | 2026-12-01T00:47:13+08:00 | perf(u2.4): unlock true 32-CLI concurrent work-stealing pool without physical-core 16-worker cap |
| `3606d97d1` | 2026-12-01T00:39:12+08:00 | fix(u2.4-resume): fix _recover_call missing call_uuid on crash recovery and raise timeout to 600s for astra |
| `585bf7ef8` | 2026-12-01T01:59:53+08:00 | fix(u2.4): sanitize inverted/degenerate parameter bounds before least_squares in concept refutation cascade |
| `6f172aedd` | 2026-12-01T08:29:06+08:00 | Merge branch 'exp/u24-live-matrix-frozen' into exp/hegel-unified-dialectical-system |

| Cell | Execution window (UTC) | Seal commit | `e95014d19` | `87eaabed1` | `3606d97d1` | `585bf7ef8` | `6f172aedd` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `dev_smoke4_gpt62_sol_high` | 2026-11-30T15:13:38.453574+00:00 → 2026-11-30T15:47:10.738008+00:00 | `66a23e1fd` | after | after | after | after | after |
| `gpt61_terra_high` | 2026-11-30T17:07:03.552955+00:00 → 2026-11-30T17:15:47.736016+00:00 | `3d28cb835` | before | before | before | after | after |
| `gpt62_astra_high` | 2026-11-30T16:20:58.990376+00:00 → 2026-11-30T17:06:52.877326+00:00 | `b3d608feb` | before | during | during | after | after |
| `gpt62_sol_high` | 2026-11-30T15:19:13.656729+00:00 → 2026-11-30T16:52:54.314354+00:00 | `a24e6a2a3` | during | during | during | after | after |
| `gpt62_sol_medium` | 2026-11-30T17:27:06.007923+00:00 → 2026-11-30T17:39:19.303900+00:00 | `95ca37d58` | before | before | before | after | after |
| `gpt6_astra_high` | 2026-11-30T17:39:29.404867+00:00 → 2026-11-30T18:02:09.514804+00:00 | `e95e91f21` | before | before | before | during | after |
| `gpt6_luna_high` | 2026-11-30T17:15:58.792687+00:00 → 2026-11-30T17:26:55.506481+00:00 | `88fc86b5d` | before | before | before | after | after |

- Commit timestamps are committer dates, not the moment a Python process imported the source; a commit 'during_window' only shows the code MAY have changed for later-started or resumed workers.
- 585bf7ef8 modifies cascade parameter-bound sanitation (optimizer behaviour, not only scheduling); no evidence asserts it contaminated any specific result, and no evidence proves it did not.
- Recorded raw_event_path roots show execution in the `u24-live-matrix-frozen` worktree, whose HEAD at each episode start was not bound into the protocol.

## E4. `known + Nu` cost disclosure (Scope-1 v2 known units + unknown-usage attempts)

| Cell | A | B | C | D | Cell total | D-A known | D vs A condition |
| --- | --- | --- | --- | --- | --- | ---: | --- |
| `dev_smoke4_gpt62_sol_high` | `307331.8 + 3u` | `329183.0 + 1u` | `317013.0 + 1u` | `322460.0 + 2u` | `1275987.8 + 7u` | +15128.2 | D more expensive than A on known cost (+15128.2); D could only be cheaper if A's 3 unknown attempts exceed D's 2 by more than that amount |
| `gpt61_terra_high` | `1252581.8` | `1296464.6` | `1264051.4` | `1259421.8` | `5072519.6` | +6840.0 | D more expensive than A on known cost (+6840.0) and A has no unknown attempts |
| `gpt62_astra_high` | `1600484.0 + 6u` | `1478663.6 + 7u` | `1519384.0 + 8u` | `1464411.4 + 8u` | `6062943.0 + 29u` | -136072.6 | D guaranteed cheaper than A only if every unknown attempt costs < 17009.1 units (worst case: D's 8 unknown attempts at the bound B, A's 6 at 0) |
| `gpt62_sol_high` | `2154185.2 + 16u` | `2173014.0 + 17u` | `2214093.0 + 12u` | `2187121.0 + 21u` | `8728413.2 + 66u` | +32935.8 | D more expensive than A on known cost (+32935.8); D could only be cheaper if A's 16 unknown attempts exceed D's 21 by more than that amount |
| `gpt62_sol_medium` | `1883895.4` | `1795899.0` | `1815291.0` | `1826303.0` | `7321388.4` | -57592.4 | D cheaper than A regardless of unknown-attempt cost (D has no unknown attempts) |
| `gpt6_astra_high` | `1478542.8` | `1519427.4` | `1506054.8` | `1525959.6` | `6029984.6` | +47416.8 | D more expensive than A on known cost (+47416.8) and A has no unknown attempts |
| `gpt6_luna_high` | `1792447.4` | `1669540.6` | `1729620.6` | `1683758.6` | `6875367.2` | -108688.8 | D cheaper than A regardless of unknown-attempt cost (D has no unknown attempts) |

Unknown-attempt totals vs expected: `dev_smoke4_gpt62_sol_high` expected +7u / actual +7u (match), `gpt62_sol_high` expected +66u / actual +66u (match), `gpt62_astra_high` expected +29u / actual +29u (match); confirmation matrix total = +95u.

- Unknown-usage attempts are NOT zero-cost; they are an upper-bound disclosure term (+Nu). No single per-attempt value is imputed.
- No unknown-usage proposal was observed to enter scientific state (successful calls carry known usage and isolated receipts): this is a cost-attribution / disclosure issue, not demonstrated state contamination.

## E5. Uniform-uncached cost sensitivity `P + 4O`

- uniform_uncached_P_plus_4O = prompt_tokens + 4*completion_tokens, i.e. cached prompt tokens re-priced at the uncached rate (P = all prompt tokens). The literal variant uncached_prompt_tokens + 4*completion_tokens (which DROPS cached tokens) is reported for transparency only.

| Cell | cached share A / D | D vs A known v2 | D vs A uniform-uncached P+4O | (literal uncached+4O) | 02a ref (v2 / P+4O) |
| --- | --- | ---: | ---: | ---: | --- |
| `dev_smoke4_gpt62_sol_high` | 0.342 / 0.411 | +4.92% | +9.86% | +4.25% | - |
| `gpt61_terra_high` | 0.569 / 0.637 | +0.55% | +7.52% | -0.83% | +0.55% / +7.52% |
| `gpt62_astra_high` | 0.370 / 0.552 | -8.50% | +8.60% | -11.14% | -8.50% / +8.60% |
| `gpt62_sol_high` | 0.444 / 0.578 | +1.53% | +9.94% | +0.27% | +1.53% / +9.94% |
| `gpt62_sol_medium` | 0.344 / 0.496 | -3.06% | +8.82% | -4.78% | -3.06% / +8.82% |
| `gpt6_astra_high` | 0.499 / 0.596 | +3.21% | +10.60% | +1.92% | +3.21% / +10.60% |
| `gpt6_luna_high` | 0.401 / 0.522 | -6.06% | +4.72% | -7.71% | -6.06% / +4.72% |

- This does not deny real cache discounts; it shows cached-cost advantages cannot be read as the structural mechanism reducing model computation.
- Jobs were created world-major in fixed A/B/C/D order; cache differences may partly reflect ordering/time blocks (not asserted). U3 balances arm order, accounts and time blocks.

## E6. Calibrated scoring terminology

U2.4 scoring is described as: **fixed complexity surrogate + fixed-scale Gaussian residual score with unresolved abstention penalty**.

- `canonical_graph_mdl_bits` is a reproducible fixed-weight complexity surrogate (per-node / per-call weights, ~1/4 log2 n integer charge); no code table, decoder, or Kraft condition is provided, so no strict MDL optimality or compression theorem follows from the function name.
- The data term is a Gaussian residual score at a FIXED public noise scale (public_noise_scale_ratio = 0.2); dropping the normalising constant is rank-preserving only while the evidence set and scale are fixed across candidates.
- For historical evidence that is still unresolved and that a candidate does not explain, a finite abstention penalty replaces the residual, so the objective is not one unconditional likelihood over all evidence.
- The internal mode string `unified_nll_mdl` is kept unchanged for replay identity; only its description is corrected (Neon ruling VETO #2: no Kraft coder, no rewrite of U2.4 internal scoring).

## E7. D vs C attribution

D vs C toggles the WHOLE retrospective package, not relifting alone. `retrospective_relifting_enabled` also gates linear concept admission (`allow_linear=bool(self.retrospective_relifting_enabled)`) and other retrospective branches, so D-C must be described as the incremental effect of the retrospective feature package.

- `m11_dialectical_engine.py:918` @ `6f172aedd`: `and bool(getattr(engine, "retrospective_relifting_enabled", False))`
- `m11_dialectical_engine.py:993` @ `6f172aedd`: `if getattr(engine, "retrospective_relifting_enabled", False) and blanket is not None:`
- `m11_dialectical_engine.py:4466` @ `6f172aedd`: `src_nd, allow_linear=bool(self.retrospective_relifting_enabled)`
- `m11_dialectical_engine.py:7752` @ `6f172aedd`: `elif self.concept_evolution_enabled and self.retrospective_relifting_enabled and not obs.is_interventional:`
- `m11_dialectical_engine.py:7780` @ `6f172aedd`: `if self.concept_evolution_enabled and self.retrospective_relifting_enabled:`
- `m11_dialectical_engine.py:8008` @ `6f172aedd`: `if self.retrospective_relifting_enabled and not obs.is_interventional:`
- `m11_dialectical_engine.py:8113` @ `6f172aedd`: `if self.epistemic_scoring_mode == UNIFIED_NLL_MDL_MODE or self.concept_evolution_enabled or self.retrospective_relifting_enabled:`

## E8. `donor_corrupted` / `host_minted_concepts` breakdown (v1 metrics, with caveats)

| Cell | Arm | donor-domain eps | donor_corrupted v1 | also in A (same world) | false_merge | host_minted v1 | proposer_named v1 | c_NN also LLM-proposed |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dev_smoke4_gpt62_sol_high` | A | 1 | 0 | - | 0 | 0 | 0 | 0 |
| `dev_smoke4_gpt62_sol_high` | B | 1 | 0 | 0 | 0 | 5 | 0 | 0 |
| `dev_smoke4_gpt62_sol_high` | C | 1 | 0 | 0 | 0 | 4 | 1 | 0 |
| `dev_smoke4_gpt62_sol_high` | D | 1 | 0 | 0 | 0 | 5 | 1 | 0 |
| `gpt61_terra_high` | A | 8 | 0 | - | 0 | 0 | 0 | 0 |
| `gpt61_terra_high` | B | 8 | 0 | 0 | 0 | 29 | 1 | 3 |
| `gpt61_terra_high` | C | 8 | 1 | 0 | 0 | 30 | 1 | 0 |
| `gpt61_terra_high` | D | 8 | 0 | 0 | 0 | 37 | 0 | 1 |
| `gpt62_astra_high` | A | 8 | 0 | - | 0 | 0 | 0 | 0 |
| `gpt62_astra_high` | B | 8 | 0 | 0 | 0 | 29 | 11 | 4 |
| `gpt62_astra_high` | C | 8 | 0 | 0 | 0 | 29 | 10 | 4 |
| `gpt62_astra_high` | D | 8 | 0 | 0 | 0 | 32 | 12 | 4 |
| `gpt62_sol_high` | A | 8 | 0 | - | 0 | 0 | 0 | 0 |
| `gpt62_sol_high` | B | 8 | 0 | 0 | 0 | 35 | 3 | 5 |
| `gpt62_sol_high` | C | 8 | 0 | 0 | 0 | 34 | 6 | 4 |
| `gpt62_sol_high` | D | 8 | 0 | 0 | 0 | 35 | 8 | 1 |
| `gpt62_sol_medium` | A | 8 | 0 | - | 0 | 0 | 0 | 0 |
| `gpt62_sol_medium` | B | 8 | 0 | 0 | 0 | 35 | 2 | 2 |
| `gpt62_sol_medium` | C | 8 | 0 | 0 | 0 | 35 | 4 | 2 |
| `gpt62_sol_medium` | D | 8 | 0 | 0 | 0 | 41 | 3 | 2 |
| `gpt6_astra_high` | A | 8 | 0 | - | 0 | 0 | 0 | 0 |
| `gpt6_astra_high` | B | 8 | 0 | 0 | 0 | 29 | 1 | 1 |
| `gpt6_astra_high` | C | 8 | 1 | 0 | 0 | 29 | 0 | 3 |
| `gpt6_astra_high` | D | 8 | 0 | 0 | 0 | 33 | 1 | 2 |
| `gpt6_luna_high` | A | 8 | 1 | - | 0 | 0 | 0 | 0 |
| `gpt6_luna_high` | B | 8 | 2 | 1 | 0 | 22 | 0 | 0 |
| `gpt6_luna_high` | C | 8 | 2 | 1 | 0 | 24 | 0 | 0 |
| `gpt6_luna_high` | D | 8 | 2 | 1 | 0 | 27 | 0 | 0 |

- v1 `donor_corrupted` = ANY held-out donor-domain probe fails at its scoring snapshot; it counts donors that were never learned (pre-existing failure) as well as revision-induced degradation. It is NOT a before/after damage measure (02a P2-01).
- `donor_corrupted_also_in_arm_A_same_world` is a heuristic: arm A has no concept evolution, so a shared failure suggests (does not prove) a pre-existing difficulty rather than concept-transfer damage.
- v1 `host_minted_concepts` counts final active concepts whose ID matches `c_NN` (name-prefix heuristic, 02a P2-02). LLMs also propose `c_NN` IDs (e.g. sol-high u24live_16 C proposed `c_01`); `c_NN_ids_also_proposed_by_LLM_same_episode` counts such ambiguous collisions. True provenance requires candidate-source receipts (U3 G5 core).

## U3.0 Two-trajectory zero-token replay (see `u3_0_two_trajectory_recovery.json`)

- Status: `completed`; current tree G1 detected: `True`.
- **anchor_pre_G1 / T1_u24live_16_C_step6_same_id_c01_upgrade**: episode OOD replayed `0.0` vs sealed `0.0`; pre-focus trajectory matches sealed: `True`; full action trajectory matches sealed: `True`; episode metrics match sealed: `True`
  - step 6 (chosen `Generalize`): #0 Generalize@dom_0: compiled_and_fit=False, gate=False, won=False (fit:joint_or_symbolic_fit_failed); #1 Generalize@dom_0: compiled_and_fit=False, gate=False, won=False (fit:joint_or_symbolic_fit_failed); #2 Generalize@dom_0: compiled_and_fit=True, gate=True, won=True; #3 InventOperator@dom_0[c_01]: compiled_and_fit=False, gate=False, won=False (compile:concept_parameter_value_violates_declared_bounds)
- **anchor_pre_G1 / T2_u24live_08_B_step2_3_c01_call_and_historical_dom2**: episode OOD replayed `0.0` vs sealed `0.0`; pre-focus trajectory matches sealed: `True`; full action trajectory matches sealed: `True`; episode metrics match sealed: `True`
  - step 2 (chosen `NoChange`): #0 Specialize@dom_2: compiled_and_fit=False, gate=False, won=False (compile:concept_registry_or_unknown_concept); #1 Specialize@dom_2: compiled_and_fit=False, gate=False, won=False (compile:concept_registry_or_unknown_concept)
  - step 3 (chosen `Specialize`): #0 InventOperator@dom_2[c_modulated]: compiled_and_fit=False, gate=False, won=False (compile:historical_domain_rejected); #1 Specialize@dom_3: compiled_and_fit=False, gate=False, won=False (compile:concept_registry_or_unknown_concept)
- **current_post_G1 / T1_u24live_16_C_step6_same_id_c01_upgrade**: episode OOD replayed `0.666667` vs sealed `0.0`; pre-focus trajectory matches sealed: `False`; full action trajectory matches sealed: `False`; episode metrics match sealed: `False`
  - step 6 (chosen `Generalize`): #0 Generalize@dom_0: compiled_and_fit=True, gate=True, won=False; #1 Generalize@dom_0: compiled_and_fit=False, gate=False, won=False (fit:joint_or_symbolic_fit_failed); #2 Generalize@dom_0: compiled_and_fit=True, gate=True, won=False; #3 InventOperator@dom_0[c_01]: compiled_and_fit=True, gate=True, won=True
- **current_post_G1 / T2_u24live_08_B_step2_3_c01_call_and_historical_dom2**: episode OOD replayed `0.666667` vs sealed `0.0`; pre-focus trajectory matches sealed: `True`; full action trajectory matches sealed: `False`; episode metrics match sealed: `False`
  - step 2 (chosen `Specialize`): #0 Specialize@dom_2: compiled_and_fit=True, gate=True, won=True; #1 Specialize@dom_2: compiled_and_fit=True, gate=True, won=False
  - step 3 (chosen `Specialize`): #0 InventOperator@dom_2[c_modulated]: compiled_and_fit=True, gate=False, won=False; #1 Specialize@dom_3: compiled_and_fit=False, gate=False, won=False (compile:concept_registry_or_unknown_concept)

- Replayed proposals are the verbatim sealed GPT patches rebased onto the replayed theory hash. Once the replayed trajectory diverges from the sealed one, later proposals were conditioned on a different (sealed) state; post-divergence episode metrics are NOT an estimate of live behaviour.
- `error_class_heuristic` is a regex over exception messages; the raw message is always reported.
- Non-ok sealed calls (e.g. 'interrupted', no patches) are dropped so the same recorded proposal that the live run consumed is replayed.

