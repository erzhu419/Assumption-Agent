# Round 6 Initial `u5dev` Diagnostic Baseline (`802ee8fef`, 256 Runs)

## 1. Execution & Integrity Summary
- **Audited Code Pin**: `802ee8feff9aefae2219233ceefbd35f97c9d1a2` (`manifest_sha256 = 53c99b4773fad7db5452e02c9c9ff544e81b5d9cd5a9e3c69d316ac7410446a3`)
- **Runtime**: Python `3.10.12`, NumPy `2.2.6`, SciPy `1.15.3`, 12 parallel workers, `189.1s` total
- **Scope**: `16 lineages × 4 regimes × 4 primary arms = 256` runs (`u5conf` 32-lineage confirmation strictly untouched)
- **Safety / Contract Integrity (ALL PERFECT `0`)**:
  - `engine_contract_errors = 0 / 256`
  - `sibling_b_noninterference_violations = 0 / 256`
  - `valid_prior_destroyed = 0 / 96` (`0.0%`)
  - `incorrect_closure_count = 0 / 256` (`0.0%`)
- **Initial Gate Verdict**: `FAIL` (`G0: PASS`, `G1..G4: FAIL`)

## 2. Regime-by-Arm Summary (`u5dev_summary.json`)

| Regime | `U5_Tree_WithPrior` | `AdaptiveFlat_WithPrior` | `U5_Tree_NoPrior` | `Δ_prior (Tree)` | `Δ_arch (Tree−Flat)` | Key Diagnostic |
|---|---:|---:|---:|---:|---:|---|
| `P1_ValidAbstractPrior` | `0.6667` | `0.6237` | `0.7992` | `-0.1325` | `+0.0430` | `9–12/16` abstentions on E05/E08/E09/E10 from solve cap crowding |
| `P2_OutdatedPartialPrior` | **`0.8110`** | `0.7758` | `0.7992` | `+0.0118` | `+0.0352` | Tree beats both! Only `4/16` Event-4 propagations; `4/16` (`25%`) false-rel revoked |
| `P3_AdversarialGarbagePrior` | `0.7340` | `0.7340` | `0.7992` | `-0.0652` | `0.0000` | Garbage templates re-fit across all 12 events (`1.17×` solves, `1.25×` evals) |
| `P4_PairedContamination` | **`0.7574`** | `0.7575` | `0.7390` | `+0.0184` | `-0.0001` | Outlier-sensitive L2 thresholds block E04 prior auth (`0` props) & E08 revocations (`0/16`) |

## 3. Six Mechanistic Root Causes Proven in Traces & Source
1. **L-BFGS-B `nfev=250` Discard Bug (`u5_coding_and_eb.py:1593-1607`, `u5_shared_proposer.py:789`)**: Default `L-BFGS-B` (`ftol=2.2e-9, eps=1e-8`) hits `nfev=250` polishing 8th-decimal digits of 6-param models (even though params quantize to `1e-3`) and discards converged `RMSE = 0.0176–0.0226` `concept_sublate_qhinge` fits on `12/16` Event-4 lineages (cascading into `E04` sibling propagation, `E05` local exception recovery, and `E06` scarce-shot) AND discards failed `tpl_sat_rational_core` fits on `12/16` `E08_N1_abundant` lineages (blocking `rel_03` revocation!).
2. **Unpruned Modifier Cross-Product & Budget Crowding (`u5_shared_proposer.py:1258-1306, 1744-1750`)**: Composing `<=3`-param prior templates across all `5–7` active concepts creates `55–65 > 48` skeletons on `E05/E08/E09/E10` in `P1`/`P3`; hitting `solve_count == 48` sets `budget_exhausted=True` and discards ALL 48 fitted candidates, causing `9–12/16` `abstain` (`utility=0.0`) on `P1` and `5–8/16` on `P3`!
3. **Lack of Online Empirical Template Discrediting (`P3` Compute `1.17× / 1.25×`)**: Garbage templates with `0` verified domains and `>= 2` falsified/retired domains (`E01`, `E03`) are refit on every subsequent event (`E04–E12`).
4. **Outlier-Sensitive L2 Gates Under `P4` 12% Gross Contamination**: `authorize_prior_candidate` (`rmse <= 1.35 * tol`), false-relation revocation (`winner["rmse"] <= 1.25 * tol`), and `_retire_falsified_priors` use raw L2 RMSE instead of Huber/trimmed residual scale consistent with our frozen `huber_bin_cdf` likelihood.
5. **Limiting-Case Ancestor MDL Penalty (`E11_A_lim_ancestor`)**: Re-declaring superseded `c_shared_00` in `shared_defs` costs `+75` model bits on a 4-row domain, causing MDL to pick upgraded `c_shared_02` (`rmse=0.10–0.23`) over `c_shared_00` (`rmse=0.025–0.036`). Zeroing `k_g = 0.0` via `shared_param_overrides` on `c_shared_02` achieves the exact limiting reduction for only 1 override (`~16` bits).
6. **Unidentified `loc_s` Scale on 4-Shot `E02` (`0.125/6` Active Queries Used)**: Because `n_target = 4` cannot authorize 3-DOF `wormhole_3dof` (`k_free=3`, needs `n >= 5`), `loc_s` stays frozen at `1.0` instead of spending 1 budgeted active query (2 rows, `n=6`) symmetrically on both arms when `k_free=3` needs scale identification.

## 4. Plan (Zero Changes to Frozen Manifest, Worlds, Evaluator, Runner, or Paper-1 U4)
Apply Fixes 1–6 symmetrically across `u5_coding_and_eb.py`, `u5_prior_quarantine.py`, `u5_shared_proposer.py`, `u5_adaptive_flat.py`, and `u5_tree_engine.py`, verify `100%` 4-suite pytest + `13/13` G0 (`manifest_sha256` unchanged!), and re-run the 256-run `u5dev` diagnostic sweep (`u5conf` strictly untouched).
