# Hegel Machine M11–M12 Pre-Registration Amendment v1.1 (Append-Only, Pre-Result for M11.3B)

- **Recorded UTC**: `2026-11-29T23:33:04.481374+00:00`
- **Amends Manifest v1**: `f26c7175fb4cbdb5ed78717e3417ac23fb298b4b` (preserved untouched)
- **Locked Code Commit**: `3489e85fae606b0e24ebe2768db854a252812e7e` (`scripts/run_m11_3b_frozen_confirmation.py` SHA-256 `5c5fc8caff7387c752b5b92653caa4936688e97f65b7f40c5db5fa847bb21c24` verified unchanged)
- **M11.3B Blinding Attestation**: **PRE-RESULT** — committed and pushed while `M11.3B` is still executing and BEFORE any `M11.3B` confirmation score, `arm_summaries`, or `primary_comparison` has been computed or viewed (`primary_comparison=null`, `arm_summaries={}`).

## 1. M11.3B Stratum & Primary-Comparison Reconciliation
- `manifest_v1` (`generate_m11_round3_errata_and_prereg_manifest.py:690-695`) listed stale `F1–F4` text labels while the locked `scripts/run_m11_3b_frozen_confirmation.py:310-319` (SHA-256 unchanged since `3489e85fae60`) implements the exact dual-model converged `4x8` design (`GPT-6 Pro §6.2` + `GPT-6.2 §5.2`):
  - `sparse_transfer`: `8`
  - `shared_premise_revision`: `8`
  - `retroactive_resolution`: `8`
  - `negative_control`: `8`
- **Primary Comparison Inclusion**: All `32` primary worlds (`24` positive + `8` negative controls) enter the overall paired endpoint `Delta_11_3 = mean(L_Wormhole - L_FullHegel)` (`run_m11_3b_frozen_confirmation.py:1002-1015`), with the `24` positive worlds, each `8`-world stratum, and companion donor-deletion/corruption controls reported separately without dropping negative controls.

## 2. M11.3B Operational Wait-Timeout Disclosure
- During same-episode `--resume` of episodes paused solely by `TimeoutExpired (120.0s)` on `gpt-6.2-sol high`, subprocess wait timeout was extended externally to `300.0s` without modifying any file in the repository (`0` changes to prompts, schemas, seeds, models, budgets, or evaluators). Every prior `120s` timeout attempt remains preserved in `m11_3b_call_receipts.jsonl` and counted as `+ u`.

## 3. Non-Retroactive Scope (`M12.2` & `M11.4B`)
- `M12.2 (N=24)` and `M11.4B (N=32)` had already completed under untouched `manifest_v1` and are NOT retroactively amended.
- Post-run raw-JSONL inspection of `M11.4B` v1 transparently logs a Protocol v1 baseline wording defect on `Live_Ordinary_Shared_IR_Selector` (line 784: `best_channel_permutation_rmse > tolerance` treated `null` as unmet, causing refusal on all `24` positive worlds); `M11.4B` v1 artifacts are preserved verbatim and this deviation is disclosed upfront alongside the unconfounded `ZeroToken_Shared_Selector` (`28/32`) vs `Live_FullHegel` (`32/32`) and `Frozen_T0` (`24W/0L`) comparisons.
