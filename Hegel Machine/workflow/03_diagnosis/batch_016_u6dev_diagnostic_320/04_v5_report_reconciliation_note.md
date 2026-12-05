# V5 `u6dev` Diagnostic Report — Versioned Reconciliation & Provenance Note (`batch_016`)

> **Immutable Record Policy**: This note accompanies—and does **not** overwrite—the archived original diagnostic report [`01_u6dev_diagnostic_report.md`](./01_u6dev_diagnostic_report.md) (commit `3a2c9a659ddfdc7cbe450ff8aea26abd55a442f4`) and ChatGPT `6 Pro` Max's Strategic Fork review [`03_web_diagnosis.md`](./03_web_diagnosis.md) (`sha256 = 5dd71c78e34de4ff6cd8579b5a18d4ce5e34b0b77d18b0731a467aefe155052e`).
> Both confirmation suites (`u6conf` `30650000+` and `u6real` `30750000+`) remain **100% locked and unopened** (`APPROVED_GO_U6CONF_FREEZE_TOKEN = None`).

## 1. Authoritative V5 `u6dev` Artifacts (Unchanged Frozen Pin `9810b5150`)

- `u6dev_out/dev_summary.json`: `sha256 = 80c17c2fa72a94ef91d586d664f3707a9e8e90dffc0bfc1bb6f61f9aca36b6a3`
- `u6dev_out/dev_runs_checkpoint.jsonl` (320 raw runs): `sha256 = 4acb165a427dd0a331b74da4d51050e02f4a2ffa1aebc5077aa5944bfafe1a50`
- Frozen gate outcome: `G0=PASS`, `CERT_SAFE_ALL_CELLS=PASS`, `G1=FAIL`, `G2=FAIL`, `G3=FAIL`, `G4=FAIL`, `H_claim=False`, overall verdict **`FAIL`**.

## 2. Five Concrete Reconciliations (Verified Directly from Raw `dev_runs_checkpoint.jsonl` & `dev_summary.json`)

1. **Certified Receipt Audit Count (`1,917` vs `1,932`)**:
   - The prose figure `1,932` in `01_u6dev_diagnostic_report.md` was a manual arithmetic typo.
   - Direct summation over both `dev_summary.json` (`cell_cert_metrics[*].certified_receipts_audited_formal_p_in`) and all 320 rows of `dev_runs_checkpoint.jsonl` (`formal_p_in_audit.certified_receipts_audited`) gives **`1,917`** exactly:
     - `P1`: `554` audited (`560` distinct receipts issued), `0` MC-flagged violations
     - `P2`: `549` audited (`560` distinct receipts issued), `0` MC-flagged violations
     - `P3`: `543` audited (`560` distinct receipts issued), `0` MC-flagged violations
     - `P4`: `271` audited (`560` distinct receipts issued), `0` MC-flagged violations
     - **Total**: **`1,917`** MC-audited certified receipts (`2,240` distinct receipts issued; `323` non-certified/trial receipts), **`0 / 1,917`** flagged below `0.50` by the 4,096-draw Monte Carlo `p_in` audit (distinct from an exact analytical integration proof).
   - Operational clean-RMSE erroneous certifications across all 20 cells total **`8`** (`0` in `P1/P2/P3 U6_Tree_WithPrior`; `1` each in `P1/P2/P3 U6_Tree_NoPrior` at `0.0058`; `1` each in all 5 `P4` arms at `0.0109–0.0112`). All 16 primary cells satisfy `CERT_SAFE_ALL_CELLS = True`, and all 4 matched cells satisfy the same limits descriptively.

2. **Conditional Two-Probe Headroom vs. Global Utility Headroom**:
   - Under V5's noiseless evaluation probe utility $U \in [0, 1]$, the unrestricted headroom above observed `P1 Flat_WP` (`0.967214`) is `1 - 0.967214 = +0.032786`, not `+0.0016`.
   - The **`+0.001855`** (to `1.0`) / **`+0.001569`** (to `0.992`) figure is specifically the **conditional headroom allocated to the two intended `A2` sibling-revision probes** (`w_{E05,A2} = 1/42`, `w_{E14,A2} = 1/84`), holding all other 12 events fixed. Thus V5's aggregate score allocates insufficient weight and residual headroom for improvements confined to the two intended sibling-revision probes to clear the `+0.020` architectural floor.

3. **Late-Event Revision Load (`E14` Five-Target Pool)**:
   - At the focal `E05`/`E06` updates, only 2 scarce-only historical domains exist (`<= 4` cap), creating no retrieval pressure.
   - At `E14`, 5 scarce-only domains (`C1, A2, C2, A3, A_lim`) compete for 4 slots in `MatchedRevision`. The accurate diagnosis is therefore **weak retrieval pressure at the focal `E05`/`E06` update and limited late pressure at `E14`**, rather than exhaustive reconsideration at every event.

4. **Multiplicity & Prior-Interaction Attribution**:
   - `P1_delta_prior_cold_start = +0.1881` (`95% CI [+0.0413, +0.3350]`) passes its raw IUT component, but its Family-1 Holm-adjusted p-value is **`0.07746`** (not independently Holm-significant). The 3 independently Holm-significant contrasts in Family 1 are `P1_delta_prior_overall` (`p_holm = 8.2e-5`), `P2_delta_prior_overall` (`p_holm = 0.00280`), and `P4_delta_prior_overall` (`p_holm = 0.00436`).
   - Within V5 `u6dev`, `Flat` gains at least as much from informative priors as `Tree` (`P1`: `+0.0839` vs `+0.0797`; `P2`: `+0.0526` vs `+0.0470`; `P4`: `+0.0580` vs `+0.0570`); all four $\Gamma$ point estimates are negative and non-significant. Tree–prior superadditivity is **not** established.

5. **Exploratory Patched Engine Dry Run (`batch_017`, Uncommitted Local Prototype Logged for Full Provenance)**:
   - While awaiting `6 Pro` Max's consultation, an exploratory local patch (`E1–E4 + U6-R7-P2-01`) was evaluated on the same V5 `u6dev` 320-run split (`batch_017_u6dev_6pro_consult_and_engine_fix/u6dev_engine_fix_out/dev_summary.json`, `sha256 = 75647c57e25f6d96f9d5dc01b8758004e77a51bc07480ad841a1ed98314e53bb`):
     - `G3` flipped from `FAIL` to `PASS` (`P3_delta_cum_vs_tree_noprior = +0.00147`, `95% CI [-0.00549, +0.00844]`, `solves_r = 1.1105 <= 1.15`, `evals_r = 1.0886 <= 1.15`, `p3_tree_wp_cert_error = 0.0000`).
     - `P2_delta_arch_E05_sibling` rose from `0.0000` to `+0.0424` (`95% CI [-0.0068, +0.0916]`, `p_holm = 0.3435`).
     - `P1_delta_arch_overall` remained **`+0.00123`** (`95% CI [-0.00040, +0.00285]`, `HARD_FAIL` vs `+0.020` floor), matching the conditional two-probe ceiling analysis.
     - Critically confirming `6 Pro` Max's code-level finding on `E1`, `Hier_P1 = Hier_P2 = Hier_P2_E05 = Hier_P4 = 0.000000` exactly: removing `package.is_empty` without an explicit distinct public topology selector collapsed `U6TreeEngine` onto the exact same selector as `MatchedRevision`.
   - Per `6 Pro` Max's ruling, `E2` and `E3` are development-informed algorithm amendments (not "unchanged frozen V5"), `E1` requires an explicit public topology-selection policy if hierarchy is to differ from matched retrieval, and this exploratory run will be disclosed verbatim in the V5-to-V6 amendment ledger if Path B is selected.
