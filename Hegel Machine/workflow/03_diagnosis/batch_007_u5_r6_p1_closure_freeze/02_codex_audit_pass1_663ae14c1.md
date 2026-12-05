# Round 7 Tier-1 verification audit

**Freeze verification failed on two P1 defects.** Both engines misreport truncation on reachable paths, and the sweep driver can report an audited exact pin without checking all nine module hashes or noticing a dirty driver. The saved Batch 007 hashes and all 256 run-level safety records reconcile. No repository files were changed, and no confirmation performance sweep was run.

## Findings

- **C7-P1-01 — Both engines lose or misstate truncation telemetry.** With a one-evaluation cap, a real common bank returned one fitted candidate and **16** unvisited skeletons. Both engines correctly abstained without overrunning the cap, but reported **0** unvisited because they returned before reading the bank metadata (`u5_tree_engine.py:1764–1765`, `u5_adaptive_flat.py:2070–2071`). With two solves and three evaluations, both reported **16** instead of **15** by counting an already-fitted candidate as an unvisited skeleton. With all 17 skeletons attempted and only per-solve optimizer caps hit, both reported truncation even though the proposer reported `truncated_by_budget=False` (`u5_tree_engine.py:1880–1918`, `u5_adaptive_flat.py:493–509,2184–2222`). The reproducer exited **0**.
- **C7-P1-02 — The driver can falsely label a run as audited at the exact pin.** `_verify_code_pin` iterates only the hash keys supplied by the receipt and checks Git dirtiness only under `src/hegel_machine/u5`. Read-only controls showed that an empty module-hash map was accepted and that a simulated edit to the sweep driver was ignored. Each control returned `tier1_audited_exact_pin` when given the current HEAD (`scripts/run_u5_dev_sweep.py:73–104`). These defects do not invalidate the saved Batch 007 receipt, which independently matched all nine hashes.
- **C7-P2-01 — The checked-in negative control skips the comparison.** Both engines select the identical relation prior by wire MDL, so revocation is not evaluated. The fixture also has one outlier in 16 public rows, not the reported 12% (`tests/test_u5_engines_g0.py:2852–2865,2900–2907`, `01_r6_p1_closure_report.md:63`). The independent control below exercised the comparison.
- **C7-P2-02 — The Gaussian trim calculation in the report is incorrect.** The central-80% Gaussian RMS factor is **0.661608**, not **0.614** (`01_r6_p1_closure_report.md:61`). The implemented threshold passed both independent controls.
- **C7-P2-03 — The report omits a third failed G2 lower bound.** The prior-specific Event 4 sibling contrast has a 95% lower bound of **−0.098604** and is required by the frozen evaluator (`01_r6_p1_closure_report.md:108`, `u5dev_summary.json:157`, `u5_gate_evaluator.py:430–438`). This does not change the accepted development-gate disposition.
- **C7-P2-04 — The closure report names two tests that do not exist.** Both stated cases are covered by one combined regression (`01_r6_p1_closure_report.md:51`, `tests/test_u5_engines_g0.py:2826–2841`).

## Verification checklist

1. **Pin, diff, and isolation — verified, exit 0.** HEAD is `663ae14c1f5f19a5c097070e116705d43d48a1fc` on `paper2/hegel-u5-tree-duality`. `src/`, `scripts/`, and `tests/` are clean. The Paper-1 base diff touches **0** sealed files. The Round 6 diff contains exactly the five allowlisted files, with **0** edits to the six frozen modules and no reductions to the comparator grammar catalogs. No confirmation sweep payload or driver was found in `workflow/`. The required G0 and foundation integrity checks do instantiate confirmation worlds for seed, digest, or package-ID checks without running confirmation engine scoring.
2. **Safety closure — verified, exit 0.** Across **256/256** unique runs, engine contract errors, protected-B violations, incorrect closures, affected runs, and scope errors were all **0**, matching the summary. The old ledger reconciles to **116** incorrect closures across **58** runs and **1** protected-B violation at P4 lineage 6 `U5_Tree_NoPrior`. Fresh non-prior propagation no longer certifies closure. The abundant-sibling guard compares aligned public residuals, and poor nontrial links remain candidates (`u5_tree_engine.py:1579–1617,2178–2182`). G0 preserved assessed prior-receipt closure and the protected execution digest.
3. **Robust revocation — verified, exit 0.** Both engines use aligned training predictions, the same metered trimmed statistic, and `max(0.65 * tol, winner_rob_err + 0.35 * tol)`. Independent controls with two outliers in 16 public rows exercised the comparison in both engines. Identical predictors scored **0.0** without revocation, falsified predictors scored **3.5** and revoked, and each auxiliary prediction added **1** to the ledger. P2 and P4 each had **15/16** revocations and **0/48** destructions. P3 had `delta_cum = 0.0000` and **G3 PASS**.
4. **Anytime behavior — partial verification, P1 above.** The proposer reports cap termination correctly. Both engines deployed an authorized fit with no additional solves, and Step 4b preserved the scored pool in the scoped-truncation control. The saved ledger has **490** flagged batches (**482** updated, **8** incumbent keeps, **0** abstentions). None of the **3,072** event ledgers exceeded the solve, refit, candidate-evaluation, or verification cap.
5. **Saved provenance — verified, hash check exit 0.** The stale `802ee8fe…` reference is gone from the driver. Batch 007 records the exact HEAD, `git_u5_dirty=false`, `driver_requested_suite="dev"`, `audit_status="pending_exact_pin_tier1_audit"`, and `audited_code_commit=null`. All **9/9** module SHA-256 values match disk, the receipt, the summary, and the report. The driver-level verification defect is separate.

   | Artifact | Observed SHA-256 |
   |---|---|
   | G0 receipt | `5e63f5f0f347e46f3834f7f1484d4d231720c35b6d6906dcc6914a04ba19fded` |
   | Full results | `ae92ce4aae0e4051ad863ed1c3e6cc9047fc705e77614c4768210ab4ae1ddf13` |
   | Manifest | `53c99b4773fad7db5452e02c9c9ff544e81b5d9cd5a9e3c69d316ac7410446a3` |

6. **Independent execution — all test bodies and G0 checks passed with read-only adaptations.** Pytest exited **1** on default capture because no writable temp directory was available. With capture and cache disabled, **190** passed and four `tmp_path` setups errored, exit **1**. Those same four passed with a path-only fixture, exit **0**, accounting for **194/194** test bodies. The requested G0 CLI exited **1** on the `/tmp` write and did not create the replay file. Replaying the same checks and serializer into memory exited **0**, with **13/13** booleans and all nine module hashes and the manifest matching the saved receipt. The original receipt remained unchanged.

```text
VERDICT: FAIL
P0_COUNT: 0
P1_COUNT: 2
P2_COUNT: 4
```