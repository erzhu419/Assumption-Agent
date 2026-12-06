**Verdict `fix_report_or_bug_first`.** The 736-run ledger reproduces the registered `FAIL`. The report needs four substantive corrections before web review. Focused replays of the three mechanisms followed the frozen implementation.

| Scope | `P0_COUNT` | `P1_COUNT` | `P2_COUNT` |
|---|---:|---:|---:|
| `01_dev_diagnostic_report.md` | 0 | 4 | 3 |
| 736-run ledger and execution | 0 | 0 | 0 |

These counts exclude the previously deferred `P1-3`, `P1-5`, `P2-1/5/6`, and the dev preflight guard. No files were modified.

### Provenance and record integrity

- `HEAD` is `1dc5d32f6b31804f8cbabb8f51c24bca9c3837f6`. Its sole parent is `CODE_PIN` `a54d70de96205326f0cb170a4f0e7e8bb403e568`. The tracked worktree is clean. The authorized-baseline diff and intervening history show **0/0/0 edits** to sealed U4/U5/V5 paths.
- Both `APPROVED_GO_U6CONF_V6_FREEZE_TOKEN` and `APPROVED_GO_U6CONF_V6_FREEZE_MANIFEST` are `None`. The receipt, source tree, manifest, sweep script and spec hashes match. The live G0 verifier returned `True / ok` for the pinned receipt.
- `dev_summary.json` SHA-256 `9529c5fd62f2f52fcdb6dff40e46dc0f3b4ef110bc187e2f8339e902a746c846`
- `dev_runs_checkpoint.jsonl` SHA-256 `f7eb082ccab6f616557159f18505cfacc283557fa8fdbbb223ebaf7ae31479b8`
- Strict line-by-line parsing found **736 unique expected keys**, **672 primary + 64 diagnostic**, and **0** malformed, duplicate, missing or unexpected records. All **22,304** event rows passed the checked caps and accounting. There were **0** recorded contract errors and **0** recorded B1 violations. Every archived B1 shared-matrix prediction delta is exactly `0.0`. The B1 AST, parameters and certification flags are represented by the runner’s violation counter. The artifact hashes match the local report and launch log.

### Raw-ledger number audit

| Gate | Recomputed result |
|---|---|
| `G0_OK` | **PASS**. 16/16 pinned checks and 0 contract errors. |
| `G2_REVOCATION_OK` | **PASS**. In each of `DH_P2` and `DH_P4`, 32/32 false relations revoked, 0/80 valid priors destroyed, 0 B1 violations. |
| `G3_ROBUST_OK` | **PASS**. Solves `5365/5158 = 1.040131834`, candidate evals `16335/15821 = 1.032488465`, paired utility `−0.003146487` with CI `[−0.007680314, +0.001387339]`, and `2/165` operational errors. |
| `FULL_STREAM_NONREG_OK` | **PASS**, 9/9. Six matched contrasts are exactly zero. The three ordinary-Flat lower bounds are `−0.000453805`, `−0.000859658`, and `−0.001304438`, all above `−0.005`. |
| `CERT_SAFE_ALL_CELLS` | **FAIL**. Across 42 cells, 0/4,086 certified receipts were flagged by the 4,096-draw formal audit. Operational errors were 28/6,426 (`0.43573%`). Max cell rate was `2/71`, max affected runs per cell was 1, and the sole trigger was `DH_P4__U6_Tree_WithPrior` coverage `71/176 = 0.403409091 < 0.45`. |

All six Family 1 estimates, SEs, CIs, Holm values and statuses match at reported precision. Their means in report order are `+0.054569`, `+0.125698`, `+0.015513`, `+0.031571`, `+0.025207`, `+0.025207`. All four Family 2, four `Gamma_hier`, four boundary, and eight GraphDisabled contrasts are zero in **every paired difference**, with `SE=0` and `p=1`. All **126** §3.1 values and **49** §3.2 compute entries match, including the reported auxiliary-cost percentages.

### Four P1 report corrections

1. **Frozen gate cutoffs.** §2.1 prints `1.25` and `−0.015` for G3. V6 enforces both ratios `≤1.15`, utility LCB **`>−0.010`**, and `DH_P3` Tree-WP operational error `≤3%`. Certification permits at most **1 affected run per dev cell** and enforces **`≤3%`** operational error for Tree-WP. All five gate outcomes and the registered verdict reproduce under the frozen cutoffs. [V6 gate rules](</home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/workflow/01_plan/U6_FROZEN_SPEC_v6.md:231>)

2. **E25 recall and model identity.** In `DH_P1` WithPrior, MatchedRevision screened all 12 targets in all 16 lineages and retrieved **47/48** siblings in its top four. Tree’s Phase-I blanket contained **46/48**, its Phase-I top four contained **43/48**, and its first four admitted targets **including Phase II** contained **44/48**. Both arms ultimately checked all 12 targets per lineage. Replay matched the frozen ancestor-union and fallback rules. After E25, Tree and MatchedRevision matched wire bytes on **43/48** WithPrior sibling deployments and **46/48** NoPrior deployments, despite identical scored utilities. GraphDisabled matched MatchedRevision on **48/48** for each prior setting. These results establish development parity on the scored endpoint. Stage A’s separate **16-target cap** and Stage B’s execution budget invalidate the proposed universal `|U_open| ≤ 32` dominance rule. [Frozen selector](</home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/workflow/01_plan/U6_FROZEN_SPEC_v6.md:98>)

3. **Fresh fitting and `L07 P08`.** In both `DH_P1` and `DH_P2`, Flat-WP scored **`0.936135792` at E03B** and **`0.934773098` on the registered E25/terminal `U_rev`**. Of 48 E03B sibling winners, 47 were fresh and one was an active refit. Only one event used all 36 solves. P1 Gaussian noise was `σ=0.024`, and the frozen catalog has 23 types. In `L02`, revision rescued two siblings whose fresh searches skipped the correct type 20, raising `U_rev` from `0.678006547` to `0.978013690`. `L15` was the sole regression, `−0.004393075`. In `L07 P08`, the ridge initializer had a nonzero gradient and the continuous fit improved. The decoded objective then worsened from `0.116020982684` to `0.116086882048`, correctly triggering `OPT_FAILED` under inherited **B.4**. This occurred in all six primary arms at E23 and in the four revision-capable arms at E25. Ordinary Flat made zero E25 retro fits. [Frozen optimizer rule](</home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/workflow/01_plan/U6_FROZEN_SPEC_v5.md:171>)

4. **P4 certification mechanism.** P4 uses Gaussian base noise plus **12% signed uniform shocks** of magnitude `0.48–0.96`. Certification uses **exact Clopper–Pearson plus trimmed RMS**. All six arms issued 112 assessment receipts each. The three WithPrior arms covered **71/176** each and the three NoPrior arms **70/176** each. Tree-WP replay matched every authorization flag. Of 68 rejected receipts, **45** failed Clopper–Pearson alone and **23** failed both screens. Shocks were visible in **66/68** rejected holdouts. P4 had **0/261** MC-flagged receipts across the six arms, including **0/44** for Tree-WP. The coverage miss is genuine certificate withholding under the frozen procedure. [Certification implementation](</home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u6-budgeted-aufhebung/Hegel Machine/src/hegel_machine/u6/u6_coding_and_eb.py:1066>)

### Three P2 report findings

- All **28** primary operational errors and all **6** diagnostic errors cluster on `L15 N1` at E10 and E14. P4 Tree-WP and MatchedRevision-WP both had `2/71`, with clean RMSEs `0.149660435` and `0.143536492`.
- The report omits the registered E13 ancestor diagnostic retained in the summary. Tree’s mean E13 utility was lower than ordinary Flat’s in **12/14** comparisons, with all 14 CIs crossing zero. All **14** Tree–MatchedRevision means were zero.
- The runner and summary agree on **137.41 s**. The launch-log footer separately says **130 seconds**.