## Round 7 Tier-1 verification — Pass 2

**PASS at `a10cff195830a464a765a4b0b71aeb2a0f438d2d`.** The Pass-1 findings and the four Round 6 blockers are closed on the audited pin. One nonblocking issue remains in the report’s confirmation-isolation wording.

- **Pin and scope.** `paper2/hegel-u5-tree-duality` was at the exact commit, with `src/`, `scripts/`, and `tests/` clean. The Paper-1 diff touched zero sealed files. The Round 6 diff contained exactly the five allowlisted files. All six frozen modules and the comparator catalogs were unchanged.
- **Truncation and fallback.** Both engines independently returned `(exhausted, truncated, unvisited)` of `(true, true, 16)` at the one-evaluation cap, `(true, true, 15)` at the two-solve/three-evaluation cap, and `(true, false, 0)` after attempting all 17 skeletons under per-solve caps. The authorized-fit, abstention, and scoped-carving controls passed. The raw ledger had **490** flagged batches, with **482 updates, 8 incumbent keeps, and 0 abstentions**, and **0 cap overruns across 3,072 event ledgers**.
- **Provenance.** Empty and 8-of-9 hash maps raised `RuntimeError`. Simulating either driver as dirty set `git_driver_dirty=True` and withheld `tier1_audited_exact_pin` even when the audited SHA equaled HEAD. The G0 receipt, full results, sweep driver, and manifest matched all four specified SHA-256 values exactly. All **9/9** module hashes agreed across disk, receipt, summary, and report.
- **Revocation, safety, and report.** Both engines deployed the non-prior winner and recorded **3 auxiliary evaluations** per control. Two of 16 public rows were outliers, both among the 12 training rows. The identical relation scored `0.0` and was retained. The false relation scored `3.5` and was revoked. All **256** dev runs reconciled to zero contract errors, protected-B violations, incorrect closures or affected runs, and scope errors. The named tests and reported metrics checked out, including the Gaussian RMS factor `0.661608` and G2 lower bounds `−0.003197`, `−0.002731`, and `−0.098604`.
- **Read-only execution.** **197/197** test bodies passed with capture and cache disabled. Four pre-spawn tests used a path-only fixture because no writable temp directory was available. The in-memory G0 replay passed **13/13** checks and matched all module and manifest hashes. No repository files were changed, and the saved receipt’s hash was unchanged.

**P2 — Isolation wording.** No confirmation performance sweep or engine scoring was run or found in the audited evidence. But `01_r6_p1_closure_report.md:22` says “100% UNOPENED AND UNEXECUTED.” The required G0 and foundation checks instantiate confirmation worlds for seed, digest, public-stream, and package-ID checks. The evidence supports **no confirmation scoring**, not literal non-instantiation.

```text
VERDICT: PASS
P0_COUNT: 0
P1_COUNT: 0
P2_COUNT: 1
```