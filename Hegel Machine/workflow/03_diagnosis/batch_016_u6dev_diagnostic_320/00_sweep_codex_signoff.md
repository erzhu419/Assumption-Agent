**`revise_sweep_script`**. At `2cdf8dd6`, all four areas improved, but three P1 gaps remain. I inspected the committed code and checked isolated branches in memory. No sweep mode ran and no files were changed.

1. **P1 — The pre-run token still does not bind to `GO_U6CONF`.** The harness now checks an exact engine and manifest tuple before execution, but it derives that tuple from the local G0 receipt and current files. The committed receipt names the `GO_U6DEV` pin, and the harness never compares the tuple with a separately approved `GO_U6CONF` pin. `run_u6_sweep.py:447`
2. **P1 — Resume validation improved, but duplicate-free and audit-valid resume are not guaranteed.** The loader rejects existing duplicates, wrong seeds, mismatched metadata, and disabled audits. It still accepts a record claiming just one Monte Carlo draw instead of 4,096. There is also no lock between loading and appending, so two launches sharing an output directory can both schedule and append the same record. `run_u6_sweep.py:508`, `run_u6_sweep.py:543`
3. **P1 — Torn-tail recovery misses a lost newline.** A malformed final JSON fragment is now removed while preserving earlier records. But a complete final JSON record without its newline is accepted unchanged. I verified that the next append joins the two records, producing a line that reload rejects with `Extra data`. `run_u6_sweep.py:493`, `run_u6_sweep.py:549`
4. **P2 — Zero-baseline gating is fixed, but the failure summary is not valid JSON.** Either zero P3 baseline now triggers `INVALID_METRIC` and fails G3. The same nonfinite ratio is written to the summary as `Infinity`, which strict JSON readers reject. `run_u6_sweep.py:242`, `run_u6_sweep.py:612`

```text
P0_COUNT=0
P1_COUNT=3
P2_COUNT=1
VERDICT=revise_sweep_script
```