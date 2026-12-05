**`revise_sweep_script`**. The source pin, CLI interlocks, and contrast wiring check out. The harness does not verify the approved confirmation pin, and checkpoint resume can silently reuse incompatible records or fail after an interrupted write. This was a read-only audit. No U6 mode was executed.

**Verified**

- The requested `git diff 9810b5150..5f92fde05 -- src/` was empty and exited `0`. The U6 engine and gate evaluator are unchanged from the `GO_U6DEV` pin.
- Both confirmation modes require `--confirm-locked-authorized` and a non-whitespace `--go-u6conf-token`. Both reject `--no-formal-p-in` before selecting seeds or creating output.
- All 18 Track-A contrasts match the spec and evaluator. The eight primary contrasts use the correct arm order, including the P1 cold-start subset and P2 E05 A2 probe. The scarce-shot and P3 non-inferiority contrasts, all four `Gamma` interactions, and all four `Hier` comparisons also match, with `Hier_P4` reported separately. Track B supplies the three Holm contrasts, P3 non-inferiority, and all three descriptive matched-revision contrasts, using TB05 A2 for the sibling comparisons.
- P2/P4 revocation and destruction counts use the Tree-WithPrior ledgers. Both tracks use the shared opportunity-indexed `cell_cert_metrics` evaluator. P3 compares summed solves and candidate evaluations against Tree-NoPrior, subject to the zero-baseline issue below.
- BLAS thread variables are set to `1` before NumPy and SciPy import. The sole `subprocess.run` has `timeout=15`.

**Findings**

1. **P1 — The confirmation token is not bound to the approved freeze.** Any non-whitespace token passes the check at `run_u6_sweep.py:422`. The engine and manifest hashes are recorded after execution, not verified before it. The CLI interlock works as requested, but the harness does not enforce the exact dual-approved freeze required by §D.4.
2. **P1 — Resume can silently accept incompatible or conflicting records.** At `run_u6_sweep.py:460`, the key is only `(regime, lineage_idx, arm)`. A duplicate silently overwrites the earlier record. A matching key with the wrong seed, source version, or formal-audit setting still suppresses execution. That means a confirmation summary can reuse unaudited data even though the CLI rejects `--no-formal-p-in`.
3. **P1 — An interrupted append can make the checkpoint unusable.** The harness appends JSONL directly at `run_u6_sweep.py:484` and reloads every nonblank line with unguarded `json.loads` at line 459. A torn final line aborts resume instead of preserving and continuing from the completed records.
4. **P2 — A zero P3 baseline is reported as a valid ratio.** The denominator clamp at `run_u6_sweep.py:255` turns `0/0` into `0.0`, which satisfies the evaluator’s `<= 1.15` check. The formulas match for positive baselines, but an invalid zero baseline does not fail closed.

```text
P0_COUNT=0
P1_COUNT=3
P2_COUNT=1
VERDICT=revise_sweep_script
```