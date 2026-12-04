# Round 3 Independent `read-only` Confirmation Pass (`CAD_RSI`, `batch_003_astra_surgical_p0_closure`)

You are performing a **clean, independent `read-only` confirmation audit** (separate from the `workspace-write` repair session) verifying that the committed Round 3 `HEAD` under `CAD_RSI/` cleanly closes ALL 11 P0s (`P0-1`..`P0-11`) and 3 P1s (`P1-1`..`P1-3`) from `batch_002/02_codex_audit.md` without introducing regressions, leaks, or off-roadmap changes.

Inspect:
- `CAD_RSI/workflow/03_diagnosis/batch_002_p0_fairness_and_math_remediation/02_codex_audit.md`
- `CAD_RSI/workflow/03_diagnosis/batch_003_astra_surgical_p0_closure/02_astra_fix_report.md`
- `git diff 899e272ed..HEAD -- CAD_RSI/`
- `CAD_RSI/outputs/smoke_kill_gate/kill_gate_report.md`
- Run `python3 -m pytest tests/ -v` in read-only / non-mutating check mode (`-o cache_dir=/tmp/pytest_cad_ro`).

Do **NOT** invent new off-roadmap thresholds or move the goalposts. Verify strictly whether every item in `batch_002/02_codex_audit.md` (`P0-1`..`P0-11`, `P1-1`..`P1-3`) is genuinely closed and whether any real P0/P1 regression exists.

## Required Output Format
- **Overall Verdict**: `PASS` / `NEEDS_FIX` / `BLOCK`
- **P0 Count & Findings**: `0` (or list exact `file:line`)
- **P1 Count & Findings**: `0` (or list exact `file:line`)
- **P2 Notes**
- **Per-Issue Closure Table** (`P0-1`..`P0-11`, `P1-1`..`P1-3` -> `RESOLVED` / `OPEN`).
