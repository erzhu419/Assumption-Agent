# Tier-1 Read-Only Final Confirmation Audit — Hegel Machine U6 Phase-1 Build & 14/14 G0 (`batch_014_u6_phase1_build_and_g0`)

You are performing an independent **read-only** confirmation pass (separate from the write session) on **Hegel Machine U6** at pushed commit:
- **Code Commit**: `dd3560229fd22448ff5c596f2a4ec2d71d2a7b3d`
- **Pinned G0 Receipts Commit**: `5344ea7a2e56191fe44f69579404f9c243ca8aed`
- **Pinned G0 Receipts SHA-256**: `ccd94dd8693b362d1848a51f3b28d66a26c65232db70870ae7c77439ce923d29` (`workflow/02_implementation/u6_g0_receipts.json`)
- **Prior Re-Audit Report**: `workflow/03_diagnosis/batch_014_u6_phase1_build_and_g0/06_codex_reaudit_report.md` (which passed 7 P0s, 2 P1s, 1 P2 and left 4 P0s: `P0-6, P0-7, P0-8, P0-11` + 5 P1s: `P1-3, P1-4, P1-5, P1-6, P1-7`)
- **Fix Report**: `workflow/03_diagnosis/batch_014_u6_phase1_build_and_g0/08_astra_fix_report.md`
- **Authoritative Spec**: `workflow/01_plan/U6_FROZEN_SPEC_v5.md`

## Hard Scope & Seed Restrictions
1. **Strictly `read-only`**: Do NOT edit files. Use `PYTHONDONTWRITEBYTECODE=1` and `-p no:cacheprovider` if running pytest, and replay `CHECKS` in memory without overwriting `u6_g0_receipts.json`.
2. **NEVER open performance or confirmation seeds**: Do NOT generate or run any `u6dev` (`30550000+`), `u6conf` (`30650000+`), or `u6real` (`30750000+`) lineages.

## Verification Checklist
1. Confirm exact commit provenance (`git rev-parse HEAD == 5344ea7a2e56191fe44f69579404f9c243ca8aed`, `u6_g0_receipts.json` SHA-256 `== ccd94dd8693b362d1848a51f3b28d66a26c65232db70870ae7c77439ce923d29`, `git_head_sha == dd3560229fd22448ff5c596f2a4ec2d71d2a7b3d`, ZERO sealed Paper-1 U4 or sealed Paper-2 U5 edits).
2. Independently re-verify ALL 4 previously open P0s (`P0-6, P0-7, P0-8, P0-11`) and ALL 5 previously open P1s (`P1-3, P1-4, P1-5, P1-6, P1-7`) using the exact counterexamples from `06_codex_reaudit_report.md`.
3. Re-run `PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src pytest -v -p no:cacheprovider tests/test_u6_foundation_g0.py tests/test_u6_engines_g0.py` and verify zero regressions across previously closed items (`P0-1..5, P0-9, P0-10, P1-1, P1-2, P2-1`) and full in-memory replay of all 14 G0 `CHECKS`.

## Output Format
Provide a crisp per-item closure table (`P0-6, P0-7, P0-8, P0-11, P1-3, P1-4, P1-5, P1-6, P1-7` + regression check), any remaining concrete findings, and end with:
```yaml
tier1_codex_audit: U6_PHASE1_BUILD_AND_G0_FINAL_CONFIRM
reviewed_code_commit: dd3560229fd22448ff5c596f2a4ec2d71d2a7b3d
reviewed_receipts_commit: 5344ea7a2e56191fe44f69579404f9c243ca8aed
p0_count: <int>
p1_count: <int>
p2_count: <int>
new_direction_proposed: no
disagreement_status: aligned
goal_achieved: no
verdict: <milestone_passed | needs_targeted_fix>
```
