# Tier-1 Read-Only Re-Audit — Hegel Machine U6 Phase-1 Build & 14/14 G0 (`batch_014_u6_phase1_build_and_g0`)

You are performing an independent **read-only** re-verification audit of the surgical fixes applied to **Hegel Machine U6** after the initial Tier-1 Codex audit (`02_codex_audit_report.md`, 11 P0 / 7 P1 / 1 P2):
- **Fixed Code Commit**: `92c259cad38344801170f5d1bc697ae02fc2eca3`
- **Pinned G0 Receipts Commit**: `75ca002a1e06aabd0ad6b8cc78327a6847fcc5a5`
- **Pinned G0 Receipts SHA-256**: `b849a6d430b1d9c079501a3d1ea5e6ec735e21d850eccd9e209c9ad7abd88b19` (`workflow/02_implementation/u6_g0_receipts.json`)
- **Triage & Fix Summary**: `workflow/03_diagnosis/batch_014_u6_phase1_build_and_g0/04_triage_decision.md`
- **Authoritative Spec**: `workflow/01_plan/U6_FROZEN_SPEC_v5.md`

## Hard Scope & Seed Restrictions
1. **Strictly `read-only`**: Do NOT edit files. You MAY run `git status`, `git diff`, `pytest` (with `PYTHONDONTWRITEBYTECODE=1` and `-p no:cacheprovider`), in-memory replay of `scripts/run_u6_g0_receipts.py` `CHECKS`, and targeted pure-Python/Fraction numerical verification against declared public `30450000+` fixtures.
2. **NEVER open performance or confirmation seeds**: Do NOT generate or run any `u6dev` (`30550000+`), `u6conf` (`30650000+`), or `u6real` (`30750000+`) lineages.

## Verification Checklist
1. **Re-test EVERY ONE of the 11 P0 counterexamples from `02_codex_audit_report.md`** on `92c259cad`:
   - **P0-1**: Exact directed `_dn_sqrt`/`_up_sqrt`, `downward_sqrt_to_float(Decimal("3." + "9"*39))`, and `relke_factor_div(DIV(Decimal("0.088")))`.
   - **P0-2**: Zero ambient 28-digit Decimal ops in `u6_interval_cert.py` (`copy_negate`/`copy_abs`/exact integer shift), 40-digit negation/sq, and `tanh_div(DIV.from_float_exact(-0.074))`.
   - **P0-3**: Frozen concept transfer $S_4$ permutation equivariance on Type-9 `(1, 2, 0.5)` with swapped columns `2 <-> 3`.
   - **P0-4**: Identity-swap families `8, 19, 22` emit BOTH `swap_bit=0` and `swap_bit=1` on byte-identical pair columns (`|O| >= 2`, `certified_closure=False`).
   - **P0-5**: Per-legal-primitive `screen_evals_used` (`131` on the `27x4` tied fixture).
   - **P0-6**: Sentinel `float` subclass in hash-selected `FRESH_ASSESS` rows untouched prior to consumption; `attempt_m >= 1` assigned before `evaluate_relation_revocation`; duplicate `attempt_certification` on same 9 spent UIDs raises `RuntimeError`.
   - **P0-7**: Live `routing_table` & `sublates` digest validation in `predict_domain` (matches `E01` receipt and rejects tampered routes); `increment_epoch()` clears `active_receipt = None` so E05 failed cert does not trigger a spurious E06 support shift.
   - **P0-8**: Registered relation whose `role_hint` fails public domain guard stays `UNASSESSED` (never substitutes another binding); `active_relations_for_domain` enforces target template `public_max_epoch`.
   - **P0-9**: Sanitized `PublicPriorPackage` at learner boundary (`make_u6_engine`, `PriorQuarantineRegistry`) contains ZERO `truth_*`, ZERO `certified_false_*`, and ZERO `"P1".."P4"` strings; post-hoc `evaluate_prior_ledger` computes truth accounting outside learners.
   - **P0-10**: Uncertified abundant `B1` (`E04`) is unconditionally protected (`store.has_ever_received_abundant`) from retroactive revision in BOTH `AdaptiveFlat_WithPrior_MatchedRevision` and `U6_Tree_*`.
   - **P0-11**: Fail-closed Track-A & Track-B gate evaluators reject `n=2`, missing `Gamma` entries, relaxed `max_affected_runs_allowed=3`, and missing `P3` cell (`verdict == "FAIL"`, zero `KeyError`).
2. **Re-test ALL 7 P1 fixes & 1 P2 fix**:
   - **P1-1**: Guarded singleton returns `NaN` outside guard in `predict_decoded_model`.
   - **P1-2**: Formal `p_in` audit in `u6_runner.py` checks EVERY certified receipt (including superseded ones) on its exact event `(domain_id, support_regime)` with `n_mc=4096`.
   - **P1-3**: `manifest_sha256()` covers all frozen generator specs, full `EventSpec` fields, constants, and unit-G0 seeds.
   - **P1-4..7**: Upgraded 14/14 G0 checks genuinely assert every claimed invariant, including genuine L-BFGS-B `res.success=False` & `OPT_FAILED` revocation controls, committed-history U4/U5 double isolation, all 24 $S_4$ permutations, `surrogate_fg <= 120 * solves`, retro subcaps, and preserved `C_low` ancestor.
   - **P2-1**: Type-18 comment accurately proves `u >= 2.88`.
3. **Check for any regressions introduced by `92c259cad`**: Run full pytest and replay `CHECKS` in memory against `u6_g0_receipts.json` (`b849a6d430b1d9c079501a3d1ea5e6ec735e21d850eccd9e209c9ad7abd88b19`), verifying exact `git_head_sha == 92c259cad38344801170f5d1bc697ae02fc2eca3` and `0` sealed U4/U5 changes.

## Output Format
Provide:
1. Per-item closure table covering P0-1..P0-11, P1-1..P1-7, and P2-1 with exact PASS/OPEN status and verification evidence.
2. Any remaining or newly introduced concrete P0/P1/P2 findings (`file:line` + reproduction).
3. End with the exact structured summary block:
```yaml
tier1_codex_audit: U6_PHASE1_BUILD_AND_G0_REAUDIT
reviewed_code_commit: 92c259cad38344801170f5d1bc697ae02fc2eca3
reviewed_receipts_commit: 75ca002a1e06aabd0ad6b8cc78327a6847fcc5a5
p0_count: <int>
p1_count: <int>
p2_count: <int>
new_direction_proposed: no
disagreement_status: aligned
goal_achieved: no
verdict: <milestone_passed | needs_targeted_fix>
```
