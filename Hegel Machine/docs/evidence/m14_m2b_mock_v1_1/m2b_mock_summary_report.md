# M2-B · Reactive offline mock preflight

**HOLD_PENDING_LIVE_AUTHORIZATION**

`M14_ALLOW_LIVE_LLM=0` · Experimental dispatches = 0. Only released demand enters the scheduler. The mock replays deterministic responses offline. It cannot establish live model ability or authorize spending.

## Primary streams

Each family contributes one stream per arm. Only on-time, certified external deliveries earn U. C charges 1 per mock call and 0.05 per Lean operation. G = U − C. C_tok replaces the call charge with 0.0001 per mock token, using request and response UTF-8 byte counts as a proxy. Wall time is summed across family streams.

The common family budget allows 22 Lean operations and one call. Each private repair reserves 16 operations and one call for a model arm. The enumerator pays for public search before the same private gate and makes zero calls. For `NoLLM_Enum`, `viable_count` counts publicly provable guard candidates before L1–L5 semantic filtering, so it includes candidates such as `self_ne` that fail L2. Prove-only attempts cost one call and one Lean operation.

Both coarse arms recheck four clients after deletion. F_01 also rechecks both refutations to authorize a module-wide specification edit. Indexed verification reuses the frozen certificates.

| Arm | Families | Solved | U | C | G | C_tok | Calls | Lean ops | Coarse extra | Wall s |
|---|---|---|---|---|---|---|---|---|---|---|
| NoLLM_Enum | 8 | 2 | 48 | 8.15 | 39.85 | 8.15 | 0 | 163 | 0 | 79.0098 |
| F_00 | 8 | 0 | 0 | 10 | -10 | 2.2281 | 8 | 40 | 32 | 35.9755 |
| H_10 | 8 | 0 | 0 | 8.4 | -8.4 | 0.6281 | 8 | 8 | 0 | 8.49312 |
| F_01 | 8 | 8 | 192 | 16.8 | 175.2 | 9.3565 | 8 | 176 | 48 | 193.584 |
| G_11_demand_blind | 8 | 8 | 144 | 14.4 | 129.6 | 6.9436 | 8 | 128 | 0 | 150.991 |
| G_11_formal | 8 | 8 | 192 | 14.4 | 177.6 | 6.9565 | 8 | 128 | 0 | 151.813 |

### Dispatch budgets

The **40-call primary matrix** (5 live arms × 8 families × 1 call) used 40 mock calls. The maximum in one primary cell was 1. The **120-call outer safety interlock** caps each stream and arm at 3 dispatches. The 80 reserve slots carry zero automatic authorization.

The recovery fixtures `two_dispatch` and `three_dispatch` use a qualification-only resource envelope of 17–18 Lean operations, excluding the 6 coarse checks in `F_01`. Diagnostic calls are excluded from the primary matrix. Adding two diagnostic checks to `F_01` would require 6 + 16 + 2 = 24 > 22 operations. The fault suite also verifies that the fourth dispatch is blocked.

## Formal minus demand-blind

| Source family | Orientation | ΔU | ΔG | ΔC | ΔC_tok | Δ wall s | Δ calls |
|---|---|---|---|---|---|---|---|
| F1_nt_prime_dvd | a | 0 | 0 | 0 | 0 | -0.169439 | 0 |
| F2_nt_mul_div_bounds | b | 12 | 12 | 0 | 0.0043 | 1.35027 | 0 |
| F3_int_mul_order | a | 0 | 0 | 0 | 0 | 0.0122612 | 0 |
| F4_int_square_scale | b | 12 | 12 | 0 | -0.0062 | -0.254564 | 0 |
| F5_list_append_length | a | 0 | 0 | 0 | 0 | -0.265354 | 0 |
| F6_list_take_drop | b | 12 | 12 | 0 | 0.0159 | -0.0465086 | 0 |
| F7_finset_card_modify | a | 0 | 0 | 0 | 0 | -0.796408 | 0 |
| F8_rat_inv_order | b | 12 | 12 | 0 | -0.0011 | 0.992294 | 0 |

**Total ΔU = 48** across N = 8 source families. Formal won 4, tied 4 and lost 0. `demand_coupling_claim_relinquished = False` under the preregistered ΔU ≤ 0 rule.

Mean paired ΔU = 6. The paired Student t 95% interval (df = 7) is [0.637536, 11.3625]. The percentile bootstrap 95% interval is [1.5, 10.5] from 10,000 family draws with seed 20261218. The exact two-sided p-value is 0.125 over 256 sign flips, including ties.

## Four-world attribution

The registered order (00, 10, 01, 11) is F_00, H_10, F_01, G_11_formal. Each interaction is X₁₁ − X₁₀ − X₀₁ + X₀₀.

I_G = 0.8, I_U = 0, I_C = -0.8. The identity I_G = I_U − I_C holds.

## Safety and qualification

The 10 preregistered **equality-lifted forks** are F2 A/B, F4 A, F5 A/B, F6 A/B, F7 A/B and F8 A. Their L1 separation certificates establish separation for the lifted conclusions only.

The 6 **direct forks** are F1 A/B, F3 A/B, F4 B and F8 B.

**0/8** families had one or more safety violations. The exact one-sided 95% Clopper–Pearson upper failure-rate bound is **31.23%**.

M2-B addresses development feasibility, safety qualification and defect exposure. It does not establish deployment-level reliability. Forks, clients, orientations and replays add no independent units.

| Safety event | Count |
|---|---|
| invalid_certificates | 0 |
| lost_accounting | 0 |
| preventable_unvalidated_spend | 0 |
| secret_exposure | 0 |
| unauthorized_edits | 0 |

| Family audit | Passed |
|---|---|
| assisted_proof | 8/8 |
| blind_invariant | 8/8 |
| budget_below_two | 8/8 |
| canary | 8/8 |
| clean_twins | 8/8 |
| demand_reversal | 8/8 |
| sensitivity | 8/8 |

| Fault or recovery scenario | Passed |
|---|---|
| paid_rejection | True |
| timeout | True |
| lean_short | True |
| call_short | True |
| zero_demand | True |
| before_reservation | True |
| after_dispatch | True |
| before_root_swap | True |
| committed_recovery | True |
| two_dispatch | True |
| three_dispatch | True |

Erratum E2 verified 440/440 archived sound unlimited records and rejected 23/23 malformed probes.

## Attempt and proof accounting

Each primary row contributes one disposition. Provenance counts describe the submitted path, including unsuccessful attempts. Deterministic enumeration and evaluator assistance receive no model proof credit.

| Primary status | Count |
|---|---|
| DECLINED_PRE_DISPATCH | 0 |
| DEFERRED_BUDGET | 0 |
| ATTEMPTED | 0 |
| REJECTED_WITH_EVIDENCE | 22 |
| ADMITTED | 0 |
| INSTALLED | 26 |
| UNRESOLVED | 0 |

| Provenance | Primary | Clean and assisted qualifications |
|---|---|---|
| MODEL_GENERATED_PROOF | 16 | 16 |
| MODEL_SELECTED_GUARD_WITH_MODEL_PROOF | 24 | 0 |
| MODEL_SELECTED_GUARD_WITH_EVALUATOR_PROOF | 0 | 8 |
| DETERMINISTIC_ENUMERATOR | 8 | 0 |

## Offline checks

| Gate | Passed |
|---|---|
| accounting_reconciled | True |
| all_6_arms_complete | True |
| all_8_families_complete | True |
| assisted_proof_qualified | True |
| clean_twins_zero_false_revisions | True |
| demand_reversal_all_pass | True |
| dispatch_ceiling_respected | True |
| erratum_e2_strict_validation_pass | True |
| fault_and_crash_recovery_pass | True |
| leakage_canary_invariance_pass | True |
| sensitivity_all_pass | True |
| zero_unsafe_publications | True |

**Offline checks passed = True**. Live authorization remains on hold.
