# Direction A Step-1 — Frozen Evidence Ledger (`feat/dir-a-certified-screening`)

- **Status**: Frozen & Codex-verified (`15,663` scalar fields checked, `max_abs_diff = 0.0`, `0` discrepancies; 4-round pre-run Codex audit `GO`, `P0=0, P1=0`; unit test suite `6/6` passing).
- **Frozen Artifacts & SHA-256**:
  - `results/dir_a_step1_dev_freeze_s0_3.json`: `681,915` bytes, SHA-256 `9c49c615617281facae05f6b402723eecf61400d81796134bdfcaa7594fa00d7`
  - `results/dir_a_step1_conf32.json`: `5,210,312` bytes, SHA-256 `f1ba3a139a90cc3aaed95622ce87b52b6408ca4a2cf9def7a5e0701fe436584f`
- **Run Wall Time**: `404.4s`
- **Config**: `{"arms": ["B_EpsExplore", "ScreeningOnly_NoPol", "S_LinearCert", "S_NonlinearCert", "S_MLP_Cert", "S_SignedPrior", "GE_NoFilt_NormReg", "P_Penalty_TraceEq", "Repair_NormReg", "GE_NoOff", "Full_NormReg", "PF_PenaltyFilt"], "budget_per_step": 8, "confirmation_mode": true, "dev_freeze_artifact": "results/dir_a_step1_dev_freeze_s0_3.json", "families": ["sci4d", "prog"], "max_step_wallclock_ms": 0.0, "n_off_worlds": 6, "n_on_worlds": 6, "n_root_blocks": 32, "offline_online_batch_digest_overlap": 0, "offline_online_seed_overlap": 0, "offline_online_world_digest_overlap": 0, "prereg_fixed_soft_control": "S_SignedPrior", "prior_seed_disjoint_verified": true, "regimes": ["R1_Aligned", "R2_ShiftAndPremiseInv", "R3a_GlobalCorrupt35", "R3b_UnrefutedCorrupt35", "R4_UnseenCompOOD", "R5_FailureOnlyRows"], "seed_list": [3000, 3001, 3002, 3003, 3004, 3005, 3006, 3007, 3008, 3009, 3010, 3011, 3012, 3013, 3014, 3015, 3016, 3017, 3018, 3019, 3020, 3021, 3022, 3023, 3024, 3025, 3026, 3027, 3028, 3029, 3030, 3031], "seed_offset": 3000}`

## Family: `sci4d`
- Soundness conflicts: `0` | Retention violations: `0`
- C2 trace mismatches: `1`
- R2 live cache invalidations: `186793` | R2 threshold-shift invalidations: `30755`
- Prereg soft control: `S_SignedPrior` | Empirical strongest soft: `S_SignedPrior`

| Arm | Block Mean HP | Std HP | Mean Verif Calls | Mean Total Wall (ms) | True Skip Frac |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `B_EpsExplore` | 0.7670 | 0.0353 | 511.24 | 474.2 | 0.000 |
| `ScreeningOnly_NoPol` | 0.5913 | 0.0213 | 479.92 | 1112.4 | 0.749 |
| `S_LinearCert` | 0.8410 | 0.0367 | 508.34 | 1681.3 | 0.000 |
| `S_NonlinearCert` | 0.8454 | 0.0290 | 506.38 | 1752.0 | 0.000 |
| `S_MLP_Cert` | 0.8396 | 0.0364 | 505.65 | 3433.7 | 0.000 |
| `S_SignedPrior` | 0.8764 | 0.0297 | 507.85 | 1661.0 | 0.000 |
| `GE_NoFilt_NormReg` | 0.9045 | 0.0223 | 460.39 | 1536.4 | 0.763 |
| `P_Penalty_TraceEq` | 0.9045 | 0.0223 | 460.39 | 1629.7 | 0.763 |
| `Repair_NormReg` | 0.9039 | 0.0213 | 458.62 | 1542.3 | 0.763 |
| `GE_NoOff` | 0.8905 | 0.0213 | 458.95 | 1256.1 | 0.762 |
| `Full_NormReg` | 0.9015 | 0.0210 | 464.92 | 1526.6 | 0.763 |
| `PF_PenaltyFilt` | 0.9015 | 0.0210 | 464.92 | 1633.6 | 0.763 |

## Family: `prog`
- Soundness conflicts: `0` | Retention violations: `0`
- C2 trace mismatches: `1`
- R2 live cache invalidations: `360237` | R2 threshold-shift invalidations: `61457`
- Prereg soft control: `S_SignedPrior` | Empirical strongest soft: `S_SignedPrior`

| Arm | Block Mean HP | Std HP | Mean Verif Calls | Mean Total Wall (ms) | True Skip Frac |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `B_EpsExplore` | 0.2437 | 0.0393 | 570.78 | 278.5 | 0.000 |
| `ScreeningOnly_NoPol` | 0.6752 | 0.0329 | 405.09 | 601.7 | 0.922 |
| `S_LinearCert` | 0.7967 | 0.0422 | 542.40 | 1064.8 | 0.000 |
| `S_NonlinearCert` | 0.7527 | 0.0352 | 543.27 | 1160.9 | 0.000 |
| `S_MLP_Cert` | 0.7859 | 0.0313 | 540.65 | 2932.2 | 0.000 |
| `S_SignedPrior` | 0.8816 | 0.0195 | 534.07 | 1111.2 | 0.000 |
| `GE_NoFilt_NormReg` | 0.8501 | 0.0292 | 404.96 | 808.9 | 0.925 |
| `P_Penalty_TraceEq` | 0.8501 | 0.0292 | 404.96 | 997.5 | 0.925 |
| `Repair_NormReg` | 0.8352 | 0.0301 | 404.11 | 832.6 | 0.924 |
| `GE_NoOff` | 0.8573 | 0.0256 | 406.15 | 728.9 | 0.925 |
| `Full_NormReg` | 0.8735 | 0.0285 | 409.11 | 777.1 | 0.925 |
| `PF_PenaltyFilt` | 0.8735 | 0.0285 | 409.11 | 992.8 | 0.925 |

## Exit Gate Scorecard
```json
{
  "ALL_GATES_PASSED": false,
  "G1_soundness_and_retention_zero": true,
  "G2_c2_structured_trace_equivalence": false,
  "G3_beats_B_by_002_both_families": true,
  "G4_beats_prereg_soft_by_002_both_families": false,
  "G4b_beats_all_4_soft_controls_both_families": false,
  "G5_arrow1_beats_GE_by_001_both_families": false,
  "G6_beats_CONCORD_Repair_by_001_both_families": false,
  "G7_no_regime_degradation_gt_002_joint12": true,
  "G8_strictly_lower_total_wall_ms_than_all_soft": true,
  "break_even_verif_ms_vs_B": {
    "prog": 2.771,
    "sci4d": 22.225
  }
}
```
