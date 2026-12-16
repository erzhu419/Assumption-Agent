# Stage 1 crossed-recombination pilot

Live proposer gpt-6.2-sol at low reasoning effort.


## G0 integrity and G1 legacy parity

| Audit | Result |
|---|---|
| physical_calls | 120 |
| billed_calls | 120 |
| calls_match | True |
| simulated_calls | 0 |
| call_cap | 232 |
| arm_rounds | 224 |
| deletion_rounds | 8 |
| episodes | 696 |
| complete | True |
| prompts_audited | 120 |
| leakage | 0 |
| invalid_certificates | 0 |
| budget_violations | 0 |
| missing_usage | 0 |
| tariff_matches | True |
| journal_matches | True |
| G1 | True |
| G0 | True |

Parity control `tests/test_m13_stage0_falsification.py::test_01_invariant_1a_exact_conditional_v1_parity`.

Each transport is a monitored candidate trial. No certificates are issued.
Missing usage makes token totals incomplete and triggers a hard stop.

| All executed rounds including deletion | Total |
|---|---|
| N_LLM | 120 |
| N_read | 836 |
| C | 49.080000 |
| input_tokens | 1390466 |
| cached_input_tokens | 934784 |
| output_tokens | 21241 |
| uncached_input_tokens | 455682 |
| C_tok | 634124.400000 |
| Failure | Count |
|---|---|
| invalid_proposal | 1 |

## Paired arm scores

Stream means weight sources once and each continuation by one half. The deletion fork is excluded. C charges 0.20 per proposal and 0.03 per read. C_tok counts uncached input plus 0.1 times cached input plus 4 times output.

| Arm | U | C | G | C_tok | N_LLM | N_read |
|---|---|---|---|---|---|---|
| F_00 | 35.426750 | 0.800000 | 34.626750 | 19654.600000 | 4.000000 | 0.000000 |
| H_10 | 35.739250 | 0.400000 | 35.339250 | 13548.600000 | 2.000000 | 0.000000 |
| F_01 | 37.072915 | 1.853750 | 35.219165 | 19761.425000 | 4.000000 | 35.125000 |
| G_11 | 37.014670 | 1.476250 | 35.538420 | 11701.875000 | 2.000000 | 35.875000 |

| Stream | F_00 | H_10 | F_01 | G_11 | ΔG |
|---|---|---|---|---|---|
| h2d_dev_01 | 34.429091 | 35.329091 | 34.448000 | 36.668000 | 2.220000 |
| h2d_dev_02 | 35.610182 | 36.760182 | 36.268000 | 36.418000 | 0.150000 |
| h2d_dev_03 | 36.188636 | 35.838636 | 36.210000 | 36.360000 | 0.150000 |
| h2d_dev_04 | 34.730909 | 35.380909 | 36.257000 | 36.907000 | 0.650000 |
| h2d_dev_05 | 34.172273 | 34.822273 | 35.240636 | 33.175045 | -2.065591 |
| h2d_dev_06 | 34.170000 | 35.320000 | 33.752045 | 34.502000 | 0.749955 |
| h2d_dev_07 | 34.401909 | 35.051909 | 35.174636 | 35.282318 | 0.107682 |
| h2d_dev_08 | 33.311000 | 34.211000 | 34.403000 | 34.995000 | 0.592000 |

## Source, target and return means

| Arm and part | U | C | G | C_tok | N_LLM | N_read |
|---|---|---|---|---|---|---|
| F_00 source | 21.172784 | 0.600000 | 20.572784 | 14624.525000 | 3.000000 | 0.000000 |
| F_00 valid_target | 7.147364 | 0.200000 | 6.947364 | 5550.425000 | 1.000000 | 0.000000 |
| F_00 broken_target | 7.147364 | 0.200000 | 6.947364 | 4509.725000 | 1.000000 | 0.000000 |
| F_00 valid_return | 7.106602 | 0.000000 | 7.106602 | 0.000000 | 0.000000 | 0.000000 |
| F_00 broken_return | 7.106602 | 0.000000 | 7.106602 | 0.000000 | 0.000000 | 0.000000 |
| H_10 source | 21.547784 | 0.400000 | 21.147784 | 13548.600000 | 2.000000 | 0.000000 |
| H_10 valid_target | 7.053614 | 0.000000 | 7.053614 | 0.000000 | 0.000000 | 0.000000 |
| H_10 broken_target | 7.053614 | 0.000000 | 7.053614 | 0.000000 | 0.000000 | 0.000000 |
| H_10 valid_return | 7.137852 | 0.000000 | 7.137852 | 0.000000 | 0.000000 | 0.000000 |
| H_10 broken_return | 7.137852 | 0.000000 | 7.137852 | 0.000000 | 0.000000 | 0.000000 |
| F_01 source | 22.222784 | 1.252500 | 20.970284 | 14144.475000 | 3.000000 | 21.750000 |
| F_01 valid_target | 7.371847 | 0.402500 | 6.969347 | 5100.100000 | 1.000000 | 6.750000 |
| F_01 broken_target | 7.319915 | 0.440000 | 6.879915 | 6133.800000 | 1.000000 | 8.000000 |
| F_01 valid_return | 7.504250 | 0.180000 | 7.324250 | 0.000000 | 0.000000 | 6.000000 |
| F_01 broken_return | 7.504250 | 0.180000 | 7.324250 | 0.000000 | 0.000000 | 6.000000 |
| G_11 source | 22.241824 | 1.075000 | 21.166824 | 11701.875000 | 2.000000 | 22.500000 |
| G_11 valid_target | 7.457909 | 0.202500 | 7.255409 | 0.000000 | 0.000000 | 6.750000 |
| G_11 broken_target | 7.454284 | 0.240000 | 7.214284 | 0.000000 | 0.000000 | 8.000000 |
| G_11 valid_return | 7.316750 | 0.180000 | 7.136750 | 0.000000 | 0.000000 | 6.000000 |
| G_11 broken_return | 7.316750 | 0.180000 | 7.136750 | 0.000000 | 0.000000 | 6.000000 |

## Paired G_11 minus F_01

7 wins, 0 ties, 1 losses. Paired 95% t interval for mean ΔG [-0.668506, 1.307018].

| Target | U | C | G | C_tok | N_LLM | N_read |
|---|---|---|---|---|---|---|
| All | -0.058244 | -0.377500 | 0.319256 | -8059.550000 | -2.000000 | 0.750000 |
| P | -0.553989 | -0.400000 | -0.153989 | -10406.650000 | -2.000000 | 0.000000 |
| Q | 0.437500 | -0.355000 | 0.792500 | -5712.450000 | -2.000000 | 1.500000 |

| Omitted stream | Remaining mean ΔG |
|---|---|
| h2d_dev_01 | 0.047721 |
| h2d_dev_02 | 0.343435 |
| h2d_dev_03 | 0.343435 |
| h2d_dev_04 | 0.272006 |
| h2d_dev_05 | 0.659948 |
| h2d_dev_06 | 0.257727 |
| h2d_dev_07 | 0.349481 |
| h2d_dev_08 | 0.280292 |

## Four-world Shapley attribution and interaction

| Metric | φ_H | φ_V | I_HV |
|---|---|---|---|
| U | 0.127128 | 1.460793 | -0.370744 |
| C | -0.388750 | 1.065000 | 0.022500 |
| G | 0.515878 | 0.395793 | -0.393244 |

## Causal transport-edge deletion on valid targets

| stream_id | target | G_with | G_without | delta_G_transport | bound_zero_call | utility_valid | deletion_valid | calls_without |
|---|---|---|---|---|---|---|---|---|
| h2d_dev_01 | Q | 6.820000 | 6.620000 | 0.200000 | True | True | True | 1 |
| h2d_dev_02 | Q | 6.820000 | 6.620000 | 0.200000 | True | True | True | 1 |
| h2d_dev_03 | Q | 6.820000 | 6.620000 | 0.200000 | True | True | True | 1 |
| h2d_dev_04 | Q | 7.070000 | 6.870000 | 0.200000 | True | True | True | 1 |
| h2d_dev_05 | P | 7.276273 | 7.076273 | 0.200000 | True | True | True | 1 |
| h2d_dev_06 | P | 7.979000 | 7.779000 | 0.200000 | True | True | True | 1 |
| h2d_dev_07 | P | 7.745000 | 7.545000 | 0.200000 | True | True | True | 1 |
| h2d_dev_08 | P | 7.513000 | 7.313000 | 0.200000 | True | True | True | 1 |

## Negative transfer on broken targets and returns

| G_11 minus F_01 | U | C | G | C_tok | N_LLM | N_read |
|---|---|---|---|---|---|---|
| broken_target | 0.134369 | -0.200000 | 0.334369 | -6133.800000 | -1.000000 | 0.000000 |
| valid_return | -0.187500 | 0.000000 | -0.187500 | 0.000000 | 0.000000 | 0.000000 |
| broken_return | -0.187500 | 0.000000 | -0.187500 | 0.000000 | 0.000000 | 0.000000 |

## Neon diagnostic verdict

**PIVOT** over 8 streams. Cost reduction 20.36%. Positive verified Q targets 4/4.

| GO condition | Met |
|---|---|
| six_wins | True |
| utility_gain | False |
| cost_reduction | True |
| positive_interaction | False |
| beats_passive | True |
| causal_transport | True |
| negative_transfer | False |
