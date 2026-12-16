# Stage 1 crossed-recombination pilot

Live proposer gpt-6.2-sol at low reasoning effort.


## G0 integrity and G1 legacy parity

| Audit | Result |
|---|---|
| physical_calls | 145 |
| billed_calls | 145 |
| calls_match | True |
| simulated_calls | 0 |
| call_cap | 232 |
| arm_rounds | 224 |
| deletion_rounds | 8 |
| episodes | 696 |
| complete | True |
| prompts_audited | 145 |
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
| N_LLM | 145 |
| N_read | 714 |
| C | 50.420000 |
| input_tokens | 1676854 |
| cached_input_tokens | 1001344 |
| output_tokens | 32801 |
| uncached_input_tokens | 675510 |
| C_tok | 906848.400000 |
| Failure | Count |
|---|---|
| invalid_proposal | 22 |
| invalid_policy | 1 |

## Paired arm scores

Stream means weight sources once and each continuation by one half. The deletion fork is excluded. C charges 0.20 per proposal and 0.03 per read. C_tok counts uncached input plus 0.1 times cached input plus 4 times output.

| Arm | U | C | G | C_tok | N_LLM | N_read |
|---|---|---|---|---|---|---|
| F_00 | 35.275489 | 0.800000 | 34.475489 | 23893.475000 | 4.000000 | 0.000000 |
| H_10 | 35.020500 | 0.400000 | 34.620500 | 14319.475000 | 2.000000 | 0.000000 |
| F_01 | 35.591239 | 1.782500 | 33.808739 | 25999.112500 | 4.375000 | 30.250000 |
| G_11 | 35.840023 | 1.492500 | 34.347523 | 24884.075000 | 3.562500 | 26.000000 |

| Stream | F_00 | H_10 | F_01 | G_11 | ΔG |
|---|---|---|---|---|---|
| h2d_dev_01 | 34.929091 | 34.329091 | 36.208000 | 33.367136 | -2.840864 |
| h2d_dev_02 | 36.360182 | 34.760182 | 31.543500 | 35.658000 | 4.114500 |
| h2d_dev_03 | 34.688636 | 36.088636 | 34.059045 | 36.610000 | 2.550955 |
| h2d_dev_04 | 34.230909 | 34.630909 | 33.671591 | 35.702909 | 2.031318 |
| h2d_dev_05 | 34.672273 | 33.572273 | 33.152864 | 33.469000 | 0.316136 |
| h2d_dev_06 | 33.920000 | 35.570000 | 33.823091 | 32.714136 | -1.108955 |
| h2d_dev_07 | 33.901909 | 34.301909 | 33.362318 | 33.934000 | 0.571682 |
| h2d_dev_08 | 33.100909 | 33.711000 | 34.649500 | 33.325000 | -1.324500 |

## Source, target and return means

| Arm and part | U | C | G | C_tok | N_LLM | N_read |
|---|---|---|---|---|---|---|
| F_00 source | 21.415239 | 0.600000 | 20.815239 | 18504.600000 | 3.000000 | 0.000000 |
| F_00 valid_target | 6.878648 | 0.200000 | 6.678648 | 5589.425000 | 1.000000 | 0.000000 |
| F_00 broken_target | 6.878648 | 0.200000 | 6.678648 | 5188.325000 | 1.000000 | 0.000000 |
| F_00 valid_return | 6.981602 | 0.000000 | 6.981602 | 0.000000 | 0.000000 | 0.000000 |
| F_00 broken_return | 6.981602 | 0.000000 | 6.981602 | 0.000000 | 0.000000 | 0.000000 |
| H_10 source | 21.079034 | 0.400000 | 20.679034 | 14319.475000 | 2.000000 | 0.000000 |
| H_10 valid_target | 6.991114 | 0.000000 | 6.991114 | 0.000000 | 0.000000 | 0.000000 |
| H_10 broken_target | 6.991114 | 0.000000 | 6.991114 | 0.000000 | 0.000000 | 0.000000 |
| H_10 valid_return | 6.950352 | 0.000000 | 6.950352 | 0.000000 | 0.000000 | 0.000000 |
| H_10 broken_return | 6.950352 | 0.000000 | 6.950352 | 0.000000 | 0.000000 | 0.000000 |
| F_01 source | 21.295739 | 1.095000 | 20.200739 | 17904.100000 | 3.000000 | 16.500000 |
| F_01 valid_target | 7.136506 | 0.410000 | 6.726506 | 7984.475000 | 1.000000 | 7.000000 |
| F_01 broken_target | 7.097835 | 0.410000 | 6.687835 | 4941.375000 | 1.000000 | 7.000000 |
| F_01 valid_return | 7.191011 | 0.277500 | 6.913511 | 1564.400000 | 0.375000 | 6.750000 |
| F_01 broken_return | 7.165648 | 0.277500 | 6.888148 | 1699.775000 | 0.375000 | 6.750000 |
| G_11 source | 21.469949 | 0.940000 | 20.529949 | 19902.125000 | 2.750000 | 13.000000 |
| G_11 valid_target | 7.296375 | 0.237500 | 7.058875 | 1034.725000 | 0.250000 | 6.250000 |
| G_11 broken_target | 7.296375 | 0.260000 | 7.036375 | 1031.725000 | 0.250000 | 7.000000 |
| G_11 valid_return | 7.004250 | 0.280000 | 6.724250 | 4424.975000 | 0.500000 | 6.000000 |
| G_11 broken_return | 7.143148 | 0.327500 | 6.815648 | 3472.475000 | 0.625000 | 6.750000 |

## Paired G_11 minus F_01

5 wins, 0 ties, 3 losses. Paired 95% t interval for mean ΔG [-1.376045, 2.453613].

| Target | U | C | G | C_tok | N_LLM | N_read |
|---|---|---|---|---|---|---|
| All | 0.248784 | -0.290000 | 0.538784 | -1115.037500 | -0.812500 | -4.250000 |
| P | -0.718909 | -0.332500 | -0.386409 | 1386.050000 | -0.500000 | -7.750000 |
| Q | 1.216477 | -0.247500 | 1.463977 | -3616.125000 | -1.125000 | -0.750000 |

| Omitted stream | Remaining mean ΔG |
|---|---|
| h2d_dev_01 | 1.021591 |
| h2d_dev_02 | 0.027968 |
| h2d_dev_03 | 0.251331 |
| h2d_dev_04 | 0.325565 |
| h2d_dev_05 | 0.570591 |
| h2d_dev_06 | 0.774175 |
| h2d_dev_07 | 0.534084 |
| h2d_dev_08 | 0.804968 |

## Four-world Shapley attribution and interaction

| Metric | φ_H | φ_V | I_HV |
|---|---|---|---|
| U | -0.003102 | 0.567636 | 0.503773 |
| C | -0.345000 | 1.037500 | 0.110000 |
| G | 0.341898 | -0.469864 | 0.393773 |

## Causal transport-edge deletion on valid targets

| stream_id | target | G_with | G_without | delta_G_transport | bound_zero_call | utility_valid | deletion_valid | calls_without |
|---|---|---|---|---|---|---|---|---|
| h2d_dev_01 | Q | 6.050000 | 6.050000 | 0.000000 | False | False | False | 1 |
| h2d_dev_02 | Q | 6.120000 | 6.120000 | 0.000000 | False | True | True | 1 |
| h2d_dev_03 | Q | 6.820000 | 6.620000 | 0.200000 | True | True | True | 1 |
| h2d_dev_04 | Q | 6.820000 | 6.620000 | 0.200000 | True | True | True | 1 |
| h2d_dev_05 | P | 7.571000 | 7.371000 | 0.200000 | False | True | True | 1 |
| h2d_dev_06 | P | 7.803000 | 7.603000 | 0.200000 | False | True | True | 1 |
| h2d_dev_07 | P | 7.774000 | 7.574000 | 0.200000 | False | True | True | 1 |
| h2d_dev_08 | P | 7.513000 | 7.313000 | 0.200000 | False | True | True | 1 |

## Negative transfer on broken targets and returns

| G_11 minus F_01 | U | C | G | C_tok | N_LLM | N_read |
|---|---|---|---|---|---|---|
| broken_target | 0.198540 | -0.150000 | 0.348540 | -3909.650000 | -0.750000 | 0.000000 |
| valid_return | -0.186761 | 0.002500 | -0.189261 | 2860.575000 | 0.125000 | -0.750000 |
| broken_return | -0.022500 | 0.050000 | -0.072500 | 1772.700000 | 0.250000 | 0.000000 |

## Neon diagnostic verdict

**TUNE** over 8 streams. Cost reduction 16.27%. Positive verified Q targets 2/4.

| GO condition | Met |
|---|---|
| six_wins | False |
| utility_gain | True |
| cost_reduction | True |
| positive_interaction | True |
| beats_passive | False |
| causal_transport | True |
| negative_transfer | False |

| Losing G_11 round | Failure |
|---|---|
| h2d_dev_01_G_11_1 | invalid_proposal |
| h2d_dev_01_G_11_3 | invalid_proposal |
| h2d_dev_01_G_11_4b | invalid_proposal |
| h2d_dev_01_G_11_4v | invalid_proposal |
| h2d_dev_06_G_11_1 | invalid_proposal |
| h2d_dev_06_G_11_3 | invalid_proposal |
| h2d_dev_08_G_11_3 | invalid_proposal |
