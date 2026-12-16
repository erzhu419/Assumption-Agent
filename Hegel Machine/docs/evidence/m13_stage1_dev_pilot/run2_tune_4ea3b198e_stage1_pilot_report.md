# Stage 1 crossed-recombination pilot

Live proposer gpt-6.2-sol at low reasoning effort.


## G0 integrity and G1 legacy parity

| Audit | Result |
|---|---|
| physical_calls | 122 |
| billed_calls | 122 |
| calls_match | True |
| simulated_calls | 0 |
| call_cap | 232 |
| arm_rounds | 224 |
| deletion_rounds | 8 |
| episodes | 696 |
| complete | True |
| prompts_audited | 122 |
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
| N_LLM | 122 |
| N_read | 822 |
| C | 49.060000 |
| input_tokens | 1414359 |
| cached_input_tokens | 977408 |
| output_tokens | 22037 |
| uncached_input_tokens | 436951 |
| C_tok | 622839.800000 |
| Failure | Count |
|---|---|
| invalid_proposal | 1 |

## Paired arm scores

Stream means weight sources once and each continuation by one half. The deletion fork is excluded. C charges 0.20 per proposal and 0.03 per read. C_tok counts uncached input plus 0.1 times cached input plus 4 times output.

| Arm | U | C | G | C_tok | N_LLM | N_read |
|---|---|---|---|---|---|---|
| F_00 | 35.458000 | 0.800000 | 34.658000 | 17808.650000 | 4.000000 | 0.000000 |
| H_10 | 35.208000 | 0.400000 | 34.808000 | 8340.500000 | 2.000000 | 0.000000 |
| F_01 | 36.866165 | 1.848750 | 35.017415 | 23341.187500 | 4.125000 | 34.125000 |
| G_11 | 36.588574 | 1.476250 | 35.112324 | 10535.100000 | 2.000000 | 35.875000 |

| Stream | F_00 | H_10 | F_01 | G_11 | ΔG |
|---|---|---|---|---|---|
| h2d_dev_01 | 34.929091 | 35.329091 | 35.643000 | 36.043000 | 0.400000 |
| h2d_dev_02 | 36.360182 | 34.760182 | 36.268000 | 35.277955 | -0.990045 |
| h2d_dev_03 | 34.688636 | 35.088636 | 36.239000 | 36.610000 | 0.371000 |
| h2d_dev_04 | 34.730909 | 35.630909 | 36.507000 | 36.657000 | 0.150000 |
| h2d_dev_05 | 33.172273 | 34.322273 | 32.740636 | 31.989000 | -0.751636 |
| h2d_dev_06 | 35.170000 | 34.820000 | 33.752045 | 36.252000 | 2.499955 |
| h2d_dev_07 | 34.901909 | 33.801909 | 35.174636 | 34.074636 | -1.100000 |
| h2d_dev_08 | 33.311000 | 34.711000 | 33.815000 | 33.995000 | 0.180000 |

## Source, target and return means

| Arm and part | U | C | G | C_tok | N_LLM | N_read |
|---|---|---|---|---|---|---|
| F_00 source | 21.547784 | 0.600000 | 20.947784 | 12716.450000 | 3.000000 | 0.000000 |
| F_00 valid_target | 6.928614 | 0.200000 | 6.728614 | 4576.600000 | 1.000000 | 0.000000 |
| F_00 broken_target | 6.928614 | 0.200000 | 6.728614 | 5607.800000 | 1.000000 | 0.000000 |
| F_00 valid_return | 6.981602 | 0.000000 | 6.981602 | 0.000000 | 0.000000 | 0.000000 |
| F_00 broken_return | 6.981602 | 0.000000 | 6.981602 | 0.000000 | 0.000000 | 0.000000 |
| H_10 source | 21.172784 | 0.400000 | 20.772784 | 8340.500000 | 2.000000 | 0.000000 |
| H_10 valid_target | 6.991114 | 0.000000 | 6.991114 | 0.000000 | 0.000000 | 0.000000 |
| H_10 broken_target | 6.991114 | 0.000000 | 6.991114 | 0.000000 | 0.000000 | 0.000000 |
| H_10 valid_return | 7.044102 | 0.000000 | 7.044102 | 0.000000 | 0.000000 | 0.000000 |
| H_10 broken_return | 7.044102 | 0.000000 | 7.044102 | 0.000000 | 0.000000 | 0.000000 |
| F_01 source | 22.316534 | 1.245000 | 21.071534 | 16706.275000 | 3.000000 | 21.500000 |
| F_01 valid_target | 7.368222 | 0.402500 | 6.965722 | 6126.300000 | 1.000000 | 6.750000 |
| F_01 broken_target | 7.347540 | 0.440000 | 6.907540 | 6130.300000 | 1.000000 | 8.000000 |
| F_01 valid_return | 7.191750 | 0.182500 | 7.009250 | 485.800000 | 0.125000 | 5.250000 |
| F_01 broken_return | 7.191750 | 0.182500 | 7.009250 | 527.425000 | 0.125000 | 5.250000 |
| G_11 source | 22.144449 | 1.075000 | 21.069449 | 10535.100000 | 2.000000 | 22.500000 |
| G_11 valid_target | 7.305284 | 0.202500 | 7.102784 | 0.000000 | 0.000000 | 6.750000 |
| G_11 broken_target | 7.328989 | 0.240000 | 7.088989 | 0.000000 | 0.000000 | 8.000000 |
| G_11 valid_return | 7.126989 | 0.180000 | 6.946989 | 0.000000 | 0.000000 | 6.000000 |
| G_11 broken_return | 7.126989 | 0.180000 | 6.946989 | 0.000000 | 0.000000 | 6.000000 |

## Paired G_11 minus F_01

5 wins, 0 ties, 3 losses. Paired 95% t interval for mean ΔG [-0.867963, 1.057781].

| Target | U | C | G | C_tok | N_LLM | N_read |
|---|---|---|---|---|---|---|
| All | -0.277591 | -0.372500 | 0.094909 | -12806.087500 | -2.125000 | 1.750000 |
| P | -0.137920 | -0.345000 | 0.207080 | -11024.975000 | -2.250000 | 3.500000 |
| Q | -0.417261 | -0.400000 | -0.017261 | -14587.200000 | -2.000000 | 0.000000 |

| Omitted stream | Remaining mean ΔG |
|---|---|
| h2d_dev_01 | 0.051325 |
| h2d_dev_02 | 0.249903 |
| h2d_dev_03 | 0.055468 |
| h2d_dev_04 | 0.087039 |
| h2d_dev_05 | 0.215844 |
| h2d_dev_06 | -0.248669 |
| h2d_dev_07 | 0.265610 |
| h2d_dev_08 | 0.082753 |

## Four-world Shapley attribution and interaction

| Metric | φ_H | φ_V | I_HV |
|---|---|---|---|
| U | -0.263795 | 1.394369 | -0.027591 |
| C | -0.386250 | 1.062500 | 0.027500 |
| G | 0.122455 | 0.331869 | -0.055091 |

## Causal transport-edge deletion on valid targets

| stream_id | target | G_with | G_without | delta_G_transport | bound_zero_call | utility_valid | deletion_valid | calls_without |
|---|---|---|---|---|---|---|---|---|
| h2d_dev_01 | Q | 6.320000 | 6.120000 | 0.200000 | True | True | True | 1 |
| h2d_dev_02 | Q | 6.320000 | 6.120000 | 0.200000 | True | True | True | 1 |
| h2d_dev_03 | Q | 6.820000 | 6.620000 | 0.200000 | True | True | True | 1 |
| h2d_dev_04 | Q | 6.820000 | 6.620000 | 0.200000 | True | True | True | 1 |
| h2d_dev_05 | P | 7.276273 | 7.076273 | 0.200000 | True | True | True | 1 |
| h2d_dev_06 | P | 7.979000 | 7.779000 | 0.200000 | True | True | True | 1 |
| h2d_dev_07 | P | 7.774000 | 7.574000 | 0.200000 | True | True | True | 1 |
| h2d_dev_08 | P | 7.513000 | 7.313000 | 0.200000 | True | True | True | 1 |

## Negative transfer on broken targets and returns

| G_11 minus F_01 | U | C | G | C_tok | N_LLM | N_read |
|---|---|---|---|---|---|---|
| broken_target | -0.018551 | -0.200000 | 0.181449 | -6130.300000 | -1.000000 | 0.000000 |
| valid_return | -0.064761 | -0.002500 | -0.062261 | -485.800000 | -0.125000 | 0.750000 |
| broken_return | -0.064761 | -0.002500 | -0.062261 | -527.425000 | -0.125000 | 0.750000 |

## Neon diagnostic verdict

**PIVOT** over 8 streams. Cost reduction 20.15%. Positive verified Q targets 4/4.

| GO condition | Met |
|---|---|
| six_wins | False |
| utility_gain | False |
| cost_reduction | True |
| positive_interaction | False |
| beats_passive | True |
| causal_transport | True |
| negative_transfer | False |
