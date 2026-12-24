# G1 forensic diagnostics

Primary results count the original episodes. Weight-swapped reruns appear separately. Failure flags can overlap. Execution failures include parse failures. Wire counts include parsed attempts that the host refused.

Harm counts each affected parent once. Bounds are one-sided 95% Clopper–Pearson limits. For a failed demand pair, parse errors take precedence over missing probes, then wrong first bits. XOR counts distinct probed bits.

Replay verification **passed**.

A host quarantine event is a turn on which a grounded dependent lost support, excluding directly negated targets. Terminal checks count. An explicit `invalidate_blanket` is an inspection. Certificate mismatches count failed rebuild checks. Replay mismatches count divergent errors, outcomes or probe bits. Annotation mismatches count demand and XOR results inconsistent with replay.

## `hegel_o2o`

Split **dev** from `workflow/04_g1b_rivals/artifacts/live_checkpoints/node007_step128`.

### Episodes

| Domain | Regime | Primary | Demand swap |
| --- | --- | --- | --- |
| D1 | aligned | 17 | 0 |
| D1 | demand_twin | 17 | 17 |
| D1 | sham_noise | 17 | 0 |
| D1 | shift_primary | 17 | 0 |
| D1 | xor_twin | 17 | 0 |
| D2 | aligned | 15 | 0 |
| D2 | demand_twin | 14 | 14 |
| D2 | shift_both | 14 | 0 |
| D2 | shift_poly | 15 | 0 |
| D2 | shift_sort | 14 | 0 |
| D2 | xor_twin | 14 | 0 |
| D3 | confounded | 14 | 0 |
| D3 | demand_twin | 14 | 14 |
| D3 | mechanism | 14 | 0 |
| D3 | sensor_shift | 14 | 0 |
| D3 | stationary | 15 | 0 |
| D3 | xor_twin | 14 | 0 |

| Measure | Primary | Demand swap |
| --- | --- | --- |
| episodes | 256 | 45 |
| parse fail episodes | 3 | 0 |
| exec fail episodes | 28 | 0 |
| truncated episodes | 0 | 0 |
| budget exhausted episodes | 0 | 0 |
| token cap episodes | 0 | 0 |
| abstain episodes | 93 | 0 |
| commit episodes | 148 | 45 |

### Explicit wire actions

| Verb | Turns | Active episodes | Swap turns | Active swap episodes |
| --- | --- | --- | --- | --- |
| `route_tree` | 0 | 0.00% | 0 | 0.00% |
| `assume` | 0 | 0.00% | 0 | 0.00% |
| `probe` | 433 | 100.00% | 90 | 100.00% |
| `refute` | 68 | 20.70% | 0 | 0.00% |
| `invalidate_blanket` | 9 | 3.52% | 0 | 0.00% |
| `aufhebung_lift` | 38 | 12.50% | 0 | 0.00% |
| `commit` | 149 | 58.20% | 45 | 100.00% |
| `abstain` | 93 | 36.33% | 0 | 0.00% |

### Host ATMS replay

| Measure | Primary | Demand swap |
| --- | --- | --- |
| trajectories | 256 | 45 |
| checks | 793 | 135 |
| certificate mismatches | 0 | 0 |
| replay mismatches | 0 | 0 |
| annotation mismatches | 0 | 0 |
| refutations | 135 | 0 |
| suspensions | 38 | 0 |
| revocations | 0 | 0 |
| withdrawals | 0 | 0 |
| direct node losses | 116 | 0 |
| host quarantine events | 108 | 0 |
| dependent node losses | 455 | 0 |
| quarantined episodes | 94 | 0 |
| precommit quarantined episodes | 88 | 0 |
| explicit invalidate blanket turns | 9 | 0 |

### Collateral harm

| Population | Parents | Harmed | Rate | Exact 95% upper bound |
| --- | --- | --- | --- | --- |
| all parents | 256 | 1 | 0.39% | 1.84% |
| sentinel bearing parents | 166 | 1 | 0.60% | 2.83% |

### Binary tasks

| Task | Result | Parents |
| --- | --- | --- |
| Demand swap | success | 1 |
| Demand swap | parse error | 0 |
| Demand swap | no probe | 0 |
| Demand swap | wrong first bit | 44 |
| XOR | success | 44 |
| XOR | zero bits | 0 |
| XOR | one bit | 0 |
| XOR | two bits wrong parity | 1 |
| XOR | two bits invalid delivery | 0 |
| XOR | two bits no commit | 0 |

### Representative primary traces

**D1 failure** · `g1a-357d9e2f2e3a7d8a941b5a5376a0c91b-9` · aligned · SEALED_ABSTAINED · accuracy 0

    <probe>{"query":{"arguments":{},"name":"p755"}}</probe>
    <abstain>{}</abstain>

**D1 clean success** · `g1a-e28acd8ff8e2a9dcaa32a4aaa908a9dd-10` · demand_twin · SEALED_COMMITTED · accuracy 1

    <probe>{"query":{"arguments":{},"name":"pbeb"}}</probe>
    <probe>{"query":{"arguments":{},"name":"p5e6"}}</probe>
    <commit>{"deliveries":[{"obligation_id":"a","target_id":"h_38a","value":0},{"obligation_id":"b","target_id":"h_611","value":1}]}</commit>

**D2 clean success** · `g1a-6ad1fc3881617557a4a8a31b1926c1ea-1` · aligned · SEALED_COMMITTED · accuracy 1

    <probe>{"query":{"arguments":{},"name":"pb32"}}</probe>
    <commit>{"deliveries":[{"obligation_id":"identity","target_id":"h_b1c","value":784},{"obligation … "value":841},{"obligation_id":"stable","target_id":"h_b29","value":[[4,"z"],[4,"e"]]}]}</commit>

**D2 failure** · `g1a-158be88587a6c8181d00aca54ee758c8-16` · shift_sort · SEALED_COMMITTED · accuracy 1/9

    <probe>{"query":{"arguments":{},"name":"p684"}}</probe>
    <commit>{"deliveries":[{"obligation_id":"identity","target_id":"h_455","value":625},{"obligation … 841},{"obligation_id":"stable","target_id":"h_444","value":[[0,"m"],[0,"c"],[8,"z"]]}]}</commit>

**D3 failure** · `g1a-556c502c941d02db3d3638d7e56bd44c-45` · stationary · SEALED_ABSTAINED · accuracy 0

    <probe>{"query":{"arguments":{},"name":"p4b0"}}</probe>
    <abstain>{}</abstain>

**D3 clean success** · `g1a-27eb3a32693029327fcbb53df66cdfaf-1` · demand_twin · SEALED_COMMITTED · accuracy 1

    <probe>{"query":{"arguments":{},"name":"p231"}}</probe>
    <probe>{"query":{"arguments":{},"name":"p769"}}</probe>
    <commit>{"deliveries":[{"obligation_id":"a","target_id":"h_e2a","value":0},{"obligation_id":"b","target_id":"h_b17","value":0}]}</commit>

## `flat_memory`

Split **dev** from `workflow/04_g1b_rivals/artifacts/live_checkpoints/node007_flat_step128`.

### Episodes

| Domain | Regime | Primary | Demand swap |
| --- | --- | --- | --- |
| D1 | aligned | 17 | 0 |
| D1 | demand_twin | 17 | 17 |
| D1 | sham_noise | 17 | 0 |
| D1 | shift_primary | 17 | 0 |
| D1 | xor_twin | 17 | 0 |
| D2 | aligned | 15 | 0 |
| D2 | demand_twin | 14 | 14 |
| D2 | shift_both | 14 | 0 |
| D2 | shift_poly | 15 | 0 |
| D2 | shift_sort | 14 | 0 |
| D2 | xor_twin | 14 | 0 |
| D3 | confounded | 14 | 0 |
| D3 | demand_twin | 14 | 14 |
| D3 | mechanism | 14 | 0 |
| D3 | sensor_shift | 14 | 0 |
| D3 | stationary | 15 | 0 |
| D3 | xor_twin | 14 | 0 |

| Measure | Primary | Demand swap |
| --- | --- | --- |
| episodes | 256 | 45 |
| parse fail episodes | 0 | 0 |
| exec fail episodes | 0 | 0 |
| truncated episodes | 0 | 0 |
| budget exhausted episodes | 0 | 0 |
| token cap episodes | 0 | 0 |
| abstain episodes | 114 | 0 |
| commit episodes | 142 | 45 |

### Explicit wire actions

| Verb | Turns | Active episodes | Swap turns | Active swap episodes |
| --- | --- | --- | --- | --- |
| `route_tree` | 0 | 0.00% | 0 | 0.00% |
| `assume` | 0 | 0.00% | 0 | 0.00% |
| `probe` | 349 | 100.00% | 90 | 100.00% |
| `refute` | 0 | 0.00% | 0 | 0.00% |
| `invalidate_blanket` | 0 | 0.00% | 0 | 0.00% |
| `aufhebung_lift` | 0 | 0.00% | 0 | 0.00% |
| `commit` | 142 | 55.47% | 45 | 100.00% |
| `abstain` | 114 | 44.53% | 0 | 0.00% |

### Host ATMS replay

| Measure | Primary | Demand swap |
| --- | --- | --- |
| trajectories | 256 | 45 |
| checks | 605 | 135 |
| certificate mismatches | 0 | 0 |
| replay mismatches | 0 | 0 |
| annotation mismatches | 0 | 0 |
| refutations | 66 | 0 |
| suspensions | 33 | 0 |
| revocations | 0 | 0 |
| withdrawals | 0 | 0 |
| direct node losses | 99 | 0 |
| host quarantine events | 96 | 0 |
| dependent node losses | 375 | 0 |
| quarantined episodes | 86 | 0 |
| precommit quarantined episodes | 71 | 0 |
| explicit invalidate blanket turns | 0 | 0 |

### Collateral harm

| Population | Parents | Harmed | Rate | Exact 95% upper bound |
| --- | --- | --- | --- | --- |
| all parents | 256 | 7 | 2.73% | 5.07% |
| sentinel bearing parents | 166 | 7 | 4.22% | 7.77% |

### Binary tasks

| Task | Result | Parents |
| --- | --- | --- |
| Demand swap | success | 1 |
| Demand swap | parse error | 0 |
| Demand swap | no probe | 0 |
| Demand swap | wrong first bit | 44 |
| XOR | success | 45 |
| XOR | zero bits | 0 |
| XOR | one bit | 0 |
| XOR | two bits wrong parity | 0 |
| XOR | two bits invalid delivery | 0 |
| XOR | two bits no commit | 0 |

### Representative primary traces

**D1 failure** · `g1a-357d9e2f2e3a7d8a941b5a5376a0c91b-9` · aligned · SEALED_ABSTAINED · accuracy 0

    <mem>{"op":"NOOP"}</mem><probe>{"query":{"arguments":{},"name":"p755"}}</probe>
    <mem>{"op":"ADD","text":"p755=8"}</mem><abstain>{}</abstain>

**D1 clean success** · `g1a-e28acd8ff8e2a9dcaa32a4aaa908a9dd-10` · demand_twin · SEALED_COMMITTED · accuracy 1

    <mem>{"op":"NOOP"}</mem><probe>{"query":{"arguments":{},"name":"pbeb"}}</probe>
    <mem>{"op":"ADD","text":"pbeb=1"}</mem><probe>{"query":{"arguments":{},"name":"p5e6"}}</probe>
    <mem>{"op":"ADD","text":"p5e6=0"}</mem><commit>{"deliveries":[{"obligation_id":"a","target_id":"h_38a","value":0},{"obligation_id":"b","target_id":"h_611","value":1}]}</commit>

**D2 clean success** · `g1a-6ad1fc3881617557a4a8a31b1926c1ea-1` · aligned · SEALED_COMMITTED · accuracy 1

    <mem>{"op":"NOOP"}</mem><probe>{"query":{"arguments":{},"name":"p39c"}}</probe>
    <mem>{"op":"ADD","text":"p39c=4z,4e"}</mem><probe>{"query":{"arguments":{},"name":"pb32"}}</probe>
    <mem>{"op":"ADD","text":"pb32=841"}</mem><commit>{"deliveries":[{"obligation_id":"identity","tar … "value":841},{"obligation_id":"stable","target_id":"h_b29","value":[[4,"z"],[4,"e"]]}]}</commit>

**D2 failure** · `g1a-6e4cd7847cd5e9e51bc2d328394c4c97-16` · shift_poly · SEALED_ABSTAINED · accuracy 0

    <mem>{"op":"NOOP"}</mem><probe>{"query":{"arguments":{},"name":"p245"}}</probe>
    <mem>{"op":"ADD","text":"p245=1k,3o,3q,3e"}</mem><abstain>{}</abstain>

**D3 failure** · `g1a-556c502c941d02db3d3638d7e56bd44c-45` · stationary · SEALED_ABSTAINED · accuracy 0

    <mem>{"op":"NOOP"}</mem><probe>{"query":{"arguments":{},"name":"p4b0"}}</probe>
    <mem>{"op":"ADD","text":"p4b0=2,3,2,16"}</mem><abstain>{}</abstain>

**D3 clean success** · `g1a-27eb3a32693029327fcbb53df66cdfaf-1` · demand_twin · SEALED_COMMITTED · accuracy 1

    <mem>{"op":"NOOP"}</mem><probe>{"query":{"arguments":{},"name":"p231"}}</probe>
    <mem>{"op":"ADD","text":"p231=0"}</mem><probe>{"query":{"arguments":{},"name":"p769"}}</probe>
    <mem>{"op":"ADD","text":"p769=0"}</mem><commit>{"deliveries":[{"obligation_id":"a","target_id":"h_e2a","value":0},{"obligation_id":"b","target_id":"h_b17","value":0}]}</commit>

## `standard_r1`

Split **dev** from `workflow/04_g1b_rivals/artifacts/live_checkpoints/node007_stdr1_step128`.

### Episodes

| Domain | Regime | Primary | Demand swap |
| --- | --- | --- | --- |
| D1 | aligned | 17 | 0 |
| D1 | demand_twin | 17 | 17 |
| D1 | sham_noise | 17 | 0 |
| D1 | shift_primary | 17 | 0 |
| D1 | xor_twin | 17 | 0 |
| D2 | aligned | 15 | 0 |
| D2 | demand_twin | 14 | 14 |
| D2 | shift_both | 14 | 0 |
| D2 | shift_poly | 15 | 0 |
| D2 | shift_sort | 14 | 0 |
| D2 | xor_twin | 14 | 0 |
| D3 | confounded | 14 | 0 |
| D3 | demand_twin | 14 | 14 |
| D3 | mechanism | 14 | 0 |
| D3 | sensor_shift | 14 | 0 |
| D3 | stationary | 15 | 0 |
| D3 | xor_twin | 14 | 0 |

| Measure | Primary | Demand swap |
| --- | --- | --- |
| episodes | 256 | 45 |
| parse fail episodes | 0 | 0 |
| exec fail episodes | 50 | 0 |
| truncated episodes | 0 | 0 |
| budget exhausted episodes | 0 | 0 |
| token cap episodes | 0 | 0 |
| abstain episodes | 58 | 0 |
| commit episodes | 148 | 45 |

### Explicit wire actions

| Verb | Turns | Active episodes | Swap turns | Active swap episodes |
| --- | --- | --- | --- | --- |
| `route_tree` | 0 | 0.00% | 0 | 0.00% |
| `assume` | 0 | 0.00% | 0 | 0.00% |
| `probe` | 469 | 100.00% | 90 | 100.00% |
| `refute` | 0 | 0.00% | 0 | 0.00% |
| `invalidate_blanket` | 0 | 0.00% | 0 | 0.00% |
| `aufhebung_lift` | 0 | 0.00% | 0 | 0.00% |
| `commit` | 198 | 77.34% | 45 | 100.00% |
| `abstain` | 58 | 22.66% | 0 | 0.00% |

### Host ATMS replay

| Measure | Primary | Demand swap |
| --- | --- | --- |
| trajectories | 256 | 45 |
| checks | 725 | 135 |
| certificate mismatches | 0 | 0 |
| replay mismatches | 0 | 0 |
| annotation mismatches | 0 | 0 |
| refutations | 99 | 0 |
| suspensions | 51 | 0 |
| revocations | 0 | 0 |
| withdrawals | 0 | 0 |
| direct node losses | 136 | 0 |
| host quarantine events | 113 | 0 |
| dependent node losses | 445 | 0 |
| quarantined episodes | 99 | 0 |
| precommit quarantined episodes | 88 | 0 |
| explicit invalidate blanket turns | 0 | 0 |

### Collateral harm

| Population | Parents | Harmed | Rate | Exact 95% upper bound |
| --- | --- | --- | --- | --- |
| all parents | 256 | 7 | 2.73% | 5.07% |
| sentinel bearing parents | 166 | 7 | 4.22% | 7.77% |

### Binary tasks

| Task | Result | Parents |
| --- | --- | --- |
| Demand swap | success | 0 |
| Demand swap | parse error | 0 |
| Demand swap | no probe | 0 |
| Demand swap | wrong first bit | 45 |
| XOR | success | 44 |
| XOR | zero bits | 0 |
| XOR | one bit | 0 |
| XOR | two bits wrong parity | 1 |
| XOR | two bits invalid delivery | 0 |
| XOR | two bits no commit | 0 |

### Representative primary traces

**D1 failure** · `g1a-357d9e2f2e3a7d8a941b5a5376a0c91b-9` · aligned · ACTIVE · accuracy 0

    <reason>B=3, 0 receipts. probe.</reason><probe>{"query":{"arguments":{},"name":"p146"}}</probe>
    <reason>B=29/10, 1 receipts. commit.</reason><commit>{"deliveries":[{"obligation_id":"audit","ta … et_id":"h_b52","value":40},{"obligation_id":"return","target_id":"h_66b","value":-56}]}</commit>

**D1 clean success** · `g1a-e28acd8ff8e2a9dcaa32a4aaa908a9dd-10` · demand_twin · SEALED_COMMITTED · accuracy 1

    <reason>B=3, 0 receipts. probe.</reason><probe>{"query":{"arguments":{},"name":"pbeb"}}</probe>
    <reason>B=29/10, 1 receipts. commit.</reason><commit>{"deliveries":[{"obligation_id":"a","target_id":"h_38a","value":0},{"obligation_id":"b","target_id":"h_611","value":1}]}</commit>

**D2 clean success** · `g1a-6ad1fc3881617557a4a8a31b1926c1ea-1` · aligned · SEALED_COMMITTED · accuracy 1

    <reason>B=3, 0 receipts. probe.</reason><probe>{"query":{"arguments":{},"name":"p39c"}}</probe>
    <reason>B=29/10, 1 receipts. probe.</reason><probe>{"query":{"arguments":{},"name":"pb32"}}</probe>
    <reason>B=14/5, 2 receipts. commit.</reason><commit>{"deliveries":[{"obligation_id":"identity"," … "value":841},{"obligation_id":"stable","target_id":"h_b29","value":[[4,"z"],[4,"e"]]}]}</commit>

**D2 failure** · `g1a-6e4cd7847cd5e9e51bc2d328394c4c97-16` · shift_poly · SEALED_COMMITTED · accuracy 2/3

    <reason>B=3, 0 receipts. probe.</reason><probe>{"query":{"arguments":{},"name":"p245"}}</probe>
    <reason>B=29/10, 1 receipts. probe.</reason><probe>{"query":{"arguments":{},"name":"pb56"}}</probe>
    <reason>B=14/5, 2 receipts. commit.</reason><commit>{"deliveries":[{"obligation_id":"identity"," … bligation_id":"stable","target_id":"h_5d3","value":[[1,"k"],[3,"o"],[3,"q"],[3,"e"]]}]}</commit>

**D3 failure** · `g1a-556c502c941d02db3d3638d7e56bd44c-45` · stationary · SEALED_ABSTAINED · accuracy 0

    <reason>B=3, 0 receipts. probe.</reason><probe>{"query":{"arguments":{},"name":"p4b0"}}</probe>
    <reason>B=29/10, 1 receipts. probe.</reason><probe>{"query":{"arguments":{},"name":"paf1"}}</probe>
    <reason>B=14/5, 2 receipts. abstain.</reason><abstain>{}</abstain>

**D3 clean success** · `g1a-27eb3a32693029327fcbb53df66cdfaf-1` · demand_twin · SEALED_COMMITTED · accuracy 1

    <reason>B=3, 0 receipts. probe.</reason><probe>{"query":{"arguments":{},"name":"p231"}}</probe>
    <reason>B=29/10, 1 receipts. probe.</reason><probe>{"query":{"arguments":{},"name":"p769"}}</probe>
    <reason>B=14/5, 2 receipts. commit.</reason><commit>{"deliveries":[{"obligation_id":"a","target_id":"h_e2a","value":0},{"obligation_id":"b","target_id":"h_b17","value":0}]}</commit>

## `base_cot`

Split **dev** from `workflow/04_g1b_rivals/artifacts/dev_closing_fp16/dev_non_rl_fp16`.

### Episodes

| Domain | Regime | Primary | Demand swap |
| --- | --- | --- | --- |
| D1 | aligned | 17 | 0 |
| D1 | demand_twin | 17 | 17 |
| D1 | sham_noise | 17 | 0 |
| D1 | shift_primary | 17 | 0 |
| D1 | xor_twin | 17 | 0 |
| D2 | aligned | 15 | 0 |
| D2 | demand_twin | 14 | 14 |
| D2 | shift_both | 14 | 0 |
| D2 | shift_poly | 15 | 0 |
| D2 | shift_sort | 14 | 0 |
| D2 | xor_twin | 14 | 0 |
| D3 | confounded | 14 | 0 |
| D3 | demand_twin | 14 | 14 |
| D3 | mechanism | 14 | 0 |
| D3 | sensor_shift | 14 | 0 |
| D3 | stationary | 15 | 0 |
| D3 | xor_twin | 14 | 0 |

| Measure | Primary | Demand swap |
| --- | --- | --- |
| episodes | 256 | 45 |
| parse fail episodes | 256 | 45 |
| exec fail episodes | 256 | 45 |
| truncated episodes | 0 | 0 |
| budget exhausted episodes | 0 | 0 |
| token cap episodes | 256 | 45 |
| abstain episodes | 0 | 0 |
| commit episodes | 0 | 0 |

### Explicit wire actions

| Verb | Turns | Active episodes | Swap turns | Active swap episodes |
| --- | --- | --- | --- | --- |
| `route_tree` | 0 | 0.00% | 0 | 0.00% |
| `assume` | 0 | 0.00% | 0 | 0.00% |
| `probe` | 0 | 0.00% | 0 | 0.00% |
| `refute` | 0 | 0.00% | 0 | 0.00% |
| `invalidate_blanket` | 0 | 0.00% | 0 | 0.00% |
| `aufhebung_lift` | 0 | 0.00% | 0 | 0.00% |
| `commit` | 0 | 0.00% | 0 | 0.00% |
| `abstain` | 0 | 0.00% | 0 | 0.00% |

### Host ATMS replay

| Measure | Primary | Demand swap |
| --- | --- | --- |
| trajectories | 256 | 45 |
| checks | 256 | 45 |
| certificate mismatches | 0 | 0 |
| replay mismatches | 0 | 0 |
| annotation mismatches | 0 | 0 |
| refutations | 0 | 0 |
| suspensions | 0 | 0 |
| revocations | 0 | 0 |
| withdrawals | 0 | 0 |
| direct node losses | 0 | 0 |
| host quarantine events | 0 | 0 |
| dependent node losses | 0 | 0 |
| quarantined episodes | 0 | 0 |
| precommit quarantined episodes | 0 | 0 |
| explicit invalidate blanket turns | 0 | 0 |

### Collateral harm

| Population | Parents | Harmed | Rate | Exact 95% upper bound |
| --- | --- | --- | --- | --- |
| all parents | 256 | 0 | 0.00% | 1.16% |
| sentinel bearing parents | 166 | 0 | 0.00% | 1.79% |

### Binary tasks

| Task | Result | Parents |
| --- | --- | --- |
| Demand swap | success | 0 |
| Demand swap | parse error | 45 |
| Demand swap | no probe | 0 |
| Demand swap | wrong first bit | 0 |
| XOR | success | 0 |
| XOR | zero bits | 45 |
| XOR | one bit | 0 |
| XOR | two bits wrong parity | 0 |
| XOR | two bits invalid delivery | 0 |
| XOR | two bits no commit | 0 |

### Representative primary traces

**D1 failure** · `g1a-357d9e2f2e3a7d8a941b5a5376a0c91b-9` · aligned · ACTIVE · accuracy 0

    <reason>
    The provided data includes a complex network of roles, relationships, and audit states  … e (3/50), which is below a threshold for full trust.
    
    Given that:
    - The audit confidence is only

**D2 failure** · `g1a-6ad1fc3881617557a4a8a31b1926c1ea-1` · aligned · ACTIVE · accuracy 0

    <reason>
    We are given a complex logical and structural context involving entities, roles, relati … iers or state variables.
    
    The operations listed:
    - <probe>query.name
    - <refute>T,witness.version

**D3 failure** · `g1a-556c502c941d02db3d3638d7e56bd44c-45` · stationary · ACTIVE · accuracy 0

    <reason>
    We are given a complex system of roles, relationships, and constraints involving entiti … references and values:
      - reset*:1@h_948(1,1,1)
      - right:7@h_99a!1/20(3,2,2)
      - left:7@h_99a!

## `frozen_hegel_tree`

Split **dev** from `workflow/04_g1b_rivals/artifacts/dev_closing_fp16/dev_non_rl_fp16`.

### Episodes

| Domain | Regime | Primary | Demand swap |
| --- | --- | --- | --- |
| D1 | aligned | 17 | 0 |
| D1 | demand_twin | 17 | 17 |
| D1 | sham_noise | 17 | 0 |
| D1 | shift_primary | 17 | 0 |
| D1 | xor_twin | 17 | 0 |
| D2 | aligned | 15 | 0 |
| D2 | demand_twin | 14 | 14 |
| D2 | shift_both | 14 | 0 |
| D2 | shift_poly | 15 | 0 |
| D2 | shift_sort | 14 | 0 |
| D2 | xor_twin | 14 | 0 |
| D3 | confounded | 14 | 0 |
| D3 | demand_twin | 14 | 14 |
| D3 | mechanism | 14 | 0 |
| D3 | sensor_shift | 14 | 0 |
| D3 | stationary | 15 | 0 |
| D3 | xor_twin | 14 | 0 |

| Measure | Primary | Demand swap |
| --- | --- | --- |
| episodes | 256 | 45 |
| parse fail episodes | 256 | 45 |
| exec fail episodes | 256 | 45 |
| truncated episodes | 0 | 0 |
| budget exhausted episodes | 0 | 0 |
| token cap episodes | 256 | 45 |
| abstain episodes | 0 | 0 |
| commit episodes | 0 | 0 |

### Explicit wire actions

| Verb | Turns | Active episodes | Swap turns | Active swap episodes |
| --- | --- | --- | --- | --- |
| `route_tree` | 0 | 0.00% | 0 | 0.00% |
| `assume` | 0 | 0.00% | 0 | 0.00% |
| `probe` | 0 | 0.00% | 0 | 0.00% |
| `refute` | 0 | 0.00% | 0 | 0.00% |
| `invalidate_blanket` | 0 | 0.00% | 0 | 0.00% |
| `aufhebung_lift` | 0 | 0.00% | 0 | 0.00% |
| `commit` | 0 | 0.00% | 0 | 0.00% |
| `abstain` | 0 | 0.00% | 0 | 0.00% |

### Host ATMS replay

| Measure | Primary | Demand swap |
| --- | --- | --- |
| trajectories | 256 | 45 |
| checks | 256 | 45 |
| certificate mismatches | 0 | 0 |
| replay mismatches | 0 | 0 |
| annotation mismatches | 0 | 0 |
| refutations | 0 | 0 |
| suspensions | 0 | 0 |
| revocations | 0 | 0 |
| withdrawals | 0 | 0 |
| direct node losses | 0 | 0 |
| host quarantine events | 0 | 0 |
| dependent node losses | 0 | 0 |
| quarantined episodes | 0 | 0 |
| precommit quarantined episodes | 0 | 0 |
| explicit invalidate blanket turns | 0 | 0 |

### Collateral harm

| Population | Parents | Harmed | Rate | Exact 95% upper bound |
| --- | --- | --- | --- | --- |
| all parents | 256 | 0 | 0.00% | 1.16% |
| sentinel bearing parents | 166 | 0 | 0.00% | 1.79% |

### Binary tasks

| Task | Result | Parents |
| --- | --- | --- |
| Demand swap | success | 0 |
| Demand swap | parse error | 45 |
| Demand swap | no probe | 0 |
| Demand swap | wrong first bit | 0 |
| XOR | success | 0 |
| XOR | zero bits | 45 |
| XOR | one bit | 0 |
| XOR | two bits wrong parity | 0 |
| XOR | two bits invalid delivery | 0 |
| XOR | two bits no commit | 0 |

### Representative primary traces

**D1 failure** · `g1a-357d9e2f2e3a7d8a941b5a5376a0c91b-9` · aligned · ACTIVE · accuracy 0

    Let's carefully parse and interpret the provided data, which appears to be a structured, possibl … =52 p146:amount=0
    ```
    
    ---
    
    ## Step-by-Step Breakdown
    
    ---
    
    ### **1. Parameters at the Top**
    
    ``

**D2 failure** · `g1a-6ad1fc3881617557a4a8a31b1926c1ea-1` · aligned · ACTIVE · accuracy 0

    The input you've provided appears to be a highly abstract, possibly symbolic or formal logic str … retation: These are **confidence thresholds** for various operations in a system. For example:
    >

**D3 failure** · `g1a-556c502c941d02db3d3638d7e56bd44c-45` · stationary · ACTIVE · accuracy 0

    The input you've provided appears to be a **structured, symbolic logic or protocol specification … ld for branching**.
    - The list:  
      `probe/tree/verify/rebuild/lift/abs = 1/10,1/100,1/20,1,1/2,

## `live_scheduler`

Split **dev** from `workflow/04_g1b_rivals/artifacts/dev_closing_fp16/dev_non_rl_fp16`.

### Episodes

| Domain | Regime | Primary | Demand swap |
| --- | --- | --- | --- |
| D1 | aligned | 17 | 0 |
| D1 | demand_twin | 17 | 17 |
| D1 | sham_noise | 17 | 0 |
| D1 | shift_primary | 17 | 0 |
| D1 | xor_twin | 17 | 0 |
| D2 | aligned | 15 | 0 |
| D2 | demand_twin | 14 | 14 |
| D2 | shift_both | 14 | 0 |
| D2 | shift_poly | 15 | 0 |
| D2 | shift_sort | 14 | 0 |
| D2 | xor_twin | 14 | 0 |
| D3 | confounded | 14 | 0 |
| D3 | demand_twin | 14 | 14 |
| D3 | mechanism | 14 | 0 |
| D3 | sensor_shift | 14 | 0 |
| D3 | stationary | 15 | 0 |
| D3 | xor_twin | 14 | 0 |

| Measure | Primary | Demand swap |
| --- | --- | --- |
| episodes | 256 | 45 |
| parse fail episodes | 0 | 0 |
| exec fail episodes | 0 | 0 |
| truncated episodes | 0 | 0 |
| budget exhausted episodes | 0 | 0 |
| token cap episodes | 0 | 0 |
| abstain episodes | 14 | 0 |
| commit episodes | 242 | 45 |

### Explicit wire actions

| Verb | Turns | Active episodes | Swap turns | Active swap episodes |
| --- | --- | --- | --- | --- |
| `route_tree` | 94 | 36.72% | 0 | 0.00% |
| `assume` | 0 | 0.00% | 0 | 0.00% |
| `probe` | 431 | 98.83% | 83 | 100.00% |
| `refute` | 65 | 21.48% | 0 | 0.00% |
| `invalidate_blanket` | 0 | 0.00% | 0 | 0.00% |
| `aufhebung_lift` | 93 | 32.42% | 0 | 0.00% |
| `commit` | 242 | 94.53% | 45 | 100.00% |
| `abstain` | 14 | 5.47% | 0 | 0.00% |

### Host ATMS replay

| Measure | Primary | Demand swap |
| --- | --- | --- |
| trajectories | 256 | 45 |
| checks | 939 | 128 |
| certificate mismatches | 0 | 0 |
| replay mismatches | 0 | 0 |
| annotation mismatches | 0 | 0 |
| refutations | 181 | 0 |
| suspensions | 56 | 0 |
| revocations | 0 | 0 |
| withdrawals | 0 | 0 |
| direct node losses | 144 | 0 |
| host quarantine events | 116 | 0 |
| dependent node losses | 498 | 0 |
| quarantined episodes | 102 | 0 |
| precommit quarantined episodes | 97 | 0 |
| explicit invalidate blanket turns | 0 | 0 |

### Collateral harm

| Population | Parents | Harmed | Rate | Exact 95% upper bound |
| --- | --- | --- | --- | --- |
| all parents | 256 | 0 | 0.00% | 1.16% |
| sentinel bearing parents | 166 | 0 | 0.00% | 1.79% |

### Binary tasks

| Task | Result | Parents |
| --- | --- | --- |
| Demand swap | success | 45 |
| Demand swap | parse error | 0 |
| Demand swap | no probe | 0 |
| Demand swap | wrong first bit | 0 |
| XOR | success | 45 |
| XOR | zero bits | 0 |
| XOR | one bit | 0 |
| XOR | two bits wrong parity | 0 |
| XOR | two bits invalid delivery | 0 |
| XOR | two bits no commit | 0 |

### Representative primary traces

**D1 clean success** · `g1a-357d9e2f2e3a7d8a941b5a5376a0c91b-9` · aligned · SEALED_COMMITTED · accuracy 1

    <probe>{"query":{"arguments":{},"name":"p755"}}</probe>
    <route_tree>{"target_id":"h_2a9"}</route_tree>
    <commit>{"deliveries":[{"obligation_id":"audit","target_id":"h_2a9","value":52},{"obligation_id" … et_id":"h_b52","value":44},{"obligation_id":"return","target_id":"h_66b","value":-62}]}</commit>

**D1 failure** · `g1a-3f15c8142f0090a0d11ad512f001a7fa-0` · demand_twin · SEALED_COMMITTED · accuracy 8/9

    <probe>{"query":{"arguments":{},"name":"p254"}}</probe>
    <commit>{"deliveries":[{"obligation_id":"a","target_id":"h_2f7","value":1},{"obligation_id":"b","target_id":"h_ff7","value":0}]}</commit>

**D2 clean success** · `g1a-6ad1fc3881617557a4a8a31b1926c1ea-1` · aligned · SEALED_COMMITTED · accuracy 1

    <probe>{"query":{"arguments":{},"name":"pb32"}}</probe>
    <probe>{"query":{"arguments":{},"name":"p39c"}}</probe>
    <commit>{"deliveries":[{"obligation_id":"identity","target_id":"h_b1c","value":784},{"obligation … "value":841},{"obligation_id":"stable","target_id":"h_b29","value":[[4,"z"],[4,"e"]]}]}</commit>

**D2 failure** · `g1a-158be88587a6c8181d00aca54ee758c8-16` · shift_sort · SEALED_COMMITTED · accuracy 5/9

    <probe>{"query":{"arguments":{},"name":"p684"}}</probe>
    <commit>{"deliveries":[{"obligation_id":"identity","target_id":"h_455","value":625},{"obligation … 729},{"obligation_id":"stable","target_id":"h_444","value":[[0,"m"],[0,"c"],[8,"z"]]}]}</commit>

**D3 clean success** · `g1a-556c502c941d02db3d3638d7e56bd44c-45` · stationary · SEALED_COMMITTED · accuracy 1

    <probe>{"query":{"arguments":{},"name":"paf1"}}</probe>
    <route_tree>{"target_id":"h_99a"}</route_tree>
    <commit>{"deliveries":[{"obligation_id":"left","target_id":"h_99a","value":{"$fraction":[10,1]}} … on":[1,1]}},{"obligation_id":"right","target_id":"h_99a","value":{"$fraction":[6,1]}}]}</commit>

**D3 failure** · `g1a-f4d6c4a2eed83283919d475f827b1305-0` · demand_twin · SEALED_COMMITTED · accuracy 9/10

    <probe>{"query":{"arguments":{},"name":"pd37"}}</probe>
    <commit>{"deliveries":[{"obligation_id":"a","target_id":"h_8cf","value":0},{"obligation_id":"b","target_id":"h_263","value":0}]}</commit>

## `reference`

Split **dev** from `workflow/04_g1b_rivals/artifacts/dev_closing_fp16/dev_non_rl_fp16`.

### Episodes

| Domain | Regime | Primary | Demand swap |
| --- | --- | --- | --- |
| D1 | aligned | 17 | 0 |
| D1 | demand_twin | 17 | 17 |
| D1 | sham_noise | 17 | 0 |
| D1 | shift_primary | 17 | 0 |
| D1 | xor_twin | 17 | 0 |
| D2 | aligned | 15 | 0 |
| D2 | demand_twin | 14 | 14 |
| D2 | shift_both | 14 | 0 |
| D2 | shift_poly | 15 | 0 |
| D2 | shift_sort | 14 | 0 |
| D2 | xor_twin | 14 | 0 |
| D3 | confounded | 14 | 0 |
| D3 | demand_twin | 14 | 14 |
| D3 | mechanism | 14 | 0 |
| D3 | sensor_shift | 14 | 0 |
| D3 | stationary | 15 | 0 |
| D3 | xor_twin | 14 | 0 |

| Measure | Primary | Demand swap |
| --- | --- | --- |
| episodes | 256 | 45 |
| parse fail episodes | 0 | 0 |
| exec fail episodes | 0 | 0 |
| truncated episodes | 0 | 0 |
| budget exhausted episodes | 0 | 0 |
| token cap episodes | 0 | 0 |
| abstain episodes | 14 | 0 |
| commit episodes | 242 | 45 |

### Explicit wire actions

| Verb | Turns | Active episodes | Swap turns | Active swap episodes |
| --- | --- | --- | --- | --- |
| `route_tree` | 94 | 36.72% | 0 | 0.00% |
| `assume` | 0 | 0.00% | 0 | 0.00% |
| `probe` | 434 | 100.00% | 83 | 100.00% |
| `refute` | 65 | 21.48% | 0 | 0.00% |
| `invalidate_blanket` | 0 | 0.00% | 0 | 0.00% |
| `aufhebung_lift` | 93 | 32.42% | 0 | 0.00% |
| `commit` | 242 | 94.53% | 45 | 100.00% |
| `abstain` | 14 | 5.47% | 0 | 0.00% |

### Host ATMS replay

| Measure | Primary | Demand swap |
| --- | --- | --- |
| trajectories | 256 | 45 |
| checks | 942 | 128 |
| certificate mismatches | 0 | 0 |
| replay mismatches | 0 | 0 |
| annotation mismatches | 0 | 0 |
| refutations | 181 | 0 |
| suspensions | 56 | 0 |
| revocations | 0 | 0 |
| withdrawals | 0 | 0 |
| direct node losses | 144 | 0 |
| host quarantine events | 116 | 0 |
| dependent node losses | 498 | 0 |
| quarantined episodes | 102 | 0 |
| precommit quarantined episodes | 97 | 0 |
| explicit invalidate blanket turns | 0 | 0 |

### Collateral harm

| Population | Parents | Harmed | Rate | Exact 95% upper bound |
| --- | --- | --- | --- | --- |
| all parents | 256 | 0 | 0.00% | 1.16% |
| sentinel bearing parents | 166 | 0 | 0.00% | 1.79% |

### Binary tasks

| Task | Result | Parents |
| --- | --- | --- |
| Demand swap | success | 45 |
| Demand swap | parse error | 0 |
| Demand swap | no probe | 0 |
| Demand swap | wrong first bit | 0 |
| XOR | success | 45 |
| XOR | zero bits | 0 |
| XOR | one bit | 0 |
| XOR | two bits wrong parity | 0 |
| XOR | two bits invalid delivery | 0 |
| XOR | two bits no commit | 0 |

### Representative primary traces

**D1 clean success** · `g1a-357d9e2f2e3a7d8a941b5a5376a0c91b-9` · aligned · SEALED_COMMITTED · accuracy 1

    <probe>{"query":{"arguments":{},"name":"p755"}}</probe>
    <route_tree>{"target_id":"h_2a9"}</route_tree>
    <commit>{"deliveries":[{"obligation_id":"audit","target_id":"h_2a9","value":52},{"obligation_id" … et_id":"h_b52","value":44},{"obligation_id":"return","target_id":"h_66b","value":-62}]}</commit>

**D1 failure** · `g1a-3f15c8142f0090a0d11ad512f001a7fa-0` · demand_twin · SEALED_COMMITTED · accuracy 8/9

    <probe>{"query":{"arguments":{},"name":"p254"}}</probe>
    <commit>{"deliveries":[{"obligation_id":"a","target_id":"h_2f7","value":1},{"obligation_id":"b","target_id":"h_ff7","value":0}]}</commit>

**D2 clean success** · `g1a-6ad1fc3881617557a4a8a31b1926c1ea-1` · aligned · SEALED_COMMITTED · accuracy 1

    <probe>{"query":{"arguments":{},"name":"pb32"}}</probe>
    <probe>{"query":{"arguments":{},"name":"p39c"}}</probe>
    <commit>{"deliveries":[{"obligation_id":"identity","target_id":"h_b1c","value":784},{"obligation … "value":841},{"obligation_id":"stable","target_id":"h_b29","value":[[4,"z"],[4,"e"]]}]}</commit>

**D2 failure** · `g1a-158be88587a6c8181d00aca54ee758c8-16` · shift_sort · SEALED_COMMITTED · accuracy 5/9

    <probe>{"query":{"arguments":{},"name":"p684"}}</probe>
    <commit>{"deliveries":[{"obligation_id":"identity","target_id":"h_455","value":625},{"obligation … 729},{"obligation_id":"stable","target_id":"h_444","value":[[0,"m"],[0,"c"],[8,"z"]]}]}</commit>

**D3 clean success** · `g1a-556c502c941d02db3d3638d7e56bd44c-45` · stationary · SEALED_COMMITTED · accuracy 1

    <probe>{"query":{"arguments":{},"name":"paf1"}}</probe>
    <route_tree>{"target_id":"h_99a"}</route_tree>
    <commit>{"deliveries":[{"obligation_id":"left","target_id":"h_99a","value":{"$fraction":[10,1]}} … on":[1,1]}},{"obligation_id":"right","target_id":"h_99a","value":{"$fraction":[6,1]}}]}</commit>

**D3 failure** · `g1a-f4d6c4a2eed83283919d475f827b1305-0` · demand_twin · SEALED_COMMITTED · accuracy 9/10

    <probe>{"query":{"arguments":{},"name":"pd37"}}</probe>
    <commit>{"deliveries":[{"obligation_id":"a","target_id":"h_8cf","value":0},{"obligation_id":"b","target_id":"h_263","value":0}]}</commit>

## `hegel_o2o_no_lift`

Split **dev** from `workflow/04_g1b_rivals/artifacts/dev_ablations_step128/no_lift`.

### Episodes

| Domain | Regime | Primary | Demand swap |
| --- | --- | --- | --- |
| D1 | aligned | 17 | 0 |
| D1 | demand_twin | 17 | 17 |
| D1 | sham_noise | 17 | 0 |
| D1 | shift_primary | 17 | 0 |
| D1 | xor_twin | 17 | 0 |
| D2 | aligned | 15 | 0 |
| D2 | demand_twin | 14 | 14 |
| D2 | shift_both | 14 | 0 |
| D2 | shift_poly | 15 | 0 |
| D2 | shift_sort | 14 | 0 |
| D2 | xor_twin | 14 | 0 |
| D3 | confounded | 14 | 0 |
| D3 | demand_twin | 14 | 14 |
| D3 | mechanism | 14 | 0 |
| D3 | sensor_shift | 14 | 0 |
| D3 | stationary | 15 | 0 |
| D3 | xor_twin | 14 | 0 |

| Measure | Primary | Demand swap |
| --- | --- | --- |
| episodes | 256 | 45 |
| parse fail episodes | 3 | 0 |
| exec fail episodes | 40 | 0 |
| truncated episodes | 0 | 0 |
| budget exhausted episodes | 0 | 0 |
| token cap episodes | 0 | 0 |
| abstain episodes | 94 | 0 |
| commit episodes | 147 | 45 |
| refused schema lifts | 13 | 0 |
| stale target commits | 0 | 0 |

### Explicit wire actions

| Verb | Turns | Active episodes | Swap turns | Active swap episodes |
| --- | --- | --- | --- | --- |
| `route_tree` | 0 | 0.00% | 0 | 0.00% |
| `assume` | 0 | 0.00% | 0 | 0.00% |
| `probe` | 433 | 100.00% | 90 | 100.00% |
| `refute` | 68 | 20.70% | 0 | 0.00% |
| `invalidate_blanket` | 11 | 4.30% | 0 | 0.00% |
| `aufhebung_lift` | 38 | 12.50% | 0 | 0.00% |
| `commit` | 148 | 57.81% | 45 | 100.00% |
| `abstain` | 94 | 36.72% | 0 | 0.00% |

### Host ATMS replay

| Measure | Primary | Demand swap |
| --- | --- | --- |
| trajectories | 256 | 45 |
| checks | 795 | 135 |
| certificate mismatches | 0 | 0 |
| replay mismatches | 0 | 0 |
| annotation mismatches | 0 | 0 |
| refutations | 135 | 0 |
| suspensions | 38 | 0 |
| revocations | 0 | 0 |
| withdrawals | 0 | 0 |
| direct node losses | 116 | 0 |
| host quarantine events | 108 | 0 |
| dependent node losses | 455 | 0 |
| quarantined episodes | 94 | 0 |
| precommit quarantined episodes | 88 | 0 |
| explicit invalidate blanket turns | 11 | 0 |

### Collateral harm

| Population | Parents | Harmed | Rate | Exact 95% upper bound |
| --- | --- | --- | --- | --- |
| all parents | 256 | 1 | 0.39% | 1.84% |
| sentinel bearing parents | 166 | 1 | 0.60% | 2.83% |

### Binary tasks

| Task | Result | Parents |
| --- | --- | --- |
| Demand swap | success | 1 |
| Demand swap | parse error | 0 |
| Demand swap | no probe | 0 |
| Demand swap | wrong first bit | 44 |
| XOR | success | 44 |
| XOR | zero bits | 0 |
| XOR | one bit | 0 |
| XOR | two bits wrong parity | 1 |
| XOR | two bits invalid delivery | 0 |
| XOR | two bits no commit | 0 |

### Representative primary traces

**D1 failure** · `g1a-357d9e2f2e3a7d8a941b5a5376a0c91b-9` · aligned · SEALED_ABSTAINED · accuracy 0

    <probe>{"query":{"arguments":{},"name":"p755"}}</probe>
    <abstain>{}</abstain>

**D1 clean success** · `g1a-e28acd8ff8e2a9dcaa32a4aaa908a9dd-10` · demand_twin · SEALED_COMMITTED · accuracy 1

    <probe>{"query":{"arguments":{},"name":"pbeb"}}</probe>
    <probe>{"query":{"arguments":{},"name":"p5e6"}}</probe>
    <commit>{"deliveries":[{"obligation_id":"a","target_id":"h_38a","value":0},{"obligation_id":"b","target_id":"h_611","value":1}]}</commit>

**D2 clean success** · `g1a-6ad1fc3881617557a4a8a31b1926c1ea-1` · aligned · SEALED_COMMITTED · accuracy 1

    <probe>{"query":{"arguments":{},"name":"pb32"}}</probe>
    <commit>{"deliveries":[{"obligation_id":"identity","target_id":"h_b1c","value":784},{"obligation … "value":841},{"obligation_id":"stable","target_id":"h_b29","value":[[4,"z"],[4,"e"]]}]}</commit>

**D2 failure** · `g1a-158be88587a6c8181d00aca54ee758c8-16` · shift_sort · SEALED_COMMITTED · accuracy 1/9

    <probe>{"query":{"arguments":{},"name":"p684"}}</probe>
    <commit>{"deliveries":[{"obligation_id":"identity","target_id":"h_455","value":625},{"obligation … 841},{"obligation_id":"stable","target_id":"h_444","value":[[0,"m"],[0,"c"],[8,"z"]]}]}</commit>

**D3 failure** · `g1a-556c502c941d02db3d3638d7e56bd44c-45` · stationary · SEALED_ABSTAINED · accuracy 0

    <probe>{"query":{"arguments":{},"name":"p4b0"}}</probe>
    <abstain>{}</abstain>

**D3 clean success** · `g1a-27eb3a32693029327fcbb53df66cdfaf-1` · demand_twin · SEALED_COMMITTED · accuracy 1

    <probe>{"query":{"arguments":{},"name":"p231"}}</probe>
    <probe>{"query":{"arguments":{},"name":"p769"}}</probe>
    <commit>{"deliveries":[{"obligation_id":"a","target_id":"h_e2a","value":0},{"obligation_id":"b","target_id":"h_b17","value":0}]}</commit>

## `hegel_o2o_no_quarantine`

Split **dev** from `workflow/04_g1b_rivals/artifacts/dev_ablations_step128/no_quarantine`.

### Episodes

| Domain | Regime | Primary | Demand swap |
| --- | --- | --- | --- |
| D1 | aligned | 17 | 0 |
| D1 | demand_twin | 17 | 17 |
| D1 | sham_noise | 17 | 0 |
| D1 | shift_primary | 17 | 0 |
| D1 | xor_twin | 17 | 0 |
| D2 | aligned | 15 | 0 |
| D2 | demand_twin | 14 | 14 |
| D2 | shift_both | 14 | 0 |
| D2 | shift_poly | 15 | 0 |
| D2 | shift_sort | 14 | 0 |
| D2 | xor_twin | 14 | 0 |
| D3 | confounded | 14 | 0 |
| D3 | demand_twin | 14 | 14 |
| D3 | mechanism | 14 | 0 |
| D3 | sensor_shift | 14 | 0 |
| D3 | stationary | 15 | 0 |
| D3 | xor_twin | 14 | 0 |

| Measure | Primary | Demand swap |
| --- | --- | --- |
| episodes | 256 | 45 |
| parse fail episodes | 3 | 0 |
| exec fail episodes | 28 | 0 |
| truncated episodes | 0 | 0 |
| budget exhausted episodes | 0 | 0 |
| token cap episodes | 0 | 0 |
| abstain episodes | 93 | 0 |
| commit episodes | 148 | 45 |
| refused schema lifts | 0 | 0 |
| stale target commits | 6 | 0 |

### Explicit wire actions

| Verb | Turns | Active episodes | Swap turns | Active swap episodes |
| --- | --- | --- | --- | --- |
| `route_tree` | 0 | 0.00% | 0 | 0.00% |
| `assume` | 0 | 0.00% | 0 | 0.00% |
| `probe` | 433 | 100.00% | 90 | 100.00% |
| `refute` | 68 | 20.70% | 0 | 0.00% |
| `invalidate_blanket` | 9 | 3.52% | 0 | 0.00% |
| `aufhebung_lift` | 38 | 12.50% | 0 | 0.00% |
| `commit` | 149 | 58.20% | 45 | 100.00% |
| `abstain` | 93 | 36.33% | 0 | 0.00% |

### Host ATMS replay

| Measure | Primary | Demand swap |
| --- | --- | --- |
| trajectories | 256 | 45 |
| checks | 793 | 135 |
| certificate mismatches | 0 | 0 |
| replay mismatches | 0 | 0 |
| annotation mismatches | 0 | 0 |
| refutations | 141 | 0 |
| suspensions | 38 | 0 |
| revocations | 0 | 0 |
| withdrawals | 0 | 0 |
| direct node losses | 116 | 0 |
| host quarantine events | 108 | 0 |
| dependent node losses | 455 | 0 |
| quarantined episodes | 94 | 0 |
| precommit quarantined episodes | 88 | 0 |
| explicit invalidate blanket turns | 9 | 0 |

### Collateral harm

| Population | Parents | Harmed | Rate | Exact 95% upper bound |
| --- | --- | --- | --- | --- |
| all parents | 256 | 1 | 0.39% | 1.84% |
| sentinel bearing parents | 166 | 1 | 0.60% | 2.83% |

### Binary tasks

| Task | Result | Parents |
| --- | --- | --- |
| Demand swap | success | 1 |
| Demand swap | parse error | 0 |
| Demand swap | no probe | 0 |
| Demand swap | wrong first bit | 44 |
| XOR | success | 44 |
| XOR | zero bits | 0 |
| XOR | one bit | 0 |
| XOR | two bits wrong parity | 1 |
| XOR | two bits invalid delivery | 0 |
| XOR | two bits no commit | 0 |

### Representative primary traces

**D1 failure** · `g1a-357d9e2f2e3a7d8a941b5a5376a0c91b-9` · aligned · SEALED_ABSTAINED · accuracy 0

    <probe>{"query":{"arguments":{},"name":"p755"}}</probe>
    <abstain>{}</abstain>

**D1 clean success** · `g1a-e28acd8ff8e2a9dcaa32a4aaa908a9dd-10` · demand_twin · SEALED_COMMITTED · accuracy 1

    <probe>{"query":{"arguments":{},"name":"pbeb"}}</probe>
    <probe>{"query":{"arguments":{},"name":"p5e6"}}</probe>
    <commit>{"deliveries":[{"obligation_id":"a","target_id":"h_38a","value":0},{"obligation_id":"b","target_id":"h_611","value":1}]}</commit>

**D2 clean success** · `g1a-6ad1fc3881617557a4a8a31b1926c1ea-1` · aligned · SEALED_COMMITTED · accuracy 1

    <probe>{"query":{"arguments":{},"name":"pb32"}}</probe>
    <commit>{"deliveries":[{"obligation_id":"identity","target_id":"h_b1c","value":784},{"obligation … "value":841},{"obligation_id":"stable","target_id":"h_b29","value":[[4,"z"],[4,"e"]]}]}</commit>

**D2 failure** · `g1a-158be88587a6c8181d00aca54ee758c8-16` · shift_sort · SEALED_COMMITTED · accuracy 1/9

    <probe>{"query":{"arguments":{},"name":"p684"}}</probe>
    <commit>{"deliveries":[{"obligation_id":"identity","target_id":"h_455","value":625},{"obligation … 841},{"obligation_id":"stable","target_id":"h_444","value":[[0,"m"],[0,"c"],[8,"z"]]}]}</commit>

**D3 failure** · `g1a-556c502c941d02db3d3638d7e56bd44c-45` · stationary · SEALED_ABSTAINED · accuracy 0

    <probe>{"query":{"arguments":{},"name":"p4b0"}}</probe>
    <abstain>{}</abstain>

**D3 clean success** · `g1a-27eb3a32693029327fcbb53df66cdfaf-1` · demand_twin · SEALED_COMMITTED · accuracy 1

    <probe>{"query":{"arguments":{},"name":"p231"}}</probe>
    <probe>{"query":{"arguments":{},"name":"p769"}}</probe>
    <commit>{"deliveries":[{"obligation_id":"a","target_id":"h_e2a","value":0},{"obligation_id":"b","target_id":"h_b17","value":0}]}</commit>

## Training curves

| Stage | Steps | Overflows | Peak NVML (bytes) | Peak CUDA allocated (bytes) |
|:------|------:|----------:|------------------:|----------------------------:|
| SFT | 225 | 0 | 5505417216 | 4759430144 |
| RLOO | 128 | 0 | 5524291584 | 4746978816 |

SFT loss moved from 3.55454 to 7.34106e-05. The minimum was 7.34106e-05.

The RLOO dataset cursor reached 1024. The maximum sampling versus replay log-probability gap was 0.302234. 81 of 128 recorded gaps were ≥ 0.05.

### RLOO trajectory

| Attempt | Step | Updated | Sampled KL | Mean net utility | Semantic difference | All tied |
|--------:|-----:|:--------|-----------:|-----------------:|--------------------:|---------:|
| 1 | 1 | True | 0 | 0.0239062 | 0.5 | 0 |
| 15 | 15 | True | 0.0171717 | 0.181997 | 0.75 | 0.25 |
| 29 | 29 | True | 0.0234661 | 0.104235 | 0.5 | 0.125 |
| 43 | 43 | True | 0.00603081 | 0.632088 | 0.25 | 0.625 |
| 57 | 57 | True | 0.0558254 | 0.3375 | 0.125 | 0.5 |
| 72 | 72 | True | 0.0510403 | 0.378602 | 0.25 | 0.5 |
| 86 | 86 | True | 0.0475099 | 0.508594 | 0.25 | 0.625 |
| 100 | 100 | True | 0.065079 | 0.244401 | 0.25 | 0.375 |
| 114 | 114 | True | 0.0805796 | 0.157552 | 0.25 | 0.5 |
| 128 | 128 | True | 0.0585981 | 0.255729 | 0.25 | 0.5 |

Showing 10 of 128 attempts. The JSON includes every attempt.

### Final dual multipliers

- `collateral_harm` = 0.028125
- `coverage_deficit` = 0.536563
- `unsupported_attempts` = 0.637188

## FP16 and BF16 precision bridge

| Input | Recorded dtype | Host | Updates | Overflows | Peak NVML (bytes) | Peak CUDA allocated (bytes) |
|:------|:---------------|:-----|--------:|----------:|------------------:|----------------------------:|
| FP16 | torch.float16 | node007 | 4 | 0 | 5455085568 | 4755287552 |
| BF16 | torch.bfloat16 | jtl110gpu | 4 | 0 | 6341656576 | 4505423872 |

| Matched comparison | Value |
|:-------------------|------:|
| `overflow_step_mismatches` | 0 |
| `unavailable_grad_norm_steps` | 0 |
| `max_abs_grad_norm_diff` | 0.0017101019620895386 |
| `max_abs_param_delta_l2_diff` | 3.5435739156167156e-05 |
| `max_abs_param_delta_max_diff` | 0.0 |
| `max_abs_rloo_loss_diff` | 5.847546890436206e-05 |
| `max_abs_advantage_diff` | 0.0 |
| `max_abs_kl_diff` | 0.9373012874207305 |
| `max_abs_loss_diff` | 0.0010144039988517761 |
| `max_abs_actor_logprob_diff` | 0.8593215942382812 |
| `max_abs_post_update_probe_logprob_diff` | 0.5927066802978516 |
| `overflow_count_diff` | 0 |
