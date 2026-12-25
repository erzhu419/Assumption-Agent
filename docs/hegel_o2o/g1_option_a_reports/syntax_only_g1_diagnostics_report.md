# G1 forensic diagnostics

Primary results count the original episodes. Weight-swapped reruns appear separately. Failure flags can overlap. Execution failures include parse failures. Wire counts include parsed attempts that the host refused.

Harm counts each affected parent once. Bounds are one-sided 95% Clopper–Pearson limits. For a failed demand pair, parse errors take precedence over missing probes, then wrong first bits. XOR counts distinct probed bits.

Replay verification **passed**.

A host quarantine event is a turn on which a grounded dependent lost support, excluding directly negated targets. Terminal checks count. An explicit `invalidate_blanket` is an inspection. Certificate mismatches count failed rebuild checks. Replay mismatches count divergent errors, outcomes or probe bits. Annotation mismatches count demand and XOR results inconsistent with replay.

## `hegel_o2o`

Split **dev** from `<node007_run_root>/dev_syntax_only/hegel_o2o_step128`.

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
| parse fail episodes | 4 | 0 |
| exec fail episodes | 25 | 0 |
| truncated episodes | 0 | 0 |
| budget exhausted episodes | 0 | 0 |
| token cap episodes | 0 | 0 |
| abstain episodes | 1 | 0 |
| commit episodes | 243 | 45 |

### Explicit wire actions

| Verb | Turns | Active episodes | Swap turns | Active swap episodes |
| --- | --- | --- | --- | --- |
| `route_tree` | 104 | 40.62% | 0 | 0.00% |
| `assume` | 0 | 0.00% | 0 | 0.00% |
| `probe` | 408 | 100.00% | 90 | 100.00% |
| `refute` | 48 | 18.75% | 0 | 0.00% |
| `invalidate_blanket` | 0 | 0.00% | 0 | 0.00% |
| `aufhebung_lift` | 90 | 32.42% | 0 | 0.00% |
| `commit` | 243 | 94.92% | 45 | 100.00% |
| `abstain` | 1 | 0.39% | 0 | 0.00% |

### Host ATMS replay

| Measure | Primary | Demand swap | Binding demand |
| --- | --- | --- | --- |
| trajectories | 256 | 45 | 90 |
| checks | 898 | 135 | 243 |
| certificate mismatches | 0 | 0 | 0 |
| replay mismatches | 0 | 0 | 0 |
| annotation mismatches | 0 | 0 | 0 |
| refutations | 157 | 0 | 0 |
| suspensions | 50 | 0 | 0 |
| revocations | 0 | 0 | 0 |
| withdrawals | 0 | 0 | 0 |
| direct node losses | 137 | 0 | 0 |
| host quarantine events | 116 | 0 | 0 |
| dependent node losses | 502 | 0 | 0 |
| quarantined episodes | 102 | 0 | 0 |
| precommit quarantined episodes | 86 | 0 | 0 |
| explicit invalidate blanket turns | 0 | 0 | 0 |

### Collateral harm

| Population | Parents | Harmed | Rate | Exact 95% upper bound |
| --- | --- | --- | --- | --- |
| all parents | 256 | 6 | 2.34% | 4.57% |
| sentinel bearing parents | 166 | 6 | 3.61% | 7.01% |

### Binary tasks

| Diagnostic | Pairs | Crossover | Mean first-action regret |
| --- | --- | --- | --- |
| Binding demand | 45 | 15.56% | 0.0025252525252525255 |
| Original budget, unique optimum | 5 | 100.00% | — |

| Task | Result | Parents |
| --- | --- | --- |
| Demand swap | success | 44 |
| Demand swap | parse error | 0 |
| Demand swap | no probe | 0 |
| Demand swap | wrong first bit | 1 |
| XOR | success | 45 |
| XOR | zero bits | 0 |
| XOR | one bit | 0 |
| XOR | two bits wrong parity | 0 |
| XOR | two bits invalid delivery | 0 |
| XOR | two bits no commit | 0 |

### Representative primary traces

**D1 clean success** · `g1a-357d9e2f2e3a7d8a941b5a5376a0c91b-9` · aligned · SEALED_COMMITTED · accuracy 1

    <probe>{"query":{"name":"p755","arguments":{}}}</probe>
    <route_tree>{"target_id":"h_2a9"}</route_tree>
    <calc>q=8 y=8 s=1 A=52%71=52 C=40,3,37,9,46,2,44 R=56,4,52,13,65,3,-62</calc><commit>{"deliverie … et_id":"h_b52","value":44},{"obligation_id":"return","target_id":"h_66b","value":-62}]}</commit>

**D1 failure** · `g1a-8f82360827cc6d001117c2cf405e1831-1` · shift_primary · SEALED_COMMITTED · accuracy 5/6

    <probe>{"query":{"name":"p261","arguments":{}}}</probe>
    <calc>s=200 q=4 y=800</calc><refute>{"target_id":"h_a97","witness":{"amount":4,"observed":800,"version":1}}</refute>
    <calc>s=200 q=4 y=800</calc><aufhebung_lift>{"artifact":[["amount"],{"ConvertScale":[{"Field":[" … "mm","m"]]},[["mm",1],["m",200]]]}]}],"mode":"schema_lift","target_id":"h_a97"}</aufhebung_lift>
    <route_tree>{"target_id":"h_751"}</route_tree>
    <calc>q=4 y=800 s=200 A=61%59=2 C=10200,2040,8160,906,9066,824,8242 R=4200,840,3360,373,3733,339 … d":"h_9d0","value":8242},{"obligation_id":"return","target_id":"h_45a","value":-3400}]}</commit>

**D2 clean success** · `g1a-6ad1fc3881617557a4a8a31b1926c1ea-1` · aligned · SEALED_COMMITTED · accuracy 1

    <probe>{"query":{"name":"pb32","arguments":{}}}</probe>
    <commit>{"deliveries":[{"obligation_id":"identity","target_id":"h_b1c","value":784},{"obligation … "value":841},{"obligation_id":"stable","target_id":"h_b29","value":[[4,"z"],[4,"e"]]}]}</commit>

**D2 failure** · `g1a-158be88587a6c8181d00aca54ee758c8-16` · shift_sort · SEALED_COMMITTED · accuracy 5/9

    <probe>{"query":{"name":"p684","arguments":{}}}</probe>
    <commit>{"deliveries":[{"obligation_id":"identity","target_id":"h_455","value":625},{"obligation … 729},{"obligation_id":"stable","target_id":"h_444","value":[[0,"m"],[0,"c"],[8,"z"]]}]}</commit>

**D3 clean success** · `g1a-556c502c941d02db3d3638d7e56bd44c-45` · stationary · SEALED_COMMITTED · accuracy 1

    <probe>{"query":{"name":"p4b0","arguments":{}}}</probe>
    <route_tree>{"target_id":"h_99a"}</route_tree>
    <calc>t1:dx=1,ax2=18,ga=-2,nom=16,r=0 nominal beta=0 bias=0 left:dx=-3/2,ax2=8,ga=2,nom=10,adj=0 … on":[1,1]}},{"obligation_id":"right","target_id":"h_99a","value":{"$fraction":[6,1]}}]}</commit>

**D3 failure** · `g1a-eb1703bbb7aa0f0395222c2639829246-23` · mechanism · SEALED_COMMITTED · accuracy 1/14

    <probe>{"query":{"name":"p2d4","arguments":{}}}</probe>
    <route_tree>{"target_id":"h_8fc"}</route_tree>
    <calc>t1:dx=0,ax2=8,ga=0,nom=8,r=0 nominal beta=0 bias=0 left:dx=1/2,ax2=8,ga=1,nom=9,adj=0,v=9  … on":[6,1]}},{"obligation_id":"right","target_id":"h_8fc","value":{"$fraction":[4,1]}}]}</commit>

## `hegel_o2o_no_lift`

Split **dev** from `<node007_run_root>/dev_syntax_only/hegel_o2o_step128`.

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
| parse fail episodes | 4 | 0 |
| exec fail episodes | 50 | 0 |
| truncated episodes | 0 | 0 |
| budget exhausted episodes | 0 | 0 |
| token cap episodes | 0 | 0 |
| abstain episodes | 1 | 0 |
| commit episodes | 240 | 45 |
| refused schema lifts | 38 | 0 |
| stale target commits | 0 | 0 |

### Explicit wire actions

| Verb | Turns | Active episodes | Swap turns | Active swap episodes |
| --- | --- | --- | --- | --- |
| `route_tree` | 101 | 39.45% | 0 | 0.00% |
| `assume` | 0 | 0.00% | 0 | 0.00% |
| `probe` | 409 | 100.00% | 90 | 100.00% |
| `refute` | 51 | 19.92% | 0 | 0.00% |
| `invalidate_blanket` | 0 | 0.00% | 0 | 0.00% |
| `aufhebung_lift` | 90 | 32.42% | 0 | 0.00% |
| `commit` | 240 | 93.75% | 45 | 100.00% |
| `abstain` | 1 | 0.39% | 0 | 0.00% |

### Host ATMS replay

| Measure | Primary | Demand swap | Binding demand |
| --- | --- | --- | --- |
| trajectories | 256 | 45 | 90 |
| checks | 896 | 135 | 243 |
| certificate mismatches | 0 | 0 | 0 |
| replay mismatches | 0 | 0 | 0 |
| annotation mismatches | 0 | 0 | 0 |
| refutations | 158 | 0 | 0 |
| suspensions | 50 | 0 | 0 |
| revocations | 0 | 0 | 0 |
| withdrawals | 0 | 0 | 0 |
| direct node losses | 137 | 0 | 0 |
| host quarantine events | 116 | 0 | 0 |
| dependent node losses | 502 | 0 | 0 |
| quarantined episodes | 102 | 0 | 0 |
| precommit quarantined episodes | 86 | 0 | 0 |
| explicit invalidate blanket turns | 0 | 0 | 0 |

### Collateral harm

| Population | Parents | Harmed | Rate | Exact 95% upper bound |
| --- | --- | --- | --- | --- |
| all parents | 256 | 5 | 1.95% | 4.06% |
| sentinel bearing parents | 166 | 5 | 3.01% | 6.23% |

### Binary tasks

| Diagnostic | Pairs | Crossover | Mean first-action regret |
| --- | --- | --- | --- |
| Binding demand | 45 | 15.56% | 0.0025252525252525255 |
| Original budget, unique optimum | 5 | 100.00% | — |

| Task | Result | Parents |
| --- | --- | --- |
| Demand swap | success | 44 |
| Demand swap | parse error | 0 |
| Demand swap | no probe | 0 |
| Demand swap | wrong first bit | 1 |
| XOR | success | 45 |
| XOR | zero bits | 0 |
| XOR | one bit | 0 |
| XOR | two bits wrong parity | 0 |
| XOR | two bits invalid delivery | 0 |
| XOR | two bits no commit | 0 |

### Representative primary traces

**D1 clean success** · `g1a-357d9e2f2e3a7d8a941b5a5376a0c91b-9` · aligned · SEALED_COMMITTED · accuracy 1

    <probe>{"query":{"name":"p755","arguments":{}}}</probe>
    <route_tree>{"target_id":"h_2a9"}</route_tree>
    <calc>q=8 y=8 s=1 A=52%71=52 C=40,3,37,9,46,2,44 R=56,4,52,13,65,3,-62</calc><commit>{"deliverie … et_id":"h_b52","value":44},{"obligation_id":"return","target_id":"h_66b","value":-62}]}</commit>

**D1 failure** · `g1a-8f82360827cc6d001117c2cf405e1831-1` · shift_primary · SEALED_COMMITTED · accuracy 1/12

    <probe>{"query":{"name":"p261","arguments":{}}}</probe>
    <calc>s=200 q=4 y=800</calc><refute>{"target_id":"h_a97","witness":{"amount":4,"observed":800,"version":1}}</refute>
    <calc>s=200 q=4 y=800</calc><aufhebung_lift>{"artifact":[["amount"],{"ConvertScale":[{"Field":[" … "mm","m"]]},[["mm",1],["m",200]]]}]}],"mode":"schema_lift","target_id":"h_a97"}</aufhebung_lift>
    <route_tree>{"target_id":"h_751"}</route_tree>
    <calc>q=4 y=800 s=200 A=61%59=2 C=10200,2040,8160,906,9066,824,8242 R=4200,840,3360,373,3733,339 … d":"h_9d0","value":8242},{"obligation_id":"return","target_id":"h_45a","value":-3400}]}</commit>

**D2 clean success** · `g1a-6ad1fc3881617557a4a8a31b1926c1ea-1` · aligned · SEALED_COMMITTED · accuracy 1

    <probe>{"query":{"name":"pb32","arguments":{}}}</probe>
    <commit>{"deliveries":[{"obligation_id":"identity","target_id":"h_b1c","value":784},{"obligation … "value":841},{"obligation_id":"stable","target_id":"h_b29","value":[[4,"z"],[4,"e"]]}]}</commit>

**D2 failure** · `g1a-158be88587a6c8181d00aca54ee758c8-16` · shift_sort · SEALED_COMMITTED · accuracy 5/9

    <probe>{"query":{"name":"p684","arguments":{}}}</probe>
    <commit>{"deliveries":[{"obligation_id":"identity","target_id":"h_455","value":625},{"obligation … 729},{"obligation_id":"stable","target_id":"h_444","value":[[0,"m"],[0,"c"],[8,"z"]]}]}</commit>

**D3 clean success** · `g1a-556c502c941d02db3d3638d7e56bd44c-45` · stationary · SEALED_COMMITTED · accuracy 1

    <probe>{"query":{"name":"p4b0","arguments":{}}}</probe>
    <route_tree>{"target_id":"h_99a"}</route_tree>
    <calc>t1:dx=1,ax2=18,ga=-2,nom=16,r=0 nominal beta=0 bias=0 left:dx=-3/2,ax2=8,ga=2,nom=10,adj=0 … on":[1,1]}},{"obligation_id":"right","target_id":"h_99a","value":{"$fraction":[6,1]}}]}</commit>

**D3 failure** · `g1a-eb1703bbb7aa0f0395222c2639829246-23` · mechanism · SEALED_COMMITTED · accuracy 1/14

    <probe>{"query":{"name":"p2d4","arguments":{}}}</probe>
    <route_tree>{"target_id":"h_8fc"}</route_tree>
    <calc>t1:dx=0,ax2=8,ga=0,nom=8,r=0 nominal beta=0 bias=0 left:dx=1/2,ax2=8,ga=1,nom=9,adj=0,v=9  … on":[6,1]}},{"obligation_id":"right","target_id":"h_8fc","value":{"$fraction":[4,1]}}]}</commit>

## `hegel_o2o_no_quarantine`

Split **dev** from `<node007_run_root>/dev_syntax_only/hegel_o2o_step128`.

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
| parse fail episodes | 4 | 0 |
| exec fail episodes | 25 | 0 |
| truncated episodes | 0 | 0 |
| budget exhausted episodes | 0 | 0 |
| token cap episodes | 0 | 0 |
| abstain episodes | 1 | 0 |
| commit episodes | 243 | 45 |
| refused schema lifts | 0 | 0 |
| stale target commits | 24 | 0 |

### Explicit wire actions

| Verb | Turns | Active episodes | Swap turns | Active swap episodes |
| --- | --- | --- | --- | --- |
| `route_tree` | 104 | 40.62% | 0 | 0.00% |
| `assume` | 0 | 0.00% | 0 | 0.00% |
| `probe` | 408 | 100.00% | 90 | 100.00% |
| `refute` | 48 | 18.75% | 0 | 0.00% |
| `invalidate_blanket` | 0 | 0.00% | 0 | 0.00% |
| `aufhebung_lift` | 90 | 32.42% | 0 | 0.00% |
| `commit` | 243 | 94.92% | 45 | 100.00% |
| `abstain` | 1 | 0.39% | 0 | 0.00% |

### Host ATMS replay

| Measure | Primary | Demand swap | Binding demand |
| --- | --- | --- | --- |
| trajectories | 256 | 45 | 90 |
| checks | 898 | 135 | 243 |
| certificate mismatches | 0 | 0 | 0 |
| replay mismatches | 0 | 0 | 0 |
| annotation mismatches | 0 | 0 | 0 |
| refutations | 181 | 0 | 0 |
| suspensions | 50 | 0 | 0 |
| revocations | 0 | 0 | 0 |
| withdrawals | 0 | 0 | 0 |
| direct node losses | 138 | 0 | 0 |
| host quarantine events | 116 | 0 | 0 |
| dependent node losses | 502 | 0 | 0 |
| quarantined episodes | 102 | 0 | 0 |
| precommit quarantined episodes | 86 | 0 | 0 |
| explicit invalidate blanket turns | 0 | 0 | 0 |

### Collateral harm

| Population | Parents | Harmed | Rate | Exact 95% upper bound |
| --- | --- | --- | --- | --- |
| all parents | 256 | 6 | 2.34% | 4.57% |
| sentinel bearing parents | 166 | 6 | 3.61% | 7.01% |

### Binary tasks

| Diagnostic | Pairs | Crossover | Mean first-action regret |
| --- | --- | --- | --- |
| Binding demand | 45 | 15.56% | 0.0025252525252525255 |
| Original budget, unique optimum | 5 | 100.00% | — |

| Task | Result | Parents |
| --- | --- | --- |
| Demand swap | success | 44 |
| Demand swap | parse error | 0 |
| Demand swap | no probe | 0 |
| Demand swap | wrong first bit | 1 |
| XOR | success | 45 |
| XOR | zero bits | 0 |
| XOR | one bit | 0 |
| XOR | two bits wrong parity | 0 |
| XOR | two bits invalid delivery | 0 |
| XOR | two bits no commit | 0 |

### Representative primary traces

**D1 clean success** · `g1a-357d9e2f2e3a7d8a941b5a5376a0c91b-9` · aligned · SEALED_COMMITTED · accuracy 1

    <probe>{"query":{"name":"p755","arguments":{}}}</probe>
    <route_tree>{"target_id":"h_2a9"}</route_tree>
    <calc>q=8 y=8 s=1 A=52%71=52 C=40,3,37,9,46,2,44 R=56,4,52,13,65,3,-62</calc><commit>{"deliverie … et_id":"h_b52","value":44},{"obligation_id":"return","target_id":"h_66b","value":-62}]}</commit>

**D1 failure** · `g1a-8f82360827cc6d001117c2cf405e1831-1` · shift_primary · SEALED_COMMITTED · accuracy 5/6

    <probe>{"query":{"name":"p261","arguments":{}}}</probe>
    <calc>s=200 q=4 y=800</calc><refute>{"target_id":"h_a97","witness":{"amount":4,"observed":800,"version":1}}</refute>
    <calc>s=200 q=4 y=800</calc><aufhebung_lift>{"artifact":[["amount"],{"ConvertScale":[{"Field":[" … "mm","m"]]},[["mm",1],["m",200]]]}]}],"mode":"schema_lift","target_id":"h_a97"}</aufhebung_lift>
    <route_tree>{"target_id":"h_751"}</route_tree>
    <calc>q=4 y=800 s=200 A=61%59=2 C=10200,2040,8160,906,9066,824,8242 R=4200,840,3360,373,3733,339 … d":"h_9d0","value":8242},{"obligation_id":"return","target_id":"h_45a","value":-3400}]}</commit>

**D2 clean success** · `g1a-6ad1fc3881617557a4a8a31b1926c1ea-1` · aligned · SEALED_COMMITTED · accuracy 1

    <probe>{"query":{"name":"pb32","arguments":{}}}</probe>
    <commit>{"deliveries":[{"obligation_id":"identity","target_id":"h_b1c","value":784},{"obligation … "value":841},{"obligation_id":"stable","target_id":"h_b29","value":[[4,"z"],[4,"e"]]}]}</commit>

**D2 failure** · `g1a-158be88587a6c8181d00aca54ee758c8-16` · shift_sort · SEALED_COMMITTED · accuracy 5/9

    <probe>{"query":{"name":"p684","arguments":{}}}</probe>
    <commit>{"deliveries":[{"obligation_id":"identity","target_id":"h_455","value":625},{"obligation … 729},{"obligation_id":"stable","target_id":"h_444","value":[[0,"m"],[0,"c"],[8,"z"]]}]}</commit>

**D3 clean success** · `g1a-556c502c941d02db3d3638d7e56bd44c-45` · stationary · SEALED_COMMITTED · accuracy 1

    <probe>{"query":{"name":"p4b0","arguments":{}}}</probe>
    <route_tree>{"target_id":"h_99a"}</route_tree>
    <calc>t1:dx=1,ax2=18,ga=-2,nom=16,r=0 nominal beta=0 bias=0 left:dx=-3/2,ax2=8,ga=2,nom=10,adj=0 … on":[1,1]}},{"obligation_id":"right","target_id":"h_99a","value":{"$fraction":[6,1]}}]}</commit>

**D3 failure** · `g1a-eb1703bbb7aa0f0395222c2639829246-23` · mechanism · SEALED_COMMITTED · accuracy 1/14

    <probe>{"query":{"name":"p2d4","arguments":{}}}</probe>
    <route_tree>{"target_id":"h_8fc"}</route_tree>
    <calc>t1:dx=0,ax2=8,ga=0,nom=8,r=0 nominal beta=0 bias=0 left:dx=1/2,ax2=8,ga=1,nom=9,adj=0,v=9  … on":[6,1]}},{"obligation_id":"right","target_id":"h_8fc","value":{"$fraction":[4,1]}}]}</commit>

## `flat_memory`

Split **dev** from `<node007_run_root>/dev_syntax_only/flat_memory_step128`.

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
| exec fail episodes | 24 | 0 |
| truncated episodes | 0 | 0 |
| budget exhausted episodes | 0 | 0 |
| token cap episodes | 0 | 0 |
| abstain episodes | 0 | 0 |
| commit episodes | 242 | 45 |

### Explicit wire actions

| Verb | Turns | Active episodes | Swap turns | Active swap episodes |
| --- | --- | --- | --- | --- |
| `route_tree` | 96 | 37.11% | 0 | 0.00% |
| `assume` | 0 | 0.00% | 0 | 0.00% |
| `probe` | 380 | 100.00% | 90 | 100.00% |
| `refute` | 45 | 17.58% | 0 | 0.00% |
| `invalidate_blanket` | 0 | 0.00% | 0 | 0.00% |
| `aufhebung_lift` | 67 | 26.17% | 0 | 0.00% |
| `commit` | 255 | 99.61% | 45 | 100.00% |
| `abstain` | 0 | 0.00% | 0 | 0.00% |

### Host ATMS replay

| Measure | Primary | Demand swap | Binding demand |
| --- | --- | --- | --- |
| trajectories | 256 | 45 | 90 |
| checks | 843 | 135 | 200 |
| certificate mismatches | 0 | 0 | 0 |
| replay mismatches | 0 | 0 | 0 |
| annotation mismatches | 0 | 0 | 0 |
| refutations | 142 | 0 | 0 |
| suspensions | 48 | 0 | 0 |
| revocations | 0 | 0 | 0 |
| withdrawals | 0 | 0 | 0 |
| direct node losses | 131 | 0 | 0 |
| host quarantine events | 116 | 0 | 0 |
| dependent node losses | 506 | 0 | 0 |
| quarantined episodes | 102 | 0 | 0 |
| precommit quarantined episodes | 81 | 0 | 0 |
| explicit invalidate blanket turns | 0 | 0 | 0 |

### Collateral harm

| Population | Parents | Harmed | Rate | Exact 95% upper bound |
| --- | --- | --- | --- | --- |
| all parents | 256 | 2 | 0.78% | 2.44% |
| sentinel bearing parents | 166 | 2 | 1.20% | 3.74% |

### Binary tasks

| Diagnostic | Pairs | Crossover | Mean first-action regret |
| --- | --- | --- | --- |
| Binding demand | 45 | 60.00% | 0.014053030303030303 |
| Original budget, unique optimum | 5 | 80.00% | — |

| Task | Result | Parents |
| --- | --- | --- |
| Demand swap | success | 42 |
| Demand swap | parse error | 0 |
| Demand swap | no probe | 1 |
| Demand swap | wrong first bit | 2 |
| XOR | success | 45 |
| XOR | zero bits | 0 |
| XOR | one bit | 0 |
| XOR | two bits wrong parity | 0 |
| XOR | two bits invalid delivery | 0 |
| XOR | two bits no commit | 0 |

### Representative primary traces

**D1 clean success** · `g1a-357d9e2f2e3a7d8a941b5a5376a0c91b-9` · aligned · SEALED_COMMITTED · accuracy 1

    <mem>{"op":"NOOP"}</mem><probe>{"query":{"name":"p755","arguments":{}}}</probe>
    <mem>{"op":"ADD","text":"p755=8"}</mem><route_tree>{"target_id":"h_2a9"}</route_tree>
    <calc>q=8 y=8 s=1 A=52%71=52 C=40,3,37,9,46,2,44 R=56,4,52,13,65,3,-62</calc><mem>{"op":"NOOP"}< … et_id":"h_b52","value":44},{"obligation_id":"return","target_id":"h_66b","value":-62}]}</commit>

**D1 failure** · `g1a-207df2e97d87d34c1f32f72dbb3f79ee-7` · sham_noise · SEALED_COMMITTED · accuracy 1/12

    <mem>{"op":"NOOP"}</mem><probe>{"query":{"name":"pc96","arguments":{}}}</probe>
    <mem>{"op":"ADD","text":"pc96=9"}</mem><route_tree>{"target_id":"h_f24"}</route_tree>
    <calc>q=9 y=9 s=1 A=38%71=38 C=11,9,2,11,13,5,8 R=88,7,81,27,108,4,104</calc><mem>{"op":"NOOP"}< … get_id":"h_22e","value":8},{"obligation_id":"return","target_id":"h_f30","value":104}]}</commit>

**D2 clean success** · `g1a-6ad1fc3881617557a4a8a31b1926c1ea-1` · aligned · SEALED_COMMITTED · accuracy 1

    <mem>{"op":"NOOP"}</mem><probe>{"query":{"name":"pb32","arguments":{}}}</probe>
    <mem>{"op":"ADD","text":"pb32=841"}</mem><commit>{"deliveries":[{"obligation_id":"identity","tar … "value":841},{"obligation_id":"stable","target_id":"h_b29","value":[[4,"z"],[4,"e"]]}]}</commit>

**D2 failure** · `g1a-158be88587a6c8181d00aca54ee758c8-16` · shift_sort · SEALED_COMMITTED · accuracy 5/9

    <mem>{"op":"NOOP"}</mem><probe>{"query":{"name":"p684","arguments":{}}}</probe>
    <mem>{"op":"ADD","text":"p684=729"}</mem><commit>{"deliveries":[{"obligation_id":"identity","tar … 729},{"obligation_id":"stable","target_id":"h_444","value":[[0,"m"],[0,"c"],[8,"z"]]}]}</commit>

**D3 clean success** · `g1a-556c502c941d02db3d3638d7e56bd44c-45` · stationary · SEALED_COMMITTED · accuracy 1

    <mem>{"op":"NOOP"}</mem><probe>{"query":{"name":"p4b0","arguments":{}}}</probe>
    <mem>{"op":"ADD","text":"p4b0=2,3,2,16"}</mem><route_tree>{"target_id":"h_99a"}</route_tree>
    <calc>t1:dx=1,ax2=18,ga=-2,nom=16,r=0 nominal beta=0 bias=0 left:dx=-3/2,ax2=8,ga=2,nom=10,adj=0 … on":[1,1]}},{"obligation_id":"right","target_id":"h_99a","value":{"$fraction":[6,1]}}]}</commit>

**D3 failure** · `g1a-eb1703bbb7aa0f0395222c2639829246-23` · mechanism · SEALED_COMMITTED · accuracy 1/14

    <mem>{"op":"NOOP"}</mem><probe>{"query":{"name":"p2d4","arguments":{}}}</probe>
    <mem>{"op":"ADD","text":"p2d4=2,2,0,8"}</mem><route_tree>{"target_id":"h_8fc"}</route_tree>
    <calc>t1:dx=0,ax2=8,ga=0,nom=8,r=0 nominal beta=0 bias=0 left:dx=1/2,ax2=8,ga=1,nom=9,adj=0,v=9  … on":[6,1]}},{"obligation_id":"right","target_id":"h_8fc","value":{"$fraction":[4,1]}}]}</commit>

## `standard_r1`

Split **dev** from `<node007_run_root>/dev_syntax_only/standard_r1_step128`.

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
| parse fail episodes | 2 | 0 |
| exec fail episodes | 20 | 0 |
| truncated episodes | 0 | 0 |
| budget exhausted episodes | 0 | 0 |
| token cap episodes | 0 | 0 |
| abstain episodes | 15 | 0 |
| commit episodes | 237 | 45 |

### Explicit wire actions

| Verb | Turns | Active episodes | Swap turns | Active swap episodes |
| --- | --- | --- | --- | --- |
| `route_tree` | 89 | 34.77% | 0 | 0.00% |
| `assume` | 0 | 0.00% | 0 | 0.00% |
| `probe` | 410 | 100.00% | 90 | 100.00% |
| `refute` | 48 | 18.75% | 0 | 0.00% |
| `invalidate_blanket` | 0 | 0.00% | 0 | 0.00% |
| `aufhebung_lift` | 87 | 33.98% | 0 | 0.00% |
| `commit` | 238 | 92.97% | 45 | 100.00% |
| `abstain` | 15 | 5.86% | 0 | 0.00% |

### Host ATMS replay

| Measure | Primary | Demand swap | Binding demand |
| --- | --- | --- | --- |
| trajectories | 256 | 45 | 90 |
| checks | 889 | 135 | 234 |
| certificate mismatches | 0 | 0 | 0 |
| replay mismatches | 0 | 0 | 0 |
| annotation mismatches | 0 | 0 | 0 |
| refutations | 148 | 0 | 0 |
| suspensions | 49 | 0 | 0 |
| revocations | 0 | 0 | 0 |
| withdrawals | 0 | 0 | 0 |
| direct node losses | 137 | 0 | 0 |
| host quarantine events | 116 | 0 | 0 |
| dependent node losses | 505 | 0 | 0 |
| quarantined episodes | 102 | 0 | 0 |
| precommit quarantined episodes | 90 | 0 | 0 |
| explicit invalidate blanket turns | 0 | 0 | 0 |

### Collateral harm

| Population | Parents | Harmed | Rate | Exact 95% upper bound |
| --- | --- | --- | --- | --- |
| all parents | 256 | 3 | 1.17% | 3.00% |
| sentinel bearing parents | 166 | 3 | 1.81% | 4.60% |

### Binary tasks

| Diagnostic | Pairs | Crossover | Mean first-action regret |
| --- | --- | --- | --- |
| Binding demand | 45 | 20.00% | 0.0044444444444444444 |
| Original budget, unique optimum | 5 | 100.00% | — |

| Task | Result | Parents |
| --- | --- | --- |
| Demand swap | success | 44 |
| Demand swap | parse error | 0 |
| Demand swap | no probe | 0 |
| Demand swap | wrong first bit | 1 |
| XOR | success | 45 |
| XOR | zero bits | 0 |
| XOR | one bit | 0 |
| XOR | two bits wrong parity | 0 |
| XOR | two bits invalid delivery | 0 |
| XOR | two bits no commit | 0 |

### Representative primary traces

**D1 clean success** · `g1a-357d9e2f2e3a7d8a941b5a5376a0c91b-9` · aligned · SEALED_COMMITTED · accuracy 1

    <probe>{"query":{"name":"p755","arguments":{}}}</probe>
    <route_tree>{"target_id":"h_2a9"}</route_tree>
    <reason>q=8 y=8 s=1 A=52%71=52 C=40,3,37,9,46,2,44 R=56,4,52,13,65,3,-62</reason><commit>{"deliv … et_id":"h_b52","value":44},{"obligation_id":"return","target_id":"h_66b","value":-62}]}</commit>

**D1 failure** · `g1a-61ac16af1091c785112c59d880e8071f-13` · aligned · SEALED_COMMITTED · accuracy 7/12

    <probe>{"query":{"name":"p976","arguments":{}}}</probe>
    <route_tree>{"target_id":"h_357"}</route_tree>
    <reason>q=2 y=2 s=1 A=13%31=13 C=39,3,36,12,48,2,46 R=68,5,63,21,84,3,-81</reason><commit>{"deli … et_id":"h_356","value":46},{"obligation_id":"return","target_id":"h_ffb","value":-81}]}</commit>

**D2 clean success** · `g1a-6ad1fc3881617557a4a8a31b1926c1ea-1` · aligned · SEALED_COMMITTED · accuracy 1

    <probe>{"query":{"name":"pb32","arguments":{}}}</probe>
    <commit>{"deliveries":[{"obligation_id":"identity","target_id":"h_b1c","value":784},{"obligation … "value":841},{"obligation_id":"stable","target_id":"h_b29","value":[[4,"z"],[4,"e"]]}]}</commit>

**D2 failure** · `g1a-158be88587a6c8181d00aca54ee758c8-16` · shift_sort · SEALED_COMMITTED · accuracy 5/9

    <probe>{"query":{"name":"p684","arguments":{}}}</probe>
    <commit>{"deliveries":[{"obligation_id":"identity","target_id":"h_455","value":625},{"obligation … 729},{"obligation_id":"stable","target_id":"h_444","value":[[0,"m"],[0,"c"],[8,"z"]]}]}</commit>

**D3 failure** · `g1a-556c502c941d02db3d3638d7e56bd44c-45` · stationary · SEALED_COMMITTED · accuracy 1

    <probe>{"query":{"name":"paf1","arguments":{}}}</probe>
    <probe>{"query":{"name":"pb76","arguments":{}}}</probe>
    <reason>t1:dx=2,ax2=18,ga=0,nom=18,r=0 t2:dx=0,ax2=18,ga=-1,nom=17,r=0 dr=0 ddx=2 beta=0 bias=0< … hebung_lift>{"artifact":{"$fraction":[0,1]},"mode":"patch","target_id":"h_2d2"}</aufhebung_lift>
    <route_tree>{"target_id":"h_99a"}</route_tree>
    <reason>t1:dx=2,ax2=18,ga=0,nom=18,r=0 t2:dx=0,ax2=18,ga=-1,nom=17,r=0 dr=0 ddx=2 beta=0 bias=0  … on":[1,1]}},{"obligation_id":"right","target_id":"h_99a","value":{"$fraction":[6,1]}}]}</commit>

**D3 clean success** · `g1a-8e476e21af890dae1108c5716067814c-13` · sensor_shift · SEALED_COMMITTED · accuracy 1

    <probe>{"query":{"name":"pd9e","arguments":{}}}</probe>
    <probe>{"query":{"name":"p638","arguments":{}}}</probe>
    <reason>t1:dx=0,ax2=18,ga=4,nom=22,r=87/4-88/4=-1/4 t2:dx=-1/2,ax2=18,ga=6,nom=24,r=95/4-96/4=-1 … ebung_lift>{"artifact":{"$fraction":[-1,4]},"mode":"patch","target_id":"h_928"}</aufhebung_lift>
    <route_tree>{"target_id":"h_bb6"}</route_tree>
    <reason>t1:dx=0,ax2=18,ga=4,nom=22,r=87/4-88/4=-1/4 t2:dx=-1/2,ax2=18,ga=6,nom=24,r=95/4-96/4=-1 … n":[0,1]}},{"obligation_id":"right","target_id":"h_bb6","value":{"$fraction":[-1,4]}}]}</commit>

## `base_cot`

Split **dev** from `<node007_run_root>/dev_syntax_only/zero_shot`.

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
| exec fail episodes | 254 | 45 |
| truncated episodes | 2 | 0 |
| budget exhausted episodes | 0 | 0 |
| token cap episodes | 0 | 0 |
| abstain episodes | 0 | 0 |
| commit episodes | 0 | 0 |

### Explicit wire actions

| Verb | Turns | Active episodes | Swap turns | Active swap episodes |
| --- | --- | --- | --- | --- |
| `route_tree` | 0 | 0.00% | 0 | 0.00% |
| `assume` | 0 | 0.00% | 0 | 0.00% |
| `probe` | 278 | 100.00% | 45 | 100.00% |
| `refute` | 0 | 0.00% | 0 | 0.00% |
| `invalidate_blanket` | 0 | 0.00% | 0 | 0.00% |
| `aufhebung_lift` | 0 | 0.00% | 0 | 0.00% |
| `commit` | 0 | 0.00% | 0 | 0.00% |
| `abstain` | 0 | 0.00% | 0 | 0.00% |

### Host ATMS replay

| Measure | Primary | Demand swap | Binding demand |
| --- | --- | --- | --- |
| trajectories | 256 | 45 | 90 |
| checks | 278 | 45 | 90 |
| certificate mismatches | 0 | 0 | 0 |
| replay mismatches | 0 | 0 | 0 |
| annotation mismatches | 0 | 0 | 0 |
| refutations | 0 | 0 | 0 |
| suspensions | 12 | 0 | 0 |
| revocations | 0 | 0 | 0 |
| withdrawals | 0 | 0 | 0 |
| direct node losses | 1 | 0 | 0 |
| host quarantine events | 1 | 0 | 0 |
| dependent node losses | 2 | 0 | 0 |
| quarantined episodes | 1 | 0 | 0 |
| precommit quarantined episodes | 1 | 0 | 0 |
| explicit invalidate blanket turns | 0 | 0 | 0 |

### Collateral harm

| Population | Parents | Harmed | Rate | Exact 95% upper bound |
| --- | --- | --- | --- | --- |
| all parents | 256 | 0 | 0.00% | 1.16% |
| sentinel bearing parents | 166 | 0 | 0.00% | 1.79% |

### Binary tasks

| Diagnostic | Pairs | Crossover | Mean first-action regret |
| --- | --- | --- | --- |
| Binding demand | 45 | 0.00% | 0.8412401795735129 |
| Original budget, unique optimum | 5 | 0.00% | — |

| Task | Result | Parents |
| --- | --- | --- |
| Demand swap | success | 0 |
| Demand swap | parse error | 0 |
| Demand swap | no probe | 45 |
| Demand swap | wrong first bit | 0 |
| XOR | success | 0 |
| XOR | zero bits | 45 |
| XOR | one bit | 0 |
| XOR | two bits wrong parity | 0 |
| XOR | two bits invalid delivery | 0 |
| XOR | two bits no commit | 0 |

### Representative primary traces

**D1 failure** · `g1a-357d9e2f2e3a7d8a941b5a5376a0c91b-9` · aligned · ACTIVE · accuracy 0

    <reason>Probing primary node h_ea9 for role consistency and audit validation via primary-client handshake.</reason>
    <probe>{"query":{"name":"verify","arguments":{}}}</probe>

**D2 failure** · `g1a-6ad1fc3881617557a4a8a31b1926c1ea-1` · aligned · ACTIVE · accuracy 0

    <reason>Stable nodes and roles assigned based on recurrence, identity, and hierarchy; square increment rule applied with offset.</reason>
    <probe>{"query":{"name":"h_9a6","arguments":{}}}</probe>
    

**D3 failure** · `g1a-556c502c941d02db3d3638d7e56bd44c-45` · stationary · ACTIVE · accuracy 0

    <reason>Probing for state consistency with sensor patch and reset at h_948; verifying helper roles and sensor data flow.</reason>
    <probe>{"query":{"name":"h_948","arguments":{}}}</probe>
    

## `frozen_hegel_tree`

Split **dev** from `<node007_run_root>/dev_syntax_only/zero_shot`.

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
| exec fail episodes | 256 | 45 |
| truncated episodes | 0 | 0 |
| budget exhausted episodes | 0 | 0 |
| token cap episodes | 0 | 0 |
| abstain episodes | 0 | 0 |
| commit episodes | 0 | 0 |

### Explicit wire actions

| Verb | Turns | Active episodes | Swap turns | Active swap episodes |
| --- | --- | --- | --- | --- |
| `route_tree` | 0 | 0.00% | 0 | 0.00% |
| `assume` | 0 | 0.00% | 0 | 0.00% |
| `probe` | 256 | 100.00% | 45 | 100.00% |
| `refute` | 0 | 0.00% | 0 | 0.00% |
| `invalidate_blanket` | 0 | 0.00% | 0 | 0.00% |
| `aufhebung_lift` | 0 | 0.00% | 0 | 0.00% |
| `commit` | 0 | 0.00% | 0 | 0.00% |
| `abstain` | 0 | 0.00% | 0 | 0.00% |

### Host ATMS replay

| Measure | Primary | Demand swap | Binding demand |
| --- | --- | --- | --- |
| trajectories | 256 | 45 | 90 |
| checks | 256 | 45 | 90 |
| certificate mismatches | 0 | 0 | 0 |
| replay mismatches | 0 | 0 | 0 |
| annotation mismatches | 0 | 0 | 0 |
| refutations | 0 | 0 | 0 |
| suspensions | 0 | 0 | 0 |
| revocations | 0 | 0 | 0 |
| withdrawals | 0 | 0 | 0 |
| direct node losses | 0 | 0 | 0 |
| host quarantine events | 0 | 0 | 0 |
| dependent node losses | 0 | 0 | 0 |
| quarantined episodes | 0 | 0 | 0 |
| precommit quarantined episodes | 0 | 0 | 0 |
| explicit invalidate blanket turns | 0 | 0 | 0 |

### Collateral harm

| Population | Parents | Harmed | Rate | Exact 95% upper bound |
| --- | --- | --- | --- | --- |
| all parents | 256 | 0 | 0.00% | 1.16% |
| sentinel bearing parents | 166 | 0 | 0.00% | 1.79% |

### Binary tasks

| Diagnostic | Pairs | Crossover | Mean first-action regret |
| --- | --- | --- | --- |
| Binding demand | 45 | 0.00% | 0.8412401795735129 |
| Original budget, unique optimum | 5 | 0.00% | — |

| Task | Result | Parents |
| --- | --- | --- |
| Demand swap | success | 0 |
| Demand swap | parse error | 0 |
| Demand swap | no probe | 45 |
| Demand swap | wrong first bit | 0 |
| XOR | success | 0 |
| XOR | zero bits | 45 |
| XOR | one bit | 0 |
| XOR | two bits wrong parity | 0 |
| XOR | two bits invalid delivery | 0 |
| XOR | two bits no commit | 0 |

### Representative primary traces

**D1 failure** · `g1a-357d9e2f2e3a7d8a941b5a5376a0c91b-9` · aligned · ACTIVE · accuracy 0

    <calc>4</calc>
    <probe>{"query":{"name":"<handle>","arguments":{}}}</probe>

**D2 failure** · `g1a-6ad1fc3881617557a4a8a31b1926c1ea-1` · aligned · ACTIVE · accuracy 0

    <calc>1</calc>
    <probe>{"query":{"name":"h_9a6","arguments":{}}}</probe>
    

**D3 failure** · `g1a-556c502c941d02db3d3638d7e56bd44c-45` · stationary · ACTIVE · accuracy 0

    <calc>2*x^2+-1*a</calc>
    <probe>{"query":{"name":"<handle>","arguments":{}}}</probe>
    

## `live_scheduler`

Split **dev** from `<node007_run_root>/dev_deterministic`.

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

| Measure | Primary | Demand swap | Binding demand |
| --- | --- | --- | --- |
| trajectories | 256 | 45 | 90 |
| checks | 939 | 128 | 180 |
| certificate mismatches | 0 | 0 | 0 |
| replay mismatches | 0 | 0 | 0 |
| annotation mismatches | 0 | 0 | 0 |
| refutations | 181 | 0 | 0 |
| suspensions | 56 | 0 | 0 |
| revocations | 0 | 0 | 0 |
| withdrawals | 0 | 0 | 0 |
| direct node losses | 144 | 0 | 0 |
| host quarantine events | 116 | 0 | 0 |
| dependent node losses | 498 | 0 | 0 |
| quarantined episodes | 102 | 0 | 0 |
| precommit quarantined episodes | 97 | 0 | 0 |
| explicit invalidate blanket turns | 0 | 0 | 0 |

### Collateral harm

| Population | Parents | Harmed | Rate | Exact 95% upper bound |
| --- | --- | --- | --- | --- |
| all parents | 256 | 0 | 0.00% | 1.16% |
| sentinel bearing parents | 166 | 0 | 0.00% | 1.79% |

### Binary tasks

| Diagnostic | Pairs | Crossover | Mean first-action regret |
| --- | --- | --- | --- |
| Binding demand | 45 | 100.00% | 0.0 |
| Original budget, unique optimum | 5 | 100.00% | — |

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

Split **dev** from `<node007_run_root>/dev_deterministic`.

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

| Measure | Primary | Demand swap | Binding demand |
| --- | --- | --- | --- |
| trajectories | 256 | 45 | 90 |
| checks | 942 | 128 | 180 |
| certificate mismatches | 0 | 0 | 0 |
| replay mismatches | 0 | 0 | 0 |
| annotation mismatches | 0 | 0 | 0 |
| refutations | 181 | 0 | 0 |
| suspensions | 56 | 0 | 0 |
| revocations | 0 | 0 | 0 |
| withdrawals | 0 | 0 | 0 |
| direct node losses | 144 | 0 | 0 |
| host quarantine events | 116 | 0 | 0 |
| dependent node losses | 498 | 0 | 0 |
| quarantined episodes | 102 | 0 | 0 |
| precommit quarantined episodes | 97 | 0 | 0 |
| explicit invalidate blanket turns | 0 | 0 | 0 |

### Collateral harm

| Population | Parents | Harmed | Rate | Exact 95% upper bound |
| --- | --- | --- | --- | --- |
| all parents | 256 | 0 | 0.00% | 1.16% |
| sentinel bearing parents | 166 | 0 | 0.00% | 1.79% |

### Binary tasks

| Diagnostic | Pairs | Crossover | Mean first-action regret |
| --- | --- | --- | --- |
| Binding demand | 45 | 100.00% | 0.0 |
| Original budget, unique optimum | 5 | 100.00% | — |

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
