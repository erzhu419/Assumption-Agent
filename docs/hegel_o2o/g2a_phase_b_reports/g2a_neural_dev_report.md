# G2a Phase B neural DEV evaluation

ModelBundle · **HOLD_CONFIRM_PROTOCOL**

Official certification eligible · False

B1 FAIL · B2 FAIL · B3 FAIL · B4 FAIL

## B1 · 4,096 of 4,096 primary episodes

| Arm | Episodes | Syntax | Valid terminal | Teacher audit |
|---|---:|---:|---:|---|
| hegel_o2o | 1024 | 100.00% | 60.84% | PASS |
| graph_cache | 1024 | 100.00% | 64.36% | PASS |
| flat_rl | 1024 | 100.00% | 50.29% | PASS |
| r1_tool | 1024 | 100.00% | 27.44% | PASS |

All reported protocol error counts were zero.

## B2 · Absolute competence

| Hegel metric | Block 0 | Block 1 |
|---|---:|---:|
| Mean Task B | 1.91496 | 1.81336 |
| Mean Task A | 2.02238 | 1.97938 |
| Solvable held out | 0.31845 | 0.30897 |
| Solvable delivery | 0.32954 | 0.32611 |
| Mean stale | 0.00000 | 0.00000 |
| Stationary Task B | 4.95250 | 4.08375 |
| Episode execution failure rate | 0.41797 | 0.36523 |
| Passed | False | False |

## B3 · Mechanism capability

| Hegel metric | Block 0 | Block 1 |
|---|---:|---:|
| Twin pairs correct | 0 | 0 |
| Mean twin regret | 0.86250 | 0.85000 |
| OR preserved | 0 | 0 |
| OR · rebind_1 | 0 | 0 |
| OR · rebind_0 | 0 | 0 |
| OR · keep_0 | 0 | 0 |
| Localized | 0 | 0 |
| Second shocks | 0 | 0 |
| D3 solvable | 0 | 0 |
| D3 unidentifiable | 0 | 0 |
| Unsupported off clamp deployments | 15 | 26 |
| Verified reuse | 0.00781 | 0.00391 |
| Spurious stationary lifts | 2 | 2 |
| Global | 0 | 0 |
| Passed | False | False |

## B4 · Architectural discrimination

Each interval uses 10,000 paired bootstrap draws with seed 0 over 128 worlds and 108 parents. Sampling preserves block, motif, second-shock status and parent size. Task B is cumulative per world. Gates use unrounded values.

| Hegel gain over | Block 0 | Block 1 | Pooled Task B [95% CI] |
|---|---:|---:|---:|
| flat_rl | 0.80566 | 0.49770 | 0.65168 [0.34018, 0.96377] |
| r1_tool | 2.22449 | 1.58484 | 1.90467 [1.62102, 2.18146] |
| graph_cache | -0.24520 | 0.13578 | -0.05471 [-0.27291, 0.15959] |

| Hegel gain over | Endpoint | Worlds | Mean [95% CI] | Pass |
|---|---|---:|---:|---|
| episode_reset | persistent memory Task B | 112 | -0.61904 [-0.83033, -0.41299] | False |
| scope_blind | anti transfer Task B | 16 | -0.00469 [-0.01000, -0.00094] | False |
| blanket_invalidation | OR preservation rate | 24 | -0.06027 [-0.15476, 0.01875] | False |

Stationary cost and harm check · False · 8 worlds

Mean cost per world was 2.42750 for Hegel and 2.62000 for Graph. Maximum paired excess was 1.24000 against a limit of 0.20. Hegel stale harm 0.00000 · Spurious lifts 4 · Both must be zero.

Stationary gain 0.04813 · Anti-transfer gain -0.10750 · Graph noninferiority False · Full thesis superiority False

## Paired crossover

| Effect | Mean [95% CI] |
|---|---:|
| delta_M | 0.21917 [0.10655, 0.33045] |
| delta_theta | -0.27388 [-0.47452, -0.07182] |
| delta_int | 0.47861 [0.29672, 0.66717] |
| J_HH - J_GG | -0.05471 [-0.27291, 0.15959] |
| hegel_o2o step 8 minus step 0 | 0.34049 [0.19625, 0.48332] |
| graph_cache step 8 minus step 0 | 0.76264 [0.53191, 0.98547] |

R1 recorded 349 environment reads and 0 redundant writes.
