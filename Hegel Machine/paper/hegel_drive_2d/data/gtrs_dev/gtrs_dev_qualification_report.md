# GTRS-Dense A1 DEV qualification

**STOP_QUALIFICATION**

Native parity passed on 9000 of 9000 roots. The maximum repeat-single replay error was 0.
Lockbox evaluation covered 3000 roots in 66 trips. Of 1 invalid IDM roots, 1 were in the lockbox. Replay and continuation include all roots.
Invalid IDM tokens across DEV 81c9e2fcac1f5293

## Binding criteria

| Criterion | Result |
|---|---|
| native_parity_100pct | PASS |
| adapter_frozen_pre_bridge | PASS |
| released_children_ge_1 | STOP |
| lockbox_child_edits_and_trips | STOP |
| uncertified_edit_ratio_ge_3x | STOP |
| informative_rejected_children_ge_1 | PASS |
| positive_dev_vs_equal_edit | STOP |

## Child edits relative to P (M_01)

The bridge released 0 of 3 submitted children. 3 rejected children produced active edits.
D edited 0 roots in 0 trips. The M_10/D edit ratio was n/a and G/D was n/a. Nesting was checked on 3000 roots.

## Paired score differences

D minus each comparator with 95% percentile intervals from 10,000 paired parent-trip draws (seed 20261222). HT uses the supplied inverse inclusion weights. Random integrates uniform thinning exactly within each trip. Both head rankings use the same per-trip edit budgets.

### Bal

| Comparator | Edits | HT | Unweighted |
|---|---:|---:|---:|
| A | 0 | 0 [0, 0] | 0 [0, 0] |
| SharedShield | 0 | 0 [0, 0] | 0 [0, 0] |
| CalibratedReward | 1029 | -0.0026381312 [-0.0058014483, 0.00078924089] | -0.0022067703 [-0.0053118905, 0.0010655881] |
| StrongFlat | 760 | -0.0038656523 [-0.0074724028, -0.00084832097] | -0.0034789419 [-0.0075789326, -0.00013062729] |
| P | 0 | 0 [0, 0] | 0 [0, 0] |
| G | 1054 | -0.0028345973 [-0.0054552875, 4.8183958e-05] | -0.0025710236 [-0.00483958, -0.000203452] |
| M_10 | 1054 | -0.0028345973 [-0.0054552875, 4.8183958e-05] | -0.0025710236 [-0.00483958, -0.000203452] |
| ShortlistFixed | 1379 | -0.0031693761 [-0.0077985783, 0.0012553583] | -0.0029904394 [-0.0079474282, 0.0014907048] |
| B | 0 | 0 [0, 0] | 0 [0, 0] |
| head_pdm | 0 | 0 [0, 0] | 0 [0, 0] |
| head_nat | 0 | 0 [0, 0] | 0 [0, 0] |
| random | 0 | 0 [0, 0] | 0 [0, 0] |

### R

| Comparator | Edits | HT | Unweighted |
|---|---:|---:|---:|
| A | 0 | 0 [0, 0] | 0 [0, 0] |
| SharedShield | 0 | 0 [0, 0] | 0 [0, 0] |
| CalibratedReward | 1029 | -0.0044744188 [-0.0067355741, -0.0019534441] | -0.0037033708 [-0.0063004667, -0.00082043942] |
| StrongFlat | 760 | -0.0053948849 [-0.0087273936, -0.0025637986] | -0.0047528448 [-0.0086271647, -0.0014778601] |
| P | 0 | 0 [0, 0] | 0 [0, 0] |
| G | 1054 | -0.005960532 [-0.0076536725, -0.0042780354] | -0.0050826618 [-0.0067797143, -0.0034550973] |
| M_10 | 1054 | -0.005960532 [-0.0076536725, -0.0042780354] | -0.0050826618 [-0.0067797143, -0.0034550973] |
| ShortlistFixed | 1379 | -0.0057171189 [-0.0097726285, -0.001883898] | -0.0053525317 [-0.0098921928, -0.0011065029] |
| B | 0 | 0 [0, 0] | 0 [0, 0] |
| head_pdm | 0 | 0 [0, 0] | 0 [0, 0] |
| head_nat | 0 | 0 [0, 0] | 0 [0, 0] |
| random | 0 | 0 [0, 0] | 0 [0, 0] |

### I

| Comparator | Edits | HT | Unweighted |
|---|---:|---:|---:|
| A | 0 | 0 [0, 0] | 0 [0, 0] |
| SharedShield | 0 | 0 [0, 0] | 0 [0, 0] |
| CalibratedReward | 1029 | -0.00080061361 [-0.0058113526, 0.0047094154] | -0.00070893488 [-0.0049477058, 0.0038093039] |
| StrongFlat | 760 | -0.0023349368 [-0.0065681176, 0.0015896126] | -0.0022034542 [-0.0066580495, 0.0015654705] |
| P | 0 | 0 [0, 0] | 0 [0, 0] |
| G | 1054 | 0.00029297568 [-0.0041692312, 0.0053965288] | -5.7690688e-05 [-0.0036400541, 0.0038977461] |
| M_10 | 1054 | 0.00029297568 [-0.0041692312, 0.0053965288] | -5.7690688e-05 [-0.0036400541, 0.0038977461] |
| ShortlistFixed | 1379 | -0.00062006187 [-0.0067557419, 0.0056484165] | -0.00062656236 [-0.0065613585, 0.0050086401] |
| B | 0 | 0 [0, 0] | 0 [0, 0] |
| head_pdm | 0 | 0 [0, 0] | 0 [0, 0] |
| head_nat | 0 | 0 [0, 0] | 0 [0, 0] |
| random | 0 | 0 [0, 0] | 0 [0, 0] |

## Paired safety events

Counts follow transitions from the comparator to D. NC uses the no-at-fault-collisions metric. B0 and B1 count new continuation collisions. The receipt includes weighted and unweighted rates and their intervals. Random counts are conditional expectations.

| Comparator | Mode | NC 1 → 0 | NC 1 → <1 | NC 0 → 1 | New B0 | New B1 |
|---|---|---:|---:|---:|---:|---:|
| A | Bal | 0 | 0 | 0 | 0 | 0 |
| A | R | 0 | 0 | 0 | 0 | 0 |
| A | I | 0 | 0 | 0 | 0 | 0 |
| SharedShield | Bal | 0 | 0 | 0 | 0 | 0 |
| SharedShield | R | 0 | 0 | 0 | 0 | 0 |
| SharedShield | I | 0 | 0 | 0 | 0 | 0 |
| CalibratedReward | Bal | 0 | 5 | 0 | 1 | 0 |
| CalibratedReward | R | 0 | 0 | 0 | 1 | 0 |
| CalibratedReward | I | 5 | 5 | 14 | 1 | 0 |
| StrongFlat | Bal | 0 | 1 | 0 | 0 | 0 |
| StrongFlat | R | 0 | 0 | 0 | 0 | 0 |
| StrongFlat | I | 1 | 1 | 8 | 0 | 0 |
| P | Bal | 0 | 0 | 0 | 0 | 0 |
| P | R | 0 | 0 | 0 | 0 | 0 |
| P | I | 0 | 0 | 0 | 0 | 0 |
| G | Bal | 0 | 8 | 0 | 2 | 3 |
| G | R | 1 | 2 | 0 | 2 | 3 |
| G | I | 6 | 7 | 21 | 2 | 3 |
| M_10 | Bal | 0 | 8 | 0 | 2 | 3 |
| M_10 | R | 1 | 2 | 0 | 2 | 3 |
| M_10 | I | 6 | 7 | 21 | 2 | 3 |
| ShortlistFixed | Bal | 0 | 5 | 0 | 3 | 1 |
| ShortlistFixed | R | 0 | 0 | 0 | 3 | 1 |
| ShortlistFixed | I | 5 | 5 | 21 | 3 | 1 |
| B | Bal | 0 | 0 | 0 | 0 | 0 |
| B | R | 0 | 0 | 0 | 0 | 0 |
| B | I | 0 | 0 | 0 | 0 | 0 |
| head_pdm | Bal | 0 | 0 | 0 | 0 | 0 |
| head_pdm | R | 0 | 0 | 0 | 0 | 0 |
| head_pdm | I | 0 | 0 | 0 | 0 | 0 |
| head_nat | Bal | 0 | 0 | 0 | 0 | 0 |
| head_nat | R | 0 | 0 | 0 | 0 | 0 |
| head_nat | I | 0 | 0 | 0 | 0 | 0 |
| random | Bal | 0 | 0 | 0 | 0 | 0 |
| random | R | 0 | 0 | 0 | 0 | 0 |
| random | I | 0 | 0 | 0 | 0 | 0 |

## GT oracle transfer

- Bal transfer was n/a HT and n/a unweighted.
- R transfer was n/a HT and n/a unweighted.
- I transfer was n/a HT and n/a unweighted.

Canonical policy SHA-256 `4b33adc6456809646be34334431391e91c26dbedb846eb6f7a6b082215f0e8b0`
