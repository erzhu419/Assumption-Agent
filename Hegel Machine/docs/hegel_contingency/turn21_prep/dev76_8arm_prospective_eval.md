# Bench2Drive V6 evaluation

No attempt ledger supplied. First-attempt selection and acquisition are unverified.

## Driving outcomes

SR and override rate are fractions.

| Arm | route_count | DS | SR | RC | IP | mean_plan_ms | p95_plan_ms | override_rate | preventive_steps | pulse_steps |
|---|---|---|---|---|---|---|---|---|---|---|
| B0 | 76 | 65.9331 | 0.368421 | 82.0674 | 0.813362 | 0.97788 | 2.01307 | 0 | 0 | 0 |
| B0_V6_emg | 76 | 66.9853 | 0.434211 | 79.2796 | 0.845105 | 8.64936 | 17.4829 | 0.527496 | 0 | 1710 |
| B0_V6_full | 76 | 69.1729 | 0.460526 | 80.3109 | 0.8605 | 10.1238 | 21.487 | 0.540046 | 1403 | 1518 |
| B0_V6_full_fixed_delay | 76 | 67.6219 | 0.421053 | 79.2597 | 0.853711 | 9.46284 | 20.2199 | 0.571937 | 1257 | 2330 |
| B0_V6_full_shuffled | 76 | 68.6671 | 0.447368 | 80.3326 | 0.855237 | 9.38629 | 20.6229 | 0.537968 | 1329 | 1635 |
| B0_V6_geom | 76 | 67.7563 | 0.421053 | 79.6404 | 0.853132 | 9.92493 | 20.8198 | 0.545902 | 1270 | 1648 |
| B0_V6_viscap | 76 | 66.9615 | 0.421053 | 79.8625 | 0.841079 | 8.86602 | 17.9306 | 0.547825 | 1111 | 1471 |
| B0_emg | 76 | 64.4923 | 0.368421 | 79.1739 | 0.829138 | 10.4284 | 23.1711 | 0.369678 | 0 | 0 |


| Arm | ped | veh | lay | rl | stp | blk | tmo | dev |
|---|---|---|---|---|---|---|---|---|
| B0 | 1 | 23 | 12 | 0 | 5 | 0 | 0 | 4 |
| B0_V6_emg | 1 | 19 | 11 | 0 | 3 | 0 | 0 | 4 |
| B0_V6_full | 0 | 18 | 10 | 0 | 3 | 0 | 0 | 4 |
| B0_V6_full_fixed_delay | 1 | 17 | 10 | 0 | 3 | 0 | 0 | 4 |
| B0_V6_full_shuffled | 0 | 19 | 10 | 0 | 3 | 0 | 0 | 4 |
| B0_V6_geom | 0 | 19 | 10 | 0 | 3 | 0 | 0 | 4 |
| B0_V6_viscap | 1 | 20 | 10 | 0 | 3 | 0 | 0 | 4 |
| B0_emg | 3 | 18 | 11 | 0 | 5 | 2 | 0 | 4 |

## Paired differences

Resampled by family with 4000 draws and seed 419. Holm and IUT use one-sided p-values within each metric.

| Contrast | Metric | Estimate | 95% low | 95% high | p greater | p two-sided | Holm p | Town LOO min | Town LOO max |
|---|---|---|---|---|---|---|---|---|---|
| Delta_1 | DS | 3.23975 | -0.121124 | 7.01477 | 0.0289928 | 0.0579855 | 0.0869783 | 1.47789 | 4.66782 |
| Delta_1 | SR | 0.0921053 | 0.0232491 | 0.175676 | 0.0104974 | 0.0209948 | 0.0209948 | 0.0285714 | 0.125 |
| Delta_1 | RC | -1.75645 | -3.97995 | -0.19485 | 1 | 0.000499875 | 1 | -2.24875 | -0.351429 |
| Delta_1 | IP | 0.0471382 | 0.014313 | 0.0829288 | 0.00274931 | 0.00549863 | 0.00824794 | 0.0251429 | 0.0611161 |
| Delta_2 | DS | 2.18759 | -0.48642 | 5.40149 | 0.0579855 | 0.115971 | 0.115971 | -0.315743 | 3.74947 |
| Delta_2 | SR | 0.0263158 | -0.025641 | 0.0821918 | 0.227443 | 0.454886 | 0.227443 | -0.0285714 | 0.0535714 |
| Delta_2 | RC | 1.03132 | -0.0377576 | 2.78493 | 0.104224 | 0.208448 | 0.312672 | 0.795893 | 1.10514 |
| Delta_2 | IP | 0.0153947 | -0.00902639 | 0.0441432 | 0.122469 | 0.244939 | 0.122469 | -0.00914286 | 0.0323214 |
| Delta_3 | DS | 1.05216 | -1.5798 | 4.09718 | 0.245189 | 0.490377 | 0.245189 | 0.596921 | 1.79363 |
| Delta_3 | SR | 0.0657895 | 0.0133333 | 0.128571 | 0.00574856 | 0.0114971 | 0.0172457 | 0.0571429 | 0.0714286 |
| Delta_3 | RC | -2.78776 | -5.41756 | -0.687538 | 1 | 0.000499875 | 1 | -3.04464 | -1.34657 |
| Delta_3 | IP | 0.0317434 | 0.0079217 | 0.0602841 | 0.00374906 | 0.00749813 | 0.00824794 | 0.02875 | 0.0342857 |
| V6_full - V6_viscap | DS | 2.21134 | 0.0572721 | 5.01163 | 0.0204949 | 0.0409898 | — | — | — |
| V6_full - V6_viscap | SR | 0.0394737 | 0 | 0.0921053 | 0.0452387 | 0.0904774 | — | — | — |
| V6_full - V6_viscap | RC | 0.448421 | -0.0376732 | 1.49182 | 0.157461 | 0.314921 | — | — | — |
| V6_full - V6_viscap | IP | 0.0194211 | -0.00324452 | 0.047839 | 0.0494876 | 0.0989753 | — | — | — |
| V6_full - V6_geom | DS | 1.41658 | -0.391778 | 3.87572 | 0.0769808 | 0.153962 | — | — | — |
| V6_full - V6_geom | SR | 0.0394737 | 0 | 0.0923256 | 0.0437391 | 0.0874781 | — | — | — |
| V6_full - V6_geom | RC | 0.670526 | -0.0755 | 2.26978 | 0.311172 | 0.622344 | — | — | — |
| V6_full - V6_geom | IP | 0.00736842 | -0.00666901 | 0.0266667 | 0.203699 | 0.407398 | — | — | — |
| V6_full - V6_full_fixed_delay | DS | 1.55094 | -0.196273 | 3.94053 | 0.0509873 | 0.101975 | — | — | — |
| V6_full - V6_full_fixed_delay | SR | 0.0394737 | 0 | 0.0921053 | 0.0452387 | 0.0904774 | — | — | — |
| V6_full - V6_full_fixed_delay | RC | 1.05118 | -0.0201333 | 2.81262 | 0.0574856 | 0.114971 | — | — | — |
| V6_full - V6_full_fixed_delay | IP | 0.00678947 | -0.00866818 | 0.0276944 | 0.233942 | 0.467883 | — | — | — |
| V6_full - V6_full_shuffled | DS | 0.505803 | -0.0542391 | 1.75832 | 0.309923 | 0.619845 | — | — | — |
| V6_full - V6_full_shuffled | SR | 0.0131579 | 0 | 0.0441176 | 0.363409 | 0.726818 | — | — | — |
| V6_full - V6_full_shuffled | RC | -0.0217105 | -0.0751665 | 0.0208219 | 0.831792 | 0.425894 | — | — | — |
| V6_full - V6_full_shuffled | IP | 0.00526316 | 0 | 0.0176471 | 0.363409 | 0.726818 | — | — | — |
| V6_full - B0_emg_v5_frozen | DS | 4.68056 | -0.148022 | 10.0835 | 0.0274931 | 0.0549863 | — | — | — |
| V6_full - B0_emg_v5_frozen | SR | 0.0921053 | 0 | 0.194444 | 0.0312422 | 0.0624844 | — | — | — |
| V6_full - B0_emg_v5_frozen | RC | 1.13697 | -1.86193 | 4.33796 | 0.23944 | 0.47888 | — | — | — |
| V6_full - B0_emg_v5_frozen | IP | 0.0313618 | -0.00790366 | 0.0776133 | 0.0574856 | 0.114971 | — | — | — |


| Metric | IUT p |
|---|---|
| DS | 0.245189 |
| SR | 0.227443 |
| RC | 1 |
| IP | 0.122469 |

## Scenario construction

| Arm | routes | scenario_requested | trigger_unknown | scenario_constructed | scenario_removed_on_setup_failure | construction_unknown | trigger_reached | route_ended_before_trigger |
|---|---|---|---|---|---|---|---|---|
| B0 | 76 | 76 | 76 | 0 | 8 | 68 | 0 | 0 |
| B0_V6_emg | 76 | 76 | 76 | 0 | 8 | 68 | 0 | 0 |
| B0_V6_full | 76 | 76 | 76 | 0 | 8 | 68 | 0 | 0 |
| B0_V6_full_fixed_delay | 76 | 76 | 76 | 0 | 8 | 68 | 0 | 0 |
| B0_V6_full_shuffled | 76 | 76 | 76 | 0 | 8 | 68 | 0 | 0 |
| B0_V6_geom | 76 | 76 | 76 | 0 | 8 | 68 | 0 | 0 |
| B0_V6_viscap | 76 | 76 | 76 | 0 | 8 | 68 | 0 | 0 |
| B0_emg | 76 | 76 | 76 | 0 | 0 | 76 | 0 | 0 |

## Opportunity counts

| Stage | B0 | B0_V6_emg | B0_V6_full | B0_V6_full_fixed_delay | B0_V6_full_shuffled | B0_V6_geom | B0_V6_viscap | B0_emg |
|---|---|---|---|---|---|---|---|---|
| observed | 0 | 127715 | 124480 | 131737 | 124184 | 124829 | 124966 | — |
| occluder | 0 | 73070 | 72332 | 77798 | 71961 | 74943 | 73342 | — |
| conflict | 0 | 68621 | 68184 | 73013 | 67169 | 70256 | 68783 | — |
| reachable | 0 | 68621 | 68184 | 73013 | 67169 | 70256 | 68783 | — |
| proposed | 0 | 0 | 1586 | 1441 | 1524 | 1486 | 1310 | — |
| verified | 0 | 0 | 1403 | 1257 | 1329 | 1270 | 1111 | — |
| selected | 0 | 0 | 1403 | 1257 | 1329 | 1270 | 1111 | — |
| issued | 0 | 0 | 1403 | 1257 | 1329 | 1270 | 1111 | — |
| feedback | 0 | 0 | 1403 | 1257 | 1329 | 1270 | 1111 | — |
| perception_supported | 0 | 127715 | 124480 | 131737 | 124184 | 124829 | 124966 | — |
| occlusion_locus_detected | 0 | 73070 | 72332 | 77798 | 71961 | 74943 | 73342 | — |
| conflict_reachable | 0 | 68621 | 68184 | 73013 | 67169 | 70256 | 68783 | — |
| waiting_loses_feasibility | 0 | 0 | 4687 | 5751 | 4801 | 4467 | 1362 | — |
| preparation_feasible | 0 | 0 | 4282 | 5357 | 4377 | 4031 | 1133 | — |
| preparation_preferred | 0 | 0 | 4138 | 2712 | 3943 | 4368 | 1362 | — |
| native_command_changed | 0 | 0 | 14578 | 14344 | 14275 | 14193 | 1310 | — |
| applied_control_changed | 0 | 69716 | 69465 | 78082 | 69385 | 70703 | 70957 | — |

## Outcomes by scenario type

| Scenario | Arm | Routes | DS | SR | RC | IP |
|---|---|---|---|---|---|---|
| VehicleTurningRoute | B0 | 1 | 60 | 0 | 100 | 0.6 |
| VehicleTurningRoute | B0_V6_emg | 1 | 60 | 0 | 100 | 0.6 |
| VehicleTurningRoute | B0_V6_full | 1 | 60 | 0 | 100 | 0.6 |
| VehicleTurningRoute | B0_V6_full_fixed_delay | 1 | 60 | 0 | 100 | 0.6 |
| VehicleTurningRoute | B0_V6_full_shuffled | 1 | 60 | 0 | 100 | 0.6 |
| VehicleTurningRoute | B0_V6_geom | 1 | 60 | 0 | 100 | 0.6 |
| VehicleTurningRoute | B0_V6_viscap | 1 | 60 | 0 | 100 | 0.6 |
| VehicleTurningRoute | B0_emg | 1 | 100 | 1 | 100 | 1 |
| VehicleTurningRoutePedestrian | B0 | 3 | 84.1967 | 0.666667 | 84.1967 | 1 |
| VehicleTurningRoutePedestrian | B0_V6_emg | 3 | 84.1967 | 0.666667 | 84.1967 | 1 |
| VehicleTurningRoutePedestrian | B0_V6_full | 3 | 84.1967 | 0.666667 | 84.1967 | 1 |
| VehicleTurningRoutePedestrian | B0_V6_full_fixed_delay | 3 | 84.1967 | 0.666667 | 84.1967 | 1 |
| VehicleTurningRoutePedestrian | B0_V6_full_shuffled | 3 | 84.1967 | 0.666667 | 84.1967 | 1 |
| VehicleTurningRoutePedestrian | B0_V6_geom | 3 | 84.1967 | 0.666667 | 84.1967 | 1 |
| VehicleTurningRoutePedestrian | B0_V6_viscap | 3 | 84.1967 | 0.666667 | 84.1967 | 1 |
| VehicleTurningRoutePedestrian | B0_emg | 3 | 84.1967 | 0.666667 | 84.1967 | 1 |
| InterurbanActorFlow | B0 | 4 | 100 | 1 | 100 | 1 |
| InterurbanActorFlow | B0_V6_emg | 4 | 100 | 1 | 100 | 1 |
| InterurbanActorFlow | B0_V6_full | 4 | 100 | 1 | 100 | 1 |
| InterurbanActorFlow | B0_V6_full_fixed_delay | 4 | 100 | 1 | 100 | 1 |
| InterurbanActorFlow | B0_V6_full_shuffled | 4 | 100 | 1 | 100 | 1 |
| InterurbanActorFlow | B0_V6_geom | 4 | 100 | 1 | 100 | 1 |
| InterurbanActorFlow | B0_V6_viscap | 4 | 100 | 1 | 100 | 1 |
| InterurbanActorFlow | B0_emg | 4 | 100 | 1 | 100 | 1 |
| VanillaSignalizedTurnEncounterGreenLight | B0 | 1 | 38.79 | 0 | 38.79 | 1 |
| VanillaSignalizedTurnEncounterGreenLight | B0_V6_emg | 1 | 38.79 | 0 | 38.79 | 1 |
| VanillaSignalizedTurnEncounterGreenLight | B0_V6_full | 1 | 38.79 | 0 | 38.79 | 1 |
| VanillaSignalizedTurnEncounterGreenLight | B0_V6_full_fixed_delay | 1 | 38.79 | 0 | 38.79 | 1 |
| VanillaSignalizedTurnEncounterGreenLight | B0_V6_full_shuffled | 1 | 38.79 | 0 | 38.79 | 1 |
| VanillaSignalizedTurnEncounterGreenLight | B0_V6_geom | 1 | 38.79 | 0 | 38.79 | 1 |
| VanillaSignalizedTurnEncounterGreenLight | B0_V6_viscap | 1 | 38.79 | 0 | 38.79 | 1 |
| VanillaSignalizedTurnEncounterGreenLight | B0_emg | 1 | 38.79 | 0 | 38.79 | 1 |
| VanillaSignalizedTurnEncounterRedLight | B0 | 2 | 100 | 1 | 100 | 1 |
| VanillaSignalizedTurnEncounterRedLight | B0_V6_emg | 2 | 100 | 1 | 100 | 1 |
| VanillaSignalizedTurnEncounterRedLight | B0_V6_full | 2 | 100 | 1 | 100 | 1 |
| VanillaSignalizedTurnEncounterRedLight | B0_V6_full_fixed_delay | 2 | 100 | 1 | 100 | 1 |
| VanillaSignalizedTurnEncounterRedLight | B0_V6_full_shuffled | 2 | 100 | 1 | 100 | 1 |
| VanillaSignalizedTurnEncounterRedLight | B0_V6_geom | 2 | 100 | 1 | 100 | 1 |
| VanillaSignalizedTurnEncounterRedLight | B0_V6_viscap | 2 | 100 | 1 | 100 | 1 |
| VanillaSignalizedTurnEncounterRedLight | B0_emg | 2 | 65.535 | 0.5 | 65.535 | 1 |
| VanillaNonSignalizedTurn | B0 | 2 | 100 | 1 | 100 | 1 |
| VanillaNonSignalizedTurn | B0_V6_emg | 2 | 100 | 1 | 100 | 1 |
| VanillaNonSignalizedTurn | B0_V6_full | 2 | 100 | 1 | 100 | 1 |
| VanillaNonSignalizedTurn | B0_V6_full_fixed_delay | 2 | 100 | 1 | 100 | 1 |
| VanillaNonSignalizedTurn | B0_V6_full_shuffled | 2 | 100 | 1 | 100 | 1 |
| VanillaNonSignalizedTurn | B0_V6_geom | 2 | 100 | 1 | 100 | 1 |
| VanillaNonSignalizedTurn | B0_V6_viscap | 2 | 100 | 1 | 100 | 1 |
| VanillaNonSignalizedTurn | B0_emg | 2 | 100 | 1 | 100 | 1 |
| SequentialLaneChange | B0 | 1 | 60 | 0 | 100 | 0.6 |
| SequentialLaneChange | B0_V6_emg | 1 | 100 | 1 | 100 | 1 |
| SequentialLaneChange | B0_V6_full | 1 | 100 | 1 | 100 | 1 |
| SequentialLaneChange | B0_V6_full_fixed_delay | 1 | 100 | 1 | 100 | 1 |
| SequentialLaneChange | B0_V6_full_shuffled | 1 | 60 | 0 | 100 | 0.6 |
| SequentialLaneChange | B0_V6_geom | 1 | 60 | 0 | 100 | 0.6 |
| SequentialLaneChange | B0_V6_viscap | 1 | 100 | 1 | 100 | 1 |
| SequentialLaneChange | B0_emg | 1 | 60 | 0 | 100 | 0.6 |
| DynamicObjectCrossing | B0 | 3 | 83.3333 | 0.666667 | 100 | 0.833333 |
| DynamicObjectCrossing | B0_V6_emg | 3 | 83.3333 | 0.666667 | 100 | 0.833333 |
| DynamicObjectCrossing | B0_V6_full | 3 | 100 | 1 | 100 | 1 |
| DynamicObjectCrossing | B0_V6_full_fixed_delay | 3 | 83.3333 | 0.666667 | 100 | 0.833333 |
| DynamicObjectCrossing | B0_V6_full_shuffled | 3 | 100 | 1 | 100 | 1 |
| DynamicObjectCrossing | B0_V6_geom | 3 | 100 | 1 | 100 | 1 |
| DynamicObjectCrossing | B0_V6_viscap | 3 | 83.3333 | 0.666667 | 100 | 0.833333 |
| DynamicObjectCrossing | B0_emg | 3 | 50 | 0 | 100 | 0.5 |
| ConstructionObstacle | B0 | 4 | 26.7816 | 0 | 41.2025 | 0.65 |
| ConstructionObstacle | B0_V6_emg | 4 | 26.7816 | 0 | 41.2025 | 0.65 |
| ConstructionObstacle | B0_V6_full | 4 | 26.5801 | 0 | 40.8925 | 0.65 |
| ConstructionObstacle | B0_V6_full_fixed_delay | 4 | 26.5363 | 0 | 40.825 | 0.65 |
| ConstructionObstacle | B0_V6_full_shuffled | 4 | 26.6224 | 0 | 40.9575 | 0.65 |
| ConstructionObstacle | B0_V6_geom | 4 | 26.9051 | 0 | 41.3925 | 0.65 |
| ConstructionObstacle | B0_V6_viscap | 4 | 26.5363 | 0 | 40.825 | 0.65 |
| ConstructionObstacle | B0_emg | 4 | 26.624 | 0 | 40.96 | 0.65 |
| Accident | B0 | 3 | 33.7367 | 0 | 33.7367 | 1 |
| Accident | B0_V6_emg | 3 | 31.5433 | 0 | 31.5433 | 1 |
| Accident | B0_V6_full | 3 | 31.5433 | 0 | 31.5433 | 1 |
| Accident | B0_V6_full_fixed_delay | 3 | 31.5433 | 0 | 31.5433 | 1 |
| Accident | B0_V6_full_shuffled | 3 | 31.5433 | 0 | 31.5433 | 1 |
| Accident | B0_V6_geom | 3 | 31.5433 | 0 | 31.5433 | 1 |
| Accident | B0_V6_viscap | 3 | 31.5433 | 0 | 31.5433 | 1 |
| Accident | B0_emg | 3 | 27.7033 | 0 | 27.7033 | 1 |
| ParkedObstacle | B0 | 1 | 36.9 | 0 | 36.9 | 1 |
| ParkedObstacle | B0_V6_emg | 1 | 36.9 | 0 | 36.9 | 1 |
| ParkedObstacle | B0_V6_full | 1 | 36.9 | 0 | 36.9 | 1 |
| ParkedObstacle | B0_V6_full_fixed_delay | 1 | 36.9 | 0 | 36.9 | 1 |
| ParkedObstacle | B0_V6_full_shuffled | 1 | 36.9 | 0 | 36.9 | 1 |
| ParkedObstacle | B0_V6_geom | 1 | 36.9 | 0 | 36.9 | 1 |
| ParkedObstacle | B0_V6_viscap | 1 | 36.9 | 0 | 36.9 | 1 |
| ParkedObstacle | B0_emg | 1 | 29.39 | 0 | 29.39 | 1 |
| HazardAtSideLaneTwoWays | B0 | 3 | 60 | 0 | 100 | 0.6 |
| HazardAtSideLaneTwoWays | B0_V6_emg | 3 | 57.0745 | 0.333333 | 84.73 | 0.67 |
| HazardAtSideLaneTwoWays | B0_V6_full | 3 | 100 | 1 | 100 | 1 |
| HazardAtSideLaneTwoWays | B0_V6_full_fixed_delay | 3 | 71.3967 | 0.333333 | 84.73 | 0.866667 |
| HazardAtSideLaneTwoWays | B0_V6_full_shuffled | 3 | 100 | 1 | 100 | 1 |
| HazardAtSideLaneTwoWays | B0_V6_geom | 3 | 86.6667 | 0.666667 | 100 | 0.866667 |
| HazardAtSideLaneTwoWays | B0_V6_viscap | 3 | 65.3333 | 0.333333 | 100 | 0.653333 |
| HazardAtSideLaneTwoWays | B0_emg | 3 | 78.6667 | 0.666667 | 100 | 0.786667 |
| VehicleOpensDoorTwoWays | B0 | 4 | 60 | 0 | 100 | 0.6 |
| VehicleOpensDoorTwoWays | B0_V6_emg | 4 | 60 | 0 | 100 | 0.6 |
| VehicleOpensDoorTwoWays | B0_V6_full | 4 | 60 | 0 | 100 | 0.6 |
| VehicleOpensDoorTwoWays | B0_V6_full_fixed_delay | 4 | 60 | 0 | 100 | 0.6 |
| VehicleOpensDoorTwoWays | B0_V6_full_shuffled | 4 | 60 | 0 | 100 | 0.6 |
| VehicleOpensDoorTwoWays | B0_V6_geom | 4 | 60 | 0 | 100 | 0.6 |
| VehicleOpensDoorTwoWays | B0_V6_viscap | 4 | 60 | 0 | 100 | 0.6 |
| VehicleOpensDoorTwoWays | B0_emg | 4 | 60 | 0 | 100 | 0.6 |
| StaticCutIn | B0 | 2 | 100 | 1 | 100 | 1 |
| StaticCutIn | B0_V6_emg | 2 | 100 | 1 | 100 | 1 |
| StaticCutIn | B0_V6_full | 2 | 100 | 1 | 100 | 1 |
| StaticCutIn | B0_V6_full_fixed_delay | 2 | 100 | 1 | 100 | 1 |
| StaticCutIn | B0_V6_full_shuffled | 2 | 100 | 1 | 100 | 1 |
| StaticCutIn | B0_V6_geom | 2 | 100 | 1 | 100 | 1 |
| StaticCutIn | B0_V6_viscap | 2 | 100 | 1 | 100 | 1 |
| StaticCutIn | B0_emg | 2 | 100 | 1 | 100 | 1 |
| HardBreakRoute | B0 | 1 | 100 | 1 | 100 | 1 |
| HardBreakRoute | B0_V6_emg | 1 | 100 | 1 | 100 | 1 |
| HardBreakRoute | B0_V6_full | 1 | 100 | 1 | 100 | 1 |
| HardBreakRoute | B0_V6_full_fixed_delay | 1 | 100 | 1 | 100 | 1 |
| HardBreakRoute | B0_V6_full_shuffled | 1 | 100 | 1 | 100 | 1 |
| HardBreakRoute | B0_V6_geom | 1 | 100 | 1 | 100 | 1 |
| HardBreakRoute | B0_V6_viscap | 1 | 100 | 1 | 100 | 1 |
| HardBreakRoute | B0_emg | 1 | 100 | 1 | 100 | 1 |
| ControlLoss | B0 | 4 | 100 | 1 | 100 | 1 |
| ControlLoss | B0_V6_emg | 4 | 100 | 1 | 100 | 1 |
| ControlLoss | B0_V6_full | 4 | 100 | 1 | 100 | 1 |
| ControlLoss | B0_V6_full_fixed_delay | 4 | 100 | 1 | 100 | 1 |
| ControlLoss | B0_V6_full_shuffled | 4 | 100 | 1 | 100 | 1 |
| ControlLoss | B0_V6_geom | 4 | 100 | 1 | 100 | 1 |
| ControlLoss | B0_V6_viscap | 4 | 100 | 1 | 100 | 1 |
| ControlLoss | B0_emg | 4 | 100 | 1 | 100 | 1 |
| MergerIntoSlowTrafficV2 | B0 | 2 | 48 | 0 | 100 | 0.48 |
| MergerIntoSlowTrafficV2 | B0_V6_emg | 2 | 48 | 0 | 100 | 0.48 |
| MergerIntoSlowTrafficV2 | B0_V6_full | 2 | 48 | 0 | 100 | 0.48 |
| MergerIntoSlowTrafficV2 | B0_V6_full_fixed_delay | 2 | 48 | 0 | 100 | 0.48 |
| MergerIntoSlowTrafficV2 | B0_V6_full_shuffled | 2 | 48 | 0 | 100 | 0.48 |
| MergerIntoSlowTrafficV2 | B0_V6_geom | 2 | 48 | 0 | 100 | 0.48 |
| MergerIntoSlowTrafficV2 | B0_V6_viscap | 2 | 48 | 0 | 100 | 0.48 |
| MergerIntoSlowTrafficV2 | B0_emg | 2 | 48 | 0 | 100 | 0.48 |
| ParkingCrossingPedestrian | B0 | 1 | 100 | 1 | 100 | 1 |
| ParkingCrossingPedestrian | B0_V6_emg | 1 | 100 | 1 | 100 | 1 |
| ParkingCrossingPedestrian | B0_V6_full | 1 | 100 | 1 | 100 | 1 |
| ParkingCrossingPedestrian | B0_V6_full_fixed_delay | 1 | 100 | 1 | 100 | 1 |
| ParkingCrossingPedestrian | B0_V6_full_shuffled | 1 | 100 | 1 | 100 | 1 |
| ParkingCrossingPedestrian | B0_V6_geom | 1 | 100 | 1 | 100 | 1 |
| ParkingCrossingPedestrian | B0_V6_viscap | 1 | 100 | 1 | 100 | 1 |
| ParkingCrossingPedestrian | B0_emg | 1 | 100 | 1 | 100 | 1 |
| T_Junction | B0 | 3 | 71 | 0.333333 | 100 | 0.71 |
| T_Junction | B0_V6_emg | 3 | 71 | 0.333333 | 100 | 0.71 |
| T_Junction | B0_V6_full | 3 | 81.6667 | 0.333333 | 100 | 0.816667 |
| T_Junction | B0_V6_full_fixed_delay | 3 | 81.6667 | 0.333333 | 100 | 0.816667 |
| T_Junction | B0_V6_full_shuffled | 3 | 81.6667 | 0.333333 | 100 | 0.816667 |
| T_Junction | B0_V6_geom | 3 | 81.6667 | 0.333333 | 100 | 0.816667 |
| T_Junction | B0_V6_viscap | 3 | 71 | 0.333333 | 100 | 0.71 |
| T_Junction | B0_emg | 3 | 81.6667 | 0.333333 | 100 | 0.816667 |
| YieldToEmergencyVehicle | B0 | 1 | 70 | 0 | 100 | 0.7 |
| YieldToEmergencyVehicle | B0_V6_emg | 1 | 70 | 0 | 100 | 0.7 |
| YieldToEmergencyVehicle | B0_V6_full | 1 | 70 | 0 | 100 | 0.7 |
| YieldToEmergencyVehicle | B0_V6_full_fixed_delay | 1 | 70 | 0 | 100 | 0.7 |
| YieldToEmergencyVehicle | B0_V6_full_shuffled | 1 | 70 | 0 | 100 | 0.7 |
| YieldToEmergencyVehicle | B0_V6_geom | 1 | 70 | 0 | 100 | 0.7 |
| YieldToEmergencyVehicle | B0_V6_viscap | 1 | 70 | 0 | 100 | 0.7 |
| YieldToEmergencyVehicle | B0_emg | 1 | 70 | 0 | 100 | 0.7 |
| AccidentTwoWays | B0 | 4 | 35.985 | 0 | 39.75 | 0.9 |
| AccidentTwoWays | B0_V6_emg | 4 | 38.3725 | 0 | 38.3725 | 1 |
| AccidentTwoWays | B0_V6_full | 4 | 38.3725 | 0 | 38.3725 | 1 |
| AccidentTwoWays | B0_V6_full_fixed_delay | 4 | 38.3725 | 0 | 38.3725 | 1 |
| AccidentTwoWays | B0_V6_full_shuffled | 4 | 38.3725 | 0 | 38.3725 | 1 |
| AccidentTwoWays | B0_V6_geom | 4 | 38.3725 | 0 | 38.3725 | 1 |
| AccidentTwoWays | B0_V6_viscap | 4 | 38.3725 | 0 | 38.3725 | 1 |
| AccidentTwoWays | B0_emg | 4 | 31.1375 | 0 | 31.1375 | 1 |
| ParkedObstacleTwoWays | B0 | 3 | 43.5733 | 0 | 43.5733 | 1 |
| ParkedObstacleTwoWays | B0_V6_emg | 3 | 41.9833 | 0 | 41.9833 | 1 |
| ParkedObstacleTwoWays | B0_V6_full | 3 | 41.9833 | 0 | 41.9833 | 1 |
| ParkedObstacleTwoWays | B0_V6_full_fixed_delay | 3 | 41.9833 | 0 | 41.9833 | 1 |
| ParkedObstacleTwoWays | B0_V6_full_shuffled | 3 | 41.9833 | 0 | 41.9833 | 1 |
| ParkedObstacleTwoWays | B0_V6_geom | 3 | 41.9833 | 0 | 41.9833 | 1 |
| ParkedObstacleTwoWays | B0_V6_viscap | 3 | 41.9833 | 0 | 41.9833 | 1 |
| ParkedObstacleTwoWays | B0_emg | 3 | 35.2533 | 0 | 35.2533 | 1 |
| NonSignalizedJunctionLeftTurn | B0 | 4 | 59 | 0 | 100 | 0.59 |
| NonSignalizedJunctionLeftTurn | B0_V6_emg | 4 | 66.7935 | 0.25 | 86.3225 | 0.75 |
| NonSignalizedJunctionLeftTurn | B0_V6_full | 4 | 66.7935 | 0.25 | 86.3225 | 0.75 |
| NonSignalizedJunctionLeftTurn | B0_V6_full_fixed_delay | 4 | 66.7935 | 0.25 | 86.3225 | 0.75 |
| NonSignalizedJunctionLeftTurn | B0_V6_full_shuffled | 4 | 66.7935 | 0.25 | 86.3225 | 0.75 |
| NonSignalizedJunctionLeftTurn | B0_V6_geom | 4 | 53.5535 | 0 | 73.0825 | 0.75 |
| NonSignalizedJunctionLeftTurn | B0_V6_viscap | 4 | 66.7935 | 0.25 | 86.3225 | 0.75 |
| NonSignalizedJunctionLeftTurn | B0_emg | 4 | 59 | 0 | 100 | 0.59 |
| EnterActorFlow | B0 | 1 | 100 | 1 | 100 | 1 |
| EnterActorFlow | B0_V6_emg | 1 | 100 | 1 | 100 | 1 |
| EnterActorFlow | B0_V6_full | 1 | 100 | 1 | 100 | 1 |
| EnterActorFlow | B0_V6_full_fixed_delay | 1 | 100 | 1 | 100 | 1 |
| EnterActorFlow | B0_V6_full_shuffled | 1 | 100 | 1 | 100 | 1 |
| EnterActorFlow | B0_V6_geom | 1 | 100 | 1 | 100 | 1 |
| EnterActorFlow | B0_V6_viscap | 1 | 100 | 1 | 100 | 1 |
| EnterActorFlow | B0_emg | 1 | 100 | 1 | 100 | 1 |
| SignalizedJunctionLeftTurnEnterFlow | B0 | 4 | 74.8525 | 0.5 | 84.8525 | 0.9 |
| SignalizedJunctionLeftTurnEnterFlow | B0_V6_emg | 4 | 84.8525 | 0.75 | 84.8525 | 1 |
| SignalizedJunctionLeftTurnEnterFlow | B0_V6_full | 4 | 74.8525 | 0.5 | 84.8525 | 0.9 |
| SignalizedJunctionLeftTurnEnterFlow | B0_V6_full_fixed_delay | 4 | 74.8525 | 0.5 | 84.8525 | 0.9 |
| SignalizedJunctionLeftTurnEnterFlow | B0_V6_full_shuffled | 4 | 75.2 | 0.5 | 85.2 | 0.9 |
| SignalizedJunctionLeftTurnEnterFlow | B0_V6_geom | 4 | 74.8525 | 0.5 | 84.8525 | 0.9 |
| SignalizedJunctionLeftTurnEnterFlow | B0_V6_viscap | 4 | 74.8525 | 0.5 | 84.8525 | 0.9 |
| SignalizedJunctionLeftTurnEnterFlow | B0_emg | 4 | 74.8525 | 0.5 | 84.8525 | 0.9 |
| HazardAtSideLane | B0 | 1 | 60 | 0 | 100 | 0.6 |
| HazardAtSideLane | B0_V6_emg | 1 | 39.714 | 0 | 66.19 | 0.6 |
| HazardAtSideLane | B0_V6_full | 1 | 36 | 0 | 100 | 0.36 |
| HazardAtSideLane | B0_V6_full_fixed_delay | 1 | 39.714 | 0 | 66.19 | 0.6 |
| HazardAtSideLane | B0_V6_full_shuffled | 1 | 36 | 0 | 100 | 0.36 |
| HazardAtSideLane | B0_V6_geom | 1 | 60 | 0 | 100 | 0.6 |
| HazardAtSideLane | B0_V6_viscap | 1 | 39.714 | 0 | 66.19 | 0.6 |
| HazardAtSideLane | B0_emg | 1 | 60 | 0 | 100 | 0.6 |
| ConstructionObstacleTwoWays | B0 | 4 | 25.5401 | 0 | 39.2925 | 0.65 |
| ConstructionObstacleTwoWays | B0_V6_emg | 4 | 24.9259 | 0 | 38.3475 | 0.65 |
| ConstructionObstacleTwoWays | B0_V6_full | 4 | 24.9259 | 0 | 38.3475 | 0.65 |
| ConstructionObstacleTwoWays | B0_V6_full_fixed_delay | 4 | 24.9259 | 0 | 38.3475 | 0.65 |
| ConstructionObstacleTwoWays | B0_V6_full_shuffled | 4 | 24.9259 | 0 | 38.3475 | 0.65 |
| ConstructionObstacleTwoWays | B0_V6_geom | 4 | 24.9259 | 0 | 38.3475 | 0.65 |
| ConstructionObstacleTwoWays | B0_V6_viscap | 4 | 24.9259 | 0 | 38.3475 | 0.65 |
| ConstructionObstacleTwoWays | B0_emg | 4 | 22.6849 | 0 | 38.35 | 0.593125 |
| NonSignalizedJunctionLeftTurnEnterFlow | B0 | 1 | 56.52 | 0 | 56.52 | 1 |
| NonSignalizedJunctionLeftTurnEnterFlow | B0_V6_emg | 1 | 56.52 | 0 | 56.52 | 1 |
| NonSignalizedJunctionLeftTurnEnterFlow | B0_V6_full | 1 | 56.52 | 0 | 56.52 | 1 |
| NonSignalizedJunctionLeftTurnEnterFlow | B0_V6_full_fixed_delay | 1 | 56.52 | 0 | 56.52 | 1 |
| NonSignalizedJunctionLeftTurnEnterFlow | B0_V6_full_shuffled | 1 | 56.52 | 0 | 56.52 | 1 |
| NonSignalizedJunctionLeftTurnEnterFlow | B0_V6_geom | 1 | 56.52 | 0 | 56.52 | 1 |
| NonSignalizedJunctionLeftTurnEnterFlow | B0_V6_viscap | 1 | 56.52 | 0 | 56.52 | 1 |
| NonSignalizedJunctionLeftTurnEnterFlow | B0_emg | 1 | 56.52 | 0 | 56.52 | 1 |
| CrossingBicycleFlow | B0 | 3 | 100 | 1 | 100 | 1 |
| CrossingBicycleFlow | B0_V6_emg | 3 | 100 | 1 | 100 | 1 |
| CrossingBicycleFlow | B0_V6_full | 3 | 100 | 1 | 100 | 1 |
| CrossingBicycleFlow | B0_V6_full_fixed_delay | 3 | 100 | 1 | 100 | 1 |
| CrossingBicycleFlow | B0_V6_full_shuffled | 3 | 100 | 1 | 100 | 1 |
| CrossingBicycleFlow | B0_V6_geom | 3 | 100 | 1 | 100 | 1 |
| CrossingBicycleFlow | B0_V6_viscap | 3 | 100 | 1 | 100 | 1 |
| CrossingBicycleFlow | B0_emg | 3 | 100 | 1 | 100 | 1 |
| HighwayCutIn | B0 | 1 | 100 | 1 | 100 | 1 |
| HighwayCutIn | B0_V6_emg | 1 | 100 | 1 | 100 | 1 |
| HighwayCutIn | B0_V6_full | 1 | 100 | 1 | 100 | 1 |
| HighwayCutIn | B0_V6_full_fixed_delay | 1 | 100 | 1 | 100 | 1 |
| HighwayCutIn | B0_V6_full_shuffled | 1 | 100 | 1 | 100 | 1 |
| HighwayCutIn | B0_V6_geom | 1 | 100 | 1 | 100 | 1 |
| HighwayCutIn | B0_V6_viscap | 1 | 100 | 1 | 100 | 1 |
| HighwayCutIn | B0_emg | 1 | 38.79 | 0 | 38.79 | 1 |
| SignalizedJunctionLeftTurn | B0 | 2 | 60 | 0 | 100 | 0.6 |
| SignalizedJunctionLeftTurn | B0_V6_emg | 2 | 62.93 | 0.5 | 71.55 | 0.8 |
| SignalizedJunctionLeftTurn | B0_V6_full | 2 | 62.93 | 0.5 | 71.55 | 0.8 |
| SignalizedJunctionLeftTurn | B0_V6_full_fixed_delay | 2 | 62.93 | 0.5 | 71.55 | 0.8 |
| SignalizedJunctionLeftTurn | B0_V6_full_shuffled | 2 | 62.93 | 0.5 | 71.55 | 0.8 |
| SignalizedJunctionLeftTurn | B0_V6_geom | 2 | 62.93 | 0.5 | 71.55 | 0.8 |
| SignalizedJunctionLeftTurn | B0_V6_viscap | 2 | 62.93 | 0.5 | 71.55 | 0.8 |
| SignalizedJunctionLeftTurn | B0_emg | 2 | 80 | 0.5 | 100 | 0.8 |
| NonSignalizedJunctionRightTurn | B0 | 1 | 31.2 | 0 | 100 | 0.312 |
| NonSignalizedJunctionRightTurn | B0_V6_emg | 1 | 31.2 | 0 | 100 | 0.312 |
| NonSignalizedJunctionRightTurn | B0_V6_full | 1 | 31.2 | 0 | 100 | 0.312 |
| NonSignalizedJunctionRightTurn | B0_V6_full_fixed_delay | 1 | 31.2 | 0 | 100 | 0.312 |
| NonSignalizedJunctionRightTurn | B0_V6_full_shuffled | 1 | 31.2 | 0 | 100 | 0.312 |
| NonSignalizedJunctionRightTurn | B0_V6_geom | 1 | 31.2 | 0 | 100 | 0.312 |
| NonSignalizedJunctionRightTurn | B0_V6_viscap | 1 | 31.2 | 0 | 100 | 0.312 |
| NonSignalizedJunctionRightTurn | B0_emg | 1 | 31.2 | 0 | 100 | 0.312 |
| OppositeVehicleTakingPriority | B0 | 1 | 25.35 | 0 | 100 | 0.2535 |
| OppositeVehicleTakingPriority | B0_V6_emg | 1 | 21.6 | 0 | 100 | 0.216 |
| OppositeVehicleTakingPriority | B0_V6_full | 1 | 21.6 | 0 | 100 | 0.216 |
| OppositeVehicleTakingPriority | B0_V6_full_fixed_delay | 1 | 36 | 0 | 100 | 0.36 |
| OppositeVehicleTakingPriority | B0_V6_full_shuffled | 1 | 21.6 | 0 | 100 | 0.216 |
| OppositeVehicleTakingPriority | B0_V6_geom | 1 | 21.6 | 0 | 100 | 0.216 |
| OppositeVehicleTakingPriority | B0_V6_viscap | 1 | 36 | 0 | 100 | 0.36 |
| OppositeVehicleTakingPriority | B0_emg | 1 | 60 | 0 | 100 | 0.6 |
