# Bench2Drive V6 evaluation

Prospective authorization absent. Descriptive results only.
No attempt ledger supplied. First-attempt selection and acquisition are unverified.

## Driving outcomes

SR and override rate are fractions.

| Arm | route_count | DS | SR | RC | IP | mean_plan_ms | p95_plan_ms | override_rate | preventive_steps | pulse_steps | tick_runtime | progress_failure |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B0 | 76 | 66.2021 | 0.394737 | 81.583 | 0.820052 | 0.985076 | 2.0208 | 0 | 0 | 0 | 20 | 24 |
| B0_V6_emg | 76 | 68.1373 | 0.447368 | 79.2533 | 0.857033 | 13.3864 | 24.7751 | 0.55706 | 0 | 1230 | 23 | 27 |
| B0_V6_full | 76 | 67.7227 | 0.421053 | 79.2137 | 0.854974 | 14.5723 | 28.1977 | 0.55192 | 1422 | 1247 | 23 | 27 |
| B0_V6_full_fixed_delay | 76 | 67.3078 | 0.421053 | 79.4746 | 0.843559 | 14.14 | 27.0375 | 0.558795 | 1078 | 1207 | 23 | 27 |
| B0_V6_full_shuffled | 76 | 66.4252 | 0.394737 | 79.2308 | 0.841737 | 13.9478 | 27.5133 | 0.558033 | 1317 | 1058 | 23 | 27 |
| B0_V6_geom | 76 | 65.6538 | 0.407895 | 78.6118 | 0.836249 | 14.3687 | 27.5371 | 0.56713 | 1223 | 1256 | 24 | 28 |
| B0_V6_viscap | 76 | 68.5715 | 0.447368 | 80.6905 | 0.850533 | 14.0222 | 25.3157 | 0.531083 | 1074 | 1257 | 21 | 25 |
| B0_emg | 76 | 64.4923 | 0.368421 | 79.1739 | 0.829138 | 10.4284 | 23.1711 | 0.369678 | 0 | 0 | 19 | 25 |


| Arm | ped | veh | lay | rl | stp | blk | tmo | dev | out |
|---|---|---|---|---|---|---|---|---|---|
| B0 | 1 | 22 | 14 | 0 | 5 | 0 | 0 | 4 | 1 |
| B0_V6_emg | 1 | 16 | 11 | 0 | 3 | 0 | 0 | 4 | 0 |
| B0_V6_full | 1 | 17 | 10 | 0 | 3 | 0 | 0 | 4 | 0 |
| B0_V6_full_fixed_delay | 1 | 19 | 11 | 0 | 3 | 0 | 0 | 4 | 0 |
| B0_V6_full_shuffled | 3 | 17 | 10 | 0 | 3 | 0 | 0 | 4 | 0 |
| B0_V6_geom | 1 | 21 | 12 | 0 | 3 | 0 | 0 | 4 | 0 |
| B0_V6_viscap | 1 | 17 | 12 | 0 | 3 | 0 | 0 | 4 | 0 |
| B0_emg | 3 | 18 | 11 | 0 | 5 | 2 | 0 | 4 | 0 |

## Paired differences

Resampled by family with 4000 draws and seed 419. Holm and IUT use one-sided p-values within each metric.

| Contrast | Metric | Estimate | 95% low | 95% high | p greater | p two-sided | Holm p | Town LOO min | Town LOO max |
|---|---|---|---|---|---|---|---|---|---|
| Delta_1 | DS | 1.52059 | -1.99006 | 5.2341 | 0.206698 | 0.413397 | 0.413397 | 1.1055 | 2.44538 |
| Delta_1 | SR | 0.0263158 | -0.0394737 | 0.0909091 | 0.282429 | 0.564859 | 0.564859 | 0.0142857 | 0.0357143 |
| Delta_1 | RC | -2.36934 | -5.35592 | 0.222598 | 0.965009 | 0.0704824 | 1 | -2.54643 | -1.55829 |
| Delta_1 | IP | 0.0349213 | 0.0055959 | 0.0672376 | 0.00974756 | 0.0194951 | 0.0194951 | 0.0233143 | 0.0456789 |
| Delta_2 | DS | -0.414648 | -2.4157 | 1.33332 | 0.668333 | 0.663834 | 0.668333 | -0.858287 | 0.253214 |
| Delta_2 | SR | -0.0263158 | -0.0704225 | 0 | 1 | 0.268433 | 1 | -0.0285714 | -0.0178571 |
| Delta_2 | RC | -0.0396053 | -0.104601 | 0 | 1 | 0.254436 | 1 | -0.086 | -0.0163014 |
| Delta_2 | IP | -0.00205921 | -0.0230448 | 0.0164874 | 0.584354 | 0.836291 | 0.584354 | -0.00643919 | 0.00285714 |
| Delta_3 | DS | 1.93524 | -1.20719 | 5.28381 | 0.125469 | 0.250937 | 0.376406 | 1.55569 | 2.19217 |
| Delta_3 | SR | 0.0526316 | 0 | 0.117647 | 0.0647338 | 0.129468 | 0.194201 | 0.0428571 | 0.0571429 |
| Delta_3 | RC | -2.32974 | -5.29771 | 0.240396 | 0.963759 | 0.0729818 | 1 | -2.50343 | -1.47229 |
| Delta_3 | IP | 0.0369805 | 0.0106659 | 0.0683614 | 0.000749813 | 0.00149963 | 0.00224944 | 0.0232143 | 0.0428217 |
| V6_full - V6_viscap | DS | -0.848812 | -3.65302 | 1.88667 | 0.732567 | 0.535366 | — | — | — |
| V6_full - V6_viscap | SR | -0.0263158 | -0.0804753 | 0.025641 | 0.906023 | 0.458385 | — | — | — |
| V6_full - V6_viscap | RC | -1.47684 | -4.06204 | 0.576211 | 0.909023 | 0.187453 | — | — | — |
| V6_full - V6_viscap | IP | 0.00444079 | -0.0170669 | 0.0255507 | 0.332417 | 0.664834 | — | — | — |
| V6_full - V6_geom | DS | 2.06891 | -0.494961 | 5.26588 | 0.0617346 | 0.123469 | — | — | — |
| V6_full - V6_geom | SR | 0.0131579 | -0.0289855 | 0.0606153 | 0.402649 | 0.805299 | — | — | — |
| V6_full - V6_geom | RC | 0.601842 | -0.334468 | 2.25538 | 0.322669 | 0.645339 | — | — | — |
| V6_full - V6_geom | IP | 0.018725 | -0.00405753 | 0.0454951 | 0.0587353 | 0.117471 | — | — | — |
| V6_full - V6_full_fixed_delay | DS | 0.414909 | -0.14056 | 1.30227 | 0.103224 | 0.206448 | — | — | — |
| V6_full - V6_full_fixed_delay | SR | 0 | 0 | 0 | 1 | 1 | — | — | — |
| V6_full - V6_full_fixed_delay | RC | -0.260921 | -1.90877 | 1.06523 | 0.634091 | 0.765309 | — | — | — |
| V6_full - V6_full_fixed_delay | IP | 0.0114145 | 0 | 0.0275016 | 0.0444889 | 0.0889778 | — | — | — |
| V6_full - V6_full_shuffled | DS | 1.29752 | -0.414056 | 3.77603 | 0.138715 | 0.277431 | — | — | — |
| V6_full - V6_full_shuffled | SR | 0.0263158 | 0 | 0.0666854 | 0.136216 | 0.272432 | — | — | — |
| V6_full - V6_full_shuffled | RC | -0.0171053 | -0.0955571 | 0.0523993 | 0.666583 | 0.694826 | — | — | — |
| V6_full - V6_full_shuffled | IP | 0.0132368 | -0.00389189 | 0.0379747 | 0.148713 | 0.297426 | — | — | — |
| V6_full - B0_emg_v5_frozen | DS | 3.23038 | -1.28475 | 7.92783 | 0.0852287 | 0.170457 | — | — | — |
| V6_full - B0_emg_v5_frozen | SR | 0.0526316 | -0.0361556 | 0.141218 | 0.164459 | 0.328918 | — | — | — |
| V6_full - B0_emg_v5_frozen | RC | 0.0397368 | -3.4776 | 3.56212 | 0.495876 | 0.991752 | — | — | — |
| V6_full - B0_emg_v5_frozen | IP | 0.0258355 | -0.00985951 | 0.0631943 | 0.0772307 | 0.154461 | — | — | — |


| Metric | Two-way IUT p | Three-way IUT p |
|---|---|---|
| DS | 0.668333 | 0.668333 |
| SR | 1 | 1 |
| RC | 1 | 1 |
| IP | 0.584354 | 0.584354 |

## Common construction sensitivity
### Confirmed construction in all primary arms (0 routes)
### No recorded setup removal in any primary arm (68 routes)

| Contrast | DS difference | SR difference |
|---|---|---|
| Delta_1 | 1.69948 | 0.0294118 |
| Delta_2 | -0.46343 | -0.0294118 |
| Delta_3 | 2.16291 | 0.0588235 |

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
| observed | 0 | 127596 | 126993 | 128462 | 128558 | 132979 | 126171 | — |
| occluder | 0 | 68712 | 69524 | 72197 | 70328 | 75347 | 72199 | — |
| conflict | 0 | 64665 | 65451 | 67986 | 66428 | 71190 | 68027 | — |
| reachable | 0 | 64665 | 65451 | 67986 | 66428 | 71190 | 68027 | — |
| proposed | 0 | 0 | 1709 | 1375 | 1578 | 1500 | 1382 | — |
| verified | 0 | 0 | 1422 | 1078 | 1317 | 1223 | 1074 | — |
| selected | 0 | 0 | 1422 | 1078 | 1317 | 1223 | 1074 | — |
| issued | 0 | 0 | 1422 | 1078 | 1317 | 1223 | 1074 | — |
| feedback | 0 | 0 | 1422 | 1078 | 1317 | 1223 | 1074 | — |
| perception_supported | 0 | 127596 | 126993 | 128462 | 128558 | 132979 | 126171 | — |
| occlusion_locus_detected | 0 | 68712 | 69524 | 72197 | 70328 | 75347 | 72199 | — |
| conflict_reachable | 0 | 64665 | 65451 | 67986 | 66428 | 71190 | 68027 | — |
| waiting_loses_feasibility | 0 | 0 | 3309 | 2422 | 3246 | 3062 | 1448 | — |
| preparation_feasible | 0 | 0 | 2755 | 1999 | 2727 | 2505 | 1108 | — |
| preparation_preferred | 0 | 0 | 4400 | 2638 | 4190 | 4552 | 1448 | — |
| native_command_changed | 0 | 0 | 14556 | 14221 | 14633 | 14335 | 1382 | — |
| applied_control_changed | 0 | 73333 | 72338 | 74137 | 73916 | 77774 | 69223 | — |

## Nested opportunity funnel

| Stage | B0 | B0_V6_emg | B0_V6_full | B0_V6_full_fixed_delay | B0_V6_full_shuffled | B0_V6_geom | B0_V6_viscap | B0_emg |
|---|---|---|---|---|---|---|---|---|
| perception_supported | 0 | 127596 | 126993 | 128462 | 128558 | 132979 | 126171 | — |
| occlusion_locus_detected | 0 | 64665 | 65451 | 67986 | 66428 | 71190 | 68027 | — |
| conflict_reachable | 0 | 64665 | 65451 | 67986 | 66428 | 71190 | 68027 | — |
| waiting_loses_feasibility | 0 | 0 | 3309 | 2422 | 3246 | 3062 | 1448 | — |
| preparation_feasible | 0 | 0 | 2755 | 1999 | 2727 | 2505 | 1108 | — |
| preparation_preferred | 0 | 0 | 1422 | 1078 | 1317 | 1223 | 1108 | — |
| proposed | 0 | 0 | 1422 | 1078 | 1317 | 1223 | 1074 | — |
| verified | 0 | 0 | 1422 | 1078 | 1317 | 1223 | 1074 | — |
| selected | 0 | 0 | 1422 | 1078 | 1317 | 1223 | 1074 | — |
| issued | 0 | 0 | 1422 | 1078 | 1317 | 1223 | 1074 | — |
| feedback | 0 | 0 | 1422 | 1078 | 1317 | 1223 | 1074 | — |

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
| VehicleTurningRoutePedestrian | B0_V6_full_shuffled | 3 | 59.1967 | 0.333333 | 84.1967 | 0.75 |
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
| SequentialLaneChange | B0_V6_full | 1 | 60 | 0 | 100 | 0.6 |
| SequentialLaneChange | B0_V6_full_fixed_delay | 1 | 60 | 0 | 100 | 0.6 |
| SequentialLaneChange | B0_V6_full_shuffled | 1 | 60 | 0 | 100 | 0.6 |
| SequentialLaneChange | B0_V6_geom | 1 | 100 | 1 | 100 | 1 |
| SequentialLaneChange | B0_V6_viscap | 1 | 100 | 1 | 100 | 1 |
| SequentialLaneChange | B0_emg | 1 | 60 | 0 | 100 | 0.6 |
| DynamicObjectCrossing | B0 | 3 | 83.3333 | 0.666667 | 100 | 0.833333 |
| DynamicObjectCrossing | B0_V6_emg | 3 | 83.3333 | 0.666667 | 100 | 0.833333 |
| DynamicObjectCrossing | B0_V6_full | 3 | 83.3333 | 0.666667 | 100 | 0.833333 |
| DynamicObjectCrossing | B0_V6_full_fixed_delay | 3 | 83.3333 | 0.666667 | 100 | 0.833333 |
| DynamicObjectCrossing | B0_V6_full_shuffled | 3 | 83.3333 | 0.666667 | 100 | 0.833333 |
| DynamicObjectCrossing | B0_V6_geom | 3 | 83.3333 | 0.666667 | 100 | 0.833333 |
| DynamicObjectCrossing | B0_V6_viscap | 3 | 83.3333 | 0.666667 | 100 | 0.833333 |
| DynamicObjectCrossing | B0_emg | 3 | 50 | 0 | 100 | 0.5 |
| ConstructionObstacle | B0 | 4 | 26.7816 | 0 | 41.2025 | 0.65 |
| ConstructionObstacle | B0_V6_emg | 4 | 26.7816 | 0 | 41.2025 | 0.65 |
| ConstructionObstacle | B0_V6_full | 4 | 26.7816 | 0 | 41.2025 | 0.65 |
| ConstructionObstacle | B0_V6_full_fixed_delay | 4 | 26.6598 | 0 | 41.015 | 0.65 |
| ConstructionObstacle | B0_V6_full_shuffled | 4 | 26.5363 | 0 | 40.825 | 0.65 |
| ConstructionObstacle | B0_V6_geom | 4 | 27.0319 | 0 | 41.5875 | 0.65 |
| ConstructionObstacle | B0_V6_viscap | 4 | 26.5363 | 0 | 40.825 | 0.65 |
| ConstructionObstacle | B0_emg | 4 | 26.624 | 0 | 40.96 | 0.65 |
| Accident | B0 | 3 | 33.7367 | 0 | 33.7367 | 1 |
| Accident | B0_V6_emg | 3 | 31.9767 | 0 | 31.9767 | 1 |
| Accident | B0_V6_full | 3 | 31.9767 | 0 | 31.9767 | 1 |
| Accident | B0_V6_full_fixed_delay | 3 | 31.9767 | 0 | 31.9767 | 1 |
| Accident | B0_V6_full_shuffled | 3 | 31.9767 | 0 | 31.9767 | 1 |
| Accident | B0_V6_geom | 3 | 31.9767 | 0 | 31.9767 | 1 |
| Accident | B0_V6_viscap | 3 | 31.9767 | 0 | 31.9767 | 1 |
| Accident | B0_emg | 3 | 27.7033 | 0 | 27.7033 | 1 |
| ParkedObstacle | B0 | 1 | 36.9 | 0 | 36.9 | 1 |
| ParkedObstacle | B0_V6_emg | 1 | 36.9 | 0 | 36.9 | 1 |
| ParkedObstacle | B0_V6_full | 1 | 36.9 | 0 | 36.9 | 1 |
| ParkedObstacle | B0_V6_full_fixed_delay | 1 | 36.9 | 0 | 36.9 | 1 |
| ParkedObstacle | B0_V6_full_shuffled | 1 | 36.9 | 0 | 36.9 | 1 |
| ParkedObstacle | B0_V6_geom | 1 | 36.9 | 0 | 36.9 | 1 |
| ParkedObstacle | B0_V6_viscap | 1 | 36.9 | 0 | 36.9 | 1 |
| ParkedObstacle | B0_emg | 1 | 29.39 | 0 | 29.39 | 1 |
| HazardAtSideLaneTwoWays | B0 | 3 | 69.7942 | 0.666667 | 87.73 | 0.716161 |
| HazardAtSideLaneTwoWays | B0_V6_emg | 3 | 63.1467 | 0.333333 | 84.48 | 0.786667 |
| HazardAtSideLaneTwoWays | B0_V6_full | 3 | 71.1467 | 0.333333 | 84.48 | 0.866667 |
| HazardAtSideLaneTwoWays | B0_V6_full_fixed_delay | 3 | 65.3333 | 0.333333 | 100 | 0.653333 |
| HazardAtSideLaneTwoWays | B0_V6_full_shuffled | 3 | 57.8133 | 0 | 84.48 | 0.733333 |
| HazardAtSideLaneTwoWays | B0_V6_geom | 3 | 41.8133 | 0 | 84.48 | 0.573333 |
| HazardAtSideLaneTwoWays | B0_V6_viscap | 3 | 67.6767 | 0.333333 | 88.7333 | 0.75 |
| HazardAtSideLaneTwoWays | B0_emg | 3 | 78.6667 | 0.666667 | 100 | 0.786667 |
| VehicleOpensDoorTwoWays | B0 | 4 | 60 | 0 | 100 | 0.6 |
| VehicleOpensDoorTwoWays | B0_V6_emg | 4 | 60 | 0 | 100 | 0.6 |
| VehicleOpensDoorTwoWays | B0_V6_full | 4 | 60 | 0 | 100 | 0.6 |
| VehicleOpensDoorTwoWays | B0_V6_full_fixed_delay | 4 | 60 | 0 | 100 | 0.6 |
| VehicleOpensDoorTwoWays | B0_V6_full_shuffled | 4 | 60 | 0 | 100 | 0.6 |
| VehicleOpensDoorTwoWays | B0_V6_geom | 4 | 54 | 0 | 100 | 0.54 |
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
| MergerIntoSlowTrafficV2 | B0_V6_emg | 2 | 46.515 | 0 | 77.525 | 0.6 |
| MergerIntoSlowTrafficV2 | B0_V6_full | 2 | 46.158 | 0 | 76.93 | 0.6 |
| MergerIntoSlowTrafficV2 | B0_V6_full_fixed_delay | 2 | 46.158 | 0 | 76.93 | 0.6 |
| MergerIntoSlowTrafficV2 | B0_V6_full_shuffled | 2 | 46.038 | 0 | 76.73 | 0.6 |
| MergerIntoSlowTrafficV2 | B0_V6_geom | 2 | 46.158 | 0 | 76.93 | 0.6 |
| MergerIntoSlowTrafficV2 | B0_V6_viscap | 2 | 68 | 0.5 | 100 | 0.68 |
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
| AccidentTwoWays | B0 | 4 | 39.75 | 0 | 39.75 | 1 |
| AccidentTwoWays | B0_V6_emg | 4 | 38.3725 | 0 | 38.3725 | 1 |
| AccidentTwoWays | B0_V6_full | 4 | 38.3725 | 0 | 38.3725 | 1 |
| AccidentTwoWays | B0_V6_full_fixed_delay | 4 | 38.3725 | 0 | 38.3725 | 1 |
| AccidentTwoWays | B0_V6_full_shuffled | 4 | 38.3725 | 0 | 38.3725 | 1 |
| AccidentTwoWays | B0_V6_geom | 4 | 38.3725 | 0 | 38.3725 | 1 |
| AccidentTwoWays | B0_V6_viscap | 4 | 38.3725 | 0 | 38.3725 | 1 |
| AccidentTwoWays | B0_emg | 4 | 31.1375 | 0 | 31.1375 | 1 |
| ParkedObstacleTwoWays | B0 | 3 | 43.5733 | 0 | 43.5733 | 1 |
| ParkedObstacleTwoWays | B0_V6_emg | 3 | 42.2867 | 0 | 42.2867 | 1 |
| ParkedObstacleTwoWays | B0_V6_full | 3 | 41.68 | 0 | 41.68 | 1 |
| ParkedObstacleTwoWays | B0_V6_full_fixed_delay | 3 | 42.2867 | 0 | 42.2867 | 1 |
| ParkedObstacleTwoWays | B0_V6_full_shuffled | 3 | 42.2867 | 0 | 42.2867 | 1 |
| ParkedObstacleTwoWays | B0_V6_geom | 3 | 42.2867 | 0 | 42.2867 | 1 |
| ParkedObstacleTwoWays | B0_V6_viscap | 3 | 42.2867 | 0 | 42.2867 | 1 |
| ParkedObstacleTwoWays | B0_emg | 3 | 35.2533 | 0 | 35.2533 | 1 |
| NonSignalizedJunctionLeftTurn | B0 | 4 | 59 | 0 | 100 | 0.59 |
| NonSignalizedJunctionLeftTurn | B0_V6_emg | 4 | 67.0455 | 0.25 | 86.7425 | 0.75 |
| NonSignalizedJunctionLeftTurn | B0_V6_full | 4 | 67.0455 | 0.25 | 86.7425 | 0.75 |
| NonSignalizedJunctionLeftTurn | B0_V6_full_fixed_delay | 4 | 67.0455 | 0.25 | 86.7425 | 0.75 |
| NonSignalizedJunctionLeftTurn | B0_V6_full_shuffled | 4 | 67.0455 | 0.25 | 86.7425 | 0.75 |
| NonSignalizedJunctionLeftTurn | B0_V6_geom | 4 | 48.896 | 0 | 73.16 | 0.65 |
| NonSignalizedJunctionLeftTurn | B0_V6_viscap | 4 | 75 | 0.25 | 100 | 0.75 |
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
| HazardAtSideLane | B0 | 1 | 36 | 0 | 100 | 0.36 |
| HazardAtSideLane | B0_V6_emg | 1 | 36 | 0 | 100 | 0.36 |
| HazardAtSideLane | B0_V6_full | 1 | 21.6 | 0 | 100 | 0.216 |
| HazardAtSideLane | B0_V6_full_fixed_delay | 1 | 15.5952 | 0 | 72.2 | 0.216 |
| HazardAtSideLane | B0_V6_full_shuffled | 1 | 36 | 0 | 100 | 0.36 |
| HazardAtSideLane | B0_V6_geom | 1 | 14.04 | 0 | 100 | 0.1404 |
| HazardAtSideLane | B0_V6_viscap | 1 | 21.6 | 0 | 100 | 0.216 |
| HazardAtSideLane | B0_emg | 1 | 60 | 0 | 100 | 0.6 |
| ConstructionObstacleTwoWays | B0 | 4 | 25.5401 | 0 | 39.2925 | 0.65 |
| ConstructionObstacleTwoWays | B0_V6_emg | 4 | 23.3068 | 0 | 39.48 | 0.593125 |
| ConstructionObstacleTwoWays | B0_V6_full | 4 | 25.662 | 0 | 39.48 | 0.65 |
| ConstructionObstacleTwoWays | B0_V6_full_fixed_delay | 4 | 23.3068 | 0 | 39.48 | 0.593125 |
| ConstructionObstacleTwoWays | B0_V6_full_shuffled | 4 | 25.662 | 0 | 39.48 | 0.65 |
| ConstructionObstacleTwoWays | B0_V6_geom | 4 | 23.6869 | 0 | 40.7875 | 0.593125 |
| ConstructionObstacleTwoWays | B0_V6_viscap | 4 | 23.3068 | 0 | 39.48 | 0.593125 |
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
| SignalizedJunctionLeftTurn | B0_V6_emg | 2 | 63.371 | 0.5 | 72.285 | 0.8 |
| SignalizedJunctionLeftTurn | B0_V6_full | 2 | 63.371 | 0.5 | 72.285 | 0.8 |
| SignalizedJunctionLeftTurn | B0_V6_full_fixed_delay | 2 | 63.371 | 0.5 | 72.285 | 0.8 |
| SignalizedJunctionLeftTurn | B0_V6_full_shuffled | 2 | 63.371 | 0.5 | 72.285 | 0.8 |
| SignalizedJunctionLeftTurn | B0_V6_geom | 2 | 63.371 | 0.5 | 72.285 | 0.8 |
| SignalizedJunctionLeftTurn | B0_V6_viscap | 2 | 63.371 | 0.5 | 72.285 | 0.8 |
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
| OppositeVehicleTakingPriority | B0_V6_emg | 1 | 100 | 1 | 100 | 1 |
| OppositeVehicleTakingPriority | B0_V6_full | 1 | 100 | 1 | 100 | 1 |
| OppositeVehicleTakingPriority | B0_V6_full_fixed_delay | 1 | 100 | 1 | 100 | 1 |
| OppositeVehicleTakingPriority | B0_V6_full_shuffled | 1 | 100 | 1 | 100 | 1 |
| OppositeVehicleTakingPriority | B0_V6_geom | 1 | 100 | 1 | 100 | 1 |
| OppositeVehicleTakingPriority | B0_V6_viscap | 1 | 100 | 1 | 100 | 1 |
| OppositeVehicleTakingPriority | B0_emg | 1 | 60 | 0 | 100 | 0.6 |
