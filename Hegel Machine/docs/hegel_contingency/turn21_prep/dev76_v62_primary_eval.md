# Bench2Drive V6 evaluation

Prospective authorization absent. Descriptive results only.
No attempt ledger supplied. First-attempt selection and acquisition are unverified.

## Driving outcomes

SR and override rate are fractions.

| Arm | route_count | DS | SR | RC | IP | mean_plan_ms | p95_plan_ms | override_rate | preventive_steps | pulse_steps | tick_runtime | progress_failure |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B0 | 76 | 66.2021 | 0.394737 | 81.583 | 0.820052 | 0.985076 | 2.0208 | 0 | 0 | 0 | 20 | 24 |
| B0_V6_emg | 76 | 68.1373 | 0.447368 | 79.2533 | 0.857033 | 13.3556 | 24.9813 | 0.557153 | 0 | 1234 | 23 | 27 |
| B0_V6_full | 76 | 67.6001 | 0.421053 | 79.2137 | 0.85198 | 21.402 | 79.2866 | 0.556676 | 1304 | 1181 | 23 | 27 |
| B0_V6_viscap | 76 | 68.5715 | 0.447368 | 80.6905 | 0.850533 | 13.7461 | 24.9154 | 0.530079 | 1061 | 1257 | 21 | 25 |
| B0_emg | 76 | 64.4923 | 0.368421 | 79.1739 | 0.829138 | 10.4284 | 23.1711 | 0.369678 | 0 | 0 | 19 | 25 |


| Arm | ped | veh | lay | rl | stp | blk | tmo | dev | out |
|---|---|---|---|---|---|---|---|---|---|
| B0 | 1 | 22 | 14 | 0 | 5 | 0 | 0 | 4 | 1 |
| B0_V6_emg | 1 | 16 | 11 | 0 | 3 | 0 | 0 | 4 | 0 |
| B0_V6_full | 1 | 17 | 11 | 0 | 3 | 0 | 0 | 4 | 0 |
| B0_V6_viscap | 1 | 17 | 12 | 0 | 3 | 0 | 0 | 4 | 0 |
| B0_emg | 3 | 18 | 11 | 0 | 5 | 2 | 0 | 4 | 0 |

## Paired differences

Resampled by family with 4000 draws and seed 419. Holm and IUT use one-sided p-values within each metric.

| Contrast | Metric | Estimate | 95% low | 95% high | p greater | p two-sided | Holm p | Town LOO min | Town LOO max |
|---|---|---|---|---|---|---|---|---|---|
| Delta_1 | DS | 1.39803 | -2.41075 | 5.41132 | 0.247438 | 0.494876 | 0.494876 | 0.972436 | 2.4431 |
| Delta_1 | SR | 0.0263158 | -0.0454545 | 0.1 | 0.305174 | 0.610347 | 0.610347 | 0.0142857 | 0.0357143 |
| Delta_1 | RC | -2.36934 | -5.32204 | 0.207224 | 0.966008 | 0.0684829 | 1 | -2.54643 | -1.55829 |
| Delta_1 | IP | 0.0319278 | -0.00180341 | 0.0676033 | 0.0349913 | 0.0699825 | 0.0699825 | 0.0168143 | 0.0456789 |
| Delta_2 | DS | -0.537204 | -2.52357 | 1.18718 | 0.71807 | 0.564359 | 0.71807 | -0.984155 | 0.250938 |
| Delta_2 | SR | -0.0263158 | -0.0704225 | 0 | 1 | 0.244939 | 1 | -0.0285714 | -0.0178571 |
| Delta_2 | RC | -0.0396053 | -0.101642 | 0.00844481 | 0.95951 | 0.107973 | 1 | -0.086 | -0.0228 |
| Delta_2 | IP | -0.00505263 | -0.0250146 | 0.0122235 | 0.704324 | 0.609848 | 0.704324 | -0.00951351 | 0.00285714 |
| Delta_3 | DS | 1.93524 | -1.20719 | 5.28381 | 0.125469 | 0.250937 | 0.376406 | 1.55569 | 2.19217 |
| Delta_3 | SR | 0.0526316 | 0 | 0.117647 | 0.0647338 | 0.129468 | 0.194201 | 0.0428571 | 0.0571429 |
| Delta_3 | RC | -2.32974 | -5.29771 | 0.240396 | 0.963759 | 0.0729818 | 1 | -2.50343 | -1.47229 |
| Delta_3 | IP | 0.0369805 | 0.0106659 | 0.0683614 | 0.000749813 | 0.00149963 | 0.00224944 | 0.0232143 | 0.0428217 |
| V6_full - V6_viscap | DS | -0.971368 | -3.18379 | 0.867627 | 0.829043 | 0.342414 | — | — | — |
| V6_full - V6_viscap | SR | -0.0263158 | -0.0684932 | 0 | 1 | 0.270932 | — | — | — |
| V6_full - V6_viscap | RC | -1.47684 | -4.03809 | 0.585963 | 0.912272 | 0.177456 | — | — | — |
| V6_full - V6_viscap | IP | 0.00144737 | -0.0135215 | 0.016215 | 0.419645 | 0.83929 | — | — | — |
| V6_full - B0_emg_v5_frozen | DS | 3.10782 | -1.65624 | 8.07488 | 0.104224 | 0.208448 | — | — | — |
| V6_full - B0_emg_v5_frozen | SR | 0.0526316 | -0.0416667 | 0.150685 | 0.179705 | 0.35941 | — | — | — |
| V6_full - B0_emg_v5_frozen | RC | 0.0397368 | -3.46855 | 3.54703 | 0.498125 | 0.996251 | — | — | — |
| V6_full - B0_emg_v5_frozen | IP | 0.0228421 | -0.0156188 | 0.0636637 | 0.124469 | 0.248938 | — | — | — |


| Metric | Two-way IUT p | Three-way IUT p |
|---|---|---|
| DS | 0.71807 | 0.71807 |
| SR | 1 | 1 |
| RC | 0.966008 | 0.966008 |
| IP | 0.704324 | 0.704324 |

## Common construction sensitivity
### Confirmed construction in all primary arms (0 routes)
### No recorded setup removal in any primary arm (68 routes)

| Contrast | DS difference | SR difference |
|---|---|---|
| Delta_1 | 1.56251 | 0.0294118 |
| Delta_2 | -0.600404 | -0.0294118 |
| Delta_3 | 2.16291 | 0.0588235 |

## Scenario construction

| Arm | routes | scenario_requested | trigger_unknown | scenario_constructed | scenario_removed_on_setup_failure | construction_unknown | trigger_reached | route_ended_before_trigger |
|---|---|---|---|---|---|---|---|---|
| B0 | 76 | 76 | 76 | 0 | 8 | 68 | 0 | 0 |
| B0_V6_emg | 76 | 76 | 76 | 0 | 8 | 68 | 0 | 0 |
| B0_V6_full | 76 | 76 | 76 | 0 | 8 | 68 | 0 | 0 |
| B0_V6_viscap | 76 | 76 | 76 | 0 | 8 | 68 | 0 | 0 |
| B0_emg | 76 | 76 | 76 | 0 | 0 | 76 | 0 | 0 |

## Opportunity counts

| Stage | B0 | B0_V6_emg | B0_V6_full | B0_V6_viscap | B0_emg |
|---|---|---|---|---|---|
| observed | 0 | 127594 | 128749 | 126229 | — |
| occluder | 0 | 68663 | 69750 | 72087 | — |
| conflict | 0 | 64584 | 65391 | 67977 | — |
| reachable | 0 | 64584 | 65391 | 67977 | — |
| proposed | 0 | 0 | 1304 | 1378 | — |
| verified | 0 | 0 | 1304 | 1061 | — |
| selected | 0 | 0 | 1304 | 1061 | — |
| issued | 0 | 0 | 1304 | 1061 | — |
| feedback | 0 | 0 | 1304 | 1061 | — |
| perception_supported | 0 | 127594 | 128749 | 126229 | — |
| occlusion_locus_detected | 0 | 68663 | 69750 | 72087 | — |
| conflict_reachable | 0 | 64584 | 65391 | 67977 | — |
| waiting_loses_feasibility | 0 | 0 | 3624 | 1444 | — |
| preparation_feasible | 0 | 0 | 12639 | 1094 | — |
| preparation_preferred | 0 | 0 | 2152 | 1444 | — |
| native_command_changed | 0 | 0 | 12639 | 1378 | — |
| applied_control_changed | 0 | 73362 | 74098 | 69090 | — |

## Nested opportunity funnel

| Stage | B0 | B0_V6_emg | B0_V6_full | B0_V6_viscap | B0_emg |
|---|---|---|---|---|---|
| perception_supported | 0 | 127594 | 128749 | 126229 | — |
| occlusion_locus_detected | 0 | 64584 | 65391 | 67977 | — |
| conflict_reachable | 0 | 64584 | 65391 | 67977 | — |
| waiting_loses_feasibility | 0 | 0 | 3624 | 1444 | — |
| preparation_feasible | 0 | 0 | 3264 | 1094 | — |
| preparation_preferred | 0 | 0 | 1946 | 1094 | — |
| proposed | 0 | 0 | 1128 | 1061 | — |
| verified | 0 | 0 | 1128 | 1061 | — |
| selected | 0 | 0 | 1128 | 1061 | — |
| issued | 0 | 0 | 1128 | 1061 | — |
| feedback | 0 | 0 | 1128 | 1061 | — |

## Outcomes by scenario type

| Scenario | Arm | Routes | DS | SR | RC | IP |
|---|---|---|---|---|---|---|
| VehicleTurningRoute | B0 | 1 | 60 | 0 | 100 | 0.6 |
| VehicleTurningRoute | B0_V6_emg | 1 | 60 | 0 | 100 | 0.6 |
| VehicleTurningRoute | B0_V6_full | 1 | 60 | 0 | 100 | 0.6 |
| VehicleTurningRoute | B0_V6_viscap | 1 | 60 | 0 | 100 | 0.6 |
| VehicleTurningRoute | B0_emg | 1 | 100 | 1 | 100 | 1 |
| VehicleTurningRoutePedestrian | B0 | 3 | 84.1967 | 0.666667 | 84.1967 | 1 |
| VehicleTurningRoutePedestrian | B0_V6_emg | 3 | 84.1967 | 0.666667 | 84.1967 | 1 |
| VehicleTurningRoutePedestrian | B0_V6_full | 3 | 84.1967 | 0.666667 | 84.1967 | 1 |
| VehicleTurningRoutePedestrian | B0_V6_viscap | 3 | 84.1967 | 0.666667 | 84.1967 | 1 |
| VehicleTurningRoutePedestrian | B0_emg | 3 | 84.1967 | 0.666667 | 84.1967 | 1 |
| InterurbanActorFlow | B0 | 4 | 100 | 1 | 100 | 1 |
| InterurbanActorFlow | B0_V6_emg | 4 | 100 | 1 | 100 | 1 |
| InterurbanActorFlow | B0_V6_full | 4 | 100 | 1 | 100 | 1 |
| InterurbanActorFlow | B0_V6_viscap | 4 | 100 | 1 | 100 | 1 |
| InterurbanActorFlow | B0_emg | 4 | 100 | 1 | 100 | 1 |
| VanillaSignalizedTurnEncounterGreenLight | B0 | 1 | 38.79 | 0 | 38.79 | 1 |
| VanillaSignalizedTurnEncounterGreenLight | B0_V6_emg | 1 | 38.79 | 0 | 38.79 | 1 |
| VanillaSignalizedTurnEncounterGreenLight | B0_V6_full | 1 | 38.79 | 0 | 38.79 | 1 |
| VanillaSignalizedTurnEncounterGreenLight | B0_V6_viscap | 1 | 38.79 | 0 | 38.79 | 1 |
| VanillaSignalizedTurnEncounterGreenLight | B0_emg | 1 | 38.79 | 0 | 38.79 | 1 |
| VanillaSignalizedTurnEncounterRedLight | B0 | 2 | 100 | 1 | 100 | 1 |
| VanillaSignalizedTurnEncounterRedLight | B0_V6_emg | 2 | 100 | 1 | 100 | 1 |
| VanillaSignalizedTurnEncounterRedLight | B0_V6_full | 2 | 100 | 1 | 100 | 1 |
| VanillaSignalizedTurnEncounterRedLight | B0_V6_viscap | 2 | 100 | 1 | 100 | 1 |
| VanillaSignalizedTurnEncounterRedLight | B0_emg | 2 | 65.535 | 0.5 | 65.535 | 1 |
| VanillaNonSignalizedTurn | B0 | 2 | 100 | 1 | 100 | 1 |
| VanillaNonSignalizedTurn | B0_V6_emg | 2 | 100 | 1 | 100 | 1 |
| VanillaNonSignalizedTurn | B0_V6_full | 2 | 100 | 1 | 100 | 1 |
| VanillaNonSignalizedTurn | B0_V6_viscap | 2 | 100 | 1 | 100 | 1 |
| VanillaNonSignalizedTurn | B0_emg | 2 | 100 | 1 | 100 | 1 |
| SequentialLaneChange | B0 | 1 | 60 | 0 | 100 | 0.6 |
| SequentialLaneChange | B0_V6_emg | 1 | 100 | 1 | 100 | 1 |
| SequentialLaneChange | B0_V6_full | 1 | 100 | 1 | 100 | 1 |
| SequentialLaneChange | B0_V6_viscap | 1 | 100 | 1 | 100 | 1 |
| SequentialLaneChange | B0_emg | 1 | 60 | 0 | 100 | 0.6 |
| DynamicObjectCrossing | B0 | 3 | 83.3333 | 0.666667 | 100 | 0.833333 |
| DynamicObjectCrossing | B0_V6_emg | 3 | 83.3333 | 0.666667 | 100 | 0.833333 |
| DynamicObjectCrossing | B0_V6_full | 3 | 83.3333 | 0.666667 | 100 | 0.833333 |
| DynamicObjectCrossing | B0_V6_viscap | 3 | 83.3333 | 0.666667 | 100 | 0.833333 |
| DynamicObjectCrossing | B0_emg | 3 | 50 | 0 | 100 | 0.5 |
| ConstructionObstacle | B0 | 4 | 26.7816 | 0 | 41.2025 | 0.65 |
| ConstructionObstacle | B0_V6_emg | 4 | 26.7816 | 0 | 41.2025 | 0.65 |
| ConstructionObstacle | B0_V6_full | 4 | 26.6598 | 0 | 41.015 | 0.65 |
| ConstructionObstacle | B0_V6_viscap | 4 | 26.5363 | 0 | 40.825 | 0.65 |
| ConstructionObstacle | B0_emg | 4 | 26.624 | 0 | 40.96 | 0.65 |
| Accident | B0 | 3 | 33.7367 | 0 | 33.7367 | 1 |
| Accident | B0_V6_emg | 3 | 31.9767 | 0 | 31.9767 | 1 |
| Accident | B0_V6_full | 3 | 31.5433 | 0 | 31.5433 | 1 |
| Accident | B0_V6_viscap | 3 | 31.9767 | 0 | 31.9767 | 1 |
| Accident | B0_emg | 3 | 27.7033 | 0 | 27.7033 | 1 |
| ParkedObstacle | B0 | 1 | 36.9 | 0 | 36.9 | 1 |
| ParkedObstacle | B0_V6_emg | 1 | 36.9 | 0 | 36.9 | 1 |
| ParkedObstacle | B0_V6_full | 1 | 36.9 | 0 | 36.9 | 1 |
| ParkedObstacle | B0_V6_viscap | 1 | 36.9 | 0 | 36.9 | 1 |
| ParkedObstacle | B0_emg | 1 | 29.39 | 0 | 29.39 | 1 |
| HazardAtSideLaneTwoWays | B0 | 3 | 69.7942 | 0.666667 | 87.73 | 0.716161 |
| HazardAtSideLaneTwoWays | B0_V6_emg | 3 | 63.1467 | 0.333333 | 84.48 | 0.786667 |
| HazardAtSideLaneTwoWays | B0_V6_full | 3 | 58.0633 | 0 | 84.73 | 0.733333 |
| HazardAtSideLaneTwoWays | B0_V6_viscap | 3 | 67.6767 | 0.333333 | 88.7333 | 0.75 |
| HazardAtSideLaneTwoWays | B0_emg | 3 | 78.6667 | 0.666667 | 100 | 0.786667 |
| VehicleOpensDoorTwoWays | B0 | 4 | 60 | 0 | 100 | 0.6 |
| VehicleOpensDoorTwoWays | B0_V6_emg | 4 | 60 | 0 | 100 | 0.6 |
| VehicleOpensDoorTwoWays | B0_V6_full | 4 | 60 | 0 | 100 | 0.6 |
| VehicleOpensDoorTwoWays | B0_V6_viscap | 4 | 60 | 0 | 100 | 0.6 |
| VehicleOpensDoorTwoWays | B0_emg | 4 | 60 | 0 | 100 | 0.6 |
| StaticCutIn | B0 | 2 | 100 | 1 | 100 | 1 |
| StaticCutIn | B0_V6_emg | 2 | 100 | 1 | 100 | 1 |
| StaticCutIn | B0_V6_full | 2 | 100 | 1 | 100 | 1 |
| StaticCutIn | B0_V6_viscap | 2 | 100 | 1 | 100 | 1 |
| StaticCutIn | B0_emg | 2 | 100 | 1 | 100 | 1 |
| HardBreakRoute | B0 | 1 | 100 | 1 | 100 | 1 |
| HardBreakRoute | B0_V6_emg | 1 | 100 | 1 | 100 | 1 |
| HardBreakRoute | B0_V6_full | 1 | 100 | 1 | 100 | 1 |
| HardBreakRoute | B0_V6_viscap | 1 | 100 | 1 | 100 | 1 |
| HardBreakRoute | B0_emg | 1 | 100 | 1 | 100 | 1 |
| ControlLoss | B0 | 4 | 100 | 1 | 100 | 1 |
| ControlLoss | B0_V6_emg | 4 | 100 | 1 | 100 | 1 |
| ControlLoss | B0_V6_full | 4 | 100 | 1 | 100 | 1 |
| ControlLoss | B0_V6_viscap | 4 | 100 | 1 | 100 | 1 |
| ControlLoss | B0_emg | 4 | 100 | 1 | 100 | 1 |
| MergerIntoSlowTrafficV2 | B0 | 2 | 48 | 0 | 100 | 0.48 |
| MergerIntoSlowTrafficV2 | B0_V6_emg | 2 | 46.515 | 0 | 77.525 | 0.6 |
| MergerIntoSlowTrafficV2 | B0_V6_full | 2 | 46.275 | 0 | 77.125 | 0.6 |
| MergerIntoSlowTrafficV2 | B0_V6_viscap | 2 | 68 | 0.5 | 100 | 0.68 |
| MergerIntoSlowTrafficV2 | B0_emg | 2 | 48 | 0 | 100 | 0.48 |
| ParkingCrossingPedestrian | B0 | 1 | 100 | 1 | 100 | 1 |
| ParkingCrossingPedestrian | B0_V6_emg | 1 | 100 | 1 | 100 | 1 |
| ParkingCrossingPedestrian | B0_V6_full | 1 | 100 | 1 | 100 | 1 |
| ParkingCrossingPedestrian | B0_V6_viscap | 1 | 100 | 1 | 100 | 1 |
| ParkingCrossingPedestrian | B0_emg | 1 | 100 | 1 | 100 | 1 |
| T_Junction | B0 | 3 | 71 | 0.333333 | 100 | 0.71 |
| T_Junction | B0_V6_emg | 3 | 71 | 0.333333 | 100 | 0.71 |
| T_Junction | B0_V6_full | 3 | 81.6667 | 0.333333 | 100 | 0.816667 |
| T_Junction | B0_V6_viscap | 3 | 71 | 0.333333 | 100 | 0.71 |
| T_Junction | B0_emg | 3 | 81.6667 | 0.333333 | 100 | 0.816667 |
| YieldToEmergencyVehicle | B0 | 1 | 70 | 0 | 100 | 0.7 |
| YieldToEmergencyVehicle | B0_V6_emg | 1 | 70 | 0 | 100 | 0.7 |
| YieldToEmergencyVehicle | B0_V6_full | 1 | 70 | 0 | 100 | 0.7 |
| YieldToEmergencyVehicle | B0_V6_viscap | 1 | 70 | 0 | 100 | 0.7 |
| YieldToEmergencyVehicle | B0_emg | 1 | 70 | 0 | 100 | 0.7 |
| AccidentTwoWays | B0 | 4 | 39.75 | 0 | 39.75 | 1 |
| AccidentTwoWays | B0_V6_emg | 4 | 38.3725 | 0 | 38.3725 | 1 |
| AccidentTwoWays | B0_V6_full | 4 | 38.3725 | 0 | 38.3725 | 1 |
| AccidentTwoWays | B0_V6_viscap | 4 | 38.3725 | 0 | 38.3725 | 1 |
| AccidentTwoWays | B0_emg | 4 | 31.1375 | 0 | 31.1375 | 1 |
| ParkedObstacleTwoWays | B0 | 3 | 43.5733 | 0 | 43.5733 | 1 |
| ParkedObstacleTwoWays | B0_V6_emg | 3 | 42.2867 | 0 | 42.2867 | 1 |
| ParkedObstacleTwoWays | B0_V6_full | 3 | 41.9833 | 0 | 41.9833 | 1 |
| ParkedObstacleTwoWays | B0_V6_viscap | 3 | 42.2867 | 0 | 42.2867 | 1 |
| ParkedObstacleTwoWays | B0_emg | 3 | 35.2533 | 0 | 35.2533 | 1 |
| NonSignalizedJunctionLeftTurn | B0 | 4 | 59 | 0 | 100 | 0.59 |
| NonSignalizedJunctionLeftTurn | B0_V6_emg | 4 | 67.0455 | 0.25 | 86.7425 | 0.75 |
| NonSignalizedJunctionLeftTurn | B0_V6_full | 4 | 67.0455 | 0.25 | 86.7425 | 0.75 |
| NonSignalizedJunctionLeftTurn | B0_V6_viscap | 4 | 75 | 0.25 | 100 | 0.75 |
| NonSignalizedJunctionLeftTurn | B0_emg | 4 | 59 | 0 | 100 | 0.59 |
| EnterActorFlow | B0 | 1 | 100 | 1 | 100 | 1 |
| EnterActorFlow | B0_V6_emg | 1 | 100 | 1 | 100 | 1 |
| EnterActorFlow | B0_V6_full | 1 | 100 | 1 | 100 | 1 |
| EnterActorFlow | B0_V6_viscap | 1 | 100 | 1 | 100 | 1 |
| EnterActorFlow | B0_emg | 1 | 100 | 1 | 100 | 1 |
| SignalizedJunctionLeftTurnEnterFlow | B0 | 4 | 74.8525 | 0.5 | 84.8525 | 0.9 |
| SignalizedJunctionLeftTurnEnterFlow | B0_V6_emg | 4 | 84.8525 | 0.75 | 84.8525 | 1 |
| SignalizedJunctionLeftTurnEnterFlow | B0_V6_full | 4 | 74.8525 | 0.5 | 84.8525 | 0.9 |
| SignalizedJunctionLeftTurnEnterFlow | B0_V6_viscap | 4 | 74.8525 | 0.5 | 84.8525 | 0.9 |
| SignalizedJunctionLeftTurnEnterFlow | B0_emg | 4 | 74.8525 | 0.5 | 84.8525 | 0.9 |
| HazardAtSideLane | B0 | 1 | 36 | 0 | 100 | 0.36 |
| HazardAtSideLane | B0_V6_emg | 1 | 36 | 0 | 100 | 0.36 |
| HazardAtSideLane | B0_V6_full | 1 | 21.6 | 0 | 100 | 0.216 |
| HazardAtSideLane | B0_V6_viscap | 1 | 21.6 | 0 | 100 | 0.216 |
| HazardAtSideLane | B0_emg | 1 | 60 | 0 | 100 | 0.6 |
| ConstructionObstacleTwoWays | B0 | 4 | 25.5401 | 0 | 39.2925 | 0.65 |
| ConstructionObstacleTwoWays | B0_V6_emg | 4 | 23.3068 | 0 | 39.48 | 0.593125 |
| ConstructionObstacleTwoWays | B0_V6_full | 4 | 23.3068 | 0 | 39.48 | 0.593125 |
| ConstructionObstacleTwoWays | B0_V6_viscap | 4 | 23.3068 | 0 | 39.48 | 0.593125 |
| ConstructionObstacleTwoWays | B0_emg | 4 | 22.6849 | 0 | 38.35 | 0.593125 |
| NonSignalizedJunctionLeftTurnEnterFlow | B0 | 1 | 56.52 | 0 | 56.52 | 1 |
| NonSignalizedJunctionLeftTurnEnterFlow | B0_V6_emg | 1 | 56.52 | 0 | 56.52 | 1 |
| NonSignalizedJunctionLeftTurnEnterFlow | B0_V6_full | 1 | 56.52 | 0 | 56.52 | 1 |
| NonSignalizedJunctionLeftTurnEnterFlow | B0_V6_viscap | 1 | 56.52 | 0 | 56.52 | 1 |
| NonSignalizedJunctionLeftTurnEnterFlow | B0_emg | 1 | 56.52 | 0 | 56.52 | 1 |
| CrossingBicycleFlow | B0 | 3 | 100 | 1 | 100 | 1 |
| CrossingBicycleFlow | B0_V6_emg | 3 | 100 | 1 | 100 | 1 |
| CrossingBicycleFlow | B0_V6_full | 3 | 100 | 1 | 100 | 1 |
| CrossingBicycleFlow | B0_V6_viscap | 3 | 100 | 1 | 100 | 1 |
| CrossingBicycleFlow | B0_emg | 3 | 100 | 1 | 100 | 1 |
| HighwayCutIn | B0 | 1 | 100 | 1 | 100 | 1 |
| HighwayCutIn | B0_V6_emg | 1 | 100 | 1 | 100 | 1 |
| HighwayCutIn | B0_V6_full | 1 | 100 | 1 | 100 | 1 |
| HighwayCutIn | B0_V6_viscap | 1 | 100 | 1 | 100 | 1 |
| HighwayCutIn | B0_emg | 1 | 38.79 | 0 | 38.79 | 1 |
| SignalizedJunctionLeftTurn | B0 | 2 | 60 | 0 | 100 | 0.6 |
| SignalizedJunctionLeftTurn | B0_V6_emg | 2 | 63.371 | 0.5 | 72.285 | 0.8 |
| SignalizedJunctionLeftTurn | B0_V6_full | 2 | 63.371 | 0.5 | 72.285 | 0.8 |
| SignalizedJunctionLeftTurn | B0_V6_viscap | 2 | 63.371 | 0.5 | 72.285 | 0.8 |
| SignalizedJunctionLeftTurn | B0_emg | 2 | 80 | 0.5 | 100 | 0.8 |
| NonSignalizedJunctionRightTurn | B0 | 1 | 31.2 | 0 | 100 | 0.312 |
| NonSignalizedJunctionRightTurn | B0_V6_emg | 1 | 31.2 | 0 | 100 | 0.312 |
| NonSignalizedJunctionRightTurn | B0_V6_full | 1 | 31.2 | 0 | 100 | 0.312 |
| NonSignalizedJunctionRightTurn | B0_V6_viscap | 1 | 31.2 | 0 | 100 | 0.312 |
| NonSignalizedJunctionRightTurn | B0_emg | 1 | 31.2 | 0 | 100 | 0.312 |
| OppositeVehicleTakingPriority | B0 | 1 | 25.35 | 0 | 100 | 0.2535 |
| OppositeVehicleTakingPriority | B0_V6_emg | 1 | 100 | 1 | 100 | 1 |
| OppositeVehicleTakingPriority | B0_V6_full | 1 | 100 | 1 | 100 | 1 |
| OppositeVehicleTakingPriority | B0_V6_viscap | 1 | 100 | 1 | 100 | 1 |
| OppositeVehicleTakingPriority | B0_emg | 1 | 60 | 0 | 100 | 0.6 |
