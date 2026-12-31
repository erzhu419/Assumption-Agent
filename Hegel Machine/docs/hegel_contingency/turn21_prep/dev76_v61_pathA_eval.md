# Bench2Drive V6 evaluation

Prospective authorization absent. Descriptive results only.
No attempt ledger supplied. First-attempt selection and acquisition are unverified.

## Driving outcomes

SR and override rate are fractions.

| Arm | route_count | DS | SR | RC | IP | mean_plan_ms | p95_plan_ms | override_rate | preventive_steps | pulse_steps | tick_runtime | progress_failure |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B0 | 76 | 66.2021 | 0.394737 | 81.583 | 0.820052 | 0.985076 | 2.0208 | 0 | 0 | 0 | 20 | 24 |
| B0_V6_emg | 76 | 67.7369 | 0.434211 | 78.8142 | 0.856638 | 12.934 | 24.3351 | 0.554566 | 0 | 1216 | 24 | 28 |
| B0_V6_full | 76 | 67.5377 | 0.421053 | 79.4716 | 0.850717 | 14.4205 | 27.4845 | 0.557081 | 1086 | 1167 | 23 | 27 |
| B0_emg | 76 | 64.4923 | 0.368421 | 79.1739 | 0.829138 | 10.4284 | 23.1711 | 0.369678 | 0 | 0 | 19 | 25 |


| Arm | ped | veh | lay | rl | stp | blk | tmo | dev | out |
|---|---|---|---|---|---|---|---|---|---|
| B0 | 1 | 22 | 14 | 0 | 5 | 0 | 0 | 4 | 1 |
| B0_V6_emg | 1 | 13 | 14 | 0 | 3 | 0 | 0 | 4 | 0 |
| B0_V6_full | 1 | 15 | 13 | 0 | 3 | 0 | 0 | 4 | 0 |
| B0_emg | 3 | 18 | 11 | 0 | 5 | 2 | 0 | 4 | 0 |

## Paired differences

Resampled by family with 4000 draws and seed 419. Holm and IUT use one-sided p-values within each metric.

| Contrast | Metric | Estimate | 95% low | 95% high | p greater | p two-sided | Holm p | Town LOO min | Town LOO max |
|---|---|---|---|---|---|---|---|---|---|
| Delta_1 | DS | 1.33561 | -1.95613 | 4.75047 | 0.220695 | 0.44139 | 0.578105 | 0.510071 | 2.14471 |
| Delta_1 | SR | 0.0263158 | -0.0394737 | 0.0909091 | 0.282429 | 0.564859 | 0.564859 | 0.0142857 | 0.0357143 |
| Delta_1 | RC | -2.11145 | -4.75432 | 0.179143 | 0.964509 | 0.0714821 | 1 | -2.47 | -1.38518 |
| Delta_1 | IP | 0.0306647 | 0.00320356 | 0.0613066 | 0.0129968 | 0.0259935 | 0.0259935 | 0.0191429 | 0.0367949 |
| Delta_2 | DS | -0.199178 | -2.27823 | 1.69437 | 0.607848 | 0.790302 | 0.607848 | -1.15657 | 0.452545 |
| Delta_2 | SR | -0.0131579 | -0.0617284 | 0.028169 | 0.818545 | 0.784804 | 0.818545 | -0.0285714 | 0 |
| Delta_2 | RC | 0.657368 | -0.0916514 | 2.26116 | 0.36141 | 0.722819 | 1 | -0.0228571 | 0.906429 |
| Delta_2 | IP | -0.00592105 | -0.025 | 0.00958904 | 0.818545 | 0.459385 | 0.818545 | -0.0114286 | -0.000892857 |
| Delta_3 | DS | 1.53479 | -1.8297 | 5.0901 | 0.192702 | 0.385404 | 0.578105 | 1.12091 | 1.69217 |
| Delta_3 | SR | 0.0394737 | -0.0263158 | 0.111111 | 0.168208 | 0.336416 | 0.504624 | 0.0285714 | 0.0571429 |
| Delta_3 | RC | -2.76882 | -5.69516 | -0.188481 | 0.981255 | 0.0379905 | 1 | -2.98014 | -2.29161 |
| Delta_3 | IP | 0.0365857 | 0.00866646 | 0.0695162 | 0.00299925 | 0.0059985 | 0.00899775 | 0.0305714 | 0.0380893 |
| V6_full - B0_emg_v5_frozen | DS | 3.0454 | -1.54697 | 7.72298 | 0.103974 | 0.207948 | — | — | — |
| V6_full - B0_emg_v5_frozen | SR | 0.0526316 | -0.0361556 | 0.141218 | 0.164459 | 0.328918 | — | — | — |
| V6_full - B0_emg_v5_frozen | RC | 0.297632 | -2.9941 | 3.65398 | 0.443139 | 0.886278 | — | — | — |
| V6_full - B0_emg_v5_frozen | IP | 0.0215789 | -0.0142909 | 0.058847 | 0.11847 | 0.236941 | — | — | — |


| Metric | Two-way IUT p | Three-way IUT p |
|---|---|---|
| DS | 0.607848 | 0.607848 |
| SR | 0.818545 | 0.818545 |
| RC | 0.964509 | 0.981255 |
| IP | 0.818545 | 0.818545 |

## Common construction sensitivity

| Contrast | Routes | DS difference | SR difference |
|---|---|---|---|
| Delta_1 | 68 | 1.49274 | 0.0294118 |
| Delta_2 | 68 | -0.22261 | -0.0147059 |
| Delta_3 | 68 | 1.71535 | 0.0441176 |

## Scenario construction

| Arm | routes | scenario_requested | trigger_unknown | scenario_constructed | scenario_removed_on_setup_failure | construction_unknown | trigger_reached | route_ended_before_trigger |
|---|---|---|---|---|---|---|---|---|
| B0 | 76 | 76 | 76 | 0 | 8 | 68 | 0 | 0 |
| B0_V6_emg | 76 | 76 | 76 | 0 | 8 | 68 | 0 | 0 |
| B0_V6_full | 76 | 76 | 76 | 0 | 8 | 68 | 0 | 0 |
| B0_emg | 76 | 76 | 76 | 0 | 0 | 76 | 0 | 0 |

## Opportunity counts

| Stage | B0 | B0_V6_emg | B0_V6_full | B0_emg |
|---|---|---|---|---|
| observed | 0 | 128356 | 129380 | — |
| occluder | 0 | 70697 | 71558 | — |
| conflict | 0 | 66196 | 66803 | — |
| reachable | 0 | 66196 | 66803 | — |
| proposed | 0 | 0 | 1357 | — |
| verified | 0 | 0 | 1086 | — |
| selected | 0 | 0 | 1086 | — |
| issued | 0 | 0 | 1086 | — |
| feedback | 0 | 0 | 1086 | — |
| perception_supported | 0 | 128356 | 129380 | — |
| occlusion_locus_detected | 0 | 70697 | 71558 | — |
| conflict_reachable | 0 | 66196 | 66803 | — |
| waiting_loses_feasibility | 0 | 0 | 2624 | — |
| preparation_feasible | 0 | 0 | 2040 | — |
| preparation_preferred | 0 | 0 | 3612 | — |
| native_command_changed | 0 | 0 | 14312 | — |
| applied_control_changed | 0 | 73678 | 74724 | — |

## Nested opportunity funnel

| Stage | B0 | B0_V6_emg | B0_V6_full | B0_emg |
|---|---|---|---|---|
| perception_supported | 0 | 128356 | 129380 | — |
| occlusion_locus_detected | 0 | 66196 | 66803 | — |
| conflict_reachable | 0 | 66196 | 66803 | — |
| waiting_loses_feasibility | 0 | 0 | 2624 | — |
| preparation_feasible | 0 | 0 | 2040 | — |
| preparation_preferred | 0 | 0 | 1086 | — |
| proposed | 0 | 0 | 1086 | — |
| verified | 0 | 0 | 1086 | — |
| selected | 0 | 0 | 1086 | — |
| issued | 0 | 0 | 1086 | — |
| feedback | 0 | 0 | 1086 | — |

## Outcomes by scenario type

| Scenario | Arm | Routes | DS | SR | RC | IP |
|---|---|---|---|---|---|---|
| VehicleTurningRoute | B0 | 1 | 60 | 0 | 100 | 0.6 |
| VehicleTurningRoute | B0_V6_emg | 1 | 60 | 0 | 100 | 0.6 |
| VehicleTurningRoute | B0_V6_full | 1 | 60 | 0 | 100 | 0.6 |
| VehicleTurningRoute | B0_emg | 1 | 100 | 1 | 100 | 1 |
| VehicleTurningRoutePedestrian | B0 | 3 | 84.1967 | 0.666667 | 84.1967 | 1 |
| VehicleTurningRoutePedestrian | B0_V6_emg | 3 | 84.1967 | 0.666667 | 84.1967 | 1 |
| VehicleTurningRoutePedestrian | B0_V6_full | 3 | 84.1967 | 0.666667 | 84.1967 | 1 |
| VehicleTurningRoutePedestrian | B0_emg | 3 | 84.1967 | 0.666667 | 84.1967 | 1 |
| InterurbanActorFlow | B0 | 4 | 100 | 1 | 100 | 1 |
| InterurbanActorFlow | B0_V6_emg | 4 | 100 | 1 | 100 | 1 |
| InterurbanActorFlow | B0_V6_full | 4 | 100 | 1 | 100 | 1 |
| InterurbanActorFlow | B0_emg | 4 | 100 | 1 | 100 | 1 |
| VanillaSignalizedTurnEncounterGreenLight | B0 | 1 | 38.79 | 0 | 38.79 | 1 |
| VanillaSignalizedTurnEncounterGreenLight | B0_V6_emg | 1 | 38.79 | 0 | 38.79 | 1 |
| VanillaSignalizedTurnEncounterGreenLight | B0_V6_full | 1 | 38.79 | 0 | 38.79 | 1 |
| VanillaSignalizedTurnEncounterGreenLight | B0_emg | 1 | 38.79 | 0 | 38.79 | 1 |
| VanillaSignalizedTurnEncounterRedLight | B0 | 2 | 100 | 1 | 100 | 1 |
| VanillaSignalizedTurnEncounterRedLight | B0_V6_emg | 2 | 100 | 1 | 100 | 1 |
| VanillaSignalizedTurnEncounterRedLight | B0_V6_full | 2 | 100 | 1 | 100 | 1 |
| VanillaSignalizedTurnEncounterRedLight | B0_emg | 2 | 65.535 | 0.5 | 65.535 | 1 |
| VanillaNonSignalizedTurn | B0 | 2 | 100 | 1 | 100 | 1 |
| VanillaNonSignalizedTurn | B0_V6_emg | 2 | 100 | 1 | 100 | 1 |
| VanillaNonSignalizedTurn | B0_V6_full | 2 | 100 | 1 | 100 | 1 |
| VanillaNonSignalizedTurn | B0_emg | 2 | 100 | 1 | 100 | 1 |
| SequentialLaneChange | B0 | 1 | 60 | 0 | 100 | 0.6 |
| SequentialLaneChange | B0_V6_emg | 1 | 100 | 1 | 100 | 1 |
| SequentialLaneChange | B0_V6_full | 1 | 60 | 0 | 100 | 0.6 |
| SequentialLaneChange | B0_emg | 1 | 60 | 0 | 100 | 0.6 |
| DynamicObjectCrossing | B0 | 3 | 83.3333 | 0.666667 | 100 | 0.833333 |
| DynamicObjectCrossing | B0_V6_emg | 3 | 83.3333 | 0.666667 | 100 | 0.833333 |
| DynamicObjectCrossing | B0_V6_full | 3 | 83.3333 | 0.666667 | 100 | 0.833333 |
| DynamicObjectCrossing | B0_emg | 3 | 50 | 0 | 100 | 0.5 |
| ConstructionObstacle | B0 | 4 | 26.7816 | 0 | 41.2025 | 0.65 |
| ConstructionObstacle | B0_V6_emg | 4 | 26.7816 | 0 | 41.2025 | 0.65 |
| ConstructionObstacle | B0_V6_full | 4 | 26.4128 | 0 | 40.635 | 0.65 |
| ConstructionObstacle | B0_emg | 4 | 26.624 | 0 | 40.96 | 0.65 |
| Accident | B0 | 3 | 33.7367 | 0 | 33.7367 | 1 |
| Accident | B0_V6_emg | 3 | 31.9767 | 0 | 31.9767 | 1 |
| Accident | B0_V6_full | 3 | 31.9767 | 0 | 31.9767 | 1 |
| Accident | B0_emg | 3 | 27.7033 | 0 | 27.7033 | 1 |
| ParkedObstacle | B0 | 1 | 36.9 | 0 | 36.9 | 1 |
| ParkedObstacle | B0_V6_emg | 1 | 36.9 | 0 | 36.9 | 1 |
| ParkedObstacle | B0_V6_full | 1 | 36.9 | 0 | 36.9 | 1 |
| ParkedObstacle | B0_emg | 1 | 29.39 | 0 | 29.39 | 1 |
| HazardAtSideLaneTwoWays | B0 | 3 | 69.7942 | 0.666667 | 87.73 | 0.716161 |
| HazardAtSideLaneTwoWays | B0_V6_emg | 3 | 53.8133 | 0 | 84.73 | 0.690833 |
| HazardAtSideLaneTwoWays | B0_V6_full | 3 | 65.48 | 0.333333 | 84.73 | 0.8075 |
| HazardAtSideLaneTwoWays | B0_emg | 3 | 78.6667 | 0.666667 | 100 | 0.786667 |
| VehicleOpensDoorTwoWays | B0 | 4 | 60 | 0 | 100 | 0.6 |
| VehicleOpensDoorTwoWays | B0_V6_emg | 4 | 60 | 0 | 100 | 0.6 |
| VehicleOpensDoorTwoWays | B0_V6_full | 4 | 60 | 0 | 100 | 0.6 |
| VehicleOpensDoorTwoWays | B0_emg | 4 | 60 | 0 | 100 | 0.6 |
| StaticCutIn | B0 | 2 | 100 | 1 | 100 | 1 |
| StaticCutIn | B0_V6_emg | 2 | 100 | 1 | 100 | 1 |
| StaticCutIn | B0_V6_full | 2 | 100 | 1 | 100 | 1 |
| StaticCutIn | B0_emg | 2 | 100 | 1 | 100 | 1 |
| HardBreakRoute | B0 | 1 | 100 | 1 | 100 | 1 |
| HardBreakRoute | B0_V6_emg | 1 | 100 | 1 | 100 | 1 |
| HardBreakRoute | B0_V6_full | 1 | 100 | 1 | 100 | 1 |
| HardBreakRoute | B0_emg | 1 | 100 | 1 | 100 | 1 |
| ControlLoss | B0 | 4 | 100 | 1 | 100 | 1 |
| ControlLoss | B0_V6_emg | 4 | 100 | 1 | 100 | 1 |
| ControlLoss | B0_V6_full | 4 | 100 | 1 | 100 | 1 |
| ControlLoss | B0_emg | 4 | 100 | 1 | 100 | 1 |
| MergerIntoSlowTrafficV2 | B0 | 2 | 48 | 0 | 100 | 0.48 |
| MergerIntoSlowTrafficV2 | B0_V6_emg | 2 | 47.115 | 0 | 78.525 | 0.6 |
| MergerIntoSlowTrafficV2 | B0_V6_full | 2 | 46.875 | 0 | 78.125 | 0.6 |
| MergerIntoSlowTrafficV2 | B0_emg | 2 | 48 | 0 | 100 | 0.48 |
| ParkingCrossingPedestrian | B0 | 1 | 100 | 1 | 100 | 1 |
| ParkingCrossingPedestrian | B0_V6_emg | 1 | 100 | 1 | 100 | 1 |
| ParkingCrossingPedestrian | B0_V6_full | 1 | 100 | 1 | 100 | 1 |
| ParkingCrossingPedestrian | B0_emg | 1 | 100 | 1 | 100 | 1 |
| T_Junction | B0 | 3 | 71 | 0.333333 | 100 | 0.71 |
| T_Junction | B0_V6_emg | 3 | 71 | 0.333333 | 100 | 0.71 |
| T_Junction | B0_V6_full | 3 | 71 | 0.333333 | 100 | 0.71 |
| T_Junction | B0_emg | 3 | 81.6667 | 0.333333 | 100 | 0.816667 |
| YieldToEmergencyVehicle | B0 | 1 | 70 | 0 | 100 | 0.7 |
| YieldToEmergencyVehicle | B0_V6_emg | 1 | 70 | 0 | 100 | 0.7 |
| YieldToEmergencyVehicle | B0_V6_full | 1 | 70 | 0 | 100 | 0.7 |
| YieldToEmergencyVehicle | B0_emg | 1 | 70 | 0 | 100 | 0.7 |
| AccidentTwoWays | B0 | 4 | 39.75 | 0 | 39.75 | 1 |
| AccidentTwoWays | B0_V6_emg | 4 | 38.3725 | 0 | 38.3725 | 1 |
| AccidentTwoWays | B0_V6_full | 4 | 38.3725 | 0 | 38.3725 | 1 |
| AccidentTwoWays | B0_emg | 4 | 31.1375 | 0 | 31.1375 | 1 |
| ParkedObstacleTwoWays | B0 | 3 | 43.5733 | 0 | 43.5733 | 1 |
| ParkedObstacleTwoWays | B0_V6_emg | 3 | 42.2867 | 0 | 42.2867 | 1 |
| ParkedObstacleTwoWays | B0_V6_full | 3 | 42.2867 | 0 | 42.2867 | 1 |
| ParkedObstacleTwoWays | B0_emg | 3 | 35.2533 | 0 | 35.2533 | 1 |
| NonSignalizedJunctionLeftTurn | B0 | 4 | 59 | 0 | 100 | 0.59 |
| NonSignalizedJunctionLeftTurn | B0_V6_emg | 4 | 67.0455 | 0.25 | 86.7425 | 0.75 |
| NonSignalizedJunctionLeftTurn | B0_V6_full | 4 | 75 | 0.25 | 100 | 0.75 |
| NonSignalizedJunctionLeftTurn | B0_emg | 4 | 59 | 0 | 100 | 0.59 |
| EnterActorFlow | B0 | 1 | 100 | 1 | 100 | 1 |
| EnterActorFlow | B0_V6_emg | 1 | 100 | 1 | 100 | 1 |
| EnterActorFlow | B0_V6_full | 1 | 100 | 1 | 100 | 1 |
| EnterActorFlow | B0_emg | 1 | 100 | 1 | 100 | 1 |
| SignalizedJunctionLeftTurnEnterFlow | B0 | 4 | 74.8525 | 0.5 | 84.8525 | 0.9 |
| SignalizedJunctionLeftTurnEnterFlow | B0_V6_emg | 4 | 84.8525 | 0.75 | 84.8525 | 1 |
| SignalizedJunctionLeftTurnEnterFlow | B0_V6_full | 4 | 74.8525 | 0.5 | 84.8525 | 0.9 |
| SignalizedJunctionLeftTurnEnterFlow | B0_emg | 4 | 74.8525 | 0.5 | 84.8525 | 0.9 |
| HazardAtSideLane | B0 | 1 | 36 | 0 | 100 | 0.36 |
| HazardAtSideLane | B0_V6_emg | 1 | 27.8655 | 0 | 71.45 | 0.39 |
| HazardAtSideLane | B0_V6_full | 1 | 27.8655 | 0 | 71.45 | 0.39 |
| HazardAtSideLane | B0_emg | 1 | 60 | 0 | 100 | 0.6 |
| ConstructionObstacleTwoWays | B0 | 4 | 25.5401 | 0 | 39.2925 | 0.65 |
| ConstructionObstacleTwoWays | B0_V6_emg | 4 | 24.4319 | 0 | 37.5875 | 0.65 |
| ConstructionObstacleTwoWays | B0_V6_full | 4 | 24.4319 | 0 | 37.5875 | 0.65 |
| ConstructionObstacleTwoWays | B0_emg | 4 | 22.6849 | 0 | 38.35 | 0.593125 |
| NonSignalizedJunctionLeftTurnEnterFlow | B0 | 1 | 56.52 | 0 | 56.52 | 1 |
| NonSignalizedJunctionLeftTurnEnterFlow | B0_V6_emg | 1 | 56.52 | 0 | 56.52 | 1 |
| NonSignalizedJunctionLeftTurnEnterFlow | B0_V6_full | 1 | 56.52 | 0 | 56.52 | 1 |
| NonSignalizedJunctionLeftTurnEnterFlow | B0_emg | 1 | 56.52 | 0 | 56.52 | 1 |
| CrossingBicycleFlow | B0 | 3 | 100 | 1 | 100 | 1 |
| CrossingBicycleFlow | B0_V6_emg | 3 | 100 | 1 | 100 | 1 |
| CrossingBicycleFlow | B0_V6_full | 3 | 100 | 1 | 100 | 1 |
| CrossingBicycleFlow | B0_emg | 3 | 100 | 1 | 100 | 1 |
| HighwayCutIn | B0 | 1 | 100 | 1 | 100 | 1 |
| HighwayCutIn | B0_V6_emg | 1 | 100 | 1 | 100 | 1 |
| HighwayCutIn | B0_V6_full | 1 | 100 | 1 | 100 | 1 |
| HighwayCutIn | B0_emg | 1 | 38.79 | 0 | 38.79 | 1 |
| SignalizedJunctionLeftTurn | B0 | 2 | 60 | 0 | 100 | 0.6 |
| SignalizedJunctionLeftTurn | B0_V6_emg | 2 | 63.371 | 0.5 | 72.285 | 0.8 |
| SignalizedJunctionLeftTurn | B0_V6_full | 2 | 63.371 | 0.5 | 72.285 | 0.8 |
| SignalizedJunctionLeftTurn | B0_emg | 2 | 80 | 0.5 | 100 | 0.8 |
| NonSignalizedJunctionRightTurn | B0 | 1 | 31.2 | 0 | 100 | 0.312 |
| NonSignalizedJunctionRightTurn | B0_V6_emg | 1 | 31.2 | 0 | 100 | 0.312 |
| NonSignalizedJunctionRightTurn | B0_V6_full | 1 | 31.2 | 0 | 100 | 0.312 |
| NonSignalizedJunctionRightTurn | B0_emg | 1 | 31.2 | 0 | 100 | 0.312 |
| OppositeVehicleTakingPriority | B0 | 1 | 25.35 | 0 | 100 | 0.2535 |
| OppositeVehicleTakingPriority | B0_V6_emg | 1 | 100 | 1 | 100 | 1 |
| OppositeVehicleTakingPriority | B0_V6_full | 1 | 100 | 1 | 100 | 1 |
| OppositeVehicleTakingPriority | B0_emg | 1 | 60 | 0 | 100 | 0.6 |
