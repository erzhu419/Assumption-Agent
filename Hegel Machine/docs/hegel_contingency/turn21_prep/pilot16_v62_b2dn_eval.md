# Bench2Drive V6 evaluation

Prospective authorization absent. Descriptive results only.
No attempt ledger supplied. First-attempt selection and acquisition are unverified.

## Driving outcomes

SR and override rate are fractions.

| Arm | route_count | DS | SR | RC | IP | mean_plan_ms | p95_plan_ms | override_rate | preventive_steps | pulse_steps | tick_runtime | progress_failure |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| VAD | 16 | 49.2653 | 0.25 | 66.905 | 0.773752 | 8.78329 | 12.7177 | 0 | 0 | 0 | 7 | 9 |
| VAD_V6_emg | 16 | 46.82 | 0.1875 | 65.1019 | 0.794496 | 20.9462 | 29.8604 | 0.0947678 | 0 | 12 | 7 | 10 |
| VAD_V6_full | 16 | 55.1741 | 0.3125 | 67.1587 | 0.846688 | 25.1345 | 47.8112 | 0.118939 | 431 | 17 | 8 | 10 |
| VAD_V6_viscap | 16 | 44.4897 | 0.1875 | 57.2563 | 0.813683 | 19.8836 | 26.9413 | 0.0742857 | 180 | 0 | 9 | 11 |


| Arm | ped | veh | lay | rl | stp | blk | tmo | dev | out |
|---|---|---|---|---|---|---|---|---|---|
| VAD | 2 | 5 | 3 | 1 | 0 | 2 | 0 | 0 | 2 |
| VAD_V6_emg | 0 | 3 | 7 | 1 | 0 | 3 | 0 | 0 | 3 |
| VAD_V6_full | 0 | 4 | 0 | 1 | 0 | 2 | 0 | 0 | 2 |
| VAD_V6_viscap | 0 | 4 | 3 | 1 | 0 | 2 | 0 | 0 | 2 |

## Paired differences

Resampled by family with 4000 draws and seed 419. Holm and IUT use one-sided p-values within each metric.

| Contrast | Metric | Estimate | 95% low | 95% high | p greater | p two-sided | Holm p | Town LOO min | Town LOO max |
|---|---|---|---|---|---|---|---|---|---|
| Delta_1 | DS | 5.90878 | -6.49586 | 20.387 | 0.19995 | 0.3999 | 0.3999 | 1.58213 | 6.51003 |
| Delta_1 | SR | 0.0625 | -0.133333 | 0.266667 | 0.393152 | 0.786303 | 0.786303 | 0 | 0.0769231 |
| Delta_1 | RC | 0.25375 | -3.48005 | 5.40595 | 0.492877 | 0.985754 | 0.985754 | -0.88 | 0.749231 |
| Delta_1 | IP | 0.0729368 | -0.0417789 | 0.210857 | 0.132217 | 0.264434 | 0.396651 | 0.0302904 | 0.0777993 |
| Delta_2 | DS | 8.3541 | -3.52889 | 19.7112 | 0.0887278 | 0.177456 | 0.266183 | 5.46508 | 11.07 |
| Delta_2 | SR | 0.125 | -0.117647 | 0.375 | 0.208948 | 0.417896 | 0.626843 | 0.0666667 | 0.153846 |
| Delta_2 | RC | 2.05688 | -2.79988 | 9.28568 | 0.292677 | 0.585354 | 0.87803 | 0.81 | 2.85 |
| Delta_2 | IP | 0.0521925 | -0.0494439 | 0.145619 | 0.152712 | 0.305424 | 0.396651 | 0.0251159 | 0.0927867 |
| Delta_3 | DS | -2.44533 | -14.1354 | 9.35836 | 0.657336 | 0.685829 | 0.657336 | -9.48783 | 0.837618 |
| Delta_3 | SR | -0.0625 | -0.266667 | 0.133333 | 0.823794 | 0.749313 | 0.823794 | -0.111111 | 0 |
| Delta_3 | RC | -1.80312 | -4.44405 | 0.290639 | 0.948763 | 0.102974 | 0.985754 | -2.56 | -1.20267 |
| Delta_3 | IP | 0.0207443 | -0.113806 | 0.177901 | 0.415646 | 0.831292 | 0.415646 | -0.0624962 | 0.0526834 |
| V6_full - V6_viscap | DS | 10.6844 | -1.9797 | 24.5917 | 0.0524869 | 0.104974 | — | — | — |
| V6_full - V6_viscap | SR | 0.125 | -0.117647 | 0.375 | 0.217446 | 0.434891 | — | — | — |
| V6_full - V6_viscap | RC | 9.9025 | 0.202258 | 21.9554 | 0.0212447 | 0.0424894 | — | — | — |
| V6_full - V6_viscap | IP | 0.0330053 | -0.0521575 | 0.114031 | 0.222194 | 0.444389 | — | — | — |


| Metric | Two-way IUT p | Three-way IUT p |
|---|---|---|
| DS | 0.19995 | 0.657336 |
| SR | 0.393152 | 0.823794 |
| RC | 0.492877 | 0.948763 |
| IP | 0.152712 | 0.415646 |

## Common construction sensitivity
### Confirmed construction in all primary arms (0 routes)
### No recorded setup removal in any primary arm (16 routes)

| Contrast | DS difference | SR difference |
|---|---|---|
| Delta_1 | 5.90878 | 0.0625 |
| Delta_2 | 8.3541 | 0.125 |
| Delta_3 | -2.44533 | -0.0625 |

## Scenario construction

| Arm | routes | scenario_requested | trigger_unknown | scenario_constructed | scenario_removed_on_setup_failure | construction_unknown | trigger_reached | route_ended_before_trigger |
|---|---|---|---|---|---|---|---|---|
| VAD | 16 | 16 | 16 | 0 | 0 | 16 | 0 | 0 |
| VAD_V6_emg | 16 | 16 | 16 | 0 | 0 | 16 | 0 | 0 |
| VAD_V6_full | 16 | 16 | 16 | 0 | 0 | 16 | 0 | 0 |
| VAD_V6_viscap | 16 | 16 | 16 | 0 | 0 | 16 | 0 | 0 |

## Opportunity counts

| Stage | VAD | VAD_V6_emg | VAD_V6_full | VAD_V6_viscap |
|---|---|---|---|---|
| observed | 0 | 25062 | 24797 | 26782 |
| occluder | 0 | 25043 | 27297 | 29928 |
| conflict | 0 | 17998 | 20099 | 19101 |
| reachable | 0 | 17998 | 20099 | 19101 |
| proposed | 0 | 0 | 431 | 180 |
| verified | 0 | 0 | 431 | 180 |
| selected | 0 | 0 | 431 | 180 |
| issued | 0 | 0 | 431 | 180 |
| feedback | 0 | 0 | 431 | 180 |
| perception_supported | 0 | 25062 | 24797 | 26782 |
| occlusion_locus_detected | 0 | 25043 | 27297 | 29928 |
| conflict_reachable | 0 | 17998 | 20099 | 19101 |
| waiting_loses_feasibility | 0 | 0 | 743 | 315 |
| preparation_feasible | 0 | 0 | 2261 | 315 |
| preparation_preferred | 0 | 0 | 623 | 315 |
| native_command_changed | 0 | 0 | 2261 | 180 |
| applied_control_changed | 0 | 3771 | 4818 | 3263 |

## Nested opportunity funnel

| Stage | VAD | VAD_V6_emg | VAD_V6_full | VAD_V6_viscap |
|---|---|---|---|---|
| perception_supported | 0 | 25062 | 24797 | 26782 |
| occlusion_locus_detected | 0 | 17998 | 20099 | 19101 |
| conflict_reachable | 0 | 17998 | 20099 | 19101 |
| waiting_loses_feasibility | 0 | 0 | 743 | 315 |
| preparation_feasible | 0 | 0 | 723 | 315 |
| preparation_preferred | 0 | 0 | 507 | 315 |
| proposed | 0 | 0 | 339 | 180 |
| verified | 0 | 0 | 339 | 180 |
| selected | 0 | 0 | 339 | 180 |
| issued | 0 | 0 | 339 | 180 |
| feedback | 0 | 0 | 339 | 180 |

## Outcomes by scenario type

| Scenario | Arm | Routes | DS | SR | RC | IP |
|---|---|---|---|---|---|---|
| VehicleTurningRoutePedestrian | VAD | 1 | 7.07476 | 0 | 66.98 | 0.105625 |
| VehicleTurningRoutePedestrian | VAD_V6_emg | 1 | 52.59 | 0 | 52.59 | 1 |
| VehicleTurningRoutePedestrian | VAD_V6_full | 1 | 100 | 1 | 100 | 1 |
| VehicleTurningRoutePedestrian | VAD_V6_viscap | 1 | 39.31 | 0 | 39.31 | 1 |
| ParkedObstacle | VAD | 1 | 33.14 | 0 | 33.14 | 1 |
| ParkedObstacle | VAD_V6_emg | 1 | 33.89 | 0 | 33.89 | 1 |
| ParkedObstacle | VAD_V6_full | 1 | 33.14 | 0 | 33.14 | 1 |
| ParkedObstacle | VAD_V6_viscap | 1 | 32.39 | 0 | 32.39 | 1 |
| HazardAtSideLaneTwoWays | VAD | 1 | 100 | 1 | 100 | 1 |
| HazardAtSideLaneTwoWays | VAD_V6_emg | 1 | 60 | 0 | 100 | 0.6 |
| HazardAtSideLaneTwoWays | VAD_V6_full | 1 | 100 | 1 | 100 | 1 |
| HazardAtSideLaneTwoWays | VAD_V6_viscap | 1 | 27.391 | 0 | 42.14 | 0.65 |
| VehicleOpensDoorTwoWays | VAD | 1 | 60 | 0 | 100 | 0.6 |
| VehicleOpensDoorTwoWays | VAD_V6_emg | 1 | 60 | 0 | 100 | 0.6 |
| VehicleOpensDoorTwoWays | VAD_V6_full | 1 | 54.138 | 0 | 90.23 | 0.6 |
| VehicleOpensDoorTwoWays | VAD_V6_viscap | 1 | 27.996 | 0 | 46.66 | 0.6 |
| StaticCutIn | VAD | 1 | 60 | 0 | 100 | 0.6 |
| StaticCutIn | VAD_V6_emg | 1 | 100 | 1 | 100 | 1 |
| StaticCutIn | VAD_V6_full | 1 | 100 | 1 | 100 | 1 |
| StaticCutIn | VAD_V6_viscap | 1 | 60 | 0 | 100 | 0.6 |
| HardBreakRoute | VAD | 1 | 100 | 1 | 100 | 1 |
| HardBreakRoute | VAD_V6_emg | 1 | 100 | 1 | 100 | 1 |
| HardBreakRoute | VAD_V6_full | 1 | 53.238 | 0 | 88.73 | 0.6 |
| HardBreakRoute | VAD_V6_viscap | 1 | 100 | 1 | 100 | 1 |
| DynamicObjectCrossing | VAD | 1 | 100 | 1 | 100 | 1 |
| DynamicObjectCrossing | VAD_V6_emg | 1 | 100 | 1 | 100 | 1 |
| DynamicObjectCrossing | VAD_V6_full | 1 | 100 | 1 | 100 | 1 |
| DynamicObjectCrossing | VAD_V6_viscap | 1 | 100 | 1 | 100 | 1 |
| Accident | VAD | 1 | 26.27 | 0 | 26.27 | 1 |
| Accident | VAD_V6_emg | 1 | 27.57 | 0 | 27.57 | 1 |
| Accident | VAD_V6_full | 1 | 28.87 | 0 | 28.87 | 1 |
| Accident | VAD_V6_viscap | 1 | 26.27 | 0 | 26.27 | 1 |
| YieldToEmergencyVehicle | VAD | 1 | 70 | 0 | 100 | 0.7 |
| YieldToEmergencyVehicle | VAD_V6_emg | 1 | 7.54189 | 0 | 100 | 0.075419 |
| YieldToEmergencyVehicle | VAD_V6_full | 1 | 70 | 0 | 100 | 0.7 |
| YieldToEmergencyVehicle | VAD_V6_viscap | 1 | 70 | 0 | 100 | 0.7 |
| AccidentTwoWays | VAD | 1 | 43.09 | 0 | 43.09 | 1 |
| AccidentTwoWays | VAD_V6_emg | 1 | 41.36 | 0 | 41.36 | 1 |
| AccidentTwoWays | VAD_V6_full | 1 | 41.36 | 0 | 41.36 | 1 |
| AccidentTwoWays | VAD_V6_viscap | 1 | 43.09 | 0 | 43.09 | 1 |
| ParkedObstacleTwoWays | VAD | 1 | 34.58 | 0 | 34.58 | 1 |
| ParkedObstacleTwoWays | VAD_V6_emg | 1 | 30.95 | 0 | 30.95 | 1 |
| ParkedObstacleTwoWays | VAD_V6_full | 1 | 32.77 | 0 | 32.77 | 1 |
| ParkedObstacleTwoWays | VAD_V6_viscap | 1 | 34.58 | 0 | 34.58 | 1 |
| NonSignalizedJunctionLeftTurn | VAD | 1 | 9.78 | 0 | 9.78 | 1 |
| NonSignalizedJunctionLeftTurn | VAD_V6_emg | 1 | 7.35 | 0 | 7.35 | 1 |
| NonSignalizedJunctionLeftTurn | VAD_V6_full | 1 | 9.78 | 0 | 9.78 | 1 |
| NonSignalizedJunctionLeftTurn | VAD_V6_viscap | 1 | 7.35 | 0 | 7.35 | 1 |
| VanillaSignalizedTurnEncounterRedLight | VAD | 1 | 16.8143 | 0 | 80.66 | 0.208459 |
| VanillaSignalizedTurnEncounterRedLight | VAD_V6_emg | 1 | 29.3775 | 0 | 76.79 | 0.38257 |
| VanillaSignalizedTurnEncounterRedLight | VAD_V6_full | 1 | 29.3775 | 0 | 76.79 | 0.38257 |
| VanillaSignalizedTurnEncounterRedLight | VAD_V6_viscap | 1 | 28.0232 | 0 | 76.79 | 0.364933 |
| T_Junction | VAD | 1 | 9.64617 | 0 | 58.13 | 0.165941 |
| T_Junction | VAD_V6_emg | 1 | 33.3601 | 0 | 65.12 | 0.512287 |
| T_Junction | VAD_V6_full | 1 | 15.3721 | 0 | 58.13 | 0.264444 |
| T_Junction | VAD_V6_viscap | 1 | 6.04529 | 0 | 58.13 | 0.103996 |
| SignalizedJunctionLeftTurnEnterFlow | VAD | 1 | 17.85 | 0 | 17.85 | 1 |
| SignalizedJunctionLeftTurnEnterFlow | VAD_V6_emg | 1 | 16.82 | 0 | 16.82 | 1 |
| SignalizedJunctionLeftTurnEnterFlow | VAD_V6_full | 1 | 14.74 | 0 | 14.74 | 1 |
| SignalizedJunctionLeftTurnEnterFlow | VAD_V6_viscap | 1 | 9.39 | 0 | 9.39 | 1 |
| HighwayCutIn | VAD | 1 | 100 | 1 | 100 | 1 |
| HighwayCutIn | VAD_V6_emg | 1 | 48.3105 | 0 | 89.19 | 0.541658 |
| HighwayCutIn | VAD_V6_full | 1 | 100 | 1 | 100 | 1 |
| HighwayCutIn | VAD_V6_viscap | 1 | 100 | 1 | 100 | 1 |
