# Bench2Drive V6 registration

bench2drive-v6-prospective/1

Manifest SHA-256 d2b429dc8918a8a3d3a4374dc41a2eefed18452d2b387c41eb2313c5194827fc

| Field | Registered value |
|---|---|
| adapter_commit | "9e29a09d2d502c777b859f9178c182406f32976d" |
| carla_binary_and_renderer_flags | {"b2d_n_renderer":"carla_node007_epic_shim (Vulkan offscreen Epic quality, RTX 2080 Ti, -RenderOffScreen -nosound -quality-level=Epic)","b2d_s_renderer":"CARLA 0.9.15 headless CPU (-nullrhi -nosound)","carla_version":"0.9.15","fixed_delta_seconds":0.05,"synchronous_mode":true} |
| controller_commit | "9e29a09d2d502c777b859f9178c182406f32976d" |
| max_infra_retries | 1 |
| outcome_embargo_policy | {"lockbox_unsealing":"SEALED until explicit Turn-21 authorization; single-shot evaluation with ZERO post-unsealing tuning","official_220_rollout":"HELD until Lockbox Gate G4 PASS; job 24732 remains under strict outcome quarantine until prospective lock","track1_firewall":"Frozen V5 (9/9 artifacts) and sealed Track 1 cohorts (replication, confirmation, Cert-120+11, Halos-366) remain permanently untouched"} |
| primary_arms | ["VAD","VAD_V6_emg","VAD_V6_full","VAD_V5_full"] |
| primary_contrasts | {"Delta_1":["VAD_V6_full","VAD"],"Delta_2":["VAD_V6_full","VAD_V6_emg"],"Delta_3":["VAD_V6_emg","VAD"]} |
| resolved_inference_only_pipeline | {"img_norm_cfg":{"mean":[123.675,116.28,103.53],"std":[58.395,57.12,57.375],"to_rgb":true},"inference_only_pipeline":[{"to_float32":true,"type":"LoadMultiViewImageFromFiles"},{"mean":[123.675,116.28,103.53],"std":[58.395,57.12,57.375],"to_rgb":true,"type":"NormalizeMultiviewImage"},{"size_divisor":32,"type":"PadMultiViewImage"},{"flip":false,"img_scale":[1600,900],"pts_scale_ratio":1,"transforms":[{"scales":[0.8],"type":"RandomScaleImageMultiViewImage"},{"size_divisor":32,"type":"PadMultiViewImage"},{"class_names":["car","van","truck","bicycle","traffic_sign","traffic_cone","traffic_light","pedestrian","others"],"type":"VADFormatBundle3D","with_ego":true,"with_label":false},{"keys":["img","ego_fut_cmd"],"type":"CustomCollect3D"}],"type":"MultiScaleFlipAug3D"}],"lidar_to_ego_x_m":-0.39,"perception_adapter_version":"vad-pts-bbox-sensor-only/4","perception_score_threshold":0.35,"point_cloud_range":[-15.0,-30.0,-2.0,15.0,30.0,2.0],"vad_config_path":"Bench2DriveZoo/adzoo/vad/configs/VAD/VAD_base_e2e_b2d.py"} |
| resolved_inference_only_pipeline_sha256 | "a54412c4bda3ce5a98923b195a432a5cc6026e4063bf6e010961ed546ea63fa9" |
| route_order_manifest | {"stage_1_lockbox_routes":63,"stage_1_lockbox_sha256":"be0bfe332c0065329a0cb6506283732810a7c51a4b1f2152688b5d09c275c2a8","stage_1_lockbox_xml":"v6_urban_lockbox_SEALED.xml","stage_1_order_policy":"Town-grouped deterministic route order identical across all registered arms; balanced block scheduling across GPUs/nodes","stage_2_official_routes":220,"stage_2_official_sha256":"ffff24b3a2b8584632730fb42de7cb6036af780c3952cfef08ee8cf96a712f88","stage_2_official_xml":"bench2drive220.xml","stage_2_order_policy":"Matched 22x10 town-grouped shard manifest identical across VAD, VAD_V6_emg, VAD_V6_full, VAD_V5_full"} |
| route_xml_sha256 | "be0bfe332c0065329a0cb6506283732810a7c51a4b1f2152688b5d09c275c2a8" |
| scorer_version | "b2d_v6_prospective_eval.py@9e29a09d2 + upstream Bench2Drive-0.0.4 route_scenario.py (sha256:6040c2ab...)" |
| seeds | {"model_seed":0,"traffic_manager_seed":0,"weather_seed":0} |
| sensor_protocol | {"track_b2d_n":"Strict sensor-only 6-camera RGB (1600x900 @ 20Hz) + IMU + GNSS + speedometer + can_bus; ZERO CarlaDataProvider/world.get_actors() queries; hc-ipc/2 VadNativePreviewer","track_b2d_s":"Raycast-visible TrackSPlanner B0 proposal + hc-ipc/2 DirectControlPreviewer; ZERO hidden-actor peeks"} |
| statistical_procedure | {"B":4000,"alternative":"greater","ci":"95% percentile","estimand":"route-weighted mean difference (first arm minus second)","fallback_unit":"route","joint":"Intersection-Union Test (max raw one-sided p)","method":"paired scenario-family bootstrap","multiplicity":"Holm","p_value":"plus-one bootstrap tails","primary_metric":"DS","seed":419,"sensitivity":"town leave-one-out"} |
| vad_ckpt_sha256 | "0f2d48b5c6cdb06d0dffb21612791fe740f3f5c7273b3b5e78e1f19e4a527eab" |
