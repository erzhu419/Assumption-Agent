"""HegelDrive V6 sensor boundary, causal preparation and visible shield."""

from .actuator_envelope import BrakingPlantEnvelope, RolloutBank, rollout_bank
from .curved_path import (
    PreventiveContract, retime_polyline_arclength, sample_path_pose_and_curvature,
)
from .execution_receipt import OPPORTUNITY_STAGES, V6TickReceipt, receipt_digest
from .native_preview import (
    CandidateAction, ControlCommand, DirectControlPreviewer, NativePreviewer, VadNativePreviewer,
)
from .observations import (
    SCHEMA_VERSION, EgoStateV6, MapPolylineV6, ObservationV6, TrackV6, observation_digest,
    vad_detections_to_tracks_v6, validate_observation_v6,
)
from .progress_release import LaunchEvidence, ProgressRelease, launch_speed_cap, legal_hold
from .swept_footprint import (
    OBB, MotionHypothesis, SweepResult, comfort_buffer, motion_hypotheses,
    obb_signed_distance, swept_obb_clearance, verify_rollouts,
)
from .visible_shield import VisibleShield
from .crossing_clearance import (
    CrossingClearance, JointContinuation, evaluate_crossing_clearance, verify_joint_continuation,
)
from .occlusion_loci import (
    VISIBLE, OCCLUDED_WITH_SUPPORT, UNKNOWN_GEOMETRY, OcclusionLocus,
    classify_support, conflict_time_intervals, extract_occlusion_loci, hidden_time_bounds,
    hidden_time_intervals, signed_conflict_gaps, signed_time_separation,
)
from .information_model import InformationTimingModel, information_features
from .contingency_bank import (
    VisibilitySpeedEnvelope, WeightedContract, build_contingency_candidates, direct_action,
)
from .preparation_value import (
    PREPARATION_STAGES, WAIT_DELAYS, ContingencyReceipt, LossWeights, PreparationValue,
    V6Controller, evaluate_preparation, evaluate_preparation_v62, resolution_weights, robust_cvar_loss,
)

__all__ = (
    "SCHEMA_VERSION", "EgoStateV6", "MapPolylineV6", "ObservationV6", "TrackV6",
    "observation_digest", "validate_observation_v6", "vad_detections_to_tracks_v6",
    "PreventiveContract", "retime_polyline_arclength", "sample_path_pose_and_curvature",
    "CandidateAction", "ControlCommand", "DirectControlPreviewer", "NativePreviewer",
    "VadNativePreviewer", "BrakingPlantEnvelope", "RolloutBank", "rollout_bank",
    "OBB", "MotionHypothesis", "SweepResult", "comfort_buffer", "motion_hypotheses",
    "obb_signed_distance", "swept_obb_clearance", "verify_rollouts", "LaunchEvidence",
    "ProgressRelease", "launch_speed_cap", "legal_hold", "OPPORTUNITY_STAGES",
    "V6TickReceipt", "receipt_digest", "VisibleShield",
    "CrossingClearance", "JointContinuation", "evaluate_crossing_clearance", "verify_joint_continuation",
    "VISIBLE", "OCCLUDED_WITH_SUPPORT", "UNKNOWN_GEOMETRY", "OcclusionLocus",
    "classify_support", "conflict_time_intervals", "extract_occlusion_loci", "hidden_time_bounds",
    "hidden_time_intervals", "signed_conflict_gaps", "signed_time_separation",
    "InformationTimingModel", "information_features", "VisibilitySpeedEnvelope",
    "WeightedContract", "build_contingency_candidates", "direct_action",
    "PREPARATION_STAGES", "WAIT_DELAYS", "ContingencyReceipt", "LossWeights",
    "PreparationValue", "V6Controller", "evaluate_preparation", "resolution_weights",
    "evaluate_preparation_v62", "robust_cvar_loss",
)
