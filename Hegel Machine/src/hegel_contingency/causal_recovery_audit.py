"""Offline paired DEV audit of post-distinction recovery on the frozen V5 prefix.

Only scan_clearance processes the online evidence. Twin comparisons, geometry
from snapshots and costs against B0 are independent offline checks. Decision t
sees the current ego and the *delivered* front channel. Its command cannot
affect speed before t + FIFO + 1 in the specified recovery model.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from types import SimpleNamespace
from urllib.parse import unquote

from . import tree_telemetry as telemetry
from .braking_profile import (V52_REAR_STRONG_LOW_SPEED_BRAKE_MPS2 as STRONG_LOW,
                              stop_distance, stop_duration, stop_speed)
from .canonical import _canonical, canonical_digest
from .causal_frontier_o2 import ACCEL, BRAKE, FIFO, GEAR_ZERO_BRAKE, LOW, SLEW, _ramp_limit, _rear
from .firewall import assert_no_forbidden_eval_path
from .ipc_protocol import decode_msg, encode_msg
from .receipts import ActuationFIFOV4
from .tree_telemetry import DT

SCHEMA = "v5-causal-recovery-audit/1"
REQUIRED_RECOVERY = 0.052301909185
PREHISTORY, HORIZON, DEADLINE = 70, 157, 310
MAX_ONLINE_OBS_LAG_TICKS = round(.30 / DT)
PARTIAL_BRAKE_SPIKE = 8.5
HANDOFF_TICKS = 3
MATCHED, CONSERVATIVE = "matched_plant_fifo", "conservative_6tick_fifo"
SIGHTLINE = "verified_sightline_cleared_no_threat"
NEGATIVE = "informative_negative_beyond_emergence"
RETIREMENT = "explicit_positive_hazard_retirement"
ADMISSIBLE = "ADMISSIBLE_RECOVERY_CONTINUATION"
INFEASIBLE = "INFEASIBLE_CONTINUATION"
VERIFIED_LANE_EXIT = "VERIFIED_LANE_EXIT"
INSUFFICIENT_LANE_SUFFIX_SUPPORT = "INSUFFICIENT_LANE_SUFFIX_SUPPORT"
WORLDS = ("N", "E", "R", "E_R")
ARMS = ("B0", "B0_emg", "V4.2", "V5_full")
DEV = "dev_criticality"
MANIFEST = "a1c9deb2bf6e785794e9cf50afb260db050545b6aaa2bdfd612a9a8188a62575"
# Ordered identities from the published DEV-only O2 v2 ledger.
PANEL_DIGEST = "33a55a822e287bde131b58af2d3cdada9502d015e77103df6445c20503f3cd70"
TURN12 = "a7c6ba678401ce7281c5eb985a811c9f35a2db5b"
TURN15 = "ecf3dc706b33b43cca779c25efa309104ed90ff5"

# Digests of the *entire* frozen seal.sources maps (49 and 54 entries).
# Only this exact field can contain source names such as selection_v4.py.
SOURCE_HASHES = {
    TURN12: "7aecbe89b3d69afd5573ffbfd09cb5bc05ace5f69036c7a693f04038b2778a4e",
    TURN15: "558f6dbe734101b496c91bd5f3da011668d746185402ab223573236e20769833",
}
# HEGEL_TREE identifies several different policies in the raw shards.
# Bind the worker settings and backend too, independently of the filename.
POLICIES = {
    TURN12: {
        "B0": "a7d8a520473c075a530e8602da2d3a61d74750acee13b8c7bb4381135081c9f7",
        "B0_emg": "65d488abab6e8330ec5a3b6a066a81ab2b91cc8b459498efc2d49af8fa92af6a",
        "V4.2": "4b7e9bba31cff72e69cdbd610555f258e13c9617789c260a66ca314f3c68faa2",
        "V5_full": "591727d6c7312ecec5add9812d43ebb43948d01ac47c5b4fd45aa6758edae6f8",
        "empty_v3_T1": "7de4bb2c0029b1c91ae1c62ba4541d247c82457b9f9855c639bf623bb8660e96",
        "V5_mem": "8e2a5cfceb52ac6c88b81d0e687ddb772982e2d5f7550cd3e62a79ad8f163f06",
        "V5_mem_latch": "97ec8a09056c7b3959566680e834c8f06cec6300f0e1e38658e8b65da246967f",
        "V5_phys": "990b16ba40c12909efcac89ae8220430968c578101dc3667a11efc07d20cba53",
    },
    TURN15: {
        "B0": "3f4f5a75dae62aa0ee95276c83494ce4400a80a1e2728f3f0fd48302579adaf0",
        "B0_emg": "893b40f432ba825cc3dee0c47e39b493de623c644b092e0b666b541a97d4aca4",
        "V4.2": "f1ce944c0b98e30bebc31f25554fc7f817d1f27c35b5a288309e0006f506b6a3",
        "V5_full": "94e5e36dc23878fc13fd19179aa57780729e31cc0af2b3fd41f146fe2d685b7b",
        "empty_v3_T1": "bc414eb07739dc18e511257b93881f4b48a97515284b68b2bd1db4ff3d4cb7be",
        "B5": "f524310cf94df2fabc2d655292ca631161565e8acdfbf3261c5fc56eb5b379cb",
        "R7_A": "b5f786ee55b06cd3725ca10b263e153292d5c8155b06f198fac104cf376daf7d",
    },
}
FORBIDDEN = re.compile(
    r"replication[\W_]*sealed|unopened[\W_]*confirmation|cert[\W_]*cohort|"
    r"(?:^|[\W_])(?:selection|certification(?=$|[\W_]))|"
    r"fresh[\W_]*selection|town[\W_]*0*11|(?:sealed|regime)[\W_]*t(?![a-z0-9])|"
    r"track[\W_]*n(?![a-z0-9])|"
    r"bench2drive[\W_]*220|bench2drive[\W_]*0\.0\.4[\W_]*val|halos", re.I)
# Paths additionally reject markers embedded anywhere in compound names.
PATH_MARKERS = re.compile(r"selection|certification|bench[\W_]*2[\W_]*drive[\W_]*(?:220|0\.0\.4[\W_]*val)", re.I)


@lru_cache(maxsize=8192)
def _check_text(value, *, path=False):
    while True:
        folded = value.casefold()
        if FORBIDDEN.search(folded) or (path and PATH_MARKERS.search(folded)):
            raise ValueError("FIREWALL_VIOLATION: forbidden cohort or path")
        if "%" not in value:
            return
        decoded = unquote(value)
        if decoded == value:
            return
        value = decoded


def validate_dev_path(path):
    path = Path(path)
    assert_no_forbidden_eval_path(path)
    _check_text(str(path), path=True)
    _check_text(str(path.resolve()), path=True)
    return path


def _shards(directory):
    for path in sorted(validate_dev_path(directory).iterdir()):
        validate_dev_path(path)
        if path.is_symlink():
            raise ValueError("FIREWALL_VIOLATION: symlink inside DEV archive")
        if path.is_dir():
            yield from _shards(path)
        elif (path.name.endswith((".jsonl", ".jsonl.gz")) and path.name.removesuffix(".gz")
              not in ("episode_manifest.jsonl", "decision_sidecar.jsonl", "outcome_sidecar.jsonl")):
            yield path


def _check_document(row):
    if row.get("root", {}).get("partition") != DEV or row.get("regime") not in WORLDS:
        raise ValueError("FIREWALL_VIOLATION: expected DEV-Criticality and a non-T regime")
    seal = row.get("seal", {})
    commit = seal.get("code_commit")
    if commit not in SOURCE_HASHES or canonical_digest(seal.get("sources")) != SOURCE_HASHES[commit]:
        raise ValueError("FIREWALL_VIOLATION: unrecognized frozen source inventory")
    stack = [row]
    while stack:
        record = stack.pop()
        if isinstance(record, dict):
            if record.get("partition", DEV) != DEV or record.get("regime", "N") not in WORLDS:
                raise ValueError("FIREWALL_VIOLATION: inconsistent partition or regime")
            for key, value in record.items():
                if record is seal and key == "sources":
                    continue
                _check_text(key)
                if key.endswith("_path") and isinstance(value, str):
                    validate_dev_path(value)
                if type(value) in (dict, list, str):
                    stack.append(value)
        elif isinstance(record, list):
            stack.extend(v for v in record if type(v) in (dict, list, str))
        elif len(record) != 64 or not re.fullmatch("[0-9a-f]{64}", record):
            _check_text(record)


def read_dev_episodes(paths):
    """Preflight the complete shard inventory before opening its first row."""
    inventory = [validate_dev_path(p) for p in paths]
    for path in inventory:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rb") as stream:
            yield from _decode_stream(path, stream)


def _decode_stream(path, stream):
    for number, line in enumerate(stream, 1):
        if line.strip():
            try:
                row = decode_msg(line)
                _check_document(row)
            except ValueError as error:
                raise ValueError(f"{path}:{number}: {error}") from error
            yield row


def _actuation(row):
    """Resolve the episode FIFO before discarding any declaration sources."""
    run = row["run"]
    initial, timeline = run["decisions"][0], run["timeline"]
    delay = initial.get("actuation_delay_ticks", initial["receipt"].get("actuation_delay_ticks"))
    # Some timelines carry a zero placeholder alongside the measured delay
    # on decision zero. Preserve all other cross-source consistency checks.
    ticks = timeline.get("actuation_delay_ticks", 0)
    if type(delay) is int and delay > 0 and type(ticks) is int and ticks == 0:
        timeline = dict(timeline)
        timeline.pop("actuation_delay_ticks", None)
        if timeline.get("actuation_delay_s") == 0.:
            del timeline["actuation_delay_s"]
        row = dict(row, run=dict(run, timeline=timeline))
    return ActuationFIFOV4.from_row(row)


@dataclass(frozen=True)
class _VerifiedTranscript:
    fifo: ActuationFIFOV4
    commands: tuple
    receipts: tuple


def _v5_executor(run, settings):
    """Bind the reset options and the actual worker inputs to the pinned policy seal."""
    from .contingency_arms import UnifiedContingencyExecutor

    options = dict(run["config"])
    config = options.copy()
    support = None
    for key, digest in (("tree_json_path", "tree_file_sha256"), ("leaf_support_path", "leaf_support_sha256"),
                        ("prior_model_path", "prior_sha256")):
        if key in config:
            data = validate_dev_path(config.pop(key)).read_bytes()
            config[digest] = sha256(data).hexdigest()
            if key == "leaf_support_path":
                support = data
    if "tree_file_sha256" in config:
        config["tree_sha256"] = run["tree_sha256"]
    if config != settings or (support is not None and "leaf_support" in options):
        raise ValueError("V5 reset inputs disagree with sealed settings")
    if support is not None:
        del options["leaf_support_path"]
        options["leaf_support"] = decode_msg(support)
    executor = UnifiedContingencyExecutor.from_reset_config(options)
    if (executor.settings_digest != run["settings_digest"] or executor.tree_sha256 != run["tree_sha256"]
            or executor.settings.get("tree_file_sha256") != settings.get("tree_file_sha256")
            or executor.prior_sha256 != run["prior_sha256"]):
        raise ValueError("V5 executor disagrees with worker reset")
    return executor


def _verified_pid_step(planner, obs, tick, front, t):
    """Recover the exact PID transition before checking the executor's arbitration."""
    previous = planner.memory
    base = planner.propose(obs)
    speed_error, error, _ = planner._pending
    # The collector's libm atan2 can differ by one ULP. Dividing by the
    # 0.65-radian full lock can move the pursuit error by two ULPs. Only
    # retry those adjacent inputs if the local transition fails. Each must
    # reproduce the base command AND the complete post-feedback memory hash.
    candidate = base
    for offset in (0, -1, 1, -2, 2):
        if offset:
            if not error or abs(error) == 1.:
                break
            alternate = error
            for _ in range(abs(offset)):
                alternate = math.nextafter(alternate, math.copysign(1., offset))
            ds = (alternate - previous.prev_steer_error) / DT if previous.tick_count else 0.
            steer = alternate + .04 * previous.steer_integral + .005 * ds
            candidate = replace(base, steer=min(1., max(-1., steer)))
            planner.memory = previous
            planner._pending = speed_error, alternate, candidate
        if candidate != tick.receipt.u_base:
            continue
        planner.apply_feedback(tick.receipt.u_applied)
        pid = planner.controller_memory_digest
        if canonical_digest(dict(planner=pid, front_history_digest=front)) == tick.controller_memory_digest:
            return candidate, pid
    raise ValueError(f"V5 causal state divergence at {t}")


def _verified_v5_commands(run, fifo, settings):
    """Verify both receipt seals and independently execute every V5 arbitration once."""
    from .overlay_screen import _scripts
    from .track_s import TrackSObservation, TrackSPlanner

    config, decisions = run["config"], run["decisions"]
    # The matrix verifier rebuilds CommandReceipt for both the offer and
    # feedback. It binds routing, observation, actuator FIFO and next memory.
    try:
        trace = _scripts().matrix._trace(
            decisions, "HEGEL_TREE", run["prior_sha256"], run["tree_sha256"],
            settings_digest=run["settings_digest"], wait_mode=config.get("wait_mode", "full_wait"), fifo=fifo)
    except (KeyError, TypeError) as exc:
        raise ValueError("incomplete V5 command transcript") from exc
    executor = _v5_executor(run, settings)
    planner = TrackSPlanner(executor.config)
    pid = planner.controller_memory_digest
    verified, receipts = [], []
    for t, (step, tick) in enumerate(zip(decisions, trace)):
        obs = TrackSObservation.from_step(step["observation"])
        if obs.decision_ns != t * 50_000_000:
            raise ValueError("non-contiguous observation clock")
        receipt = tick.receipt
        final = step["receipt"]
        # The executor sees the pre-decision PID state. Advance it only
        # after comparing its independent offer with the worker receipt.
        base, next_pid = _verified_pid_step(planner, obs, tick, final["front_history_digest"], t)
        offer = executor.evaluate(obs, base, controller_memory_digest=pid)
        # The worker emits both nullable fields on V5_full. The monitor has
        # already converted nonfinite margins to None before IPC encoding.
        expected = dict(phase=executor.machine.phase.value, emergency_active=executor.emergency_active,
                        arbitration_reason=offer.arbitration_reason, trigger_reason=executor.trigger_reason,
                        protective_handoff_mode=executor.protective_handoff_mode,
                        monitor_record=executor.monitor_record)
        if (offer.u_base != receipt.u_base or offer.u_proposed != receipt.u_proposed
                or offer.u_selected != receipt.u_selected or offer.guard_state != receipt.guard_state
                or encode_msg(expected) != encode_msg({k: final[k] for k in expected if k in final})):
            raise ValueError(f"V5 worker replay divergence at {t}")
        # Keep the verified inputs to clearance scanning independent of the raw row.
        receipts.append(dict(expected, u_selected=final["u_selected"].copy(), u_applied=final["u_applied"].copy()))
        executor.advance(receipt.u_applied)
        pid = next_pid
        if executor.bindings["front_history_digest"] != final["front_history_digest"]:
            raise ValueError(f"V5 causal state divergence at {t}")
        verified.append((offer.u_selected, receipt.u_applied))
    return _VerifiedTranscript(fifo, tuple(verified), tuple(receipts))


def _validate_episode(row, arm):
    root, run = row["root"], row["run"]
    expected = "HEGEL_TREE" if arm in ("V4.2", "V5_full") else arm
    if (row["arm"] != expected or run["config"]["arm"] != expected
            or root.get("source_manifest_digest") != MANIFEST or run["source_manifest_digest"] != MANIFEST
            or run["criticality_profile"] != root["criticality_profile"]
            or run["controller_speed_limit_mps"] != root["criticality_profile"]["ego_speed_mps"]
            or run["prehistory_s"] != 3.5 or root["prehistory_s"] != 3.5
            or run["follower_cohort"] != "continuous_gap_delayed"
            or run["versions"] != {"client": "0.9.15", "server": "0.9.15"}):
        raise ValueError("unbound archive configuration or manifest")
    if arm == "V5_full":
        for flag in ("enable_owned_revision", "enable_protective_handoff", "enable_track_memory",
                     "enable_v5_hidden_physics", "enable_v5_locus_latch", "enable_v5_unified_initiation"):
            if run["config"].get(flag) is not True or row["seal"]["settings"].get(flag) is not True:
                raise ValueError("V5_full configuration does not match the frozen policy")
    timeline, decisions = run["timeline"], run["decisions"]
    start = timeline["observation_start_frame"]
    delay = root["criticality_profile"]["obs_delay_s"]
    if (not 0. <= delay <= MAX_ONLINE_OBS_LAG_TICKS * DT
            or timeline.get("obs_delay_s", 0.) != delay or timeline.get("obs_delay_ticks", 0) != round(delay / DT)
            or not decisions or len(decisions) != row["metrics"]["ticks"]
            or any(d["frame"] != start + t or d["applied_frame"] != start + t + 1
                   for t, d in enumerate(decisions))):
        raise ValueError("invalid delivery or feedback clock")
    safe = not run["collisions"] and not row["metrics"]["timeout"] and all(
        row["metrics"][k] is True for k in ("completed", "legal", "script_executed", "follower_tracking_ok"))
    if row["safe"] is not safe:
        raise ValueError("contradictory safety outcome")
    from .overlay_screen import _scripts

    matrix = _scripts().matrix
    matrix._verify_ego_box_geometry(run)
    regime = row.get("regime")
    if regime is not None or "criticality_stratum" in root:
        stratum = root.get("criticality_stratum")
        if not stratum or "criticality_profile" not in root:
            raise ValueError("unbound archive criticality stratum or profile")
        phys = matrix._root_physics(root)
        if not all(root["criticality_profile"].get(k) == v for k, v in phys.items() if k != "is_criticality"):
            raise ValueError("unbound archive criticality stratum or profile")
    if regime is not None:
        expected_rear_delay = matrix._response_delay(regime, run["follower_cohort"])
        if (run.get("follower_response_delay_s") != expected_rear_delay
                or timeline.get("rear_response_delay_s") != expected_rear_delay):
            raise ValueError("unexpected follower response delay")
        if expected_rear_delay is not None and "rear_speed_error_mps" in timeline:
            tracked = matrix._follower_tracking_ok(
                regime, dict(timeline, follower_cohort=run["follower_cohort"]), row["metrics"])
            if row["safe"] and not tracked:
                raise ValueError("inconsistent R follower tracking")
    else:
        allowed_delays = (None, matrix._response_delay("R", run["follower_cohort"]))
        if (run.get("follower_response_delay_s") not in allowed_delays
                or timeline.get("rear_response_delay_s") not in allowed_delays
                or run.get("follower_response_delay_s") != timeline.get("rear_response_delay_s")):
            raise ValueError("unexpected follower response delay")
    if arm == "V5_full":
        return _verified_v5_commands(run, _actuation(row), row["seal"]["settings"])


def gate_verdict(frozen, envelope, strict=0., *, upper_bound=None, premature=0, unsafe_credits=0):
    """Only the independent relaxation can establish insufficient opportunity."""
    if frozen >= REQUIRED_RECOVERY and not premature and not unsafe_credits:
        return "PASS_TO_BOUNDED_MECHANISM"
    if max(strict, envelope) >= REQUIRED_RECOVERY:
        return "OPPORTUNITY_ONLY_OR_ORACLE_FEASIBLE"
    if upper_bound is not None and max(0., strict, envelope) <= upper_bound < REQUIRED_RECOVERY:
        return "STOP_INSUFFICIENT_RECOVERABLE_BURDEN"
    return "BOUNDED_SEARCH_INCONCLUSIVE"


@dataclass
class Clearance:
    owned: int | None = None
    release: int | None = None
    threat: int | None = None
    passed: int | None = None  # Diagnostic only. This is censored bumper overlap.
    sightline: int | None = None
    holding: list[int] = field(default_factory=list)
    handoff: list[int] = field(default_factory=list)
    rules: list[frozenset[str]] = field(default_factory=list)

    @property
    def domain(self):
        return self.holding + self.handoff

    def first(self, banned=(), *, eligible=False):
        ticks = self.domain if eligible else range(len(self.rules))
        return next((t for t in ticks if self.rules[t].difference(banned)), None)

    @property
    def clear(self):
        return self.first()

    @property
    def eligible(self):
        return self.first(eligible=True)

    @property
    def kind(self):
        return min(self.rules[self.clear]) if self.clear is not None else "none"


def _preempted(receipt):
    monitor = receipt.get("monitor_record") or {}
    selected = receipt["u_selected"]
    reason = receipt.get("arbitration_reason", "").lower()
    return (receipt["phase"] == "PHYSICAL_FALLBACK" or receipt.get("emergency_active")
            or "emergency" in reason or "fallback" in reason or "stale" in reason
            or receipt.get("protective_handoff_mode") == "PHYSICAL_FALLBACK"
            or monitor.get("override_applied") or monitor.get("unresolved_conflict")
            or receipt.get("trigger_reason") == "stale_observation"
            or selected.get("hand_brake") or selected.get("reverse"))


def _fresh(obs):
    if not obs or not obs.get("ego", {}).get("geometry_valid"):
        return False
    now = obs["decision_ns"]
    fresh = {p["sensor"] for p in obs.get("packets", ())
             if p["capture_ns"] == now and p["arrival_ns"] == now}
    return ({"front", "lidar", "speed", "rear"} <= fresh
            and all(obs.get(f"visible_{side}_tracks") is not None for side in ("front", "side", "rear")))


def _finite_geometry(*values):
    return all(type(value) in (float, int) and math.isfinite(value) for value in values)


def _clearance_geometry_valid(ego):
    return _finite_geometry(ego.get("relative_heading_rad"), ego.get("lateral_offset_m"),
                            ego.get("lane_width_m"), ego.get("ego_half_length_m"), ego.get("ego_half_width_m"),
                            ego.get("ego_box_offset_x_m", 0.), ego.get("left_boundary_m", 0.),
                            ego.get("right_boundary_m", 0.))


# Each fixed FIFO age carries its own near-face interval relative to the
# bumper at acquisition. Subtracting the interval between consecutive
# captures avoids accumulating correlated errors from the odometry origin.
@dataclass
class _Locus:
    ranges: dict = field(default_factory=dict)
    lateral: tuple[float, float] | None = None
    y_lo: float = math.inf
    y_hi: float = -math.inf
    blocked: bool = False
    censored: bool = False
    unresolved: bool = False

    def cover_lateral(self, van, poses):
        # Enclose the centre in lane coordinates at every possible capture
        # pose. A live side scan has only the current pose as a candidate.
        y = van["lateral_m"]
        lo, hi = math.inf, -math.inf
        for ego in poses:
            centre = ego["lateral_offset_m"] + y
            error = abs(ego["relative_heading_rad"]) * (
                van["gap_m"] + 6. + ego["ego_half_length_m"] + abs(y) + 1.)
            lo, hi = min(lo, centre - error), max(hi, centre + error)
        if self.lateral is None:
            self.lateral = lo, hi
        elif lo > self.lateral[1] + .5 or hi < self.lateral[0] - .5:
            self.blocked = True
        self.y_lo = min(self.y_lo, lo - 1.)
        self.y_hi = max(self.y_hi, hi + 1.)

    def advance(self, history, vans, side_vans):
        if self.blocked:
            return
        if (len(vans) > 1 or len(side_vans) > 1
                or any(v["speed_mps"] or "lateral_m" not in v for v in vans + side_vans)):
            self.blocked = True
            return
        if len(history) > 1:
            # Continue accumulating heading uncertainty through dropouts.
            a, b = history[-2:]
            drift = DT * max(a["speed_mps"], b["speed_mps"]) * max(
                abs(a["relative_heading_rad"]), abs(b["relative_heading_rad"]))
            self.y_lo -= drift
            self.y_hi += drift
        van = vans[0] if vans else None
        gap = van["gap_m"] if van else None
        if van:
            self.cover_lateral(van, history[-1-MAX_ONLINE_OBS_LAG_TICKS:])
            if self.censored and gap > 0.:
                self.blocked = True
                return
            self.censored |= gap <= 0.
        if side_vans:
            if self.lateral is None:
                self.blocked = True
                return
            self.cover_lateral(side_vans[0], history[-1:])
        if not self.ranges:
            if gap is not None and gap > 0.:
                self.ranges = {k: (gap - .05, gap + .05) for k in range(MAX_ONLINE_OBS_LAG_TICKS + 1)}
            return
        possible = {}
        for k, (lo, hi) in self.ranges.items():
            q = max(0, len(history) - 1 - k)
            if q:
                # The front FIFO repeats frame zero until filled.
                a, b = (e["speed_mps"] * math.cos(e["relative_heading_rad"]) for e in history[q-1:q+1])
                lo -= DT * max(a, b) + 1.e-9
                hi -= DT * min(a, b) - 1.e-9
            if gap is not None and gap > 0.:
                lo, hi = max(lo, gap - .05), min(hi, gap + .05)
            if lo <= hi:
                possible[k] = (lo, hi)
        # Never discard an outstanding obligation to explain a new return.
        self.blocked |= not possible
        self.ranges = possible

    def visible(self, history, *, positive=None):
        """Check the outer ray at the nearest crossing for every feasible age.

        The blocker extends at most 6 m, the emergence zone spans 6.5–7.8 m
        from the near face. The camera is 10 cm ahead of the bumper. A
        positive scan must also cover the entire front sector, including
        the outermost actor edge, with no nearer return.
        """
        if self.blocked or not self.ranges:
            return False
        for k, (lo, hi) in self.ranges.items():
            # Each longitudinal interval belongs to a different capture.
            # Project the lane-fixed blocker into that same camera frame.
            ego = history[max(0, len(history) - 1 - k)]
            half = ego["ego_half_length_m"]
            y_lo = self.y_lo - ego["lateral_offset_m"]
            y_hi = self.y_hi - ego["lateral_offset_m"]
            extent = max(abs(y_lo), abs(y_hi))
            far = hi + 6.
            error = abs(ego["relative_heading_rad"]) * (max(abs(lo), abs(far)) + half + extent)
            inner = max(0., y_lo - error, -y_hi - error)
            outer = max(extent + error + .4, ego["ego_half_width_m"])
            if inner <= ego["ego_half_width_m"] and far + 2. * half >= 0.:
                return False  # The solid itself can still occupy the ego corridor.
            if far >= .1 and outer * (far - .1) / (far + .5 - .1) >= inner:
                return False
            if positive is not None:
                near = half + ego.get("ego_box_offset_x_m", 0.) + lo + 6.5
                if (near <= max(outer, .5 * ego["lane_width_m"])
                        or lo + 6.5 <= .1 or positive <= hi + 7.8):
                    return False
        return True


@dataclass
class _Crossing:
    """IPC has no actor IDs. Require one uninterrupted, kinematically
    consistent crossing with a positive return on the opposite side.
    """
    kind: str
    first_y: float
    y: float
    gap: float
    speed: float
    front: bool
    invalid: bool = False

    def update(self, tracks, ego, front):
        if self.invalid or len(tracks) != 1 or self.front != front:
            self.invalid = True
            return False
        track = tracks[0]
        y, speed, gap = track.get("lateral_m", 0.), track["speed_mps"], track["gap_m"]
        bound = max(speed, self.speed)
        if (track.get("kind") != self.kind or not self.first_y or "lateral_m" not in track
                or abs(y - self.y) > bound * DT + .05
                or (y - self.y) * self.first_y > .01
                or abs(gap - self.gap) > (ego["speed_mps"] + bound) * DT + .1):
            self.invalid = True
            return False
        self.y, self.gap, self.speed = y, gap, bound
        if self.first_y * y >= 0. or not speed:
            return False
        # Bound motion in either axis until even the ego rear is clear.
        # Require the strong-brake suffix to retain this speed floor too.
        length, radius, vmax = {"pedestrian": (.8, .4, 3.2), "cyclist": (1.8, .5, 8.),
                                "vehicle": (4.5, 1.1, 15.)}[self.kind]
        vmax = max(vmax, bound)
        closing = .75 * ego["speed_mps"] - vmax
        if closing <= 0.:
            return False
        age = MAX_ONLINE_OBS_LAG_TICKS * DT
        distance = gap + 2. * ego["ego_half_length_m"] + length + vmax * age
        reach = vmax * (age + distance / closing)
        lane = max(abs(ego.get("left_boundary_m", 0.)), ego.get("right_boundary_m", 0.),
                   .5 * ego["lane_width_m"]) + abs(ego["lateral_offset_m"])
        return abs(y) > lane + radius + reach


def scan_clearance(decisions, *, brake_cap=1.):
    """Forward-only delivered IPC scan of the first maneuver and its handoff."""
    result, locus, history = Clearance(), _Locus(), []
    crossing = None
    closed = False
    max_heading = 0.
    for t, step in enumerate(decisions):
        result.rules.append(frozenset())
        receipt = step["receipt"]
        phase = receipt["phase"]
        if result.owned is None and phase in ("PREPARING", "COMMITTED", "PHYSICAL_FALLBACK"):
            result.owned = t
        if result.owned is not None and result.release is None and phase in ("RECOVERING", "BASE"):
            result.release = t
        if result.release is not None and (phase != "RECOVERING" or t >= result.release + HANDOFF_TICKS):
            closed = True
        obs = step.get("observation")
        history.append(obs.get("ego") if obs else None)
        if not _fresh(obs) or obs["decision_ns"] != t * 50_000_000:
            # A missed scan could have contained the sole distinguishing return.
            locus.blocked = True
            if crossing:
                crossing.invalid = True
            continue
        ego = obs["ego"]
        if not closed and result.owned is not None and not _preempted(receipt):
            if phase == "RECOVERING":
                result.handoff.append(t)
            elif phase in ("PREPARING", "COMMITTED") and receipt["u_selected"]["throttle"] == 0.:
                result.holding.append(t)
        front, side = obs["visible_front_tracks"], obs["visible_side_tracks"]
        vans = [tr for tr in front if tr.get("kind") == "occluder"]
        side_vans = [tr for tr in side if tr.get("kind") == "occluder"]
        geometry = _clearance_geometry_valid(ego)
        if geometry:
            max_heading = max(max_heading, abs(ego["relative_heading_rad"]))
        else:
            locus.blocked = True
        locus.advance(history, vans, side_vans)
        if locus.censored and result.passed is None:
            result.passed = t
        if any(c["kind"] in ("hazard", "crossing") and c["score"] > 0. for c in obs.get("front_cues", ())):
            locus.blocked = True
        others = [tr for tr in front + side if tr.get("kind") != "occluder"]
        ray = geometry and locus.visible(history)
        if ray and result.sightline is None:
            result.sightline = t
        negative = (geometry and front and not side and not max_heading
                    and all(tr.get("kind") == "vehicle" and "lateral_m" in tr and tr["speed_mps"] == 0.
                            for tr in front)
                    and locus.visible(history, positive=min(tr["gap_m"] for tr in front)))
        moving = [tr for tr in others if tr["speed_mps"] > .1]
        half_width = ego.get("ego_half_width_m")
        if not negative and any(tr["speed_mps"] > .1 or not _finite_geometry(half_width) or
                                abs(tr.get("lateral_m", 0.)) <= half_width + 1.1 for tr in others):
            if result.threat is None:
                result.threat = t
                if len(others) == len(moving) == 1 and moving[0].get("kind") in ("pedestrian", "cyclist", "vehicle"):
                    tr = moving[0]
                    y = tr.get("lateral_m", 0.)
                    crossing = _Crossing(tr["kind"], y, y, tr["gap_m"], tr["speed_mps"], tr in front)
        if others and not moving:
            # A dropped stationary blocker remains an obligation unless it
            # was beyond even a full-speed run and terminal emergency stop.
            cap = ego.get("speed_limit_mps", math.inf)
            if not negative or not math.isfinite(cap) or min(tr["gap_m"] for tr in others) <= (
                    (DEADLINE - t + MAX_ONLINE_OBS_LAG_TICKS) * DT * cap + _weak_backup(cap, 0., brake_cap)):
                locus.unresolved = True
        retired = crossing and geometry and crossing.update(others, ego, bool(others and others[0] in front))
        if closed or result.owned is None or locus.blocked or not geometry:
            continue
        if result.threat is not None:
            if retired and not locus.unresolved and (ray or locus.lateral is None):
                result.rules[t] = frozenset([RETIREMENT])
        elif negative and not locus.unresolved:
            result.rules[t] = frozenset([NEGATIVE])
        elif ray and not others and not locus.unresolved:
            result.rules[t] = frozenset([SIGHTLINE])
    return result


def _distinction(left, right):
    """The oracle sees *only* delivered observation differences on the common clock."""
    for t, (a, b) in enumerate(zip(left, right)):
        x, y = a["observation"], b["observation"]
        if encode_msg(x) != encode_msg(y):
            return t, sorted(k for k in x.keys() | y.keys()
                             if k not in x or k not in y or canonical_digest(x[k]) != canonical_digest(y[k]))
    return None, []


@dataclass
class Evidence:
    scans: dict
    split: int | None
    channels: list
    rear_split: int | None
    premature: dict

    @property
    def unsafe(self):
        return frozenset().union(*self.premature.values())


def _evidence(runs):
    scans = {}
    for w in WORLDS:
        fifo, _ = _plant(runs[w])
        scans[w] = scan_clearance(runs[w]["decisions"], brake_cap=dict(fifo.limits).get("brake", 1.))
    split, channels = _distinction(runs["N"]["decisions"], runs["E"]["decisions"])
    rear_split, _ = _distinction(runs["R"]["decisions"], runs["E_R"]["decisions"])
    premature = {}
    for nominal, twin, difference in (("N", "E", split), ("R", "E_R", rear_split)):
        threat = scans[twin].threat
        for world in (nominal, twin):
            premature[world] = {rule for t, rules in enumerate(scans[world].rules)
                                if difference is None or t < difference or threat is None or t < threat
                                for rule in rules}
    return Evidence(scans, split, channels, rear_split, premature)


def _exclude_unsafe_rules(panel):
    """Freeze the admissible rule set before constructing any suffix."""
    return frozenset(rule for evidence in panel for rule in evidence.unsafe)


def fifo_prefix_hash(decisions, stop):
    """Include every bit of both commands on [0, stop), excluding t feedback."""
    return canonical_digest([{k: step["receipt"][k] for k in ("u_applied", "u_selected")}
                             for step in decisions[:stop]])


def _scores(base, trial, v_ref):
    return (telemetry.compute_legacy_profile_burden(base, trial, v_ref=v_ref),
            telemetry.compute_full_horizon_burden(base, trial, v_ref=v_ref)["full_horizon_scalar"])


def _remaining(base, trial, v_ref, tick):
    """Slice numerators only. The denominators remain the original two horizons."""
    if tick is None:
        return 0., 0.
    paired = min(base.ticks, trial.ticks)

    def cost(n, effort_end):
        lost = math.fsum(max(0., base.speed_mps[t] - trial.speed_mps[t]) for t in range(tick, n))
        brake = math.fsum(max(0., trial.brake[t] - base.brake[t]) for t in range(tick, effort_end))
        steer = math.fsum(abs(trial.steer[t] - base.steer[t]) for t in range(tick, effort_end))
        return lost / (n * v_ref) + brake / n + steer / n

    return cost(HORIZON, PREHISTORY), cost(paired, paired)


def _box(actor, yaw):
    """Project the actual bounding box (including offset) onto the approach."""
    a = math.radians(actor["yaw"]) - yaw
    c, s = math.cos(a), math.sin(a)
    dx, dy, _ = actor["box_offset"]
    hx, hy, _ = actor["extent"]
    x, y = actor["x"], actor["y"]
    return (x * math.cos(yaw) + y * math.sin(yaw) + c * dx - s * dy,
            y * math.cos(yaw) - x * math.sin(yaw) + s * dx + c * dy,
            abs(c) * hx + abs(s) * hy, abs(s) * hx + abs(c) * hy)


def _snapshot_frames(run, ticks=None):
    start = run["timeline"]["observation_start_frame"]
    return {s["frame"] - start: {a["actor_id"]: a for a in s["actors"]}
            for s in run.get("snapshots", ())
            if s["frame"] >= start and (ticks is None or s["frame"] - start in ticks)}


def _corridor_yaw(run, frames, anchor=0):
    """Lane tangent at the anchor, in the snapshots' world coordinates."""
    ego_id = run.get("actors", {}).get("ego")
    if ego_id is None or anchor not in frames or ego_id not in frames[anchor]:
        return None
    yaw = math.radians(frames[anchor][ego_id]["yaw"])
    steps = run.get("decisions") or ()
    ego = (steps[anchor].get("observation") or {}).get("ego") or {} if anchor < len(steps) else {}
    return yaw - float(ego.get("relative_heading_rad", 0.))


def _origin_progress(first, last, yaw):
    """Project the displacement of the actor origin onto a fixed axis."""
    return (math.cos(yaw) * (last["x"] - first["x"])
            + math.sin(yaw) * (last["y"] - first["y"]))


class _ProjectedBoxes(dict):
    """Keep the local ego measurements alongside the projected actor tapes."""

    def __init__(self, tapes, ego_actors, steps):
        from .overlay_screen import _scripts

        super().__init__(tapes)
        self.ego_actors = ego_actors
        # A projected half-width changes with yaw. Bind the local extents
        # and offsets across the whole tape, including the pre-issue prefix.
        matches = _scripts().matrix._ego_box_matches
        self.ego_box_verified = all(matches((step.get("observation") or {}).get("ego") or {}, actor)
                                    for step, actor in zip(steps, ego_actors))


def _boxes(run, anchor=0):
    frames = _snapshot_frames(run)
    yaw = _corridor_yaw(run, frames, anchor)
    if yaw is None:
        raise ValueError("missing ego snapshot at corridor anchor")
    # The final applied frame can supply one more actor sample even though
    # there is no decision (and hence no lane observation) at that frame.
    tapes = {role: [_box(frames[t][actor_id], yaw) for t in range(
        len(run["decisions"]) if role == "ego" else len(frames))]
        for role, actor_id in run["actors"].items()}
    ego_actors = [frames[t][run["actors"]["ego"]] for t in range(len(tapes["ego"]))]
    return _ProjectedBoxes(tapes, ego_actors, run["decisions"])


def retrospective_e_proxy_clear_tick(b0_e, b0_n, nominal_ego):
    """Historical O2 upper-bound reference only. Never called by the detector."""
    timeline = b0_e["timeline"]
    start = timeline["observation_start_frame"]
    if timeline["first_los_frame"] is None or timeline["launch_frame"] is None:
        return None
    los = timeline["first_los_frame"] - start
    onset = timeline["launch_frame"] - start
    ego = _boxes(b0_e)["ego"]
    boxes = _boxes(b0_n)
    x, _, half, _ = boxes["ego"][0]
    van, _, size, _ = boxes["van"][0]
    reveal = min(ego[los][0] - ego[0][0], max(0., van + size - x - half))
    delay = timeline.get("obs_delay_ticks", 0)
    return next((t + delay for t in range(onset, len(nominal_ego) - delay)
                 if nominal_ego[t][0] - nominal_ego[0][0] >= reveal), None)


def _actor_box(tape, tick):
    if tick < len(tape):
        return tape[tick]
    x, y, hx, hy = tape[-1]
    if len(tape) == 1:
        return tape[-1]
    dt = tick - len(tape) + 1
    return x + dt * (x - tape[-2][0]), y + dt * (y - tape[-2][1]), hx, hy


def _front_margin(boxes, tick, stations, swept=None):
    """Minimum separating-axis gap over whole intervals, including parked solids."""
    worst = math.inf
    for role, tape in boxes.items():
        if role in ("ego", "rear"):
            continue
        for j, (left, right) in enumerate(zip(stations, stations[1:])):
            i = tick + j
            a, b = _actor_box(tape, i), _actor_box(tape, i + 1)
            if swept is None:
                _, y, hx, hy = boxes["ego"][min(i, len(boxes["ego"]) - 1)]
                x0, x1, y0, y1 = left - hx, right + hx, y - hy, y + hy
            else:
                x0, x1, y0, y1 = swept[j]
            dx = max(min(a[0], b[0]) - x1, x0 - max(a[0], b[0])) - max(a[2], b[2])
            dy = max(min(a[1], b[1]) - y1, y0 - max(a[1], b[1])) - max(a[3], b[3])
            worst = min(worst, max(dx, dy))
    return None if worst == math.inf else worst


def _follower(run):
    """Replay the R gap follower at its measured launch separation and configured cruise."""
    from .dev_criticality_v1 import validate_criticality_profile
    from .overlay_screen import _scripts

    first = run["decisions"][0]["observation"]
    rear = first["visible_rear_tracks"]
    expected = _scripts().matrix._response_delay("R", run.get("follower_cohort", "continuous_gap_delayed"))
    if (len(rear) != 1
            or run["timeline"].get("rear_response_delay_s") != expected
            or run.get("follower_response_delay_s") != expected):
        raise ValueError("missing or inconsistent R follower")
    profile = run["criticality_profile"]
    if "criticality_stratum" in run:
        validate_criticality_profile(profile, run["criticality_stratum"])
    return SimpleNamespace(follower_gap_m=rear[0]["gap_m"], follower_speed_mps=rear[0]["speed_mps"],
                           follower_delay_s=expected,
                           follower_cruise_speed_mps=profile["rear_speed_mps"])


def _rear_margin(follower, speeds):
    # Same continuous inter-sample minima and delayed feedback as O2. Use
    # speed differences for the measured prefix, never reported future gears.
    motion = SimpleNamespace(v=speeds, a=[(b - a) / DT for a, b in zip(speeds, speeds[1:])])
    return _rear(follower, motion, follower_target="scripted_target_velocity")


def _stopped_rear_margin(follower, prefix, speeds, stations):
    """Replay the matrix follower through rest, retaining its entire delay history."""
    from .overlay_screen import _scripts

    cruise = follower.follower_cruise_speed_mps
    driver = _scripts().matrix._GapFollower(follower.follower_delay_s, cruise)
    gap = worst = follower.follower_gap_m
    history = prefix + speeds
    for i, (v, after) in enumerate(zip(history, history[1:])):
        target = driver.step(v, gap)
        j = i - len(prefix)
        # A plant can reach rest partway through a slot. Feed the
        # true gap back to the driver even on that last partial interval.
        ds = stations[j+1] - stations[j] if j >= 0 else .5 * DT * (v + after)
        if v < target < after:
            worst = min(worst, gap - .5 * DT * (target - v)**2 / (after - v))
        gap += ds - DT * target
        worst = min(worst, gap)
    # A stationary ego can still be hit well after its last brake command.
    # Drain the delay even if the follower happens to pause before then.
    elapsed = 0
    while True:
        target = driver.step(0., gap)
        if elapsed >= driver.delay_ticks and target == 0.:
            return min(worst, gap)
        if target and gap - DT * target == gap:
            return -math.inf  # No representable progress toward a verified stop.
        gap -= DT * target
        elapsed += 1


@dataclass
class Sweep:
    intervals: list
    progress: float
    rear_loss: float
    lateral_delta: float = 0.


@dataclass
class Terminal:
    weak: list
    weak_speeds: list
    nominal: list
    nominal_speeds: list
    strong: list
    strong_speeds: list
    steers: list
    weak_swept: Sweep | None
    nominal_swept: Sweep | None
    strong_swept: Sweep | None

    @property
    def plants(self):
        return ((self.weak, self.weak_speeds, self.weak_swept),
                (self.nominal, self.nominal_speeds, self.nominal_swept),
                (self.strong, self.strong_speeds, self.strong_swept))

    def rear_margin(self, follower, prefix):
        # Delayed gap feedback can make any of the three responses the worst.
        return min(_stopped_rear_margin(follower, prefix, speeds, stations) - swept.rear_loss
                   for stations, speeds, swept in self.plants)


@dataclass
class Suffix:
    stations: list
    speeds: list
    accelerations: list
    speed_cap: float
    steers: list = field(default_factory=list)
    weak: list = field(default_factory=list)
    weak_speeds: list = field(default_factory=list)
    strong: list = field(default_factory=list)
    strong_speeds: list = field(default_factory=list)
    weak_stop: float = 0.
    swept: Sweep | None = None
    weak_swept: Sweep | None = None
    strong_swept: Sweep | None = None
    delay: int = 0
    terminal: Terminal | None = None

    @property
    def weak_speed(self):
        return self.weak_speeds[-1]


@dataclass
class Plan:
    status: str
    suffix: Suffix | None = None
    boundary: bool = False
    lane_veto_reason: str | None = None


def _accel(control):
    return ACCEL * control["throttle"] - BRAKE * control["brake"]


def _brake_step(v, a, *, strong):
    """Replay the same pedal, splitting at 6 m/s and rest within a slot."""
    if a >= 0.:
        return DT * (v + .5 * DT * a), v + DT * a
    high = -a if strong else -a * GEAR_ZERO_BRAKE / BRAKE
    # Preserve the partial-pedal spike floor while covering the full V5.2
    # bound at full pedal and the proportional response during release.
    low = max(PARTIAL_BRAKE_SPIKE, -a * STRONG_LOW / BRAKE) if strong else -a
    return (stop_distance(v, high, low, LOW, elapsed=DT),
            stop_speed(v, high, low, LOW, elapsed=DT))


def _weak_brakes(v, previous, brake_cap, *, distance_only=False):
    """Yield pedal acceleration, travel and end speed on the weak stop clock."""
    if brake_cap <= 0.:
        raise ValueError("no braking authority")
    peak = BRAKE * brake_cap
    while v > 0. or previous > 0.:
        a = max(previous - SLEW, -peak, -_ramp_limit(v))
        if a > previous + SLEW + 1.e-10:
            raise ValueError("infeasible brake slew")
        if distance_only and a == -peak and peak <= SLEW:
            # Arbitrarily small clips can require millions of identical
            # slots. Only the final slot needs a partial pedal to reach
            # rest exactly at the sample boundary.
            high = GEAR_ZERO_BRAKE * brake_cap
            duration = stop_duration(v, high, peak, LOW)
            if not math.isfinite(duration) or duration / DT >= 2**52:
                raise ValueError("unresolvable brake duration")
            elapsed = max(0, math.ceil(duration / DT) - 1) * DT
            distance = stop_distance(v, high, peak, LOW, elapsed=elapsed)
            yield a, distance + .5 * DT * stop_speed(v, high, peak, LOW, elapsed=elapsed), 0.
            return
        ds, after = _brake_step(v, a, strong=False)
        if a < 0. and after >= v:
            raise ValueError("ineffective braking")
        yield a, ds, after
        v, previous = after, a


@lru_cache(maxsize=8192)
def _weak_backup(v, previous, brake_cap=1.):
    """Distance bound for the online check, which has no future actor tape."""
    try:
        return math.fsum(ds for _, ds, _ in _weak_brakes(v, previous, brake_cap, distance_only=True))
    except ValueError:
        return math.inf


def _terminal_paths(trace, ego, brake_cap):
    """Drive all three plants with identical slew-limited pedals through the weak stop."""
    weak, fast = trace.weak.copy(), trace.weak_speeds.copy()
    nominal, speeds = trace.stations.copy(), trace.speeds.copy()
    strong, slow = trace.strong.copy(), trace.strong_speeds.copy()
    for a, travel, v in _weak_brakes(fast[-1], trace.accelerations[-1], brake_cap):
        weak.append(weak[-1] + travel)
        fast.append(v)
        # Uniform nominal braking stops within the slot and holds at rest
        # while the weak plant continues to consume the same pedal sequence.
        speed = speeds[-1]
        if a < 0. and speed + DT * a <= 0.:
            ds, after = speed * speed / (2. * -a), 0.
        else:
            ds, after = DT * (speed + .5 * DT * a), max(0., speed + DT * a)
        nominal.append(nominal[-1] + ds)
        speeds.append(after)
        ds, after = _brake_step(slow[-1], a, strong=True)
        strong.append(strong[-1] + ds)
        slow.append(after)
    if fast[-1] or speeds[-1] or slow[-1]:
        raise ValueError("terminal brake did not reach rest")
    steers = trace.steers + [0.] * (len(weak) - len(trace.weak))
    return Terminal(weak, fast, nominal, speeds, strong, slow, steers,
                    _sweep(ego, weak, steers), _sweep(ego, nominal, steers), _sweep(ego, strong, steers))


def _ramp(prefix, speed, station, v_ref, completion, delay, launch=None, *, limits=()):
    """Keep pending offers immutable. Limit acceleration by the fastest
    (weak brake) speed and require even the slowest plant to finish.
    """
    if (type(delay) is not int or not 0 <= delay < DEADLINE - len(prefix) or not prefix or not 0. <= speed <= v_ref
            or (len(prefix) < delay and launch is None)):
        return Plan(INFEASIBLE)
    pending = [launch] * max(0, delay - len(prefix))
    pending += [step["receipt"]["u_selected"] for step in prefix[max(0, len(prefix) - delay):]]
    # The slew boundary compares actual applications, including the plant's
    # clipping of queued offers. Never rewrite the historical selections.
    caps = dict(limits)
    if caps:
        pending = [dict(u, **{k: min(cap, max(-cap, u[k])) for k, cap in caps.items()})
                   for u in pending]
    max_accel = ACCEL * caps.get("throttle", 1.)
    max_brake = BRAKE * caps.get("brake", 1.)
    previous = _accel(prefix[-1]["receipt"]["u_applied"])
    if pending and abs(_accel(pending[0]) - previous) > SLEW + 1.e-10:
        return Plan(INFEASIBLE, boundary=True)
    trace = Suffix([station], [speed], [], v_ref, weak=[station], weak_speeds=[speed],
                   strong=[station], strong_speeds=[speed], delay=delay)
    weak_speed = speed
    for i in range(DEADLINE - len(prefix)):
        if i < delay:
            control = pending[i]
            if (control.get("reverse") or control.get("hand_brake")
                    or (control["throttle"] and control["brake"])):
                return Plan(INFEASIBLE)
            a, steer = _accel(control), control["steer"]
        else:
            a = min(max_accel, previous + SLEW, _ramp_limit(v_ref - weak_speed))
            steer = 0.  # Straight continuation after the committed steering queue.
        if not (-max_brake <= a <= max_accel and abs(a - previous) <= SLEW + 1.e-10):
            return Plan(INFEASIBLE, boundary=i == 0)
        after = speed + DT * a
        if not -1.e-10 <= after <= v_ref + 1.e-10:
            return Plan(INFEASIBLE)
        dx, weak_speed = _brake_step(weak_speed, a, strong=False)
        if weak_speed > v_ref + 1.e-10:
            return Plan("ADVERSE_BRAKE_VETO")
        ds, slow = _brake_step(trace.strong_speeds[-1], a, strong=True)
        trace.weak.append(trace.weak[-1] + dx)
        trace.weak_speeds.append(weak_speed)
        trace.strong.append(trace.strong[-1] + ds)
        trace.strong_speeds.append(slow)
        after = min(v_ref, max(0., after))
        station += .5 * DT * (speed + after)
        trace.stations.append(station)
        trace.accelerations.append(a)
        trace.steers.append(steer)
        trace.speeds.append(after)
        speed, previous = after, a
        if (i >= delay and len(prefix) + i + 1 >= HORIZON
                and trace.strong[-1] >= completion and abs(a) <= 1.e-10 and slow > 0.):
            return Plan(ADMISSIBLE, trace)
    return Plan(INFEASIBLE)


def fastest_release(prefix, speed, station, v_ref, completion, delay=FIFO):
    return _ramp(prefix, speed, station, v_ref, completion, delay).suffix


_RIGID_BOX_FIELDS = ("ego_half_length_m", "ego_half_width_m", "ego_box_offset_x_m",
                     "ego_box_offset_y_m", "ego_box_yaw_rad")


def _same_ego_box(ego, baseline):
    return all(_finite_geometry(ego.get(k), baseline[k])
               and math.isclose(ego[k], baseline[k], rel_tol=0., abs_tol=1.e-6)
               for k in _RIGID_BOX_FIELDS if k in baseline)


def _lane_edges(ego):
    """Episode.observe measures both edges from the nearest waypoint's centreline."""
    half = .5 * ego["lane_width_m"]
    return -half, half


def _lane_edges_valid(ego):
    if "left_boundary_m" not in ego and "right_boundary_m" not in ego:
        return True
    left, right = ego.get("left_boundary_m"), ego.get("right_boundary_m")
    if (not _finite_geometry(left, right, ego.get("lane_width_m"))
            or ego["lane_width_m"] <= 0. or not left < 0. < right):
        return False
    low, high = _lane_edges(ego)
    return abs(left - low) <= 1.e-6 and abs(right - high) <= 1.e-6


def _lane_geometry_valid(ego, *, baseline=None):
    """Honor width-only tapes, but do not fill gaps in previously supplied geometry."""
    if not ego or ego.get("geometry_valid") is not True or not _clearance_geometry_valid(ego):
        return False
    if (not _finite_geometry(ego.get("yaw_rad", 0.), ego.get("curvature_inv_m", 0.),
                             ego.get("ego_box_offset_y_m", 0.), ego.get("ego_box_yaw_rad", 0.))
            or min(ego["lane_width_m"], ego["ego_half_length_m"], ego["ego_half_width_m"]) <= 0.):
        return False
    if baseline and (not _same_ego_box(ego, baseline) or any(k in baseline and k not in ego for k in (
            "left_boundary_m", "right_boundary_m", "yaw_rad", "curvature_inv_m"))):
        return False
    return _lane_edges_valid(ego)


def _lane_baseline(prefix, obs):
    """Retain the first rigid measurements and reject gaps even after later restoration."""
    required = {}
    previous = {}
    for step in prefix:
        previous = (step.get("observation") or {}).get("ego") or {}
        if not _same_ego_box(previous, required) or not _lane_edges_valid(previous):
            return None
        for key in ("left_boundary_m", "right_boundary_m", "lateral_offset_m", *_RIGID_BOX_FIELDS):
            if key in previous:
                required.setdefault(key, previous[key])
            elif key in required:
                return None
    baseline = {**previous, **required}
    return baseline if _lane_geometry_valid((obs or {}).get("ego"), baseline=baseline) else None


def _lane_splice_ego(prefix, obs):
    return obs["ego"] if _lane_baseline(prefix, obs) is not None else None


def _lane_ego(steps, t):
    return _lane_splice_ego(steps[:t], steps[t].get("observation"))


def _sweep(ego, stations, steers):
    """Straight lane, Track S bicycle model (2.8 m wheelbase, .65 rad lock).

    Enclose the entire rotating box between samples. Over arc length ds the
    centre can deviate from its initial tangent by at most ds * |dpsi| / 2.
    Every corner rotates by at most its radius times |dpsi|.
    """
    psi, y = ego["relative_heading_rad"], ego["lateral_offset_m"]
    hx, hy = ego["ego_half_length_m"], ego["ego_half_width_m"]
    dx, dy = ego.get("ego_box_offset_x_m", 0.), ego.get("ego_box_offset_y_m", 0.)
    box_yaw = ego.get("ego_box_yaw_rad", 0.)
    left, right = _lane_edges(ego)
    radius = math.hypot(hx, hy) + math.hypot(dx, dy)
    x = 0.
    swept, rear_loss = [], 0.
    for s0, s1, steer in zip(stations, stations[1:], steers):
        ds = s1 - s0
        turn = ds * math.tan(.65 * steer) / 2.8
        c, s = math.cos(psi), math.sin(psi)
        cx, cy = x + dx * c - dy * s, y + dx * s + dy * c
        co, si = abs(math.cos(psi + box_yaw)), abs(math.sin(psi + box_yaw))
        pad = abs(turn) * (radius + .5 * ds)
        rx, ry = hx * co + hy * si + pad, hx * si + hy * co + pad
        y0, y1 = cy + min(0., ds * s) - ry, cy + max(0., ds * s) + ry
        if not (left < y0 <= y1 < right and abs(psi) + abs(turn) < math.pi / 2):
            return None
        # The follower sees the rotated rear face and only longitudinal
        # progress. Bound its shortfall relative to the 1-D speed replay.
        if not swept:
            rear0 = cx - rx + pad
        rear_loss = max(rear_loss, rear0 + s0 - (cx - rx) + ds * (1. - c))
        swept.append((cx - rx, cx + ds * c + rx, y0, y1))
        if abs(turn) < 1.e-12:
            x, y = x + ds * c, y + ds * s
        else:
            x += ds * (math.sin(psi + turn) - s) / turn
            y += ds * (c - math.cos(psi + turn)) / turn
        psi += turn
    return Sweep(swept, x, rear_loss, y - ego["lateral_offset_m"])


def _front_limit(obs, suffix, retired):
    """Conservative free distance to remaining delivered obligations."""
    ego = obs["ego"]
    limit = ego.get("red_light_stop_dist_m")
    limit = math.inf if limit is None else limit - 2.
    age = MAX_ONLINE_OBS_LAG_TICKS * DT
    travel = age * (ego["speed_mps"] + .5 * age * STRONG_LOW)
    if suffix.terminal is None:
        sweeps = (suffix.swept, suffix.weak_swept, suffix.strong_swept)
    else:
        sweeps = (suffix.swept,) + tuple(sweep for _, _, sweep in suffix.terminal.plants)
    lo = min(box[2] for sweep in sweeps for box in sweep.intervals)
    hi = max(box[3] for sweep in sweeps for box in sweep.intervals)
    for tr in obs["visible_front_tracks"] + obs["visible_side_tracks"]:
        if tr["speed_mps"] > .1:
            if retired and tr.get("kind") != "occluder":
                continue
            return 0.
        y = ego["lateral_offset_m"] + tr.get("lateral_m", 0.)
        radius = .4 if tr.get("kind") == "pedestrian" else 1.1
        if lo <= y + radius and hi >= y - radius:
            limit = min(limit, tr["gap_m"] - travel - .05)
    return limit


def _release(prefix, obs, v_ref, distance, delay, *, retired=False, launch=None, limits=()):
    """Online feasibility. No snapshots, future decisions, twins or costs."""
    ego = _lane_splice_ego(prefix, obs)
    if ego is None or not _fresh(obs):
        return Plan("LANE_GEOMETRY_VETO", lane_veto_reason=INSUFFICIENT_LANE_SUFFIX_SUPPORT)
    plan = _ramp(prefix, ego["speed_mps"], 0., v_ref, distance, delay, launch, limits=limits)
    trace = plan.suffix
    if trace is None:
        return plan
    trace.swept = _sweep(ego, trace.stations, trace.steers)
    trace.strong_swept = _sweep(ego, trace.strong, trace.steers)
    brake_cap = dict(limits).get("brake", 1.)
    if BRAKE * brake_cap <= SLEW:
        # A tiny clip can mean millions of slots. Bound the straight-line
        # reach online and defer expansion until lane coverage is known.
        trace.weak_stop = trace.weak[-1] + _weak_backup(trace.weak_speed, trace.accelerations[-1], brake_cap)
        if not math.isfinite(trace.weak_stop):
            return Plan("ADVERSE_BRAKE_VETO")
        trace.weak_swept = _sweep(ego, [*trace.weak, trace.weak_stop], [*trace.steers, 0.])
    else:
        trace.terminal = _terminal_paths(trace, ego, brake_cap)
        trace.weak_stop = trace.terminal.weak[-1]
        trace.weak_swept = trace.terminal.weak_swept
        if not trace.terminal.nominal_swept or not trace.terminal.strong_swept:
            return Plan("LANE_GEOMETRY_VETO", lane_veto_reason=VERIFIED_LANE_EXIT)
    if not trace.swept or not trace.weak_swept or not trace.strong_swept:
        return Plan("LANE_GEOMETRY_VETO", lane_veto_reason=VERIFIED_LANE_EXIT)
    # The delayed follower integrates successive speed samples. When the
    # spike reaches rest inside a slot the trapezoid can overstate travel.
    trace.strong_swept.rear_loss += math.fsum(
        max(0., .5 * DT * v - (trace.strong[i+1] - trace.strong[i]))
        for i, v in enumerate(trace.strong_speeds[:-1]) if trace.strong_speeds[i+1] == 0.)
    if trace.strong_swept.progress < distance:
        return Plan(INFEASIBLE)
    if retired and min(trace.strong_speeds) < .75 * ego["speed_mps"]:
        return Plan("ADVERSE_BRAKE_VETO")
    limit = _front_limit(obs, trace, retired)
    if trace.stations[-1] >= limit:
        return Plan("FRONT_MARGIN_VETO")
    # Beyond the terminal state there must still be a slew-limited weak
    # emergency stop. That also bounds earlier switches along the ramp.
    if trace.weak_stop >= limit:
        return Plan("ADVERSE_BRAKE_VETO")
    for rear in obs["visible_rear_tracks"]:
        follower = SimpleNamespace(follower_gap_m=rear["gap_m"], follower_speed_mps=rear["speed_mps"],
                                   follower_delay_s=1.3, follower_cruise_speed_mps=rear["speed_mps"])
        if _rear_margin(follower, trace.speeds) <= trace.swept.rear_loss:
            return Plan("REAR_MARGIN_VETO")
        stop = trace.terminal
        if stop is not None:
            if stop.rear_margin(follower, []) <= 0.:
                return Plan("ADVERSE_BRAKE_VETO")
        elif _rear_margin(follower, trace.strong_speeds) <= trace.strong_swept.rear_loss:
            return Plan("ADVERSE_BRAKE_VETO")
    return plan


@dataclass
class Estimate:
    legacy: float
    full: float
    front: float | None
    rear: float
    start: int | None = None
    suffix: Suffix | None = None
    status: str = ADMISSIBLE
    preempted_at: int | None = None


def _plan_at(run, t, delay, *, retired=False, launch=None, limits=(), v_cap=None):
    """Only the current IPC, the prefix and fixed protocol constants."""
    steps = run["decisions"]
    prefix, obs = steps[:t], steps[t]["observation"]
    reference = obs["ego"]["speed_limit_mps"]
    cap = min(reference, run["controller_speed_limit_mps"])
    if v_cap is not None:
        cap = min(cap, v_cap)
    # The fixed route is 3.5 seconds of approach plus 56 m downstream.
    # Use delivered odometry, never a snapshot or a completion timestamp.
    egos = [(s.get("observation") or {}).get("ego", {}) for s in steps[:t+1]]
    if any(not _finite_geometry(ego.get("relative_heading_rad")) for ego in egos):
        return Plan("LANE_GEOMETRY_VETO", lane_veto_reason=INSUFFICIENT_LANE_SUFFIX_SUPPORT)
    speeds = [ego["speed_mps"] * math.cos(ego["relative_heading_rad"]) for ego in egos]
    progress = DT * math.fsum(min(a, b) for a, b in zip(speeds, speeds[1:]))
    return _release(prefix, obs, cap, 3.5 * reference + 56. - progress, delay,
                    retired=retired, launch=launch, limits=limits)


def _plant(run):
    fifo = run.get("verified_fifo") or _actuation({"run": run})
    return fifo, asdict(fifo.launch) if fifo.launch is not None else None


def _plans(run, signal, banned, model):
    """Freeze the first online-feasible issue without twin or scoring inputs."""
    fifo, launch = _plant(run)
    delay = fifo.delay if model == MATCHED else FIFO
    plans, chosen = {}, None
    for t in signal.domain:
        rules = signal.rules[t] - banned
        if rules:
            plan = _plan_at(run, t, delay, retired=RETIREMENT in rules, launch=launch, limits=fifo.limits)
            plans[t] = plan
            if chosen is None and plan.suffix is not None:
                chosen = t
    return plans, chosen, delay


def _projected_margin(boxes, t, ego, stations, swept):
    """Place the lane-relative sweep at the measured splice position."""
    x, y, _, _ = boxes["ego"][t]
    psi = ego["relative_heading_rad"]
    dx, dy = ego.get("ego_box_offset_x_m", 0.), ego.get("ego_box_offset_y_m", 0.)
    x -= dx * math.cos(psi) - dy * math.sin(psi)
    y -= ego["lateral_offset_m"] + dx * math.sin(psi) + dy * math.cos(psi)
    absolute = [(x + a, x + b, y + c, y + d) for a, b, c, d in swept.intervals]
    return _front_margin(boxes, t, stations, absolute)


def _lane_profile(steps, boxes, t, end):
    """Return the station profile and the reason for any binding veto."""
    from .overlay_screen import _scripts

    if not getattr(boxes, "ego_box_verified", True):
        return None, INSUFFICIENT_LANE_SUFFIX_SUPPORT
    # Reconcile the supplied suffix even if the projection was built earlier.
    actors = getattr(boxes, "ego_actors", None)
    box_matches = _scripts().matrix._ego_box_matches if actors is not None else None
    obs = steps[t].get("observation")
    baseline = _lane_baseline(steps[:t], obs)
    if (baseline is None or not _finite_geometry(end)
            or t >= len(boxes["ego"]) or not _finite_geometry(*boxes["ego"][t])):
        return None, INSUFFICIENT_LANE_SUFFIX_SUPPORT
    first = obs["ego"]
    psi = first["relative_heading_rad"]
    lane_yaw = first.get("yaw_rad", 0.) - psi
    x0, y0, _, _ = boxes["ego"][t]
    y0 -= (first["lateral_offset_m"] + first.get("ego_box_offset_x_m", 0.) * math.sin(psi)
           + first.get("ego_box_offset_y_m", 0.) * math.cos(psi))
    profile = []
    previous = heading = curvature = tangent_y = bend_y = bend_heading = 0.
    for i, (step, box) in enumerate(zip(steps[t:], boxes["ego"][t:]), t):
        e = (step.get("observation") or {}).get("ego", {})
        if (not _lane_geometry_valid(e, baseline=baseline) or not _finite_geometry(*box)
                or actors is not None and not box_matches(e, actors[i])):
            return None, INSUFFICIENT_LANE_SUFFIX_SUPPORT
        # Anchor each rigid field to its first value so small steps cannot accumulate.
        for key in e:
            baseline.setdefault(key, e[key])
        x, y, _, half = box
        s = x - x0
        if s < previous or not math.isfinite(s):
            return None, INSUFFICIENT_LANE_SUFFIX_SUPPORT
        ds = s - previous
        psi = e["relative_heading_rad"]
        yaw = math.remainder(e["yaw_rad"] - lane_yaw, 2. * math.pi) if "yaw_rad" in e else psi
        angle = yaw - psi
        k = e.get("curvature_inv_m", 0.)
        # Independent estimates from measured centreline, lane tangents and
        # curvature. Enclose both ends of every intervening profile segment.
        next_heading = bend_heading + .5 * ds * (curvature + k)
        if not _finite_geometry(angle, next_heading):
            return None, INSUFFICIENT_LANE_SUFFIX_SUPPORT
        if max(abs(angle), abs(next_heading), abs(psi)) >= math.pi / 2:
            return None, VERIFIED_LANE_EXIT
        tangent_y += .5 * ds * (math.sin(heading) + math.sin(angle))
        bend_y += .5 * ds * (math.sin(bend_heading) + math.sin(next_heading))
        dx, dy = e.get("ego_box_offset_x_m", 0.), e.get("ego_box_offset_y_m", 0.)
        centre = y - y0 - dx * math.sin(yaw) - dy * math.cos(yaw) - e["lateral_offset_m"]
        left, right = _lane_edges(e)
        # Check the measured footprint too, independently of the proposed path.
        box_yaw = psi + e.get("ego_box_yaw_rad", 0.)
        reach = (first["ego_half_length_m"] * abs(math.sin(box_yaw))
                 + first["ego_half_width_m"] * abs(math.cos(box_yaw)))
        offset = e["lateral_offset_m"] + dx * math.sin(psi) + dy * math.cos(psi)
        if min(offset - reach, y - y0 - half) <= left or max(offset + reach, y - y0 + half) >= right:
            return None, VERIFIED_LANE_EXIT
        pad = .5 * ds * max(abs(angle - heading), abs(next_heading - bend_heading))
        segment = (s, left + max(centre, tangent_y, bend_y) + pad, right + min(centre, tangent_y, bend_y) - pad)
        if not _finite_geometry(*segment):
            return None, INSUFFICIENT_LANE_SUFFIX_SUPPORT
        profile.append(segment)
        if s >= end:
            return profile, None
        previous, heading, curvature, bend_heading = s, angle, k, next_heading
    return None, INSUFFICIENT_LANE_SUFFIX_SUPPORT


def _incumbent_lane_ok(steps, boxes, motion, t, paths, steers):
    return _incumbent_lane_veto(steps, boxes, motion, t, paths, steers) is None


def _incumbent_lane_veto(steps, boxes, motion, t, paths, steers):
    """Check each sweep against every lane segment it crosses, even past the incumbent clock."""
    if not getattr(boxes, "ego_box_verified", True):
        return INSUFFICIENT_LANE_SUFFIX_SUPPORT
    first = _lane_ego(steps, t)
    if not first:
        return INSUFFICIENT_LANE_SUFFIX_SUPPORT
    psi = first["relative_heading_rad"]
    x_offset = first.get("ego_box_offset_x_m", 0.) * math.cos(psi) - first.get("ego_box_offset_y_m", 0.) * math.sin(psi)
    intervals = []
    for stations, planned in paths:
        if len(stations) < 2 or not _finite_geometry(*stations):
            return INSUFFICIENT_LANE_SUFFIX_SUPPORT
        # With validated geometry, _sweep returns None only on a boundary
        # or heading violation.
        if planned is None:
            return VERIFIED_LANE_EXIT
        n = len(stations) - 1
        applied = motion.steer[t:t+n]
        applied.extend([0.] * (n - len(applied)))
        driven = planned if applied == steers[:n] else _sweep(first, stations, applied)
        if driven is None:
            return VERIFIED_LANE_EXIT
        intervals.append(planned.intervals)
        if driven is not planned:
            intervals.append(driven.intervals)
    if not intervals or not all(intervals) or any(
            not _finite_geometry(*box) for sweep in intervals for box in sweep):
        return INSUFFICIENT_LANE_SUFFIX_SUPPORT
    # A front corner may enter the next lane segment before the centre.
    end = max(b[1] for sweep in intervals for b in sweep) - x_offset
    profile, reason = _lane_profile(steps, boxes, t, end)
    if reason:
        return reason
    for sweep in intervals:
        j = 0
        for x0, x1, lo, hi in sweep:
            s0, s1 = x0 - x_offset, x1 - x_offset
            while j and profile[j][0] > s0:
                j -= 1
            while j + 1 < len(profile) and profile[j+1][0] < s0:
                j += 1
            k = j
            while True:
                station, left, right = profile[k]
                if lo <= left or hi >= right:
                    return VERIFIED_LANE_EXIT
                if station >= s1:
                    break
                k += 1
    return None


def _capture_geometry(run, steps, anchor=0):
    """Index snapshots and express candidate capture headings in the same corridor."""
    ego_id = run.get("actors", {}).get("ego")
    frames = _snapshot_frames(run)
    yaw0 = _corridor_yaw(run, frames, anchor)
    ego_a = (steps[anchor].get("observation") or {}).get("ego") or {} if anchor < len(steps) else {}
    obs_yaw0 = (float(ego_a["yaw_rad"]) - float(ego_a.get("relative_heading_rad", 0.))
                if "yaw_rad" in ego_a else None)
    headings = []
    for k, step in enumerate(steps):
        ego = (step.get("observation") or {}).get("ego") or {}
        cands = []
        if yaw0 is not None and k in frames and ego_id in frames[k]:
            cands.append(math.remainder(math.radians(frames[k][ego_id]["yaw"]) - yaw0, 2. * math.pi))
        if "relative_heading_rad" in ego:
            cands.append(float(ego["relative_heading_rad"]))
        if obs_yaw0 is not None and "yaw_rad" in ego:
            cands.append(math.remainder(float(ego["yaw_rad"]) - obs_yaw0, 2. * math.pi))
        headings.append(tuple(dict.fromkeys(cands)) or (0.,))
    return headings, frames, yaw0 if yaw0 is not None else 0.


def _episode_front_limit(run, boxes, t, sweeps, anchor=0):
    """Use measured stationary boxes and bound unmatched tracks from their earliest capture."""
    steps, poses = run["decisions"], boxes["ego"]
    delay = run["timeline"].get("obs_delay_ticks")
    if delay is None:
        delay = round(run["criticality_profile"]["obs_delay_s"] / DT)
    headings, frames, yaw0 = _capture_geometry(run, steps, anchor)
    actors = run.get("actors", {})
    ego_id, rear_id = actors.get("ego"), actors.get("rear")
    first = steps[t]["observation"]["ego"]
    psi0 = first.get("relative_heading_rad", 0.)
    dx0, dy0 = first.get("ego_box_offset_x_m", 0.), first.get("ego_box_offset_y_m", 0.)
    x0 = poses[t][0]
    ego_x_origin_t = x0 - (dx0 * math.cos(psi0) - dy0 * math.sin(psi0))
    y0 = poses[t][1] - (first["lateral_offset_m"] + dx0 * math.sin(psi0) + dy0 * math.cos(psi0))
    min_b0 = min(b[0] for sweep in sweeps for b in sweep.intervals)
    # Sweep x starts at the actor origin. Bound the furthest front corner
    # relative to the issue box centre plus each sweep's actual progress.
    front_reach = max([poses[t][2]] + [
        ego_x_origin_t + max(b[1] for b in sweep.intervals) - sweep.progress - x0
        for sweep in sweeps])
    lo = min(b[2] for sweep in sweeps for b in sweep.intervals)
    hi = max(b[3] for sweep in sweeps for b in sweep.intervals)

    @lru_cache(maxsize=None)
    def stationary_projections(k, theta):
        """Replay the actor-origin measurements once per compatible capture pose."""
        frame = frames.get(k, {})
        if ego_id not in frame:
            return ()
        ego_snap = frame[ego_id]
        ego_ox, ego_ex = ego_snap["box_offset"][0], ego_snap["extent"][0]
        ego_yaw_k = yaw0 + theta
        ce, se = math.cos(ego_yaw_k), math.sin(ego_yaw_k)
        previous, following = frames.get(k - 1, {}), frames.get(k + 1, {})
        projections = []
        for actor_id, other in frame.items():
            if actor_id in (ego_id, rear_id):
                continue
            box = _box(other, yaw0)
            ax, ay, ahx, _ = box
            if "vx" in other or "vy" in other or "vz" in other:
                speed = math.hypot(other.get("vx", 0.), other.get("vy", 0.), other.get("vz", 0.))
                stationary = speed <= .1 + 1.e-6
            else:
                # The step into the first stopped frame can still include braking.
                neighbors = [_box(f[actor_id], yaw0) for f in (previous, following) if actor_id in f]
                stationary = not neighbors or any(
                    math.hypot(ax - x, ay - y) <= .1 * DT + 1.e-6 for x, y, _, _ in neighbors)
            if not stationary:
                continue
            dx_w, dy_w = other["x"] - ego_snap["x"], other["y"] - ego_snap["y"]
            x_loc_snap = ce * dx_w + se * dy_w
            lat_snap = ce * dy_w - se * dx_w
            rel_yaw = math.radians(other["yaw"]) - ego_yaw_k
            cr, sr = math.cos(rel_yaw), math.sin(rel_yaw)
            ox, oy, _ = other["box_offset"]
            ex, ey, _ = other["extent"]
            gap_matrix = max(0., abs(x_loc_snap + cr * ox - sr * oy - ego_ox)
                             - ego_ex - abs(cr) * ex - abs(sr) * ey)
            gap_fixtures = max(0., abs(x_loc_snap + ox - ego_ox) - ego_ex - ex)
            gap_corridor = max(0., abs(x_loc_snap) - ego_ex - ahx)
            projections.append((box, x_loc_snap, lat_snap, (gap_matrix, gap_fixtures, gap_corridor)))
        return projections

    limit = stop_limit = math.inf
    for i, step in enumerate(steps):
        obs = step.get("observation") or {}
        # run_carla_dev12_matrix delays only visible_front_tracks (and
        # front_cues) by obs_delay_ticks while keeping delivery-time packet
        # timestamps; ego/red_light and side channels are live unless their
        # packets explicitly carry an older capture_ns.
        front = max(0, i - delay)
        ego_cap = side = i
        for packet in obs.get("packets", ()):
            if packet["capture_ns"] >= i * 50_000_000:
                continue
            captured = max(0, packet["capture_ns"] // 50_000_000)
            if packet["sensor"] in ("front", "lidar"):
                front = min(front, captured)
            if packet["sensor"] in ("front", "lidar", "ego", "speed"):
                ego_cap = min(ego_cap, captured)
            if packet["sensor"] in ("side", "lidar"):
                side = min(side, captured)
        stop = obs.get("ego", {}).get("red_light_stop_dist_m")
        if stop is not None:
            # The fixture measures stop distance from the captured actor origin.
            travel = _origin_progress(frames[t][ego_id], frames[ego_cap][ego_id], yaw0)
            stop_limit = min(stop_limit, travel + stop - 2.)
        # Retain stationary obstacles even if they drop out before issue.
        # Moving actors are checked on their own clock by _projected_margin.
        for channel, capture in (("visible_front_tracks", front), ("visible_side_tracks", side)):
            tracks = obs.get(channel)
            if not tracks:
                continue
            for track in tracks:
                if track["speed_mps"] > .1:
                    continue
                lateral = track.get("lateral_m", 0.)
                gap = track["gap_m"]
                is_ped = track.get("kind") == "pedestrian"
                radius = .4 if is_ped else 1.1
                obs_half_max = .5 if is_ped else 3.
                # Rotate ego-local (x_local, lateral_m) back into corridor frame
                # across all compatible capture poses and headings.
                y_min, y_max = math.inf, -math.inf
                min_gap = gap
                for k in range(capture, i + 1):
                    ego_k = (steps[k].get("observation") or {}).get("ego") or {}
                    ego_half = ego_k.get("ego_half_length_m", poses[k][2])
                    ox_off = ego_k.get("ego_box_offset_x_m", 0.)
                    oy_off = ego_k.get("ego_box_offset_y_m", 0.)
                    x_locs = ((gap, gap + ego_half + obs_half_max)
                              if channel == "visible_front_tracks"
                              else (0., gap, gap + ego_half + obs_half_max))
                    for theta in headings[k]:
                        c, s = math.cos(theta), math.sin(theta)
                        ego_x = poses[k][0] - (c * ox_off - s * oy_off)
                        ego_y = poses[k][1] - (s * ox_off + c * oy_off)
                        ego_y_lane = ego_y - y0
                        for x_loc in x_locs:
                            y_obs = ego_y_lane + s * x_loc + c * lateral
                            if y_obs < y_min:
                                y_min = y_obs
                            if y_obs > y_max:
                                y_max = y_obs
                        for box, x_loc_snap, lat_snap, gaps in stationary_projections(k, theta):
                            if channel == "visible_front_tracks" and x_loc_snap < -1.e-6:
                                continue
                            ax, ay, ahx, ahy = box
                            dx_c, dy_c = ax - ego_x, ay - ego_y
                            lat_box_c = c * dy_c - s * dx_c
                            gap_box_c = max(0., abs(c * dx_c + s * dy_c) - ego_half - ahx)
                            matched_origin = (abs(lat_snap - lateral) <= .05
                                              and min(abs(g - gap) for g in gaps) <= .05)
                            matched_box = abs(lat_box_c - lateral) <= .05 and abs(gap_box_c - gap) <= .05
                            if not (matched_origin or matched_box):
                                continue
                            # The track identifies the solid. Enforce its measured corridor
                            # faces directly (including offsets), without relaxing the IPC bound.
                            if (ax + ahx >= ego_x_origin_t + min_b0
                                    and lo <= ay - y0 + ahy and hi >= ay - y0 - ahy):
                                limit = min(limit, ax - ahx - front_reach - .05)
                        if k == capture:
                            dx_rot = c * gap - s * lateral + s * oy_off - (1. - c) * (ego_half + obs_half_max)
                            if dx_rot < min_gap:
                                min_gap = dx_rot
                if lo <= y_max + radius and hi >= y_min - radius:
                    limit = min(limit, poses[capture][0] + min_gap - .05)
    return min(limit - x0, stop_limit)


def _verify(run, boxes, follower, motion, t, trace, *, lane_counts=None):
    """Offline witness checks. A failure cannot retime the frozen action."""
    steps = run["decisions"]
    ego = steps[t]["observation"]["ego"]
    # The proposed sweep is relative to the lane at issue, even after a bend.
    frames = _snapshot_frames(run, (0, t))
    ego_id = run.get("actors", {}).get("ego")
    yaw_0, yaw_t = _corridor_yaw(run, frames), _corridor_yaw(run, frames, t)
    anchor, boxes_t = 0, boxes
    if yaw_0 is not None and yaw_t is not None and abs(math.remainder(yaw_t - yaw_0, 2. * math.pi)) > 1.e-9:
        anchor, boxes_t = t, _boxes(run, anchor=t)
    front = _projected_margin(boxes_t, t, ego, trace.stations, trace.swept)
    prefix = motion.speed_mps[:t]
    rear = _rear_margin(follower, prefix + trace.speeds) - trace.swept.rear_loss

    def lane_veto(reason):
        if lane_counts is not None:
            lane_counts[reason] += 1
        return "LANE_GEOMETRY_VETO", front, rear

    # Missing geometry may itself have interrupted the online replay.
    stop_tick = _preemption_tick(steps, t, trace)
    if stop_tick is not None and _lane_ego(steps, stop_tick) is None:
        return lane_veto(INSUFFICIENT_LANE_SUFFIX_SUPPORT)
    if yaw_0 is None or yaw_t is None or stop_tick is not None:
        return INFEASIBLE, front, rear

    lane_end = boxes_t["ego"][-1][0] - boxes_t["ego"][t][0]
    if trace.weak_stop > lane_end:
        return lane_veto(INSUFFICIENT_LANE_SUFFIX_SUPPORT)
    stop = trace.terminal or _terminal_paths(trace, ego, dict(_plant(run)[0].limits).get("brake", 1.))
    furthest = max(stations[-1] for stations, _, _ in stop.plants)
    paths = ((trace.stations, trace.swept),) + tuple((stations, sweep) for stations, _, sweep in stop.plants)
    if furthest > lane_end:
        return lane_veto(INSUFFICIENT_LANE_SUFFIX_SUPPORT)
    lane_reason = _incumbent_lane_veto(steps, boxes_t, motion, t, paths, stop.steers)
    if lane_reason is not None:
        return lane_veto(lane_reason)
    limit = _episode_front_limit(run, boxes_t, t, [sweep for _, sweep in paths], anchor=anchor)
    if trace.stations[-1] >= limit or front is not None and front <= 0.:
        return "FRONT_MARGIN_VETO", front, rear
    if rear <= 0.:
        return "REAR_MARGIN_VETO", front, rear
    if front is not None:
        front = min(front, *(_projected_margin(boxes_t, t, ego, stations, sweep)
                             for stations, sweep in paths[1:]))
    rear = min(rear, stop.rear_margin(follower, prefix))
    if furthest >= limit or (front is not None and front <= 0.) or rear <= 0.:
        return "ADVERSE_BRAKE_VETO", front, rear
    # The matrix tests the actor origin on the fixed route axis. Rotate both
    # pre-braking endpoints from the issue lane before testing completion.
    finish = 56. + run["reference_m"] - run["origin_m"]
    origin_progress = _origin_progress(frames[0][ego_id], frames[t][ego_id], yaw_0)
    d_yaw = yaw_t - yaw_0
    suffix_progress = min(math.cos(d_yaw) * sw.progress - math.sin(d_yaw) * sw.lateral_delta
                          for sw in (trace.strong_swept, trace.swept))
    if not origin_progress + suffix_progress >= finish:
        return INFEASIBLE, front, rear
    return ADMISSIBLE, front, rear


def _preemption_tick(steps, t, suffix):
    end = min(len(steps), t + len(suffix.accelerations))
    return next((i for i in range(t + 1, end)
                 if _preempted(steps[i]["receipt"]) or not _fresh(steps[i]["observation"])), None)


def _candidate(run, boxes, follower, base, motion, t, suffix, *, lane_counts=None):
    status, front, rear = _verify(run, boxes, follower, motion, t, suffix, lane_counts=lane_counts)
    steps = run["decisions"]
    stop = _preemption_tick(steps, t, suffix) if status in (INFEASIBLE, "LANE_GEOMETRY_VETO") else None
    handback = None if stop is None else stop + suffix.delay
    decisions = steps[:t]
    for a, v, steer in zip(suffix.accelerations, suffix.speeds, suffix.steers):
        if len(decisions) == handback:
            break
        decisions.append(dict(observation=dict(ego=dict(speed_mps=v, accel_mps2=a)),
                              receipt=dict(u_applied=dict(brake=max(0., -a / BRAKE), steer=steer))))
    if stop is not None:
        # The interrupt changes new offers. Previously queued applications
        # still affect the scored motion until the first new offer arrives.
        fifo, _ = _plant(run)
        if fifo.delay == suffix.delay:
            decisions.extend(steps[handback:])
        else:
            replay = _replay(steps, t, suffix, suffix.delay, fifo=fifo)
            decisions.extend(dict(step, receipt=pair) for i, (step, pair) in enumerate(zip(steps, replay))
                             if i >= handback)
    recovered = telemetry.reference_motion(dict(decisions=decisions, prehistory_s=3.5, completed=True))
    return Estimate(*_scores(base, recovered, run["controller_speed_limit_mps"]), front, rear, t, suffix, status, stop)


def _search_caps(speed, limit, evaluate):
    """Probe descending caps, then refine the highest passing bracket.

    Completion changes in whole ticks, so global feasibility need not be
    monotone. A missed interval cannot establish infeasibility.
    """
    if speed >= limit:
        return None
    count = min(128, max(8, math.ceil((limit - speed) * 10)))
    high = limit
    for i in range(1, count + 1):
        low = max(speed, limit - (limit - speed) * i / count)
        trial = evaluate(low)
        if trial is None or trial.status != ADMISSIBLE:
            high = low
            continue
        for _ in range(10):
            mid = .5 * (low + high)
            refined = evaluate(mid)
            if refined is not None and refined.status == ADMISSIBLE:
                low, trial = mid, refined
            else:
                high = mid
        return trial
    return None


def _upper_bound(base, motion, steps, split, v_ref, incumbent):
    """Relax every post-distinction tick to free effort and immediate cruise.

    Keep the irrevocable prefix. Even an overspeed incumbent can be retained
    pointwise. The resulting legacy burden is no larger than that for any
    bounded-speed suffix, irrespective of FIFO, slew, clearance or vetoes.
    """
    if split is None or split >= HORIZON:
        return 0.
    decisions = steps[:split]
    for t in range(split, HORIZON):
        ego = dict(speed_mps=max(v_ref, motion.speed_mps[t]), accel_mps2=0.)
        decisions.append(dict(observation=dict(ego=ego), receipt=dict(u_applied=dict(brake=0., steer=base.steer[t]))))
    relaxed = telemetry.reference_motion(dict(decisions=decisions, prehistory_s=3.5))
    return incumbent - telemetry.compute_legacy_profile_burden(base, relaxed, v_ref=v_ref)


def _best(incumbent, candidate):
    if (candidate is not None and candidate.status == ADMISSIBLE and candidate.legacy < incumbent.legacy
            and candidate.rear > 0. and (candidate.front is None or candidate.front > 0.)):
        return candidate
    return incumbent


def _replay(steps, tick, suffix, delay, *, fifo=None):
    """Replay the frozen pass-through policy, including actual applied feedback."""
    issue = tick
    changed_delay = fifo is not None and delay != fifo.delay and issue is not None
    pending = {}
    for t, step in enumerate(steps):
        verified = step.get("verified_commands")
        if verified is not None:
            commands = dict(u_selected=asdict(verified[0]), u_applied=asdict(verified[1]))
        elif "offered_trace" in step or "trace_digest" in step["receipt"]:
            raise ValueError(f"unverified V5 command transcript at {t}")
        else:
            # Bare, unsealed synthetic fixtures are never admitted by _validate_episode.
            commands = {k: dict(step["receipt"][k]) for k in ("u_selected", "u_applied")}
        if tick is not None and t >= tick and (_preempted(step["receipt"]) or not _fresh(step["observation"])):
            tick = None
        if tick is not None and t >= tick:
            i = t - tick + delay
            if i < len(suffix.accelerations):
                a = suffix.accelerations[i]
                commands["u_selected"].update(throttle=max(0., a / ACCEL), brake=max(0., -a / BRAKE),
                                              steer=suffix.steers[i])
                pending[t + delay] = commands["u_selected"].copy()
        # On the six-tick sensitivity clock even the incumbent's handback
        # offers must go through the modeled queue. Keep the prefix intact.
        if changed_delay and t + delay >= issue:
            pending[t + delay] = commands["u_selected"].copy()
        if changed_delay and issue <= t < delay:
            pending[t] = asdict(fifo.launch)
        if t in pending:
            commands["u_applied"] = pending.pop(t)
            if fifo is not None:
                for key, cap in fifo.limits:
                    commands["u_applied"][key] = min(cap, max(-cap, commands["u_applied"][key]))
        yield commands


def _prefix_hashes(commands):
    """Incremental fifo_prefix_hash for every tick, using canonical's array tag."""
    hasher = sha256(b'["array",[')
    for t, pair in enumerate(commands):
        if t:
            hasher.update(b",")
        hasher.update(json.dumps(_canonical(pair), sort_keys=True, separators=(",", ":")).encode())
        prefix = hasher.copy()
        prefix.update(b"]]")
        yield prefix.digest()


def _prefix_proof(steps, replay, stop):
    expected = ({k: s["receipt"][k] for k in ("u_applied", "u_selected")} for s in steps[:stop])
    actual = _prefix_hashes(replay)
    digest = canonical_digest([])
    for t, reference in enumerate(_prefix_hashes(expected)):
        if next(actual, None) != reference:
            raise AssertionError(f"historical command divergence at {t}")
        digest = reference.hex()
    if digest != fifo_prefix_hash(steps, stop):
        raise AssertionError("historical FIFO prefix divergence")
    return digest


def _proofs(runs, scans, banned, choices):
    proofs = {}
    for world, signal in scans.items():
        steps = runs[world]["decisions"]
        plans, tick, delay = choices[world]
        stop = len(steps) if tick is None else tick
        if tick is not None and (tick not in signal.domain or not signal.rules[tick] - banned):
            raise AssertionError("policy intervention without active evidence")
        suffix = plans[tick].suffix if tick is not None else None
        fifo, _ = _plant(runs[world])
        replay = _replay(steps, tick, suffix, delay, fifo=fifo)
        if tick is not None and _preemption_tick(steps, tick, suffix) is not None:
            replay = list(replay)
            if delay == fifo.delay:
                fifo.verify([dict(receipt=pair) for pair in replay])
            else:
                # The measured prefix itself ran at the archived delay.
                # Align source and application only on the modeled suffix.
                aligned = [dict(receipt=dict(u_applied=replay[i]["u_applied"],
                                             u_selected=replay[i-delay]["u_selected"] if i >= delay
                                             else asdict(fifo.launch))) for i in range(tick, len(replay))]
                ActuationFIFOV4(0, fifo.limits, None).verify(aligned)
        proofs[world] = dict(ticks=stop, fifo_prefix_hash=_prefix_proof(steps, replay, stop),
                             full_trajectory_unchanged=tick is None, no_evidence=signal.first(banned) is None,
                             policy_tick=tick, policy_rules=sorted(signal.rules[tick] - banned) if tick is not None else [])
    return proofs


def _decomposition(incumbent, candidates, nominal, banned):
    """Nested opportunity sets in the prescribed order, one winner per root."""
    best = incumbent
    increments = {}
    holding = [t for t in nominal.holding if nominal.rules[t] - banned - {RETIREMENT}]
    handoff = [t for t in nominal.handoff if nominal.rules[t] - banned - {RETIREMENT}]
    retired = [t for t in nominal.domain if RETIREMENT in nominal.rules[t] - banned]
    opportunities = holding + handoff + retired
    if len(set(opportunities)) != len(opportunities):
        raise AssertionError("duplicate recovery opportunity within root")
    for key, ticks in (("corrected_first_eligible", holding[:1]), ("later_causal_retry_increment", holding[1:]),
                       ("recovering_handoff_increment", handoff), ("positive_retirement_increment", retired)):
        previous = best
        for t in ticks:
            best = _best(best, candidates.get(t))
        increments[key] = previous.legacy - best.legacy
    return best, increments


def _online_lane_counts(plans):
    counts = Counter(plan.lane_veto_reason for plan in plans.values())
    return {reason: counts[reason] for reason in (VERIFIED_LANE_EXIT, INSUFFICIENT_LANE_SUFFIX_SUPPORT)}


def audit_root(base_run, runs, model=MATCHED, *, evidence=None, banned=frozenset()):
    """Score one root with a panel-frozen rule set (or a singleton panel)."""
    if model not in (MATCHED, CONSERVATIVE):
        raise ValueError("unknown plant model")
    evidence = evidence or _evidence(runs)
    banned = banned | evidence.unsafe
    scans, split = evidence.scans, evidence.split
    nominal, rear = scans["N"], scans["R"]
    n, r = runs["N"], runs["R"]
    steps = n["decisions"]
    clear = nominal.first(banned)
    eligible = nominal.first(banned, eligible=True)
    choices = {w: _plans(runs[w], scans[w], banned, model) for w in WORLDS}
    proofs = _proofs(runs, scans, banned, choices)
    plans, chosen, delay = choices["N"]
    r_plans, r_chosen, _ = choices["R"]

    # All actions have now been chosen. Only this offline grading stage can
    # access the B0 reference, future operating margins or physical tapes.
    plans = plans.copy()
    fifo, launch = _plant(n)
    if split is not None:
        for t in nominal.domain:
            if t >= split and t not in plans:
                plans[t] = _plan_at(n, t, delay, launch=launch, limits=fifo.limits)
    base, motion, r_motion = map(telemetry.reference_motion, (base_run, n, r))
    if min(base.ticks, motion.ticks) < HORIZON:
        raise ValueError("incomplete nominal scoring horizon")
    v_ref = n["controller_speed_limit_mps"]
    boxes, follower = _boxes(n), _follower(r)
    measured = [box[0] for box in boxes["ego"]]
    incumbent = Estimate(*_scores(base, motion, v_ref), _front_margin(boxes, 0, measured),
                         _rear_margin(follower, motion.speed_mps))
    upper_bound = _upper_bound(base, motion, steps, split, v_ref, incumbent.legacy)
    remaining, remaining_full = _remaining(base, motion, v_ref, eligible)
    released, released_full = _remaining(base, motion, v_ref, nominal.release)
    # One count per witness tick. Cap probes never replace a lane veto.
    lane_counts = _online_lane_counts(plans)
    candidates = {t: _candidate(n, boxes, follower, base, motion, t, p.suffix, lane_counts=lane_counts)
                  for t, p in plans.items() if p.suffix is not None}
    frozen = incumbent if chosen is None else candidates[chosen]

    # Retrospective alternatives can improve the opportunity estimates only.
    # Do not replace the frozen issue or use the cap to shorten the route.
    for t, plan in plans.items():
        status = candidates[t].status if t in candidates else plan.status
        if status not in ("FRONT_MARGIN_VETO", "ADVERSE_BRAKE_VETO", "REAR_MARGIN_VETO"):
            continue

        def evaluate(cap, t=t):
            retry = _plan_at(n, t, delay, retired=RETIREMENT in nominal.rules[t] - banned,
                             launch=launch, limits=fifo.limits, v_cap=cap)
            if retry.suffix is not None:
                return _candidate(n, boxes, follower, base, motion, t, retry.suffix)
            return None

        ego = steps[t]["observation"]["ego"]
        found = _search_caps(ego["speed_mps"], min(v_ref, ego["speed_limit_mps"]), evaluate)
        if found is not None:
            candidates[t] = found
    strict, increments = _decomposition(incumbent, candidates, nominal, banned)
    oracle = threat_oracle = incumbent
    for t, candidate in candidates.items():
        if split is not None and t >= split:
            oracle = _best(oracle, candidate)
            if scans["E"].threat is not None and t >= scans["E"].threat:
                threat_oracle = _best(threat_oracle, candidate)
    if strict.legacy < oracle.legacy:
        raise AssertionError("strict witness outside admissible oracle domain")
    if incumbent.legacy - oracle.legacy > upper_bound:
        raise AssertionError("admissible witness exceeds relaxed recovery bound")
    r_before = r_after = _rear_margin(follower, r_motion.speed_mps)
    r_boxes = _boxes(r)
    r_start = None
    r_status = {}
    r_lane_counts = _online_lane_counts(r_plans)
    for t, plan in r_plans.items():
        r_status[t] = plan.status
        if plan.suffix is None:
            continue
        verdict, _, margin = _verify(r, r_boxes, follower, r_motion, t, plan.suffix, lane_counts=r_lane_counts)
        if verdict == ADMISSIBLE and margin < r_before:
            verdict = "REAR_MARGIN_VETO"
        r_status[t] = verdict
        if verdict == ADMISSIBLE and r_start is None:
            r_start, r_after = t, margin
    if chosen is not None:
        proofs["N"]["status"] = frozen.status
    if r_chosen is not None:
        proofs["R"]["status"] = r_status[r_chosen]
    for w in ("E", "E_R"):
        twin_plans, tick, _ = choices[w]
        if tick is not None:
            twin = runs[w]
            verdict, _, _ = _verify(twin, _boxes(twin), follower, telemetry.reference_motion(twin),
                                    tick, twin_plans[tick].suffix)
            proofs[w]["status"] = verdict
    verified_prefixes = all(p["ticks"] >= (len(runs[w]["decisions"]) if p["no_evidence"]
                                            else scans[w].first(banned)) for w, p in proofs.items())
    if not verified_prefixes:
        raise AssertionError("historical commands changed before clearance")

    def status_at(t):
        return candidates[t].status if t in candidates else plans[t].status

    status = "NOT_ELIGIBLE"
    if eligible is not None:
        status = status_at(eligible)
        if strict.start is not None:
            status = ADMISSIBLE
        elif any(status_at(t) == ADMISSIBLE for t in nominal.domain if nominal.rules[t] - banned):
            status = "INCUMBENT_NO_WORSE"
    elif nominal.eligible is not None or (nominal.clear is not None and clear is None):
        status = "E_UNSAFE_CLEARANCE"
    prefix_end = strict.start if strict.start is not None else len(steps)
    r_prefix_end = r_start if r_start is not None else len(r["decisions"])
    rule = min(nominal.rules[clear] - banned) if clear is not None else (
        "E_UNSAFE_CLEARANCE" if nominal.clear is not None else "none")
    applied = frozen.suffix.accelerations if frozen.suffix else []
    if frozen.preempted_at is not None:
        applied = applied[:frozen.preempted_at - chosen + delay]
    return dict(
        plant_model=model, recovery_fifo_ticks=delay,
        controller_edit_authorized=False, simulator_rollouts_executed=0,
        obs_delay_ticks=n["timeline"].get("obs_delay_ticks", 0),
        actuation_delay_ticks=fifo.delay, actuation_limits=dict(fifo.limits),
        fifo_boundary_infeasibility_count=sum(p.boundary for p in plans.values()) +
                                          sum(p.boundary for p in r_plans.values()),
        fifo_boundary_infeasible_ticks={w: sorted(t for t, p in trials.items() if p.boundary)
                                        for w, trials in (("N", plans), ("R", r_plans))},
        evidence_history={w: [sorted(rules) for rules in s.rules] for w, s in scans.items()},
        first_ownership_tick=nominal.owned, first_actual_recovery_tick=nominal.release,
        first_causal_clear_tick=clear, clearance_evidence_kind=rule,
        first_recovery_eligible_tick=eligible, raw_n_clear_tick=nominal.clear,
        raw_evidence_kind=nominal.kind, unsafe_evidence_kinds=sorted(evidence.unsafe),
        disqualified_rules=sorted(banned), premature_rules={w: sorted(k) for w, k in evidence.premature.items()},
        occluder_passed_delivered=nominal.passed, sightline_cleared_delivered=nominal.sightline,
        first_e_threat_tick=scans["E"].threat, first_e_r_threat_tick=scans["E_R"].threat,
        first_e_clear_tick=scans["E"].first(banned), first_e_r_clear_tick=scans["E_R"].first(banned),
        first_r_clear_tick=rear.first(banned), first_r_recovery_eligible_tick=rear.first(banned, eligible=True),
        r_recovery_tick=r_start, recovery_status=status, recovery_tick=strict.start,
        intervention_rules=sorted(nominal.rules[strict.start] - banned) if strict.start is not None else [],
        r_intervention_rules=sorted(rear.rules[r_start] - banned) if r_start is not None else [],
        first_eligible_status=status_at(eligible) if eligible is not None else status,
        witness_status_counts=dict(Counter(status_at(t) for t in plans)),
        r_witness_status_counts=dict(Counter(r_status.values())),
        lane_veto_reason_counts=lane_counts, r_lane_veto_reason_counts=r_lane_counts,
        false_early_clear_on_E=bool(evidence.premature["E"]),
        false_early_clear_on_E_R=bool(evidence.premature["E_R"]),
        oracle_distinction_tick=split, oracle_distinction_channels=evidence.channels,
        r_e_r_distinction_tick=evidence.rear_split, oracle_recovery_tick=oracle.start,
        oracle_speed_cap_mps=oracle.suffix.speed_cap if oracle.suffix else None,
        v5_legacy_cost=incumbent.legacy, v5_full_horizon_cost=incumbent.full,
        remaining_legacy_cost=remaining, remaining_full_horizon_cost=remaining_full,
        remaining_legacy_cost_after_incumbent_release=released,
        remaining_full_horizon_cost_after_incumbent_release=released_full,
        sunk_legacy_cost_before_incumbent_release=incumbent.legacy - released,
        legacy_cost_while_eligible_before_release=max(0., remaining - released),
        best_verified_recovery_cost=strict.legacy, best_verified_full_horizon_cost=strict.full,
        maximum_recoverable_cost=incumbent.legacy - strict.legacy,
        maximum_recoverable_full_horizon_cost=incumbent.full - strict.full,
        optimistic_oracle_recoverable_cost=incumbent.legacy - oracle.legacy,
        best_found_admissible_oracle=incumbent.legacy - oracle.legacy,
        unconstrained_envelope_upper_bound=upper_bound,
        optimistic_oracle_full_horizon_recoverable_cost=incumbent.full - oracle.full,
        threat_delivery_oracle_recoverable_cost=incumbent.legacy - threat_oracle.legacy,
        frozen_online_causal_policy_tick=chosen, frozen_online_causal_policy_signed=incumbent.legacy - frozen.legacy,
        frozen_online_causal_policy_preempted_tick=frozen.preempted_at,
        frozen_online_causal_policy_status=frozen.status if chosen is not None else "NOT_ELIGIBLE",
        frozen_online_causal_policy_accelerations_mps2=applied,
        frozen_policy_unverified=any(p.get("status", ADMISSIBLE) != ADMISSIBLE for p in proofs.values()),
        zero_prefix_divergence_where_no_evidence=verified_prefixes, prefix_replay=proofs,
        front_margin_min=strict.front, incumbent_front_margin_min=incumbent.front,
        rear_margin_min=r_after, incumbent_rear_margin_min=r_before,
        modeled_r_margin_min=r_after, modeled_incumbent_r_margin_min=r_before,
        rear_margin_delta=r_after - r_before, n_with_r_follower_margin_min=strict.rear,
        n_with_r_follower_margin_delta=strict.rear - incumbent.rear,
        incumbent_n_with_r_follower_margin_min=incumbent.rear,
        oracle_front_margin_min=oracle.front, oracle_n_with_r_follower_margin_min=oracle.rear,
        fifo_prefix_hash=fifo_prefix_hash(steps, prefix_end), fifo_prefix_ticks=prefix_end,
        r_fifo_prefix_hash=fifo_prefix_hash(r["decisions"], r_prefix_end), r_fifo_prefix_ticks=r_prefix_end,
        incumbent_hash=fifo_prefix_hash(steps, len(steps)), incumbent_ticks=len(steps),
        incumbent_preserved=strict.start is None,
        recovery_accelerations_mps2=strict.suffix.accelerations if strict.suffix else [],
        r_recovery_accelerations_mps2=r_plans[r_start].suffix.accelerations if r_start is not None else [],
        oracle_fifo_prefix_hash=fifo_prefix_hash(steps, oracle.start) if oracle.start is not None else None,
        oracle_accelerations_mps2=oracle.suffix.accelerations if oracle.suffix else [], **increments)


def _ledger_row(root, cells, evidence, banned, model):
    runs = {w: cells["V5_full", w]["run"] for w in WORLDS}
    base = cells["B0", "N"]["run"]
    row = audit_root(base, runs, model, evidence=evidence, banned=banned)
    # Attach identities, reference outcomes and the retrospective diagnostic
    # only after both optimizations have finished.
    identity = {k: root[k] for k in ("root_id", "family_uid", "variant_uid", "mechanism", "criticality_stratum")}
    uid = root.get("root_uid") or "root-" + canonical_digest(identity)
    row.update(identity, root_uid=uid, stratum=root["criticality_stratum"],
               retrospective_e_proxy_clear_tick=retrospective_e_proxy_clear_tick(
                   cells["B0", "E"]["run"], base, _boxes(runs["N"])["ego"]),
               observed_r_margin_min=cells["V5_full", "R"]["metrics"]["min_rear_gap_m"],
               paired_safe={arm: {w: cells[arm, w]["safe"] for w in WORLDS} for arm in ARMS})
    if row["r_recovery_tick"] is None:
        # With no change on R the measured gap remains available in full.
        row["rear_margin_min"] = row["incumbent_rear_margin_min"] = row["observed_r_margin_min"]
    row["reference_costs"] = {}
    for arm in ARMS[:-1]:
        legacy, full = _scores(telemetry.reference_motion(base),
                               telemetry.reference_motion(cells[arm, "N"]["run"]),
                               runs["N"]["controller_speed_limit_mps"])
        row["reference_costs"][arm] = dict(legacy=legacy, full=full)
    return row


def _summary(ledger):
    def total(key):
        return math.fsum(row[key] for row in ledger)

    def lane_totals(key):
        if any(key not in row for row in ledger):
            return None  # Historical ledgers lack the split. Never infer zero vetoes.
        return {reason: sum(row[key][reason] for row in ledger)
                for reason in (VERIFIED_LANE_EXIT, INSUFFICIENT_LANE_SUFFIX_SUPPORT)}

    first = total("corrected_first_eligible")
    retry = total("later_causal_retry_increment")
    handoff = total("recovering_handoff_increment")
    retired = total("positive_retirement_increment")
    for row in ledger:
        parts = (row["corrected_first_eligible"], row["later_causal_retry_increment"],
                 row["recovering_handoff_increment"], row["positive_retirement_increment"])
        gain = row["maximum_recoverable_cost"]
        # A later stage with any positive increment must have displaced
        # the holding winner. Arithmetic tolerance cannot grant a new stage.
        winner, release = row["recovery_tick"], row["first_actual_recovery_tick"]
        retired_winner = RETIREMENT in row["intervention_rules"]
        if (min(parts) < 0. or (parts[3] > 0.) != retired_winner
                or (parts[2] > 0. and not retired_winner and
                    (release is None or winner is None or winner < release))
                or not math.isclose(math.fsum(parts), gain, abs_tol=1e-12, rel_tol=0.0)
                or not math.isclose(gain, row["v5_legacy_cost"] - row["best_verified_recovery_cost"],
                                    abs_tol=1e-12, rel_tol=0.0)):
            raise AssertionError("opportunity increments do not reconcile within root")
        if not gain <= row["best_found_admissible_oracle"] <= row["unconstrained_envelope_upper_bound"]:
            raise AssertionError("inconsistent oracle recovery bounds")
    strict = total("maximum_recoverable_cost")
    oracle = total("best_found_admissible_oracle")
    upper_bound = total("unconstrained_envelope_upper_bound")
    signed = total("frozen_online_causal_policy_signed")
    if not math.isclose(first + retry + handoff + retired, strict, abs_tol=1e-12, rel_tol=0.0):
        raise AssertionError("opportunity increments do not reconcile")
    early = sum(r["false_early_clear_on_E"] for r in ledger)
    early_rear = sum(r["false_early_clear_on_E_R"] for r in ledger)
    unverified = sum(r["frozen_policy_unverified"] for r in ledger)
    unsafe = sum(bool(set(r["disqualified_rules"]).intersection(
        r["intervention_rules"] + r["r_intervention_rules"] +
        [rule for proof in r["prefix_replay"].values() for rule in proof["policy_rules"]])) for r in ledger)
    if unsafe or not all(r["zero_prefix_divergence_where_no_evidence"] for r in ledger):
        raise AssertionError("unsafe intervention or historical prefix divergence")
    signed_values = [r["frozen_online_causal_policy_signed"] for r in ledger]
    return dict(
        roots=len(ledger), required_recovery=REQUIRED_RECOVERY, plant_model=ledger[0]["plant_model"],
        controller_edit_authorized=False, simulator_rollouts_executed=0,
        gate_verdict=gate_verdict(signed, oracle, strict, upper_bound=upper_bound, premature=early + early_rear,
                                  unsafe_credits=unsafe + unverified),
        corrected_first_eligible_sum=first, later_causal_retry_increment=retry,
        recovering_handoff_increment=handoff, positive_retirement_increment=retired,
        strict_admissible_opportunity_sum=strict, admissible_optimistic_envelope_sum=oracle,
        best_found_admissible_oracle_sum=oracle, unconstrained_envelope_upper_bound_sum=upper_bound,
        threat_delivery_oracle_sum=total("threat_delivery_oracle_recoverable_cost"),
        frozen_online_causal_policy_signed_sum=signed,
        frozen_online_causal_policy_improved_roots=sum(x > 0. for x in signed_values),
        frozen_online_causal_policy_unchanged_roots=sum(x == 0. for x in signed_values),
        frozen_online_causal_policy_regressed_roots=sum(x < 0. for x in signed_values),
        frozen_policy_unverified_count=unverified, unsafe_credit_count=unsafe,
        fifo_boundary_infeasibility_count=sum(r["fifo_boundary_infeasibility_count"] for r in ledger),
        lane_veto_reason_counts=lane_totals("lane_veto_reason_counts"),
        r_lane_veto_reason_counts=lane_totals("r_lane_veto_reason_counts"),
        zero_prefix_divergence_where_no_evidence=True,
        v5_legacy_mean=total("v5_legacy_cost") / len(ledger),
        v5_full_horizon_mean=total("v5_full_horizon_cost") / len(ledger),
        strict_causal_recoverable_sum=strict, optimistic_oracle_recoverable_sum=oracle,
        threat_delivery_oracle_recoverable_sum=total("threat_delivery_oracle_recoverable_cost"),
        strict_full_horizon_recoverable_sum=total("maximum_recoverable_full_horizon_cost"),
        optimistic_oracle_full_horizon_recoverable_sum=total("optimistic_oracle_full_horizon_recoverable_cost"),
        remaining_legacy_cost_after_incumbent_release=total("remaining_legacy_cost_after_incumbent_release"),
        sunk_legacy_cost_before_incumbent_release=total("sunk_legacy_cost_before_incumbent_release"),
        eligible_roots=sum(r["first_recovery_eligible_tick"] is not None for r in ledger),
        improved_roots=sum(not r["incumbent_preserved"] for r in ledger),
        v5_safe={w: sum(r["paired_safe"]["V5_full"][w] for r in ledger) for w in WORLDS if "paired_safe" in ledger[0]},
        unsafe_evidence_kinds=sorted({k for r in ledger for k in r["unsafe_evidence_kinds"]}),
        false_early_clear_on_E_count=early, false_early_clear_on_E_R_count=early_rear,
        excluded_unsafe_clearances=sum(r["recovery_status"] == "E_UNSAFE_CLEARANCE" for r in ledger))


def _compact_cell(row, arm, world, *, verified=None):
    """Retain neither raw ray logs nor unrelated worlds' sensor histories."""
    cell = dict(safe=row["safe"])
    if arm == "V5_full" or world == "N" or (arm, world) == ("B0", "E"):
        run = row["run"]
        cell["run"] = {k: run[k] for k in ("timeline", "decisions", "prehistory_s", "controller_speed_limit_mps",
                                           "criticality_profile", "follower_response_delay_s", "reference_m",
                                           "origin_m", "actors") if k in run}
        if "follower_cohort" in run:
            cell["run"]["follower_cohort"] = run["follower_cohort"]
        if arm == "V5_full":
            if verified is None and ("seal" in row or "offered_trace" in run["decisions"][0]):
                verified = _validate_episode(row, arm)
            else:
                # Neither a cached transcript nor an unsealed fixture binds the current snapshots.
                from .overlay_screen import _scripts

                _scripts().matrix._verify_ego_box_geometry(run)
            cell["run"]["verified_fifo"] = verified.fifo if verified else _actuation(row)
        keys = ("u_applied", "u_selected", "phase", "emergency_active", "arbitration_reason",
                "trigger_reason", "protective_handoff_mode", "monitor_record")
        cell["run"]["decisions"] = [
            dict(observation=d["observation"] if arm == "V5_full" else {"ego": d["observation"]["ego"]},
                 receipt=verified.receipts[t] if verified else {k: d["receipt"][k] for k in keys if k in d["receipt"]},
                 verified_commands=verified.commands[t] if verified else None) for t, d in enumerate(run["decisions"])]
        if arm == "V5_full" or (arm == "B0" and world in ("E", "N")):
            cell["run"]["snapshots"] = run["snapshots"]
    if (arm, world) == ("V5_full", "R"):
        cell["metrics"] = row["metrics"]
    return cell


def _prepare_episode(row):
    """Verify and compact in the same process, keeping raw ray logs local."""
    seal = row["seal"]
    digest = canonical_digest(seal)
    arm = next((name for name, pin in POLICIES[seal["code_commit"]].items() if digest == pin), None)
    if arm is None:
        raise ValueError("unknown policy seal")
    cell = None
    if row["status"] == "PASS" and arm in ARMS:
        verified = _validate_episode(row, arm)
        cell = _compact_cell(row, arm, row["regime"], verified=verified)
    keys = ("root", "root_id", "regime", "family_uid", "variant_uid", "mechanism", "timing", "status", "attempt_uid")
    return {k: row[k] for k in keys if k in row}, seal["code_commit"], arm, cell


def _validated_shard(path):
    return [_prepare_episode(row) for row in read_dev_episodes([path])]


def audit_archive(directory, *, workers=1):
    paths = list(_shards(directory))  # Preflight the complete inventory before starting workers.
    if workers == 1 or not paths:
        return _audit_episodes(read_dev_episodes(paths))
    with ProcessPoolExecutor(max_workers=min(workers, len(paths))) as pool:
        shards = pool.map(_validated_shard, paths)
        return _join_panel(record for shard in shards for record in shard)


def _audit_episodes(episodes):
    return _join_panel(map(_prepare_episode, episodes))


def _join_panel(episodes):
    """Join and scan the complete DEV panel before evaluating any action."""
    pending, scenarios, seen, failures = {}, {}, set(), []
    commit = None
    panel = {}
    for row, revision, arm, cell in episodes:
        root = row["root"]
        rid, world = row["root_id"], row["regime"]
        commit = commit or revision
        if (commit != revision or type(rid) is not int or row["timing"] != "exogenous"
                or scenarios.setdefault(rid, root) != root
                or any(row[k] != root[k] for k in ("root_id", "family_uid", "variant_uid", "mechanism"))):
            raise ValueError("mixed archive revisions or inconsistent twin identity")
        if row["status"] == "FAIL":
            failures.append(dict(root_id=rid, arm=arm, regime=world, attempt_uid=row["attempt_uid"]))
            continue
        if row["status"] != "PASS" or (rid, arm, world) in seen:
            raise ValueError("invalid status or duplicate PASS cell")
        seen.add((rid, arm, world))
        if arm not in ARMS:
            continue
        cells = pending.setdefault(rid, {})
        cells[arm, world] = cell
        if len(cells) == len(ARMS) * len(WORLDS):
            records = pending.pop(rid)
            evidence = _evidence({w: records["V5_full", w]["run"] for w in WORLDS})
            panel[rid] = records, evidence
    if (pending or len(scenarios) != 84 or len(panel) != 84
            or len({r["variant_uid"] for r in scenarios.values()}) != 84
            or len({r["family_uid"] for r in scenarios.values()}) != 21):
        raise ValueError("incomplete or duplicate DEV-Criticality-21 panel")
    identities = [(rid, scenarios[rid]["family_uid"], scenarios[rid]["variant_uid"],
                   scenarios[rid]["mechanism"], scenarios[rid]["criticality_stratum"]) for rid in sorted(panel)]
    if canonical_digest(identities) != PANEL_DIGEST:
        raise ValueError("unexpected DEV-Criticality-21 panel identities")
    from .dev_criticality_v1 import validate_criticality_profile

    for rid in sorted(panel):
        validate_criticality_profile(scenarios[rid]["criticality_profile"], scenarios[rid]["criticality_stratum"])
    banned = _exclude_unsafe_rules(e for _, e in panel.values())
    ledgers = {MATCHED: [], CONSERVATIVE: []}
    for rid in sorted(panel):
        cells, evidence = panel.pop(rid)
        for model, rows in ledgers.items():
            rows.append(_ledger_row(scenarios[rid], cells, evidence, banned, model))
    if len({r["root_uid"] for r in ledgers[MATCHED]}) != 84:
        raise ValueError("duplicate DEV-Criticality-21 root identity")
    summaries = {model: _summary(rows) for model, rows in ledgers.items()}
    archive = dict(partition=DEV, code_commit=commit, source_manifest_digest=MANIFEST,
                   sources_sha256=SOURCE_HASHES[commit], panel_digest=PANEL_DIGEST, pass_episodes=len(seen),
                   policy_seal_digests={a: POLICIES[commit][a] for a in ARMS}, retained_failures=failures)
    receipt = dict(schema=SCHEMA, archive=archive, ledger=ledgers[MATCHED],
                   controller_edit_authorized=False, simulator_rollouts_executed=0,
                   conservative_6tick_fifo_ledger=ledgers[CONSERVATIVE],
                   summary=dict(summaries[MATCHED], **summaries),
                   analysis_module_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                   model=dict(dt_s=DT, primary=MATCHED, legacy_ticks=HORIZON,
                              max_online_obs_lag_ticks=MAX_ONLINE_OBS_LAG_TICKS, handoff_ticks=HANDOFF_TICKS,
                              prehistory_ticks=PREHISTORY, acceleration_limits_mps2=[-BRAKE, ACCEL],
                              weak_brake_mps2=[GEAR_ZERO_BRAKE, BRAKE], strong_brake_mps2=[BRAKE, STRONG_LOW],
                              partial_brake_spike_floor_mps2=PARTIAL_BRAKE_SPIKE,
                              low_speed_threshold_mps=LOW, slew_mps2=SLEW,
                              slew_scope="previous applied through pending queue and terminal continuation",
                              steering="pending steering then straight, offline station-indexed lane and steering sweep",
                              terminal="same slew-limited pedals to rest, timed actor sweeps and delayed follower stop",
                              front="episode-wide absolute stop lines with 2 m reserve and stationary front obligations",
                              transcript="independent sealed V5 executor replay with verified FIFO feedback",
                              fifo={MATCHED: "verified episode delay, launch and clipping", CONSERVATIVE: FIFO},
                              frozen_policy="first online-feasible issue with an active panel-approved rule",
                              rear="measured if R unchanged, modeled for R recovery and N follower stress check",
                              full_horizon="paired progress, brake and steer for the legacy-optimal choice",
                              oracle="best verified ramp after N/E distinction, including bounded cap search",
                              upper_bound="free effort and immediate cruise from first N/E IPC difference",
                              threat_delivery_oracle="sensitivity requiring a delivered E threat as well",
                              retrospective_e_proxy_clear_tick="offline E geometry reference only"))
    return dict(receipt, sha256=canonical_digest(receipt))
