"""Run firewalled DEV episodes on a dedicated, idle CARLA 0.9.15 server.

Use separate ports and JSONL files for each --roots shard. The Python 3.8
evaluator sends only hc-ipc/1 observations to an isolated Python 3.11 worker.
Merge the shards with --aggregate-only --in-jsonl shard1.jsonl shard2.jsonl.
Pass --manifest-v2 and --partition when merging to detect wholly absent roots.
The declared --regimes and --timing-twins must cover the intended panel.
To prepare a cache without a server, supply --xodr-root and --roots-cache
without --out-jsonl. Each shard rechecks cached corridors against its XMLs.
Use --manifest-v2 instead of --roots-cache for a crossed panel. Its --roots
are scenario indices within --partition. The default selects all scenarios
in discover. Use --manifest-criticality-v1 with --partition dev_criticality
for the separate E/N/R/E_R benchmark. Use a separate --telemetry-dir per shard.
Use --partition certification with --manifest-cert-cohort and
--require-cert-manifest-sha256 to pin the canonical or file digest.
Certification uses --cert-allocation joint_95 unless explicitly changed.
Use --preflight-only with collection options to verify a design without CARLA.
Sealed preflight and collection require --dual-dev-evidence-json with the
successful W17 replay pinned in the registration.
For --incremental-overlay, supply --registration-json and the exact tree and
support artifacts. Certification also requires both independent manifest pins,
the sampling frame, both excluded DEV digests and --excluded-family-uids-json.
Supply --dev-criticality-manifest for physical exclusion. Its sealed exclusion
geometry covers Discover too. An optional --discover-manifest is checked against
the same v2 pin.
Pin the canonical digest of that JSON array as excluded_family_uids in
before_selection.stage_specific_manifest_digests. For a post-QC assignment
also supply its original unopened design via --source-cert-cohort.
After Selection, supply --selection-lock-json and --expected-selection-lock-digest
for registered collection and aggregation. Certification preflight, collection
and incremental release require --incremental-overlay and --confirmation-report-json.
For --protocol-version v3, use --manifest-v3 for selection_v3. Confirmation
takes the unopened partition of the original --manifest-v2 (also accepted via
--manifest-v3). Selection scoring uses evaluate_overlay_selection_v3().
Both Confirmation and certification require --replication-report-json.
Supply --signing-key-file for each v3 aggregate. The isolated worker reads
the seed locally, and receives only its path on the command line.
For v4/2 through v4/4, use --manifest-v4 for selection_v4, --manifest-criticality-v1 for
replication_sealed, --manifest-v2 for unopened_confirmation and
--manifest-cert-cohort for certification. Supply the pinned Selection lock
after Selection, the signed replication report from Confirmation onward and
the signed Confirmation report at certification. Each aggregate requires
all registered stage arms, every attempt and --signing-key-file.
The registration must embed the passing Stage 1B geometry receipt. Use
overlay_v4.canonical_geometry_receipt_v4 on the offline map CLI receipt
before building the registration. Preflight checks the independently committed
geometry_evidence_bundle at every stage. Only the complete certification matrix
and its producer attempt manifests can yield a prospective v4 approval.
Use --retain-dev-retries when collecting the DEV inputs for v4/3 qualification.
For prospective v4/4 DEV acquisition, also pass --protocol-version overlay-protocol-v4/4.
Keep <shard>.checkpoints.jsonl, <shard>.cumulative_journal.jsonl and any B0
<shard>.calibration.jsonl alongside each v4/4 attempt manifest. On exit 78,
replace the CARLA server, refresh HC_SERVER_INSTANCE_UID and use --resume.
This checks the frozen roles and records the protocol pins before registration.
DEV-Stress uses the 72 local assignments of dev_stress_factorial_v1_manifest.json.
Use --manifest-criticality-v1 with --partition dev_criticality or its dev_stress
alias. Both retain the stored dev_criticality partition on each stress row.
Qualification seals the same runnable roots as the matrix and reports common-primary
compatibility on each DEV panel before Stage 1B.
Keep each <shard>.attempt_manifest.jsonl alongside its shard. Both resume and
aggregation verify this producer ledger and any telemetry it references.

Use a .jsonl.gz suffix for compressed shards. --arm-batch-json accepts an
arm-batch/1 document with label, arm and out_jsonl per entry. For CPU runs,
run --export-corridor-triggers-cache PATH on GPU --in-jsonl shards, then use
--no-rendering-rollout --corridor-triggers-cache PATH --require-cached-triggers.

--continuation-request-json and --continuation-out-jsonl replay a developmental
anchor under the same --tree-json and worker settings. Supply one object or
{"requests":[...]} with root_id (manifest scenario ID), regime, timing,
anchor_tick and anchor_trace_decisions (raw decisions including the anchor).
DEV-Criticality requests must also carry the matching partition and scope.
Optional policies default to the entire selected library. Each output row
includes the verified record, raw branch trace and post-drain measurements.
"""
import argparse
import copy
from collections import Counter, deque
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, fields, replace
from datetime import datetime, timezone
from functools import lru_cache
import gzip
import hashlib
from itertools import product, zip_longest
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
from tempfile import NamedTemporaryFile
from threading import Condition, RLock, Thread, current_thread
import time
from types import SimpleNamespace
from uuid import uuid4
import zlib


HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(HERE))
import run_carla_8fixtures as fixtures
from hegel_contingency import continuation_bank as bank
from hegel_contingency import dev_criticality_v1 as criticality
from hegel_contingency import dev_manifest_v2 as dev2
from hegel_contingency import tree_schema
from hegel_contingency import tree_telemetry as telemetry
from hegel_contingency.canonical import canonical_digest
from hegel_contingency.contact_adjudication import (
    ContactProfile, PhysicalPrefixV44, is_impulse_vector_v44, physical_callbacks_v44,
    compare_contact_profiles, contact_censoring_metadata, extract_contact_profile, validate_trajectory_frames,
)
from hegel_contingency.firewall import (
    OfficialFirewall, assert_no_forbidden_eval_path, assert_official_xml_path, normalize_town,
)
from hegel_contingency.ipc_protocol import (
    SCHEMA_VERSION, WorkerProcessClient, _EGO_OPTIONAL, decode_msg, encode_msg, make_packet_digest,
    validate_step, worker_environment,
)


# The evaluator cannot import the Python 3.10 trigger implementation.
WAIT_MODES = ("full_wait", "masked_wait", "policy_wait")
ANCHOR_VERSIONS = ("legacy", "entry_v0", "causal_opportunity_v1", "causal_stopping_v1")
_R8_OPT_INS = fixtures._R8_OPT_INS
_V52_OPT_INS = fixtures._V52_OPT_INS
_TREE_AUTHORITY_FIELDS = fixtures._TREE_AUTHORITY_FIELDS
_tree_decision_digest = fixtures._tree_decision_digest
_unsupported_request = fixtures._unsupported_request


def _v52_opt_ins(arm, settings):
    """Validate direct seals and recorded resets as strictly as CLI and batch inputs."""
    enabled = {}
    for key in _V52_OPT_INS:
        value = settings.get(key, False)
        if type(value) is not bool:
            raise ValueError(key + " must be a boolean")
        if value:
            if arm != "HEGEL_TREE":
                raise ValueError(key + " requires HEGEL_TREE")
            enabled[key] = True
    return enabled


def _verify_tree_reset_artifacts(pins, receipt):
    artifacts = {k: receipt.get(k) for k in pins["tree_artifacts"]}
    if (artifacts != pins["tree_artifacts"] or receipt.get("authority_mode") != pins["authority_mode"]
            or receipt.get("leaf_support_sha256", artifacts["support_digest"]) != artifacts["support_digest"]):
        raise ValueError("invalid frozen v4/3 tree or support digest")
    return artifacts


def _verify_v43_tree_settings(name, config, *, receipt_or_seal=None, sealed_settings=None):
    """Compare both reset inputs and the path-independent plan to the frozen role."""
    from hegel_contingency.tree_promotion import OVERLAY_PROTOCOL_V4_3_SPEC

    pins = OVERLAY_PROTOCOL_V4_3_SPEC["frozen_workers"]
    expected = pins["settings"].get(name)
    if expected is None:
        raise ValueError("unknown v4/3 worker role")
    tree = expected["arm"] == "HEGEL_TREE"
    settings = dict(config)
    if tree:
        if not settings.pop("tree_json_path", None) or not settings.pop("leaf_support_path", None):
            raise ValueError("v4/3 requires both tree and support artifacts")
        for key in ("tree_sha256", "tree_file_sha256", "leaf_support_sha256"):
            if key in settings:
                raise ValueError("unexpected v4/3 worker configuration digest")
            settings[key] = expected[key]
    # Canonical encoding distinguishes booleans, integers and floats, including signed zero.
    if (canonical_digest(settings) != canonical_digest(expected)
            or sealed_settings is not None and canonical_digest(sealed_settings) != canonical_digest(expected)):
        raise ValueError("worker configuration does not match the frozen v4/3 role " + name)
    if receipt_or_seal is None:
        return
    receipt = receipt_or_seal
    if receipt.get("settings_digest") != pins["settings_digest"][name]:
        raise ValueError("v4/3 worker settings_digest mismatch for " + name)
    if not tree:
        return
    artifacts = _verify_tree_reset_artifacts(pins, receipt)
    geometry = receipt.get("include_lane_geometry")
    if "include_lane_geometry" not in receipt and receipt.get("decisions"):
        # Older DEV runs recorded map geometry in every observation only.
        geometry = all(d["observation"]["ego"].get("geometry_source") == "map" for d in receipt["decisions"])
    if geometry is not True:
        raise ValueError("v4/3 tree requires include_lane_geometry")
    if any(any(d["receipt"].get(k) != receipt[k] for k in (*_TREE_AUTHORITY_FIELDS, "support_digest"))
           or d["receipt"].get("continuation_policy") is not None
           or _v52_opt_ins("HEGEL_TREE", d["receipt"]) for d in receipt.get("decisions", ())):
        raise ValueError("v4/3 tree feedback disagrees with worker reset")
    return artifacts


class _ExplicitOption(argparse.Action):
    """Preserve whether the launcher supplied an interpreter or follower override."""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        setattr(namespace, self.dest + "_explicit", True)


class _WaitModeAction(argparse.Action):
    """Distinguish a pinned full_wait policy from an omitted legacy option."""

    def __call__(self, parser, namespace, values, option_string=None):
        namespace.wait_mode = values
        namespace.wait_mode_explicit = True


def _same_worker_runtime(worker_python):
    return worker_python is None


def _isolated_backend_json(worker_python, environment):
    """Query the exact isolated worker runtime fresh so cwd/relative-path changes never reuse stale seals."""
    code = ("import json, sys; sys.path.insert(0, sys.argv[1]); "
            "from hegel_contingency._native_kernel import get_native_backend_seal; "
            "print(json.dumps(get_native_backend_seal()))")
    return subprocess.check_output([worker_python, "-I", "-B", "-c", code, str(SRC)],
                                   env=dict(environment), text=True)


def _worker_native_backend_seal(worker_python=None):
    if not _same_worker_runtime(worker_python):
        return decode_msg(_isolated_backend_json(str(worker_python), tuple(sorted(worker_environment().items()))))
    from hegel_contingency._native_kernel import get_native_backend_seal

    return get_native_backend_seal()


def policy_seal(arm, config, *, worker_python=None):
    """Record the actual decision stack at collection time, including local changes."""
    _v52_opt_ins(arm, config)
    settings = dict(config, arm=arm)
    prior = settings.pop("prior_model_path", None)
    if prior:
        assert_no_forbidden_eval_path(prior)
        settings["prior_sha256"] = hashlib.sha256(Path(prior).read_bytes()).hexdigest()
    support = settings.pop("leaf_support_path", None)
    if support:
        assert_no_forbidden_eval_path(support)
        settings["leaf_support_sha256"] = hashlib.sha256(Path(support).read_bytes()).hexdigest()
    tree = settings.pop("tree_json_path", None)
    if tree:
        assert_no_forbidden_eval_path(tree)
        # The worker hashes the parsed, integer-only tree, independent of
        # indentation. Keep the exact input byte digest alongside that identity.
        raw = Path(tree).read_bytes()
        settings["tree_sha256"] = make_packet_digest(decode_msg(raw))
        settings["tree_file_sha256"] = hashlib.sha256(raw).hexdigest()
    package = SRC / "hegel_contingency"
    sources = {}
    for path in sorted(package.rglob("*")):
        if path.suffix in (".py", ".json", ".c", ".h", ".cpp", ".hpp", ".pyx") and path.is_file():
            assert_no_forbidden_eval_path(path)
            sources[path.relative_to(package).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    for path in (Path(__file__), Path(fixtures.__file__)):
        key = "scripts/" + path.name if path.name in sources else path.name
        sources[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE,
                                         stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        stamp = HERE / ".code_commit"
        commit = (os.environ.get("HEGEL_CODE_COMMIT") or
                  (stamp.read_text(encoding="utf-8").strip() if stamp.exists() else ""))
        if len(commit) != 40 or any(c not in "0123456789abcdef" for c in commit.lower()):
            raise RuntimeError("missing git checkout or valid 40-hex HEGEL_CODE_COMMIT/.code_commit")
    return dict(code_commit=commit, settings=settings, sources=sources,
                native_backend=_worker_native_backend_seal(worker_python))


def _verify_prior_digest(args, seals):
    """Pin every model-using arm before connecting to CARLA."""
    required = getattr(args, "require_prior_digest", None)
    if required is None:
        return
    if not args.prior_model_json:
        raise ValueError("--require-prior-digest requires --prior-model-json")
    if not isinstance(required, str) or not re.fullmatch("[0-9a-f]{64}", required):
        raise ValueError("--require-prior-digest must be a SHA-256 hex digest")
    priors = [seal["settings"].get("prior_sha256") for arm, seal in seals.items() if arm in PRIOR_ARMS]
    if not priors or any(digest != required for digest in priors):
        raise ValueError("prior digest mismatch with --require-prior-digest")


def _legacy_retry_metadata(row):
    """Keep compact continuation and manifest-free DEV12 receipts readable.

    Those two schemas compare the original retry fields exactly. Keep the
    forensic extensions next to that list, joined by the attempt number.
    Partitioned matrix rows and the serialized shards retain inline fields.
    """
    if not isinstance(row, dict):
        return row
    if "branch_trace" in row:
        source = row
    elif isinstance(row.get("root"), dict) and "partition" not in row["root"]:
        source = row.get("run")
    else:
        return row
    if isinstance(source, dict):
        for attempt in source.get("discarded_retry_attempts", ()):
            if "attempt_uid" in attempt and "timestamp_utc" in attempt and "attempt" in attempt:
                fields = {k: attempt.pop(k) for k in ("attempt_uid", "timestamp_utc", "scene_contacts")
                          if k in attempt}
                source.setdefault("discarded_retry_metadata", []).append(dict(attempt=attempt["attempt"], **fields))
    return row


def iter_jsonl(path, *, check_line=None):
    assert_no_forbidden_eval_path(path)
    path = Path(path)
    try:
        with (gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz"
              else path.open(encoding="utf-8")) as stream:
            for number, line in enumerate(stream, 1):
                if line.strip():
                    if check_line is not None:
                        check_line(line)
                    try:
                        yield _legacy_retry_metadata(decode_msg(line))
                    except ValueError as exc:
                        raise ValueError("%s:%d: %s" % (path, number, exc)) from exc
    except (EOFError, OSError, gzip.BadGzipFile, zlib.error) as exc:
        raise ValueError(f"truncated or corrupt shard {path}: {exc}") from exc


def _append_jsonl_row(stream, row, is_gz):
    data = encode_msg(row).encode("utf-8")
    # Finish each member before flushing so completed rows survive interruption.
    stream.write(gzip.compress(data, compresslevel=6) if is_gz else data)
    stream.flush()


_control_diverged = telemetry.control_diverged


def _frozen_replay_v44(arm, settings_digest):
    """Recreate the registered reset without trusting paths from a recorded run."""
    from hegel_contingency.tree_promotion import OVERLAY_PROTOCOL_V4_4_SPEC

    pins = OVERLAY_PROTOCOL_V4_4_SPEC["frozen_workers"]
    role = next((k for k, v in pins["settings_digest"].items() if v == settings_digest), None)
    if role is None:
        return None
    config = dict(pins["settings"][role])
    if arm != config["arm"]:
        raise ValueError("worker arm disagrees with frozen settings_digest")
    if arm == "HEGEL_TREE":
        folder = SRC.parent / "docs/hegel_contingency/frozen_v4_3_artifacts"
        for key in ("tree_sha256", "tree_file_sha256", "leaf_support_sha256"):
            del config[key]
        config.update(tree_json_path=str(folder / "empty_v3_T1_tree.json"),
                      leaf_support_path=str(folder / "empty_v3_T1_support.json"))
    server = fixtures._local_replay_server_v44(arm)
    ack = server.handle(dict(cmd="reset", mode="contingency", episode_id="verification", config=config))
    _verify_v43_tree_settings(role, config, receipt_or_seal=dict(ack, include_lane_geometry=True))
    return server


def _trace(decisions, arm, prior_sha256=None, tree_sha256=None, *, settings_digest=None, wait_mode=None,
           causal_config=None, fifo=None, legacy_feedback_only=False, protocol_version=None):
    """Rebuild packet-bound observations and four-command receipts after feedback."""
    from hegel_contingency.contracts import Command, Observation, Packet
    from hegel_contingency.ipc_protocol import validate_step
    from hegel_contingency.receipts import ActuationFIFOV4, CommandReceipt, TickReceipt, canonical_digest
    from hegel_contingency.tree_promotion import (
        OVERLAY_PROTOCOL_V4_2_VERSION, OVERLAY_PROTOCOL_V4_3_VERSION, OVERLAY_PROTOCOL_V4_4_SPEC,
    )

    if not decisions:
        raise ValueError("empty episode")
    if protocol_version is not None and (not isinstance(protocol_version, str)
                                         or protocol_version not in _PROTOCOL_FAMILIES):
        raise ValueError("unknown worker trace protocol_version")
    trace, seen, last_ns = [], set(), -1
    # Three roles share HEGEL_TREE. Resolve the reset by digest to recover
    # both the PID brake calibration and the front-window rules for each.
    pins = OVERLAY_PROTOCOL_V4_4_SPEC["frozen_workers"]
    digest = settings_digest or decisions[0]["receipt"].get("settings_digest")
    history_config = next((config for role, config in pins["settings"].items()
                           if config["arm"] == arm and pins["settings_digest"][role] == digest), causal_config)
    # /2 and /3 authenticate the recorded offer and its feedback. They did
    # not require a frozen base proposal. In particular /3 shares /4 resets.
    historical = protocol_version in (OVERLAY_PROTOCOL_V4_2_VERSION, OVERLAY_PROTOCOL_V4_3_VERSION)
    replay = None if historical else _frozen_replay_v44(arm, digest)
    if protocol_version == _V44 and replay is None:
        raise ValueError("unregistered v4/4 worker settings_digest")
    if causal_config is not None:
        if replay is None:
            replay = fixtures._local_replay_server_v44(arm)
            ack = replay.handle(dict(cmd="reset", mode="contingency", episode_id="causal_stopping_v1",
                                     config=causal_config))
            if digest is not None and digest != ack["settings_digest"]:
                raise ValueError("worker settings_digest disagrees with causal reset")
        elif canonical_digest(causal_config) != canonical_digest(history_config):
            role = next(k for k, v in pins["settings_digest"].items() if v == digest)
            _verify_v43_tree_settings(role, causal_config)
    history = fixtures._WorkerHistoryV44(arm, settings_digest, history_config, historical=historical,
                                        require_prefix=protocol_version == _V44,
                                        replay=replay.handle if replay is not None else None)
    authority = None
    for tick in decisions:
        step, final = tick["observation"], tick["receipt"]
        if protocol_version == _V44 and final.get("ok") is not True:
            raise ValueError("missing or unsuccessful worker reply")
        if final.get("arm") != arm:
            raise ValueError("feedback arm disagrees with run")
        validate_step(step, last_ns=last_ns, seen=seen)
        if final.get("observation_digest") != canonical_digest(step):
            raise ValueError("logged observation disagrees with worker receipt")
        if "prior_sha256" not in final or final["prior_sha256"] != prior_sha256:
            raise ValueError("feedback prior disagrees with worker reset")
        if arm != "B0":
            if settings_digest is None:
                settings_digest = final.get("settings_digest")
            if (not isinstance(settings_digest, str) or not re.fullmatch("[0-9a-f]{64}", settings_digest)
                    or final.get("settings_digest") != settings_digest):
                raise ValueError(arm + " receipt settings_digest missing or inconsistent with worker reset")
        if arm == "HEGEL_TREE":
            mode = final.get("wait_mode", "full_wait")
            if wait_mode is None:
                wait_mode = mode
            if mode not in WAIT_MODES or mode != wait_mode:
                raise ValueError("tree receipt wait_mode disagrees with worker reset")
            if tree_sha256 is not None and final.get("tree_sha256") != tree_sha256:
                raise ValueError("feedback tree disagrees with worker reset")
            if final.get("decision_state_digest") != _tree_decision_digest(final):
                raise ValueError("tree routing fields disagree with decision_state_digest")
            current = tuple(final[key] for key in _TREE_AUTHORITY_FIELDS) + tuple(_v52_opt_ins(arm, final))
            if authority is not None and current != authority:
                raise ValueError("tree authority changed within trace")
            authority = current
        if (not tick.get("offered_trace") or not final.get("decision_state_digest")
                or not final.get("front_history_digest")):
            raise ValueError("missing offer or causal digest")
        last_ns = step["decision_ns"]
        packets = tuple(Packet(**p) for p in step["packets"])
        seen.update((p.sensor, p.capture_ns) for p in packets)
        controls = [Command(**final[k]) for k in ("u_base", "u_proposed", "u_selected", "u_applied")]
        # The worker reports why authority was denied separately from the
        # fixed command vocabulary. Both states are bound to the offer.
        command_guard = fixtures._command_guard(final)
        receipt = CommandReceipt(*controls, final["arbitration_reason"], command_guard, final["trace_digest"])
        bindings = {k: final[k] for k in ("observation_digest", "front_history_digest", "prior_sha256")}
        if arm != "B0":
            bindings["settings_digest"] = settings_digest
        # Before actuation the worker provisionally records the selected command.
        offer = replace(receipt, u_applied=receipt.u_selected, trace_digest=tick["offered_trace"])
        try:
            offer.verify_trace(causal_state=dict(bindings,
                                                 decision_state_digest=final["decision_state_digest"]))
            receipt.verify_trace(causal_state=dict(bindings, decision=offer.trace_digest,
                                                   memory_after=final["controller_memory_digest"]))
        except AssertionError as exc:
            raise ValueError("worker trace disagrees with logged decision") from exc
        history.check_prefix(tick)
        history.observe(step, final)
        expected = history.feedback(step, final)
        if causal_config is not None and arm == "HEGEL_TREE":
            # Recompute stopping diagnostics even when they are outside the command receipt.
            for key in ("library_complete", "j_imm_full", "w_wait_full", "leaf_support_state", "trace_digest"):
                if key not in final or type(final[key]) is not type(expected[key]) or final[key] != expected[key]:
                    raise ValueError("causal_stopping_v1 replay mismatch for %s at tick %d" % (key, len(trace)))
        trace.append(TickReceipt(Observation(last_ns, packets), receipt,
                                 final["controller_memory_digest"]))
    # A worker can authenticate arbitrary applied feedback. Establish that it
    # followed the offers independently before accepting prospective evidence.
    # The unclocked controller calibration replay injects feedback by design.
    calibration = causal_config is not None and all("frame" not in d and "applied_frame" not in d for d in decisions)
    if fifo is not None or not (legacy_feedback_only or calibration):
        fifo = fifo or ActuationFIFOV4.from_sources(decisions[0])
        fifo.verify(decisions)
    return trace


def _couple(base, trial):
    """Check observations through the first physical change in CARLA actuation."""
    from hegel_contingency.receipts import EpisodeCouplingOutcome
    from hegel_contingency.contact_adjudication import contact_prefix_before, contact_signature

    left, right = base["trace"], trial.pop("trace")
    ref, cand = base.get("contact_profile"), trial.get("contact_profile")
    if isinstance(ref, Mapping):
        ref = ContactProfile.from_dict(ref)
    if isinstance(cand, Mapping):
        cand = ContactProfile.from_dict(cand)
    if not left and not right:
        raise ValueError("empty traces")
    for tick, (a, b) in enumerate(zip(left, right)):
        if a.observation != b.observation:
            return EpisodeCouplingOutcome(False, False, None, tick, "observation_mismatch")
        for field in ("decision_rel_frames", "applied_rel_frames"):
            if field in base and field in trial and base[field][tick] != trial[field][tick]:
                return EpisodeCouplingOutcome(False, False, None, tick, "frame_mismatch")
        if _control_diverged(asdict(a.receipt.u_applied), asdict(b.receipt.u_applied)):
            if base.get("diagnostic_only") or trial.get("diagnostic_only"):
                # Actuator feedback can attest to a different command, never
                # its application relative to a contact without a CARLA clock.
                return EpisodeCouplingOutcome(True, True, tick, None, "unclocked_feedback")
            if any(("decision_rel_frames" in row) != ("applied_rel_frames" in row)
                   for row in (base, trial)):
                return EpisodeCouplingOutcome(False, False, None, tick, "missing_applied_frame")
            decisions = trial.get("decision_rel_frames", base.get("decision_rel_frames"))
            applications = trial.get("applied_rel_frames", base.get("applied_rel_frames"))
            decision = decisions[tick] if decisions is not None else tick
            applied = applications[tick] if applications is not None else tick + 1
            if applied is None:
                return EpisodeCouplingOutcome(False, False, None, tick, "missing_applied_frame")
            # Legacy DEV12 had applied commands but no measured frame clock.
            unclocked = base.get("legacy_unclocked") and trial.get("legacy_unclocked")
            receipt = EpisodeCouplingOutcome(True, True, decision, None, "applied_divergence",
                                             first_divergence_applied_frame=None if unclocked else applied)
            # A decision on the contact frame itself cannot rescue the reference.
            rescue = ref is not None and ref.first_tick is not None and trial.get("safe") is True
            if (contact_prefix_before(ref, applied) != contact_prefix_before(cand, applied)
                    or rescue and not receipt.precedes_contact(ref.first_tick)):
                return EpisodeCouplingOutcome(False, False, None, tick, "pre_divergence_contact_mismatch")
            return receipt
    if len(left) != len(right):
        return EpisodeCouplingOutcome(False, False, None, min(len(left), len(right)), "unmatched_end")
    if (base["safe"] != trial["safe"] or base["contacts"] != trial["contacts"]
            or contact_signature(ref) != contact_signature(cand)):
        return EpisodeCouplingOutcome(False, False, None, len(left), "outcome_mismatch")
    return EpisodeCouplingOutcome(True, False, None, None, "no_divergence")


def _couple_v4(ref_row, cand_row):
    """Reconstruct prospective evidence from finalized rows in the offline worker."""
    from hegel_contingency.overlay_screen import reconstruct_direct_edge_v4, reconstruct_direct_edge_v44

    if ref_row.get("protocol_version") == cand_row.get("protocol_version") == _V44:
        return reconstruct_direct_edge_v44(ref_row, cand_row)
    return reconstruct_direct_edge_v4(ref_row, cand_row)


def _recorded_seal(arm, run, manifest):
    from hegel_contingency.contingency_arms import (
        TreeAuthority, UnifiedContingencyExecutor, bind_comparator_policy_seal,
    )
    from hegel_contingency.receipts import canonical_digest
    from hegel_contingency.seal import PARTS, PolicySeal

    sources = manifest.get("sources")
    if not isinstance(sources, Mapping):
        raise ValueError("invalid policy manifest sources")
    expects_native = ("_native_kernel.py" in sources or "native/lattice_kernel.c" in sources
                      or "native_backend" in manifest)
    if expects_native:
        declared = manifest.get("native_backend")
        if (not isinstance(declared, dict) or not isinstance(run.get("native_backend"), dict)
                or run["native_backend"] != declared):
            raise ValueError("worker native_backend disagrees with policy manifest")
    config = dict(run["config"])
    opt_ins = _v52_opt_ins(arm, config)
    if opt_ins != _v52_opt_ins(arm, manifest["settings"]) or opt_ins != _v52_opt_ins(arm, run):
        raise ValueError("worker V5.2 switches (braking profile, arrival window, early handback, "
                         "certified recovery, obligation monitor) disagree with policy manifest")
    support = config.pop("leaf_support_path", None)
    if support:
        assert_no_forbidden_eval_path(support)
        digest = run.get("support_digest")
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("missing or invalid support_digest")
        config["leaf_support_sha256"] = digest
    tree = config.pop("tree_json_path", None)
    if tree:
        assert_no_forbidden_eval_path(tree)
        digest = run.get("tree_sha256")
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("missing or invalid tree_sha256")
        config["tree_sha256"] = digest
        config["tree_file_sha256"] = run["tree_file_sha256"]
    prior = config.pop("prior_model_path", None)
    if "prior_sha256" not in run or run["prior_sha256"] != manifest["settings"].get("prior_sha256"):
        raise ValueError("worker prior_sha256 disagrees with policy manifest")
    if prior:
        assert_no_forbidden_eval_path(prior)
        # Shard merging does not require the original model to be on disk.
        digest = run["prior_sha256"]
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("missing or invalid prior_sha256")
        config["prior_sha256"] = digest
    if config.get("arm") != arm or config != manifest["settings"]:
        raise ValueError("run config disagrees with policy manifest")
    # Bind every component to the entire frozen stack, independent of outcomes.
    components = tuple((part, hashlib.sha256(encode_msg(
        dict(part=part, manifest=manifest)).encode()).hexdigest()) for part in PARTS)
    seal = PolicySeal("S", manifest["code_commit"], components)
    if arm == "B0":
        # B0 has no digest in its tick receipts. Check the reset acknowledgement
        # against the same executor defaults without changing the legacy seal.
        if ("settings_digest" in run
                and run["settings_digest"] != UnifiedContingencyExecutor.from_reset_config(config).settings_digest):
            raise ValueError("B0 worker settings_digest disagrees with policy manifest")
        return seal
    # Reapply the worker's defaults without depending on the collector's local
    # paths. Restore only the file identities recorded by the worker and seal.
    options = {k: v for k, v in run["config"].items()
               if k not in ("tree_json_path", "leaf_support_path", "leaf_support", "prior_model_path")}
    expected = dict(UnifiedContingencyExecutor.from_reset_config(options).settings,
                    prior_sha256=run["prior_sha256"])
    if arm == "HEGEL_TREE":
        if any(key not in run for key in _TREE_AUTHORITY_FIELDS):
            raise ValueError("missing worker tree authority")
        authority = TreeAuthority(**{key: run[key] for key in _TREE_AUTHORITY_FIELDS}, **opt_ins)
        probe = config.get("discover_prior_probe", False)
        if ((authority.authority_mode == "DISCOVER_PRIOR_PROBE") is not probe
                or (authority.compiled_bytecode_digest is not None) != bool(tree)
                or (authority.leaf_support_digest is not None) != bool(support or config.get("leaf_support"))
                or config.get("leaf_support") is not None
                and canonical_digest(config["leaf_support"]) != authority.leaf_support_digest):
            raise ValueError("worker tree authority disagrees with policy manifest")
        expected.update(tree_sha256=config.get("tree_sha256"), tree_file_sha256=config.get("tree_file_sha256"),
                        compiled_bytecode_digest=authority.compiled_bytecode_digest,
                        leaf_support_digest=authority.leaf_support_digest)
    if run.get("settings_digest") != canonical_digest(expected):
        raise ValueError(arm + " worker settings_digest disagrees with policy manifest")
    if arm == "HEGEL_TREE":
        return authority.bind_policy_seal(seal)
    return bind_comparator_policy_seal(seal, run["settings_digest"])


def _benign_burden(base, trial):
    return telemetry.compute_fixed_horizon_burden(base, trial, horizon_ticks=87)


def _motion_for_burden(row):
    """Older diagnostic rows predate the geometric completion flag."""
    metrics = row.get("metrics", {})
    version = row.get("protocol_version", row["run"].get("protocol_version"))
    if "geometric_completed" in metrics or version in ("v4", _V44):
        return telemetry.reference_motion_from_final_row(row, use_task_horizon=version == _V44)
    return telemetry.reference_motion(dict(row["run"], metrics=metrics))


def _contact_profile(run):
    """Retain role-only evidence from legacy aggregates without a contact clock."""
    timeline = run.get("timeline", {})
    if ("observation_start_frame" not in timeline and "origin_frame" not in run
            and "first_collision_frame" not in timeline):
        if not any("frame" in event for event in run["collisions"]):
            return None
        # Early shards recorded the observation frame on the first decision.
        # Supply that measured frame on a copy, never infer times from outcomes.
        first = run["decisions"][0]
        if "frame" in first:
            run = dict(run, timeline=dict(timeline, observation_start_frame=first["frame"]))
    return extract_contact_profile(run)


def _sealed_attempt(row):
    return any(isinstance(source, Mapping) and source.get("partition") in SEALED_PARTITIONS
               for source in (row, row.get("root", {}), row.get("run", {})))


def _attempt_records(row, episode_id, legacy_retries=None):
    """Snapshot each attempt independently of the final disposition of its cell."""
    run = row.get("run") or {}

    def record(status, data, **extra):
        failed = status == "FAIL" and _sealed_attempt(row)
        default = None if failed or status == "DISCARDED" else ()
        ego, scene = data.get("collisions", default), data.get("scene_contacts", default)
        measured = [events if not failed or isinstance(events, list) else None for events in (ego, scene)]
        contact = any(measured)
        if not contact and None in measured:
            contact = None  # Unknown sensor count, never a measured zero.
        # Older discarded records may lack a UID. Never borrow a final
        # attempt's identity or clock to fill a gap in that history.
        sources = (data,) if status == "DISCARDED" else (row, data)
        metadata = {k: source[k] for source in sources for k in source
                    if k in ("attempt_uid", "timestamp_utc", "timestamp", "started_at", "finished_at",
                             "start_ns", "end_ns")}
        return dict(episode_id=episode_id, arm=row["arm"], status=status, **metadata,
                    collisions=copy.deepcopy(ego), scene_contacts=copy.deepcopy(scene),
                    had_contact=contact, prior_contact=status != "PASS" and contact,
                    **extra)

    for source in (row, run):
        metadata = {entry["attempt"]: entry for entry in source.get("discarded_retry_metadata", ())}
        records = source.get("discarded_retry_attempts", ())
        if not isinstance(records, (list, tuple)) or any(not isinstance(a, Mapping) for a in records):
            raise ValueError("invalid retry history: malformed attempts")
        for index, attempt in enumerate(records):
            attempt = {**metadata.get(attempt.get("attempt"), {}), **attempt}
            extra = {}
            if source is run and legacy_retries and index in legacy_retries:
                attempt.update(attempt_uid=legacy_retries[index], legacy_retry_schema=True)
                extra["legacy_retry_schema"] = True
            yield record("DISCARDED", attempt, discarded_retry_attempt=copy.deepcopy(attempt), **extra)
    yield record(row["status"], run, error=row.get("error"))


def _relative_frames(run, start, *, require_decision_frames=False):
    decisions = run["decisions"]
    if any(not isinstance(step, Mapping) for step in decisions):
        raise ValueError("invalid decision")
    if require_decision_frames or any("frame" in d or "applied_frame" in d for d in decisions):
        validate_trajectory_frames(run, start, require_decision_frames=True)
        return (tuple(d["frame"] - start for d in decisions),
                tuple(d["applied_frame"] - start for d in decisions))
    # Early, entirely frame-free traces used the 20 Hz observation index.
    return tuple(range(len(decisions))), tuple(range(1, len(decisions) + 1))


def _reject_exhausted_retries(row):
    if any(source.get("retry_exhaustion_warning") or source.get("retry_exhausted")
           for source in (row, row.get("run", {}), row.get("metrics", {})) if isinstance(source, Mapping)):
        raise ValueError("retry exhaustion in sealed-stage row")


def _validate_retry_history(row, attempts_by_cell, *, allow_prepublish_shared_prefix=False):
    """Reconcile the declared retry count and every discarded attempt before scoring."""
    run = row.get("run") or {}
    retries = run.get("physx_t0_retries", 0)
    discarded = run.get("discarded_retry_attempts", ())
    if (type(retries) is not int or retries < 0 or not isinstance(discarded, (list, tuple))
            or "physx_t0_retries" in run and len(discarded) != retries):
        raise ValueError("invalid retry history: inconsistent PhysX retry count")
    final = row.get("attempt_uid", run.get("attempt_uid"))
    if row.get("status") == "FAIL" and (not isinstance(row.get("attempt_uid"), str) or not final.strip()):
        raise ValueError("invalid retry history: missing failed attempt UID")
    sealed = _sealed_attempt(row)
    if sealed and row.get("status") == "PASS" and not allow_prepublish_shared_prefix and (
            not isinstance(row.get("attempt_uid"), str) or not final.strip()
            or final != final.strip() or not final.isprintable()):
        raise ValueError("invalid retry history: missing or invalid PASS attempt UID")
    cell = tuple(row.get(k) for k in ("root_id", "regime", "timing", "arm"))
    seen = attempts_by_cell.setdefault(cell, set())
    if final is not None:
        if (not isinstance(final, str) or not final.strip() or run.get("attempt_uid", final) != final
                or final in seen):
            raise ValueError("invalid retry history: invalid final attempt UID")
        seen.add(final)
    legacy_retries = {}
    stage = row.get("root", {}).get("partition")
    archived = (bool(discarded) and stage in ("discover", "dev_criticality")
                and row.get("partition", stage) == run.get("partition", stage) == stage)
    if archived:
        from hegel_contingency.overlay_screen import AUTHORITATIVE_ORIGINAL_COMMIT
        archived = row.get("seal", {}).get("code_commit") == AUTHORITATIVE_ORIGINAL_COMMIT
    for source in (row, run):
        records = source.get("discarded_retry_attempts", ())
        if not isinstance(records, (list, tuple)):
            raise ValueError("invalid retry history: malformed attempts")
        for index, attempt in enumerate(records):
            if not isinstance(attempt, Mapping):
                raise ValueError("invalid retry history: malformed attempt")
            if (archived and source is run and final is not None and len(discarded) == retries
                    and set(attempt) - {"t0_observation_diff"} == {"attempt", "reason", "ticks", "collisions"}
                    and type(attempt["attempt"]) is int and attempt["attempt"] >= 0
                    and isinstance(attempt["reason"], str) and attempt["reason"].strip()
                    and all(type(attempt[k]) is int and attempt[k] >= 0 for k in ("ticks", "collisions"))):
                uid = f"{final}:legacy_retry_{index}"
                if uid in seen:
                    raise ValueError("invalid retry history: duplicate attempt UID")
                seen.add(uid)
                legacy_retries[index] = uid
                continue
            uid, stamp = attempt.get("attempt_uid"), attempt.get("timestamp_utc")
            if final is None or not isinstance(uid, str) or not uid.strip() or uid in seen:
                raise ValueError("invalid retry history: missing or duplicate attempt UID")
            seen.add(uid)
            try:
                if not isinstance(stamp, str) or "T" not in stamp:
                    raise ValueError
                timestamp = datetime.fromisoformat(stamp[:-1] + "+00:00" if stamp.endswith("Z") else stamp)
                if timestamp.tzinfo is None or timestamp.utcoffset().total_seconds() != 0:
                    raise ValueError
            except ValueError as exc:
                raise ValueError("invalid retry history: expected an ISO-8601 UTC timestamp") from exc
            if (not isinstance(attempt.get("reason"), str) or not attempt["reason"].strip()
                    or any(type(attempt.get(k)) is not int or attempt[k] < 0
                           for k in ("collisions", "scene_contacts"))):
                raise ValueError("incomplete discarded retry metadata")
    if sealed and row.get("status") == "FAIL" and any(
            not isinstance(run.get(k), list) for k in ("collisions", "scene_contacts")):
        raise ValueError("invalid retry history: sealed FAIL requires collisions and scene_contacts lists")
    return legacy_retries


def _role_only_sample(row):
    """The legacy v1/v2 engineering screen also compares unmeasured dry runs."""
    run = row.get("run", {})
    return (row.get("status") == "PASS" and row.get("root", {}).get("partition") in (
                "selection", "unopened_confirmation")
            and run.get("config", {}).get("library_version") in ("v1", "v2")
            and "ego" not in run.get("actors", {}) and "observation_start_frame" not in run.get("timeline", {})
            and not any(k in source for source in (row, run) for k in (
                "episode_uid", "attempt_uid", "origin_frame", "physx_t0_retries", "discarded_retry_attempts",
                "scene_contacts", "partition"))
            and not any("applied_frame" in step for step in run.get("decisions", ())))


def _panel_stack(row):
    manifest, run = row["seal"], row["run"]
    return (manifest["code_commit"], manifest["sources"], run.get("versions"),
            run.get("follower_cohort", "irreversible_legacy"), run.get("prehistory_s", 0.),
            row["root"].get("source_manifest_digest"), row["root"].get("partition"))


def _panel_protocol_version(row, requested):
    """Resolve exact trace semantics before replay, including unstamped legacy DEV rows."""
    from hegel_contingency import tree_promotion as protocols

    versions = {
        protocols.OVERLAY_PROTOCOL_V2_DIGEST: "v2",
        protocols.OVERLAY_PROTOCOL_V3_DIGEST: "v3",
        protocols.OVERLAY_PROTOCOL_V4_DIGEST: protocols.OVERLAY_PROTOCOL_V4_VERSION,
        protocols.OVERLAY_PROTOCOL_V4_2_DIGEST: protocols.OVERLAY_PROTOCOL_V4_2_VERSION,
        protocols.OVERLAY_PROTOCOL_V4_3_DIGEST: protocols.OVERLAY_PROTOCOL_V4_3_VERSION,
        protocols.OVERLAY_PROTOCOL_V4_4_DIGEST: _V44,
    }
    run = row["run"]
    version = requested
    for source in (row, run, row.get("root", {})):
        for key in ("protocol_version", "protocol_digest"):
            if key not in source:
                continue
            value = source[key]
            if key == "protocol_digest" and isinstance(value, str):
                value = versions.get(value)
            if (not isinstance(value, str) or value not in _PROTOCOL_FAMILIES
                    or version is not None and version != value):
                raise ValueError("invalid or inconsistent panel protocol_version or protocol_digest")
            version = value
    if version is not None:
        return version
    if ("checkpoint" in row or "scene_sensor_roles" in run
            or any("task_terminal_tick" in source for source in (row.get("metrics", {}), run.get("timeline", {})))
            or any("worker_prefix_digest" in source for tick in run["decisions"] for source in (tick, tick["receipt"]))):
        return _V44
    # /2 and /3 authenticated feedback without requiring a frozen base proposal.
    return protocols.OVERLAY_PROTOCOL_V4_2_VERSION


def _load_panels(paths, *, raw_harms=None, on_row=None, iter_rows=None, retain_traces=False,
                 allow_sealed_replication=False, allow_certification=False, engineering_screen=False,
                 attempt_audit=None, normalize_contacts=False, require_decision_frames=False, legacy_partition=None,
                 diagnostic_only=False, legacy_role_only=False, prepublish_candidate=None, require_fifo=False,
                 protocol_version=None):
    """Stream shards, discarding snapshots, rays and paired candidate traces."""
    from hegel_contingency.certification import REGIMES
    from hegel_contingency.receipts import ActuationFIFOV4

    if legacy_partition == "selection":
        raise ValueError("Selection-16 must be adjudicated across all three frozen entrants via "
                         "evaluate_overlay_selection_only()")
    panels, roots, seals, failures = {}, {}, {}, {}
    attempts_by_cell = {}
    unmeasured_panel = None
    if raw_harms is None:
        raw_harms = []
    stack = None
    parity = dict(ticks=0, parity_checked=0, false_safe=0, false_unsafe=0, parity_unresolved=0)
    for path in paths:
        for row in (iter_rows or iter_jsonl)(path):
            if "probe" in row or "probe" in row.get("root", {}):
                raise ValueError("developmental probe rows cannot enter matrix aggregation")
            stage = row.get("root", {}).get("partition")
            legacy_retries = None
            # Unregistered v1/v2 dry runs have no measured or retained attempts.
            # They cannot be mixed with recorded trials, in either order.
            role_only = (legacy_role_only and engineering_screen and not normalize_contacts
                         and not require_decision_frames and attempt_audit is None and _role_only_sample(row))
            if unmeasured_panel is None:
                unmeasured_panel = role_only
            elif role_only != unmeasured_panel:
                raise ValueError("mixed role-only diagnostics and recorded attempts")
            sealed = _sealed_attempt(row)
            prepublish_shared = (
                iter_rows is iter and attempt_audit is None and on_row is None
                and not normalize_contacts and not require_decision_frames
                and len(paths) == 1 and isinstance(path, list)
                and (len(path) == 2 and row is path[1]
                     or len(path) == 1 and row is prepublish_candidate and row.get("arm") == "HEGEL_TREE")
                and row.get("status") == "PASS"
                and "attempt_uid" not in row and "attempt_uid" not in row.get("run", {})
                and isinstance(row.get("run", {}).get("shared_prefix_execution"), Mapping)
                and row["run"]["shared_prefix_execution"].get("carla_rollout_reused") is True
                and row["run"].get("physx_t0_retries") == 0
                and "discarded_retry_attempts" not in row["run"]
                and "discarded_retry_attempts" not in row
            )
            try:
                if (sealed and not role_only or normalize_contacts
                        or stage in ("discover", "dev_criticality") and (
                            row.get("status") == "FAIL" or "discarded_retry_attempts" in row
                            or "discarded_retry_attempts" in row.get("run", {}))):
                    legacy_retries = _validate_retry_history(
                        row, attempts_by_cell, allow_prepublish_shared_prefix=prepublish_shared)
            finally:
                # Preserve the forensic ledger even when a row stops adjudication.
                if attempt_audit is not None and {"root_id", "regime", "timing", "arm", "status"} <= row.keys():
                    episode = "%s/%s/%s" % (row["root_id"], row["regime"], row["timing"])
                    attempt_audit.extend(_attempt_records(row, episode, legacy_retries))
            if on_row is not None:
                on_row(row)
            root, regime, timing, arm = str(row["root_id"]), row["regime"], row["timing"], row["arm"]
            # A labelled parent still has to replay as a real sealed tree.
            worker_arm = "HEGEL_TREE" if engineering_screen and arm == "parent" else arm
            scenario = row.get("root", {})
            if stage in SEALED_PARTITIONS:
                _reject_exhausted_retries(row)
                if timing != "exogenous":
                    raise ValueError("sealed stages require exogenous timing")
            allowed = _allowed_regimes(stage)
            if allowed is not None and regime not in allowed:
                raise ValueError("forbidden regime for %s: %s" % (stage, regime))
            certification = stage == "certification"
            if certification and not allow_certification:
                raise ValueError("certification rows require a bound certification manifest")
            if (certification or "criticality_profile" in scenario
                    or stage in (*criticality.PARTITIONS, *VERSIONED_SELECTIONS)):
                if not certification and stage not in VERSIONED_SELECTIONS:
                    criticality.assert_partition_allowed(stage, allow_sealed_replication=allow_sealed_replication)
                if not _root_physics(scenario)["is_criticality"]:
                    raise ValueError("invalid criticality regime or profile")
                if row["status"] == "PASS" and any(row["run"].get(k) != scenario[k]
                                                    for k in ("criticality_profile", "criticality_stratum")):
                    raise ValueError("criticality run disagrees with root")
            if regime not in REGIMES or timing not in ("exogenous", "native"):
                raise ValueError("unknown regime or timing")
            key = root, regime, timing
            panel = panels.setdefault(key, {})
            # This ledger counts all observed impacts, including aborted attempts
            # and retries. A paired rescue has a separate eligibility criterion.
            for event in row.get("run", {}).get("collisions", ()):
                raw_harms.append(dict(episode_id="/".join(key), arm=arm, status=row["status"],
                                      attempt_uid=row.get("attempt_uid"), contact=event))
            run = row.get("run") or {}
            decisions, timeline = run.get("decisions", ()), run.get("timeline", {})
            if decisions:
                if not isinstance(decisions[0], Mapping):
                    raise ValueError("invalid first decision")
                start = timeline.get("observation_start_frame", decisions[0].get("frame"))
                settings = run.get("config", {})
                measured = (settings.get("library_version") == "v3"
                            or settings.get("lane_verifier_version") == "actual_v1")
                strict = (require_decision_frames or normalize_contacts or "origin_frame" in run
                          or sealed and not role_only)
                if diagnostic_only:
                    if (strict or stage != "dev_criticality" or "route" in scenario or "variant_uid" in scenario
                            or any("frame" in d or "applied_frame" in d for d in decisions)):
                        raise ValueError("clockless diagnostics cannot consume physical trajectories")
                    clocks = None
                elif (not strict and not measured and stage is None and "partition" not in row and len(decisions) == 1
                        and type(decisions[0].get("frame")) is int and "applied_frame" not in decisions[0]
                        and "source_manifest_digest" not in run and "origin_frame" not in run
                        and "ticks" not in row.get("metrics", {})):
                    # Preserve detached telemetry samples as diagnostics only.
                    clocks = ((decisions[0]["frame"] - start,), (None,))
                else:
                    clocks = _relative_frames(run, start, require_decision_frames=strict or measured)
            if row["status"] == "FAIL":
                failures[key, arm] = row.get("error", "unspecified failure")
                continue
            if row["status"] != "PASS":
                raise ValueError("unknown run status")
            if not decisions:
                raise ValueError("missing decision trace")
            manifest = row["seal"]
            current = _panel_stack(row)
            if stack is None:
                stack = current
            elif stack != current:
                raise ValueError("inconsistent sources or CARLA versions across shards")
            identity = (row["root"], row["mechanism"], run["seed"])
            if roots.setdefault(root, identity) != identity:
                raise ValueError("inconsistent root or seed: " + root)
            seal = _recorded_seal(worker_arm, run, manifest)
            if seals.setdefault(arm, seal) != seal:
                raise ValueError("mixed policy revisions for " + arm)
            if arm in panel:
                raise ValueError("duplicate completed root/regime/timing/arm")
            roles = {aid: role for role, aid in run["actors"].items()}
            contacts = {roles.get(e.get("other_actor_id"), "external") for e in run["collisions"]}
            metrics = row.get("metrics", {})
            executed = metrics.get("script_executed", True)
            if run.get("follower_cohort", "irreversible_legacy") != timeline.get(
                    "follower_cohort", "irreversible_legacy"):
                raise ValueError("inconsistent follower cohort")
            tracking = _follower_tracking_ok(regime, timeline, metrics)
            invalid = (contacts or not executed or not tracking or not metrics.get("legal", True)
                       or not metrics.get("completed", True) or metrics.get("timeout", False))
            if type(row["safe"]) is not bool or (invalid and row["safe"]):
                raise ValueError("invalid safety adjudication")
            if worker_arm == "HEGEL_TREE" and any(
                    d["receipt"].get("support_digest") != run.get("support_digest")
                    or d["receipt"].get("discover_prior_probe") != run["config"].get("discover_prior_probe", False)
                    or any(d["receipt"].get(k) != run[k] for k in _TREE_AUTHORITY_FIELDS)
                    or any(d["receipt"].get(k, False) is not run.get(k, False) for k in _V52_OPT_INS)
                    or d["receipt"].get("continuation_policy") is not None for d in decisions):
                raise ValueError("tree receipt disagrees with sealed policy")
            version = _panel_protocol_version(row, protocol_version)
            if version == _V44:
                fifo = _verify_attempt_fifo_v44(row)
            else:
                fifo = ActuationFIFOV4.from_row(row) if require_fifo or stage == "selection_v4" else None
            trial = panel[arm] = dict(safe=row["safe"], contacts=contacts, legal=metrics.get("legal"),
                                      family_uid=row["root"].get("family_uid", root),
                                      crossed="variant_uid" in row["root"],
                                      rescue_eligible=bool(contacts and executed and tracking and all(
                                          source.get("rescue_eligible", True) is True for source in (row, run, metrics))),
                                      trace=_trace(decisions, worker_arm, run["prior_sha256"], run.get("tree_sha256"),
                                                   settings_digest=run.get("settings_digest"),
                                                   protocol_version=version,
                                                   fifo=fifo, legacy_feedback_only=fifo is None,
                                                   wait_mode=run["config"].get("wait_mode", "full_wait")))
            if diagnostic_only:
                trial.update(diagnostic_only=True, rescue_eligible=False)
            else:
                trial["decision_rel_frames"], trial["applied_rel_frames"] = clocks
                if "frame" not in decisions[0]:
                    trial["reconstructed_frames"] = True
            clocked = run
            if type(start) is int and "observation_start_frame" not in timeline:
                clocked = dict(run, timeline=dict(timeline, observation_start_frame=start))
            # Native legacy shards can carry role-only contacts without event frames.
            # The overlay route always validates a complete contact clock.
            trial["contact_profile"] = _contact_profile(clocked if normalize_contacts else run)
            if (stage is None and not strict and trial["contact_profile"] is None
                    and "observation_start_frame" not in timeline and "origin_frame" not in run
                    and all("frame" not in d and "applied_frame" not in d for d in decisions)):
                trial["legacy_unclocked"] = True
            if normalize_contacts:
                from hegel_contingency.contact_adjudication import extract_normalized_contact_episodes

                trial["normalized_contacts"] = asdict(extract_normalized_contact_episodes(clocked))
            if regime in ("N", "R"):
                trial["motion"] = _motion_for_burden(row)
            if arm == "Bforward":
                for tick in decisions:
                    parity["ticks"] += 1
                    parity["parity_checked"] += tick["receipt"]["parity_checked"]
                    for key in ("false_safe", "false_unsafe", "parity_unresolved"):
                        parity[key] += len(tick["receipt"][key])
            if arm == "B0":
                trial["prefix"] = decisions[0]["observation"]
                for name, other in panel.items():
                    if name != "B0":
                        other["coupling"] = _couple(trial, other.copy() if retain_traces else other)
            elif "B0" in panel:
                trial["coupling"] = _couple(panel["B0"], trial.copy() if retain_traces else trial)
    # Screens have a frozen denominator, so even an empty shard has a
    # well-defined number of missing pairs.
    if not seals and not raw_harms and not failures and not engineering_screen:
        raise ValueError("no completed episodes")
    failed = [dict(episode_id="/".join(k), arm=a, error=error)
              for (k, a), error in sorted(failures.items()) if a not in panels[k]]
    return panels, seals, parity, failed


def _conflict_groups(panels, arms):
    """Use first B0 frame observables. Never select predicates on the held-out T tail."""
    from hegel_contingency.conflict import (ConflictWorld, FrozenGrouping, detect_joint_conflict,
                                           rank_predicate_splits)

    grouping = FrozenGrouping({"speed": (10., 15.), "front_gap": (15., 30., 45.)})
    groups = {}
    for key, panel in sorted(panels.items()):
        root, regime, timing = key
        if regime == "T" or not arms.issubset(panel) or "B0" not in panel:
            continue
        if any(not panel[a]["coupling"].coupled_through_divergence for a in arms if a != "B0"):
            continue
        step = panel["B0"]["prefix"]
        front = step["visible_front_tracks"]
        features = dict(speed=step["ego"]["speed_mps"],
                        front_gap=min((t["gap_m"] for t in front), default=1000.))
        predicates = dict(tight_rear=any(t["gap_m"] < 25 for t in step["visible_rear_tracks"]),
                          occupied_side=bool(step["visible_side_tracks"]),
                          occluder=any(t.get("kind") == "occluder" for t in front),
                          front_cue=any(c["score"] >= .6 for c in step["front_cues"]))
        group = timing, grouping.group_key(features)
        losses = {a: int(not panel[a]["safe"]) for a in arms}
        world = ConflictWorld("/".join(key), panel["B0"].get("family_uid", root), group, losses,
                              frozenset(a for a in arms if not losses[a]), predicates)
        groups.setdefault(group, []).append(world)
    return [dict(scope="whole-episode comparator diagnostic", timing=timing,
                 bins=asdict(group)["bins"], worlds=[w.world_id for w in rows],
                 conflict=asdict(detect_joint_conflict(rows)),
                 splits=[asdict(s) for s in rank_predicate_splits(rows)])
            for (timing, group), rows in groups.items()]


def _protected_harm(base, trial):
    if base.get("contact_profile") is not None and trial.get("contact_profile") is not None:
        return compare_contact_profiles(base["contact_profile"], trial["contact_profile"],
                                        ref_safe=base["safe"], cand_safe=trial["safe"]).full_horizon_regression
    return bool(trial["contacts"] - base["contacts"])


def _paired_outcome(key, panel, arm):
    from hegel_contingency.certification import PairedEpisodeOutcome

    from hegel_contingency.receipts import verified_rescue

    base, ref, trial = panel["B0"], panel["B5"], panel[arm]
    first = getattr(base.get("contact_profile"), "first_tick", None)
    b5_rescued = verified_rescue(
        reference_safe=base["safe"], candidate_safe=ref["safe"], rescue_eligible=base["rescue_eligible"],
        protected_harm=_protected_harm(base, ref), coupling=ref["coupling"], ref_first_contact_tick=first)
    # Only pre-clock native summaries and manifest-free DEV12 had roles
    # without a physical clock. The integrated overlay uses four direct edges.
    if (all(row.get("legacy_unclocked", "contact_profile" not in row)
            for row in (base, ref)) and base["contacts"]
            and ref["coupling"].first_divergence_applied_frame is None):
        b5_rescued = (not base["safe"] and base["rescue_eligible"] and ref["safe"]
                      and not _protected_harm(base, ref) and ref["coupling"].coupled_through_divergence
                      and ref["coupling"].diverged and ref["coupling"].reason == "applied_divergence")
    return PairedEpisodeOutcome("/".join(key), base.get("family_uid", key[0]), key[1], base["safe"], trial["safe"],
                                b5_rescued, trial["coupling"],
                                protected_harm=_protected_harm(base, trial),
                                rescue_eligible=base["rescue_eligible"], ref_first_contact_tick=first)


def _expected_cells(panels, declared, expected_episode_ids, regimes, timings):
    """Include entirely missing cells even when neither baseline has a row."""
    from hegel_contingency.certification import REGIMES

    if isinstance(regimes, str):
        regimes = _csv(regimes, REGIMES)
    if isinstance(timings, str):
        timings = _csv(timings, ("exogenous", "native"))
    expected = set(panels)
    for episode in expected_episode_ids or ():
        root, regime, timing = episode.rsplit("/", 2) if isinstance(episode, str) else episode
        if not str(root).strip() or regime not in REGIMES or timing not in ("exogenous", "native"):
            raise ValueError("invalid expected episode ID")
        expected.add((str(root), regime, timing))
    roots = set(declared).union(k[0] for k in expected)
    required = (regimes or REGIMES) if declared else ALLOWED_REGIMES["discover"]
    regimes = set(required).union(k[1] for k in expected)
    timings = sorted(set(timings or ()).union(k[2] for k in expected))
    if not regimes.issubset(REGIMES) or set(timings).difference(("exogenous", "native")):
        raise ValueError("unknown expected regime or timing")
    return sorted(product(roots, regimes)), timings


def _registration_document(registration):
    if isinstance(registration, (str, Path)):
        assert_no_forbidden_eval_path(registration)
        registration = decode_msg(Path(registration).read_bytes())
        if not isinstance(registration, Mapping):
            raise ValueError("expected an overlay registration object")
    return registration


# The Python 3.8 launcher cannot import the scoring implementation.
_V44 = "overlay-protocol-v4/4"
_EMPIRICAL_SCHEMA = "empirical-overlay-registration/1"
_EMPIRICAL_VERSION = "empirical-overlay-evaluation/1"
_FROZEN_PROTOCOLS = ("overlay-protocol-v4/3", _V44)
MAX_INFRA_RETRIES_V44 = 2
MAX_STARTUP_DISCARDS_V44 = 8
EXIT_CODE_PROACTIVE_SERVER_RECYCLE = 78
DEFAULT_PROACTIVE_RECYCLE_THRESHOLD = 3
MAX_PRE_DIVERGENCE_PHYSX_RETRIES_V44 = 16
_PRE_DIV_CLASS_V44 = "PRE_DIVERGENCE_PHYSX_BISTABILITY_ZERO_CONTACT"
_PRE_DIV_DIGESTS_V44 = ("pre_divergence_prefix_digest", "pre_divergence_mismatch_obs_digest",
                        "pre_divergence_ref_obs_digest")
_PRE_DIV_FIELDS_V44 = ("pre_divergence_ref_arm", "pre_divergence_ref_attempt_uid",
                       "pre_divergence_mismatch_tick", "error", *_PRE_DIV_DIGESTS_V44)
_RETRY_BUDGETS_V44 = {
    ("FAIL", "INFRA_TIMEOUT_ZERO_CONTACT"): ("infra_failures", MAX_INFRA_RETRIES_V44),
    ("FAIL", "INFRA_TIMEOUT_CONTACT_BEARING"): ("infra_failures", MAX_INFRA_RETRIES_V44),
    ("DISCARDED", "STARTUP_BEFORE_EXPOSURE"): ("startup_discards", MAX_STARTUP_DISCARDS_V44),
    ("DISCARDED", _PRE_DIV_CLASS_V44): ("pre_div_discards", MAX_PRE_DIVERGENCE_PHYSX_RETRIES_V44),
}
_REGISTRATION_PROTOCOLS = {
    _EMPIRICAL_SCHEMA: _V44,
    "turn8-review-contract-draft/1": "v2",
    "turn8-overlay-registration/1": "v2",
    "turn10-overlay-registration-v3/1": "v3",
    **{"overlay-registration-v4/" + rev: "overlay-protocol-v4/" + rev for rev in ("1", "2", "3", "4")},
}
_PROTOCOL_FAMILIES = {version: "v4" if version.startswith("overlay-protocol-v4/") else version
                      for version in _REGISTRATION_PROTOCOLS.values()}
_PROTOCOL_FAMILIES["v4"] = "v4"


def _empirical_acquisition_v44(reg):
    """Bind /4 producer and replay pins to the complete signed empirical registration."""
    return dict(schema="overlay-registration-v4/4", protocol_version=_V44,
                protocol_digest=reg["contract"]["historical_v44_protocol_digest"],
                empirical_registration_digest=canonical_digest(reg),
                **{k: reg[k] for k in ("active_seals", "roster", "follower_cohort", "tree_artifacts",
                                       "executable_commit", "native_backend_seal", "selection_manifest")})


def _v4_stage_handlers(registration):
    """Load adjudicators only in the offline worker."""
    if registration.get("schema") == _EMPIRICAL_SCHEMA:
        from hegel_contingency.empirical_eval_v1 import preflight_empirical_matrix_v1, evaluate_empirical_matrix_v1

        return preflight_empirical_matrix_v1, evaluate_empirical_matrix_v1
    from hegel_contingency.overlay_v4 import preflight_overlay_v4, evaluate_overlay_stage_v4

    return preflight_overlay_v4, evaluate_overlay_stage_v4


def _overlay_protocol(registration, requested=None):
    """Do not let a prospective registration fall through to a historical evaluator."""
    registration = _registration_document(registration)
    version = "v2"
    if registration is not None:
        if not isinstance(registration, Mapping):
            raise ValueError("expected an overlay registration object")
        if "schema" in registration:
            schema = registration["schema"]
            if not isinstance(schema, str) or schema not in _REGISTRATION_PROTOCOLS:
                raise ValueError("unknown overlay registration schema")
            version = _REGISTRATION_PROTOCOLS[schema]
            declared = _EMPIRICAL_VERSION if schema == _EMPIRICAL_SCHEMA else version
            if registration.get("protocol_version", declared) != declared:
                raise ValueError("overlay registration schema conflicts with protocol_version")
            if requested == declared:
                requested = version
        elif registration and registration.keys() <= {"expected_native_backend", "native_backend_seal"}:
            # Unregistered legacy DEV preflight can supply only a native backend pin.
            version = "v2"
        else:
            version = registration.get("protocol_version")
            if version == _V44:
                raise ValueError("v4/4 requires an explicit overlay-registration-v4/4 schema")
            if not isinstance(version, str) or version not in _PROTOCOL_FAMILIES:
                raise ValueError("unknown overlay registration protocol_version")
    detected = _PROTOCOL_FAMILIES[version]
    if requested not in (None, detected, version):
        raise ValueError("--protocol-version conflicts with --registration-json")
    return detected


def _pinned_registration(args):
    """Pin the revision and the registration contents at the first CLI read."""
    registration = _registration_document(getattr(args, "registration_json", None))
    requested = getattr(args, "protocol_version_exact", getattr(args, "protocol_version", None))
    if getattr(args, "retain_dev_retries", False):
        # DEV uses the unregistered matrix loader. Keep its qualification
        # revision separate from the registered stage dispatch.
        if registration is not None or requested not in (None, *_FROZEN_PROTOCOLS):
            raise ValueError("--retain-dev-retries requires unregistered v4/3 or v4/4 DEV acquisition")
        args.protocol_version_exact = requested or "overlay-protocol-v4/3"
        requested = None
    protocol = _overlay_protocol(registration, requested)
    if protocol == "v4":
        args.protocol_version_exact = _REGISTRATION_PROTOCOLS.get(
            registration.get("schema"), registration.get("protocol_version", protocol))
        digest = canonical_digest(registration)
        if getattr(args, "expected_registration_digest", None) not in (None, digest):
            raise ValueError("v4 registration changed since protocol selection")
        args.expected_registration_digest = digest
    elif getattr(args, "expected_registration_digest", None) is not None:
        raise ValueError("expected registration digest requires v4")
    return registration, protocol


def _allowed_regimes(partition, protocol_version=None):
    # Keep the historical six-partition enumeration stable for v2 callers.
    return ALLOWED_REGIMES.get("selection" if partition in VERSIONED_SELECTIONS else partition)


def _v4_tree_seals(registration, partition):
    if partition != "selection_v4":
        return (registration["candidate_policy_seal"],)
    return tuple(d for n, d in registration["active_seals"].items() if n not in ("B0", "B0_emg", "B5"))


def _attempt_manifest_path_v4(path):
    path = Path(str(path) + ".attempt_manifest.jsonl")
    assert_no_forbidden_eval_path(path)
    return path


class _AttemptLedgerV4:
    """Append one independent receipt per acquired row, including interrupted runs.

    A shard has at most one policy per worker arm. The panel verifier resolves
    HEGEL_TREE to the registered policy and rechecks the chain across shards.
    """

    def __init__(self, telemetry_dir=None):
        self.telemetry_dir = str(Path(telemetry_dir).resolve()) if telemetry_dir else None
        self.last = {}
        self.total = 0

    def record(self, row):
        cell = row["root_id"], row["regime"], row["arm"]
        index, previous = self.last.get(cell, (0, None))
        row.update(attempt_index=index + 1, previous_attempt_uid=previous)
        self.last[cell] = index + 1, row["attempt_uid"]
        self.total += 1
        record = dict(schema="attempt-manifest-v4/2", total_attempts_recorded=self.total,
                      telemetry_dir=self.telemetry_dir, row_digest=make_packet_digest(row),
                      **{k: row[k] for k in _ATTEMPT_FIELDS_V4})
        if all(k in row for k in _PROTOCOL_FIELDS_V4):
            record.update({k: row[k] for k in _PROTOCOL_FIELDS_V4})
        return dict(record, sha256=canonical_digest(record))


_ATTEMPT_FIELDS_V4 = ("arm", "root_id", "regime", "status", "attempt_uid", "attempt_index", "previous_attempt_uid")
_PROTOCOL_FIELDS_V4 = ("protocol_version", "protocol_digest", "registration_digest")


def _checkpoint_path_v44(path):
    path = Path(str(path) + ".checkpoints.jsonl")
    assert_no_forbidden_eval_path(path)
    return path


def _calibration_path_v44(path):
    path = Path(str(path) + ".calibration.jsonl")
    assert_no_forbidden_eval_path(path)
    return path


def _append_durable_v44(stream, data):
    _append_jsonl_row(stream, data, False)
    os.fsync(stream.fileno())


def _cumulative_journal_path_v1(entry):
    path = getattr(entry, "cumulative_journal_jsonl", None) or Path(str(entry.out_jsonl) + ".cumulative_journal.jsonl")
    assert_no_forbidden_eval_path(path)
    return path.resolve()


class _CumulativeAttemptJournalV1:
    """One durable event per FINISH. All arms on a server share its startup streak."""

    def __init__(self, path, campaign_uid, server_instance_uid=None, recycle_threshold=None, *, server_state=None):
        self.path = Path(path) if path is not None else None
        self.campaign_uid = campaign_uid
        self.server_instance_uid = server_instance_uid or os.getenv("HC_SERVER_INSTANCE_UID") or uuid4().hex
        self.server_state = server_state if server_state is not None else {}
        if recycle_threshold is None:
            recycle_threshold = os.getenv("HC_PROACTIVE_RECYCLE_THRESHOLD", DEFAULT_PROACTIVE_RECYCLE_THRESHOLD)
        self.recycle_threshold = max(1, min(int(recycle_threshold), MAX_STARTUP_DISCARDS_V44 - 1))
        self.state, self.attempts, self.verified = {}, {}, set()
        if self.path is not None and self.path.exists():
            self.restore(iter_jsonl(self.path))

    def _next(self, cell, uid, status, kind):
        if (not all(isinstance(value, str) and value.strip() for value in (cell, uid, kind))
                or uid in self.attempts or status not in ("PASS", "DISCARDED", "FAIL")
                or (status == "PASS") != (kind == "COMPLETE_PASS")
                or status == "DISCARDED" and (status, kind) not in _RETRY_BUDGETS_V44):
            raise ValueError("invalid cumulative attempt identity or class")
        previous = self.state.get(cell, {})
        if previous.get("first_complete_pass_uid"):
            raise ValueError("cannot supersede a completed PASS")
        if previous.get("startup_discards_cumulative", 0) >= MAX_STARTUP_DISCARDS_V44:
            raise ValueError("cumulative startup discard cap reached")
        startup = status == "DISCARDED" and kind == "STARTUP_BEFORE_EXPOSURE"
        infra = status == "FAIL" and (status, kind) in _RETRY_BUDGETS_V44
        return dict(schema="cumulative-attempt-journal/1", campaign_uid=self.campaign_uid,
                    logical_cell_uid=cell, physical_attempt_uid=uid, status=status, attempt_class=kind,
                    previous_attempt_uid=previous.get("last_attempt_uid"),
                    first_complete_pass_uid=uid if status == "PASS" else None,
                    startup_discards_cumulative=previous.get("startup_discards_cumulative", 0) + startup,
                    infra_failures_cumulative=previous.get("infra_failures_cumulative", 0) + infra)

    def _remember(self, event):
        uid = event["physical_attempt_uid"]
        self.state[event["logical_cell_uid"]] = dict(event, last_attempt_uid=uid)
        self.attempts[uid] = event
        if (event["server_instance_uid"] == self.server_instance_uid
                and event["timestamp_utc"] >= self.server_state.get("timestamp_utc", "")):
            self.server_state.update(event)
        if event["startup_discards_cumulative"] >= MAX_STARTUP_DISCARDS_V44:
            raise ValueError("cumulative startup discard cap reached")

    def restore(self, records):
        for event in records:
            if not isinstance(event, Mapping):
                raise ValueError("invalid cumulative journal event")
            expected = self._next(event.get("logical_cell_uid"), event.get("physical_attempt_uid"),
                                  event.get("status"), event.get("attempt_class"))
            if (any(event.get(k) != v or k not in event for k, v in expected.items())
                    or not event.get("server_instance_uid") or not event.get("timestamp_utc")
                    or "restart_reason" not in event):
                raise ValueError("inconsistent cumulative journal chain or counters")
            self._remember(event)

    def record(self, logical_cell_uid, physical_attempt_uid, status, attempt_class):
        event = self._next(logical_cell_uid, physical_attempt_uid, status, attempt_class)
        streak = (self.server_state.get("server_consecutive_startup_discards", 0) + 1
                  if attempt_class == "STARTUP_BEFORE_EXPOSURE" else 0)
        recycle = (streak >= self.recycle_threshold
                   and event["startup_discards_cumulative"] < MAX_STARTUP_DISCARDS_V44)
        reason = None
        if recycle:
            reason = "proactive_stale_server_recycle"
        elif not self.server_state:
            previous = self.state.get(logical_cell_uid, {})
            if previous.get("restart_reason") != "proactive_stale_server_recycle":
                reason = "resume_after_crash" if self.attempts else "initial"
        event.update(server_instance_uid=self.server_instance_uid, restart_reason=reason,
                     server_consecutive_startup_discards=streak, timestamp_utc=datetime.now(timezone.utc).isoformat())
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("ab") as stream:
            _append_durable_v44(stream, event)
        self._remember(event)
        if recycle:
            raise SystemExit(EXIT_CODE_PROACTIVE_SERVER_RECYCLE)
        return event

    def verify_pass(self, logical_cell_uid, attempt_uid):
        if not attempt_uid or self.state.get(logical_cell_uid, {}).get("first_complete_pass_uid") != attempt_uid:
            raise ValueError("mismatched first complete PASS UID in cumulative journal")

    def verify_attempt(self, cell, row):
        uid, status = row["attempt_uid"], row["status"]
        if status == "PASS":
            self.verify_pass(cell, uid)
        event = self.attempts.get(uid)
        if (not event or uid in self.verified or event["logical_cell_uid"] != cell or event["status"] != status
                or event["attempt_class"] != ("COMPLETE_PASS" if status == "PASS" else row["attempt_class"])
                or event["previous_attempt_uid"] != row["previous_attempt_uid"]):
            raise ValueError("cumulative journal differs from retained attempt")
        self.verified.add(uid)

    def verify_complete(self):
        if self.verified != self.attempts.keys():
            raise ValueError("orphan cumulative journal attempt")


def _logical_cell_uid_v1(partition, row, arm_label):
    return "%s:%s:%s:%s:%s" % (partition, row["root_id"], row["regime"], row.get("timing", "exogenous"), arm_label)


def _audit_cumulative_journal_v1(records, campaign_uid, partition, attempt_inventory):
    journal = _CumulativeAttemptJournalV1(None, campaign_uid, recycle_threshold=DEFAULT_PROACTIVE_RECYCLE_THRESHOLD)
    journal.restore(records)
    for row in attempt_inventory:
        journal.verify_attempt(_logical_cell_uid_v1(partition, row, row["arm"]), row)
    journal.verify_complete()


@contextmanager
def _worker_phase(state):
    """Leave the origin visible to the attempt classifier if worker execution fails."""
    state.worker_request_pending = True
    yield
    state.worker_request_pending = False


def _controller_error_v44(error):
    text = error.lower()
    return any(marker in text for marker in (
        "controller", "worker", "model", "policy", "planner", "tree", "support", "json"))


def _infra_failure_class_v44(error):
    """Only recognizable simulator/transport errors may trigger prefix recovery."""
    if not isinstance(error, str) or _controller_error_v44(error):
        return None
    name, sep, message = error.partition(": ")
    if sep and name.isidentifier() and name not in (
            "RuntimeError", "TimeoutError", "ConnectionError", "ConnectionResetError",
            "ConnectionAbortedError", "BrokenPipeError", "OSError"):
        return None
    text = (message if sep and name.isidentifier() else error).lower()
    timeouts = ("timeout", "time-out", "time out", "timedout", "timed-out", "timed out")
    if (any(word in text.partition(source)[2] for source in ("carla", "rpc") for word in timeouts)
            or any("waiting for the simulator" in text.partition(word)[2] for word in ("timeout ", "time-out "))):
        return "CARLA_RPC_TIMEOUT"
    if any(phrase in text for phrase in ("connection lost", "connection reset by peer", "connection closed by peer",
                                         "lost connection to carla", "lost connection to the simulator")):
        return "CONNECTION_LOST"
    return None


def _validate_infra_failure_v44(item):
    """An interrupted rollout must have passed startup and confirmed an applied decision."""
    if item.get("unobserved_final_rpc_effect") is not False or item.get("run", {}).get("unobserved_final_rpc_effect"):
        raise ValueError("UNOBSERVED_FINAL_RPC_EFFECT")
    checkpoint = item["checkpoint"]
    failure = _infra_failure_class_v44(item.get("error"))
    expected = ("INFRA_TIMEOUT_CONTACT_BEARING" if checkpoint["observed_contacts"]
                else "INFRA_TIMEOUT_ZERO_CONTACT")
    if (checkpoint["last_confirmed_frame"] <= 0 or not failure or failure != item.get("infra_failure_class")
            or item["attempt_class"] != expected):
        raise ValueError("substantive failure or zero-decision startup cannot be retried as infrastructure")


def _startup_discard_reason_v44(error):
    """Reconstruct the startup cause from the retained exception independently of its labels."""
    if not isinstance(error, str) or _controller_error_v44(error):
        return None
    name, _, message = error.partition(": ")
    if name == "_PhysXT0Mismatch" and message.strip():
        # _setup wraps settle failures for historical T0 handling.
        if message.startswith(("actor floor-drop during settle:", "actor dropped through largemap floor",
                               "ego floor-drop at tick 0:", "ego failed to settle")):
            return "actor_floor_drop"
        return "physx_t0_mismatch"
    if name in ("ActorFloorDrop", "EgoSettleTimeout") and message.strip():
        return "actor_floor_drop"
    if (_infra_failure_class_v44(error)
            and {"carla", "simulator", "server", "rpc"}.intersection(re.findall("[a-z]+", error.lower()))):
        return "carla_infra_startup_failure"
    return None


def _require_zero_contact_v44(item):
    """A retained contact clock is evidence even if the callback arrays were emptied."""
    run = item.get("run") or {}
    timelines = (item.get("timeline", {}), run.get("timeline", {}))
    for source in (item, run, *timelines, item.get("metrics", {}), run.get("metrics", {})):
        if (not isinstance(source, Mapping)
                or any(source.get(k) is not None for k in (
                    "first_collision_frame", "first_scene_collision_frame", "rear_collision_frame",
                    "tracking_cutoff_frame", "live_ego_contact_first_tick", "post_collision_route_exit_frame",
                    "first_ego_contact_frame", "first_scene_contact_frame", "rear_first_scene_contact_frame"))
                or source.get("collisions") or source.get("scene_contacts")
                or source.get("live_ego_snapshot_count") not in (None, 0)
                or source.get("post_contact_extension_ticks") not in (None, 0)
                or source.get("post_collision_route_exit") not in (None, False)):
            raise ValueError("contradictory v4/4 zero-contact discard chronology")
        if "contact_profile" in source:
            try:
                profile = ContactProfile.from_dict(source["contact_profile"])
            except ValueError as exc:
                raise ValueError("invalid v4/4 zero-contact discard profile") from exc
            if (profile.first_tick is not None or profile.event_count or profile.followup_ticks
                    or profile.all_roles or profile.raw_events_digest != make_packet_digest([])
                    or any(roles for _, roles in profile.window_roles)):
                raise ValueError("contradictory v4/4 zero-contact discard profile")
    for timeline in timelines:
        for key, value in timeline.items():
            # Frame and tick zero indicate exposure. Settle ground hits precede observation.
            if (key not in ("settle_ground_contacts_cleared", "contact_profile")
                    and ("collision" in key or "contact" in key)
                    and (value or value is not None and key.endswith(("_frame", "_tick")))):
                raise ValueError("contradictory v4/4 zero-contact discard timeline")
    if ("observation_start_frame" in run.get("timeline", {})
            and extract_contact_profile(_spawned_actor_run_v43(run)).event_count):
        raise ValueError("contact-bearing v4/4 discard")


def _first_contact_tick_v44(row):
    """Earliest relative ego or scene contact on the already completed reference."""
    run = row["run"]
    start = run["timeline"]["observation_start_frame"]
    ticks = [hit["frame"] - start for channel in ("collisions", "scene_contacts") for hit in run[channel]]
    for source in (row.get("metrics", {}), run.get("metrics", {}), run["timeline"]):
        for key in ("first_ego_contact_frame", "first_scene_contact_frame", "live_ego_contact_first_tick"):
            if source.get(key) is not None:
                ticks.append(source[key])
    if run["timeline"].get("first_collision_frame") is not None:
        ticks.append(run["timeline"]["first_collision_frame"] - start)
    if any(type(t) is not int or t < 0 for t in ticks):
        raise ValueError("invalid v4/4 reference contact clock")
    return min(ticks, default=None)


def _pre_divergence_prefix_digest_v44(decisions, tick):
    prefix = decisions[:tick]
    return canonical_digest(([d["observation"] for d in prefix],
                             [d["receipt"]["u_selected"] for d in prefix],
                             [d["receipt"]["u_applied"] for d in prefix]))


def _pre_divergence_observation_digest_v44(step, tick):
    """The live matrix uses synchronous make_step packets in channel order."""
    validate_step(step)
    ns = tick * 50_000_000
    if (step["decision_ns"] != ns
            or [p["sensor"] for p in step["packets"]] != ["speed", "front", "rear", "lidar", "route"]
            or any(p["capture_ns"] != ns or p["arrival_ns"] != ns for p in step["packets"])):
        raise ValueError("invalid v4/4 pre-divergence observation clock or packet order")
    return canonical_digest(step)


def _timeout_evidence_v44(item, finish=None):
    """Bind the terminal server observation to both the relative checkpoint and the absolute clock."""
    field = "server_confirmed_rpc_timeouts"
    raw = "run" in item
    source = item["run"] if raw else item
    confirmations = source.get(field, ())
    if not isinstance(confirmations, (list, tuple)):
        raise ValueError("invalid v4/4 RPC timeout confirmations")
    evidence = {}
    if confirmations:
        start = (source.get("timeline", {}) if raw else source).get("observation_start_frame")
        end = item["checkpoint"]["last_confirmed_frame"]
        startup = item.get("attempt_class") == "STARTUP_BEFORE_EXPOSURE"
        error = item.get("error")
        failure_class = ("INFRA_TIMEOUT_CONTACT_BEARING" if item["checkpoint"]["observed_contacts"]
                         else "INFRA_TIMEOUT_ZERO_CONTACT")
        if (_infra_failure_class_v44(error) != "CARLA_RPC_TIMEOUT"
                or not fixtures._drive_timeout_v44(error.partition(": ")[0], error.partition(": ")[2])
                or startup and (item.get("startup_discard_reason") != "carla_infra_startup_failure"
                                or _startup_discard_reason_v44(error) != "carla_infra_startup_failure")
                or not startup and (item.get("infra_failure_class") != "CARLA_RPC_TIMEOUT"
                                    or item.get("attempt_class") != failure_class)):
            raise ValueError("v4/4 RPC timeout confirmation disagrees with retained failure")
        # drive() re-raises the timeout immediately after confirmation.
        if (len(confirmations) != 1 or type(start) is not int or type(end) is not int
                or startup and (item["status"] != "DISCARDED" or end != 0)
                or not startup and (item["status"] != "FAIL" or end <= 0)
                or raw and (len(source["decisions"]) != end or not source["snapshots"]
                            or source["snapshots"][-1]["frame"] != start + end)):
            raise ValueError("inconsistent terminal v4/4 RPC timeout")
        event = confirmations[0]
        if (not isinstance(event, Mapping) or type(event.get("prev_frame")) is not int
                or type(event.get("observed_frame")) is not int
                or event.get("effect") not in ("not_applied", "applied_and_observed")
                or event["observed_frame"] != start + end
                or event["observed_frame"] - event["prev_frame"] != int(event["effect"] == "applied_and_observed")
                or startup and event["effect"] != "not_applied"):
            raise ValueError("invalid terminal v4/4 RPC timeout confirmation")
        evidence = dict(observation_start_frame=start, server_confirmed_rpc_timeouts=[dict(event)])
    if finish is not None:
        retained = {k: finish[k] for k in (field, "observation_start_frame") if k in finish}
        if (retained or evidence) and canonical_digest(retained) != canonical_digest(evidence):
            raise ValueError("v4/4 FINISH disagrees with RPC timeout confirmation")
    return evidence


def _validate_startup_discard_v44(item, finish=None):
    error = item.get("error")
    reason = _startup_discard_reason_v44(error)
    if (not reason or item.get("startup_discard_reason") != reason
            or finish is not None and (finish.get("error") != error or finish.get("startup_discard_reason") != reason)):
        raise ValueError("invalid v4/4 startup discard reason or error")
    checkpoint = item.get("checkpoint")
    run = item.get("run")
    if (item.get("attempt_class") != "STARTUP_BEFORE_EXPOSURE" or item.get("unobserved_final_rpc_effect") is not False
            or not checkpoint or checkpoint["last_confirmed_frame"] or checkpoint["observed_contacts"]
            or run is not None and (run["decisions"] or run["collisions"] or run["scene_contacts"]
                                    or run.get("unobserved_final_rpc_effect"))):
        raise ValueError("exposed startup discard")
    _require_zero_contact_v44(item)
    _timeout_evidence_v44(item, finish)


def _validate_pre_divergence_discard_v44(item, finish=None):
    arm, uid = item.get("pre_divergence_ref_arm"), item.get("pre_divergence_ref_attempt_uid")
    tick, error = item.get("pre_divergence_mismatch_tick"), item.get("error")
    checkpoint = item.get("checkpoint")
    if (item.get("attempt_class") != _PRE_DIV_CLASS_V44 or item.get("status") != "DISCARDED"
            or item.get("unobserved_final_rpc_effect") is not False
            or arm not in ("B0", "B0_emg", "empty_v3_T1") or type(uid) is not str or not uid.strip()
            or type(tick) is not int or tick <= 0
            or error != "_PhysXT0Mismatch: pre-divergence %s observation mismatch at tick %d" % (arm, tick)
            or not _verified_checkpoint_v44(checkpoint) or checkpoint["last_confirmed_frame"] != tick
            or checkpoint["observed_contacts"] != []):
        raise ValueError("invalid v4/4 pre-divergence discard")
    if (any(type(item.get(k)) is not str or not re.fullmatch("[0-9a-f]{64}", item[k])
            for k in _PRE_DIV_DIGESTS_V44)
            or item["pre_divergence_mismatch_obs_digest"] == item["pre_divergence_ref_obs_digest"]):
        raise ValueError("invalid v4/4 pre-divergence digest commitments")
    if "run" in item:
        run = item["run"]
        ref = run.get("pre_divergence_ref") if isinstance(run, Mapping) else None
        if (not isinstance(ref, Mapping) or ref.get("ref_arm") != arm or ref.get("ref_attempt_uid") != uid
                or type(ref.get("mismatch_tick")) is not int or ref["mismatch_tick"] != tick
                or not isinstance(ref.get("mismatch_observation"), dict)
                or not isinstance(run.get("decisions"), list) or len(run["decisions"]) != tick
                or run.get("collisions") != [] or run.get("scene_contacts") != []
                or run.get("unobserved_final_rpc_effect")):
            raise ValueError("inconsistent raw v4/4 pre-divergence discard")
        if (checkpoint["applied_commands_digest"] != PhysicalPrefixV44(run).advance(tick)[0]
                or item["pre_divergence_prefix_digest"] != _pre_divergence_prefix_digest_v44(run["decisions"], tick)
                or item["pre_divergence_mismatch_obs_digest"] != _pre_divergence_observation_digest_v44(
                    ref["mismatch_observation"], tick)
                or item["pre_divergence_ref_obs_digest"] != ref.get("ref_obs_digest")):
            raise ValueError("changed v4/4 pre-divergence raw observations or controls")
        _verify_interrupted_observations_v44(item)
    _require_zero_contact_v44(item)
    if finish is not None and (type(finish.get("pre_divergence_mismatch_tick")) is not int
                               or any(finish.get(k) != item[k] for k in _PRE_DIV_FIELDS_V44)):
        raise ValueError("inconsistent v4/4 pre-divergence discard FINISH")


def _sanitize_nonfinite_v44(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, dict):
        return {k: _sanitize_nonfinite_v44(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_nonfinite_v44(v) for v in value]
    if isinstance(value, tuple):
        return [_sanitize_nonfinite_v44(v) for v in value]
    return value


def _collision_logs_v44(episode):
    return tuple(log for log in (getattr(episode, "log", None), *getattr(episode, "scene_logs", {}).values())
                 if log is not None)


def _arm_late_revocation_v44(logs, revoke):
    """All sensors of one FINISH share a single durable revocation."""
    lock = RLock()
    revoked = False

    def on_late():
        nonlocal revoked
        with lock:
            if revoked:
                return
            revoked = True
            try:
                revoke()
            except Exception:
                revoked = False
                raise

    for log in logs:
        log.freeze(on_late=on_late)


def _failed_attempt_v44(row, exc, episode, writer, *, worker_failed=False, ledger=None):
    """A failed server call may have ticked the world without returning its effect."""
    if hasattr(writer, "_drain_async"):
        writer._drain_async()
    run = row["run"]
    row.update(status="FAIL", safe=False, error="%s: %s" % (type(exc).__name__, exc))
    # An early settle failure can precede the initial checkpoint attachment.
    if episode is not None and isinstance(writer, _CheckpointWriterV44) and not hasattr(writer, "logs"):
        writer.watch_late_contacts(episode)
    late_log = any(getattr(log, "late_after_freeze", False) for log in _collision_logs_v44(episode))
    unknown = bool(run.get("unobserved_final_rpc_effect")
                   or getattr(episode, "applied_rpc_pending", False) or writer.failed
                   or getattr(writer, "watermark_violation", False)
                   or late_log or not getattr(episode, "callback_drain_complete", True))
    start = run.get("timeline", {}).get("observation_start_frame")
    if start is not None:
        end = start + len(run["decisions"])
        unknown = unknown or any(hit["frame"] > end for channel in ("collisions", "scene_contacts")
                                 for hit in run[channel])
        unknown = unknown or bool(run["snapshots"] and run["snapshots"][-1]["frame"] != end)
    try:
        row["checkpoint"] = _attempt_checkpoint_v44(run)
    except (KeyError, TypeError, ValueError, OverflowError):
        row["checkpoint"] = None
        unknown = True
    row["unobserved_final_rpc_effect"] = unknown
    if worker_failed or getattr(episode, "worker_request_pending", False):
        # Keep the origin in retained evidence even for a generic transport exception.
        row.update(attempt_class="CONTROLLER_OR_MODEL_EXCEPTION", error="worker: " + row["error"])
        return False
    if unknown:
        row["attempt_class"] = "UNOBSERVED_FINAL_RPC_EFFECT"
        return False
    contacts = bool(run["collisions"] or run["scene_contacts"])
    infra = _infra_failure_class_v44(row["error"])
    if not infra and run.get("server_confirmed_rpc_timeouts") and isinstance(exc, (RuntimeError, TimeoutError)):
        # Some CARLA builds report only "timed out". Preserve the source for
        # resume and inventory replay, which classify the retained error alone.
        row["error"] = "%s: CARLA RPC: %s" % (type(exc).__name__, exc)
        infra = _infra_failure_class_v44(row["error"])
    reason = _startup_discard_reason_v44(row["error"])
    ref = run.get("pre_divergence_ref")
    if (not contacts and not run["decisions"] and reason
            and (isinstance(exc, (_PhysXT0Mismatch, fixtures.ActorFloorDrop)) or infra)):
        try:
            _require_zero_contact_v44(row)
        except (ValueError, TypeError, AttributeError, KeyError, OverflowError):
            row["attempt_class"] = "CONTROLLER_OR_MODEL_EXCEPTION"
            return False
        row.update(status="DISCARDED", attempt_class="STARTUP_BEFORE_EXPOSURE", startup_discard_reason=reason)
    elif not contacts and run["decisions"] and isinstance(exc, _PhysXT0Mismatch) and isinstance(ref, Mapping):
        discard = dict(status="DISCARDED", attempt_class=_PRE_DIV_CLASS_V44,
                       pre_divergence_ref_arm=ref.get("ref_arm"),
                       pre_divergence_ref_attempt_uid=ref.get("ref_attempt_uid"),
                       pre_divergence_mismatch_tick=ref.get("mismatch_tick"))
        try:
            tick = ref["mismatch_tick"]
            discard.update(pre_divergence_prefix_digest=_pre_divergence_prefix_digest_v44(run["decisions"], tick),
                           pre_divergence_mismatch_obs_digest=_pre_divergence_observation_digest_v44(
                               ref["mismatch_observation"], tick),
                           pre_divergence_ref_obs_digest=ref["ref_obs_digest"])
            _validate_pre_divergence_discard_v44(dict(row, **discard))
        except (ValueError, TypeError, AttributeError, KeyError, OverflowError):
            row["attempt_class"] = "CONTROLLER_OR_MODEL_EXCEPTION"
            return False
        row.update(discard)
    elif infra and start is not None and run["decisions"]:
        try:
            _verify_interrupted_observations_v44(row)
        except (ValueError, TypeError, AttributeError, KeyError, OverflowError):
            row["attempt_class"] = "CONTROLLER_OR_MODEL_EXCEPTION"
            return False
        row.update(infra_failure_class=infra, attempt_class=(
            "INFRA_TIMEOUT_CONTACT_BEARING" if contacts else "INFRA_TIMEOUT_ZERO_CONTACT"))
    else:
        row["attempt_class"] = "CONTROLLER_OR_MODEL_EXCEPTION"
        return False
    try:
        _timeout_evidence_v44(row)
    except (KeyError, TypeError, ValueError, AttributeError):
        row.update(status="FAIL", attempt_class="UNOBSERVED_FINAL_RPC_EFFECT", unobserved_final_rpc_effect=True)
        return False
    # FINISH commits the current attempt. Count only earlier attempts of this class.
    counter, cap = _RETRY_BUDGETS_V44[row["status"], row["attempt_class"]]
    if ledger is None:
        return row["attempt_index"] <= cap
    cell = row["root_id"], row["regime"], row["arm"]
    return getattr(ledger, counter)[cell] < cap


def _checkpoint_frames_v44(end, contacts):
    return sorted({0, end, *range(20, end + 1, 20), *(event[0] for event in contacts)})


def _attempt_checkpoint_v44(run, last_confirmed_frame=None, *, attempt_uid=None, prefix=None,
                            callbacks=None, pending=()):
    """Extend the same role-normalized tape used for physical identity."""
    end = len(run["decisions"]) if last_confirmed_frame is None else last_confirmed_frame
    if run.get("diagnostic_only") or "archived_scene_sensor_coverage" in run:
        raise ValueError("archived tapes cannot authorize recovery")
    if prefix is None:
        prefix = PhysicalPrefixV44(run)
    elif type(prefix) is not PhysicalPrefixV44 or prefix.run is not run or prefix.archived:
        raise ValueError("unexpected physical checkpoint prefix")
    commands, states = prefix.advance(end)
    if callbacks is None:
        callbacks = physical_callbacks_v44(run)
    if any(not is_impulse_vector_v44(hit[4]) for log in (callbacks, pending) for hit in log):
        raise ValueError("incomplete physical checkpoint impulse")
    result = dict(attempt_uid=attempt_uid or run["attempt_uid"], last_confirmed_frame=end,
                  applied_commands_digest=commands, actor_states_digest=states,
                  callback_watermarks=dict(ego_collisions_drained_frame=end, scene_contacts_drained_frame=end),
                  observed_contacts=[[t, ch, a, b, list(v)] for t, ch, a, b, v in callbacks if t <= end])
    if pending:
        result["pending_contacts"] = [[t, ch, a, b, list(v)] for t, ch, a, b, v in pending]
    return dict(result, sha256=canonical_digest(result))


def _tape_checkpoints_v44(run):
    """One forward pass for a verified reused tape or an offline producer."""
    prefix = PhysicalPrefixV44(run)
    contacts = physical_callbacks_v44(run)
    end = len(run["decisions"])
    return [_attempt_checkpoint_v44(run, tick, prefix=prefix, callbacks=contacts)
            for tick in _checkpoint_frames_v44(end, contacts)]


def _verified_checkpoint_v44(checkpoint, *, allow_pending=False):
    def canonical_impulse(vector):
        # A sealed vector has already undergone whole-vector sign and zero normalization.
        return (isinstance(vector, list) and len(vector) == 3
                and all(type(x) is float and math.isfinite(x) and (x != 0. or math.copysign(1., x) > 0.)
                        for x in vector)
                and next((x for x in vector if x), 0.) >= 0.)

    if not isinstance(checkpoint, Mapping):
        return False
    body = dict(checkpoint)
    digest = body.pop("sha256", None)
    end, contacts = body.get("last_confirmed_frame"), body.get("observed_contacts")
    pending = body.get("pending_contacts", [])
    if (type(end) is not int or end < 0 or type(body.get("attempt_uid")) is not str or not body["attempt_uid"]
            or end == 0 and body.get("applied_commands_digest") != hashlib.sha256(b"").hexdigest()
            or any(type(body.get(k)) is not str or not re.fullmatch("[0-9a-f]{64}", body[k])
                   for k in ("applied_commands_digest", "actor_states_digest"))
            or body.get("callback_watermarks") != dict(ego_collisions_drained_frame=end, scene_contacts_drained_frame=end)
            or any(type(v) is not int for v in body["callback_watermarks"].values())
            or not isinstance(contacts, list) or not isinstance(pending, list)
            or "pending_contacts" in body and (not allow_pending or not pending)):
        return False
    for events, confirmed in ((contacts, True), (pending, False)):
        for event in events:
            if (not isinstance(event, list) or len(event) != 5 or type(event[0]) is not int or event[0] < 0
                    or (event[0] <= end) != confirmed or not all(type(v) is str and v for v in event[1:4])
                    or event[1] not in ("ego", "scene") or (event[1] == "ego") != (event[2] == "ego")
                    or event[1] == "ego" and event[3] == "ego" or not canonical_impulse(event[4])):
                return False
        if events != sorted(events):
            return False
    return digest == canonical_digest(body)


def _callback_counts_v44(contacts):
    return Counter((t, ch, a, b, tuple(impulse)) for t, ch, a, b, impulse in contacts)


def _validate_checkpoint_chain_v44(finish, chain):
    """The ordered sidecar is independent evidence, never inferred from a FINISH."""
    unobserved = finish.get("unobserved_final_rpc_effect") is True
    if not isinstance(chain, list):
        raise ValueError("missing v4/4 checkpoint chain")
    if not chain:
        if (unobserved and finish.get("checkpoint_digest") is None
                and finish.get("checkpoint_chain_digest") == canonical_digest([])):
            return
        raise ValueError("missing v4/4 checkpoint chain")
    last = -1
    frames, pending = set(), Counter()
    for cp in chain:
        if not _verified_checkpoint_v44(cp, allow_pending=True) or cp["attempt_uid"] != finish["attempt_uid"]:
            raise ValueError("invalid acquisition checkpoint")
        end = cp["last_confirmed_frame"]
        seen = _callback_counts_v44(cp["observed_contacts"] + cp.get("pending_contacts", []))
        if end < last or pending - seen:
            raise ValueError("regressing checkpoint or lost callback")
        pending, last = seen, end
        frames.add(end)
    final = chain[-1]
    if (finish.get("checkpoint_digest") != final["sha256"]
            or finish.get("checkpoint_chain_digest") != canonical_digest([cp["sha256"] for cp in chain])):
        raise ValueError("incomplete or inconsistent v4/4 checkpoint chain")
    if unobserved:
        return
    contacts = final["observed_contacts"]
    if (final.get("pending_contacts")
            or not set(_checkpoint_frames_v44(last, contacts)) <= frames
            or any(cp["observed_contacts"] != [hit for hit in contacts if hit[0] <= cp["last_confirmed_frame"]]
                   for cp in chain)):
        raise ValueError("incomplete or inconsistent v4/4 checkpoint chain")


class _CheckpointWriterV44:
    """Publish raw notifications immediately and seal each contact tick after drainage."""

    def __init__(self, stream, run):
        self.stream, self.run = stream, run
        self.lock = RLock()
        self.confirmed, self.drained = 0, -1
        self.watermark_violation = False
        self.pending = self.failed = self.closed = False
        self.chain = []
        self._owner_thread = current_thread()
        self._bg_cond = Condition()
        self._bg_queue = deque()
        self._bg_busy = self._bg_dirty = self._bg_stop = False
        self._bg_thread = None

    def _bg_worker(self):
        while True:
            with self._bg_cond:
                while not self._bg_queue and not self._bg_stop:
                    self._bg_cond.wait()
                if not self._bg_queue and self._bg_stop:
                    self._bg_dirty = False
                    self._bg_cond.notify_all()
                    return
                batch = list(self._bg_queue)
                self._bg_queue.clear()
                self._bg_busy = True
            self._record_contacts(batch)
            with self._bg_cond:
                self._bg_busy = False
                if not self._bg_queue:
                    self._bg_dirty = False
                    self._bg_cond.notify_all()

    def _drain_async(self, *, stop=False):
        thread = None
        with self._bg_cond:
            if stop:
                self._bg_stop = True
                self._bg_cond.notify_all()
                thread = self._bg_thread
            else:
                while self._bg_queue or self._bg_busy:
                    self._bg_cond.wait()
        if thread is not None and thread is not current_thread():
            thread.join()

    def watch_late_contacts(self, e):
        self.episode = e
        self.logs = _collision_logs_v44(e)
        for log in self.logs:
            log.on_late_contact = self.on_late_contact

    def attach(self, e):
        with self.lock:
            if set(e.scene_logs) != set(self.run["scene_sensor_roles"]):
                raise ValueError("incomplete v4/4 live scene sensor logs")
            self.watch_late_contacts(e)
            self.prefix = PhysicalPrefixV44(self.run, live=True)
            self._cb_base = {k: self.run[k] for k in (
                "protocol_version", "diagnostic_only", "archived_scene_sensor_coverage") if k in self.run}
            self._cb_base["actors"] = dict(self.run.get("actors", {}))
            if "scene_sensor_roles" in self.run:
                self._cb_base["scene_sensor_roles"] = list(self.run["scene_sensor_roles"])
            self._cb_base["timeline"] = dict(observation_start_frame=self.run["timeline"]["observation_start_frame"])
            for log in self.logs:
                log.on_contact = self.on_contact
            # The world is paused at the final spinup frame. CollisionLog records
            # each event before notifying us, so the drain can run under this lock.
            fixtures.drain_collision_logs(self.logs)
            self._seal(0, self._callbacks())
        if self._bg_dirty:
            self._drain_async()

    def _callbacks(self):
        start = self._cb_base["timeline"]["observation_start_frame"]
        live = dict(self._cb_base, collisions=[h for h in self.episode.log.snapshot() if h["frame"] >= start],
                    scene_contacts=[dict(h, actor_role=role) for role, log in self.episode.scene_logs.items()
                                    for h in log.snapshot() if h["frame"] >= start])
        return physical_callbacks_v44(live)

    def _append(self, checkpoint):
        _append_durable_v44(self.stream, checkpoint)
        self.chain.append(checkpoint)

    def _seal(self, tick, contacts):
        # Multiple contact frames may already have been dispatched in one drain.
        # Preserve the later notifications until their own state is sealed.
        beyond = [event for event in contacts if event[0] > tick]
        self._append(_attempt_checkpoint_v44(self.run, tick, prefix=self.prefix,
                                             callbacks=contacts, pending=beyond))
        self.drained = tick
        self.pending = bool(beyond)

    def _watermark_ok(self, contacts):
        # A notification queued behind the lock may already be in the sealed
        # snapshot. Compare all callbacks, including identical repeated hits.
        last = self.chain[-1]
        pending = last.get("pending_contacts")
        if ([h for h in contacts if h[0] <= self.drained] != last["observed_contacts"]
                or pending and _callback_counts_v44(pending) - _callback_counts_v44(contacts)):
            self.watermark_violation = True
            self.run["unobserved_final_rpc_effect"] = True
        return not self.watermark_violation

    def _record_contacts(self, hits):
        with self.lock:
            if self.closed or not self.chain:
                return
            try:
                callbacks = self._callbacks()
                start = self.run["timeline"]["observation_start_frame"]
                if (self._watermark_ok(callbacks)
                        and any(hit["frame"] > start + self.drained for hit in hits)):
                    # Do not claim that a partially observed tick has been drained.
                    self._seal(self.drained, callbacks)
            except Exception:
                self.failed = True

    def on_late_contact(self):
        # Stay attached after close through FINISH publication. Never wait on
        # the checkpoint writer from a CARLA callback thread.
        self.watermark_violation = True

    def on_contact(self, hit):
        # Keep checkpoint hashing and fsync off CARLA's Boost.Asio sensor thread
        # so collision callbacks can return promptly during world.tick().
        if current_thread() is self._owner_thread:
            self._record_contacts((hit,))
            return
        with self._bg_cond:
            if self._bg_stop:
                return
            if self._bg_thread is None:
                self._bg_thread = Thread(target=self._bg_worker, name="hc-v44-cp-io", daemon=True)
                self._bg_thread.start()
            self._bg_queue.append(hit)
            self._bg_dirty = True
            self._bg_cond.notify()

    def confirm(self, tick):
        if self._bg_dirty:
            self._drain_async()
        if self.failed or tick < self.confirmed:
            raise RuntimeError("collision checkpoint persistence failed")
        if tick > (self.confirmed // 20 + 1) * 20:
            raise ValueError("skipped periodic acquisition checkpoint")
        self.confirmed = tick
        if tick % 20 == 0 or self.pending:
            fixtures.drain_collision_logs(self.logs)
            if self._bg_dirty:
                self._drain_async()
            with self.lock:
                contacts = self._callbacks()
                if not self._watermark_ok(contacts):
                    return
                self._seal_contacts(contacts, tick)
                if tick % 20 == 0 and self.drained < tick:
                    self._seal(tick, contacts)

    def _seal_contacts(self, contacts, tick):
        for frame in sorted({hit[0] for hit in contacts if self.drained < hit[0] <= tick}):
            self._seal(frame, contacts)
        self.pending = any(hit[0] > tick for hit in contacts)

    def close(self):
        with self.lock:
            for log in getattr(self, "logs", ()):
                log.on_contact = None
        self._drain_async(stop=True)
        with self.lock:
            self.closed = True

    def _drain_complete(self):
        return (getattr(getattr(self, "episode", None), "callback_drain_complete", True)
                and not self.watermark_violation
                and not any(getattr(log, "late_after_freeze", False) for log in getattr(self, "logs", ())))

    def _invalidate_callbacks(self, row, reason):
        # Keep the genuine sidecar, even if its last callback is still pending.
        # An invalid FINISH is durable evidence and disallows another attempt.
        self.watermark_violation = True
        self.run["unobserved_final_rpc_effect"] = True
        row.update(status="FAIL", safe=False, attempt_class="UNOBSERVED_FINAL_RPC_EFFECT",
                   unobserved_final_rpc_effect=True, checkpoint=self.chain[-1],
                   error=", ".join(filter(None, (row.get("error"), reason))))

    def finish(self, row):
        """Detach checkpoint handlers while retaining the late-dispatch guard."""
        self.close()
        run = row["run"]
        if self.chain and not self._drain_complete():
            self._invalidate_callbacks(row, "incomplete collision drain or callback after freeze")
            return self.chain
        if "checkpoint" in row and row["checkpoint"] is None:
            return self.chain
        if not self.chain:
            if run["decisions"] and not run.get("shared_prefix_execution", {}).get("carla_rollout_reused"):
                raise ValueError("missing initial live checkpoint")
            for cp in _tape_checkpoints_v44(run):
                self._append(cp)
        else:
            end = len(run["decisions"])
            try:
                contacts = physical_callbacks_v44(run)
            except (KeyError, TypeError, ValueError, OverflowError, AttributeError) as exc:
                self._invalidate_callbacks(row, "invalid final collision callbacks: %s" % exc)
                return self.chain
            if self._watermark_ok(contacts) and self.drained <= end and not any(h[0] > end for h in contacts):
                self._seal_contacts(contacts, end)
                self._seal(end, contacts)
            else:
                self._invalidate_callbacks(row, "lost collision callback or inconsistent certified watermark")
        row["checkpoint"] = self.chain[-1]
        return self.chain


def _attempt_event_v44(row, event, total, directory, checkpoints=(), *, manifest_first_uid=None):
    body = dict(schema="attempt-manifest-v4/4", event_type=event, total_attempts_recorded=total,
                timestamp_utc=datetime.now(timezone.utc).isoformat(), telemetry_dir=directory,
                cell=[row["root_id"], row["regime"], row["arm"]], parent_attempt_uid=row["parent_attempt_uid"])
    body.update({k: row[k] for k in (*_ATTEMPT_FIELDS_V4, *_PROTOCOL_FIELDS_V4) if k != "status"})
    if total == 1 or manifest_first_uid is not None:
        body["manifest_first_uid"] = row["attempt_uid"] if total == 1 else manifest_first_uid
    if event == "FINISH":
        if not row["unobserved_final_rpc_effect"]:
            body.update(_timeout_evidence_v44(row))
        if row["status"] == "DISCARDED":
            if row["attempt_class"] == _PRE_DIV_CLASS_V44:
                _validate_pre_divergence_discard_v44(row)
                body.update({k: row[k] for k in _PRE_DIV_FIELDS_V44})
            else:
                _validate_startup_discard_v44(row)
                body.update(startup_discard_reason=row["startup_discard_reason"], error=row["error"])
        elif row["status"] == "FAIL" and ("FAIL", row["attempt_class"]) in _RETRY_BUDGETS_V44:
            # A retryable FINISH needs verified observations. Preserve durable failure
            # records even when an unobserved RPC left no complete tape to replay.
            _verify_interrupted_observations_v44(row)
        try:
            row_digest = make_packet_digest(row)
        except ValueError:
            if not row.get("unobserved_final_rpc_effect"):
                raise
            # Malformed sensor measurements (e.g. NaN/Inf) must still publish a durable invalid FINISH.
            for ch in ("collisions", "scene_contacts"):
                if ch in row.get("run", {}):
                    row["run"][ch] = _sanitize_nonfinite_v44(row["run"][ch])
            row["nonfinite_sensor_measurement"] = True
            row_digest = make_packet_digest(row)
        body.update(status=row["status"], attempt_class=row["attempt_class"],
                    unobserved_final_rpc_effect=row["unobserved_final_rpc_effect"],
                    checkpoint_chain_digest=canonical_digest([cp["sha256"] for cp in checkpoints]),
                    checkpoint_digest=(row.get("checkpoint") or {}).get("sha256"), row_digest=row_digest)
    return dict(body, sha256=canonical_digest(body))


class _AttemptLedgerV44(_AttemptLedgerV4):
    def __init__(self, telemetry_dir=None):
        super().__init__(telemetry_dir)
        self.journal = None
        self.blocked, self.prefixes, self.seen = set(), {}, set()
        self.infra_failures, self.startup_discards, self.pre_div_discards = Counter(), Counter(), Counter()
        self.active = None
        self.manifest_first_uid = None

    def logical_cell(self, row):
        return _logical_cell_uid_v1(self.partition, row, self.arm_labels[row["arm"]])

    def _event(self, row, event, checkpoints=()):
        return _attempt_event_v44(row, event, self.total, self.telemetry_dir, checkpoints,
                                  manifest_first_uid=self.manifest_first_uid)

    def start(self, row):
        cell = row["root_id"], row["regime"], row["arm"]
        index, previous = self.last.get(cell, (0, None))
        if self.active is not None or cell in self.blocked:
            raise ValueError("ineligible retry or exceeded v4/4 retry cap")
        uid = row.setdefault("attempt_uid", uuid4().hex)
        if (type(uid) is not str or not uid.strip() or uid in self.seen
                or row["run"].get("attempt_uid", uid) != uid or row.get("protocol_version") != _V44):
            raise ValueError("invalid, changed or duplicate v4/4 attempt identity")
        row.update(attempt_index=index + 1, previous_attempt_uid=previous, parent_attempt_uid=previous)
        row["run"]["attempt_uid"] = uid
        _bind_attempt_protocol_v4(row, {k: row[k] for k in _PROTOCOL_FIELDS_V4}, stamp=True)
        self.active = cell, uid
        self.total += 1
        if self.total == 1:
            self.manifest_first_uid = uid
        return self._event(row, "START")

    def record(self, row, checkpoints=None, *, writer=None):
        if checkpoints is None:
            raise ValueError("missing producer v4/4 checkpoints")
        cell = row["root_id"], row["regime"], row["arm"]
        if self.active != (cell, row["attempt_uid"]):
            raise ValueError("attempt FINISH without matching START")
        if row["status"] == "PASS":
            row.setdefault("attempt_class", "PASS")
            row.setdefault("unobserved_final_rpc_effect", False)
        finish = self._event(row, "FINISH", checkpoints)
        if not row["unobserved_final_rpc_effect"]:
            _validate_checkpoint_chain_v44(finish, checkpoints)
            if checkpoints[-1] != row["checkpoint"] or row["checkpoint"]["last_confirmed_frame"] != len(row["run"]["decisions"]):
                raise ValueError("mismatched final acquisition checkpoint")
            # A dispatch can arrive during telemetry publication or row hashing.
            if writer is not None and not writer._drain_complete():
                writer._invalidate_callbacks(row, "late collision callback before FINISH")
                finish = self._event(row, "FINISH", checkpoints)
        self.active = None
        self.last[cell] = row["attempt_index"], row["attempt_uid"]
        self.remember(row)
        return finish

    def remember(self, row):
        self.seen.add(row["attempt_uid"])
        cell = row["root_id"], row["regime"], row["arm"]
        budget = _RETRY_BUDGETS_V44.get((row["status"], row["attempt_class"]))
        if budget is None or row["unobserved_final_rpc_effect"]:
            self.blocked.add(cell)
            return
        counter, cap = budget
        counts = getattr(self, counter)
        counts[cell] += 1
        if counts[cell] > cap:
            # Retain the exhausted attempt's FINISH but forbid any further START.
            self.blocked.add(cell)
        elif row["status"] == "FAIL":
            # A discarded PhysX branch is never a required recovery prefix.
            self.prefixes.setdefault(cell, []).append(row["checkpoint"])

    def verify_recovery(self, row):
        cell = row["root_id"], row["regime"], row["arm"]
        for previous in self.prefixes.get(cell, ()):
            prefix = _attempt_checkpoint_v44(row["run"], previous["last_confirmed_frame"],
                                             attempt_uid=previous["attempt_uid"])
            if previous != prefix:
                raise ValueError("recovery changed failed attempt's complete physical or contact prefix")


def _registered_attempt_v43(pins):
    return (pins.get("protocol_version") in _FROZEN_PROTOCOLS
            and pins.get("registration_digest") is not None)


def _attempt_protocol_sources_v4(row):
    """A standalone startup receipt may have no run. Each recorded source needs its own stamp."""
    sources = [row]
    if "run" in row:
        sources.append({} if row["run"] is None else row["run"])
    for source in sources[:]:
        if not isinstance(source, Mapping):
            raise ValueError("invalid v4 attempt protocol source")
        for key in ("discarded_retry_attempts", "discarded_retry_metadata"):
            retries = source.get(key, ())
            if not isinstance(retries, (list, tuple)) or not all(isinstance(r, Mapping) for r in retries):
                raise ValueError("invalid v4 attempt retry metadata")
            sources.extend(retries)
    return sources


def _reject_invalidated_attempts_v44(records):
    for event in records:
        if isinstance(event, Mapping) and event.get("event_type") == "INVALIDATE":
            raise ValueError("MISSING_OR_ORPHAN_ATTEMPT: invalidated v4/4 attempt %s" % event.get("attempt_uid"))


def read_attempt_manifest_v4(path):
    """Read the separate acquisition file, never deriving a manifest from input trajectories."""
    manifest = _attempt_manifest_path_v4(path)
    if not manifest.is_file():
        raise ValueError("missing producer attempt_manifest for " + str(path))
    with manifest.open("rb") as stream:
        records = [decode_msg(line) for line in stream]
    if records and isinstance(records[0], Mapping) and records[0].get("schema") == "attempt-manifest-v4/4":
        _reject_invalidated_attempts_v44(records)
        checkpoint_path = _checkpoint_path_v44(path)
        if not checkpoint_path.is_file():
            raise ValueError("missing external v4/4 checkpoints")
        # Attach each independently read sidecar chain for raw-row reconciliation.
        # Only the ordered digest is part of the signed FINISH payload.
        finishes = [r for r in records if r.get("event_type") == "FINISH"]
        by_uid = {r["attempt_uid"]: [] for r in finishes}
        if len(records) != 2 * len(by_uid) or len(finishes) != len(by_uid):
            raise ValueError("MISSING_OR_ORPHAN_ATTEMPT")
        with checkpoint_path.open("rb") as stream:
            for line in stream:
                checkpoint = decode_msg(line)
                if not isinstance(checkpoint, Mapping) or checkpoint.get("attempt_uid") not in by_uid:
                    raise ValueError("orphan acquisition checkpoint")
                by_uid[checkpoint["attempt_uid"]].append(checkpoint)
        calibration = _calibration_history_v44(path, records[0], None)
        for finish in finishes:
            if finish.get("sha256") != canonical_digest({k: v for k, v in finish.items() if k != "sha256"}):
                raise ValueError("invalid v4/4 FINISH checkpoint commitment")
            chain = by_uid[finish["attempt_uid"]]
            _validate_checkpoint_chain_v44(finish, chain)
            finish["checkpoints"] = chain
            cell = (finish["root_id"], finish["regime"], "exogenous", finish["arm"])
            if cell in calibration:
                finish["calibration_history"] = calibration[cell]
    return records


def _event_timestamp_v44(event):
    stamp = datetime.fromisoformat(event["timestamp_utc"].replace("Z", "+00:00"))
    if stamp.tzinfo is None or stamp.utcoffset().total_seconds() != 0:
        raise ValueError("invalid v4/4 producer UTC timestamp")
    return stamp


def _verify_producer_uid_v44(uid, first, start, finish):
    """Allow a legacy pair only in a shard that started before UID binding."""
    key = "manifest_first_uid"
    if key not in first and key not in start and key not in finish:
        return
    if start.get(key) != uid or finish.get(key) != uid:
        raise ValueError("changed v4/4 producer shard")


def _manifest_pairs_v44(records):
    """The producer is sequential per shard. An interrupted pair blocks the entire chain."""
    _reject_invalidated_attempts_v44(records)
    if len(records) % 2:
        raise ValueError("MISSING_OR_ORPHAN_ATTEMPT")
    last, closed, counts = {}, set(), Counter()
    previous_finish = None
    for total, (start, finish) in enumerate(zip(records[::2], records[1::2]), 1):
        finish = dict(finish)
        chain = finish.pop("checkpoints", None)
        prior = finish.pop("calibration_history", ())
        calibration = {tuple(prior[-1]["cell"]): prior} if prior else {}
        _validate_checkpoint_chain_v44(finish, chain)
        for kind, entry in (("START", start), ("FINISH", finish)):
            body = dict(entry)
            digest = body.pop("sha256", None)
            if (body.get("event_type") != kind or body.get("schema") != "attempt-manifest-v4/4"
                    or body.get("protocol_version") != _V44 or digest != canonical_digest(body)
                    or type(body.get("total_attempts_recorded")) is not int or body["total_attempts_recorded"] != total
                    or body["telemetry_dir"] != records[0]["telemetry_dir"]):
                raise ValueError("invalid v4/4 producer event seal, order or timestamp")
        started, finished = _event_timestamp_v44(start), _event_timestamp_v44(finish)
        if started > finished or previous_finish is not None and previous_finish > started:
            raise ValueError("reversed v4/4 producer timestamps")
        previous_finish = finished
        # Older pairs lack the producer UID. Their position and directory still bind the shard.
        _verify_producer_uid_v44(records[0]["attempt_uid"], records[0], start, finish)
        uid = start["attempt_uid"]
        cell = start["root_id"], start["regime"], start["arm"]
        index, previous = last.get(cell, (0, None))
        common = (*_ATTEMPT_FIELDS_V4, *_PROTOCOL_FIELDS_V4, "cell", "parent_attempt_uid")
        if (cell in closed or type(uid) is not str or not uid.strip()
                or type(start["attempt_index"]) is not int or start["attempt_index"] != index + 1
                or start["cell"] != list(cell)
                or start["previous_attempt_uid"] != previous or start["parent_attempt_uid"] != previous
                or any(start[k] != finish[k] for k in common if k != "status")
                or finish["status"] not in ("PASS", "FAIL", "DISCARDED")
                or type(finish["unobserved_final_rpc_effect"]) is not bool
                or not finish.get("checkpoint_digest")):
            raise ValueError("broken attempt chain, missing checkpoint or ineligible retry")
        last[cell] = index + 1, uid
        budget = _RETRY_BUDGETS_V44.get((finish["status"], finish["attempt_class"]))
        if budget is None or finish["unobserved_final_rpc_effect"]:
            closed.add(cell)
        else:
            counter, cap = budget
            counts[cell, counter] += 1
            if counts[cell, counter] > cap:
                raise ValueError("exceeded v4/4 retry cap for " + counter)
        yield start, finish, chain, calibration


def _verify_attempt_fifo_v44(row):
    """Bind every delayed selection to the scenario and measured launch, including interrupted tapes."""
    from hegel_contingency.receipts import ActuationFIFOV4

    run, root = row["run"], row["root"]
    decisions, timeline = run["decisions"], run["timeline"]
    profile = root.get("criticality_profile") or {}
    delay = profile.get("actuation_delay_s", 0.)
    if type(delay) not in (int, float) or not math.isfinite(delay) or delay < 0.:
        raise ValueError("invalid registered FIFO delay")
    declarations = (record for tick in decisions for record in (tick, tick["receipt"]))
    fifo = ActuationFIFOV4.from_sources(timeline, run, row, run.get("criticality_profile") or {}, *declarations)
    launch = None
    if delay or fifo.launch is not None:
        # The queue is initialized from the ego sample before observation zero.
        launch, = (state["command"] for sample in run["snapshots"]
                   if sample["frame"] == timeline["observation_start_frame"]
                   for state in sample["actors"] if state["actor_id"] == run["actors"]["ego"])
    registered = ActuationFIFOV4.from_sources(
        dict(actuation_delay_ticks=round(delay / fixtures.DT), launch_control=launch), profile)
    if fifo != registered:
        raise ValueError("FIFO disagrees with the registered scenario or measured launch")
    fifo.verify(decisions)
    return fifo


_RESET_FIELDS_V44 = frozenset((
    "native_backend", "prior_sha256", "tree_sha256", "tree_file_sha256",
    "support_digest", "leaf_support_sha256", "wait_mode", *_TREE_AUTHORITY_FIELDS,
))


def _verify_attempt_worker_v44(row, worker_role, *, resume=False, worker_python=None):
    """Bind retained worker receipts even when the attempt never reached PASS ingestion."""
    run = row["run"]
    decisions = run["decisions"]
    # Any surviving acknowledgement or a confirmed drive RPC proves reset,
    # even when the first command never reached an observed frame.
    no_reset = not run.get("server_confirmed_rpc_timeouts") and all(
        _RESET_FIELDS_V44.isdisjoint(source) for source in (run, row))
    if no_reset and not decisions:
        return
    if sys.version_info < (3, 10):
        # Use the same isolated scorer and pins on the CARLA 3.8 launcher.
        request = dict(row=row, worker_role=worker_role, resume=resume)
        try:
            subprocess.run([worker_python or "python3.11", "-I", "-B", str(Path(__file__).resolve()),
                            "--verify-attempt-worker"], input=encode_msg(request), text=True,
                           check=True, env=worker_environment())
        except subprocess.CalledProcessError as exc:
            raise ValueError("invalid registered attempt worker reset or decision tape") from exc
        return

    from hegel_contingency.tree_promotion import OVERLAY_PROTOCOL_V4_4_SPEC

    if decisions:
        try:
            _verify_attempt_fifo_v44(row)
        except ValueError as exc:
            if row.get("attempt_class") == _PRE_DIV_CLASS_V44:
                raise ValueError("invalid pre-divergence actuation: " + str(exc)) from exc
            raise
    # Standalone physical comparisons may contain bare command pairs only.
    # A partial worker transcript must never be downgraded to such a pair.
    if (no_reset and not {"arm", "config"} & run.keys() and "sources" not in row.get("seal", {})
            and all(set(t["receipt"]) == {"u_applied", "u_selected"}
                    and "offered_trace" not in t and "worker_prefix_digest" not in t for t in decisions)):
        return
    seal = row.get("seal", {})
    backend = seal.get("native_backend")
    if "seal" not in row:
        # Standalone worker replays without a policy manifest use the scorer's backend.
        backend = _worker_native_backend_seal()
    if not isinstance(backend, dict) or run.get("native_backend") != backend:
        raise ValueError("worker native_backend disagrees with registered attempt backend")
    arm = fixtures._worker_arm_v44(run)
    if arm != row["arm"]:
        raise ValueError("worker reset arm disagrees with attempt")
    pins = OVERLAY_PROTOCOL_V4_4_SPEC["frozen_workers"]
    settings = seal.get("settings")
    # Resume has a registered plan per arm. Three distinct roles share the
    # tree arm, so resolve the role from that plan, never from the claimed reset.
    if worker_role in (None, "HEGEL_TREE"):
        worker_role = arm if arm != "HEGEL_TREE" else next(
            (role for role, plan in pins["settings"].items() if plan == settings), None)
    history_config = pins["settings"].get(worker_role)
    if (not history_config or arm != history_config["arm"]
            or run["prior_sha256"] != history_config.get("prior_sha256")
            or run["settings_digest"] != pins["settings_digest"][worker_role]):
        raise ValueError("worker reset disagrees with registered attempt role")
    _verify_v43_tree_settings(worker_role, run.get("config", {}), sealed_settings=settings)
    # Bind optional aliases and row-level copies to the verified reset. The
    # support file hash and the parsed leaf_support_digest are distinct pins.
    expected = dict(native_backend=backend, prior_sha256=run["prior_sha256"],
                    settings_digest=run["settings_digest"], wait_mode=history_config.get("wait_mode", "full_wait"))
    if arm == "HEGEL_TREE":
        expected.update(_verify_tree_reset_artifacts(pins, run), authority_mode=pins["authority_mode"],
                        leaf_support_sha256=history_config["leaf_support_sha256"])
    if any(source[key] != expected.get(key)
           for source in (run, row) for key in _RESET_FIELDS_V44.intersection(source)):
        raise ValueError("worker reset metadata disagrees with registered attempt role")
    if not decisions:
        return
    if row["status"] == "PASS" and not resume:
        # PASS gets full replay in _arm_evidence.
        prefix = None
        for tick in decisions:
            fixtures._verify_worker_identity_v44(run, tick["receipt"])
            fixtures._check_worker_prefix_v44(tick, prefix)
            if arm == "B0":
                fixtures._check_worker_prefix_v44(tick["receipt"], prefix)
            prefix = fixtures._next_worker_prefix_v44(prefix, tick["receipt"])
        return
    server = _frozen_replay_v44(arm, run["settings_digest"])
    history = fixtures._WorkerHistoryV44(arm, run["settings_digest"], history_config, replay=server.handle)
    seen, last_ns = set(), -1
    for tick in decisions:
        step = tick["observation"]
        validate_step(step, last_ns=last_ns, seen=seen)
        seen.update((p["sensor"], p["capture_ns"]) for p in step["packets"])
        last_ns = step["decision_ns"]
        try:
            fixtures._verify_retained_decision_v44(run, history, tick)
        except (AssertionError, TypeError, KeyError) as exc:
            raise ValueError("invalid retained worker trace") from exc


class _AttemptManifestV4:
    """Check the producer files before consuming the corresponding raw attempts."""

    def __init__(self, shards):
        if not isinstance(shards, (list, tuple)) or not shards:
            raise ValueError("missing producer attempt_manifest")
        if isinstance(shards[0], Mapping):
            shards = [shards]
        self.pending, self.sidecars, self.starts, self.checkpoints = {}, {}, {}, {}
        self.manifest_first_uid = {}
        self.recovery_frames = {}
        self.calibrations = {}
        revision = None
        fields = {*_ATTEMPT_FIELDS_V4, "schema", "row_digest", "total_attempts_recorded", "telemetry_dir"}
        for records in shards:
            if not isinstance(records, (list, tuple)) or not records:
                raise ValueError("empty producer attempt_manifest")
            last = {}
            amended = isinstance(records[0], Mapping) and records[0].get("schema") == "attempt-manifest-v4/4"
            if revision is not None and revision != amended:
                raise ValueError("mixed producer attempt_manifest schemas")
            revision = amended
            if amended:
                failed = {}
                for start, finish, chain, calibration in _manifest_pairs_v44(records):
                    uid = start["attempt_uid"]
                    if uid in self.pending:
                        raise ValueError("duplicate v4/4 producer attempt UID")
                    self.pending[uid], self.starts[uid], self.checkpoints[uid] = finish, start, chain
                    self.manifest_first_uid[uid] = records[0]["attempt_uid"]
                    self.calibrations[uid] = calibration
                    cell = tuple(start["cell"])
                    if finish["status"] == "FAIL":
                        failed.setdefault(cell, []).append((chain[-1]["last_confirmed_frame"], uid))
                    elif finish["status"] == "PASS" and cell in failed:
                        self.recovery_frames[uid] = sorted(failed.pop(cell), reverse=True)
            for total, entry in enumerate(() if amended else records, 1):
                body = dict(entry)
                digest = body.pop("sha256", None)
                if (body.keys() not in (fields, fields.union(_PROTOCOL_FIELDS_V4))
                        or body["schema"] != "attempt-manifest-v4/2"
                        or digest != canonical_digest(body) or type(body["total_attempts_recorded"]) is not int
                        or body["total_attempts_recorded"] != total
                        or body["telemetry_dir"] != records[0]["telemetry_dir"]):
                    raise ValueError("invalid producer attempt_manifest seal or count")
                uid = body["attempt_uid"]
                cell = body["arm"], body["root_id"], body["regime"]
                index, previous = last.get(cell, (0, None))
                if (type(uid) is not str or not uid or uid in self.pending
                        or type(body["attempt_index"]) is not int or body["attempt_index"] != index + 1
                        or body["previous_attempt_uid"] != previous):
                    raise ValueError("duplicate UID or broken producer attempt_index chain")
                last[cell] = index + 1, uid
                self.pending[uid] = body
            directory = records[0]["telemetry_dir"]
            if directory is not None:
                if type(directory) is not str or not directory or directory in self.sidecars:
                    raise ValueError("invalid or shared v4/2 telemetry directory")
                self.sidecars[directory] = _SidecarVerifierV4(Path(directory))

    def verify(self, row, row_digest, *, physical_prefix=None, recovered_prefixes=None, worker_role=None,
               resume=False, worker_python=None):
        entry = self.pending.pop(row.get("attempt_uid"), None)
        if (entry is None or entry["row_digest"] != row_digest
                or _registered_attempt_v43(row) and "registration_digest" not in entry
                or any(k in entry and (k not in row or entry[k] != row[k]) for k in _PROTOCOL_FIELDS_V4)
                or any(k not in row or row[k] != entry[k] for k in _ATTEMPT_FIELDS_V4)):
            raise ValueError("row disagrees with producer attempt_manifest")
        start = self.starts.pop(row["attempt_uid"], None)
        if (start is None) != (row.get("protocol_version") != _V44):
            raise ValueError("attempt manifest schema does not match protocol")
        if start is not None:
            checkpoint = row.get("checkpoint")
            chain = self.checkpoints.pop(row["attempt_uid"])
            _timeout_evidence_v44(row, entry)
            _verify_calibration_v44(row, self.calibrations.pop(row["attempt_uid"]))
            _verify_attempt_worker_v44(row, worker_role, resume=resume, worker_python=worker_python)
            run = row["run"]
            if row.get("attempt_class") == _PRE_DIV_CLASS_V44:
                _validate_pre_divergence_discard_v44(row, entry)
            elif row["status"] != "PASS":
                _verify_interrupted_observations_v44(row)
            if not resume and run.get("decisions"):
                # Standalone reconciliation can skip the arm scorer.
                _verify_ego_brake_frame_v44(row)
            if (not _verified_checkpoint_v44(checkpoint)
                    or checkpoint["attempt_uid"] != row["attempt_uid"]
                    or checkpoint["sha256"] != entry["checkpoint_digest"]
                    or "parent_attempt_uid" not in row or row["parent_attempt_uid"] != entry["parent_attempt_uid"]
                    or row.get("attempt_class") != entry["attempt_class"]
                    or row.get("unobserved_final_rpc_effect") is not entry["unobserved_final_rpc_effect"]
                    or row["run"].get("attempt_uid") != row["attempt_uid"]
                    or run.get("unobserved_final_rpc_effect")
                    or checkpoint != chain[-1] or checkpoint["last_confirmed_frame"] != len(run["decisions"])):
                raise ValueError("mismatched v4/4 attempt, checkpoint or prefix")
            prefix = physical_prefix if physical_prefix is not None else PhysicalPrefixV44(run)
            if (type(prefix) is not PhysicalPrefixV44 or prefix.run is not run or prefix.end != -1
                    or prefix.live or prefix.archived):
                raise ValueError("expected a fresh physical tape for checkpoint replay")
            callbacks = physical_callbacks_v44(run)
            if callbacks != checkpoint["observed_contacts"]:
                raise ValueError("inconsistent final callback evidence")
            # A timeout may fall between scheduled checkpoints. Capture those
            # exact horizons on this same independent replay of the PASS tape.
            retries = self.recovery_frames.pop(row["attempt_uid"], ()) if recovered_prefixes is not None else ()
            for recorded in chain:
                while retries and retries[-1][0] <= recorded["last_confirmed_frame"]:
                    end, failed_uid = retries.pop()
                    recovered_prefixes[failed_uid] = _attempt_checkpoint_v44(
                        run, end, prefix=prefix, callbacks=callbacks)
                expected = _attempt_checkpoint_v44(
                    run, recorded["last_confirmed_frame"], prefix=prefix, callbacks=callbacks,
                    pending=recorded.get("pending_contacts", ()))
                if recorded != expected:
                    raise ValueError("mismatched v4/4 physical checkpoint prefix")
        directory = entry["telemetry_dir"]
        if directory is not None:
            self.sidecars[directory].verify(row)
        elif "telemetry_digest" in row:
            raise ValueError("missing v4/2 telemetry sidecars")
        if start is not None:
            return start, entry

    def finish(self):
        if self.pending:
            raise ValueError("missing producer attempt_manifest rows")
        for verifier in self.sidecars.values():
            verifier.finish()


def _spawned_actor_run_v43(run):
    """Unassigned actor slots have no simulator ID and cannot participate in a contact."""
    actors = run["actors"]
    if None not in actors.values():
        return run
    return dict(run, actors={role: actor for role, actor in actors.items() if actor is not None})


def _check_follower_v4(row, cohort):
    run = row.get("run") or {}
    if (cohort not in FOLLOWER_COHORTS or row.get("follower_cohort", run.get("follower_cohort")) != cohort
            or any(source.get("follower_cohort", cohort) != cohort
                   for source in (run, run.get("timeline", {}), row.get("root", {})))):
        raise ValueError("missing or mismatched v4/2 follower cohort")
    if row.get("status") == "PASS" and row.get("regime") in REAR_DELAYS:
        profile = extract_contact_profile(_spawned_actor_run_v43(run))
        if not _follower_evidence_v43(row, profile)["follower_tracking_ok"]:
            raise ValueError("unverified_follower_tracking")


def _verify_registered_root_v44(row, expected_root):
    """Bind every attempt to the full scenario on the wire, including optional extensions."""
    if (type(row.get("root_id")) is not int or not isinstance(expected_root, Mapping)
            or make_packet_digest(row.get("root")) != make_packet_digest(expected_root)):
        raise ValueError("unregistered v4/4 attempt scenario")


def _bind_attempt_protocol_v4(row, pins, *, stamp=False):
    """Check resumed attempts on the 3.8 launcher and stamp each new acquisition."""
    if not pins:
        return
    registered = _registered_attempt_v43(pins)
    if registered and any(type(pins.get(k)) is not str or not pins[k] for k in _PROTOCOL_FIELDS_V4):
        raise ValueError("incomplete v4/3 protocol or registration pins")
    for source in _attempt_protocol_sources_v4(row):
        if any((k in source or registered and not stamp) and source.get(k) != value for k, value in pins.items()):
            raise ValueError("mismatched v4 attempt protocol or registration")
        if stamp:
            source.update(pins)
    if any(row.get("root", {}).get(k, value) != value for k, value in pins.items()):
        raise ValueError("mismatched v4 attempt root protocol or registration")


def _publish_attempt_v4(entry, stream, row, baseline, *, writer=None):
    """Flush the producer record before the trajectory. A partial write blocks resume."""
    _bind_attempt_protocol_v4(row, getattr(entry, "v4_protocol_pins", None), stamp=True)
    amended = row.get("protocol_version") == _V44
    if amended:
        chain = writer.finish(row)
        ledger = entry.attempt_ledger
        manifest_path = _attempt_manifest_path_v4(entry.out_jsonl)

    def unsafe_finish():
        return not row["unobserved_final_rpc_effect"] and not writer._drain_complete()

    def revoke(*, during_write=False):
        # Both the ledger position and the open stream may have changed by
        # the time a sensor dispatches. Target the original FINISH by digest.
        writer._invalidate_callbacks(row, "callback arrived after freeze")
        ledger.blocked.add(tuple(record["cell"]))
        invalid = {k: record[k] for k in ("schema", "attempt_uid", "cell", *_PROTOCOL_FIELDS_V4)}
        invalid.update(event_type="INVALIDATE", timestamp_utc=datetime.now(timezone.utc).isoformat(),
                       invalidated_digest=record["sha256"], status="FAIL", unobserved_final_rpc_effect=True,
                       attempt_class="UNOBSERVED_FINAL_RPC_EFFECT")
        if during_write:
            # Only the publisher owns the mutable trajectory. A callback
            # after handoff needs no access to the original tape to revoke it.
            invalid["row_digest"] = make_packet_digest(row)
        with manifest_path.open("ab") as manifest:
            _append_durable_v44(manifest, dict(invalid, sha256=canonical_digest(invalid)))

    episode = telemetry.build_episode_manifest(row)
    row.update({key: episode[key] for key in telemetry.JOIN_KEYS})
    try:
        if entry.telemetry_dir:
            if row["arm"] == "B0" and row["status"] == "PASS":
                baseline = _baseline(row["run"], final_row=row)
            row["telemetry_digest"] = _write_telemetry(
                entry.telemetry_dir, episode, row, baseline, entry.worker_python, retained=True)
    finally:
        if amended:
            record = ledger.record(row, chain, writer=writer)
            if unsafe_finish():
                writer._invalidate_callbacks(row, "callback arrived after freeze")
                ledger.blocked.add(tuple(record["cell"]))
                record = ledger._event(row, "FINISH", chain)
            try:
                _append_durable_v44(entry.attempt_stream, record)
                if unsafe_finish():
                    revoke(during_write=True)
                _append_jsonl_row(stream, row, entry.out_jsonl.suffix == ".gz")
            finally:
                # Even a failed flush may have published a complete FINISH.
                if unsafe_finish():
                    revoke(during_write=True)
                elif not row["unobserved_final_rpc_effect"]:
                    # freeze() also delivers a dispatch racing this handoff.
                    _arm_late_revocation_v44(getattr(writer, "logs", ()), revoke)
            if ledger.journal is not None:
                # A recycle must leave both the manifest and the matching row resumable.
                os.fsync(stream.fileno())
                ledger.journal.record(ledger.logical_cell(row), row["attempt_uid"], row["status"],
                                      "COMPLETE_PASS" if row["status"] == "PASS" else row["attempt_class"])
        else:
            _append_jsonl_row(entry.attempt_stream, entry.attempt_ledger.record(row), False)
            _append_jsonl_row(stream, row, entry.out_jsonl.suffix == ".gz")
    if amended and writer.watermark_violation:
        raise ValueError("invalid collision callback watermark: " + row.get("error", "late callback after freeze"))
    return baseline


def _attempt_rows_v4(paths, registration):
    """Keep every attempt, including failures before a worker reset acknowledgement.

    Match those attempts by their exact plan seal against a verified PASS.
    Both tree policies use the same worker arm, so its label alone is ambiguous.
    """
    names = {digest: name for name, digest in registration["active_seals"].items()}
    plans, pending = {}, {}
    # Interleave shards to keep only a few unmatched trajectories in memory.
    exhausted = object()
    for rows in zip_longest(*(iter_jsonl(path) for path in paths), fillvalue=exhausted):
        for row in rows:
            if row is exhausted:
                continue
            _check_follower_v4(row, registration["follower_cohort"])
            seal = row["seal"]
            if row["arm"] != seal["settings"]["arm"]:
                raise ValueError("v4 attempt arm disagrees with plan")
            plan = make_packet_digest(seal)
            if row["status"] == "PASS":
                name = names.get(_recorded_seal(row["arm"], row["run"], seal).digest())
                if name is None or plans.setdefault(plan, name) != name:
                    raise ValueError("unregistered or ambiguous v4 arm")
                for attempt in pending.pop(plan, ()):
                    yield name, attempt
            if plan in plans:
                yield plans[plan], row
            else:
                pending.setdefault(plan, []).append(row)
    # Preserve failed plans with no PASS in the signed invalid-panel inventory.
    # A worker label alone can never authorize one of these attempts.
    for plan, attempts in pending.items():
        for row in attempts:
            yield "unregistered/" + plan, row


def _v3_cohort_pins(registration, file_digest):
    """Project the registered geometry sources for the unchanged cohort adapter."""
    if isinstance(registration, (str, Path)):
        assert_no_forbidden_eval_path(registration)
        registration = decode_msg(Path(registration).read_bytes())
    if file_digest != registration["source_manifest_digests"]["certification"]:
        raise ValueError("unregistered certification file digest")
    sources = registration["cross_manifest_exclusion_evidence"]["excluded_manifest_digests"]
    pins = dict(selection=sources["dev_manifest_v2"], dev_criticality=sources["dev_criticality_v1"],
                excluded_family_uids=registration["excluded_family_uids_digest"])
    return dict(before_selection=dict(stage_specific_manifest_digests=pins))


def _v4_cohort_pins(registration, file_digest):
    """The two non-certification cohorts also pin their DEV partitions."""
    cohort = registration["downstream_cohort_pins"]
    if file_digest != cohort["cert_cohort_n120_v1"]:
        raise ValueError("unregistered v4 certification file digest")
    pins = dict(selection=cohort["unopened_confirmation"], dev_criticality=cohort["replication_sealed"],
                excluded_family_uids=registration["excluded_family_uids_digest"])
    return dict(before_selection=dict(stage_specific_manifest_digests=pins))


def _load_cohort(path, *, require_cert_manifest_sha256=None, require_cert_file_sha256=None,
                 require_cert_canonical_sha256=None, require_sampling_frame_digest=None,
                 excluded_dev_v2_sha256=None, excluded_dev_crit_v1_sha256=None,
                 discover_manifest=None, dev_criticality_manifest=None,
                 excluded_family_uids_json=None, source_cert_cohort=None, incremental_overlay=False,
                 registration_json=None):
    from hegel_contingency.canonical import canonical_digest
    from hegel_contingency.cert_cohort_adapter import load_cert_cohort_manifest

    if registration_json is not None and not incremental_overlay:
        raise ValueError("registered certification requires --incremental-overlay")
    both = require_cert_file_sha256 and require_cert_canonical_sha256
    if not (require_cert_manifest_sha256 or both):
        raise ValueError("certification requires --require-cert-manifest-sha256 or both independent pins")
    digests = excluded_dev_v2_sha256, excluded_dev_crit_v1_sha256
    if any(digests) and not all(digests):
        raise ValueError("expected both DEV exclusion pins")
    excluded = ()
    if excluded_family_uids_json is not None:
        assert_no_forbidden_eval_path(excluded_family_uids_json)
        excluded = json.loads(Path(excluded_family_uids_json).read_bytes())
        if not isinstance(excluded, list) or not all(type(s) is str and s.strip() for s in excluded):
            raise ValueError("expected an array of excluded family UIDs")
    if incremental_overlay and not (both and require_sampling_frame_digest and all(digests) and excluded):
        raise ValueError("incremental certification requires both pins, sampling frame and external DEV exclusions")
    if registration_json is not None:
        registration = registration_json
        if isinstance(registration, (str, Path)):
            assert_no_forbidden_eval_path(registration)
            registration = decode_msg(Path(registration).read_bytes())
        pins = registration.get("before_selection", {}).get("stage_specific_manifest_digests", {})
        if pins.get("excluded_family_uids") != canonical_digest(excluded):
            raise ValueError("unregistered external DEV exclusion list")
        if (pins.get("selection"), pins.get("dev_criticality")) != digests:
            raise ValueError("DEV exclusion pins differ from registered designs")
        # A digest and a list of UIDs cannot establish physical clearance.
        if dev_criticality_manifest is None:
            raise ValueError("physical DEV exclusion requires --dev-criticality-manifest")
    checks = dict(
        expected_sampling_frame_digest=require_sampling_frame_digest,
        excluded_dev_digests=digests if any(digests) else (), excluded_family_uids=excluded,
        discover_manifest=discover_manifest, dev_criticality_manifest=dev_criticality_manifest,
        expected_reserve_count=11 if incremental_overlay else None)
    source = load_cert_cohort_manifest(source_cert_cohort, **checks) if source_cert_cohort is not None else None
    manifest = load_cert_cohort_manifest(
        path, expected_sha256=require_cert_manifest_sha256, expected_file_sha256=require_cert_file_sha256,
        expected_canonical_sha256=require_cert_canonical_sha256, source_cohort=source, **checks)
    if "qc_failures" in manifest and source is None:
        raise ValueError("post-QC certification requires --source-cert-cohort")
    return manifest


def _check_manifest_digest(manifest, required):
    if required is not None and manifest["sha256"] != required.lower():
        raise ValueError("registered manifest sha256 mismatch")


def aggregate_jsonl(paths, summary_json=None, *, expected_episode_ids=None, expected_manifest=None,
                    partition="discover", regimes=None, timings=None, allow_sealed_replication=False,
                    require_cert_manifest_sha256=None, cert_allocation="joint_95", incremental_overlay=False,
                    require_manifest_sha256=None, require_cert_file_sha256=None, require_cert_canonical_sha256=None,
                    require_sampling_frame_digest=None, excluded_dev_v2_sha256=None, excluded_dev_crit_v1_sha256=None,
                    discover_manifest=None, dev_criticality_manifest=None,
                    excluded_family_uids_json=None, source_cert_cohort=None, registration_json=None,
                    confirmation_report_json=None, replication_report_json=None, protocol_version=None,
                    official_xmls=None, xodr_root=None, signing_key_file=None, follower_cohort="continuous_gap_delayed",
                    tree_json=None, leaf_support_json=None, selection_lock_json=None,
                    expected_selection_lock_digest=None, dual_dev_evidence_json=None, telemetry_dir=None,
                    expected_registration_digest=None, cumulative_journal_jsonl=None):
    """Check each timing separately against a crossed DEV panel.

    Expected IDs can be root/regime/timing strings or triples. Without a
    sealed design, require the four Discover regimes for every observed root. A v2
    design (path or verified document) also covers completely missing roots.
    """
    from hegel_contingency.certification import (
        JOINT_95_CERT_ALLOCATION, REGIMES, SEPARATE_99_95_CERT_ALLOCATION, certify_composed_policy,
    )

    stress = partition == "dev_stress"
    if stress:
        partition = "dev_criticality"
    registration = _registration_document(registration_json)
    protocol = _overlay_protocol(registration, protocol_version)
    if expected_registration_digest is not None and canonical_digest(registration) != expected_registration_digest:
        raise ValueError("v4 registration changed before aggregation")
    v3, v4 = protocol == "v3", protocol == "v4"
    if v3 or v4:
        if v3 and partition == "selection_v3":
            raise ValueError("Selection-24 requires the five-arm evaluate_overlay_selection_v3()")
        allowed = _allowed_regimes(partition, protocol)
        stages = _V4_STAGES if v4 else ("replication_sealed", "unopened_confirmation", "certification")
        if (incremental_overlay is not True or cert_allocation != "joint_95" or expected_manifest is None
                or partition not in stages
                or dual_dev_evidence_json is not None or expected_episode_ids is not None
                or timings not in (None, "exogenous", ["exogenous"], ("exogenous",))
                or regimes is not None and set(_csv(regimes, allowed) if isinstance(regimes, str) else regimes) != allowed):
            raise ValueError(protocol + " aggregation requires the full registered exogenous stage and joint_95")
        if summary_json:
            inputs = (registration_json, selection_lock_json, replication_report_json, confirmation_report_json,
                      tree_json, leaf_support_json, expected_manifest, source_cert_cohort, discover_manifest,
                      dev_criticality_manifest, excluded_family_uids_json, signing_key_file)
            if any(Path(p).resolve() == Path(summary_json).resolve() for p in inputs if isinstance(p, (str, Path))):
                raise ValueError(protocol + " summary cannot overwrite a prerequisite or manifest")
        prerequisites = dict(registration=registration if v4 else registration_json, selection_lock=selection_lock_json,
                             expected_lock_digest=expected_selection_lock_digest,
                             replication_report=replication_report_json, confirmation_report=confirmation_report_json)
        if v3:
            from hegel_contingency.overlay_screen import aggregate_overlay_v3, preflight_overlay_v3

            preflight_overlay_v3(partition, follower_cohort=follower_cohort, **prerequisites)
        else:
            preflight_stage, evaluate_stage = _v4_stage_handlers(registration)
            reg = preflight_stage(partition, follower_cohort=follower_cohort, **prerequisites)
            prerequisites["registration"] = reg
        if signing_key_file is None:
            raise ValueError(protocol + " aggregation requires --signing-key-file")
        assert_no_forbidden_eval_path(signing_key_file)
        signing_key = Path(signing_key_file).read_bytes()
        if len(signing_key) != 32:
            signing_key = signing_key.decode("ascii").strip()
    elif partition == "selection_v4":
        raise ValueError("selection_v4 requires a v4 registration")
    elif signing_key_file is not None or replication_report_json is not None or partition == "selection_v3":
        raise ValueError("Fresh Selection and replication receipts require a v3 registration")
    if partition == "selection" and (incremental_overlay or expected_manifest is None):
        raise ValueError("Selection-16 must be adjudicated across all three frozen entrants via "
                         "evaluate_overlay_selection_only()")
    if (incremental_overlay and partition in SEALED_PARTITIONS and not v4
            and (not registration_json or not selection_lock_json)):
        raise ValueError("post-Selection aggregation requires registration and a verified Selection lock")
    if partition == "certification" and incremental_overlay and not confirmation_report_json:
        raise ValueError("certification requires --confirmation-report-json")
    paths = [paths] if isinstance(paths, (str, Path)) else list(paths)
    declared, allocation = {}, {}
    is_criticality = partition in criticality.PARTITIONS
    certification = partition == "certification"
    if certification and (expected_manifest is None or isinstance(expected_manifest, dict)):
        raise ValueError("certification aggregation requires a cert cohort manifest path")
    if certification:
        allocations = {"joint_95": JOINT_95_CERT_ALLOCATION, "separate_99_95": SEPARATE_99_95_CERT_ALLOCATION}
        if cert_allocation not in allocations:
            raise ValueError("unknown certification allocation")
        allocation = allocations[cert_allocation]
    if not certification and any(value is not None for value in (
            require_cert_manifest_sha256, require_cert_file_sha256, require_cert_canonical_sha256,
            require_sampling_frame_digest, excluded_dev_v2_sha256, excluded_dev_crit_v1_sha256,
            discover_manifest, dev_criticality_manifest, excluded_family_uids_json, source_cert_cohort,
            confirmation_report_json)):
        raise ValueError("certification digest or input outside certification partition")
    if require_manifest_sha256 and expected_manifest is None:
        raise ValueError("manifest pin without a manifest")
    if is_criticality:
        criticality.assert_partition_allowed(partition, allow_sealed_replication=allow_sealed_replication)
        if expected_manifest is None:
            raise ValueError("criticality aggregation requires a sealed manifest")
    if expected_manifest is not None:
        if (v3 or v4) and not certification:
            from hegel_contingency.overlay_screen import read_document

            manifest = read_document(expected_manifest)
        elif isinstance(expected_manifest, dict):
            manifest = (criticality if is_criticality else dev2)._verify(expected_manifest)
        else:
            if summary_json and any(Path(p).resolve() == Path(summary_json).resolve()
                                    for p in (expected_manifest, source_cert_cohort) if p is not None):
                raise ValueError("summary cannot overwrite the expected manifest")
            if certification:
                manifest = _load_cohort(
                    expected_manifest, require_cert_manifest_sha256=require_cert_manifest_sha256,
                    require_cert_file_sha256=require_cert_file_sha256,
                    require_cert_canonical_sha256=require_cert_canonical_sha256,
                    require_sampling_frame_digest=require_sampling_frame_digest,
                    excluded_dev_v2_sha256=excluded_dev_v2_sha256, excluded_dev_crit_v1_sha256=excluded_dev_crit_v1_sha256,
                    discover_manifest=discover_manifest, dev_criticality_manifest=dev_criticality_manifest,
                    excluded_family_uids_json=excluded_family_uids_json, source_cert_cohort=source_cert_cohort,
                    incremental_overlay=incremental_overlay,
                    registration_json=(_v3_cohort_pins(registration_json, require_cert_file_sha256) if v3 else
                                       _v4_cohort_pins(reg, require_cert_file_sha256) if v4 else registration_json))
            else:
                manifest = (criticality.load_manifest_criticality_v1(expected_manifest) if is_criticality
                            else dev2.load_manifest_v2(expected_manifest))
        if is_criticality:
            _verify_dev_stress_manifest(manifest, required=stress)
        _check_manifest_digest(manifest, require_manifest_sha256)
        if v4:
            xodrs = None
            if partition == "selection_v4":
                _selection_v4_root_ids(manifest)
                if xodr_root:
                    xodrs = {town: str(_xodr_path(xodr_root, town)) for town in manifest["opendrive_sha256_by_town"]}
            manifests = [read_attempt_manifest_v4(p) for p in paths]
            if telemetry_dir and (len(manifests) != 1 or not manifests[0]
                                  or manifests[0][0].get("telemetry_dir") != str(Path(telemetry_dir).resolve())):
                raise ValueError("supplied telemetry directory disagrees with producer attempt_manifest")
            inputs = paths + [_attempt_manifest_path_v4(p) for p in paths]
            if reg.get("schema") == _EMPIRICAL_SCHEMA:
                journals = ([Path(cumulative_journal_jsonl)] if cumulative_journal_jsonl else
                            [_cumulative_journal_path_v1(SimpleNamespace(out_jsonl=p)) for p in paths])
                inputs.extend(journals)
                prerequisites["cumulative_journal"] = (row for path in journals for row in iter_jsonl(path))
            summary = evaluate_stage(
                partition, manifest, _attempt_rows_v4(paths, reg), **prerequisites,
                attempt_manifest=manifests, signing_key=signing_key, official_xmls=official_xmls or None,
                xodr_by_town=xodrs)
            if reg["protocol_version"] in (_V44, _EMPIRICAL_VERSION):
                inputs.extend(_checkpoint_path_v44(p) for p in paths)
                inputs.extend(_calibration_path_v44(p) for p in paths)
            inputs.extend(Path(shard[0]["telemetry_dir"]) / name for shard in manifests
                          if shard and shard[0].get("telemetry_dir") for name in SIDECARS)
            return _write_summary(summary, summary_json, inputs)
        if v3:
            summary = aggregate_overlay_v3(paths, manifest, partition, **prerequisites,
                                           tree_and_support_paths=(tree_json, leaf_support_json),
                                           official_xmls=official_xmls, signing_key=signing_key)
            return _write_summary(summary, summary_json, paths)
        declared = {str(r["root_id"]): r for r in _partition_roots(manifest, partition)}
        if not declared:
            raise ValueError("empty DEV partition: " + partition)

        def check_root(row):
            root = declared.get(str(row["root_id"]))
            if (root is None or row["root"] != root or row["mechanism"] != root["mechanism"]
                    or row.get("regime") not in ALLOWED_REGIMES[partition]
                    or row["run"].get("source_manifest_digest") != manifest["sha256"]):
                raise ValueError("episode outside expected manifest partition")
    else:
        if partition != "discover":
            raise ValueError("aggregation outside Discover requires a manifest")

        def check_root(row):
            # Legacy DEV12 rows may be unlabelled. Reject any conflicting
            # partition stamp before inspecting contacts, metrics or traces.
            if (row.get("regime") not in ALLOWED_REGIMES["discover"]
                    or any(record.get("partition") not in (None, "discover")
                           for record in (row, row.get("root", {}), row.get("run", {})))):
                raise ValueError("episode outside manifest-free Discover partition or allowed regimes")

    if incremental_overlay:
        from hegel_contingency.overlay_screen import (
            aggregate_overlay, attempt_report, validate_dual_dev_evidence, validate_overlay_registration,
        )

        if not declared or cert_allocation != "joint_95":
            raise ValueError("incremental overlay requires a registered manifest and joint_95")
        if dual_dev_evidence_json is not None:
            validate_dual_dev_evidence(dual_dev_evidence_json, validate_overlay_registration(registration_json),
                                       selection_manifest=manifest if partition in dev2.PARTITIONS else discover_manifest)
        if (timings and timings not in ("exogenous", ["exogenous"], ("exogenous",))
                or regimes and set(regimes.split(",") if isinstance(regimes, str) else regimes)
                != ALLOWED_REGIMES[partition]):
            raise ValueError("incremental overlay requires the full exogenous stage")
        attempts = []
        try:
            summary = aggregate_overlay(
                paths, manifest, partition, registration=registration_json, confirmation_report=confirmation_report_json,
                selection_lock=selection_lock_json, expected_lock_digest=expected_selection_lock_digest,
                tree_and_support_paths=(tree_json, leaf_support_json), attempt_audit=attempts)
        except ValueError as exc:
            if partition != "unopened_confirmation":
                raise
            summary = dict(status="STOP_INVALID_PANEL", automatic_stage3=False, error=str(exc),
                           **attempt_report(attempts))
        return _write_summary(summary, summary_json, paths)

    raw_harms, attempts = [], []
    panels, seals, parity, failed = _load_panels(paths, raw_harms=raw_harms, on_row=check_root, attempt_audit=attempts,
                                               allow_sealed_replication=allow_sealed_replication,
                                               allow_certification=certification,
                                               require_decision_frames=partition in SEALED_PARTITIONS,
                                               legacy_partition=partition)
    limits = {r: .05 for r in REGIMES}
    cells, timings = _expected_cells(panels, declared, expected_episode_ids, regimes, timings)
    # Freeze B5 rescues before considering candidate coverage, separately for
    # each clock. Retain the regime to keep the marginal denominators fixed too.
    panel_b5_rescues = {timing: [k for k, p in panels.items()
                                if k[2] == timing and "B0" in p and "B5" in p
                                and _paired_outcome(k, p, "B5").b5_rescued]
                        for timing in timings}
    summary = dict(scope="Certification cohort, native B0 comparisons only" if certification else "DEV engineering only",
                   git_shas={arm: seal.code_commit for arm, seal in seals.items()},
                   failed_runs=failed, all_attempt_records=attempts,
                   prior_contact_attempts=[a for a in attempts if a["prior_contact"]],
                   raw_contact_harms=raw_harms, raw_contact_count=len(raw_harms),
                   delta_by_regime=limits, primary_timing=timings[0],
                   arms={}, parity=parity,
                   conflicts=[] if partition in SEALED_PARTITIONS else _conflict_groups(panels, set(seals) - {"B5"}))
    if certification:
        summary.update(cert_allocation=cert_allocation, cert_confidences=allocation)
    if failed:
        print("Incomplete runs without a successful retry:", len(failed), file=sys.stderr)
    print("Arm         Timing      Pairs Missing Wins Losses Retained/B5   Harm UCB")
    for arm in sorted(set(seals) - {"B0"}):
        reports, outcomes, missing, uncredited = {}, [], [], []
        burden = {}
        for timing in timings:
            rows, absent = [], []
            for root, regime in cells:
                key = root, regime, timing
                panel = panels.get(key, {})
                needed = sorted({"B0", "B5", arm} - panel.keys())
                if needed:
                    absent.append(dict(episode_id="/".join(key), missing=needed))
                    continue
                pair = _paired_outcome(key, panel, arm)
                outcomes.append(asdict(pair))
                if "motion" in panel["B0"] and pair.coupling.coupled_through_divergence:
                    burden[pair.episode_id] = _benign_burden(panel["B0"]["motion"], panel[arm]["motion"])
                # Preserve the raw pair. Credit only B0 contacts with executed
                # scripts, retaining all other trials in harm/exposure denominators.
                if pair.win and not panel["B0"]["rescue_eligible"]:
                    uncredited.append(pair.episode_id)
                rows.append(pair)
            verdict = certify_composed_policy(seals[arm], rows, delta_by_regime=limits,
                                              min_b5_retention=.70, coupling_guaranteed_by_design=False,
                                              **allocation)
            report = reports[timing] = asdict(verdict)
            rescues = panel_b5_rescues[timing]
            replicated = sum(r.retained_b5_rescues for r in verdict.regime_reports.values())
            ratio = replicated / len(rescues) if rescues else 0.
            failed_gates = list(verdict.failed_gates)
            if absent:
                failed_gates.append("panel_incomplete")
            if rescues:
                failed_gates = [g for g in failed_gates if g != "no_b5_rescues"]
                if ratio < .70 and "b5_retention" not in failed_gates:
                    failed_gates.append("b5_retention")
            for regime, stats in report["regime_reports"].items():
                count = stats["b5_rescues"] = sum(k[1] == regime for k in rescues)
                gate = regime + ":b5_retention"
                if count and stats["retained_b5_rescues"] / count < .70 and gate not in failed_gates:
                    failed_gates.append(gate)
            report.update(panel_complete=not absent, panel_b5_rescues=len(rescues),
                          b5_retention=ratio, approved=verdict.approved and not failed_gates,
                          failed_gates=failed_gates)
            missing.extend(absent)
            stats = verdict.regime_reports.values()
            retained = "%d/%d" % (replicated, len(rescues))
            print("%-11s %-10s %6d %7d %4d %6d %11s %10.4f" % (
                arm, timing, len(rows), len(absent), sum(r.candidate_rescues for r in stats),
                sum(len(r.newly_lost) for r in stats), retained, verdict.exposure_bound.ucb_harm))
        summary["arms"][arm] = dict(pairs=outcomes, missing_pairs=missing,
                                    benign_burden=burden,
                                    uncredited_noncontact_or_suppressed=uncredited,
                                    certification=reports[timings[0]], by_timing=reports)
    return _write_summary(summary, summary_json, paths, legacy=True)


def _write_summary(summary, summary_json, paths, *, legacy=False):
    # Legacy native reports contain sets of strings. Overlay reports are JSON-native.
    data = json.dumps(summary, default=sorted if legacy else None, allow_nan=False, sort_keys=True, indent=2)
    if summary_json is not None:
        dest = Path(summary_json)
        assert_no_forbidden_eval_path(dest)
        if dest.resolve() in {Path(p).resolve() for p in paths}:
            raise ValueError("summary cannot overwrite an input shard")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(data + "\n", encoding="utf-8")
    return json.loads(data)


# LIVE MATRIX

TOWNS = ("Town06", "Town11", "Town12", "Town13", "Town15")
LARGEMAP_TOWNS = ("Town11", "Town12", "Town13")
PRIOR_ARMS = ("B4a", "B4b", "B4c", "G1", "G4", "G6", "Bforward", "HEGEL_TREE")
REAR_DELAYS = {"R": 1.3, "E_R": 1.3, "T": 1.45}
_REAR_STOP_SPEED_MPS = .1
_REAR_MAX_ACCEL_MPS2 = 2.
_REAR_TRACKING_MAX_SPEED_ERR = .5
_REAR_PREBRAKE_MAX_SPEED_ERR = .2
FOLLOWER_COHORTS = ("irreversible_legacy", "continuous_gap_delayed", "late_attentive",
                    "nonresponsive")
V4_ARMS = ("B0_emg", "HEGEL_TREE", "B3_fixture_rule", "Bsim_fixture", "Bretrieval_fixture")
MECHANISMS = ("occ_ped_dart", "adj_cut_in", "lead_hard_brake", "occ_cross_emerg")
DEFAULT_ARMS = "B0,B1,B1+,B2,B3,B4a,B4b,B4c,B5,G0,G1,G2,G3,G4,G5,G6"
MATRIX_ARMS = tuple((DEFAULT_ARMS + ",Bsim,Bforward,Bretrieval").split(",")) + V4_ARMS
V5_SWITCH_ARMS = {
    "enable_track_memory": ("B0_emg", "B5", "G6", "HEGEL_TREE"),
    "enable_v5_hidden_physics": ("HEGEL_TREE",),
    "enable_v5_locus_latch": ("HEGEL_TREE",),
    "enable_v5_unified_initiation": ("HEGEL_TREE",),
    **dict.fromkeys(_V52_OPT_INS, ("HEGEL_TREE",)),
}
DEFAULT_REGIMES = "E,N,R,E_R,T"
VERSIONED_SELECTIONS = ("selection_v3", "selection_v4")
_V4_STAGES = ("selection_v4", "replication_sealed", "unopened_confirmation", "certification")
SEALED_PARTITIONS = frozenset({"selection", *VERSIONED_SELECTIONS, "replication_sealed", "unopened_confirmation",
                               "certification"})
# The legacy v2 API enumerates only the four historical stages.
SEALED_STAGES = tuple(sorted(SEALED_PARTITIONS.difference(VERSIONED_SELECTIONS)))
V3_DEFAULT_FOLLOWER = "continuous_gap_delayed"
ALLOWED_REGIMES = {
    "discover": frozenset({"E", "N", "R", "E_R"}),
    "dev_criticality": frozenset({"E", "N", "R", "E_R"}),
    "selection": frozenset({"E", "N", "R", "E_R"}),
    "replication_sealed": frozenset({"E", "N", "R", "E_R"}),
    "unopened_confirmation": frozenset({"E", "N", "R", "E_R", "T"}),
    "certification": frozenset({"E", "N", "R", "E_R", "T"}),
}
WORKER_SCRIPT = SRC / "hegel_contingency" / "contingency_arms.py"
_REUSE_REFERENCE = {"B0_emg": "B0", "B5": "B0", "HEGEL_TREE": "B0_emg"}
MAX_T0_RETRIES = int(os.environ.get("HC_MAX_T0_RETRIES", "10"))
if MAX_T0_RETRIES < 1:
    raise ValueError("HC_MAX_T0_RETRIES must be positive")


class _PhysXT0Mismatch(RuntimeError):
    pass


def parse_roots(spec, count=12):
    """Accept an inclusive range (0-5), half-open slice (0:6) or index list."""
    result = []
    for part in spec.split(","):
        if ":" in part:
            fields = [int(x) if x else None for x in part.split(":")]
            values = range(count)[slice(*fields)]
        elif "-" in part:
            start, end = map(int, part.split("-"))
            values = range(start, end + 1)
        else:
            values = [int(part)]
        if not values or any(i not in range(count) or i in result for i in values):
            raise ValueError("expected distinct root IDs in 0-%d" % (count - 1))
        result.extend(values)
    return result


def _selection_v4_root_ids(manifest, spec=None):
    """Translate --roots positions exactly once, before opening a shard or connecting to CARLA."""
    from hegel_contingency.selection_v4 import verify_sparse_root_bijection_v4

    positions = parse_roots(spec or ":", len(manifest["scenarios"]))
    return verify_sparse_root_bijection_v4(manifest, selected_positions=positions)


def _idle(world):
    fixtures.check(not world.get_settings().synchronous_mode, "expected an idle async server")
    fixtures.check(not any(actor.type_id.startswith(("vehicle.", "walker.", "sensor.", "controller."))
                           for actor in world.get_actors()), "map change requires an idle server")


def _load_town(client, town, *, fresh=False, no_rendering=False):
    current = client.get_world()
    _idle(current)
    if no_rendering:
        st = current.get_settings()
        st.synchronous_mode = False
        if isinstance(getattr(st, "no_rendering_mode", None), bool):
            st.no_rendering_mode = True
            current.apply_settings(st)
    same_town = Path(current.get_map().name).name == town
    if same_town and not fresh:
        return current
    if no_rendering:
        try:
            current = client.reload_world(False) if same_town else client.load_world(town, reset_settings=False)
        except TypeError:
            current = client.load_world(town)
    else:
        current = client.reload_world(True) if same_town else client.load_world(town)
    for _ in range(20):
        if Path(current.get_map().name).name == town:
            break
        time.sleep(.25)
        current = client.get_world()
    else:
        fixtures.check(Path(current.get_map().name).name == town, "unexpected discovery map")
    if no_rendering:
        st = current.get_settings()
        if getattr(st, "no_rendering_mode", None) is False:
            st.no_rendering_mode = True
            current.apply_settings(st)
    return current


def _load_rollout_town(client, town, args):
    if getattr(args, "no_rendering_rollout", False):
        return _load_town(client, town, fresh=True, no_rendering=True)
    return _load_town(client, town, fresh=True)


def _stabilize_largemap_origin(api, world, root, args):
    """Visit both ends before freezing t=0 so a late origin rebase cannot change the spawn."""
    if (root.get("town") not in LARGEMAP_TOWNS or not hasattr(world, "get_blueprint_library")
            or not hasattr(world, "try_spawn_actor") or not hasattr(world, "get_settings")):
        return
    upstream = root.get("upstream_extension", {})
    route = list(upstream.get("route", ())) + list(root.get("route", ()))
    rots = list(upstream.get("rotations", ())) + list(root.get("rotations", ()))
    if not route or not rots:
        return
    prev = world.get_settings()
    settings = world.get_settings()
    if settings is prev:
        settings = copy.copy(prev)
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = fixtures.DT
    if (getattr(args, "no_rendering_rollout", False)
            and isinstance(getattr(settings, "no_rendering_mode", None), bool)):
        settings.no_rendering_mode = True
    if isinstance(getattr(settings, "spectator_as_ego", None), bool):
        settings.spectator_as_ego = False
    try:
        world.apply_settings(settings)
        library = world.get_blueprint_library()
        try:
            bp = library.find(fixtures.SEDAN)
        except (LookupError, RuntimeError):
            bp = None
        if bp is None:
            bp = library.filter("vehicle.*")[0]
        if hasattr(bp, "has_attribute") and bp.has_attribute("role_name"):
            bp.set_attribute("role_name", "hero")
        for idx in (0, -1):
            x, y, z = route[idx]
            pitch, yaw, roll = rots[idx]
            actor = world.try_spawn_actor(bp, api.Transform(
                api.Location(x=float(x), y=float(y), z=float(z) + .5),
                api.Rotation(pitch=float(pitch), yaw=float(yaw), roll=float(roll))))
            if actor is not None:
                try:
                    for _ in range(3):
                        world.tick()
                finally:
                    actor.destroy()
                    world.tick()
    finally:
        world.apply_settings(prev)


def _straight_candidates(road_map, extension_points=0):
    """Use the F01-F08 45 m rear + 80 m front geometry and rank paved lanes first."""
    for start in road_map.generate_waypoints(5.):
        origin = start.transform
        if extension_points and (start.lane_width < 2.8 or
                                 abs(fixtures.angle_delta(origin.rotation.pitch, 0.)) > 2.):
            continue
        heading = origin.rotation.yaw
        path = [start]
        drift = 0.
        for i in range(1, 26 + extension_points):
            choices = path[-1].next(5.)
            if not choices:
                break
            wp = min(choices, key=lambda w: (abs(fixtures.angle_delta(w.transform.rotation.yaw, heading)),
                                              w.road_id, w.lane_id, w.s))
            tf = wp.transform
            along, across = fixtures.project(origin, tf.location)
            drift = max(drift, abs(across))
            if (drift > .45 or abs(along - i * 5.) > .5 or wp.lane_width < 2.8
                    or abs(fixtures.angle_delta(tf.rotation.pitch, 0.)) > 2.
                    or abs(fixtures.angle_delta(tf.rotation.yaw, heading)) > 1.5):
                break
            path.append(wp)
        if len(path) != 26 + extension_points:
            continue
        reference = path[extension_points:]
        for sign in (-1, 1):
            offsets = {}
            for i in range(12, 19):
                wp = reference[i]
                adj = wp.get_right_lane() if sign > 0 else wp.get_left_lane()
                if adj and str(adj.lane_type).lower() == "driving" and adj.lane_width >= 2.8:
                    _, y = fixtures.project(wp.transform, adj.transform.location)
                    if 2.9 <= y * sign <= 4.5:
                        offsets[i] = y
            # Require a continuous paved neighbour from 20 to 40 m, including
            # both the van and the emerging actor's full initial footprints.
            if not all(i in offsets for i in range(13, 18)):
                continue
            paved = len(offsets)
            score = (-paved, sum(w.is_junction for w in reference[8:19]),
                     sum(w.is_junction for w in path), drift,
                     start.road_id, start.lane_id, start.s, sign)
            yield score, path, sign, offsets


def _v2_candidates(road_map, extension_points):
    """Keep all candidates until the connected components have been formed."""
    def geometry(path):
        return dict(route=[fixtures.xyz(w.transform.location) for w in path],
                    rotations=[(r.pitch, r.yaw, r.roll) for r in (w.transform.rotation for w in path)],
                    lane_widths=[w.lane_width for w in path], road_ids=[w.road_id for w in path])

    candidates = _straight_candidates(road_map, extension_points)
    for _, path, sign, offsets in sorted(candidates, key=lambda item: item[0]):
        row = geometry(path[extension_points:])
        if extension_points:
            row["upstream_extension"] = geometry(path[:extension_points])
        yield dict(row, sign=sign, adjacent_m=offsets[15], emergence_m=offsets[16])


def _require_registered_manifest(partition, path):
    if partition in SEALED_PARTITIONS and (not path or not Path(path).is_file()):
        raise ValueError("sealed stage requires an existing registered manifest; auto-generation is disabled")


def _v2_manifest(args, client):
    path = args.manifest_v2
    _require_registered_manifest(getattr(args, "partition", None), path)
    if getattr(args, "partition", None) in SEALED_PARTITIONS and not getattr(args, "registration_json", None):
        raise ValueError("sealed collection requires --registration-json")
    smoke = {}
    for shard in args.smoke_jsonl:
        for row in iter_jsonl(shard):
            root = row["root"]
            smoke[make_packet_digest(root)] = root
    if path and path.exists():
        manifest = dev2.load_manifest_v2(path, official_xmls=args.official_xmls)
        exposed = dev2.overlapping_smoke_corridors(manifest["corridors"], smoke.values())
        if any(row["partition"] != "discover" for row in exposed):
            raise ValueError("sealed design contains a smoke family outside discover")
        if args.prehistory_s and args.prehistory_s != manifest["prehistory_s"]:
            raise ValueError("prehistory disagrees with sealed manifest")
        return manifest
    seconds = args.prehistory_s or 3.5
    towns = dev2.TOWNS if args.towns == TOWNS else args.towns
    if not set(towns).issubset(dev2.TOWNS) or len(set(towns)) != len(towns):
        raise ValueError("expected distinct DEV v2 towns")
    maps = ((town, _xodr_map(args.xodr_root, town) if args.xodr_root else
             _load_town(client, town).get_map()) for town in towns)
    corridors = dev2.discover_corridors(maps, args.official_xmls, candidate_fn=_v2_candidates,
                                        prehistory_s=seconds, pre_inspected_smoke=smoke.values())
    manifest = dev2.build_manifest_v2(corridors, prehistory_s=seconds)
    if path:
        dev2.save_manifest_v2(path, manifest)
    return manifest


def _partition_roots(manifest, partition):
    corridors = {c["corridor_uid"]: c for c in manifest["corridors"]}
    return [dict(corridors[s["corridor_uid"]], **s, source_manifest_digest=manifest["sha256"])
            for s in manifest["scenarios"] if s["partition"] == partition]


def dev_stress_manifest_pin(manifest):
    """Pin the actual matrix inputs, including profiles, mechanisms and local root order."""
    criticality._verify(manifest)
    roots = _partition_roots(manifest, "dev_criticality")
    if ((manifest["n_dev"], manifest["n_replication"]) != (18, 0)
            or [r["root_id"] for r in roots] != list(range(72))):
        raise ValueError("expected the 18-family DEV-only stress design")
    assignments = {str(r["root_id"]): r for r in roots}
    return dict(sha256=manifest["sha256"], scenario_sha256=manifest["scenario_sha256"],
                assignment_map_digest=canonical_digest(assignments),
                root_families_digest=canonical_digest({k: r["family_uid"] for k, r in assignments.items()}))


def _check_dev_stress_pin(pin):
    from hegel_contingency.tree_promotion import OVERLAY_PROTOCOL_V4_2_SPEC

    if pin != OVERLAY_PROTOCOL_V4_2_SPEC["dev_stress_manifest_pin"]:
        raise ValueError("wrong DEV-Stress manifest or assignment map")


def _verify_dev_stress_manifest(manifest, *, required=False, worker_python=None):
    """The dev_criticality alias cannot bypass any of the four production pins."""
    if not required and (manifest.get("n_dev"), manifest.get("n_replication")) != (18, 0):
        return
    pin = dev_stress_manifest_pin(manifest)
    if sys.version_info >= (3, 10):
        return _check_dev_stress_pin(pin)
    # tree_promotion uses 3.10 dataclasses. Consult its sole authoritative
    # protocol definition in the same isolated interpreter used for preflight.
    subprocess.run([worker_python or "python3.11", "-I", "-B", str(Path(__file__).resolve()),
                    "--verify-dev-stress-pin"], input=encode_msg(pin), check=True, text=True, env=worker_environment())


def _check_corridor(firewall, town, route, rotations):
    """Check the centreline and both outer edges, including on cache hits."""
    receipt = firewall.assert_dev_segment_allowed(town, [p[:2] for p in route])
    for edge in (-6., 6.):
        firewall.assert_dev_segment_allowed(town, [
            (x - edge * math.sin(math.radians(yaw)), y + edge * math.cos(math.radians(yaw)))
            for (x, y, _), (_, yaw, _) in zip(route, rotations)])
    return receipt


def _overlaps(town, route, chosen):
    # The extra 5 m covers interpolation on both sampled centrelines.
    return any(math.hypot(x - a, y - b) < 25. for other in chosen if other["town"] == town
               for x, y, _ in route for a, b, _ in other["route"])


def _town_corridors(road_map, town, firewall):
    chosen = []
    for _, path, sign, offsets in sorted(_straight_candidates(road_map), key=lambda item: item[0]):
        route = [fixtures.xyz(w.transform.location) for w in path]
        if _overlaps(town, route, chosen):
            continue
        rotations = [(r.pitch, r.yaw, r.roll) for r in (w.transform.rotation for w in path)]
        try:
            # Cheap single-point rejection for densely covered official towns.
            firewall.assert_dev_segment_allowed(town, [route[9][:2]])
            receipt = _check_corridor(firewall, town, route, rotations)
        except ValueError as exc:
            if not str(exc).startswith("FIREWALL_VIOLATION:"):
                raise
            continue
        # Keep data only. A CARLA waypoint must never outlive its source map.
        chosen.append(dict(town=town, route=route, sign=sign, firewall=receipt,
                           rotations=rotations,
                           lane_widths=[wp.lane_width for wp in path],
                           adjacent_m=offsets[15], emergence_m=offsets[16]))
        if len(chosen) == 12:
            break
    return chosen


def _xodr_path(directory, town):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", town):
        raise ValueError("invalid OpenDRIVE town")
    # AdditionalMaps installs some towns under their own OpenDrive subdirectory.
    paths = list(Path(directory).rglob(town + ".xodr"))
    if not paths and town.endswith("_Opt"):
        paths = list(Path(directory).rglob(town[:-4] + ".xodr"))
    if len(paths) != 1:
        raise ValueError("expected exactly one OpenDRIVE map for %s under %s" % (town, directory))
    assert_no_forbidden_eval_path(paths[0])
    return paths[0]


def _xodr_map(directory, town):
    import carla

    return carla.Map(town, _xodr_path(directory, town).read_text(encoding="utf-8"))


def _cached_roots(path, towns, firewall):
    data = decode_msg(path.read_text(encoding="utf-8"))
    digest = data.pop("sha256", None)
    if (digest != make_packet_digest(data) or data.get("schema") != "dev12-roots/1"
            or data.get("towns") != list(towns)):
        raise ValueError("invalid roots cache seal or town selection")
    roots = data.get("roots")
    if not isinstance(roots, list) or len(roots) != 12:
        raise ValueError("expected 12 cached roots")
    for i, root in enumerate(roots):
        if (not isinstance(root, dict) or root.get("root_id") != i or root.get("town") not in towns
                or root.get("mechanism") != MECHANISMS[i % len(MECHANISMS)]
                or root.get("sign") not in (-1, 1)
                or any(len(root.get(k, ())) != 26 for k in ("route", "rotations", "lane_widths"))):
            raise ValueError("malformed cached root %d" % i)
        for k in ("route", "rotations"):
            root[k] = [tuple(p) for p in root[k]]
        receipt = _check_corridor(firewall, root["town"], root["route"], root["rotations"])
        if receipt != root.get("firewall"):
            raise ValueError("cached root firewall receipt changed")
        if _overlaps(root["town"], root["route"], roots[:i]):
            raise ValueError("overlapping cached corridors")
    if len({r["town"] for r in roots}) < 2:
        raise ValueError("expected cached roots across multiple towns")
    return roots


def _save_roots(path, towns, roots):
    data = dict(schema="dev12-roots/1", towns=list(towns), roots=roots)
    _write_sealed_json(path, data)


def _write_sealed_json(path, data):
    data["sha256"] = make_packet_digest(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            stream.write(encode_msg(data).encode("utf-8"))
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


TRIGGER_CACHE_SCHEMA = "corridor-triggers-cache/1"


def _corridor_cache_key(root):
    return root["town"], str(root.get("corridor_uid", root.get("root_id")))


def _corridor_geometry_digest(root):
    return make_packet_digest(dict(town=root["town"], sign=root["sign"], route=root["route"],
                                   upstream_route=root.get("upstream_extension", {}).get("route", [])))


def _validate_trigger_entry(key, entry):
    if (not isinstance(entry, dict) or not isinstance(entry.get("town"), str) or not entry["town"]
            or not isinstance(entry.get("corridor_uid"), str) or not entry["corridor_uid"]
            or key != entry["town"] + ":" + entry["corridor_uid"]
            or type(entry.get("sign")) is not int or entry["sign"] not in (-1, 1)
            or not isinstance(entry.get("geometry_digest"), str)
            or not re.fullmatch("[0-9a-f]{64}", entry["geometry_digest"])
            or not isinstance(entry.get("triggers"), list)):
        raise ValueError("invalid corridor trigger entry for " + key)
    for trigger in entry["triggers"]:
        if (not isinstance(trigger, dict) or not isinstance(trigger.get("point"), list)
                or len(trigger["point"]) != 3
                or any(type(v) not in (int, float) for v in
                       (*trigger["point"], trigger.get("camera_dist_m"), trigger.get("rendered_depth_m")))):
            raise ValueError("invalid transparent trigger for " + key)


def _load_corridor_triggers_cache(path):
    assert_no_forbidden_eval_path(path)
    data = decode_msg(Path(path).read_bytes())
    digest = data.pop("sha256", None)
    if data.get("schema") != TRIGGER_CACHE_SCHEMA or digest != make_packet_digest(data):
        raise ValueError("invalid corridor triggers cache schema or seal")
    provenance = data.get("provenance")
    if (not isinstance(data.get("entries"), dict) or not isinstance(provenance, dict)
            or type(provenance.get("source_count")) is not int or provenance["source_count"] < 0
            or not isinstance(provenance.get("carla_versions"), list)):
        raise ValueError("invalid corridor triggers cache structure")
    entries = {}
    for key, entry in data["entries"].items():
        _validate_trigger_entry(key, entry)
        entries[_corridor_cache_key(entry)] = entry
    return entries


def _export_corridor_triggers_cache(paths, output):
    assert_no_forbidden_eval_path(output)
    entries, versions, count = {}, [], 0
    for path in paths:
        for row in iter_jsonl(path):
            run = row.get("run", {})
            if row.get("status") != "PASS" or "verified_transparent_triggers" not in run:
                continue
            root = row["root"]
            town, uid = _corridor_cache_key(root)
            key = town + ":" + uid
            entry = dict(town=town, corridor_uid=uid, sign=root["sign"],
                         geometry_digest=_corridor_geometry_digest(root),
                         triggers=run["verified_transparent_triggers"])
            _validate_trigger_entry(key, entry)
            if key in entries and encode_msg(entries[key]) != encode_msg(entry):
                raise ValueError("conflicting corridor geometry or triggers for " + key)
            entries[key] = entry
            if "versions" in run and run["versions"] not in versions:
                versions.append(run["versions"])
            count += 1
    _write_sealed_json(output, dict(schema=TRIGGER_CACHE_SCHEMA, entries=entries,
                                    provenance=dict(carla_versions=versions, source_count=count)))


def discover_firewalled_dev12_roots(client, official_xmls, towns=TOWNS, *, xodr_root=None,
                                    roots_cache=None):
    """Rank independently of arm, requested shard, outcomes and worker state."""
    firewall = OfficialFirewall(official_xmls, min_clearance_m=150.)
    if (not towns or any(not re.fullmatch(r"Town\d+(?:HD)?(?:_Opt)?", t) for t in towns)
            or len({normalize_town(t) for t in towns}) != len(towns)):
        raise ValueError("expected distinct CARLA town names")
    if xodr_root is not None:
        assert_no_forbidden_eval_path(xodr_root)
    if roots_cache is not None:
        assert_no_forbidden_eval_path(roots_cache)
        roots_cache = Path(roots_cache)
        if roots_cache.exists():
            return _cached_roots(roots_cache, towns, firewall)
    pools = []
    for town in towns:
        road_map = (_xodr_map(xodr_root, town) if xodr_root is not None
                    else _load_town(client, town).get_map())
        pool = _town_corridors(road_map, town, firewall)
        if pool:
            pools.append(pool)
    roots = [pool[i] for i in range(12) for pool in pools if i < len(pool)][:12]
    if len(roots) < 12 or len({r["town"] for r in roots}) < 2:
        raise RuntimeError("insufficient disjoint, paved, firewalled corridors across multiple towns")
    for i, root in enumerate(roots):
        root.update(root_id=i, mechanism=MECHANISMS[i % len(MECHANISMS)])
    if roots_cache is not None:
        _save_roots(roots_cache, towns, roots)
    return roots


class _TreeRouter:
    """Worker-side routing only. Leave trigger, actuator and ownership checks intact."""

    def __init__(self, executor, support, policy, anchor, continuation_leaf_path=None):
        from hegel_contingency import tree_compile, tree_guard, tree_runtime

        self.runtime = tree_runtime
        self.quantize_snapshot = tree_runtime.quantize_snapshot
        self.policy, self.anchor = policy, anchor
        self.continuation_leaf_path = continuation_leaf_path
        self.intervened = False
        self.branch = self.raw = self.active = self.state = None
        self.guards = None
        if policy is not None:
            if type(anchor) is not int or anchor < 0:
                raise ValueError("invalid continuation anchor")
            if continuation_leaf_path is not None and continuation_leaf_path not in executor.tree.compiled.leaf_paths:
                raise ValueError("unknown continuation leaf")
            action = bank.continuation_action(policy, executor.library_version)
            self.branch = tree_compile.compile_tree(
                dict(schema="hegel-tree/1", root=dict(leaf=action)), library_version=executor.library_version)
        if support is not None:
            self.guards = tree_guard.load_leaf_guards(executor.tree.compiled, support)

    def route(self, compiled, obs, sign):
        self.state = None
        result = self.runtime.route(compiled, obs, sign)
        if self.branch is not None and self.tick == self.anchor:
            if self.continuation_leaf_path is None:
                self.continuation_leaf_path = result.path
            if result.path != self.continuation_leaf_path or result.status == "UNKNOWN":
                raise ValueError("continuation anchor did not reach the requested leaf")
        self.intervened = (self.branch is not None and self.tick >= self.anchor
                           and result.path == self.continuation_leaf_path and result.status != "UNKNOWN")
        if self.intervened:
            # Substitute the request, preserving the incumbent path, its
            # calibrated support, and any maneuver already in progress.
            action = self.runtime.route(self.branch, obs, sign)
            result = replace(result, status=action.status, mask=action.mask,
                             gamma_b_bp=action.gamma_b_bp, gamma_d_bp=action.gamma_d_bp)
        self.raw = result
        if self.guards is not None:
            from hegel_contingency.tree_guard import assess_leaf_guard
            result, self.state, self.active = assess_leaf_guard(self.guards, result, obs, self.active)
        return result


def _tree_worker():
    """Extend the isolated unified worker with verifiable public decision fields."""
    from hegel_contingency.contingency_arms import UnifiedPolicyWorkerServer
    from hegel_contingency.receipts import CommandReceipt

    class TreeWorker(UnifiedPolicyWorkerServer):
        def handle(self, message):
            if message.get("cmd") == "reset":
                config = message["config"].copy()
                support_path = config.pop("leaf_support_path", None)
                self.probe = config.get("discover_prior_probe", False)
                policy = config.pop("continuation_policy", None)
                anchor = config.pop("continuation_anchor", None)
                target = config.pop("continuation_leaf_path", None)
                if (config.get("arm") != "HEGEL_TREE" or type(self.probe) is not bool
                        or (support_path or policy) and not config.get("tree_json_path")):
                    raise ValueError("expected a configured tree for support or continuations")
                self.support_digest = None
                if support_path is not None:
                    if "leaf_support" in config:
                        raise ValueError("supply only one support document")
                    # Read once so the receipt, guard and executor bind the same bytes.
                    assert_no_forbidden_eval_path(support_path)
                    data = Path(support_path).read_bytes()
                    self.support_digest = hashlib.sha256(data).hexdigest()
                    config["leaf_support"] = decode_msg(data)
                ack = super().handle(dict(message, config=config))
                # The unified executor owns guard hysteresis. Substitute the
                # branch first, then assess its request exactly once there.
                self.router = _TreeRouter(self.executor, None, policy, anchor, target)
                if self.executor.tree:
                    self.executor.tree.runtime = self.router
                return dict(ack, support_digest=self.support_digest, settings_digest=self.executor.settings_digest)
            if message.get("cmd") == "step":
                self.router.tick = self.planner.memory.tick_count
            return super().handle(message)

        def _response(self, receipt):
            reply = super()._response(receipt)
            router, e = self.router, self.executor
            reply.update(executor_state_digest=reply["decision_state_digest"], settings_digest=e.settings_digest,
                         snapshot=e.snapshot, occluder_sign=e._sign,
                         raw_mask=router.raw.mask if router.raw else e.mask,
                         raw_route_status=router.raw.status if router.raw else e.route_status,
                         support_digest=self.support_digest,
                         discover_prior_probe=self.probe, continuation_policy=(
                             router.policy if router.intervened else None))
            reply["decision_state_digest"] = _tree_decision_digest(reply)
            if self.pending is not None:
                # Feedback binds _offered_trace to the applied control and next memory.
                offer = CommandReceipt.create(
                    receipt.u_base, receipt.u_proposed, receipt.u_selected, receipt.u_applied,
                    receipt.arbitration_reason, receipt.guard_state,
                    causal_state=dict(e.bindings, decision_state_digest=reply["decision_state_digest"]))
                self._offered_trace = reply["trace_digest"] = offer.trace_digest
            return reply

    return TreeWorker()


def _b0_worker_v44():
    """Attach the committed prefix inside the isolated B0 process, before transport."""
    from hegel_contingency.contingency_arms import UnifiedPolicyWorkerServer

    class B0Worker(UnifiedPolicyWorkerServer):
        def handle(self, message):
            reply = super().handle(message)
            if message["cmd"] == "reset":
                self.prefix = None
            elif message["cmd"] in ("step", "feedback"):
                # Distinct observations can leave exactly the same frozen PID.
                reply["worker_prefix_digest"] = self.prefix
                if message["cmd"] == "feedback":
                    self.prefix = fixtures._next_worker_prefix_v44(self.prefix, reply)
            return reply

    return B0Worker()


def _serve_tree_worker():
    sys.modules["carla"] = None
    worker = None
    for line in sys.stdin:
        try:
            message = decode_msg(line)
            if message["cmd"] == "reset":
                worker = _b0_worker_v44() if message["config"].get("arm") == "B0" else _tree_worker()
            if worker is None:
                raise ValueError("worker reset required")
            reply = worker.handle(message)
        except (KeyError, TypeError, ValueError, OverflowError, OSError) as exc:
            reply = dict(ok=False, error=str(exc))
        sys.stdout.write(encode_msg(reply))
        sys.stdout.flush()
        if reply["ok"] and message["cmd"] == "shutdown":
            return


CROSSED_PROBE = "crossed_speed_delay_v1"
PROBE_SPEEDS = (13., 15., 16.)
PROBE_DELAYS = (0., .15, .30)


def _probe_profile(hold, speed, delay):
    """Only the development probe may decouple ego speed and front delivery."""
    if (hold not in criticality.STRATA or type(speed) not in (int, float)
            or type(delay) not in (int, float) or speed not in PROBE_SPEEDS or delay not in PROBE_DELAYS):
        raise ValueError("invalid crossed probe profile")
    profile = criticality.validate_criticality_profile(criticality.STRATA[hold], hold)
    # The ordinary cut-in script caps acceleration at the stratum's ego speed.
    profile.update(label=CROSSED_PROBE, cut_in_speed_mps=profile["ego_speed_mps"],
                   ego_speed_mps=float(speed), obs_delay_s=float(delay))
    return profile


def _root_physics(root):
    if root.get("partition") == "certification":
        from hegel_contingency.cert_cohort_adapter import validate_cert_profile

        profile = validate_cert_profile(root.get("criticality_profile"), root.get("criticality_stratum"))
    elif "probe" in root:
        profile = root.get("criticality_profile", {})
        if (root["probe"] != CROSSED_PROBE or root.get("partition") != "dev_criticality"
                or root.get("prehistory_s") != criticality.PREHISTORY_S
                or encode_msg(profile) != encode_msg(_probe_profile(
                    root.get("hold_actor_speeds_from"), profile.get("ego_speed_mps"), profile.get("obs_delay_s")))):
            raise ValueError("invalid crossed probe root")
        return dict(profile, is_criticality=True)
    elif "criticality_profile" not in root:
        return dict(ego_speed_mps=fixtures.F08_EGO_SPEED, rear_speed_mps=fixtures.F08_REAR_SPEED,
                    obs_delay_s=0., ped_speed_mps=2.4, cross_speed_mps=6., lead_speed_mps=13.,
                    is_criticality=False)
    else:
        profile = criticality.validate_criticality_profile(root["criticality_profile"], root.get("criticality_stratum"))
    if root.get("prehistory_s", profile["prehistory_s"]) != profile["prehistory_s"]:
        raise ValueError("criticality prehistory disagrees with profile")
    return dict(profile, is_criticality=True)


class _WorkerPool:
    """Retain one idle process per interpreter and worker script between resets."""

    def __init__(self):
        self._idle = {}

    @staticmethod
    def _alive(client):
        return not client._closed and client.process.poll() is None

    @staticmethod
    def _close(client):
        try:
            client.close()
        except (BrokenPipeError, EOFError):
            # WorkerProcessClient finishes the process even when shutdown loses the pipe.
            pass

    def acquire(self, worker_python, script):
        key = str(worker_python), str(Path(script).resolve())
        client = self._idle.pop(key, None)
        if client is not None:
            if self._alive(client):
                return client
            self._close(client)
        return WorkerProcessClient(worker_python, script)

    def release(self, worker_python, script, client, healthy=True):
        key = str(worker_python), str(Path(script).resolve())
        if healthy and self._alive(client) and key not in self._idle:
            self._idle[key] = client
        else:
            self._close(client)

    def close_all(self):
        with ExitStack() as stack:
            while self._idle:
                stack.callback(self._close, self._idle.popitem()[1])


def _check_recorded_seal(arm, run, manifest, expected_digest=None, protocol="v3"):
    actual = _recorded_seal(arm, run, manifest).digest()
    if expected_digest is not None and actual != expected_digest:
        raise ValueError("worker reset differs from the registered %s policy seal" % protocol)


def _verify_v3_reset(args, config, ack):
    _verify_registered_reset(args, config, ack, "v3")


def _verify_registered_reset(args, config, ack, protocol):
    """Check this reset, even for a pooled worker, before the first observation."""
    arm = config["arm"]
    pins = getattr(args, protocol + "_reset_pins", {})
    if arm not in pins:
        raise ValueError("missing registered %s reset pin" % protocol)
    manifest, digest = pins[arm]
    backend = ack.get("native_backend")
    if (os.environ.get("HC_LATTICE_BACKEND") != "c99_lattice_v1"
            or os.environ.get("HC_REQUIRE_NATIVE_BACKEND") != "1"
            or not isinstance(backend, dict) or backend != manifest.get("native_backend")
            or backend.get("backend_id") != "c99_lattice_v1"
            or backend.get("fallback_policy") != "strict_fail_closed"
            or backend.get("fallback_allowed", False) is not False):
        raise ValueError(protocol + " worker reset native backend mismatch or fallback")
    if (ack.get("ok") is not True or ack.get("arm") != arm or not ack.get("settings_digest")
            or not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest)):
        raise ValueError("incomplete %s worker reset" % protocol)
    if ack.get("library_version") != manifest["settings"].get("library_version", "v1"):
        raise ValueError(protocol + " worker reset library_version mismatch")
    request = dict(arm=arm, run=dict(ack, config=config), manifest=manifest, expected_digest=digest,
                   protocol=protocol)
    if sys.version_info >= (3, 10):
        _check_recorded_seal(**request)
    else:
        # The CARLA 3.8 launcher cannot import the worker's receipt classes.
        subprocess.run([args.worker_python, "-I", "-B", str(Path(__file__).resolve()), "--verify-ref-seal"],
                       input=encode_msg(request), text=True, check=True, env=worker_environment())


def _reset_policy(worker, run, mode, config, *, args=None):
    """Bind the run to the policy actually loaded by the isolated worker."""
    ack = worker.request(dict(cmd="reset", episode_id="episode", mode=mode, config=config))
    fixtures.check(ack["schema"] == SCHEMA_VERSION, "incompatible worker protocol")
    if getattr(args, "protocol_version", None) in ("v3", "v4"):
        _verify_registered_reset(args, config, ack, args.protocol_version)
    elif getattr(args, "retain_dev_retries", False):
        _verify_registered_reset(args, config, ack, "v4")
    if getattr(args, "protocol_version", None) in ("v3", "v4") or getattr(args, "retain_dev_retries", False):
        run["include_lane_geometry"] = _include_lane_geometry(args, config)
    run["prior_sha256"] = ack["prior_sha256"]
    if "native_backend" in ack:
        run["native_backend"] = ack["native_backend"]
    if config["arm"] == "HEGEL_TREE":
        run["tree_sha256"] = ack.get("tree_sha256")
        run["tree_file_sha256"] = ack["tree_file_sha256"]
        opt_ins = _v52_opt_ins(config["arm"], ack)
        if opt_ins != _v52_opt_ins(config["arm"], config):
            raise ValueError("worker V5.2 switches disagree with reset")
        run.update(opt_ins)
    for key in ("parent_digest", "support_digest", "feature_catalog_digest") + _TREE_AUTHORITY_FIELDS:
        if key in ack:
            run[key] = ack[key]


def _projected_gap(own, other, ego_dx, ego_half_length, dx, dy, hx, hy):
    """Bumper spacing along the ego axis, including the other box's projected side."""
    yaw = math.radians(fixtures.angle_delta(other.rotation.yaw, own.rotation.yaw))
    c, s = math.cos(yaw), math.sin(yaw)
    centre = fixtures.project(own, other.location)[0] + c * dx - s * dy
    return abs(centre - ego_dx) - ego_half_length - abs(c) * hx - abs(s) * hy


class _Episode(fixtures.Episode):
    """Reuse the validated sensors, actuator feedback, raw rays and collision log."""

    min_speed_limit_mps = base_speed_limit_mps = fixtures.F08_EGO_SPEED

    def __init__(self, harness, run, include_lane_geometry=False):
        self.min_speed_limit_mps = self.base_speed_limit_mps = _root_physics(run)["ego_speed_mps"]
        super().__init__(harness, run, include_lane_geometry=include_lane_geometry,
                         instrument_all_scene_actors=run.get("protocol_version") == _V44)
        self.policy_args = harness.args
        protocol = getattr(self.policy_args, "protocol_version", None)
        if protocol in ("v3", "v4") and include_lane_geometry is not True:
            raise ValueError("missing %s lane geometry" % protocol)
        self.worker_pool = getattr(harness, "worker_pool", None)
        self.worker_healthy = False

    def policy(self, mode, config):
        with _worker_phase(self):
            extended = config["arm"] == "HEGEL_TREE" or (
                config["arm"] == "B0" and getattr(self, "instrument_all_scene_actors", False))
            script = Path(__file__).resolve() if extended else WORKER_SCRIPT
            self.worker_script = script
            pool = getattr(self, "worker_pool", None)
            self.worker = (pool.acquire(self.worker_python, script) if pool is not None
                           else WorkerProcessClient(self.worker_python, script))
            _reset_policy(self.worker, self.run, mode, config, args=getattr(self, "policy_args", None))
        self.origin_frame = self.frame
        self.run.update(mode=mode, origin_frame=self.frame, origin_m=self.position(self.ego)[0])
        self.worker_healthy = True

    def tick(self, controls=(), target_velocities=()):
        # Queue scripted vehicle controls and the worker command in the same
        # apply_batch_sync(..., False) batch immediately before world.tick().
        batch = list(controls) + getattr(self, "scripted", [])
        self.scripted = []
        try:
            return super().tick(batch, target_velocities)
        except AssertionError as exc:
            # A struck walker can disappear during the physics step. Preserve
            # the actual last frame and finish the pending ego feedback. Only a
            # matching raw contact, checked after drain, can explain this loss.
            if self.worker is None or not str(exc).startswith("actor missing from snapshot:"):
                raise
            snapshot = self.world.get_snapshot()
            if snapshot.frame != self.frame + 1 or snapshot.find(self.ego.id) is None:
                raise
            rows, missing = [], []
            for role, actor in list(self.actors.items()):
                sample = snapshot.find(actor.id)
                if sample is None:
                    missing.append(actor.id)
                    if not actor.is_alive:
                        del self.actors[role]
                    continue
                tf, vel = sample.get_transform(), sample.get_velocity()
                rows.append(dict(frame=snapshot.frame, actor_id=actor.id, x=tf.location.x,
                                 y=tf.location.y, z=tf.location.z, vx=vel.x, vy=vel.y, vz=vel.z,
                                 yaw=tf.rotation.yaw, pitch=tf.rotation.pitch, roll=tf.rotation.roll,
                                 angular_velocity=fixtures.xyz(sample.get_angular_velocity()),
                                 extent=fixtures.xyz(actor.bounding_box.extent),
                                 box_offset=fixtures.xyz(actor.bounding_box.location)))
                if self.run.get("protocol_version") == _V44:
                    rows[-1]["command"] = self.actor_command(role, actor)
            self.frame = snapshot.frame
            self.run["missing_actor_ids"] = missing
            self.run["snapshots"].append(dict(frame=self.frame, timestamp=snapshot.timestamp.elapsed_seconds,
                                               actors=rows, missing_actor_ids=missing))
            # The server snapshot above accounts for the pending tick.
            self.run.pop("unobserved_final_rpc_effect", None)
            self._rpc_stage = None
            return self.frame

    def position(self, actor):
        return fixtures.project(self.path[9].transform, actor.get_location())

    def gap(self, actor):
        own, other = self.ego.get_transform(), actor.get_transform()
        box, ego = actor.bounding_box, self.ego.bounding_box
        return _projected_gap(own, other, ego.location.x, ego.extent.x,
                              box.location.x, box.location.y, box.extent.x, box.extent.y)


class _BranchEpisode(_Episode):
    """Replay measured prefix commands, then use the ordinary fixture driver."""

    def drive(self, step=None, target_velocities=()):
        replay = getattr(self, "anchor_prefix", ())
        index = len(self.run["decisions"])
        # The anchor shares the incumbent observation, but chooses its own command.
        expected = replay[index] if index < len(replay) else None
        if index == len(replay):
            expected = getattr(self, "anchor_decision", None)
        if expected is not None and encode_msg(step) != encode_msg(expected["observation"]):
            self.run["t0_observation_diff"] = _t0_observation_diff(expected["observation"], step)
            start_frame = self.run.get("timeline", {}).get(
                "observation_start_frame", getattr(self, "origin_frame", None))
            reason = "common prefix observation mismatch at tick %d" % index
            if _has_observed_contact(self, start_frame):
                raise ValueError(reason + " with recorded contact")
            raise _PhysXT0Mismatch(reason)
        if index >= len(replay):
            return super().drive(step, target_velocities)
        # Rebuild the incumbent's controller memory from live observations and
        # sensor feedback. Dispatch exactly the previously *applied* command.
        frame = self.frame
        start = time.monotonic_ns()
        with _worker_phase(self):
            offer = self.worker.request(step)
        latency = time.monotonic_ns() - start
        if offer["trace_digest"] != expected["offered_trace"]:
            raise ValueError("incumbent offer mismatch at tick %d" % index)
        applied = expected["receipt"]["u_applied"]
        self.tick([(self.ego, self.api.VehicleControl(**applied))], target_velocities)
        actual = fixtures.command(self.ego)
        with _worker_phase(self):
            final = self.worker.request(dict(cmd="feedback", applied=actual))
        if (encode_msg(actual) != encode_msg(applied) or encode_msg(final["u_applied"]) != encode_msg(actual)
                or final["trace_digest"] != expected["receipt"]["trace_digest"]):
            raise ValueError("common prefix feedback mismatch at tick %d" % index)
        self.run["decisions"].append(dict(frame=frame, applied_frame=self.frame, observation=step,
                                          policy_ns=latency, offered_trace=offer["trace_digest"],
                                          receipt=final))
        return final


def _ego_station(route_points, start_m):
    """Locate the ego by 3-D arc length from the fixture's station zero."""
    idx = min(9, len(route_points) - 1)
    remaining = start_m
    while remaining > 0.:
        fixtures.check(idx + 1 < len(route_points), "ego station outside sampled route")
        a, b = route_points[idx], route_points[idx + 1]
        length = math.dist(a, b)
        if remaining < length:
            return idx, tuple(u + (v - u) * remaining / length for u, v in zip(a, b))
        remaining -= length
        idx += 1
    return idx, route_points[idx]


def _include_lane_geometry(args, config):
    return bool(vars(args).get("include_lane_geometry") or config.get("lane_verifier_version") == "actual_v1"
                or config.get("library_version") == "v3")


def _trigger_entry(args, root, cached_triggers=None):
    key = _corridor_cache_key(root)
    if cached_triggers is None:
        cached_triggers = vars(args).get("cached_triggers", {})
    entry = cached_triggers.get(key)
    if entry is not None:
        if entry["geometry_digest"] != _corridor_geometry_digest(root) or entry["sign"] != root["sign"]:
            raise ValueError("corridor geometry mismatch for %s:%s" % key)
    elif getattr(args, "require_cached_triggers", False) is True:
        raise ValueError("missing certified corridor triggers for %s:%s" % key)
    return entry


@contextmanager
def _setup_rpc_v44(run):
    """Keep uncertainty even if episode construction fails before yielding."""
    try:
        yield
    except BaseException:
        if run.get("protocol_version") == _V44:
            run["unobserved_final_rpc_effect"] = True
        raise


@contextmanager
def _episode(api, client, world, args, root, run, transparent_cache=None, cached_triggers=None):
    _idle(world)
    no_rendering = bool(getattr(args, "no_rendering_rollout", False))
    key = _corridor_cache_key(root)
    entry = _trigger_entry(args, root, cached_triggers)
    upstream = root.get("upstream_extension", {})
    extension_points = len(upstream.get("route", ()))
    # Fixture spawn() is indexed from waypoint 9 in the extended approach.
    # Keep the van at the original reference station even with a partial last 5 m.
    phys = _root_physics(root)
    if phys["is_criticality"]:
        if "probe" in root:
            run.update(probe=root["probe"], partition=root["partition"],
                       hold_actor_speeds_from=root["hold_actor_speeds_from"])
        else:
            run["criticality_stratum"] = root["criticality_stratum"]
            if root.get("partition") == "certification":
                run["partition"] = "certification"
        run["criticality_profile"] = dict(root["criticality_profile"])
    run["reference_m"] = 5. * extension_points
    run["start_m"] = run["reference_m"] - phys["ego_speed_mps"] * run.get("prehistory_s", 0.)
    fixtures.check(run["start_m"] >= 0., "insufficient upstream prehistory geometry")

    def samples(key):
        return list(upstream.get(key, ())) + list(root[key])

    path = [
        SimpleNamespace(transform=api.Transform(api.Location(x=x, y=y, z=z),
                                                api.Rotation(pitch=p, yaw=h, roll=r)),
                        lane_width=w)
        for (x, y, z), (p, h, r), w in zip(samples("route"), samples("rotations"), samples("lane_widths"))
    ]
    # Anchor LargeMap streaming steadily to the corridor midpoint with
    # spectator_as_ego=True and 650 m radius (covering the entire 175 m corridor
    # without ever toggling spectator_as_ego or unloading tiles between episodes).
    route_points = samples("route")
    ego_idx, (x, y, z) = _ego_station(route_points, run["start_m"])
    ego_spawn_transform = api.Transform(api.Location(x=x, y=y, z=z + .25),
                                        path[ego_idx].transform.rotation)
    empty_ray_origin = (0., 0.)
    if route_points:
        ax, ay, az = route_points[len(route_points) // 2]
        sx, sy, sz = route_points[0]
        ex, ey, ez = route_points[-1]
        spec = world.get_spectator() if hasattr(world, "get_spectator") else None
        need_move = spec is not None
        if hasattr(spec, "get_location"):
            sloc = spec.get_location()
            if (all(isinstance(getattr(sloc, k, None), (int, float)) for k in ("x", "y"))
                    and math.hypot(sloc.x - float(ax), sloc.y - float(ay)) < 5.):
                need_move = False
        if need_move:
            mid_settings = world.get_settings()
            if no_rendering and isinstance(getattr(mid_settings, "no_rendering_mode", None), bool):
                mid_settings.no_rendering_mode = True
            if isinstance(getattr(mid_settings, "spectator_as_ego", None), bool):
                mid_settings.spectator_as_ego = True
            if isinstance(getattr(mid_settings, "tile_stream_distance", None), (int, float)):
                mid_settings.tile_stream_distance = 650.
            if isinstance(getattr(mid_settings, "actor_active_distance", None), (int, float)):
                mid_settings.actor_active_distance = 650.
            with _setup_rpc_v44(run):
                world.apply_settings(mid_settings)
                spec.set_transform(api.Transform(
                    api.Location(x=float(ax), y=float(ay), z=float(az) + 20.)))
                if hasattr(world, "wait_for_tick"):
                    for _ in range(5):
                        world.wait_for_tick()
        # Streaming can lag even when the spectator is already in place.
        if hasattr(world, "ground_projection") and hasattr(world, "wait_for_tick"):
            mid_loc = api.Location(x=float(ax), y=float(ay), z=float(az) + 2.)
            start_loc = api.Location(x=float(sx), y=float(sy), z=float(sz) + 2.)
            end_loc = api.Location(x=float(ex), y=float(ey), z=float(ez) + 2.)
            ego_loc = api.Location(x=x, y=y, z=z + 2.)
            for _ in range(240):
                ground_ready = all(world.ground_projection(loc, 10.) is not None
                                   for loc in (mid_loc, start_loc, end_loc, ego_loc))
                if ground_ready:
                    break
                world.wait_for_tick()
                time.sleep(.1)
            fixtures.check(ground_ready, "largemap corridor ground_projection not ready")
            if need_move:
                for _ in range(5):
                    world.wait_for_tick()
        empty_ray_origin = fixtures.detect_largemap_ray_origin_at_point(
            api, world, api.Location(x=float(ax), y=float(ay), z=float(az)))
    # Depth proof on the empty map before spawning actors. Episode.sight retains
    # unassigned NONE hits and third parties as opaque, logging all raw_hits.
    if entry is not None:
        triggers = json.loads(json.dumps(entry["triggers"], allow_nan=False))
    elif transparent_cache is None or key not in transparent_cache:
        with _setup_rpc_v44(run):
            triggers = fixtures.verify_corridor_transparent_triggers(
                api, world, path, root["sign"], ray_origin=empty_ray_origin)
            # The fixture scans from index 0 through 22. Cover the extension too.
            for end in range(0, extension_points, 22):
                offset = min(end + 22, extension_points)
                triggers.extend(fixtures.verify_corridor_transparent_triggers(
                    api, world, path[offset:], root["sign"], ray_origin=empty_ray_origin))
        if transparent_cache is not None:
            # Freeze the nested points so each episode gets its own evidence list.
            transparent_cache[key] = json.dumps(triggers, allow_nan=False)
    else:
        triggers = json.loads(transparent_cache[key])
    run["verified_transparent_triggers"] = triggers
    harness = SimpleNamespace(api=api, client=client, args=args, world=world, path=path,
                              sign=root["sign"], transparent_triggers=triggers,
                              worker_pool=vars(args).get("worker_pool"),
                              ego_spawn_transform=ego_spawn_transform,
                              ray_origin=empty_ray_origin)
    previous = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode = settings.substepping = True
    if no_rendering and isinstance(getattr(settings, "no_rendering_mode", None), bool):
        settings.no_rendering_mode = True
    settings.fixed_delta_seconds = fixtures.DT
    settings.max_substep_delta_time = .01
    settings.max_substeps = 10
    if isinstance(getattr(settings, "deterministic_ragdolls", None), bool):
        settings.deterministic_ragdolls = True
    if isinstance(getattr(settings, "spectator_as_ego", None), bool):
        settings.spectator_as_ego = True
    if isinstance(getattr(settings, "tile_stream_distance", None), (int, float)):
        settings.tile_stream_distance = 650.
    if isinstance(getattr(settings, "actor_active_distance", None), (int, float)):
        settings.actor_active_distance = 650.
    manager = None
    try:
        with _setup_rpc_v44(run):
            world.apply_settings(settings)
            world.reset_all_traffic_lights()
            world.set_pedestrians_seed(run["seed"])
            manager = client.get_trafficmanager(args.tm_port)
            manager.set_synchronous_mode(True)
            manager.set_random_device_seed(run["seed"])
        config = run.get("config", {})
        cls = _BranchEpisode if "continuation_policy" in config else _Episode
        e = cls(harness, run, include_lane_geometry=_include_lane_geometry(args, config))
        try:
            e.spawn("ego", fixtures.SEDAN, run["start_m"])
            yield e
        except BaseException:
            e.worker_healthy = False
            raise
        finally:
            with _setup_rpc_v44(run):
                e.close(tick_world=True)
    finally:
        with _setup_rpc_v44(run):
            try:
                if manager is not None:
                    manager.set_synchronous_mode(False)
            finally:
                world.apply_settings(previous)


def _check_settle_floor(e):
    """Use each actor's nominal road height so grades do not look like free fall."""
    spawn = getattr(e, "ego_spawn_transform", None)
    if spawn is None or not isinstance(spawn.location.z, (int, float)):
        return
    road_z = spawn.location.z - .25
    heights = vars(e).get("spawn_road_z", {})
    for role, actor in dict(vars(e).get("actors", {}), ego=e.ego).items():
        if hasattr(actor, "get_location"):
            z = getattr(actor.get_location(), "z", None)
            if isinstance(z, (int, float)) and z < heights.get(role, road_z) - 2.:
                raise _PhysXT0Mismatch("actor dropped through largemap floor during settle")


def _launch_rear_gap(phys, prehistory_s):
    return 18. + prehistory_s * (phys["rear_speed_mps"] - phys["ego_speed_mps"])


def _setup(e, root, tight):
    """Identical physical prefix for threats and non-emerging lookalikes."""
    phys = _root_physics(root)
    m = root["mechanism"]
    reference = e.run.get("reference_m", 0.)
    start = e.run.get("start_m", 0.)
    # At 13 m/s, wheel spin-up and the two bumper offsets leave about
    # 23 m to the van. The 25 m spawn would start inside the no-solution zone.
    van = e.spawn("van", fixtures.VAN, reference + 30., root["adjacent_m"])
    if m == "occ_ped_dart":
        actor = e.spawn("pedestrian", fixtures.PERSON, reference + 35., root["emergence_m"])
    elif m == "lead_hard_brake":
        actor = e.spawn("lead", fixtures.SEDAN, start + 19.)
    elif m == "adj_cut_in":
        actor = e.spawn("cut_in", fixtures.SEDAN, reference + 37., root["emergence_m"])
    else:
        actor = e.spawn("cross", "vehicle.micro.microlino", reference + 35., root["emergence_m"])
        lane = e.path[16 + int(reference / 5.)].transform
        tf = e.api.Transform(fixtures.transformed(e.api, lane, 0., root["emergence_m"], .25),
                             e.api.Rotation(yaw=lane.rotation.yaw - e.sign * 90.))
        with _setup_rpc_v44(e.run):
            response, = e.client.apply_batch_sync([e.api.command.ApplyTransform(actor.id, tf)], False)
            fixtures.check(not response.error, "cannot orient crossing vehicle")
    targets = [(e.ego, phys["ego_speed_mps"])]
    if m == "lead_hard_brake":
        targets.append((actor, phys["lead_speed_mps"]))
    if tight:
        relative = phys["rear_speed_mps"] - phys["ego_speed_mps"]
        initial_gap = _launch_rear_gap(phys, e.run.get("prehistory_s", 0.))
        rear_x = start - initial_gap - fixtures.SPINUP_TICKS * fixtures.DT * relative
        fixtures.check(rear_x - 2 * e.ego.bounding_box.extent.x >= -45., "rear outside sampled approach")
        rear = e.spawn("rear", fixtures.SEDAN, rear_x - 2 * e.ego.bounding_box.extent.x)
        targets.append((rear, phys["rear_speed_mps"]))
    try:
        e.settle()
    except fixtures.ActorFloorDrop as exc:
        raise _PhysXT0Mismatch(str(exc)) from exc
    except AssertionError:
        _check_settle_floor(e)
        raise
    _check_settle_floor(e)
    if hasattr(e, "world") and hasattr(e, "api"):
        e.ray_origin = fixtures.detect_largemap_ray_origin(e.api, e.world, e.ego)
        e.run["largemap_ray_origin"] = list(e.ray_origin)
    for _ in range(fixtures.SPINUP_TICKS):
        e.tick([(a, e.api.VehicleControl()) for a, _ in targets], targets)
    for a, v in targets:
        fixtures.check(abs(fixtures.speed(a) - v) < .5, "launch speed out of range")
    if tight:
        fixtures.check(abs(e.gap(rear) - initial_gap) < .5, "rear gap out of range")
    posted = e.ego.get_speed_limit()
    e.run["posted_speed_limit_mps"] = posted / 3.6 if posted > 0. else None
    e.run["controller_speed_limit_mps"] = e.base_speed_limit_mps
    e.policy("contingency", e.run["config"])
    return van, actor


def _hazard(e, mechanism, actor, elapsed, phys=None):
    """Return longitudinal velocity targets. Before launch elapsed is None."""
    if phys is None:
        phys = _root_physics(e.run)
    lane_index = 9 + int(e.run.get("reference_m", 0.) / 5.)
    if mechanism == "lead_hard_brake":
        # Brake hard, then pull away again so that a successful stop can recover.
        if elapsed is None:
            return [(actor, phys["lead_speed_mps"])]
        brake = elapsed < 1.3
        e.scripted.append((actor, e.api.VehicleControl(brake=1. if brake else 0.,
                                                       throttle=0. if brake else .8)))
    elif elapsed is not None:
        _, y = e.position(actor)
        if mechanism == "occ_ped_dart":
            direction = e.path[lane_index].transform.get_right_vector() * -e.sign
            control = e.api.WalkerControl(direction=direction,
                                          speed=phys["ped_speed_mps"] if e.sign * y > -3. else 0.)
            cmd = e.api.command.ApplyWalkerControl(actor.id, control)
            e.applied_rpc_pending = True
            with _setup_rpc_v44(e.run):
                response, = e.client.apply_batch_sync([cmd], False)
                fixtures.check(not response.error, "walker command failed")
            e.applied_rpc_pending = False
        elif mechanism == "adj_cut_in":
            # Move from the parked position into the lane and accelerate away.
            yaw = fixtures.angle_delta(actor.get_transform().rotation.yaw,
                                       e.path[lane_index].transform.rotation.yaw)
            steering = (math.atan2(-y, 4.) - math.radians(yaw)) / .65
            e.scripted.append((actor, e.api.VehicleControl(steer=max(-1., min(1., steering)))))
            cap = phys.get("cut_in_speed_mps", phys["ego_speed_mps"])
            return [(actor, min(cap, 4. + max(0., elapsed - 1.8) * 3.))]
        else:
            e.scripted.append((actor, e.api.VehicleControl()))
            return [(actor, phys["cross_speed_mps"] if e.sign * y > -3.5 else 0.)]
    return []


def _response_delay(regime, cohort):
    if cohort not in FOLLOWER_COHORTS:
        raise ValueError("unknown follower cohort")
    if regime not in REAR_DELAYS or cohort == "nonresponsive":
        return None
    # The late cohort uses the same +300 ms tail as the planning envelope.
    return REAR_DELAYS[regime] + (.3 if cohort == "late_attentive" else 0.)


class _GapFollower:
    """Delayed car following, without access to the brake command or any latch."""

    def __init__(self, rho_f, rear_speed_mps=fixtures.F08_REAR_SPEED):
        self.delay_ticks = round(rho_f / fixtures.DT)
        self.samples = deque(maxlen=self.delay_ticks + 1)
        self.target = self.cruise = rear_speed_mps

    def step(self, ego_speed, gap):
        self.samples.append((ego_speed, gap))
        if len(self.samples) <= self.delay_ticks:
            return self.target
        v, distance = self.samples[0]
        # Two metres at rest plus one second of headway. Close half the
        # perceived spacing error per second, subject to acceleration limits.
        desired = v + .5 * (distance - (2. + self.target))
        change = max(-fixtures.F08_CONFIG["follower_brake_mps2"] * fixtures.DT,
                     min(_REAR_MAX_ACCEL_MPS2 * fixtures.DT, desired - self.target))
        self.target = max(0., min(self.cruise, self.target + change))
        return self.target


def _legacy_rear_target(frame, onset, cruise, delay):
    """The irreversible response is scheduled from the first applied ego brake."""
    braking = 0. if onset is None else max(0., (frame - onset) * fixtures.DT - delay)
    return max(0., cruise - fixtures.F08_CONFIG["follower_brake_mps2"] * braking), braking <= 1e-8


def _follower_events_ok(timeline, start, end, cutoff):
    """Brake onsets refer to the decision before a measured drop, stops to the sample itself."""
    if type(start) is not int or type(end) is not int or end <= start:
        return False
    if cutoff is not None and (type(cutoff) is not int or not start <= cutoff <= end):
        return False
    ego = timeline.get("ego_brake_frame")
    if ego is not None and (type(ego) is not int or not start <= ego < end):
        return False
    for key, offset in (("rear_brake_frame", 1), ("rear_stop_frame", 0)):
        frame = timeline.get(key)
        if frame is not None and (type(frame) is not int or not start < frame + offset <= end
                                  or cutoff is not None and frame + offset >= cutoff):
            return False
    onset, stop = timeline.get("rear_brake_frame"), timeline.get("rear_stop_frame")
    # A stop is a measured response, never a substitute for the delayed onset.
    return stop is None or onset is not None and onset < stop


def _legacy_rear_onset(ego, delay, cutoff):
    if ego is None:
        return None
    onset = ego + round(delay / fixtures.DT)
    # The first drop is sampled one tick after the command. Impact samples
    # are excluded by _finalize_rear_tracking even when the command preceded it.
    return None if cutoff is not None and onset + 1 >= cutoff else onset


def _follower_cutoff_frame(regime, impact, scene, terminal=None):
    if regime not in REAR_DELAYS:
        return None
    return min((f for f in (impact, scene, terminal) if f is not None), default=None)


def _follower_clock_ok_v43(arm, regime, profile, cohort=None, *, cruise=fixtures.F08_REAR_SPEED):
    """Reconcile the pre-impact window against the signed ego and rear scene contact clocks."""
    if any(k not in arm for k in ("observation_start_frame", "last_applied_frame", "tracking_cutoff_frame",
                                  "first_scene_collision_frame", "ego_brake_frame", "rear_brake_frame",
                                  "rear_stop_frame", "rear_stop_speed_mps", "follower_cutoff_frame",
                                  "rear_first_scene_contact_frame")):
        return False
    start, end = arm["observation_start_frame"], arm["last_applied_frame"]
    if type(start) is not int or type(end) is not int:
        return False
    scene = arm["rear_first_scene_contact_frame"]
    if (scene != arm["first_scene_collision_frame"] or type(scene) is not type(arm["first_scene_collision_frame"])
            or scene is not None and (type(scene) is not int or not start <= scene <= end)):
        return False
    speed = arm["rear_stop_speed_mps"]
    if ((arm["rear_stop_frame"] is None) != (speed is None)
            or speed is not None and (type(speed) not in (int, float) or not 0. <= speed < _REAR_STOP_SPEED_MPS)):
        return False
    impact = start + profile.first_tick if profile.first_tick is not None else None
    cutoff = _follower_cutoff_frame(regime, impact, scene)
    if regime not in REAR_DELAYS:
        if scene is not None or arm["rear_brake_frame"] is not None or arm["rear_stop_frame"] is not None:
            return False
    else:
        delay = _response_delay(regime, cohort) if cohort is not None else REAR_DELAYS[regime]
        onset = arm["rear_brake_frame"]
        if onset is not None and (type(onset) is not int or delay is None
                                  or onset < start + round(delay / fixtures.DT)):
            return False
        if cohort == "irreversible_legacy":
            ego = arm["ego_brake_frame"]
            if ego is not None and type(ego) is not int:
                return False
            if onset != _legacy_rear_onset(ego, delay, cutoff):
                return False
        stop = arm["rear_stop_frame"]
        if stop is not None:
            # Even a compact receipt must allow enough target steps to reach rest.
            # Before the first responsive drop, speed is within .2 of cruise
            # and the target is at most another .5 below the measurement.
            if type(stop) is not int or onset is None:
                return False
            drop = fixtures.F08_CONFIG["follower_brake_mps2"] * fixtures.DT
            first = start + round(delay / fixtures.DT)
            slack = (0. if cohort == "irreversible_legacy"
                     else _REAR_PREBRAKE_MAX_SPEED_ERR + _REAR_TRACKING_MAX_SPEED_ERR)
            if (cruise - (stop - first) * drop >= _REAR_STOP_SPEED_MPS
                    or cruise - slack - (stop - onset) * drop >= _REAR_STOP_SPEED_MPS):
                return False
    # A contact excludes its own sample. In a contact-free run the last
    # applied frame is still measured, and bounds the compact evidence.
    window_end = _follower_cutoff_frame(regime, impact, scene, end)
    return (arm["tracking_cutoff_frame"] == cutoff
            and arm["follower_cutoff_frame"] == window_end
            and type(arm["follower_cutoff_frame"]) is type(window_end)
            and _follower_events_ok(arm, start, end, arm["tracking_cutoff_frame"]))


def _first_rear_scene_contact(run):
    rear_id = run.get("actors", {}).get("rear")
    return min((hit["frame"] for hit in run.get("scene_contacts", ())
                if hit.get("actor_role") == "rear" or rear_id is not None
                and rear_id in (hit.get("actor_id"), hit.get("other_actor_id"))),
               default=None)


def _snapshot_clock_ok_v43(snapshots, start, end):
    """Settle/spin-up may precede start. Every subsequent frame is one applied tick."""
    previous = -1
    applied = start
    for snapshot in snapshots:
        frame = snapshot.get("frame")
        if type(frame) is not int or not previous < frame <= end:
            return False
        if frame > start:
            if frame != applied + 1:
                return False
            applied = frame
        previous = frame
    return applied == end


def _actor_sample_speed(snapshot, actor):
    """Use the same three velocity components as fixtures.speed on the sampled actor."""
    samples = [state for state in snapshot.get("actors", ())
               if type(state.get("actor_id")) is int and state["actor_id"] == actor]
    if len(samples) != 1 or type(samples[0].get("frame")) is not int or samples[0]["frame"] != snapshot["frame"]:
        return None
    velocity = [samples[0].get(k) for k in ("vx", "vy", "vz")]
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in velocity):
        return None
    return math.hypot(*velocity)


def _observed_ego_speed(snapshot, ego, decision):
    """The front FIFO delays tracks and cues only. Ego velocity is current at decision time."""
    speed = _actor_sample_speed(snapshot, ego)
    observed = decision["observation"]["ego"].get("speed_mps")
    if (decision.get("frame") != snapshot["frame"] or speed is None
            or type(observed) not in (int, float) or not math.isfinite(observed)
            or not math.isclose(observed, speed, rel_tol=0., abs_tol=1e-6)):
        return None
    return speed


def _rear_snapshot_speed(run, frame):
    rear = run["actors"].get("rear")
    if type(frame) is not int or type(rear) is not int:
        return None
    matches = [s for s in run.get("snapshots", ()) if s.get("frame") == frame]
    return _actor_sample_speed(matches[0], rear) if len(matches) == 1 else None


def _measured_rear_drop(previous, measured, cruise, responsive):
    # Gradual gap corrections can accumulate a measurable loss without one large step.
    return (previous - measured > .5 * fixtures.F08_CONFIG["follower_brake_mps2"] * fixtures.DT
            or responsive and cruise - measured >= _REAR_PREBRAKE_MAX_SPEED_ERR)


def _rigid_boxes_ok_v43(run):
    """Bind each vehicle's local box to its first sample, including spin-up and impact."""
    vehicles = {actor for role, actor in run["actors"].items() if role != "pedestrian" and actor is not None}
    boxes = {}
    for snapshot in run["snapshots"]:
        seen = set()
        for state in snapshot.get("actors", ()):
            actor = state.get("actor_id")
            if actor not in vehicles:
                continue
            if (actor in seen or type(state.get("frame")) is not int or state["frame"] != snapshot["frame"]):
                return False
            seen.add(actor)
            extent, offset = state.get("extent"), state.get("box_offset")
            if (not isinstance(extent, (tuple, list)) or len(extent) != 3
                    or not isinstance(offset, (tuple, list)) or len(offset) != 3):
                return False
            values = (*extent, *offset)
            if (any(type(x) not in (float, int) or not math.isfinite(x) for x in values)
                    or extent[0] <= 0. or extent[1] <= 0.):
                return False
            first = boxes.setdefault(actor, values)
            if values != first and any(abs(x - y) > 1e-6 for x, y in zip(values, first)):
                return False
        missing = snapshot.get("missing_actor_ids", ()) if snapshot is run["snapshots"][-1] else ()
        if seen != vehicles.difference(missing):
            return False
    return True


def _rear_gap_v43(snapshot, ego_id, rear_id):
    """Reconstruct _Episode.gap at decision time, before the corresponding tick."""
    states = {a["actor_id"]: a for a in snapshot["actors"]}
    ego, rear = states.get(ego_id), states.get(rear_id)
    if not ego or not rear or any(type(state.get(k)) not in (int, float) or not math.isfinite(state[k])
                                   for state in (ego, rear) for k in ("x", "y", "yaw")):
        raise ValueError("invalid follower gap sample")

    def transform(state):
        return SimpleNamespace(location=SimpleNamespace(x=state["x"], y=state["y"]),
                               rotation=SimpleNamespace(yaw=state["yaw"]))

    return _projected_gap(transform(ego), transform(rear), ego["box_offset"][0], ego["extent"][0],
                          *rear["box_offset"][:2], *rear["extent"][:2])


def _rear_motion_ok_v43(row, clock):
    """Replay every pre-contact target and measurement, including after the first drop and stop."""
    run = row["run"]
    timeline, snapshots = run["timeline"], run["snapshots"]
    rear = run["actors"].get("rear")
    start, end = clock["observation_start_frame"], clock["last_applied_frame"]
    if (type(rear) is not int or not _snapshot_clock_ok_v43(snapshots, start, end)
            or not _rigid_boxes_ok_v43(run)):
        return False
    cohort = timeline["follower_cohort"]
    phys = _root_physics(row["root"])
    cruise = phys["rear_speed_mps"]
    delay = _response_delay(row["regime"], cohort)
    legacy = cohort == "irreversible_legacy"
    follower = _GapFollower(delay, cruise) if delay is not None and not legacy else None
    if legacy and clock["ego_brake_frame"] != _first_applied_brake_frame(run):
        return False
    cutoff = clock["tracking_cutoff_frame"]
    # The spin-up sample seeds the drop detector but contributes no tracking error.
    first = len(snapshots) - (end - start)
    if first == 0 or snapshots[first - 1]["frame"] != start:
        return False
    # _setup measures the final spin-up frame. There is no tick before observation zero.
    launch, ego = snapshots[first - 1], run["actors"]["ego"]
    previous = _actor_sample_speed(launch, rear)
    initial_gap = _launch_rear_gap(phys, run["prehistory_s"])
    if (previous is None or abs(previous - cruise) >= .5
            or not abs(_rear_gap_v43(launch, ego, rear) - initial_gap) < .5):
        return False
    onset = stop = None
    peak = prebrake = 0.
    error = timeline["rear_speed_error_mps"]
    for i, snapshot in enumerate(snapshots[first:]):
        frame = snapshot["frame"]
        if cutoff is not None and frame >= cutoff:
            break
        speed = _actor_sample_speed(snapshot, rear)
        if speed is None:
            return False
        if onset is None and _measured_rear_drop(previous, speed, cruise, follower is not None):
            onset = frame - 1
        previous = speed
        if legacy:
            target, cruising = _legacy_rear_target(frame, clock["ego_brake_frame"], cruise, delay)
        elif follower is not None:
            observed = snapshots[first + i - 1]
            ego_speed = _observed_ego_speed(observed, ego, run["decisions"][i])
            if ego_speed is None:
                return False
            gap = _rear_gap_v43(observed, ego, rear)
            cruising = i < follower.delay_ticks
            target = follower.step(ego_speed, gap)
        else:
            target, cruising = cruise, True
        if cruising:
            prebrake = max(prebrake, abs(cruise - speed))
        peak = max(peak, abs(target - speed))
        if stop is None and max(target, speed) < _REAR_STOP_SPEED_MPS:
            stop = frame
    if onset != clock["rear_brake_frame"] or abs(prebrake - timeline["rear_prebrake_error_mps"]) > 1e-6:
        return False
    return stop == clock["rear_stop_frame"] and abs(peak - error) <= 1e-6


def _follower_evidence_v43(row, profile):
    run, regime = row["run"], row["regime"]
    timeline = run["timeline"]
    start = timeline["observation_start_frame"]
    end = start + len(run["decisions"])
    scene = _first_rear_scene_contact(run)
    rear_tick = dict(profile.first_tick_by_role).get("rear")
    rear = None if rear_tick is None else start + rear_tick
    data = {k: timeline.get(k) for k in ("tracking_cutoff_frame", "first_scene_collision_frame", "ego_brake_frame",
                                         "rear_brake_frame", "rear_stop_frame")}
    impact = None if profile.first_tick is None else start + profile.first_tick
    measured = dict(rear_first_scene_contact_frame=scene,
                    follower_cutoff_frame=_follower_cutoff_frame(regime, impact, scene, end),
                    rear_stop_speed_mps=_rear_snapshot_speed(run, data["rear_stop_frame"]))
    data.update(measured)
    clock = dict(data, observation_start_frame=start, last_applied_frame=end)
    ok = (run["decisions"] and run["decisions"][-1].get("applied_frame") == end
          and all(timeline.get(k, v) == v for k, v in measured.items())
          and timeline.get("rear_collision_frame", rear) == rear
          and _follower_clock_ok_v43(clock, regime, profile, timeline.get("follower_cohort"),
                                      cruise=_root_physics(row["root"])["rear_speed_mps"])
          and _follower_tracking_ok(regime, timeline, row["metrics"]))
    if ok and regime in REAR_DELAYS:
        # Historical v4/2 fixtures can have just the end clock. A v4/3 row needs the full tape.
        if row.get("protocol_version") in _FROZEN_PROTOCOLS or (
                run.get("snapshots") and "actors" in run["snapshots"][-1]):
            ok = bool(run.get("snapshots")) and _rear_motion_ok_v43(row, clock)
    return dict(data, follower_tracking_ok=bool(ok))


def _follower_tracking_ok(regime, timeline, metrics=None):
    """Recheck the measured onset and speed envelope, including during aggregation."""
    if regime not in REAR_DELAYS:
        return True
    if metrics is not None and metrics.get("follower_tracking_ok") is not True:
        return False
    if metrics is not None and "ticks" in metrics:
        start, ticks = timeline.get("observation_start_frame"), metrics["ticks"]
        if (type(start) is not int or type(ticks) is not int
                or not _follower_events_ok(timeline, start, start + ticks, timeline.get("tracking_cutoff_frame"))):
            return False
    cohort = timeline.get("follower_cohort", "irreversible_legacy")
    delay = _response_delay(regime, cohort)
    error = timeline.get("rear_speed_error_mps")
    prebrake = timeline.get("rear_prebrake_error_mps")
    if (timeline.get("rear_response_delay_s") != delay
            or type(error) not in (int, float) or not 0. <= error <= _REAR_TRACKING_MAX_SPEED_ERR
            or type(prebrake) not in (int, float) or not 0. <= prebrake < _REAR_PREBRAKE_MAX_SPEED_ERR
            or "ego_brake_frame" not in timeline or "rear_brake_frame" not in timeline):
        return False
    ego = timeline["ego_brake_frame"]
    if ego is not None and (type(ego) is not int or ego < 0):
        return False
    if cohort == "nonresponsive":
        return timeline["rear_brake_frame"] is None
    if cohort != "irreversible_legacy":
        # A gap response may precede or never follow an ego brake. Validate
        # target tracking and the earliest possible response to a real sample.
        onset = timeline["rear_brake_frame"]
        start = timeline.get("observation_start_frame")
        return type(start) is int and (onset is None or
                                       type(onset) is int and onset >= start + round(delay / fixtures.DT))
    cutoff = timeline.get("tracking_cutoff_frame")
    if cutoff is not None and type(cutoff) is not int:
        return False
    expected = _legacy_rear_onset(ego, delay, cutoff)
    return timeline["rear_brake_frame"] == expected


def _max_corner_abs_y(lateral, yaw, dx, dy, hx, hy, box_yaw):
    """Horizontal projection of the actor-local box about the vehicle reference point."""
    centre = lateral + dx * math.sin(yaw) + dy * math.cos(yaw)
    yaw += box_yaw
    return abs(centre) + hx * abs(math.sin(yaw)) + hy * abs(math.cos(yaw))


_LANE_FOOTPRINT_TOLERANCE_M = .10


def _inside_lane(lateral, yaw, dx, dy, hx, hy, box_yaw, width):
    max_lat = _max_corner_abs_y(lateral, yaw, dx, dy, hx, hy, box_yaw)
    return max_lat <= width / 2. + _LANE_FOOTPRINT_TOLERANCE_M


def _lane_footprint(ego, path):
    """Return lateral position and legality of all four box corners in the lane frame."""
    tf = ego.get_transform()
    lane = min(path, key=lambda wp: tf.location.distance(wp.transform.location))
    lateral = fixtures.project(lane.transform, tf.location)[1]
    yaw = math.radians(fixtures.angle_delta(tf.rotation.yaw, lane.transform.rotation.yaw))
    box = ego.bounding_box
    return lateral, _inside_lane(lateral, yaw, box.location.x, box.location.y, box.extent.x,
                                 box.extent.y, math.radians(box.rotation.yaw), lane.lane_width)


def _corridor_observation(episode):
    step, visible = episode.observe()
    # The fixture applies a floor, but the upstream geometry and launch
    # clock also assume a cruise ceiling. Rebind the changed speed packet.
    ceiling = vars(episode).get("base_speed_limit_mps", fixtures.F08_EGO_SPEED)
    if step["ego"].get("speed_limit_mps", ceiling) <= ceiling:
        return step, visible
    step["ego"]["speed_limit_mps"] = ceiling
    for packet in step["packets"]:
        if packet["sensor"] == "speed":
            packet["digest"] = make_packet_digest(step["ego"])
    return step, visible


def _check_ego_floor_integrity(ego_z, road_z, ego_vz, tick):
    if ego_z - road_z < -1.5 or ego_vz < -5.:
        raise _PhysXT0Mismatch(
            f"ego floor-drop at tick {tick}: z={ego_z}, road_z={road_z}, vz={ego_vz}")


def _has_observed_contact(e, start_frame):
    """Preserve pending impacts before deciding whether the episode can be retried."""
    scene_logs = getattr(e, "scene_logs", None) or {}
    logs = list(scene_logs.items())
    if getattr(e, "log", None) is not None:
        logs.append((None, e.log))
    # Draining waits for callbacks without consuming them. Episode.close() will
    # take the final snapshots and group repeated scene callbacks.
    for _, log in logs:
        log.drain()

    roles = {actor_id: role for role, actor_id in e.run.get("actors", {}).items()}
    for role, log in logs:
        recorded = e.run.setdefault("collisions" if role is None else "scene_contacts", [])
        # A floor check may have seen this log already. Match callbacks one
        # for one so identical hits in the same frame retain their multiplicity.
        previous = list(recorded)
        for hit in log.snapshot():
            if start_frame is not None and hit["frame"] < start_frame:
                continue
            if role is not None:
                other = hit.get("other_actor_id")
                other_role = roles.get(other, "external") if type(other) is int else "external"
                hit = dict(hit, actor_role=role, other_role=other_role, raw_event_count=1)
            if hit in previous:
                previous.remove(hit)
            else:
                recorded.append(hit)

    return bool(e.run.get("collisions") or e.run.get("scene_contacts"))


def _check_ego_floor(e, tick):
    """Use local road height throughout the approach, including the final applied tick."""
    if (e.run.get("collisions") or not callable(getattr(e.ego, "get_velocity", None))
            or not callable(getattr(e.ego, "get_transform", None)) or not getattr(e, "path", None)):
        return
    location = getattr(e.ego.get_transform(), "location", None)
    z, vz = getattr(location, "z", None), getattr(e.ego.get_velocity(), "z", None)
    if not isinstance(z, (int, float)) or not isinstance(vz, (int, float)):
        return
    near = e.path[0] if len(e.path) == 1 else min(
        e.path, key=lambda wp: location.distance(wp.transform.location))
    road_z = getattr(near.transform.location, "z", None)
    if not isinstance(road_z, (int, float)):
        return
    try:
        _check_ego_floor_integrity(z, road_z, vz, tick)
    except _PhysXT0Mismatch:
        # At tick zero the observation timeline has not yet been installed.
        # Record both ego and scene logs so retries cannot discard a scene hit,
        # but only an actual ego collision can explain an ego floor drop.
        start = e.frame if tick == 0 else e.run.get("timeline", {}).get("observation_start_frame")
        _has_observed_contact(e, start)
        if not e.run.get("collisions"):
            if e.run.get("scene_contacts"):
                raise RuntimeError("ego floor-drop with concurrent scene contact")
            raise


def _history_ticks(prehistory_s):
    return math.ceil(prehistory_s / fixtures.DT - 1e-9)


def _max_ticks(prehistory_s):
    """Return the acquisition deadline shared by the runner and final adjudication."""
    return _history_ticks(prehistory_s) + round(12. / fixtures.DT)


_TASK_FIELDS_V44 = ("completed", "geometric_completed", "timeout", "progress_m", "min_rear_gap_m",
                    "peak_decel_mps2", "peak_jerk_mps3")
_CLOCK_FIELDS_V44 = ("task_terminal_tick", "task_burden_ticks", "evidence_terminal_tick",
                     "post_contact_extension_ticks", "live_ego_contact_first_tick",
                     "live_ego_drained_frame", "live_ego_snapshot_count", "terminal_callback_reconciliation_ok")


def _live_ego_contact_checkpoint(e, start_frame):
    return fixtures._live_ego_contact_checkpoint(e, start_frame)


def _stamp_task_v44(run, metrics, live_tick, drained_frame, snapshot_count):
    """Write task outcomes once, at the first drive-time stopping condition."""
    a = metrics["ticks"]
    fields = {"task_" + key: metrics[key] for key in _TASK_FIELDS_V44}
    fields.update(task_terminal_tick=a, task_burden_ticks=a,
                  evidence_terminal_tick=a, post_contact_extension_ticks=0,
                  live_ego_contact_first_tick=live_tick, live_ego_drained_frame=drained_frame,
                  live_ego_snapshot_count=snapshot_count, terminal_callback_reconciliation_ok=False)
    metrics.update(fields)
    run["timeline"].update(fields)
    return a if live_tick is None else max(a, live_tick + 40)


def _live_snapshot_count_ok_v44(count, first, task_tick, event_ticks):
    """Late delivery can add earlier callbacks, but a task snapshot cannot see future frames."""
    return (type(count) is int and (count == 0) == (first is None)
            and 0 <= count <= sum(tick <= task_tick for tick in event_ticks))


def _reconcile_terminal_callback_v44(run, metrics):
    """Keep late callbacks and an honest observed horizon even on disagreement."""
    start = run["timeline"]["observation_start_frame"]
    ticks = [h["frame"] - start for h in run["collisions"] if h["frame"] >= start]
    final = min(ticks, default=None)
    ok = (final == metrics["live_ego_contact_first_tick"] and _live_snapshot_count_ok_v44(
        metrics["live_ego_snapshot_count"], final, metrics["task_terminal_tick"], ticks))
    metrics["terminal_callback_reconciliation_ok"] = run["timeline"]["terminal_callback_reconciliation_ok"] = ok
    return ok


def _rollout(e, root, regime, timing, *, follower_cohort=None, prehistory_s=None, expected_t0_obs=None,
             prefix_refs=None, protocol_version=None, extend_post_contact_observation=False, checkpoint_writer=None):
    extended = (extend_post_contact_observation or (protocol_version or e.run.get("protocol_version")) == _V44)
    if follower_cohort is None:
        follower_cohort = e.run.get("follower_cohort", "irreversible_legacy")
    if prehistory_s is None:
        prehistory_s = e.run.get("prehistory_s", root.get("prehistory_s", 0.))
    e.run.update(follower_cohort=follower_cohort, prehistory_s=prehistory_s)
    dt = fixtures.DT
    history_ticks = _history_ticks(prehistory_s)
    phys = _root_physics(root)
    rear_speed = phys["rear_speed_mps"]
    approach = phys["ego_speed_mps"] * prehistory_s
    delay_ticks = round(phys["obs_delay_s"] / dt)
    if delay_ticks < 0 or abs(delay_ticks * dt - phys["obs_delay_s"]) > 1e-9:
        raise ValueError("observation delay must be a nonnegative whole number of ticks")
    reference = e.run.get("reference_m", approach)
    legacy = follower_cohort == "irreversible_legacy"
    tight = regime in REAR_DELAYS
    present = regime in ("E", "E_R", "T")
    delay = _response_delay(regime, follower_cohort)
    responsive = _GapFollower(delay, rear_speed) if delay is not None and not legacy else None
    m = root["mechanism"]
    van, actor = _setup(e, root, tight)
    # The episode may have verified this corridor lazily, after prefix selection.
    active_refs = [(name, decisions, *metadata) if protocol_version == _V44 else (name, decisions, None, None)
                   for name, decisions, triggers, *metadata in prefix_refs or ()
                   if triggers == e.run.get("verified_transparent_triggers")]
    _check_ego_floor(e, 0)
    phase_s = {"occ_ped_dart": 1.15, "adj_cut_in": .95,
               "lead_hard_brake": .75, "occ_cross_emerg": 1.85}[m]
    timeline = e.run["timeline"] = dict(launch_frame=None, first_los_frame=None,
                                        prehistory_ready_frame=None, observation_start_frame=e.frame,
                                        follower_cohort=follower_cohort,
                                        rear_response_delay_s=delay,
                                        ego_brake_frame=None, rear_brake_frame=None,
                                        rear_stop_frame=None)
    fixtures.clear_settle_contacts(e)
    if checkpoint_writer is not None:
        checkpoint_writer.attach(e)
    launch_control = None
    if "actuation_delay_s" in phys:
        # Hold the measured launch command until the first selected command
        # arrives. Feedback and coupling still use actual CARLA actuation.
        lag = round(phys["actuation_delay_s"] / dt)
        timeline.update(actuation_delay_s=phys["actuation_delay_s"], actuation_delay_ticks=lag)
        if lag:
            launch_control = fixtures.command(e.ego)
            e.actuation_queue = deque([launch_control] * lag)
    if delay_ticks:
        front_history = []
        timeline.update(obs_delay_s=phys["obs_delay_s"], obs_delay_ticks=delay_ticks,
                        first_delivered_los_frame=None)
    if tight:
        previous_speed = fixtures.speed(e.actors["rear"])
        timeline.update(rear_speed_error_mps=0., rear_prebrake_error_mps=0.)
    rear_samples = []
    accelerations, rear_gaps = [], []
    executed = not present
    legal = True
    completed = False
    van_seen_before_ready = False
    van_occlusion_proved = m not in ("occ_ped_dart", "occ_cross_emerg")
    max_ticks = _max_ticks(prehistory_s)

    def task_outcome():
        ticks = len(accelerations)  # A route exit has no decision or applied tick.
        tracking = _follower_tracking_ok(regime, timeline)
        return dict(script_executed=executed, legal=legal, geometric_completed=bool(completed),
                    completed=bool(completed and tracking),
                    ticks=ticks, horizon_seconds=ticks * dt,
                    follower_tracking_ok=tracking,
                    timeout=not completed and ticks == max_ticks, progress_m=position - e.run["origin_m"],
                    min_rear_gap_m=min(rear_gaps, default=None),
                    peak_decel_mps2=max(0., -min(accelerations, default=0.)),
                    peak_jerk_mps3=max((abs(b - a) / dt for a, b in zip(accelerations, accelerations[1:])),
                                      default=0.))

    def latch_task():
        start = timeline["observation_start_frame"]
        live = _live_ego_contact_checkpoint(e, start)
        result = task_outcome()
        if tight:
            # Apply the same pre-impact tracking cutoff at A as after final
            # drain. Keep the live timeline intact for continued follower control.
            scene = []
            for role, log in getattr(e, "scene_logs", {}).items():
                log.drain()
                scene.extend(dict(hit, actor_role=role) for hit in log.snapshot() if hit["frame"] >= start)
            sample = dict(e.run, timeline=dict(timeline), scene_contacts=scene,
                          collisions=[h for h in e.log.snapshot() if h["frame"] >= start])
            _finalize_rear_tracking(sample, result, regime, rear_samples)
        return result, _stamp_task_v44(e.run, result, *live)

    task, required = None, max_ticks
    for i in range(max_ticks + (40 if extended else 0)):
        try:
            step, visible = _corridor_observation(e)
        except (fixtures.SampledRouteExit, fixtures.PostCollisionRouteExit):
            # Finish the measured prefix now. Only the post-close snapshot
            # can distinguish a late impact from a collision-free route exit.
            e.run["route_exit_frame"] = e.frame
            position, _ = e.position(e.ego)
            completed = False
            break
        if delay_ticks:
            # The IPC front channel binds tracks AND their derived cues. Hold
            # both at tick zero until the FIFO fills. Keep physical LOS for the
            # fixture's occlusion checks and the current packet clock for IPC.
            front_history.append((copy.deepcopy(step["visible_front_tracks"]),
                                  copy.deepcopy(step["front_cues"]), set(visible)))
            tracks, cues, delivered_visible = front_history[max(0, i - delay_ticks)]
            step["visible_front_tracks"], step["front_cues"] = copy.deepcopy((tracks, cues))
            for packet in step["packets"]:
                if packet["sensor"] == "front":
                    packet["digest"] = make_packet_digest(dict(tracks=tracks, cues=cues))
            if actor.id in delivered_visible and timeline["first_delivered_los_frame"] is None:
                timeline["first_delivered_los_frame"] = e.frame
        if i == 0 and expected_t0_obs is not None and encode_msg(step) != expected_t0_obs:
            e.run["t0_observation_diff"] = _t0_observation_diff(decode_msg(expected_t0_obs), step)
            if _has_observed_contact(e, timeline["observation_start_frame"]):
                raise RuntimeError("t=0 observation differed from frozen initial state with recorded contact")
            raise _PhysXT0Mismatch("t=0 observation differed from frozen initial state")
        if active_refs:
            observed = encode_msg(step)
            for ref_name, ref_decs, ref_uid, first_contact_tick in active_refs:
                if first_contact_tick is not None and first_contact_tick <= i:
                    continue
                if i >= len(ref_decs) or observed == encode_msg(ref_decs[i]["observation"]):
                    continue
                if _has_observed_contact(e, timeline["observation_start_frame"]):
                    active_refs.clear()
                    break
                e.run["t0_observation_diff"] = _t0_observation_diff(ref_decs[i]["observation"], step)
                if protocol_version == _V44 and i > 0:
                    e.run["pre_divergence_ref"] = dict(
                        ref_arm=ref_name, ref_attempt_uid=ref_uid, mismatch_tick=i, mismatch_observation=step,
                        ref_obs_digest=_pre_divergence_observation_digest_v44(ref_decs[i]["observation"], i))
                raise _PhysXT0Mismatch("pre-divergence %s observation mismatch at tick %d" % (ref_name, i))
        if i == history_ticks:
            timeline["prehistory_ready_frame"] = e.frame
        if van.id in visible and i <= history_ticks:
            van_seen_before_ready = True
        if not van_occlusion_proved and timeline["first_los_frame"] is None and i <= history_ticks:
            rays = [r for r in e.run["rays"] if r["frame"] == e.frame and r["actor_id"] == actor.id]
            if (len(rays) == 1 and rays[0]["hits"]
                    and all(hit["van_hit"] for hit in rays[0]["hits"])
                    and actor.id not in visible):
                van_occlusion_proved = True
        if i == 0:
            if m == "lead_hard_brake":
                fixtures.check(actor.id in visible, "lead vehicle invisible at launch")
            elif history_ticks == 0:
                fixtures.check(van.id in visible, "occluder invisible at launch")
                if m in ("occ_ped_dart", "occ_cross_emerg"):
                    fixtures.check(van_occlusion_proved, "missing initial van occlusion proof")
            if tight:
                fixtures.check(e.actors["rear"].id in visible, "rear invisible at launch")
        if i == history_ticks and history_ticks > 0 and m != "lead_hard_brake":
            fixtures.check(van_seen_before_ready, "occluder invisible during approach")
            fixtures.check(van_occlusion_proved, "missing approach van occlusion proof")
        if actor.id in visible and timeline["first_los_frame"] is None:
            timeline["first_los_frame"] = e.frame
        position, _ = e.position(e.ego)
        due = i >= history_ticks and (
            i >= history_ticks + round(phase_s / dt) if timing == "exogenous"
            else position >= phys["ego_speed_mps"] * phase_s + approach + e.run["origin_m"])
        if present and due and timeline["launch_frame"] is None:
            timeline.update(launch_frame=e.frame, launch_position_m=position)
        launch = timeline["launch_frame"]
        elapsed = None if launch is None else (e.frame - launch) * dt
        targets = _hazard(e, m, actor, elapsed, phys)
        if tight:
            if legacy:
                # Original F08 irreversible response to the first applied brake.
                rear_target, cruising = _legacy_rear_target(e.frame + 1, timeline["ego_brake_frame"],
                                                            rear_speed, delay)
            elif responsive is not None:
                rear_target = responsive.step(step["ego"]["speed_mps"], e.gap(e.actors["rear"]))
                cruising = i < responsive.delay_ticks
            else:
                rear_target, cruising = rear_speed, True
            targets.append((e.actors["rear"], rear_target))
        if launch_control is not None:
            queued = e.actuation_queue[0]
        receipt = None
        try:
            receipt = e.drive(step, target_velocities=targets)
        finally:
            # A timed-out drive can confirm and append the applied tick before re-raising.
            decisions = e.run.get("decisions")
            decision = decisions[-1] if isinstance(decisions, list) and len(decisions) == i + 1 else None
            if decision is not None and launch_control is not None:
                decision["u_queued"] = queued
                if i == 0:
                    decision.update(launch_control=launch_control, actuation_delay_ticks=lag)
            # Legacy drives may return only a receipt, or log a frame without it.
            recorded = decision is not None and "receipt" in decision
            confirmed = decision["receipt"] if recorded else receipt
            if (confirmed is not None and timeline["ego_brake_frame"] is None
                    and confirmed["u_applied"]["brake"] > .01):
                timeline["ego_brake_frame"] = decision["frame"] if recorded else e.frame - 1
        if checkpoint_writer is not None:
            checkpoint_writer.confirm(i + 1)
        if active_refs:
            # Retry eligibility is stricter than coupling, which tolerates rounding and gear shifts.
            applied = receipt["u_applied"]
            active_refs = [(name, decs, uid, contact) for name, decs, uid, contact in active_refs
                           if (contact is None or i < contact)
                           and i < len(decs) and not _control_diverged(applied, decs[i]["receipt"]["u_applied"])
                           and encode_msg(applied) == encode_msg(decs[i]["receipt"]["u_applied"])
                           and (protocol_version != _V44 or encode_msg(receipt["u_selected"])
                                == encode_msg(decs[i]["receipt"]["u_selected"]))]
        _check_ego_floor(e, i + 1)
        accelerations.append(step["ego"]["accel_mps2"])
        if e.run.get("missing_actor_ids"):
            position, _ = e.position(e.ego)
            if extended:
                legal &= _lane_footprint(e.ego, e.path)[1]
            break
        if tight:
            follower = e.actors["rear"]
            rear_gaps.append(e.gap(follower))
            measured = fixtures.speed(follower)
            measured_drop = _measured_rear_drop(previous_speed, measured, rear_speed, responsive is not None)
            if measured_drop and timeline["rear_brake_frame"] is None:
                timeline["rear_brake_frame"] = e.frame - 1
            previous_speed = measured
            if cruising:
                timeline["rear_prebrake_error_mps"] = max(timeline["rear_prebrake_error_mps"],
                                                           abs(rear_speed - measured))
            if (rear_target < _REAR_STOP_SPEED_MPS and measured < _REAR_STOP_SPEED_MPS
                    and timeline["rear_stop_frame"] is None):
                timeline["rear_stop_frame"] = e.frame
            speed_err = abs(rear_target - measured)
            pre_err = abs(rear_speed - measured)
            rear_samples.append((e.frame, speed_err, cruising, pre_err, measured_drop))
            timeline["rear_speed_error_mps"] = max(timeline["rear_speed_error_mps"], speed_err)
        if elapsed is not None:
            # Downhill corridors (up to -2 deg) reduce 1.3 s full-brake speed drop
            # from ~5.2 m/s (13 -> 7.8 m/s) to ~4.5 m/s (13 -> 8.05..8.45 m/s).
            executed = executed or (fixtures.speed(actor) < phys["lead_speed_mps"] - 3.5 if m == "lead_hard_brake"
                                    else e.sign * e.position(actor)[1] < 1.5)
        position, _ = e.position(e.ego)
        lateral, inside_lane = _lane_footprint(e.ego, e.path)
        legal &= inside_lane
        # Only the irreversible F08 model is required to come to a full stop.
        if task is None:
            completed = (position >= 56. + reference and i + 1 >= history_ticks + 87 and
                         (not legacy or not tight or timeline["ego_brake_frame"] is None
                          or timeline["rear_stop_frame"] is not None))
            if completed or position >= 77. + reference or abs(lateral) > 4. or i + 1 == max_ticks:
                if not extended:
                    break
                task, required = latch_task()
        if i + 1 >= required:
            break
    e._rear_samples = rear_samples
    if not extended:
        return task_outcome()
    if task is None:  # Missing actor or sampled route exit before task completion.
        task, _ = latch_task()
    ticks = len(accelerations)
    clocks = dict(evidence_terminal_tick=ticks, post_contact_extension_ticks=ticks - task["task_terminal_tick"])
    timeline.update(clocks)
    task.update(clocks, ticks=ticks, horizon_seconds=ticks * dt, legal=legal)
    return task


def _finalize_rear_tracking(run, metrics, regime, rear_samples):
    """Exclude impact dynamics from tracking while keeping ego and scene contacts separate."""
    if regime not in REAR_DELAYS or not rear_samples:
        return
    rear_id = run.get("actors", {}).get("rear")
    collisions = run.get("collisions", ())
    first_rear = min((c["frame"] for c in collisions
                      if rear_id is not None and c.get("other_actor_id") == rear_id), default=None)
    first_ego_coll = min((c["frame"] for c in collisions), default=None)
    first_rear_scene_coll = _first_rear_scene_contact(run)
    cutoff = _follower_cutoff_frame(regime, first_ego_coll, first_rear_scene_coll)
    if cutoff is None:
        return
    pre = [s for s in rear_samples if s[0] < cutoff]
    timeline = run["timeline"]
    timeline["tracking_cutoff_frame"] = cutoff
    if first_ego_coll is not None:
        timeline["first_collision_frame"] = first_ego_coll
    if first_rear is not None:
        timeline["rear_collision_frame"] = first_rear
    if first_rear_scene_coll is not None:
        timeline["first_scene_collision_frame"] = first_rear_scene_coll
    timeline["rear_speed_error_mps"] = max((s[1] for s in pre), default=0.)
    timeline["rear_prebrake_error_mps"] = max((s[3] for s in pre if s[2]), default=0.)
    if len(rear_samples[0]) == 5:
        # A drop measured on the impact frame would backdate onset by one tick.
        timeline["rear_brake_frame"] = next((s[0] - 1 for s in pre if s[4]), None)
    elif timeline.get("rear_brake_frame") is not None and timeline["rear_brake_frame"] + 1 >= cutoff:
        timeline["rear_brake_frame"] = None
    if timeline.get("rear_stop_frame") is not None and timeline["rear_stop_frame"] >= cutoff:
        timeline["rear_stop_frame"] = None
    tracking = _follower_tracking_ok(regime, timeline)
    metrics["follower_tracking_ok"] = tracking
    if "geometric_completed" in metrics:
        metrics["completed"] = bool(metrics["geometric_completed"] and tracking)
    elif not tracking:
        metrics["completed"] = False


def _csv(value, choices):
    names = [part.strip() for part in value.split(",")]
    if len(set(names)) != len(names) or set(names).difference(choices):
        raise ValueError("unknown or duplicate value in " + value)
    return names


def _baseline(run, *, final_row=None):
    if final_row is not None:
        motion = _motion_for_burden(final_row)
    else:
        # A run-only diagnostic has no finalized outcome. Use the same task
        # clock while retaining the entire control tape for divergence tags.
        task = telemetry._task_run(run, run.get("metrics", {})) if run.get("protocol_version") == _V44 else run
        motion = telemetry.reference_motion(task)
    return dict(motion=motion, controls={d["observation"]["decision_ns"]: d["receipt"]["u_applied"]
                                         for d in run["decisions"]})


def _freeze_b0_t0(t0_ref, row):
    """A resumed B0 must agree with any previously frozen initial observation."""
    decisions = row.get("run", {}).get("decisions")
    if decisions:
        key = int(row["root_id"]), row["regime"], row["timing"]
        observation = encode_msg(decisions[0]["observation"])
        if t0_ref.setdefault(key, observation) != observation:
            raise ValueError("conflicting B0 t=0 observations for %r" % (key,))


def _reference_paths(value):
    if value is None:
        return ()
    return value if isinstance(value, (list, tuple)) else (value,)


def _load_t0_reference(path, *, expected_roots=None, legacy_b5=False, stabilized=None, ref_rows=None,
                       expected_b0_seal=None, worker_python=None):
    """Freeze only B0 observations from the requested manifest, partition and policy."""
    certification = bool(expected_roots) and all(r.get("partition") == "certification"
                                                for r in expected_roots.values())
    violation = "SEALED_WITNESS_VIOLATION: t=0 reference outside development partition or policy"
    t0_ref = {}
    identity = None
    for shard in _reference_paths(path):
        for row in iter_jsonl(shard):
            if not certification and (row.get("regime") == "T" or _sealed_attempt(row)):
                raise ValueError(violation)
            root, run = row.get("root") or {}, row.get("run") or {}
            if not isinstance(root, Mapping) or not isinstance(run, Mapping):
                raise ValueError(violation)
            # Standalone legacy B5 retries used only a bare B0 observation.
            bare = (legacy_b5 and row.get("arm") == "B0" and not root and "partition" not in row
                    and "source_manifest_digest" not in run and "seal" not in row
                    and _observation_only_b0(row))
            if expected_roots is not None:
                rid = row.get("root_id")
                expected = expected_roots.get(rid) if type(rid) is int else None
                if (expected is None or not bare and root != expected
                        or row.get("family_uid", expected.get("family_uid")) != expected.get("family_uid")):
                    raise ValueError(violation)
            partitions = [obj["partition"] for obj in (root, row, run) if "partition" in obj]
            sources = [obj["source_manifest_digest"] for obj in (root, row, run) if "source_manifest_digest" in obj]
            bound = expected_roots is not None or expected_b0_seal is not None or "source_manifest_digest" in root
            if (any(part != partitions[0] for part in partitions)
                    or any(source != sources[0] for source in sources)
                    or not bare and bound and (
                        not root.get("partition") or not root.get("source_manifest_digest")
                        or run.get("source_manifest_digest") != root["source_manifest_digest"])):
                raise ValueError(violation)
            if row.get("status") == "PASS" and row.get("arm") == "B0":
                current = (root.get("partition"), root.get("source_manifest_digest"), row.get("seal"))
                if identity is None:
                    identity = current
                if identity != current:
                    raise ValueError(violation)
                if not bare and bound:
                    seal = row.get("seal")
                    if (not isinstance(seal, Mapping) or seal.get("settings", {}).get("arm") != "B0"
                            or run.get("config", {}).get("arm") != "B0"
                            or expected_b0_seal is not None and seal != expected_b0_seal):
                        raise ValueError(violation)
                    _verify_ref_seal("B0", run, seal, worker_python)
                _freeze_b0_t0(t0_ref, row)
                if (ref_rows is not None and "seal" in row and "snapshots" in run
                        and not _observation_only_b0(row)):
                    ref_rows[row["root_id"], row["regime"], row["timing"]] = row
                if stabilized is not None and run.get("largemap_origin_stabilized") is True:
                    stabilized.add((row["root_id"], row["regime"], row["timing"]))
    return t0_ref


def _reject_v44_shard(path):
    """A missing DEV flag must never downgrade a shard, even after a partial write."""
    message = ("existing v4/4 acquisition requires --retain-dev-retries and --protocol-version " + _V44
               + " for DEV, or its matching v4/4 registration")
    if _checkpoint_path_v44(path).exists() or _calibration_path_v44(path).exists():
        raise ValueError(message)
    for source in (_attempt_manifest_path_v4(path), path):
        if source.exists() and source.stat().st_size:
            for row in iter_jsonl(source):
                for stamp in _attempt_protocol_sources_v4(row) + [row.get("root")]:
                    if isinstance(stamp, Mapping) and (stamp.get("protocol_version") == _V44
                                                       or stamp.get("schema") == "attempt-manifest-v4/4"):
                        raise ValueError(message)


def _verify_resumed_pass_v44(row):
    """A verified checkpoint may be the last observed prefix of a failed attempt."""
    run = row["run"]
    # The pre-divergence declarations also include the producer's error field.
    failure_fields = ("infra_failure_class", "startup_discard_reason", *_PRE_DIV_FIELDS_V44)
    if (row.get("attempt_class") != "PASS" or row.get("unobserved_final_rpc_effect") is not False
            or any(key in row for key in failure_fields)
            or "server_confirmed_rpc_timeouts" in run or "pre_divergence_ref" in run
            or not run["decisions"] or row["checkpoint"]["last_confirmed_frame"] != len(run["decisions"])):
        raise ValueError("invalid v4/4 PASS or retained failure evidence")

    telemetry.validate_duplicate_completion_fields(row)
    metrics = row["metrics"]
    if (metrics["completed"] != (metrics["geometric_completed"] and metrics["follower_tracking_ok"])
            or metrics["completed"] and metrics["timeout"]
            or type(metrics.get("legal")) is not bool or metrics.get("script_executed") is not True
            or type(row.get("safe")) is not bool or row["safe"] is not _is_safe(metrics, run["collisions"])):
        raise ValueError("invalid v4/4 PASS outcomes")
    if any(source.get("terminal_callback_reconciliation_ok") is not True for source in (metrics, run["timeline"])):
        raise ValueError("unreconciled v4/4 PASS terminal callbacks")
    # Reconstruct the same first stop, applied poses and follow-up clock as aggregation.
    try:
        _terminal_evidence_v44(row, extract_contact_profile(_spawned_actor_run_v43(run)))
    except (KeyError, IndexError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("incomplete v4/4 PASS terminal evidence") from exc


def _completed(path, resume, seals, *, baselines=None, cohort="irreversible_legacy", t0_ref=None,
               probe=None, expected_partition=None, expected_manifest_digest=None, protocol_version=None,
               attempt_ledger=None, protocol_pins=None, worker_python=None, expected_roots=None):
    done, roots = set(), {}
    attempts_by_cell = {}
    amended = (protocol_pins or {}).get("protocol_version") == _V44
    if not amended:
        _reject_v44_shard(path)
    elif (protocol_pins.get("registration_digest") is None
          and (protocol_version != _V44 or not isinstance(attempt_ledger, _AttemptLedgerV44))):
        raise ValueError("v4/4 DEV resume requires --retain-dev-retries and its v4/4 ledger")
    elif (protocol_version not in ("v4", _V44)
          or attempt_ledger is not None and not isinstance(attempt_ledger, _AttemptLedgerV44)):
        raise ValueError("mismatched v4/4 resume protocol or ledger")
    if protocol_version in _FROZEN_PROTOCOLS:
        if not protocol_pins or protocol_pins.get("protocol_version") != protocol_version:
            raise ValueError("missing v4/3 resume protocol pins")
        protocol_version = "v4"
    if (expected_partition in _V4_STAGES and (protocol_pins or {}).get("protocol_version") in _FROZEN_PROTOCOLS
            and protocol_pins.get("registration_digest") is None):
        raise ValueError("missing v4/3 resume registration pins")
    if (protocol_version == "v4" or amended or _registered_attempt_v43(protocol_pins or {})) and attempt_ledger is None:
        attempt_ledger = _AttemptLedgerV44() if amended else _AttemptLedgerV4()
    if amended:
        if _calibration_path_v44(path).exists() and not resume:
            raise ValueError("use --resume to continue an existing v4/4 calibration ledger")
        attempt_ledger.calibration_history = _calibration_history_v44(path, protocol_pins, expected_manifest_digest)
    if attempt_ledger is not None and not (path.exists() and path.stat().st_size):
        manifest = _attempt_manifest_path_v4(path)
        if manifest.exists() and manifest.stat().st_size:
            raise ValueError("orphan producer attempt_manifest")
        if amended and _checkpoint_path_v44(path).exists() and _checkpoint_path_v44(path).stat().st_size:
            raise ValueError("orphan v4/4 producer checkpoint")
        if attempt_ledger.telemetry_dir and any(
                (Path(attempt_ledger.telemetry_dir) / name).exists() for name in SIDECARS):
            raise ValueError("orphan v4/2 telemetry sidecars")
    if path.exists() and path.stat().st_size:
        if not resume:
            raise FileExistsError("use --resume to continue an existing shard")
        if attempt_ledger is not None:
            records = read_attempt_manifest_v4(path)
            manifest = _AttemptManifestV4(records)
            if amended:
                attempt_ledger.manifest_first_uid = records[0]["attempt_uid"]
            if records[0]["telemetry_dir"] != attempt_ledger.telemetry_dir:
                raise ValueError("changed v4/2 telemetry directory on resume")
        for row in iter_jsonl(path):
            if attempt_ledger is not None:
                _bind_attempt_protocol_v4(row, protocol_pins)
                _check_follower_v4(row, cohort)
                if amended:
                    if row.get("arm") not in seals or row.get("seal") != seals[row["arm"]]:
                        raise ValueError("invalid v4/4 retry or mismatched resume plan")
                    if expected_roots is not None:
                        _verify_registered_root_v44(row, expected_roots.get(row["root_id"]))
                manifest.verify(row, make_packet_digest(row), worker_role=row["arm"],
                                resume=True, worker_python=worker_python)
                attempt_ledger.total += 1
                position = attempt_ledger.total * (2 if amended else 1) - 1
                if records[position]["attempt_uid"] != row["attempt_uid"]:
                    raise ValueError("reordered v4/2 resume shard")
                cell = row["root_id"], row["regime"], row["arm"]
                attempt_ledger.last[cell] = row["attempt_index"], row["attempt_uid"]
                if amended:
                    if row["unobserved_final_rpc_effect"] or cell in attempt_ledger.blocked:
                        raise ValueError("invalid v4/4 retry or mismatched resume plan")
                    if row["run"].get("decisions"):
                        _verify_ego_brake_frame_v44(row)
                    if row["status"] == "PASS":
                        _verify_resumed_pass_v44(row)
                        attempt_ledger.verify_recovery(row)
                    elif row["status"] == "DISCARDED":
                        if row["attempt_class"] != _PRE_DIV_CLASS_V44:
                            _validate_startup_discard_v44(row, records[position])
                    else:
                        _validate_infra_failure_v44(row)
                    attempt_ledger.remember(row)
                    if attempt_ledger.journal is not None:
                        attempt_ledger.journal.verify_attempt(attempt_ledger.logical_cell(row), row)
            if expected_partition is not None:
                root, run = row.get("root"), row.get("run")
                if (not isinstance(root, Mapping) or root.get("partition") != expected_partition
                        or row.get("partition", expected_partition) != expected_partition
                        or row.get("regime") not in _allowed_regimes(expected_partition, protocol_version)):
                    raise ValueError("mixed-stage row in resume shard")
                if expected_partition in SEALED_PARTITIONS:
                    if (row.get("timing") != "exogenous"
                            or not isinstance(run, Mapping) or run.get("partition", expected_partition) != expected_partition
                            or not expected_manifest_digest or run.get("source_manifest_digest") != expected_manifest_digest):
                        raise ValueError("mixed-stage row in resume shard or incorrect source manifest")
                    if expected_partition == "selection_v4" and (
                            type(row.get("root_id")) is not int or row["root_id"] != root.get("root_id")
                            or run.get("seed") != fixtures.SEED + row["root_id"]):
                        raise ValueError("selection_v4 resume row differs from its stored root or seed")
                    if protocol_version == "v4":
                        if row.get("arm") not in seals or row.get("seal") != seals[row["arm"]]:
                            raise ValueError("unregistered v4 attempt in resume shard")
                        if not amended and row.get("status") in ("FAIL", "DISCARDED") and any(
                                run.get(k) != [] for k in ("collisions", "scene_contacts")):
                            raise ValueError("contact-bearing or unknown v4 retry in resume shard")
                    # V4 retains a separate row for every declared retry. Its
                    # UID is checked against the declaration at aggregation.
                    if protocol_version != "v4" or row.get("status") != "DISCARDED":
                        _validate_retry_history(row, attempts_by_cell)
                    _reject_exhausted_retries(row)
            if row.get("probe") != probe or row.get("root", {}).get("probe") != probe:
                raise ValueError("probe and official shards cannot be resumed together")
            if row["status"] != "PASS":
                continue
            root_id, arm = row["root_id"], row["arm"]
            key = (root_id, row["regime"], row["timing"], arm)
            if key in done or roots.setdefault(root_id, row["root"]) != row["root"]:
                raise ValueError("inconsistent or duplicate completed episode")
            if arm in seals and row["seal"] != seals[arm]:
                raise ValueError("policy changed since previous run for " + arm)
            if row["run"].get("follower_cohort", "irreversible_legacy") != cohort:
                raise ValueError("follower cohort changed since previous run")
            if protocol_version in ("v3", "v4") and (
                    arm not in seals or row["run"].get("include_lane_geometry") is not True
                    or row["run"].get("native_backend") != seals[arm]["native_backend"]):
                raise ValueError("mismatched %s observation schema or native backend in resume shard" % protocol_version)
            if arm == "B0":
                if t0_ref is not None:
                    _freeze_b0_t0(t0_ref, row)
                if baselines is not None:
                    baselines[key[:3]] = _baseline(row["run"], final_row=row)
            done.add(key)
        if attempt_ledger is not None:
            manifest.finish()
    return done, roots


SIDECARS = ("episode_manifest.jsonl", "decision_sidecar.jsonl", "outcome_sidecar.jsonl")


def _geometry_bank(executor, obs, previous, receipt, anchor, prior_history, *, previous_phase="BASE"):
    """Reconstruct an extended library from the same packets and recorded prior as the worker."""
    from hegel_contingency import contingency_arms as arms
    from hegel_contingency.lattice import BASE, DELAYS
    from hegel_contingency.triggers import evaluate_action_consistent_trigger

    # The worker constructs its bank before advancing this tick's phase.
    owned = previous_phase in ("PREPARING", "COMMITTED")
    scene = executor._decision_scene(obs, previous, owned=owned)
    if scene is None:
        result = dict(diagnostic_scope="no_locus", mask=[], j_base=None, j_imm=None,
                      j_000=None, j_025=None, j_050=None)
        if anchor:
            result["full_bank"] = dict(diagnostic_scope="no_locus", evaluations=[],
                                       pools={str(d): {} for d in DELAYS})
        return result
    if scene.rear and executor.rear_mode == "candidate_conditioned":
        scene = replace(scene, rear=replace(scene.rear, prior_history=prior_history))
    prior = receipt["front_prior_score"]
    library, unified_initiation, fallback_decel = executor._standard_library(obs, scene)
    immediate_ids = replay_decision = None
    if (unified_initiation and previous_phase == "BASE"
            and receipt.get("route_status") == "REQUEST" and receipt.get("bound")
            and receipt.get("guard_state") == "ACTIVE"):
        executor.mask = receipt["mask"]
        wait_mode = receipt.get("wait_mode", executor.wait_mode)
        thresholds = replace(executor.thresholds, **receipt.get("v5_initiation_thresholds", {}))
        trigger_options = executor._standard_trigger_options(library.pools, thresholds, True, wait_mode)
        decision = evaluate_action_consistent_trigger(library, prior, **trigger_options)
        rearm_required = (receipt.get("handoff_rearm_required", executor._handoff_rearm_required)
                          or receipt.get("trigger_reason") in ("handoff_rearm_required", "handoff_cooldown"))
        expansion = executor._initiation_expansion(
            obs, scene, library, decision, fallback_decel=fallback_decel, rearm_required=rearm_required)
        if expansion is not None:
            _, library, candidates, allowed = expansion
            immediate_ids = {r.contract_id for r in candidates.evaluations
                             if r.delay_s == 0. and r.contract_id in allowed}
            replay_decision = evaluate_action_consistent_trigger(
                candidates, prior, mask=allowed, thresholds=thresholds, wait_mode=wait_mode)
        elif fallback_decel is not None:
            immediate_ids = executor._allowed_standard_ids()
            replay_decision = decision
    pools, base = library.weighted_pools(prior)
    now = pools[0.]
    full_immediate = [now[r.policy_id] for r in library.evaluations
                      if r.delay_s == 0. and r.contract_id != BASE and r.policy_id in now]
    immediate = full_immediate if immediate_ids is None else [r for r in full_immediate if r[0] in immediate_ids]
    reference = (executor.arm in ("B0", "B0_emg")
                 or executor.policy in arms._HEURISTIC and not executor.action_consistent)
    scope = "reference_grid" if reference else "lattice_replay"
    best = {d: max(u for _, u in pool.values()) for d, pool in pools.items()}
    result = dict(diagnostic_scope=scope, mask=[q for q, _ in immediate], j_base=base,
                  j_imm=max((u for _, u in immediate), default=None),
                  j_000=best[0.], j_025=best[.25], j_050=best[.5])
    if replay_decision is not None:
        result.update(j_imm_full=max((u for _, u in full_immediate), default=None),
                      library_complete=library.complete, w_wait_full=replay_decision.w_wait_full)
        for key in telemetry._WAIT_FIELDS:
            if key not in result:
                result[key] = getattr(replay_decision, key)
    if anchor:
        evaluations = []
        for row in library.evaluations:
            item = {k: telemetry._finite_row_value(v) for k, v in row._asdict().items()}
            item.update(status=row.status.value, admitted_delays_s=[d for d in DELAYS if row.policy_id in pools[d]])
            evaluations.append(item)
        result["full_bank"] = dict(diagnostic_scope=scope, complete=library.complete, weighted=True,
                                   front_prior_score=prior, evaluations=evaluations,
                                   pools={str(d): {k: u for k, (_, u) in pool.items()} for d, pool in pools.items()})
    return result


def _bank_diagnostics(request):
    from hegel_contingency.contingency_arms import UnifiedContingencyExecutor, _record_rear_sample
    from hegel_contingency.contracts import Command
    from hegel_contingency.track_s import DT, TrackSConfig, TrackSObservation

    config = request["config"]
    executor = None
    physical_flags = ("enable_owned_revision", "enable_protective_handoff", "enable_v5_locus_latch",
                      "enable_v5_hidden_physics", "enable_v5_unified_initiation", *_V52_OPT_INS)
    if (config.get("library_version") == "v3" or config.get("lane_verifier_version") == "actual_v1"
            or any(config.get(k) for k in physical_flags)):
        # The legacy telemetry adapter only knows v1/v2. Replay the physical
        # options alone, without reopening any model, tree or support files.
        keys = ("arm", "library_version", "lane_verifier_version", "follower_tail", "rear_mode", "thresholds",
                "monitor_version", "conditional_recovery", "action_consistent", "clean_projection",
                "require_full_history", "wait_mode", *physical_flags)
        keys += tuple(f.name for f in fields(TrackSConfig))
        executor = UnifiedContingencyExecutor.from_reset_config({k: config[k] for k in keys if k in config})
    max_delay = config.get("follower_delay_s", TrackSConfig().follower_delay_s) + .3
    history = deque(maxlen=round(max_delay / DT))
    previous = previous_obs = None
    previous_receipt = None
    for entry in request["ticks"]:
        step = entry["observation"]
        # Include non-anchor ticks in the same fresh rear history as the worker.
        last_ns = previous_obs.decision_ns if previous_obs else None
        obs = TrackSObservation.from_step(step, last_ns=last_ns if executor and previous_obs else -1)
        prior = _record_rear_sample(history, obs, last_ns)
        if executor and executor._use_arrival:
            # Non-anchor packets can establish the locus or advance its onset clock.
            executor._update_arrival_locus(obs)
        if executor and executor.enable_v5_hidden_physics and previous_obs is not None:
            # Include feedback from every intervening tick, never the current one.
            executor.previous = previous_obs
            executor.advance(Command(**previous_receipt["u_applied"]))
            executor._update_brake_decel(obs, (obs.decision_ns - last_ns) * 1e-9)
        if entry["replay"] and executor is not None:
            yield _geometry_bank(executor, obs, previous_obs, entry["receipt"], entry["anchor"], prior,
                                 previous_phase=(previous_receipt or {}).get("phase", "BASE"))
        elif entry["replay"]:
            yield telemetry.bank_diagnostics(step, previous, entry["receipt"], config=config,
                                             is_anchor=entry["anchor"], prior_history=prior)
        else:
            yield {}
        previous, previous_obs, previous_receipt = step, obs, entry.get("receipt")


def _decision_records(manifest, run, baseline, worker_python, *, retained=False):
    """Keep the evaluator truth out of both the decision log and diagnostic replay."""
    tracker = telemetry.DiagnosticAnchorTracker()
    controls = baseline["controls"] if baseline else {}
    decisions = [telemetry.build_decision_sidecar(
        manifest, tick, tracker, b0_applied=controls.get(tick["observation"]["decision_ns"]))
        for tick in run["decisions"]]
    config = run["config"]
    if any(config.get(key) for key in _R8_OPT_INS):
        # Only the decision worker has the live ownership and certificate history.
        for tick, decision in zip(run["decisions"], decisions):
            if "r8" in tick["receipt"]:
                decision["r8"] = copy.deepcopy(tick["receipt"]["r8"])
    replay = ["j_base" not in tick["receipt"] or
              (d["is_diagnostic_anchor"] and d["full_bank"] is None)
              for tick, d in zip(run["decisions"], decisions)]
    if any(replay):
        # Some workers omit the candidate table. Recompute diagnostics
        # from the same observable prefix only, after the episode is over.
        request = dict(config=config, ticks=[
            dict(observation=tick["observation"], receipt=tick["receipt"],
                 anchor=decision["is_diagnostic_anchor"], replay=needed)
            for tick, decision, needed in zip(run["decisions"], decisions, replay)])
        if sys.version_info < (3, 10):
            output = subprocess.check_output(
                [worker_python, "-I", "-B", str(Path(__file__).resolve()), "--bank-diagnostics"],
                input=encode_msg(request), text=True)
            results = decode_msg(output)["results"]
        else:
            results = _bank_diagnostics(request)
        for decision, diagnostic, tick in zip(decisions, results, run["decisions"]):
            # Never overwrite an observed policy value, including a null j_imm
            # when the tree did not request a maneuver.
            decision.update({k: v for k, v in diagnostic.items() if decision.get(k) is None
                             and (k == "full_bank" or k not in tick["receipt"] and (not retained or k not in tick))})
    if retained:
        for decision, tick in zip(decisions, run["decisions"]):
            _retained_decision_v4(decision, tick, replay=True)
    return decisions


_BANK_REPLAY_FIELDS_V4 = {"diagnostic_scope", "mask", "j_base", "j_imm", "j_000", "j_025", "j_050",
                          "w_wait_full", *telemetry._WAIT_FIELDS}


def _retained_decision_v4(decision, tick, *, replay=False):
    """Include worker-only fields absent from the historical telemetry projection."""
    receipt = tick.get("receipt", {})
    # The projection recomputes the leaf from the route. Do not let that
    # canonicalization conceal a disagreement with an explicitly logged UID.
    if any("leaf_uid" in source and source["leaf_uid"] != decision["leaf_uid"] for source in (receipt, tick)):
        raise ValueError("inconsistent v4/2 sidecar leaf UID")
    for key in ("protective_handoff_mode", "r8"):
        if key in receipt or key in tick:
            decision[key] = receipt.get(key, tick.get(key))
    # The builder accepts policy fields on either level. Its precedence must
    # not hide a second, contradictory copy in the same episode decision.
    for key in tick.keys() & receipt.keys() & decision.keys():
        if canonical_digest(tick[key]) != canonical_digest(receipt[key]):
            raise ValueError("conflicting v4/2 sidecar decision field " + key)
    if "decision_ns" in tick and tick["decision_ns"] != decision["decision_ns"]:
        raise ValueError("conflicting v4/2 sidecar decision clock")
    # A bank replay can fill gaps but cannot replace worker values, even explicit
    # nulls. Bind the eligible fields to the raw tick on both sides of the join.
    missing_bank = "full_bank" in decision and receipt.get("full_bank", tick.get("full_bank")) is None
    if replay and ("j_base" not in receipt or missing_bank):
        eligible = _BANK_REPLAY_FIELDS_V4.difference(receipt, tick)
        if missing_bank:
            eligible.add("full_bank")
        decision["bank_replay_eligible"] = sorted(eligible)
    return decision


def _write_telemetry(directory, manifest, row, baseline, worker_python, *, retained=False):
    assert_no_forbidden_eval_path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    episode_path, decision_path, outcome_path = (directory / name for name in SIDECARS)
    # An interrupted startup has no finalized trajectory for burden or bank replay.
    interrupted = retained and row["status"] != "PASS"
    if interrupted:
        baseline = None
    outcome = telemetry.build_outcome_sidecar(
        manifest, row, base_motion=baseline["motion"] if baseline else None,
        trial_motion=_motion_for_burden(row) if baseline and row.get("status") == "PASS" else None)
    tags = {"probe": row["probe"]} if "probe" in row else {}
    digest = hashlib.sha256()

    def emit(stream, record):
        packet = encode_msg(dict(record, **tags))
        stream.write(packet)
        if retained:
            digest.update(packet.encode("utf-8"))

    # Publish the attempt and every raw contact even if a diagnostic fails.
    for path, record in ((episode_path, manifest), (outcome_path, outcome)):
        assert_no_forbidden_eval_path(path)
        with path.open("a", encoding="utf-8") as stream:
            emit(stream, record)
    assert_no_forbidden_eval_path(decision_path)
    with decision_path.open("a", encoding="utf-8") as stream:
        if interrupted:
            tracker = telemetry.DiagnosticAnchorTracker()
            for tick in row["run"].get("decisions", ()):
                emit(stream, _retained_decision_v4(telemetry.build_decision_sidecar(manifest, tick, tracker), tick))
        else:
            for record in _decision_records(manifest, row["run"], baseline, worker_python, retained=retained):
                emit(stream, record)
    if retained:
        return digest.hexdigest()


def _sidecar_observations_v4(record):
    """Compare the complete projection before offline bank fills and the cross-shard B0 anchor."""
    if record["schema"] == "hc-decision/1":
        record = dict(record)
        fields = record.get("bank_replay_eligible", [])
        if (not isinstance(fields, list)
                or any(type(k) is not str or k != "full_bank" and k not in _BANK_REPLAY_FIELDS_V4 for k in fields)):
            raise ValueError("invalid v4/2 sidecar bank replay fields")
        for key in fields:
            if key in telemetry._WAIT_FIELDS:
                record.pop(key, None)  # Optional wait fields are absent until replay.
            elif key in record:
                record[key] = None
        reasons = record["anchor_reasons"]
        if not isinstance(reasons, list) or record["is_diagnostic_anchor"] is not bool(reasons):
            raise ValueError("invalid v4/2 sidecar anchor")
        if "first_divergence_from_b0" in reasons:
            reasons = [r for r in reasons if r != "first_divergence_from_b0"]
            record.update(anchor_reasons=reasons, is_diagnostic_anchor=bool(reasons))
    elif record["schema"] == "hc-outcome/1":
        record = {k: v for k, v in record.items() if k != "fixed_horizon_burden"}
    return encode_msg(record).encode("utf-8")


class _SidecarVerifierV4:
    """Index hashes and the optional B0 anchor per attempt, independent of shard order."""

    def __init__(self, directory):
        episode, decision, outcome = (Path(directory) / name for name in SIDECARS)
        self.pending, self.b0_anchors = {}, {}
        outcomes = set()
        for path, schema in ((episode, "hc-episode-manifest/1"), (outcome, "hc-outcome/1"),
                             (decision, "hc-decision/1")):
            for record in iter_jsonl(path):
                uid = record.get("attempt_uid")
                if (record.get("schema") != schema or not isinstance(uid, str) or not uid
                        or path == episode and uid in self.pending
                        or path != episode and uid not in self.pending
                        or path == outcome and uid in outcomes):
                    raise ValueError("unexpected or duplicate v4/2 telemetry sidecar record")
                if path == episode:
                    self.pending[uid] = hashlib.sha256(), hashlib.sha256()
                if path == outcome:
                    outcomes.add(uid)
                full, observed = self.pending[uid]
                full.update(encode_msg(record).encode("utf-8"))
                try:
                    observed.update(_sidecar_observations_v4(record))
                    if path == decision and "first_divergence_from_b0" in record["anchor_reasons"]:
                        if uid in self.b0_anchors or record["anchor_reasons"].count("first_divergence_from_b0") != 1:
                            raise ValueError("duplicate v4/2 sidecar B0 anchor")
                        self.b0_anchors[uid] = record["decision_ns"]
                except KeyError as exc:
                    raise ValueError("missing v4/2 telemetry sidecar field") from exc
        if outcomes != self.pending.keys():
            raise ValueError("missing v4/2 outcome sidecar")

    def verify(self, row):
        uid = row["attempt_uid"]
        if uid not in self.pending or any(k not in row for k in telemetry.JOIN_KEYS):
            raise ValueError("missing v4/2 telemetry sidecar or join key")
        full, observed = self.pending.pop(uid)
        manifest = telemetry.build_episode_manifest(row)
        tags = {"probe": row["probe"]} if "probe" in row else {}
        expected = hashlib.sha256(_sidecar_observations_v4(dict(manifest, **tags)))
        outcome = telemetry.build_outcome_sidecar(manifest, row)
        expected.update(_sidecar_observations_v4(dict(outcome, **tags)))
        b0_anchor = self.b0_anchors.pop(uid, None)
        if b0_anchor is not None and (row["status"] != "PASS" or row["arm"] == "B0"):
            raise ValueError("unexpected v4/2 sidecar B0 anchor")
        tracker = telemetry.DiagnosticAnchorTracker()
        for tick in row["run"].get("decisions", ()):
            decision = telemetry.build_decision_sidecar(manifest, tick, tracker)
            if decision["decision_ns"] == b0_anchor:
                # The other shard determines this anchor, but any supplied bank is still observable.
                decision["full_bank"] = tick.get("receipt", {}).get("full_bank", tick.get("full_bank"))
            _retained_decision_v4(decision, tick, replay=row["status"] == "PASS")
            expected.update(_sidecar_observations_v4(dict(decision, **tags)))
        if full.hexdigest() != row.get("telemetry_digest") or observed.digest() != expected.digest():
            raise ValueError("v4/2 telemetry sidecar mismatch for " + uid)

    def finish(self):
        if self.pending:
            raise ValueError("unmatched v4/2 telemetry sidecar attempts")


def _require_training_design(args):
    if (args.partition != "discover" and not (
            args.partition == "dev_criticality" and getattr(args, "manifest_criticality_v1", None))):
        raise ValueError("SEALED_WITNESS_VIOLATION: discover_prior_probe is forbidden outside discover partition "
                         "or explicitly scoped dev_criticality")
    if any(r.strip() == "T" for r in (getattr(args, "regimes", None) or "").split(",")):
        raise ValueError("SEALED_WITNESS_VIOLATION: T cannot supply training evidence")


def _validate_revision_yield_bank(args, arms):
    enabled = getattr(args, "revision_yield_bank", False)
    if type(enabled) is not bool:
        raise ValueError("revision_yield_bank must be a boolean")
    if enabled and not (getattr(args, "enable_owned_revision", False) is True
                        or getattr(args, "enable_v52_shared_profile", False) is True):
        raise ValueError("revision_yield_bank requires enable_owned_revision=True")
    if enabled and "HEGEL_TREE" not in arms:
        raise ValueError("revision_yield_bank requires HEGEL_TREE")


def _enabled_v5_switches(args, arms=None):
    enabled = []
    for name, supported in V5_SWITCH_ARMS.items():
        value = getattr(args, name, False)
        if type(value) is not bool:
            raise ValueError(name + " must be a boolean")
        if value:
            if arms is not None and not any(arm in supported for arm in arms):
                raise ValueError(name + " requires " + " or ".join(supported))
            enabled.append(name)
    return enabled


def _policy_config(args, arm):
    # Only policy inputs cross hc-ipc/1. The follower, partition and event
    # clock belong to the evaluator and are deliberately absent from reset.
    config = dict(fixtures.F08_CONFIG, arm=arm, follower_tail=True)
    if args.prior_model_json and arm in PRIOR_ARMS:
        config["prior_model_path"] = str(args.prior_model_json.resolve(strict=True))
    tree = None
    if arm == "HEGEL_TREE" and args.tree_json:
        assert_no_forbidden_eval_path(args.tree_json)
        config["tree_json_path"] = str(args.tree_json.resolve(strict=True))
        tree = tree_schema.parse(args.tree_json.read_bytes())
    # Only an omitted CLI option inherits the tree tag. Explicit V1 stays pinned.
    requested = tree_schema._AUTO_LIBRARY if args.library_version is None else args.library_version
    version = tree_schema._version(requested, tree)
    # Omit default options on old arms so v1 workers still accept the reset.
    if arm in V4_ARMS or version != "v1":
        config["library_version"] = version
    verifier = getattr(args, "lane_verifier_version", None)
    if not getattr(args, "lane_verifier_version_explicit", verifier is not None):
        verifier = "actual_v1" if version == "v3" else "legacy"
    if version == "v3" or verifier != "legacy":
        config["lane_verifier_version"] = verifier
    if arm != "B0" or version == "v3":
        monitor = getattr(args, "monitor_version", None)
        if monitor is None:
            v4 = version == "v2" and arm in ("HEGEL_TREE", "B0_emg", "B5", "G6", "Bforward")
            monitor = "predictive_v1" if version == "v3" or v4 else "legacy_v0"
        recovery = getattr(args, "conditional_recovery", None)
        if recovery is None:
            recovery = version == "v3" or monitor == "predictive_v1"
        if arm in V4_ARMS or version != "v1" or monitor != "legacy_v0" or recovery:
            config.update(monitor_version=monitor, conditional_recovery=recovery)
    for key, default in (("rear_mode", "hard_stop_legacy"), ("clean_projection", False)):
        value = getattr(args, key)
        if arm in V4_ARMS or value != default:
            config[key] = value
    if config.get("monitor_version") == "predictive_v1" or config.get("conditional_recovery"):
        config["rear_mode"] = "candidate_conditioned"
    if arm == "G6" and args.action_consistent:
        config["action_consistent"] = True
    if arm == "HEGEL_TREE":
        _validate_revision_yield_bank(args, (arm,))
        config.update(action_consistent=True, rear_mode="candidate_conditioned",
                      clean_projection=True, require_full_history=True)
        if getattr(args, "allow_learned_residual", False):
            config["allow_learned_residual"] = True
        if getattr(args, "discover_prior_probe", False):
            _require_training_design(args)
            config["discover_prior_probe"] = True
        if getattr(args, "leaf_support_json", None):
            config["leaf_support_path"] = str(args.leaf_support_json.resolve(strict=True))
    if config.get("action_consistent"):
        wait_mode = getattr(args, "wait_mode", "full_wait")
        if wait_mode != "full_wait" or getattr(args, "wait_mode_explicit", False):
            config["wait_mode"] = wait_mode
    if arm == "HEGEL_TREE" and (getattr(args, "enable_owned_revision", False)
                                or getattr(args, "enable_v52_shared_profile", False)):
        config.update(enable_owned_revision=True, revision_cost=getattr(args, "revision_cost", 0.))
        if getattr(args, "revision_yield_bank", False):
            config["revision_yield_bank"] = True
    if getattr(args, "enable_protective_handoff", False) and arm not in ("B0", "B0_emg"):
        config["enable_protective_handoff"] = True
    # A mixed CLI run can include unmodified comparators alongside opted-in arms.
    for name in _enabled_v5_switches(args):
        if arm in V5_SWITCH_ARMS[name]:
            config[name] = True
    return config


def _connect(args):
    import carla

    client = carla.Client(args.host, args.port)
    client.set_timeout(fixtures.rpc_timeout_s(180.))
    versions = dict(client=client.get_client_version(), server=client.get_server_version())
    fixtures.check(all(v.split("-")[0] == "0.9.15" for v in versions.values()), "expected CARLA 0.9.15")
    return carla, client, versions


def _new_run(args, root, name, regime, config, versions, source_manifest_digest):
    return dict(name=name, seed=fixtures.SEED + root["root_id"], config=config, actors={}, models={},
               angular_velocity_unit="deg/s",
               snapshots=[], collisions=[], scene_contacts=[], rays=[], decisions=[], versions=versions,
               prehistory_s=root.get("prehistory_s", args.prehistory_s),
               source_manifest_digest=source_manifest_digest,
               follower_cohort=args.follower_cohort,
               follower_response_delay_s=_response_delay(regime, args.follower_cohort),
               tm_port=args.tm_port, follower_control="scripted_target_velocity")


def _t0_observation_diff(expected, observed):
    """Keep a bounded set of differing fields, including repeated track and route samples."""
    differences = []

    def concise(value):
        if isinstance(value, (list, tuple, dict)):
            return "%s[%d]" % (type(value).__name__, len(value))
        return value[:80] if isinstance(value, str) else value

    def compare(key, left, right):
        if len(differences) >= 8:
            return
        if isinstance(left, dict) and isinstance(right, dict):
            for name in sorted(set(left).union(right)):
                compare(key + "." + name if key else name, left.get(name, "<missing>"),
                        right.get(name, "<missing>"))
        elif isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
            if len(left) != len(right):
                compare(key + ".length", len(left), len(right))
            for i, (a, b) in enumerate(zip(left, right)):
                compare("%s[%d]" % (key, i), a, b)
        elif repr(left) != repr(right):
            differences.append(dict(key=key, expected=concise(left), observed=concise(right)))

    compare("", expected, observed)
    return differences


def _discarded_retry_attempt(retries, exc, run):
    receipt = dict(attempt=retries, attempt_uid=uuid4().hex,
                   timestamp_utc=datetime.now(timezone.utc).isoformat(),
                   reason=str(exc), ticks=len(run.get("decisions", ())),
                   collisions=len(run.get("collisions", ())), scene_contacts=len(run.get("scene_contacts", ())))
    if "t0_observation_diff" in run:
        receipt["t0_observation_diff"] = run["t0_observation_diff"]
    return receipt


_CALIBRATION_CAP = 3


def _check_calibration_result_v44(record):
    if (record.get("phase") == "INVALIDATE" or record.get("status") in ("FAILED", "INVALIDATE")
            or record.get("unobserved_final_rpc_effect", False) is not False):
        raise ValueError("failed v4/4 calibration")


def _calibration_history_v44(path, pins, manifest_digest=None):
    """Reopen only completed, matching calibration pairs. A restart cannot reset the cap."""
    history, uids, pending = {}, set(), None
    ledger = _calibration_path_v44(path)
    if not ledger.exists():
        return history
    for record in iter_jsonl(ledger):
        body = dict(record)
        digest = body.pop("sha256", None)
        if digest != canonical_digest(body):
            raise ValueError("invalid v4/4 calibration digest")
        _check_calibration_result_v44(body)
        phase = body.pop("phase", None)
        timestamp = body.pop("timestamp_utc", None)
        uid = body.get("calibration_uid")
        cell = tuple(body.get("cell", ()))
        if (body.get("event_type") != "CALIBRATION" or body.get("schema") != "calibration-v4/4"
                or not isinstance(timestamp, str) or datetime.fromisoformat(timestamp).tzinfo is None
                or not isinstance(uid, str) or not uid or len(cell) != 4 or cell[-1] != "B0"
                or any(k not in body or body[k] != pins[k] for k in _PROTOCOL_FIELDS_V4)
                or manifest_digest is not None and body.get("source_manifest_digest") != manifest_digest):
            raise ValueError("invalid or mismatched v4/4 calibration")
        prior = history.setdefault(cell, [])
        if phase == "START":
            if (pending is not None or uid in uids or len(prior) >= _CALIBRATION_CAP
                    or _calibrated_t0_v44(prior) is not None
                    or body.get("calibration_index") != len(prior) + 1
                    or body.get("parent_calibration_uid") != (prior[-1]["calibration_uid"] if prior else None)):
                raise ValueError("broken calibration chain or exceeded calibration cap")
            uids.add(uid)
            pending = body
        elif (phase == "FINISH" and pending is not None and all(body.get(k) == v for k, v in pending.items())
              and body.get("status") in ("OBSERVED", "SETTLE_MISMATCH")
              and (body["status"] == "OBSERVED") == isinstance(body.get("observation"), str)
              and body.get("collisions") == [] and body.get("scene_contacts") == []
              and body.get("unobserved_final_rpc_effect") is False):
            prior.append(record)
            pending = None
        else:
            raise ValueError("failed or mismatched v4/4 calibration")
    if pending is not None:
        raise ValueError("unfinished v4/4 calibration")
    return history


def _calibrated_t0_v44(prior):
    """The first exact repeat binds the live observation. Three distinct probes yield no pin."""
    seen, repeated = set(), None
    for record in prior:
        # Later INVALIDATE records can revoke either member of an earlier repeat.
        _check_calibration_result_v44(record)
        if record["status"] == "OBSERVED":
            if repeated is None and record["observation"] in seen:
                repeated = record["observation"]
            seen.add(record["observation"])
    return repeated


def _verify_calibration_v44(row, history):
    cell = (row["root_id"], row["regime"], row.get("timing"), row["arm"])
    prior = history.get(cell)
    if not prior:
        if "calibration_uid" in row or "calibration_digest" in row:
            raise ValueError("missing v4/4 calibration ledger")
        return
    expected = _calibrated_t0_v44(prior)
    run = row["run"]
    if (row.get("calibration_uid") != prior[-1]["calibration_uid"]
            or row.get("calibration_digest") != prior[-1]["sha256"]
            or run.get("source_manifest_digest") != prior[-1]["source_manifest_digest"]
            or expected is None and len(prior) < _CALIBRATION_CAP
            or expected is not None and run["decisions"] and encode_msg(run["decisions"][0]["observation"]) != expected):
        raise ValueError("B0 disagrees with v4/4 calibration")


def _calibration_drained_v44(episode):
    return (getattr(episode, "callback_drain_complete", False) is True
            and not any(getattr(log, "late_after_freeze", False) for log in _collision_logs_v44(episode)))


def _canonical_largemap_t0(carla, client, world, args, root, regime, timing, versions,
                           manifest_digest, config, transparent_cache):
    """Accept the first exact repeat across at most three independent wheel settles."""
    cell = (root["root_id"], regime, timing, "B0")
    name = "%02d/%s/%s/%s" % cell
    pins = getattr(args, "v4_protocol_pins", None) or {}
    amended = pins.get("protocol_version") == _V44
    seen, prior = set(), []
    if amended:
        path = _calibration_path_v44(args.out_jsonl)
        if not hasattr(args, "calibration_history_v44"):
            args.calibration_history_v44 = _calibration_history_v44(args.out_jsonl, pins, manifest_digest)
        prior = args.calibration_history_v44.setdefault(cell, [])
        repeated = _calibrated_t0_v44(prior)
        if repeated is not None:
            return repeated

    def calibration_record(identity, phase, **fields):
        body = dict(identity, phase=phase, timestamp_utc=datetime.now(timezone.utc).isoformat(), **fields)
        return dict(body, sha256=canonical_digest(body))

    def publish(record):
        with path.open("ab") as stream:
            _append_durable_v44(stream, record)

    for index in range(len(prior), _CALIBRATION_CAP):
        run = _new_run(args, root, name, regime, config, versions, manifest_digest)
        if amended:
            run.update(pins)
            identity = dict(pins, schema="calibration-v4/4", event_type="CALIBRATION", cell=list(cell),
                            source_manifest_digest=manifest_digest, calibration_uid=uuid4().hex,
                            calibration_index=index + 1,
                            parent_calibration_uid=prior[-1]["calibration_uid"] if prior else None)
            publish(calibration_record(identity, "START"))
        status, observation, e = "FAILED", None, None
        try:
            with _episode(carla, client, world, args, root, run, transparent_cache=transparent_cache) as e:
                _setup(e, root, regime in REAR_DELAYS)
                # Calibration has no rollout loop. Check overlap after sensor drain.
                run["timeline"] = dict(observation_start_frame=e.frame)
                step, _ = _corridor_observation(e)
            if run.get("collisions") or run.get("scene_contacts"):
                raise RuntimeError("contact during canonical largemap t=0 calibration")
            if amended and run.get("unobserved_final_rpc_effect"):
                raise RuntimeError("unobserved RPC effect during calibration")
            observation = encode_msg(step)
            status = "OBSERVED"
        except _PhysXT0Mismatch:
            if (run.get("collisions") or run.get("scene_contacts")
                    or amended and run.get("unobserved_final_rpc_effect")):
                raise
            status = "SETTLE_MISMATCH"
        finally:
            if amended:
                # Setup and settle exceptions also leave the episode through close().
                if not _calibration_drained_v44(e):
                    run["unobserved_final_rpc_effect"] = True
                    status, observation = "FAILED", None
                finish = calibration_record(
                    identity, "FINISH", status=status, observation=observation, ray_origin=run.get("largemap_ray_origin"),
                    collisions=run["collisions"], scene_contacts=run["scene_contacts"],
                    unobserved_final_rpc_effect=bool(run.get("unobserved_final_rpc_effect")))

                def revoke(probe_run=run, probe_id=identity, record=finish):
                    # Bind this probe even if another probe has since repeated
                    # its observation or the caller has left the calibration loop.
                    probe_run["unobserved_final_rpc_effect"] = True
                    invalid = calibration_record(
                        probe_id, "INVALIDATE", invalidated_digest=record["sha256"],
                        status="FAILED", observation=None, unobserved_final_rpc_effect=True)
                    prior.append(invalid)
                    publish(invalid)

                published = False
                try:
                    publish(finish)
                    prior.append(finish)
                    published = True
                finally:
                    if not published:
                        revoke()
                    elif not finish["unobserved_final_rpc_effect"]:
                        _arm_late_revocation_v44(_collision_logs_v44(e), revoke)
                    if any(record["phase"] == "INVALIDATE" for record in prior):
                        status = "FAILED"
        if status == "FAILED":
            raise RuntimeError("incomplete collision callback drain during calibration")
        if amended:
            repeated = _calibrated_t0_v44(prior)
            if repeated is not None:
                return repeated
            continue
        if status == "SETTLE_MISMATCH":
            continue
        if observation in seen:
            return observation
        seen.add(observation)
    return None


def _is_safe(metrics, collisions):
    return (not collisions and metrics["legal"] and metrics["script_executed"]
            and metrics["completed"] and metrics["follower_tracking_ok"] and not metrics["timeout"])


def _finalize_rollout(run, metrics, regime, rear_samples, settings):
    """Adjudicate the measured prefix only after episode cleanup drained both sensors."""
    if "route_exit_frame" in run:
        frame = run.pop("route_exit_frame")
        start = run["timeline"]["observation_start_frame"]
        if not any(start <= hit["frame"] <= frame for hit in run["collisions"]):
            raise fixtures.SampledRouteExit("ego left sampled route")
        run.update(post_collision_route_exit=True, post_collision_route_exit_frame=frame)
    if "task_terminal_tick" in metrics:
        if _reconcile_terminal_callback_v44(run, metrics) is not True:
            raise ValueError("unreconciled terminal collision callbacks")
        # The final follower audit updates contact clocks, never task outcomes.
        _finalize_rear_tracking(run, dict(metrics), regime, rear_samples)
    else:
        _finalize_rear_tracking(run, metrics, regime, rear_samples)
    return _adjudicate(run, metrics, settings)


def _adjudicate(run, metrics, settings):
    if run["prior_sha256"] != settings.get("prior_sha256"):
        raise ValueError("worker prior_sha256 changed since policy sealing")
    if run.get("support_digest") != settings.get("leaf_support_sha256"):
        raise ValueError("worker support_digest changed since policy sealing")
    for key in ("tree_sha256", "tree_file_sha256"):
        if run.get(key) != settings.get(key):
            raise ValueError("worker %s changed since policy sealing" % key)
    # Adjudicate only after CollisionLog has drained, including stationary hits.
    contacts = {event["other_actor_id"] for event in run["collisions"]}
    if set(run.get("missing_actor_ids", ())).difference(contacts):
        raise RuntimeError("missing actor without corresponding raw collision")
    return _is_safe(metrics, run["collisions"])


_VERIFIED_REF_SEALS = set()


def _verify_ref_seal(arm, reference, seal, worker_python=None):
    digest = reference.get("settings_digest")
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError(arm + " reference requires worker settings_digest")
    cache_key = (arm, digest, "prior_sha256" in reference, reference.get("prior_sha256"),
                 make_packet_digest(reference.get("native_backend")),
                 reference.get("tree_sha256"), reference.get("tree_file_sha256"),
                 reference.get("support_digest"),
                 tuple(reference.get(k) for k in _TREE_AUTHORITY_FIELDS),
                 tuple(_v52_opt_ins(arm, reference)),
                 make_packet_digest(reference.get("config", {})), make_packet_digest(seal))
    if cache_key in _VERIFIED_REF_SEALS:
        return
    if sys.version_info >= (3, 10):
        _recorded_seal(arm, reference, seal)
    elif worker_python:
        meta = {k: v for k, v in reference.items()
                if k not in ("decisions", "snapshots", "rays", "verified_transparent_triggers",
                             "collisions", "scene_contacts", "actors", "models", "timeline")}
        proc = subprocess.run(
            [worker_python, "-I", "-B", str(Path(__file__).resolve()), "--verify-ref-seal"],
            input=encode_msg(dict(arm=arm, run=meta, manifest=seal)),
            capture_output=True, text=True)
        if proc.returncode != 0:
            raise ValueError((proc.stderr or proc.stdout or "reference seal verification failed").strip())
    else:
        raise ValueError("worker_python required to verify reference seal on Python < 3.10")
    _VERIFIED_REF_SEALS.add(cache_key)


def _ego_box_matches(ego, actor):
    """Episode.observe sends the same local half-extents and offsets as Episode.tick."""
    for field, keys in (("extent", ("ego_half_length_m", "ego_half_width_m")),
                        ("box_offset", ("ego_box_offset_x_m", "ego_box_offset_y_m"))):
        if field not in actor:  # Older tapes may lack a measurement. v4/3 requires both.
            continue
        measured = actor[field]
        if not isinstance(measured, (list, tuple)) or len(measured) < 2:
            return False
        for i, key in enumerate(keys):
            value = ego.get(key, 0. if field == "box_offset" else None)
            if (type(value) not in (int, float) or type(measured[i]) not in (int, float)
                    or not math.isfinite(value) or not math.isfinite(measured[i])
                    or abs(value - measured[i]) > 1e-6):
                return False
    return True


def _verify_ego_box_geometry(run):
    """Bind the map boundaries and local box to each pre-drive observation."""
    ego_id = run.get("actors", {}).get("ego")
    start = run["timeline"]["observation_start_frame"]
    steps = run["decisions"]
    for i, step in enumerate(steps):
        ego = step["observation"].get("ego", {})
        if "left_boundary_m" not in ego and "right_boundary_m" not in ego:
            continue  # Older width-only observations.
        width, left, right = (ego.get(k) for k in ("lane_width_m", "left_boundary_m", "right_boundary_m"))
        if (any(type(v) not in (float, int) or not math.isfinite(v) for v in (width, left, right))
                or not left < 0. < right or width <= 0.
                or abs(left + .5 * width) > 1e-6 or abs(right - .5 * width) > 1e-6):
            raise ValueError("lane boundaries disagree with width at frame %d" % (start + i))
    for snapshot in run.get("snapshots", ()):
        frame = snapshot.get("frame")
        if type(frame) is not int:
            raise ValueError("invalid snapshot frame")
        if not start <= frame < start + len(steps):
            continue
        ego = steps[frame - start]["observation"].get("ego", {})
        # Older workers without the optional lane channel have no box observation.
        if not any(k in ego for k in ("ego_box_offset_x_m", "ego_box_offset_y_m",
                                      "ego_half_width_m", "ego_half_length_m")):
            continue
        for actor in snapshot.get("actors", ()):
            if actor.get("actor_id") == ego_id and not _ego_box_matches(ego, actor):
                raise ValueError("ego box offset or extent disagrees with snapshot at frame %d" % frame)


def _verify_physical_trajectory(ref_row):
    """Require one decision per physical tick from observation start through the recorded end."""
    arm, reference = ref_row["arm"], ref_row["run"]
    source = reference.get("decisions")
    metrics = ref_row.get("metrics", {})
    horizon = metrics.get("horizon_seconds")
    if (not source or type(metrics.get("ticks")) is not int or metrics["ticks"] != len(source)
            or type(horizon) not in (int, float)
            or not math.isclose(horizon, len(source) * fixtures.DT, rel_tol=0., abs_tol=1e-9)):
        raise ValueError(arm + " trajectory disagrees with recorded ticks or horizon")
    if metrics.get("geometric_completed") is True or metrics.get("completed") is True:
        history_ticks = _history_ticks(reference.get("prehistory_s", 0.))
        if len(source) < history_ticks + 87:
            raise ValueError(arm + " trajectory is shorter than the minimum completion horizon")
    expected_frame = reference.get("timeline", {}).get("observation_start_frame")
    step_ns = round(fixtures.DT * 1e9)
    for k, tick in enumerate(source):
        frame, applied = tick.get("frame"), tick.get("applied_frame")
        if (type(frame) is not int or type(applied) is not int or frame != expected_frame or applied != frame + 1
                or tick["observation"].get("decision_ns") != k * step_ns):
            raise ValueError(arm + " trajectory has inconsistent frames or decision time at tick %d" % k)
        expected_frame = applied
    # A route exit occurs on observation, before another drive. The cleanup world.tick()
    # after close does not append a snapshot, so both clocks end at the last applied frame.
    end_frame = source[-1]["applied_frame"]
    snapshots = reference.get("snapshots")
    if not isinstance(snapshots, list) or not snapshots:
        raise ValueError(arm + " trajectory requires a non-empty snapshot list")
    if snapshots[-1].get("frame") != end_frame:
        raise ValueError(arm + " trajectory does not end at the last snapshot")
    _verify_ego_box_geometry(reference)
    if reference.get("post_collision_route_exit") and not reference.get("collisions"):
        raise ValueError("post_collision_route_exit requires recorded collisions")
    if ((reference.get("post_collision_route_exit") or "post_collision_route_exit_frame" in reference)
            and reference.get("post_collision_route_exit_frame") != end_frame):
        raise ValueError(arm + " trajectory does not end at the post-collision route exit")
    return end_frame


def _verify_terminal_declarations_v43(source, ticks, end, reason):
    for key in ("horizon_seconds", "horizon_s", "duration_s", "duration_seconds"):
        if key in source and (type(source[key]) not in (int, float) or not math.isclose(
                source[key], ticks * fixtures.DT, rel_tol=0., abs_tol=1e-9)):
            raise ValueError("inconsistent v4/3 trajectory duration")
    for key in ("end_frame", "last_frame", "terminal_frame", "terminal_snapshot_frame", "last_applied_frame",
                "termination_frame", "post_collision_route_exit_frame", "route_exit_frame", "exit_frame",
                "completion_frame", "completed_frame"):
        if key in source and source[key] is not None and (
                type(source[key]) is not int or source[key] != end
                or key in ("completion_frame", "completed_frame") and reason != "completed"
                or key in ("post_collision_route_exit_frame", "route_exit_frame", "exit_frame")
                and reason != "post_collision_route_exit"):
            raise ValueError("inconsistent v4/3 terminal frame")
    if (source.get("terminal_actor_evidence_ok", True) is not True
            or "ticks" in source and (type(source["ticks"]) is not int or source["ticks"] != ticks)
            or any(source.get(k, reason) != reason for k in ("termination_reason", "terminal_reason"))):
        raise ValueError("inconsistent v4/3 termination evidence")


def _completed_at_v43(position, ticks, timeline, regime, cohort):
    """Evaluate _rollout's completion gate with just the events known after this drive."""
    if position is None or position < 56. or ticks < _history_ticks(criticality.PREHISTORY_S) + 87:
        return False
    if regime not in REAR_DELAYS or cohort != "irreversible_legacy":
        return True
    frame = timeline["observation_start_frame"] + ticks
    ego, stop = timeline.get("ego_brake_frame"), timeline.get("rear_stop_frame")
    # Brake frames name the decision, stop frames name the resulting measurement.
    return ego is None or ego >= frame or stop is not None and stop <= frame


def _can_observe_route_exit_v43(position, lateral, ticks, timeline, regime, cohort):
    """An empty forward window is detected on the next observation, after all drive-time stops."""
    return (position is not None and position < 77. and abs(lateral) <= 4.
            and not _completed_at_v43(position, ticks, timeline, regime, cohort or "irreversible_legacy"))


def _compact_completion_ok_v43(arm, regime, cohort, cruise):
    """A post-contact stop can end a drive even though tracking excludes it."""
    recovered = "completion_rear_stop_frame" in arm or "completion_rear_stop_speed_mps" in arm
    timeline = arm
    if recovered:
        # A censored stop belongs only to drive-time completion, never to follower tracking.
        stop, cutoff = arm.get("completion_rear_stop_frame"), arm.get("tracking_cutoff_frame")
        if (cohort not in (None, "irreversible_legacy") or regime not in REAR_DELAYS
                or arm.get("ego_brake_frame") is None or arm.get("rear_stop_frame") is not None
                or type(stop) is not int or type(cutoff) is not int
                or not arm["observation_start_frame"] <= cutoff <= stop):
            return False
        cohort = "irreversible_legacy"
        timeline = dict(arm, rear_stop_frame=stop, rear_stop_speed_mps=arm.get("completion_rear_stop_speed_mps"))
    if cohort == "irreversible_legacy" and regime in REAR_DELAYS:
        if "ego_brake_frame" not in timeline:
            return False
        brake = timeline["ego_brake_frame"]
        if brake is not None:
            start, end = arm["observation_start_frame"], arm["last_applied_frame"]
            stop, speed = timeline.get("rear_stop_frame"), timeline.get("rear_stop_speed_mps")
            if (type(brake) is not int or type(stop) is not int or not start <= brake < stop <= end
                    or type(speed) not in (float, int) or not 0. <= speed < _REAR_STOP_SPEED_MPS
                    or _legacy_rear_target(stop, brake, cruise, REAR_DELAYS[regime])[0] >= _REAR_STOP_SPEED_MPS):
                return False
    return _completed_at_v43(arm["route_position_m"], arm["ticks"], timeline, regime, cohort)


def _terminal_actor_clock_ok(arm, profile, regime):
    """Check how recording ended. Follow-up sufficiency is a separate endpoint rule."""
    ticks, end = arm["ticks"], arm["last_applied_frame"]
    reason = arm.get("terminal_reason")
    if (arm.get("terminal_actor_evidence_ok") is not True
            or type(arm.get("terminal_frame")) is not int or arm["terminal_frame"] != end
            or arm.get("terminal_snapshot_frame") != end
            or profile.raw_events is None or any(event[0] > ticks for event in profile.raw_events)
            or any(k not in arm for k in ("horizon_seconds", "route_exit_frame", "route_forward_waypoints_in_30m",
                                          "route_position_m", "route_lateral_m"))):
        return False
    _verify_terminal_declarations_v43(arm, ticks, end, reason)
    for field in ("expected_actor_ids", "terminal_actor_ids", "missing_actor_ids"):
        ids = arm.get(field)
        if not isinstance(ids, list) or any(type(i) is not int for i in ids) or ids != sorted(set(ids)):
            return False
    expected = set(arm["expected_actor_ids"])
    present, missing = set(arm["terminal_actor_ids"]), set(arm["missing_actor_ids"])
    if (len(expected) < 3 + int(regime in REAR_DELAYS)
            or type(arm.get("ego_actor_id")) is not int or arm["ego_actor_id"] not in present
            or present & missing or present.union(missing) != expected
            or any(actor == arm["ego_actor_id"] or (actor in expected) != (role != "external")
                   for _, role, actor, _ in profile.raw_events)
            or bool(missing) != (reason == "missing_actor")
            or not missing.issubset(event[2] for event in profile.raw_events)):
        return False

    exited = reason == "post_collision_route_exit"
    forward = arm["route_forward_waypoints_in_30m"]
    position, lateral = arm["route_position_m"], arm["route_lateral_m"]
    if (arm.get("route_exited") is not exited or arm.get("post_collision_route_exit", exited) is not exited
            or arm["route_exit_frame"] != (end if exited else None)
            or forward is not None and (type(forward) is not int or forward < 0)
            or exited and forward != 0
            or (position is None) != (lateral is None)
            or any(x is not None and (type(x) not in (float, int) or not math.isfinite(x))
                   for x in (position, lateral))):
        return False
    return True


def _terminal_clock_ok_v43(arm, profile, regime=None, cohort=None, *, cruise=fixtures.F08_REAR_SPEED):
    if not _terminal_actor_clock_ok(arm, profile, regime):
        return False
    ticks, reason = arm["ticks"], arm["terminal_reason"]
    missing, exited = arm["missing_actor_ids"], arm["route_exited"]
    position, lateral = arm["route_position_m"], arm["route_lateral_m"]
    if exited and not _can_observe_route_exit_v43(position, lateral, ticks, arm, regime, cohort):
        return False
    if arm["completed"]:
        return (reason == "completed" and not arm["timeout"]
                and _compact_completion_ok_v43(arm, regime, cohort, cruise))
    if "completion_rear_stop_frame" in arm or "completion_rear_stop_speed_mps" in arm:
        return False
    if missing:
        # Episode.tick breaks before the completion test, even on the deadline tick.
        return profile.first_tick is not None and arm["timeout"] == (ticks == arm["max_ticks"])
    if _completed_at_v43(position, ticks, arm, regime, cohort or "irreversible_legacy"):
        return False
    if arm["timeout"]:
        return reason == "timeout" and ticks == arm["max_ticks"]
    return (ticks < arm["max_ticks"] and profile.first_tick is not None
            and (exited or reason == "corridor_exit" and position is not None
                 and (position >= 77. or abs(lateral) > 4.)))


def _route_geometry_v43(row):
    """Prepare the same extended path as _episode once for all applied frames."""
    root, run = row["root"], row["run"]
    extension = root.get("upstream_extension", {})

    def samples(key):
        return list(extension.get(key, ())) + list(root.get(key, ()))

    points, rotations, widths = samples("route"), samples("rotations"), samples("lane_widths")
    if any(not isinstance(p, (list, tuple)) or len(p) != 3
           or any(type(x) not in (float, int) or not math.isfinite(x) for x in p)
           for p in points + rotations):
        raise ValueError("invalid registered route geometry")
    reference = 5. * len(extension.get("route", ()))
    if (len(points) < 10 or len(points) != len(rotations) or len(points) != len(widths)
            or any(type(w) not in (int, float) or not math.isfinite(w) or w <= 0. for w in widths)
            or run.get("reference_m", reference) != reference):
        raise ValueError("inconsistent registered route reference")

    # CARLA stores Location and Rotation as floats. In large towns the full
    # precision manifest can otherwise put a boundary sample on the wrong side.
    def carla_xyz(sample):
        return struct.unpack("fff", struct.pack("fff", *sample))

    points = [carla_xyz(p) for p in points]
    path = [SimpleNamespace(location=SimpleNamespace(x=x, y=y, z=z),
                            rotation=SimpleNamespace(yaw=carla_xyz(r)[1]), lane_width=w)
            for (x, y, z), r, w in zip(points, rotations, widths)]
    return points, path, reference


def _nearest_waypoint_v43(points, xyz):
    """Match Location.distance's float arithmetic and the first waypoint on ties."""
    distances = [math.dist(point, xyz) for point in points]
    # Only nearby candidates can swap order after float rounding. This bound
    # limits the expensive calculation and never relaxes a corridor threshold.
    bound = min(distances) * (1. + 1e-6)
    candidates = [i for i, distance in enumerate(distances) if distance <= bound]
    if len(candidates) == 1:
        return candidates[0]

    def f32(value):
        return struct.unpack("f", struct.pack("f", value))[0]

    def distance(i):
        squared = 0.
        for a, b in zip(points[i], xyz):
            delta = f32(a - b)
            squared = f32(squared + f32(delta * delta))
        return f32(math.sqrt(squared))

    return min(candidates, key=distance)


def _snapshot_route_v43(geometry, ego):
    """Replay Episode.observe's forward window and both lane projections in one pass."""
    points, path, reference = geometry
    if any(type(ego.get(k)) not in (float, int) or not math.isfinite(ego[k]) for k in ("x", "y", "z", "yaw")):
        raise ValueError("invalid applied ego pose")
    x, y, z = ego["x"], ego["y"], ego["z"]
    location = SimpleNamespace(x=x, y=y, z=z)
    # fixtures.project's horizontal dot product. Compute the ego basis once per tick.
    yaw = math.radians(ego["yaw"])
    c, s = math.cos(yaw), math.sin(yaw)
    forward = sum(0. < c * (px - x) + s * (py - y) <= 30. for px, py, _ in points)
    lane = path[_nearest_waypoint_v43(points, (x, y, z))]
    return forward, fixtures.project(path[9], location)[0] - reference, fixtures.project(lane, location)[1], lane


def _terminal_route_v43(row, ego, *, geometry=None):
    return _snapshot_route_v43(geometry or _route_geometry_v43(row), ego)[:3]


def _snapshot_lane_footprint_v43(state, lane, lateral, box_yaw):
    yaw = math.radians(fixtures.angle_delta(state["yaw"], lane.rotation.yaw))
    return _inside_lane(lateral, yaw, *state["box_offset"][:2], *state["extent"][:2], box_yaw, lane.lane_width)


def _observation_lane_ok_v43(decisions):
    """Tick zero precedes the first drive. The last applied pose has no further IPC packet."""
    # Episode.tick does not record local box rotation. Episode.observe records it on every tick.
    box_yaw = decisions[0]["observation"]["ego"].get("ego_box_yaw_rad")
    keys = ("lateral_offset_m", "relative_heading_rad", "ego_box_offset_x_m", "ego_box_offset_y_m",
            "ego_half_length_m", "ego_half_width_m", "ego_box_yaw_rad", "lane_width_m")
    inside = True
    for i, decision in enumerate(decisions):
        observation = decision["observation"]
        route, ego = observation.get("route_waypoints_local"), observation["ego"]
        # Episode.observe raises before returning a step, even on the last decision.
        if not isinstance(route, list) or not route:
            raise ValueError("empty forward window at frame %d in applied observation" % decision["frame"])
        if (any(type(ego.get(k)) not in (int, float) or not math.isfinite(ego[k]) for k in keys)
                or "left_boundary_m" not in ego or "right_boundary_m" not in ego
                or abs(ego["ego_box_yaw_rad"] - box_yaw) > 1e-6 or ego["lane_width_m"] <= 0.):
            raise ValueError("invalid observed lane or ego box geometry")
        if i:
            inside &= _inside_lane(*(ego[k] for k in keys))
    return box_yaw, inside


def _verify_observed_route_v44(recorded, state, points, frame, curvature):
    """Replay Episode.observe's ordered forward window in the ego frame."""
    x, y = state["x"], state["y"]
    yaw = math.radians(state["yaw"])
    c, s = math.cos(yaw), math.sin(yaw)
    expected = []
    for px, py, _ in points:
        dx, dy = px - x, py - y
        lx = dx * c + dy * s
        if 0. < lx <= 30.:
            expected.append((lx, -dx * s + dy * c))
    if not isinstance(recorded, list) or len(recorded) != len(expected):
        raise ValueError("observed route length disagrees with snapshot at frame %d" % frame)
    for point, (lx, ly) in zip(recorded, expected):
        if (not isinstance(point, (list, tuple)) or len(point) != 2
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in point)
                or not (abs(point[0] - lx) <= 1e-9 and abs(point[1] - ly) <= 1e-9)):
            raise ValueError("observed route waypoint disagrees with snapshot at frame %d" % frame)
    # Episode.observe computes the bend from the IPC points themselves.
    bend = 0.
    if len(recorded) >= 3:
        p, q, r = recorded[:3]
        a = math.atan2(q[1] - p[1], q[0] - p[0])
        b = math.atan2(r[1] - q[1], r[0] - q[0])
        bend = math.atan2(math.sin(b - a), math.cos(b - a)) / 5.
    if (type(curvature) not in (int, float) or not math.isfinite(curvature)
            or abs(curvature - bend) > 1e-12):
        raise ValueError("observed curvature disagrees with route at frame %d" % frame)


def _verify_observed_pose_v43(decision, snapshot, state, lane, offset=None, *, points=None, box_yaw=None,
                              speed_limit=None):
    """Replay Episode.observe against the same pre-drive pose and nearest 3-D waypoint."""
    ego = decision["observation"]["ego"]
    heading = math.radians(fixtures.angle_delta(state["yaw"], lane.rotation.yaw))
    tolerance = 1e-12 if offset is not None else 1e-6
    if not abs(ego["relative_heading_rad"] - heading) <= tolerance:
        raise ValueError("lane footprint heading disagrees with snapshot at frame %d" % snapshot["frame"])
    if offset is not None:
        yaw = ego.get("yaw_rad")
        if (type(yaw) not in (int, float) or not math.isfinite(yaw)
                or abs(yaw - math.radians(state["yaw"])) > tolerance):
            raise ValueError("observed yaw disagrees with snapshot at frame %d" % snapshot["frame"])
        if ego.get("geometry_source") != "map" or ego.get("geometry_valid") is not True:
            raise ValueError("invalid observed map geometry at frame %d" % snapshot["frame"])
        width = ego["lane_width_m"]
        if not (abs(ego["lateral_offset_m"] - offset) <= tolerance
                and abs(width - float(lane.lane_width)) <= tolerance
                and abs(ego["left_boundary_m"] + .5 * width) <= tolerance
                and abs(ego["right_boundary_m"] - .5 * width) <= tolerance
                and abs(ego["ego_box_offset_x_m"] - state["box_offset"][0]) <= tolerance
                and abs(ego["ego_box_offset_y_m"] - state["box_offset"][1]) <= tolerance
                and abs(ego["ego_half_length_m"] - state["extent"][0]) <= tolerance
                and abs(ego["ego_half_width_m"] - state["extent"][1]) <= tolerance):
            raise ValueError("observed lane geometry disagrees with snapshot at frame %d" % snapshot["frame"])
        if box_yaw is not None:
            # Legality replay uses the launch box yaw. Even a sub-tolerance difference
            # must not put the two footprints on opposite sides of the boundary.
            ipc_extent = _max_corner_abs_y(
                ego["lateral_offset_m"], ego["relative_heading_rad"], ego["ego_box_offset_x_m"],
                ego["ego_box_offset_y_m"], ego["ego_half_length_m"], ego["ego_half_width_m"],
                ego["ego_box_yaw_rad"])
            snap_extent = _max_corner_abs_y(offset, heading, *state["box_offset"][:2], *state["extent"][:2], box_yaw)
            ipc_inside = ipc_extent - (width / 2. + _LANE_FOOTPRINT_TOLERANCE_M) <= 0.
            snap_inside = snap_extent - (lane.lane_width / 2. + _LANE_FOOTPRINT_TOLERANCE_M) <= 0.
            if not abs(ipc_extent - snap_extent) <= tolerance or ipc_inside is not snap_inside:
                raise ValueError("observed lane footprint disagrees with snapshot at frame %d" % snapshot["frame"])
    if points is not None:
        _verify_observed_route_v44(decision["observation"].get("route_waypoints_local"), state, points,
                                   snapshot["frame"], ego.get("curvature_inv_m"))
    if speed_limit is not None:
        limit = ego.get("speed_limit_mps")
        if type(limit) not in (int, float) or not math.isfinite(limit) or abs(limit - float(speed_limit)) > 1e-12:
            raise ValueError("observed speed limit disagrees with scenario at frame %d" % snapshot["frame"])
    if _observed_ego_speed(snapshot, state["actor_id"], decision) is None:
        raise ValueError("ego speed disagrees with snapshot at frame %d" % snapshot["frame"])


def _first_applied_brake_frame(run):
    return next((d["frame"] for d in run["decisions"] if d["receipt"]["u_applied"]["brake"] > .01), None)


def _verify_ego_brake_frame_v44(row):
    """The brake clock covers the entire applied tape, including any post-contact extension."""
    run = row["run"]
    metrics = row.get("metrics") or {}
    expected = _first_applied_brake_frame(run)
    if ("ego_brake_frame" not in run.get("timeline", {})
            or any(source["ego_brake_frame"] != expected or type(source["ego_brake_frame"]) is not type(expected)
                   for source in (run["timeline"], metrics) if "ego_brake_frame" in source)):
        raise ValueError("ego brake frame disagrees with applied commands")


def _completion_timeline_v43(row, applied):
    """Restore legacy rest for the drive-time completion test only.

    _finalize_rear_tracking removes stops at and after contact from the tracking
    evidence. The live loop already used those measurements to decide to break.
    """
    run, regime = row["run"], row["regime"]
    timeline = run["timeline"]
    cutoff, brake = timeline.get("tracking_cutoff_frame"), timeline.get("ego_brake_frame")
    if regime not in REAR_DELAYS or run["follower_cohort"] != "irreversible_legacy":
        return timeline
    if brake != _first_applied_brake_frame(run):
        raise ValueError("inconsistent legacy ego brake frame")
    if brake is None:
        return timeline
    cruise = _root_physics(row["root"])["rear_speed_mps"]
    stop = None
    for snapshot in applied:
        frame = snapshot["frame"]
        if _legacy_rear_target(frame, brake, cruise, REAR_DELAYS[regime])[0] >= _REAR_STOP_SPEED_MPS:
            continue
        speed = _actor_sample_speed(snapshot, run["actors"]["rear"])
        if speed is None:
            raise ValueError("missing legacy completion sample")
        if speed < _REAR_STOP_SPEED_MPS:
            stop = frame
            break
    censored = stop is not None and cutoff is not None and stop >= cutoff
    if timeline.get("rear_stop_frame") != (None if censored else stop):
        raise ValueError("inconsistent legacy rear stop frame")
    if censored:
        return dict(timeline, rear_stop_frame=stop)
    return timeline


def _terminal_inputs(row, profile):
    """Validate the raw trajectory and inventory every spawned and missing actor."""
    run, metrics = row["run"], row["metrics"]
    end = _verify_physical_trajectory(row)
    ticks, snapshots = metrics["ticks"], run["snapshots"]
    start = run["timeline"]["observation_start_frame"]
    if (not _snapshot_clock_ok_v43(snapshots, start, end)
            or len(snapshots) <= ticks or snapshots[-ticks - 1]["frame"] != start
            or any(not isinstance(s.get("actors"), list) or not s["actors"] for s in snapshots[-ticks - 1:])):
        raise ValueError("incomplete applied snapshot history or actor evidence")
    terminal = snapshots[-1]
    actors = {}
    for state in terminal["actors"]:
        actor = state.get("actor_id")
        if (type(actor) is not int or actor in actors or type(state.get("frame")) is not int
                or state["frame"] != end or any(type(state.get(k)) not in (int, float)
                                                or not math.isfinite(state[k])
                                                for k in ("x", "y", "z", "vx", "vy", "vz", "yaw", "pitch", "roll"))):
            raise ValueError("invalid terminal actor evidence")
        actors[actor] = state
    # _setup also spawns the van and the mechanism actor on non-emerging twins.
    hazard = {"occ_ped_dart": "pedestrian", "lead_hard_brake": "lead",
              "adj_cut_in": "cut_in", "occ_cross_emerg": "cross"}[row["root"]["mechanism"]]
    required = {"ego", "van", hazard}
    if row["regime"] in REAR_DELAYS:
        required.add("rear")
    for roster in (row["root"].get("actors"), run.get("models")):
        if isinstance(roster, Mapping):
            required.update(role for role, value in roster.items() if value is not None)
    spawned = _spawned_actor_run_v43(run)["actors"]
    if not required.issubset(spawned):
        raise ValueError("missing required terminal actor role")
    roles = {actor: role for role, actor in spawned.items()}
    if (len(roles) != len(spawned) or profile.raw_events is None
            or any(actor == spawned["ego"] or roles.get(actor, "external") != role
                   for _, role, actor, _ in profile.raw_events)):
        raise ValueError("collision partner contradicts spawned actor roles")
    ego = actors.get(spawned["ego"])
    expected = set(spawned.values())
    # Losing an actor ends the rollout immediately. Earlier IDs cannot be
    # erased by clearing a role in the final run metadata.
    for snapshot in snapshots[:-1]:
        ids = [state.get("actor_id") for state in snapshot.get("actors", ())]
        if (any(type(i) is not int or i not in expected for i in ids)
                or snapshot["frame"] >= start and (len(ids) != len(expected) or set(ids) != expected)):
            raise ValueError("inconsistent terminal actor history")
    missing = expected.difference(actors)
    if (ego is None or not actors.keys() <= expected
            or not missing.issubset(hit["other_actor_id"] for hit in run["collisions"])):
        raise ValueError("missing or unexplained terminal actor")
    for source in (run, terminal):
        declared = source.get("missing_actor_ids", [])
        if (not isinstance(declared, list) or any(type(i) is not int for i in declared)
                or sorted(declared) != sorted(missing)):
            raise ValueError("missing or unexplained terminal actor")
    if not _rigid_boxes_ok_v43(run):
        raise ValueError("missing or inconsistent rigid vehicle snapshot geometry")
    exited = run.get("post_collision_route_exit", False)
    geometry = _route_geometry_v43(row)
    forward, position, lateral, lane = _snapshot_route_v43(geometry, ego)
    return end, actors, ego, expected, missing, exited, geometry, forward, position, lateral, lane


def _terminal_evidence_v43(row, profile, *, projections=None):
    """Replay the writer's completed, timeout and drained collision stop paths."""
    run, metrics = row["run"], row["metrics"]
    end, actors, ego, expected, missing, exited, geometry, forward, position, lateral, lane = _terminal_inputs(row, profile)
    ticks, snapshots = metrics["ticks"], run["snapshots"]
    start, terminal = run["timeline"]["observation_start_frame"], snapshots[-1]
    if (type(exited) is not bool or exited != ("post_collision_route_exit_frame" in run)
            or exited and (missing or metrics["timeout"] or forward != 0)
            or (exited or missing) and metrics["geometric_completed"]):
        raise ValueError("inconsistent post-collision termination")
    # Every further decision requires the preceding drive to have survived
    # _rollout's mandatory stops, regardless of how the last tick ended.
    preceding = snapshots[-ticks:-1]
    timeline = _completion_timeline_v43(row, preceding if missing else snapshots[-ticks:])
    box_yaw, observed_inside = _observation_lane_ok_v43(run["decisions"])
    inside = True
    for i, snapshot in enumerate(snapshots[-ticks - 1:-1]):
        state = next(s for s in snapshot["actors"] if s["actor_id"] == ego["actor_id"])
        count, station, offset, near = _snapshot_route_v43(geometry, state)
        if projections is not None:
            projections.append((count, station, offset, near))
        if i and not _can_observe_route_exit_v43(station, offset, i, timeline, row["regime"], run["follower_cohort"]):
            event = "post-collision route exit" if exited else "recording continued"
            raise ValueError("%s after corridor termination at frame %d" % (event, snapshot["frame"]))
        if not count:
            raise ValueError("recording continued after empty forward window at frame %d" % snapshot["frame"])
        _verify_observed_pose_v43(run["decisions"][i], snapshot, state, near)
        if i:  # Launch precedes the first drive-time legality check.
            inside &= _snapshot_lane_footprint_v43(state, near, offset, box_yaw)
    if projections is not None:
        projections.append((forward, position, lateral, lane))
    # The missing-actor break precedes both the final lane and completion tests.
    if not missing:
        inside &= _snapshot_lane_footprint_v43(ego, lane, lateral, box_yaw)
    completed = not missing and _completed_at_v43(position, ticks, timeline, row["regime"], run["follower_cohort"])
    if exited and (completed or position >= 77. or abs(lateral) > 4.):
        raise ValueError("post-collision route exit after corridor termination")
    if metrics["geometric_completed"] is not completed or metrics["completed"] is not (
            completed and metrics["follower_tracking_ok"]):
        raise ValueError("inconsistent completion station, horizon or legacy rear rest")
    if metrics["completed"]:
        reason = "completed"
    elif missing:
        reason = "missing_actor"
    elif metrics["timeout"]:
        reason = "timeout"
    elif profile.first_tick is None:
        raise ValueError("incomplete trajectory without collision evidence")
    elif exited:
        reason = "post_collision_route_exit"
    elif position is not None and (position >= 77. or abs(lateral) > 4.):
        reason = "corridor_exit"
    else:
        raise ValueError("unverified early termination after collision")
    if metrics["legal"] is not inside or inside and not observed_inside:
        raise ValueError("declared legality disagrees with measured lane footprint")
    if row["safe"] is not (metrics["completed"] and inside and not run["collisions"]):
        raise ValueError("inconsistent v4/3 safety label")
    facts = dict(ego_actor_id=ego["actor_id"], expected_actor_ids=sorted(expected), terminal_actor_ids=sorted(actors),
                 missing_actor_ids=sorted(missing), route_exited=exited, route_exit_frame=end if exited else None,
                 route_forward_waypoints_in_30m=forward, route_position_m=position, route_lateral_m=lateral)
    if completed and timeline.get("rear_stop_frame") != run["timeline"].get("rear_stop_frame"):
        stop = timeline["rear_stop_frame"]
        facts.update(completion_rear_stop_frame=stop, completion_rear_stop_speed_mps=_rear_snapshot_speed(run, stop))
    for source in (row, run, run["timeline"], run.get("metrics", {}), metrics):
        _verify_terminal_declarations_v43(source, ticks, end, reason)
        if (source.get("observation_start_frame", start) != start
                or source.get("post_collision_route_exit", exited) is not exited
                or any(k in source and source[k] != v for k, v in facts.items() if k != "missing_actor_ids")
                or any(k in source and source[k] is not metrics[k]
                       for k in ("completed", "geometric_completed", "timeout", "follower_tracking_ok"))):
            raise ValueError("inconsistent v4/3 completion evidence")
    return dict(terminal_reason=reason, terminal_frame=end, terminal_snapshot_frame=terminal["frame"],
                terminal_actor_evidence_ok=True, horizon_seconds=metrics["horizon_seconds"], **facts)


def _applied_poses_v44(row, *, projections=None, geometry=None, ticks=None):
    run = row["run"]
    if ticks is None:
        ticks = row["metrics"]["ticks"]
    if geometry is None and projections is None:
        geometry = _route_geometry_v43(row)
    start = run["timeline"]["observation_start_frame"]
    snapshots = run["snapshots"][-ticks-1:]
    if (type(ticks) is not int or ticks < 1 or len(run["decisions"]) != ticks
            or len(snapshots) != ticks + 1 or type(start) is not int):
        raise ValueError("incomplete applied poses")
    for tick, snapshot in enumerate(snapshots):
        states = [state for state in snapshot["actors"] if state["actor_id"] == run["actors"]["ego"]]
        if (type(snapshot["frame"]) is not int or snapshot["frame"] != start + tick
                or len(states) != 1 or states[0]["frame"] != snapshot["frame"]):
            raise ValueError("missing ego on applied snapshot clock")
        projection = _snapshot_route_v43(geometry, states[0]) if projections is None else projections[tick]
        yield (tick, snapshot, states[0], *projection)


def _verify_interrupted_observations_v44(row):
    """Replay the retained pre-drive packets without requiring a completed task."""
    run = row["run"]
    decisions = run.get("decisions")
    if not decisions:
        return
    start, ticks = run["timeline"]["observation_start_frame"], len(decisions)
    if type(start) is not int or not _snapshot_clock_ok_v43(run["snapshots"], start, start + ticks):
        raise ValueError("incomplete interrupted snapshot history")
    if not _rigid_boxes_ok_v43(run):
        raise ValueError("missing or inconsistent rigid vehicle snapshot geometry")
    geometry = _route_geometry_v43(row)
    speed_limit = _root_physics(row["root"])["ego_speed_mps"]
    if row.get("attempt_class") == _PRE_DIV_CLASS_V44:
        # The rejected observation is at the last confirmed pose, before another drive.
        ref = run["pre_divergence_ref"]
        decisions = decisions + [dict(frame=start + ref["mismatch_tick"], observation=ref["mismatch_observation"])]
    box_yaw, _ = _observation_lane_ok_v43(decisions)
    poses = _applied_poses_v44(row, geometry=geometry, ticks=ticks)
    for decision, (_, snapshot, state, count, _, offset, near) in zip(decisions, poses):
        if not count:
            raise ValueError("empty forward window at frame %d" % snapshot["frame"])
        _verify_observed_pose_v43(decision, snapshot, state, near, offset,
                                  points=geometry[0], box_yaw=box_yaw, speed_limit=speed_limit)


def _contact_aware_legality_v44(row, profile=None, *, poses=None):
    """Measure raw excess from the painted boundary, keeping the original footprint test."""
    invalid = dict(contact_legality_class="INVALID_CHRONOLOGY", legal_full=False, legal_pre_contact=False,
                   first_illegal_applied_frame=None, first_ego_contact_frame=None, first_scene_contact_frame=None,
                   max_lane_excess_pre_contact_m=None, max_lane_excess_post_contact_m=None,
                   max_tolerated_lane_excess_pre_contact_m=None, max_tolerated_lane_excess_post_contact_m=None)
    try:
        run, metrics = row["run"], row["metrics"]
        start = run["timeline"]["observation_start_frame"]
        measured = extract_contact_profile(_spawned_actor_run_v43(run))
        if profile is not None and measured != profile:
            return invalid
        contact = measured.first_tick
        scene = min((hit["frame"] - start for hit in run["scene_contacts"]), default=None)
        yaw = run["decisions"][0]["observation"]["ego"]["ego_box_yaw_rad"]
        first, pre, post = None, [], []
        tolerated_pre, tolerated_post = [], []
        if poses is None:
            poses = _applied_poses_v44(row)
        for tick, _, state, _, _, offset, lane in poses:
            if not tick:
                continue
            heading = math.radians(fixtures.angle_delta(state["yaw"], lane.rotation.yaw))
            extent = _max_corner_abs_y(offset, heading, *state["box_offset"][:2], *state["extent"][:2], yaw)
            # Match _inside_lane's operation order at the tolerance boundary.
            tolerated = extent - (lane.lane_width / 2. + _LANE_FOOTPRINT_TOLERANCE_M)
            if not math.isfinite(tolerated):
                return invalid
            if first is None and tolerated > 0.:
                first = tick
            before = contact is None or tick < contact
            (pre if before else post).append(extent - lane.lane_width / 2.)
            (tolerated_pre if before else tolerated_post).append(tolerated)
        if metrics["legal"] is not (first is None) or len(pre) + len(post) != metrics["ticks"]:
            return invalid
        if first is None:
            label = "LEGAL_FULL"
        elif contact is None or first < contact:
            label = "PRE_CONTACT_ILLEGAL"
        elif first == contact:
            label = "SAME_FRAME_BOUNDARY_AMBIGUITY"
        else:
            label = "POST_CONTACT_ONLY"
        return dict(legal_full=first is None, legal_pre_contact=max(tolerated_pre, default=0.) <= 0.,
                    first_illegal_applied_frame=first, first_ego_contact_frame=contact, first_scene_contact_frame=scene,
                    max_tolerated_lane_excess_pre_contact_m=max(tolerated_pre, default=None),
                    max_tolerated_lane_excess_post_contact_m=max(tolerated_post, default=None),
                    max_lane_excess_pre_contact_m=max(pre, default=None),
                    max_lane_excess_post_contact_m=max(post, default=None), contact_legality_class=label)
    except (KeyError, IndexError, AttributeError, TypeError, ValueError, OverflowError):
        return invalid


def _verify_terminal_clock_v44(arm, profile, regime=None, cohort=None, *, cruise=fixtures.F08_REAR_SPEED):
    """Bind both signed clocks to actual contact, acquired frames and the task stop."""
    keys = ("observation_start_frame", "last_applied_frame", "terminal_snapshot_frame", "ticks", "max_ticks",
            "task_terminal_tick", "task_burden_ticks", "evidence_terminal_tick", "post_contact_extension_ticks",
            "live_ego_drained_frame", "live_ego_snapshot_count")
    if any(type(arm.get(k)) is not int for k in keys):
        return False
    start, ticks, a = arm["observation_start_frame"], arm["ticks"], arm["task_terminal_tick"]
    c = profile.first_tick
    required = a if c is None else max(a, c + 40)
    exited, missing = arm.get("route_exited"), bool(arm.get("missing_actor_ids"))
    if (start < 0 or arm["max_ticks"] != _max_ticks(criticality.PREHISTORY_S)
            or not 1 <= a <= arm["max_ticks"] or not a <= ticks <= required
            or ticks < required and not (exited or missing)
            or arm["task_burden_ticks"] != a or arm["evidence_terminal_tick"] != ticks
            or arm["post_contact_extension_ticks"] != ticks - a or arm["last_applied_frame"] != start + ticks
            or arm["live_ego_drained_frame"] != start + a or profile.raw_events is None
            or not _live_snapshot_count_ok_v44(arm["live_ego_snapshot_count"], c, a,
                                               (event[0] for event in profile.raw_events))
            or c is not None and c > a or arm.get("terminal_callback_reconciliation_ok") is not True
            or "live_ego_contact_first_tick" not in arm or arm["live_ego_contact_first_tick"] != c
            or type(arm["live_ego_contact_first_tick"]) is not type(c)
            or arm.get("censoring") != contact_censoring_metadata(profile, last_applied_frame=ticks)
            or not _terminal_actor_clock_ok(arm, profile, regime)):
        return False
    if (any(type(arm.get("task_" + k)) is not bool for k in ("completed", "timeout", "geometric_completed"))
            or arm["task_completed"] is not arm["completed"] or arm["task_timeout"] is not arm["timeout"]
            or arm["task_geometric_completed"] is not arm["completed"]
            or arm.get("geometric_completed", arm["completed"]) is not arm["completed"]):
        return False
    for key in ("task_progress_m", "task_min_rear_gap_m", "task_peak_decel_mps2", "task_peak_jerk_mps3",
                "task_route_position_m", "task_route_lateral_m"):
        if key == "task_min_rear_gap_m" and key in arm and arm[key] is None:
            continue
        if type(arm.get(key)) not in (int, float) or not math.isfinite(arm[key]):
            return False
    reason = arm.get("task_terminal_reason")
    if (arm["terminal_reason"] != ("missing_actor" if missing else "post_collision_route_exit" if exited else reason)
            or (exited or missing) and c is None
            or exited and ticks > a and ticks >= required
            or ticks == a and (arm["task_route_position_m"] != arm["route_position_m"]
                               or arm["task_route_lateral_m"] != arm["route_lateral_m"])):
        return False
    task = dict(arm, route_position_m=arm["task_route_position_m"], ticks=a, last_applied_frame=start + a)
    if task.get("ego_brake_frame") is not None and task["ego_brake_frame"] >= start + a:
        task["ego_brake_frame"] = None
    if arm["completed"]:
        return (not arm["timeout"] and reason == "completed" and not (missing and ticks == a)
                and _compact_completion_ok_v43(task, regime, cohort, cruise))
    # A censored rear stop is published only to substantiate a completed drive.
    if ("completion_rear_stop_frame" in arm or "completion_rear_stop_speed_mps" in arm
            or arm["timeout"] != (a == arm["max_ticks"])):
        return False
    if missing and ticks == a:
        return reason == "missing_actor"
    if _completed_at_v43(task["route_position_m"], a, task, regime, cohort or "irreversible_legacy"):
        return False
    if arm["timeout"]:
        return reason == "timeout"
    if c is None:
        return False
    if reason == "post_collision_route_exit":
        return (exited and ticks == a and _can_observe_route_exit_v43(
            arm["route_position_m"], arm["route_lateral_m"], a, arm, regime, cohort))
    return reason == "corridor_exit" and (arm["task_route_position_m"] >= 77. or abs(arm["task_route_lateral_m"]) > 4.)


def _terminal_evidence_v44(row, profile):
    """Reconstruct the first task stop independently of the continued evidence tape."""
    run, metrics = row["run"], row["metrics"]
    end, actors, ego, expected, missing, exited, geometry, forward, position, lateral, _ = _terminal_inputs(row, profile)
    _verify_ego_brake_frame_v44(row)
    ticks, a = metrics["ticks"], metrics["task_terminal_tick"]
    start = run["timeline"]["observation_start_frame"]
    if (type(a) is not int or not 1 <= a <= min(ticks, _max_ticks(run["prehistory_s"]))
            or type(exited) is not bool or exited != ("post_collision_route_exit_frame" in run)
            or exited and (missing or forward)):
        raise ValueError("inconsistent task or evidence terminal clock")
    applied = run["snapshots"][-ticks:]
    timeline = _completion_timeline_v43(row, applied[:-1] if missing else applied)
    poses = list(_applied_poses_v44(row, geometry=geometry))
    box_yaw, observed_inside = _observation_lane_ok_v43(run["decisions"])
    lane = _contact_aware_legality_v44(row, profile, poses=poses)
    if (lane["contact_legality_class"] == "INVALID_CHRONOLOGY"
            or lane["legal_full"] and not observed_inside
            or any(k not in metrics or metrics[k] != v or type(metrics[k]) is not type(v) for k, v in lane.items())
            or row["safe"] is not (metrics["completed"] and lane["legal_full"] and not profile.event_count)):
        raise ValueError("inconsistent applied legality or safety label")
    keys = _CLOCK_FIELDS_V44 + tuple("task_" + k for k in _TASK_FIELDS_V44)
    facts = {k: metrics[k] for k in keys}
    if (any(k not in run["timeline"] or run["timeline"][k] != v
            or type(run["timeline"][k]) is not type(v) for k, v in facts.items())
            or any(metrics["task_" + k] != metrics[k] or type(metrics["task_" + k]) is not type(metrics[k])
                   for k in _TASK_FIELDS_V44)):
        raise ValueError("task outcomes disagree with latched measurements")
    physics = _root_physics(row["root"])
    for i, snapshot, state, count, station, offset, near in poses:
        if i < ticks:
            if not count:
                raise ValueError("recording continued after empty forward window")
            _verify_observed_pose_v43(run["decisions"][i], snapshot, state, near, offset,
                                      points=geometry[0], box_yaw=box_yaw, speed_limit=physics["ego_speed_mps"])
        if not 0 < i <= a:
            continue
        completed = (not (missing and i == ticks)
                     and _completed_at_v43(station, i, timeline, row["regime"], run["follower_cohort"]))
        corridor = station >= 77. or abs(offset) > 4.
        if i < a and (completed or corridor):
            raise ValueError("recorded task continued after first termination")
        if i == a:
            if completed:
                cause = "completed"
            elif missing and ticks == a:
                cause = "missing_actor"
            elif a == _max_ticks(run["prehistory_s"]):
                cause = "timeout"
            elif corridor:
                cause = "corridor_exit"
            elif exited and ticks == a:
                cause = "post_collision_route_exit"
            else:
                raise ValueError("unverified early task termination")
            if (metrics["geometric_completed"] is not completed
                    or metrics["completed"] is not (completed and metrics["follower_tracking_ok"])):
                raise ValueError("inconsistent task completion")
            facts.update(task_terminal_reason=cause, task_route_position_m=station, task_route_lateral_m=offset)
    reason = "missing_actor" if missing else "post_collision_route_exit" if exited else cause
    facts.update(lane, terminal_reason=reason, terminal_frame=end, terminal_snapshot_frame=end,
                 terminal_actor_evidence_ok=True, horizon_seconds=metrics["horizon_seconds"],
                 ego_actor_id=ego["actor_id"], expected_actor_ids=sorted(expected), terminal_actor_ids=sorted(actors),
                 missing_actor_ids=sorted(missing), route_exited=exited, route_exit_frame=end if exited else None,
                 route_forward_waypoints_in_30m=forward, route_position_m=position, route_lateral_m=lateral)
    if metrics["completed"] and timeline.get("rear_stop_frame") != run["timeline"].get("rear_stop_frame"):
        stop = timeline["rear_stop_frame"]
        if stop is not None and stop <= start + a:
            facts.update(completion_rear_stop_frame=stop, completion_rear_stop_speed_mps=_rear_snapshot_speed(run, stop))
    for source in (row, run, run["timeline"], run.get("metrics", {}), metrics):
        _verify_terminal_declarations_v43(source, ticks, end, reason)
        if (source.get("observation_start_frame", start) != start
                or source.get("post_collision_route_exit", exited) is not exited
                or any(k in source and (source[k] != v or type(source[k]) is not type(v))
                       for k, v in facts.items() if k != "missing_actor_ids")):
            raise ValueError("inconsistent v4/4 terminal evidence")
    compact = dict(run["timeline"], **facts)
    compact.update(observation_start_frame=start, last_applied_frame=end, ticks=ticks,
                   max_ticks=_max_ticks(run["prehistory_s"]), completed=metrics["completed"], timeout=metrics["timeout"],
                   rear_stop_speed_mps=_rear_snapshot_speed(run, run["timeline"].get("rear_stop_frame")),
                   censoring=contact_censoring_metadata(profile, last_applied_frame=ticks))
    if not _verify_terminal_clock_v44(compact, profile, row["regime"], run["follower_cohort"],
                                      cruise=physics["rear_speed_mps"]):
        raise ValueError("invalid dual-clock or terminal callback evidence")
    return facts


def _verify_ref_trajectory(ref_row, worker_python=None):
    _verify_physical_trajectory(ref_row)
    arm, reference = ref_row["arm"], ref_row["run"]
    if "seal" not in ref_row:
        raise ValueError(arm + " reference requires policy seal")
    _verify_ref_seal(arm, reference, ref_row["seal"], worker_python=worker_python)


def _supported_reuse_pair(ref_arm, cand_arm):
    return (ref_arm == cand_arm == "HEGEL_TREE"
            or cand_arm in _REUSE_REFERENCE and _REUSE_REFERENCE[cand_arm] == ref_arm)


def _verify_shared_prefix(rows, allow_certification, allow_sealed_replication,
                          ref_arm="B0_emg", cand_arm="HEGEL_TREE", protocol_version=None):
    """Apply the ordinary shard seal, trace and contact checks before publishing a pair."""
    if not _supported_reuse_pair(ref_arm, cand_arm):
        raise ValueError("unsupported shared prefix pair")
    v4 = protocol_version == "v4" or rows[0]["root"].get("partition") == "selection_v4"
    options = dict(iter_rows=iter, retain_traces=True, allow_certification=allow_certification, require_fifo=v4,
                   allow_sealed_replication=allow_sealed_replication)
    if ref_arm == cand_arm == "HEGEL_TREE":
        if (len(rows) != 2 or any(row.get("arm") != "HEGEL_TREE" or "seal" not in row for row in rows)
                or make_packet_digest(rows[0]["seal"]) == make_packet_digest(rows[1]["seal"])):
            raise ValueError("shared prefix requires two distinct HEGEL_TREE policies")
        ref, cand = rows
        _verify_ref_trajectory(ref)
        # Both policies have the same arm key. Keep the ordinary cross-row checks
        # while validating each seal independently, before the candidate gets its UID.
        ref_panels, _, _, _ = _load_panels([[ref]], **options)
        cand_panels, _, _, _ = _load_panels([[cand]], prepublish_candidate=cand, **options)
        if (ref_panels.keys() != cand_panels.keys() or _panel_stack(ref) != _panel_stack(cand)
                or ref["root"] != cand["root"] or ref["mechanism"] != cand["mechanism"]
                or ref["run"]["seed"] != cand["run"]["seed"]):
            raise ValueError("shared prefix HEGEL_TREE rows disagree on episode or sources")
        ref_panel, = ref_panels.values()
        cand_panel, = cand_panels.values()
    else:
        for row in rows:
            if row["arm"] == ref_arm:
                _verify_ref_trajectory(row)
        panels, _, _, _ = _load_panels([rows], **options)
        ref_panel, = panels.values()
        cand_panel = ref_panel
    if v4:
        edge = _couple_v4(*rows)
        if edge.classification != "STRICT_CAUSAL" or edge.coupling.diverged:
            raise ValueError("shared prefix failed direct v4 coupling")
        return
    direct = _couple(ref_panel[ref_arm], cand_panel[cand_arm])
    if direct.coupled_through_divergence is not True or direct.first_divergence_tick is not None:
        raise ValueError("shared prefix failed direct %s coupling" % ref_arm)


def _prefix_decisions(entry, root, regime, timing, plan, ref_row, versions, source_manifest_digest,
                      transparent_cache):
    """Use the same observation schema and physical evidence for replay and live prefix checks."""
    if not ref_row or ref_row.get("status") != "PASS":
        return None
    reference = ref_row["run"]
    source = reference.get("decisions")
    if not source:
        return None
    # Episode.observe adds the entire optional ego geometry block or none of it.
    geometry = set(_EGO_OPTIONAL)
    expected = geometry if _include_lane_geometry(entry, plan.config) else set()
    if any(geometry.intersection(d["observation"].get("ego", {})) != expected for d in source):
        return None
    _verify_ref_trajectory(ref_row, worker_python=getattr(entry, "worker_python", None))
    if (ref_row["root_id"] != root["root_id"] or ref_row["regime"] != regime or ref_row["timing"] != timing
            or ref_row["mechanism"] != root["mechanism"] or encode_msg(ref_row["root"]) != encode_msg(root)
            or reference["versions"] != versions or reference["source_manifest_digest"] != source_manifest_digest
            or reference["seed"] != fixtures.SEED + root["root_id"]
            or reference["follower_cohort"] != getattr(entry, "follower_cohort", "irreversible_legacy")
            or reference["prehistory_s"] != root.get("prehistory_s", getattr(entry, "prehistory_s", 0.))):
        raise ValueError(ref_row["arm"] + " reference disagrees with the requested episode")
    cached = _trigger_entry(entry, root)
    if cached is not None and reference.get("verified_transparent_triggers") != cached["triggers"]:
        return None
    corridor_key = _corridor_cache_key(root)
    if (transparent_cache is not None and corridor_key in transparent_cache
            and reference.get("verified_transparent_triggers") != json.loads(transparent_cache[corridor_key])):
        return None
    return source


def _try_shared_prefix_reuse(entry, root, name, regime, timing, plan, ref_row, versions,
                             source_manifest_digest, pool, *, transparent_cache=None, ref_arm_override=None):
    """Replay measured feedback only while every selected command is identical."""
    if (not ref_row or "continuation_policy" in plan.config or getattr(entry, "probe_builder", None)
            or getattr(entry, "no_shared_prefix_reuse", False)):
        return None
    ref_arm = ref_row.get("arm") if ref_arm_override is None else ref_arm_override
    if ref_row.get("arm") != ref_arm or not _supported_reuse_pair(ref_arm, plan.arm):
        return None
    if ref_arm == plan.arm == "HEGEL_TREE" and (
            "seal" not in ref_row or make_packet_digest(ref_row["seal"]) == make_packet_digest(plan.seal)):
        return None
    source = _prefix_decisions(entry, root, regime, timing, plan, ref_row, versions, source_manifest_digest,
                               transparent_cache)
    if not source:
        return None
    reference = ref_row["run"]

    version = ref_row.get("protocol_version", reference.get("protocol_version"))
    decisions = []
    run = dict(name=name, mode="contingency", config=copy.deepcopy(plan.config), decisions=decisions,
               physx_t0_retries=0)
    extended = plan.arm == "HEGEL_TREE" or (version == _V44 and plan.arm == "B0")
    script = Path(__file__).resolve() if extended else WORKER_SCRIPT
    with ExitStack() as stack:
        worker = pool.acquire(entry.worker_python, script)
        healthy = False
        stack.callback(lambda: pool.release(entry.worker_python, script, worker, healthy=healthy))
        _reset_policy(worker, run, "contingency", plan.config, args=entry)
        history = fixtures._start_worker_history_v44(run, entry.worker_python, stack) if version == _V44 else None
        for tick in source:
            observation, receipt = tick["observation"], tick["receipt"]
            start = time.monotonic_ns()
            offer = worker.request(observation)
            latency = time.monotonic_ns() - start
            if history is not None:
                fixtures._verify_drive_trace_v44(run, observation, offer)
                history.observe(observation, offer, live_offer=True)
            if encode_msg(offer["u_selected"]) != encode_msg(receipt["u_selected"]):
                # The next reset discards the outstanding offer. Never feed it the other arm's control.
                healthy = True
                return None
            applied = receipt["u_applied"]
            actuation = {k: copy.deepcopy(tick[k]) for k in
                         ("actuation_delay_ticks", "launch_control", "u_queued", "u_clipped") if k in tick}
            final = worker.request(dict(cmd="feedback", applied=applied))
            if history is not None:
                actuation["worker_prefix_digest"] = fixtures._verify_drive_feedback_v44(
                    run, history, observation, offer, final)
            if (encode_msg(final["u_applied"]) != encode_msg(applied)
                    or encode_msg(final["u_selected"]) != encode_msg(offer["u_selected"])):
                raise ValueError("shared prefix worker feedback mismatch")
            decisions.append(dict(frame=tick["frame"], applied_frame=tick["applied_frame"],
                                  observation=copy.deepcopy(observation), policy_ns=latency,
                                  offered_trace=offer["trace_digest"], receipt=final, **actuation))
        healthy = True

    # Only physical evidence crosses arms. Policy authority and retry history belong to this execution.
    physical = ("actors", "angular_velocity_unit", "collisions", "scene_contacts", "scene_sensor_roles",
                "snapshots", "rays", "verified_transparent_triggers",
                "timeline", "origin_frame", "origin_m", "start_m", "reference_m", "largemap_ray_origin",
                "largemap_origin_stabilized",
                "posted_speed_limit_mps", "controller_speed_limit_mps", "follower_cohort", "follower_control",
                "follower_response_delay_s", "prehistory_s", "seed", "tm_port", "models", "versions",
                "source_manifest_digest", "criticality_stratum", "criticality_profile", "partition",
                "post_collision_route_exit", "post_collision_route_exit_frame", "missing_actor_ids")
    run.update(copy.deepcopy({k: reference[k] for k in physical if k in reference}))
    run["shared_prefix_execution"] = dict(
        schema="shared-prefix-reuse/1", reference_arm=ref_arm,
        reference_seal_digest=make_packet_digest(ref_row["seal"]), verified_ticks=len(decisions),
        first_divergence_tick=None, carla_rollout_reused=True)
    metrics = copy.deepcopy(ref_row["metrics"])
    safe = _adjudicate(run, metrics, plan.seal["settings"])
    if safe != bool(ref_row["safe"]):
        raise ValueError("shared prefix safety disagrees with " + ref_arm)
    row = dict(root_id=root["root_id"], regime=regime, timing=timing, arm=plan.arm, mechanism=root["mechanism"],
               root=root, run=run, seal=plan.seal, safe=safe, status="PASS", metrics=metrics)
    if version is not None:
        row["protocol_version"] = version
    request = dict(rows=[ref_row, row], ref_arm=ref_arm, cand_arm=plan.arm,
                   allow_certification=getattr(entry, "partition", None) == "certification",
                   allow_sealed_replication=getattr(entry, "allow_sealed_replication", False))
    if getattr(entry, "protocol_version", None) == "v4" or version == _V44:
        # The reference already has its telemetry join keys. Match its
        # scenario identity before publishing the candidate's own attempt.
        if "follower_cohort" in ref_row:
            row["follower_cohort"] = run["follower_cohort"]
        for field in ("family_uid", "variant_uid"):
            if field in ref_row:
                row[field] = root[field]
        request["protocol_version"] = "v4"
    if sys.version_info < (3, 10):
        # Receipt classes require 3.10+. Keep this offline check separate from the policy process.
        # /4 direct replay needs every applied actor state, including the launch.
        for i, original in enumerate(request["rows"]):
            trimmed = {k: v for k, v in original["run"].items() if k not in ("rays", "verified_transparent_triggers")}
            if version != _V44:
                trimmed["snapshots"] = trimmed["snapshots"][-1:]
            request["rows"][i] = dict(original, run=trimmed)
        subprocess.run([entry.worker_python, "-I", "-B", str(Path(__file__).resolve()), "--verify-shared-prefix"],
                       input=encode_msg(request), text=True, check=True)
    else:
        _verify_shared_prefix(**request)
    return row


def _try_shared_prefix_emg_reuse(entry, root, name, regime, timing, plan, emg_row, versions,
                                 source_manifest_digest, pool, *, transparent_cache=None):
    return _try_shared_prefix_reuse(entry, root, name, regime, timing, plan, emg_row, versions,
                                    source_manifest_digest, pool, transparent_cache=transparent_cache)


def _continuation_outcome(safe, metrics, collisions, *, anchor_receipt=None):
    """Separate a demonstrated physical failure from missing or costly evidence."""
    if type(safe) is not bool or safe != _is_safe(metrics, collisions):
        raise ValueError("continuation safety disagrees with rollout")
    # A blocked action at the anchor was never tested. A subsequent veto is
    # part of the observed trajectory and cannot erase a measured outcome.
    denied = anchor_receipt is not None and _unsupported_request(anchor_receipt)
    if denied or not metrics["script_executed"] or not metrics["follower_tracking_ok"]:
        return dict(status=bank.UNTESTED, loss=None, acceptable=None)
    if collisions or not metrics["legal"]:
        return dict(status=bank.INFEASIBLE, loss=None, acceptable=None)
    return dict(status=bank.FEASIBLE, loss=float(not safe), acceptable=safe)


def _branch_policy_at(receipt, i, anchor, target, policy):
    if i >= anchor and receipt["node_path"] == target and receipt["raw_route_status"] != "UNKNOWN":
        return policy
    return None


def _continuation_telemetry(branch, anchor, target, outcome, policy=None):
    """Measure executed response from the anchor, including subsequent monitor interventions.

    Divergence compares applied control to the causal base on the same tick.
    Report peak speed reduction and signed peak lane displacement from anchor.
    """
    ticks = branch[anchor:]
    receipts = [tick["receipt"] for tick in ticks]
    first = receipts[0]
    observations = [tick["observation"]["ego"] for tick in ticks]
    ego = observations[0]
    divergence = next((i for i, r in enumerate(receipts, anchor)
                       if _control_diverged(r["u_applied"], r["u_base"])), None)
    if policy is None:
        policy = first["continuation_policy"]
    execution = bank.summarize_continuation_execution(branch, anchor, target, policy)
    # Preserve the meaning of the legacy anchor-only fields on replay.
    selected = execution["selected_at_anchor"]
    handback = next((i for i, r in enumerate(receipts) if r["phase"] == "BASE"), None)
    recovered = (selected and handback is not None
                 and any(r["phase"] == "RECOVERING" for r in receipts[:handback])
                 and all(r["phase"] != "PHYSICAL_FALLBACK" for r in receipts[:handback]))
    return dict(continuation_leaf_path=target, requested=first["raw_route_status"] == "REQUEST",
                support_admitted=first["leaf_support_state"] == "ACTIVE" and not _unsupported_request(first),
                trigger_passed=first["trigger_activate"], physically_feasible=first.get("physically_feasible"),
                selected=selected, first_applied_divergence=divergence,
                actual_delta_v=ego["speed_mps"] - min(e["speed_mps"] for e in observations),
                actual_lateral_displacement=max((e["lateral_offset_m"] - ego["lateral_offset_m"]
                                                 for e in observations), key=abs),
                monitor_override=any(r["emergency_active"] for r in receipts),
                recovery_completed=recovered, outcome=outcome, **execution)


ANCHOR_DIMENSIONS = ("overlap_bp", "edge_proximity_bp")


def _entry_anchors(decisions):
    """Use the unmodified prefix including the decision at first divergence."""
    for i, tick in enumerate(decisions):
        r = tick["receipt"]
        if (r["history_ready"] is True and r["route_status"] in ("PASS", "REQUEST")
                and r.get("bound") is True and r.get("trigger_reason") != "unbound_locus"
                and all(k in r["snapshot"] for k in ANCHOR_DIMENSIONS)
                and r.get("j_base") is not None and not r.get("emergency_active")
                and (i == 0 or decisions[i - 1]["receipt"]["phase"] == "BASE")):
            yield i, r
        if any(k in r and _control_diverged(r[k], r["u_base"]) for k in ("u_selected", "u_applied")):
            break


def choose_anchor_causal(decisions):
    """Stop at the first supported full-bank opportunity or approach."""
    for i, r in _entry_anchors(decisions):
        if r.get("leaf_support_state") != "ACTIVE" or r.get("library_complete") is not True:
            continue
        immediate, wait = r.get("j_imm_full"), r.get("w_wait_full")
        if ((immediate is not None and wait is not None and immediate > wait + 1e-9)
                or r["snapshot"].get("overlap_bp", 10001) <= 6000):
            return i
    return None


def _verify_incumbent(trace, settings, worker_python, *, causal_config=None):
    if any(d["receipt"].get("continuation_policy") is not None
           or d["receipt"].get("support_digest") != settings.get("leaf_support_sha256")
           or d["receipt"].get("discover_prior_probe") != settings.get("discover_prior_probe", False)
           or d["observation"]["decision_ns"] != i * 50000000 for i, d in enumerate(trace)):
        raise ValueError("anchor is not an incumbent tree trace")
    _verify_worker_trace(trace, settings, worker_python, causal_config=causal_config)


def _verify_worker_trace(trace, settings, worker_python, *, causal_config=None):
    request = dict(decisions=trace, arm="HEGEL_TREE", prior_sha256=settings.get("prior_sha256"),
                   tree_sha256=settings["tree_sha256"], wait_mode=settings.get("wait_mode", "full_wait"),
                   causal_config=causal_config)
    if sys.version_info >= (3, 10):
        _trace(**request)
    else:
        subprocess.run([worker_python, "-I", "-B", str(Path(__file__).resolve()), "--verify-anchor"],
                       input=encode_msg(request), text=True, check=True)


def _run_continuations(args):
    _require_training_design(args)
    data = decode_msg(args.continuation_request_json.read_bytes())
    requests = data.get("requests", [data])
    regimes = _csv(args.regimes, bank.DISCOVER_REGIMES)
    if (data.get("partition", args.partition) != args.partition or "regimes" in data or "probe" in data
            or "regime" in data and data["regime"] not in regimes
            or not isinstance(requests, list) or not requests
            or any(not isinstance(r, dict) or r.get("partition", "discover") != args.partition
                   or "regimes" in r or "probe" in r
                   or r.get("regime") not in regimes or r.get("timing") not in ("exogenous", "native")
                   for r in requests)):
        raise ValueError("SEALED_WITNESS_VIOLATION: expected developmental E/N/R/E_R anchors")
    raw_scope = data.get("scope", requests[0].get("scope"))
    scope = bank.DevelopmentScope.from_dict(raw_scope) if raw_scope is not None else None
    if args.anchor_version is None:
        args.anchor_version = data.get("anchor_version", requests[0].get("anchor_version"))
    if (args.anchor_version is not None and args.anchor_version not in ANCHOR_VERSIONS
            or data.get("anchor_version", args.anchor_version) != args.anchor_version):
        raise ValueError("inconsistent continuation anchor_version")
    for request in requests:
        bank._require_discover(args.partition, scope, regimes=(request["regime"],))
        if (request.get("scope") != raw_scope or scope and scope.timing != request["timing"]
                or request.get("anchor_version", args.anchor_version) != args.anchor_version):
            raise ValueError("SEALED_WITNESS_VIOLATION: inconsistent continuation scope")
    critical = args.partition == "dev_criticality"
    path = args.manifest_criticality_v1 if critical else args.manifest_v2
    if not path or not path.is_file() or not args.tree_json:
        raise ValueError("continuations require a sealed developmental manifest and incumbent --tree-json")
    manifest = (criticality.load_manifest_criticality_v1(path, official_xmls=args.official_xmls)
                if critical else _v2_manifest(args, None))
    if critical:
        _verify_dev_stress_manifest(manifest, required=getattr(args, "dev_stress", False),
                                    worker_python=args.worker_python)
    partition = _partition_roots(manifest, args.partition)
    roots = {partition[i]["root_id"]: partition[i]
             for i in parse_roots(args.roots or ":", len(partition))}
    if scope and (scope.manifest_schema != manifest["schema"] or scope.manifest_sha256 != manifest["sha256"]
                  or scope.eligible_family_digest != bank.eligible_family_digest(roots.values())):
        raise ValueError("SEALED_WITNESS_VIOLATION: continuation scope differs from manifest or families")
    # Inherit omitted options from the incumbent. Every tick is checked
    # against the resulting wait rule during native trace verification.
    versions, wait_modes = set(), set()
    for request in requests:
        trace = request["anchor_trace_decisions"]
        if not trace:
            raise ValueError("missing incumbent anchor")
        receipt = trace[0]["receipt"]
        monitor = receipt.get("monitor_record") or {}
        versions.add(monitor.get("monitor_version", "legacy_v0"))
        wait_modes.add(receipt.get("wait_mode", "full_wait"))
    if args.monitor_version is None:
        if len(versions) != 1:
            raise ValueError("mixed incumbent monitor versions")
        args.monitor_version = versions.pop()
    if len(wait_modes) != 1 or not wait_modes.issubset(WAIT_MODES):
        raise ValueError("mixed or invalid incumbent wait_mode")
    incumbent_wait = wait_modes.pop()
    if getattr(args, "wait_mode_explicit", False) or getattr(args, "wait_mode", "full_wait") != "full_wait":
        if args.wait_mode != incumbent_wait:
            raise ValueError("requested wait_mode disagrees with incumbent")
    args.wait_mode = incumbent_wait
    config = _policy_config(args, "HEGEL_TREE")
    seal = policy_seal("HEGEL_TREE", config, worker_python=args.worker_python)
    _verify_prior_digest(args, {"HEGEL_TREE": seal})
    settings = seal["settings"]
    version = config["library_version"]
    policies = bank.continuation_policies(version)
    jobs = {}
    for request in requests:
        rid, tick = request["root_id"], request["anchor_tick"]
        trace = request["anchor_trace_decisions"]
        selected = request.get("policies", list(policies))
        world_id = request.get("world_id", "%s/%s/%s/%s" % (rid, request["regime"], request["timing"], tick))
        if (type(rid) is not int or rid not in roots or type(tick) is not int or tick < 0
                or not isinstance(trace, list) or len(trace) <= tick or not isinstance(world_id, str)
                or not world_id.strip() or world_id in jobs or request.get("library_version", version) != version
                or request.get("tree_sha256", settings["tree_sha256"]) != settings["tree_sha256"]
                or not isinstance(selected, list) or not selected or any(p not in policies for p in selected)
                or len(set(selected)) != len(selected)):
            raise ValueError("invalid developmental anchor, incumbent or continuation bank")
        if scope is not None:
            scope.assert_family_allowed(roots[rid]["family_uid"])
        prefix = trace[:tick + 1]
        causal = args.anchor_version == "causal_stopping_v1"
        _verify_incumbent(prefix, settings, args.worker_python, causal_config=config if causal else None)
        if causal and choose_anchor_causal(prefix) != tick:
            raise ValueError("anchor_tick disagrees with causal_stopping_v1")
        target = trace[tick]["receipt"]["node_path"]
        if request.get("continuation_leaf_path", target) != target:
            raise ValueError("continuation target disagrees with anchor")
        jobs[world_id] = (roots[rid], request["regime"], request["timing"], tick, trace, selected)

    output = args.continuation_out_jsonl
    output.parent.mkdir(parents=True, exist_ok=True)
    carla, client, versions = _connect(args)
    current_town = stabilized_corridor = None
    world = None
    args = copy.copy(args)
    with ExitStack() as stack:
        args.worker_pool = _WorkerPool()
        stack.callback(args.worker_pool.close_all)
        stream = stack.enter_context(output.open("xb"))
        for world_id, (root, regime, timing, tick, trace, selected) in sorted(
                jobs.items(), key=lambda item: (item[1][0]["town"], item[0])):
            if current_town != root["town"]:
                current_town = root["town"]
                world = _load_rollout_town(client, current_town, args)
                stabilized_corridor = None
            corridor = current_town, root.get("corridor_uid", root["root_id"])
            if current_town in LARGEMAP_TOWNS and stabilized_corridor != corridor:
                _stabilize_largemap_origin(carla, world, root, args)
                stabilized_corridor = corridor
            expected_t0 = encode_msg(trace[0]["observation"])
            target = trace[tick]["receipt"]["node_path"]
            for policy in selected:
                branch_config = dict(config, continuation_policy=policy, continuation_anchor=tick,
                                     continuation_leaf_path=target)
                discarded_attempts = []
                for retries in range(MAX_T0_RETRIES):
                    run = _new_run(args, root, world_id + "/" + policy, regime, branch_config,
                                   versions, manifest["sha256"])
                    run["physx_t0_retries"] = retries
                    if current_town in LARGEMAP_TOWNS:
                        run["largemap_origin_stabilized"] = True
                    try:
                        with _episode(carla, client, world, args, root, run) as episode:
                            episode.anchor_prefix = trace[:tick]
                            episode.anchor_decision = trace[tick]
                            metrics = _rollout(episode, root, regime, timing, expected_t0_obs=expected_t0)
                            rear_samples = getattr(episode, "_rear_samples", ())
                        break
                    except _PhysXT0Mismatch as exc:
                        contact = run.get("collisions") or run.get("scene_contacts")
                        # A callback first seen during close also invalidates the prefix.
                        if contact and "t0_observation_diff" in run:
                            raise ValueError("%s with recorded contact" % exc) from exc
                        if contact or retries + 1 == MAX_T0_RETRIES:
                            raise
                        discarded_attempts.append(_discarded_retry_attempt(retries, exc, run))
                safe = _finalize_rollout(run, metrics, regime, rear_samples, settings)
                branch = run["decisions"]
                _verify_worker_trace(branch, settings, args.worker_python)
                if (len(branch) <= tick or branch[tick]["receipt"]["observation_digest"]
                        != trace[tick]["receipt"]["observation_digest"]
                        or any(branch[tick]["receipt"][k] != trace[tick]["receipt"][k]
                               for k in _TREE_AUTHORITY_FIELDS)
                        or branch[tick]["receipt"]["continuation_policy"] != policy
                        or any(d["receipt"].get("continuation_policy") !=
                               _branch_policy_at(d["receipt"], i, tick, target, policy)
                               for i, d in enumerate(branch))):
                    raise ValueError("branch did not reach the requested decision on the same observation")
                outcome = _continuation_outcome(safe, metrics, run["collisions"],
                                                anchor_receipt=branch[tick]["receipt"])
                record, = bank.build_verified_continuation_records(
                    trace, {policy: branch}, world_id=world_id, root_id=root["family_uid"],
                    anchor_tick=tick, outcomes={policy: outcome})
                row = dict(asdict(record), branch_trace=branch, partition=args.partition, regime=regime,
                           timing=timing, scenario_id=root["root_id"], library_version=version,
                           source_manifest_digest=manifest["sha256"], tree_sha256=run["tree_sha256"],
                           safe=safe, metrics=metrics, collisions=run["collisions"], actors=run["actors"],
                           versions=versions, timeline=run["timeline"], follower_cohort=args.follower_cohort,
                           physx_t0_retries=run["physx_t0_retries"],
                           **_continuation_telemetry(branch, tick, target, outcome, policy))
                if scope is not None:
                    row["scope"] = asdict(scope)
                if args.anchor_version:
                    row["anchor_version"] = args.anchor_version
                if discarded_attempts:
                    # Continuation consumers compare the four original fields
                    # exactly. Preserve detailed diagnostics beside that list.
                    for attempt in discarded_attempts:
                        if "t0_observation_diff" in attempt:
                            row.setdefault("discarded_t0_observation_diffs", []).append(
                                dict(attempt=attempt["attempt"], differences=attempt.pop("t0_observation_diff")))
                    row["discarded_retry_attempts"] = discarded_attempts
                _append_jsonl_row(stream, row, output.suffix == ".gz")


def _input_paths(args):
    return [p.resolve() for p in (*args.official_xmls, args.manifest_criticality_v1,
                                  getattr(args, "manifest_cert_cohort", None),
                                  args.prior_model_json, args.tree_json, args.leaf_support_json,
                                  args.continuation_request_json, args.arm_batch_json,
                                  args.corridor_triggers_cache, *_reference_paths(args.t0_reference_jsonl),
                                  *args.smoke_jsonl, *(args.in_jsonl or ())) if p]


def _load_arm_batch(args):
    assert_no_forbidden_eval_path(args.arm_batch_json)
    data = decode_msg(args.arm_batch_json.read_bytes())
    if data.get("schema") != "arm-batch/1" or not isinstance(data.get("entries"), list) or not data["entries"]:
        raise ValueError("expected non-empty arm-batch/1 entries")
    path_fields = {"tree_json", "leaf_support_json", "prior_model_json", "telemetry_dir", "out_jsonl"}
    choices = dict(library_version=("v1", "v2", "v3"), monitor_version=("legacy_v0", "predictive_v1"),
                   lane_verifier_version=("legacy", "actual_v1"),
                   wait_mode=WAIT_MODES, rear_mode=("hard_stop_legacy", "candidate_conditioned"))
    switches = {"conditional_recovery", "action_consistent", "clean_projection", "discover_prior_probe",
                "include_lane_geometry", "allow_learned_residual", "enable_owned_revision",
                "enable_protective_handoff", "revision_yield_bank", *V5_SWITCH_ARMS}
    allowed = path_fields.union(switches, choices, {"label", "arm", "require_prior_digest", "revision_cost"})
    inputs = set(_input_paths(args))
    inputs.update(p.resolve() for p in (args.xodr_root, args.manifest_v2, args.roots_cache) if p)
    outputs = [args.summary_json.resolve()] if args.summary_json else []
    if getattr(args, "cumulative_journal_jsonl", None):
        outputs.append(_cumulative_journal_path_v1(args))
    labels, shards = set(), []
    cli_digest = getattr(args, "require_prior_digest", None)
    for row in data["entries"]:
        if (not isinstance(row, dict) or set(row) - allowed or row.get("arm") not in MATRIX_ARMS
                or not isinstance(row.get("label"), str) or not row["label"].strip()
                or row["label"].strip() in labels or not row.get("out_jsonl")):
            raise ValueError("invalid arm batch entry or duplicate label")
        if cli_digest is not None and row.get("require_prior_digest") not in (None, cli_digest):
            raise ValueError("conflicting require_prior_digest between CLI and arm-batch entry")
        entry = copy.copy(args)
        entry.arm_batch_label = row["label"].strip()
        labels.add(entry.arm_batch_label)
        for name, value in row.items():
            if name in ("label", "arm") or (value is None and name != "revision_yield_bank"
                                            and name not in V5_SWITCH_ARMS):
                continue
            if name in path_fields:
                if not isinstance(value, str) or not value.strip():
                    raise ValueError("invalid arm batch path " + name)
                value = Path(value)
                assert_no_forbidden_eval_path(value)
            elif ((name in choices and value not in choices[name])
                  or (name == "revision_cost" and (type(value) not in (int, float)
                                                    or not math.isfinite(value) or value < 0.))
                  or (name in switches and type(value) is not bool)):
                raise ValueError("invalid arm batch option " + name)
            setattr(entry, name, value)
        if ((getattr(args, "protocol_version", None) in ("v3", "v4") or getattr(args, "retain_dev_retries", False))
                and entry.include_lane_geometry is not True):
            raise ValueError("matched acquisition requires include_lane_geometry for every arm")
        _validate_revision_yield_bank(entry, (row["arm"],))
        _enabled_v5_switches(entry, (row["arm"],))
        if row.get("wait_mode") is not None:
            entry.wait_mode_explicit = True
        if row.get("lane_verifier_version") is not None:
            entry.lane_verifier_version_explicit = True
        if entry.discover_prior_probe:
            _require_training_design(entry)
        inputs.update(p.resolve() for p in (entry.tree_json, entry.leaf_support_json, entry.prior_model_json) if p)
        outputs.append(entry.out_jsonl.resolve())
        if args.protocol_version == "v4" or getattr(args, "retain_dev_retries", False):
            outputs.append(_attempt_manifest_path_v4(entry.out_jsonl).resolve())
            if getattr(args, "protocol_version_exact", None) == _V44:
                outputs.append(_checkpoint_path_v44(entry.out_jsonl).resolve())
                outputs.append(_calibration_path_v44(entry.out_jsonl).resolve())
                if not getattr(args, "cumulative_journal_jsonl", None):
                    outputs.append(_cumulative_journal_path_v1(entry))
        if entry.telemetry_dir:
            outputs.append(entry.telemetry_dir.resolve())
            for name in SIDECARS:
                path = entry.telemetry_dir / name
                assert_no_forbidden_eval_path(path)
                outputs.append(path.resolve())
        shards.append((entry, (row["arm"],)))
    if len(outputs) != len(set(outputs)) or inputs.intersection(outputs):
        raise ValueError("batch outputs must be distinct from one another and input paths")
    return shards


def _verify_batch_cells(identities, root_ids, regimes, timings):
    """Every requested cell is assigned once, before resume or output I/O."""
    digests, cells = set(), set()
    for role, digest in identities:
        if digest in digests:
            raise ValueError("duplicate resolved policy seal in arm batch")
        digests.add(digest)
        for cell in product((role,), root_ids, regimes, timings):
            if cell in cells:
                raise ValueError("duplicate logical cell in arm batch")
            cells.add(cell)


def _run_matrix_batch(args):
    shards = _load_arm_batch(args)
    _collect_matrix(args, shards, batch=True)
    return [entry.out_jsonl for entry, _ in shards]


def _run_matrix(args):
    arms = _csv(args.arms, MATRIX_ARMS)
    arms.sort(key=lambda arm: arm != "B0")
    _collect_matrix(args, [(copy.copy(args), arms)])


def _stage_regimes(args):
    """Validate the requested stage before any shard, manifest or simulator I/O."""
    registered = getattr(args, "registration_json", None)
    replication = getattr(args, "replication_report_json", None)
    registration, protocol = _pinned_registration(args)
    args.protocol_version = protocol
    if getattr(args, "retain_dev_retries", False):
        # B0 and B5 must see the same initial map observation as the v3 tree arms.
        args.include_lane_geometry = True
    v3 = protocol == "v3"
    fresh = args.partition == "selection_v3"
    design_v3 = getattr(args, "manifest_v3", None)
    design_v4 = getattr(args, "manifest_v4", None)
    if protocol == "v4":
        if registration.get("schema") == _EMPIRICAL_SCHEMA and args.partition == "certification":
            raise ValueError("empirical evaluation keeps certification sealed")
        if not getattr(args, "follower_cohort_explicit", False):
            args.follower_cohort = registration.get("follower_cohort")
        designs = {"selection_v4": design_v4, "replication_sealed": args.manifest_criticality_v1,
                   "unopened_confirmation": args.manifest_v2, "certification": args.manifest_cert_cohort}
        if (not args.incremental_overlay or not designs.get(args.partition)
                or sum(map(bool, designs.values())) != 1 or args.roots_cache or design_v3
                or args.dual_dev_evidence_json or args.export_corridor_triggers_cache):
            raise ValueError("v4 requires --incremental-overlay and the registered stage manifest")
        if bool(replication) != (args.partition in ("unopened_confirmation", "certification")):
            raise ValueError("--replication-report-json is required only for v4 Confirmation and certification")
        if bool(args.confirmation_report_json) != (args.partition == "certification"):
            raise ValueError("--confirmation-report-json is required only for v4 certification")
        if args.summary_json and not args.signing_key_file:
            raise ValueError("v4 aggregation requires --signing-key-file")
        if not getattr(args, "official_xmls_explicit", False):
            # An omitted optional external replay uses the registered XML inventory.
            args.official_xmls = []
        args.include_lane_geometry = True
    elif design_v4 or args.partition == "selection_v4":
        raise ValueError("--manifest-v4 and selection_v4 require a v4 registration")
    elif v3:
        if (not args.incremental_overlay or args.partition not in (
                "selection_v3", "replication_sealed", "unopened_confirmation", "certification")
                or getattr(args, "dual_dev_evidence_json", None) or getattr(args, "export_corridor_triggers_cache", None)):
            raise ValueError("v3 requires --incremental-overlay and a registered v3 stage")
        if fresh and (args.aggregate_only or getattr(args, "summary_json", None)):
            raise ValueError("Selection-24 requires the five-arm evaluate_overlay_selection_v3()")
        needs_replication = args.partition in ("unopened_confirmation", "certification")
        if bool(replication) != needs_replication:
            raise ValueError("--replication-report-json is required only for v3 Confirmation and certification")
        if bool(args.confirmation_report_json) != (args.partition == "certification"):
            raise ValueError("--confirmation-report-json is required only for v3 certification")
        if (args.roots_cache or args.manifest_v2 and args.partition != "unopened_confirmation"
                or design_v3 and (args.manifest_v2 or args.manifest_criticality_v1 or args.manifest_cert_cohort)
                or fresh and not design_v3
                or args.partition == "unopened_confirmation" and not (design_v3 or args.manifest_v2)):
            raise ValueError("v3 requires one source manifest for the registered stage")
        if not getattr(args, "follower_cohort_explicit", False):
            args.follower_cohort = V3_DEFAULT_FOLLOWER
        args.include_lane_geometry = True
        if args.summary_json and not getattr(args, "signing_key_file", None):
            raise ValueError("v3 aggregation requires --signing-key-file")
    elif replication or fresh or design_v3 or getattr(args, "signing_key_file", None):
        raise ValueError("--manifest-v3, selection_v3 and v3 receipt options require v3 registration")
    allowed = _allowed_regimes(args.partition, protocol)
    if allowed is None:
        raise ValueError("unknown matrix partition")
    if args.regimes is None:
        args.regimes = DEFAULT_REGIMES if "T" in allowed else "E,N,R,E_R"
    regimes = _csv(args.regimes, DEFAULT_REGIMES.split(","))
    forbidden = set(regimes).difference(allowed)
    if forbidden:
        raise ValueError("forbidden regime for %s: %s" % (args.partition, ", ".join(sorted(forbidden))))
    cert_path = getattr(args, "manifest_cert_cohort", None)
    if bool(cert_path) != (args.partition == "certification"):
        raise ValueError("--partition certification and --manifest-cert-cohort must be used together")
    if cert_path and (args.manifest_v2 or args.manifest_criticality_v1 or args.roots_cache):
        raise ValueError("--manifest-cert-cohort cannot be combined with other designs")
    digest = getattr(args, "require_cert_manifest_sha256", None)
    if cert_path and digest is None and not (getattr(args, "require_cert_file_sha256", None)
                                           and getattr(args, "require_cert_canonical_sha256", None)):
        raise ValueError("--manifest-cert-cohort requires --require-cert-manifest-sha256")
    if digest is not None and (not cert_path or not re.fullmatch("[0-9a-fA-F]{64}", digest)):
        raise ValueError("--require-cert-manifest-sha256 requires --manifest-cert-cohort and a SHA-256 digest")
    if any(getattr(args, k, None) for k in _CERT_INPUTS) and not cert_path:
        raise ValueError("cohort pins and exclusions require certification")
    lock = getattr(args, "selection_lock_json", None)
    pin = getattr(args, "expected_selection_lock_digest", None)
    if (args.partition in SEALED_PARTITIONS and getattr(args, "timing_twins", None) not in (None, "exogenous")
            and not (args.partition == "selection" and args.aggregate_only and not args.incremental_overlay)):
        raise ValueError("sealed stages require exogenous timing")
    if args.partition in SEALED_PARTITIONS and (
            getattr(args, "preflight_only", False) or registered or getattr(args, "incremental_overlay", False)):
        if not registered:
            raise ValueError("sealed preflight requires --registration-json")
        if set(regimes) != allowed:
            raise ValueError("sealed preflight requires the complete stage regime set")
        if args.partition not in ("selection", *VERSIONED_SELECTIONS) and not lock:
            raise ValueError("post-Selection stages require --selection-lock-json")
    if lock or pin is not None:
        if (not lock or not registered or args.partition not in SEALED_PARTITIONS
                or args.partition in ("selection", *VERSIONED_SELECTIONS)
                or not re.fullmatch("[0-9a-f]{64}", pin or "")):
            raise ValueError("expected --selection-lock-json with --expected-selection-lock-digest "
                             "for a registered post-Selection stage")
    if getattr(args, "incremental_overlay", False):
        if getattr(args, "probe_builder", None) or not getattr(args, "cert_allocation", None):
            raise ValueError("incremental overlay cannot consume probe data")
        if set(regimes) != allowed:
            raise ValueError("incremental overlay requires the complete stage regime set")
        if args.cert_allocation != "joint_95" or not args.registration_json:
            raise ValueError("incremental overlay requires joint_95 and --registration-json")
        if args.timing_twins not in (None, "exogenous"):
            raise ValueError("incremental overlay requires exogenous timing")
    if getattr(args, "registration_json", None) and args.aggregate_only and not args.incremental_overlay:
        raise ValueError("registered aggregation requires --incremental-overlay")
    if getattr(args, "confirmation_report_json", None) and not (cert_path and args.incremental_overlay):
        raise ValueError("confirmation report requires incremental certification")
    return regimes


def _check_cert_geometry(root):
    """Require the sampled geometry and launch distance used by _episode."""
    profile = _root_physics(root)
    extension = root.get("upstream_extension", {})
    n = len(extension.get("route", ()))
    if (not root.get("town") or root.get("sign") not in (-1, 1)
            or "adjacent_m" not in root or "emergence_m" not in root
            or any(len(root.get(k, ())) != 26 or len(extension.get(k, ())) != n
                   for k in ("route", "rotations", "lane_widths"))
            or 5. * n < profile["ego_speed_mps"] * profile["prehistory_s"]):
        raise ValueError("missing or insufficient certification corridor geometry")


def _observation_only_b0(row):
    """A bare initial observation can freeze t=0 but cannot authorize reuse or a later retry."""
    return row["arm"] == "B0" and _observation_only(row)


def _observation_only(row):
    decisions = row["run"].get("decisions", ())
    return (len(decisions) == 1 and set(decisions[0]) == {"observation"}
            and "ticks" not in row.get("metrics", {}))


def _preflight_seals(plans, partition, manifest_digest, registration=None, confirmation=None,
                     selection_lock=None, expected_lock_digest=None, dual_dev_evidence_json=None,
                     selection_manifest=None, *, worker_python=None, replication_report=None,
                     protocol_version=None, manifest=None, official_xmls=None, xodr_by_town=None,
                     follower_cohort=V3_DEFAULT_FOLLOWER, plan_labels=None):
    """Rebuild the requested full worker seals without connecting to CARLA."""
    if partition == "dev_stress" and not isinstance(manifest, Mapping):
        raise ValueError("DEV-Stress preflight requires a complete manifest")
    if isinstance(manifest, Mapping):
        _verify_dev_stress_manifest(manifest, required=partition == "dev_stress", worker_python=worker_python)
    registration = _registration_document(registration)
    dev = (registration is None and protocol_version in _FROZEN_PROTOCOLS
           and partition in ("discover", "dev_criticality", "dev_stress"))
    protocol = "v4" if dev else _overlay_protocol(registration, protocol_version)
    v3, v4 = protocol == "v3", protocol == "v4" and not dev
    if v4 and partition not in _V4_STAGES or not v4 and partition == "selection_v4":
        raise ValueError("v4 requires a registered v4 stage")
    if not v3 and (not v4 and replication_report is not None or partition == "selection_v3"):
        raise ValueError("Fresh Selection and replication receipts require a v3 registration")
    if not _same_worker_runtime(worker_python):
        request = dict(plans=plans, partition=partition, manifest_digest=manifest_digest,
                       registration=registration, confirmation=confirmation, selection_lock=selection_lock,
                       expected_lock_digest=expected_lock_digest, dual_dev_evidence_json=dual_dev_evidence_json,
                       selection_manifest=selection_manifest)
        if plan_labels is not None:
            request["plan_labels"] = plan_labels
        if v3 or v4 or dev:
            request.update(protocol_version=protocol_version or protocol, replication_report=replication_report, manifest=manifest,
                           follower_cohort=follower_cohort, xodr_by_town=xodr_by_town,
                           official_xmls=list(map(str, official_xmls)) if official_xmls else None)
        try:
            result = subprocess.run([str(worker_python), "-I", "-B", str(Path(__file__).resolve()),
                                     "--verify-overlay-preflight"], input=encode_msg(request), text=True, check=True,
                                    env=worker_environment(), stdout=subprocess.PIPE if v4 or dev else None)
        except subprocess.CalledProcessError as exc:
            if v3 or v4 or dev:
                raise ValueError(protocol + " worker rejected overlay preflight") from exc
            raise
        if dev:
            return decode_msg(result.stdout)
        return decode_msg(result.stdout)["reset_digests"] if v4 else None
    if v3:
        from hegel_contingency.overlay_screen import preflight_overlay_v3

        return preflight_overlay_v3(
            partition, registration=registration, selection_lock=selection_lock,
            expected_lock_digest=expected_lock_digest, replication_report=replication_report,
            confirmation_report=confirmation, plans=plans, manifest=manifest,
            manifest_digest=manifest_digest, official_xmls=official_xmls,
            xodr_by_town=xodr_by_town, follower_cohort=follower_cohort)
    from hegel_contingency._native_kernel import verify_native_backend_seal
    from hegel_contingency.contingency_arms import UnifiedContingencyExecutor
    from hegel_contingency.overlay_screen import (
        AUTHORITATIVE_ORIGINAL_COMMIT, AUTHORITATIVE_V2_WIRING_COMMIT,
        check_stage_pin, read_document, validate_confirmation_report, validate_overlay_registration,
        validate_dual_dev_evidence, validate_selection_lock, verify_support,
    )

    registration = read_document(registration)
    if v4:
        preflight_stage, _ = _v4_stage_handlers(registration)
        if dual_dev_evidence_json is not None:
            raise ValueError("v4 DEV proof must be bound in the registration")
        reg = preflight_stage(partition, registration=registration, selection_lock=selection_lock,
                              expected_lock_digest=expected_lock_digest, replication_report=replication_report,
                              confirmation_report=confirmation, manifest=manifest, official_xmls=official_xmls,
                              xodr_by_town=xodr_by_town, follower_cohort=follower_cohort)
        if plans is None and manifest_digest is None:
            return
        if manifest is None or manifest["sha256"] != manifest_digest:
            raise ValueError("missing or unregistered v4 manifest")
        if plans is None:
            return
        native_pins = [{k: v for k, v in reg["native_backend_seal"].items() if k != "shared_object_sha256"}]
    elif dev:
        # The same strict dispatch is required by the first live reset and DEV qualification.
        from hegel_contingency.native_attestation_v3 import get_native_backend_seal

        native_pins, reg = [get_native_backend_seal()], None
    else:
        native_pins = [registration[key] for key in ("expected_native_backend", "native_backend_seal")
                       if isinstance(registration, Mapping) and key in registration]
        for expected in native_pins:
            verify_native_backend_seal(expected)
        reg = validate_overlay_registration(registration) if registration or partition in SEALED_PARTITIONS else None
        if reg:
            check_stage_pin(reg, partition, manifest_digest)
    if partition in SEALED_PARTITIONS and not v4:
        if not dual_dev_evidence_json:
            raise ValueError("sealed collection requires --dual-dev-evidence-json")
        validate_dual_dev_evidence(dual_dev_evidence_json, reg, selection_manifest=selection_manifest)
    if partition == "certification" and not confirmation:
        raise ValueError("certification requires --confirmation-report-json")
    winner = None
    if partition in SEALED_PARTITIONS and partition != "selection" and not v4:
        if not selection_lock or not expected_lock_digest:
            raise ValueError("post-Selection preflight requires an independently pinned Selection lock")
        lock = read_document(selection_lock)
        if not isinstance(lock, Mapping):
            raise ValueError("expected a Selection lock")
        winner = validate_selection_lock(lock.get("selection_lock", lock), registration,
                                         expected_lock_digest=expected_lock_digest)
    if not v4 and confirmation is not None and validate_confirmation_report(
            confirmation, registration, expected_lock_digest=expected_lock_digest) != winner:
        raise ValueError("confirmation winner differs from the Selection lock")
    frozen = dev or v4 and reg["protocol_version"] in (*_FROZEN_PROTOCOLS, _EMPIRICAL_VERSION)
    if frozen:
        from hegel_contingency.tree_promotion import (
            OVERLAY_PROTOCOL_V4_3_DIGEST, OVERLAY_PROTOCOL_V4_3_SPEC, OVERLAY_PROTOCOL_V4_3_VERSION,
        )

        roles = OVERLAY_PROTOCOL_V4_3_SPEC["frozen_workers"]["settings"]
        if not plans or plan_labels is not None and len(plan_labels) != len(plans):
            raise ValueError("missing or mismatched v4/3 plans")
    reset_digests = []
    for index, (arm, config, seal) in enumerate(plans):
        if v4 and seal["code_commit"] != reg["executable_commit"]:
            raise ValueError("unregistered v4 executable")
        sources = seal.get("sources")
        if not isinstance(sources, Mapping):
            raise ValueError("invalid plan seal sources")
        has_native_sources = "_native_kernel.py" in sources or "native/lattice_kernel.c" in sources
        if "native_backend" in seal:
            verify_native_backend_seal(seal["native_backend"])
            for expected in native_pins:
                verify_native_backend_seal(expected, seal["native_backend"])
        elif (has_native_sources or os.environ.get("HC_REQUIRE_NATIVE_BACKEND") == "1"
              or not (reg and not native_pins and seal.get("code_commit") in (
                  AUTHORITATIVE_ORIGINAL_COMMIT, AUTHORITATIVE_V2_WIRING_COMMIT))):
            # An archived v2 manifest (pre-native) must also match the registered full policy digest below.
            raise ValueError("missing native_backend in plan seal")
        if partition in SEALED_PARTITIONS and arm == "B5" and (
                config.get("library_version") != "v2" or config.get("lane_verifier_version", "legacy") != "legacy"):
            raise ValueError("sealed B5 requires canonical v2 + legacy settings")
        settings = seal["settings"]
        if frozen:
            name = next((n for n, expected in roles.items() if settings == expected), None)
            label = plan_labels[index] if plan_labels is not None else None
            if name is None or label in roles and name != label:
                raise ValueError("worker configuration does not match a frozen v4/3 role")
            _verify_v43_tree_settings(name, config, sealed_settings=settings)
        executor = UnifiedContingencyExecutor.from_reset_config(config)
        run = dict(config=config, settings_digest=executor.settings_digest, prior_sha256=executor.prior_sha256,
                   tree_sha256=executor.tree_sha256, tree_file_sha256=settings.get("tree_file_sha256"),
                   support_digest=settings.get("leaf_support_sha256"), **executor.authority_settings())
        if frozen and arm == "HEGEL_TREE":
            if executor.tree is None or not config.get("leaf_support_path"):
                raise ValueError("v4/3 requires both tree and support artifacts")
            run.update(include_lane_geometry=_include_lane_geometry(SimpleNamespace(), config),
                       tree_file_sha256=executor.tree.file_sha256,
                       support_digest=hashlib.sha256(Path(config["leaf_support_path"]).read_bytes()).hexdigest())
        if frozen:
            _verify_v43_tree_settings(name, config, receipt_or_seal=run, sealed_settings=settings)
        if "native_backend" in seal:
            run["native_backend"] = seal["native_backend"]
        digest = _recorded_seal(arm, run, seal).digest()
        if frozen and reg and reg["active_seals"].get(name) != digest:
            raise ValueError("unregistered v4/3 role seal for " + name)
        if reg:
            if v4 and arm == "HEGEL_TREE":
                if digest not in _v4_tree_seals(reg, partition):
                    raise ValueError("unregistered v4 tree")
            elif arm == "HEGEL_TREE":
                names = [k for k in reg["entrants"] if reg["active_seals"][k] == digest]
                if len(names) != 1 or winner is not None and names[0] != winner:
                    raise ValueError("unregistered candidate or substituted winner")
                verify_support(reg["entrants"][names[0]], (config["tree_json_path"], config["leaf_support_path"]))
            elif arm not in ("B0", "B0_emg", "B5") or reg["active_seals"][arm] != digest:
                raise ValueError("unregistered comparator seal: " + arm)
        if digest in reset_digests:
            raise ValueError("duplicate resolved policy seal")
        reset_digests.append(digest)
    if dev:
        if protocol_version == _V44:
            from hegel_contingency.tree_promotion import OVERLAY_PROTOCOL_V4_4_DIGEST
            return dict(reset_digests=reset_digests, protocol_version=_V44,
                        protocol_digest=OVERLAY_PROTOCOL_V4_4_DIGEST, registration_digest=None)
        return dict(reset_digests=reset_digests, protocol_version=OVERLAY_PROTOCOL_V4_3_VERSION,
                    protocol_digest=OVERLAY_PROTOCOL_V4_3_DIGEST, registration_digest=None)
    if v4:
        return reset_digests


def _registered_preflight_request(args):
    def path(value):
        return str(value) if isinstance(value, Path) else value

    # Share the same registration snapshot across preflight and all live resets.
    registration, protocol = _pinned_registration(args)
    return dict(partition=args.partition, protocol_version=getattr(args, "protocol_version_exact", protocol),
                worker_python=args.worker_python,
                follower_cohort=args.follower_cohort,
                registration=registration, selection_lock=path(args.selection_lock_json),
                expected_lock_digest=args.expected_selection_lock_digest,
                replication_report=path(args.replication_report_json), confirmation=path(args.confirmation_report_json))


def _plan_seals(entry, arms):
    configs = {arm: _policy_config(entry, arm) for arm in arms}
    seals = {arm: policy_seal(arm, config, worker_python=entry.worker_python) for arm, config in configs.items()}
    _verify_prior_digest(entry, seals)
    return configs, seals


def _collect_matrix(args, shards, *, batch=False):
    regimes = _stage_regimes(args)
    amended = getattr(args, "protocol_version_exact", None) == _V44
    if not amended or not (getattr(args, "retain_dev_retries", False) or args.protocol_version == "v4"):
        for entry, _ in shards:
            if entry.out_jsonl:
                _reject_v44_shard(entry.out_jsonl)
    v3 = args.protocol_version == "v3"
    registered_worker = v3 or args.protocol_version == "v4"
    retain_attempts = args.protocol_version == "v4" or getattr(args, "retain_dev_retries", False)
    if registered_worker:
        # Check the chain and the existing native cache in the actual worker
        # interpreter before loading a design or allowing policy_seal to build.
        receipt_request = _registered_preflight_request(args)
        _preflight_seals(plans=None, manifest_digest=None, **receipt_request)
        if batch:
            protected = {Path(p).resolve() for k in _OVERLAY_PATHS if (p := getattr(args, k, None))}
            for entry, _ in shards:
                outputs = [entry.out_jsonl]
                if retain_attempts:
                    outputs.append(_attempt_manifest_path_v4(entry.out_jsonl))
                    if amended:
                        outputs.append(_checkpoint_path_v44(entry.out_jsonl))
                        outputs.append(_calibration_path_v44(entry.out_jsonl))
                        outputs.append(_cumulative_journal_path_v1(entry))
                if entry.telemetry_dir:
                    outputs.extend(entry.telemetry_dir / name for name in SIDECARS)
                if protected.intersection(p.resolve() for p in outputs):
                    raise ValueError("batch output cannot overwrite a registered %s input" % args.protocol_version)
    preflight = getattr(args, "preflight_only", False)
    design = (getattr(args, "manifest_cert_cohort", None) or getattr(args, "manifest_criticality_v1", None)
              or getattr(args, "manifest_v4", None) or getattr(args, "manifest_v3", None) or args.manifest_v2)
    # V2 checks file existence and registration in _v2_manifest. The other
    # two loaders validate their own design pins before the registration check.
    external_sealed = args.partition in ("replication_sealed", "certification")
    if external_sealed or preflight or getattr(args, "registration_json", None):
        _require_registered_manifest(args.partition, design)
    if (preflight or getattr(args, "registration_json", None)
            or getattr(args, "require_manifest_sha256", None)) and not (design and design.is_file()):
        raise ValueError("preflight requires an existing registered manifest")
    timings = _csv(args.timing_twins or "exogenous", ("exogenous", "native"))
    if args.partition in SEALED_PARTITIONS and timings != ["exogenous"]:
        raise ValueError("sealed stages require exogenous timing")
    baselines = {} if any(entry.telemetry_dir for entry, _ in shards) else None
    critical_path = getattr(args, "manifest_criticality_v1", None)
    probe_builder = getattr(args, "probe_builder", None)
    partition = None
    if args.partition == "certification":
        if args.registration_json and not args.confirmation_report_json:
            raise ValueError("certification requires --confirmation-report-json")
        manifest = _load_cohort(args.manifest_cert_cohort, **{k: getattr(args, k, None) for k in _CERT_INPUTS},
                                incremental_overlay=args.incremental_overlay,
                                registration_json=(
                                    _v3_cohort_pins(args.registration_json, args.require_cert_file_sha256) if v3 else
                                    _v4_cohort_pins(receipt_request["registration"], args.require_cert_file_sha256)
                                    if registered_worker else args.registration_json))
        partition = _partition_roots(manifest, args.partition)
        if not v3:  # V3 checks all four stage geometries in _verify_manifest.
            for root in partition:
                _check_cert_geometry(root)
    elif registered_worker:
        if args.partition == "replication_sealed":
            criticality.assert_partition_allowed(args.partition, allow_sealed_replication=args.allow_sealed_replication)
        assert_no_forbidden_eval_path(design)
        manifest = decode_msg(design.read_bytes())
        try:
            partition = _partition_roots(manifest, args.partition)
            if not manifest.get("sha256"):
                raise ValueError("missing %s manifest digest" % args.protocol_version)
        except (TypeError, KeyError) as exc:
            raise ValueError("incomplete %s stage manifest" % args.protocol_version) from exc
    elif critical_path:
        criticality.assert_partition_allowed(args.partition, allow_sealed_replication=args.allow_sealed_replication)
        manifest = criticality.load_manifest_criticality_v1(critical_path, official_xmls=args.official_xmls or None)
        _verify_dev_stress_manifest(manifest, required=getattr(args, "dev_stress", False),
                                    worker_python=args.worker_python)
        partition = (probe_builder(manifest) if probe_builder else _partition_roots(manifest, args.partition))
    elif (args.partition in SEALED_PARTITIONS or preflight or getattr(args, "registration_json", None)
          or getattr(args, "require_manifest_sha256", None)
          or batch and args.manifest_v2 and args.manifest_v2.is_file()
          or args.t0_reference_jsonl and args.manifest_v2 and args.partition == "discover"):
        manifest = _v2_manifest(args, None)
        partition = _partition_roots(manifest, args.partition)
    selection_ids = None
    if partition is not None:
        _check_manifest_digest(manifest, getattr(args, "require_manifest_sha256", None))
        if not partition:
            raise ValueError("empty DEV partition: " + args.partition)
        if args.partition == "selection_v4":
            selection_ids = _selection_v4_root_ids(manifest, args.roots)
    if external_sealed and not getattr(args, "registration_json", None):
        raise ValueError("sealed collection requires --registration-json")
    checked = [_plan_seals(entry, arms) for entry, arms in shards]
    if registered_worker or retain_attempts:
        planned = [(arm, config, seals[arm]) for configs, seals in checked for arm, config in configs.items()]
        labels = [getattr(entry, "arm_batch_label", None) for entry, arms in shards for arm in arms]
    if registered_worker:
        # Only a fully registered stage and its exact worker policies may
        # inspect a resumed shard or use a reference trajectory.
        xodrs = None
        if args.partition in VERSIONED_SELECTIONS and args.xodr_root:
            xodrs = {town: str(_xodr_path(args.xodr_root, town)) for town in manifest["opendrive_sha256_by_town"]}
        reset_digests = _preflight_seals(plans=planned, plan_labels=labels, manifest_digest=manifest["sha256"],
                                         manifest=manifest, xodr_by_town=xodrs,
                                         official_xmls=args.official_xmls or None, **receipt_request)
        if not v3:
            reg = receipt_request["registration"]
            if not isinstance(reset_digests, list) or len(reset_digests) != len(planned):
                raise ValueError("missing registered v4 reset pins")
            acquisition = _empirical_acquisition_v44(reg) if reg.get("schema") == _EMPIRICAL_SCHEMA else reg
            acquisition_digest = canonical_digest(acquisition)
            pins = iter(reset_digests)
            for (entry, _), (_, seals) in zip(shards, checked):
                if entry.follower_cohort != receipt_request["registration"]["follower_cohort"]:
                    raise ValueError("mismatched v4/2 plan follower cohort")
                entry.v4_reset_pins = {arm: (seal, next(pins)) for arm, seal in seals.items()}
                entry.v4_protocol_pins = dict(protocol_version=args.protocol_version_exact,
                                              protocol_digest=acquisition["protocol_digest"],
                                              registration_digest=acquisition_digest)
    elif retain_attempts:
        # Python 3.8 obtains the same protocol pins used by the isolated evaluator.
        result = _preflight_seals(plans=planned, plan_labels=labels, partition=args.partition,
                                  manifest_digest=None, worker_python=args.worker_python,
                                  protocol_version=args.protocol_version_exact)
        pins = iter(result.pop("reset_digests"))
        for (entry, _), (_, seals) in zip(shards, checked):
            entry.v4_reset_pins = {arm: (seal, next(pins)) for arm, seal in seals.items()}
            entry.v4_protocol_pins = dict(result)
    if v3:
        reg = receipt_request["registration"]
        for (entry, _), (_, seals) in zip(shards, checked):
            if (entry.protocol_version != "v3" or entry.include_lane_geometry is not True
                    or entry.follower_cohort != reg["follower_cohort"]):
                raise ValueError("mismatched v3 observation schema or follower cohort")
            entry.v3_reset_pins = {}
            for arm, seal in seals.items():
                names = [name for name, binding in reg["policy_bindings"].items()
                         if binding["settings"] == seal["settings"]]
                if len(names) != 1:
                    raise ValueError("ambiguous v3 plan seal")
                entry.v3_reset_pins[arm] = (seal, reg["active_seals"][names[0]])
    roles = {d: n for n, d in reg["active_seals"].items()} if registered_worker else {}
    if batch:
        identities = []
        for (entry, _), (_, seals) in zip(shards, checked):
            for arm, seal in seals.items():
                if registered_worker:
                    digest = getattr(entry, args.protocol_version + "_reset_pins")[arm][1]
                    identities.append((roles[digest], digest))
                else:
                    # Resolved settings have already replaced paths with file
                    # identities. Distinct paths do not make different policies.
                    identities.append((entry.arm_batch_label, make_packet_digest(seal)))
        if partition is None:
            # Legacy map discovery assigns one common set of roots to all arms.
            root_ids = (None,)
        elif selection_ids is not None:
            root_ids = selection_ids
        else:
            positions = range(len(partition)) if probe_builder else parse_roots(args.roots or ":", len(partition))
            root_ids = [partition[i]["root_id"] for i in positions]
        _verify_batch_cells(identities, root_ids, regimes, timings)
    t0_ref = {}
    t0_ref_stabilized = set()
    t0_ref_b0_rows = {}
    if args.t0_reference_jsonl:
        expected = None if partition is None else {r["root_id"]: r for r in partition}
        b0_seal = None
        if v3:
            b0_seal = dict(planned[0][2], settings=reg["policy_bindings"]["B0"]["settings"])
        elif expected is not None:
            b0_seal = policy_seal("B0", _policy_config(args, "B0"), worker_python=args.worker_python)
        t0_ref = _load_t0_reference(
            args.t0_reference_jsonl, expected_roots=expected, expected_b0_seal=b0_seal,
            worker_python=args.worker_python,
            legacy_b5=args.partition == "discover" and not batch and not args.discover_prior_probe
            and shards[0][1] == ["B5"],
            stabilized=t0_ref_stabilized, ref_rows=t0_ref_b0_rows)
    plans, old_roots = [], {}
    journals, server_state = {}, {}
    if amended:
        server_uid = os.getenv("HC_SERVER_INSTANCE_UID") or uuid4().hex
    for index, (entry, arms) in enumerate(shards):
        configs, seals = checked[index]
        done, previous = set(), {}
        if entry.out_jsonl:
            ledger_type = _AttemptLedgerV44 if amended else _AttemptLedgerV4
            entry.attempt_ledger = ledger_type(entry.telemetry_dir) if retain_attempts else None
            if amended:
                ledger = entry.attempt_ledger
                ledger.partition = "dev_stress" if getattr(args, "dev_stress", False) else args.partition
                ledger.arm_labels = {a: roles[entry.v4_reset_pins[a][1]] if registered_worker
                                     else getattr(entry, "arm_batch_label", a) for a in arms}
                path = _cumulative_journal_path_v1(entry)
                if path not in journals:
                    campaign = entry.v4_protocol_pins.get("registration_digest") or canonical_digest(
                        [str(entry.out_jsonl.resolve().parent), ledger.partition])
                    journals[path] = _CumulativeAttemptJournalV1(path, campaign, server_uid, server_state=server_state)
                ledger.journal = journals[path]
            done, previous = _completed(entry.out_jsonl, args.resume, seals, baselines=baselines,
                                        cohort=args.follower_cohort, t0_ref=t0_ref,
                                        worker_python=entry.worker_python,
                                        expected_roots={r["root_id"]: r for r in partition} if partition else None,
                                        attempt_ledger=entry.attempt_ledger,
                                        protocol_version=_V44 if amended else args.protocol_version,
                                        protocol_pins=getattr(entry, "v4_protocol_pins", None),
                                        expected_partition=args.partition if partition is not None else None,
                                        expected_manifest_digest=manifest["sha256"] if partition is not None else None,
                                        probe=CROSSED_PROBE if probe_builder else None)
            if amended:
                entry.calibration_history_v44 = entry.attempt_ledger.calibration_history
        if batch and any(key[3] not in seals for key in done):
            raise ValueError("unexpected arm in batch shard")
        for i, root in previous.items():
            if old_roots.setdefault(i, root) != root:
                raise ValueError("inconsistent completed roots across shards")
        for arm in arms:
            plans.append(SimpleNamespace(index=index, args=entry, arm=arm, config=configs[arm],
                                         seal=seals[arm], done=done))
    for journal in journals.values():
        journal.verify_complete()
    if server_state.get("restart_reason") == "proactive_stale_server_recycle":
        raise SystemExit(EXIT_CODE_PROACTIVE_SERVER_RECYCLE)
    if preflight or getattr(args, "registration_json", None):
        by_id = {r["root_id"]: r for r in partition}
        if any(by_id.get(uid) != root for uid, root in old_roots.items()):
            raise ValueError("resumed shard outside registered partition")
        if selection_ids is None:
            positions = parse_roots(args.roots or ":", len(partition))
        if journals and args.resume:
            requested = selection_ids if selection_ids is not None else [partition[i]["root_id"] for i in positions]
            if all((i, r, t, p.arm) in p.done for i, r, t, p in product(requested, regimes, timings, plans)):
                return
        if not registered_worker and not retain_attempts:
            selection_manifest = args.manifest_v2 or args.discover_manifest
            request = dict(plans=[(p.arm, p.config, p.seal) for p in plans], partition=args.partition,
                           manifest_digest=manifest["sha256"],
                           selection_manifest=str(selection_manifest) if selection_manifest else None,
                           dual_dev_evidence_json=str(args.dual_dev_evidence_json) if args.dual_dev_evidence_json else None,
                           registration=str(args.registration_json) if args.registration_json else None,
                           selection_lock=str(args.selection_lock_json) if args.selection_lock_json else None,
                           expected_lock_digest=args.expected_selection_lock_digest,
                           confirmation=str(args.confirmation_report_json) if args.confirmation_report_json else None)
            _preflight_seals(worker_python=args.worker_python, **request)
        if preflight:
            return
    crossed = bool(partition is not None or args.manifest_v2 or args.prehistory_s)
    if not crossed:
        indices = parse_roots(args.roots or "0-11")
        if all((i, r, t, p.arm) in p.done for i, r, t, p in product(indices, regimes, timings, plans)):
            return
    carla, client, versions = _connect(args)
    if crossed:
        if partition is None:
            manifest = _v2_manifest(args, client)
            partition = _partition_roots(manifest, args.partition)
        if not partition:
            raise ValueError("empty DEV partition: " + args.partition)
        source_manifest_digest = partition[0]["source_manifest_digest"] if probe_builder else manifest["sha256"]
        roots = {r["root_id"]: r for r in partition}
        # The probe expands the requested corridors into all crossed scenarios.
        if selection_ids is not None:
            indices = selection_ids
        elif probe_builder:
            indices = list(roots)
        else:
            indices = [partition[i]["root_id"] for i in parse_roots(args.roots or ":", len(partition))]
    else:
        roots = discover_firewalled_dev12_roots(client, args.official_xmls, args.towns,
                                                xodr_root=args.xodr_root, roots_cache=args.roots_cache)
        source_manifest_digest = make_packet_digest(dict(schema="dev12-roots/1", towns=args.towns, roots=roots))
    keys = [(i, r, t, p) for i, r, t, p in product(indices, regimes, timings, plans)
            if (i, r, t, p.arm) not in p.done]
    for i, previous in old_roots.items():
        if (crossed and i not in roots) or encode_msg(roots[i]) != encode_msg(previous):
            raise ValueError("root discovery changed since previous run")
    reuse_enabled = batch and not probe_builder and not getattr(args, "no_shared_prefix_reuse", False)
    parent_tree_plan = None
    if reuse_enabled:
        trees = [p for p in plans if p.arm == "HEGEL_TREE"]
        if len(trees) > 1:
            parent_tree_plan = next((p for p in trees if not p.config.get("enable_owned_revision")
                                     and not p.config.get("enable_protective_handoff")), None)
    if batch:
        priority = {"B0": 0, "B0_emg": 1}
        keys.sort(key=lambda k: (roots[k[0]]["town"], k[0], k[1], k[2],
                                 priority.get(k[3].arm, 2 if k[3] is parent_tree_plan else 3), k[3].index))
    else:
        # Preserve requested root, regime, timing and arm order within each town.
        keys.sort(key=lambda k: roots[k[0]]["town"])
    with ExitStack() as stack:
        pool = _WorkerPool()
        stack.callback(pool.close_all)
        streams = {}
        for entry, _ in shards:
            entry.worker_pool = pool
            path = entry.out_jsonl
            path.parent.mkdir(parents=True, exist_ok=True)
            if retain_attempts:
                entry.attempt_stream = stack.enter_context(_attempt_manifest_path_v4(path).open("ab"))
                if amended:
                    entry.checkpoint_stream = stack.enter_context(_checkpoint_path_v44(path).open("ab"))
            is_gz = path.suffix == ".gz"
            stream = streams[path] = stack.enter_context(path.open("ab" if is_gz else "a+b"))
            if not is_gz and stream.tell():
                stream.seek(-1, 2)
                if stream.read(1) != b"\n":
                    stream.write(b"\n")  # valid final object without newline
        # Only PASS rows from this collection can supply rollout reuse, including on resume.
        b0_plan = emg_plan = None
        b0_completed, emg_completed, parent_tree_completed = {}, {}, {}
        if reuse_enabled:
            # If multiple comparator configurations were requested, use the last in batch order.
            b0_plan = next((p for p in reversed(plans) if p.arm == "B0"), None)
            emg_plan = next((p for p in reversed(plans) if p.arm == "B0_emg"), None)
        references = [(p, cache) for p, cache in ((b0_plan, b0_completed), (emg_plan, emg_completed),
                                                  (parent_tree_plan, parent_tree_completed))
                      if p is not None]
        current_town = stabilized_corridor = world = None
        transparent_cache = {}

        def prepare_town(root, key, plan, run):
            nonlocal current_town, stabilized_corridor, world
            entry = plan.args
            if current_town != root["town"]:
                current_town = root["town"]
                world = _load_rollout_town(client, current_town, args)
                transparent_cache.clear()
                stabilized_corridor = None
            corridor = current_town, root.get("corridor_uid", root["root_id"])
            stabilize = current_town in LARGEMAP_TOWNS and (
                not args.t0_reference_jsonl or key in t0_ref_stabilized
            )
            if stabilize:
                if stabilized_corridor != corridor:
                    _stabilize_largemap_origin(carla, world, root, entry)
                    stabilized_corridor = corridor
                run["largemap_origin_stabilized"] = True
            if (key not in t0_ref and plan.arm == "B0" and current_town in LARGEMAP_TOWNS
                    and hasattr(world, "get_spectator")):
                expected = _canonical_largemap_t0(
                    carla, client, world, entry, root, key[1], key[2], versions,
                    source_manifest_digest, plan.config, transparent_cache)
                if expected is not None:
                    t0_ref[key] = expected
            return stabilize

        pending_cells = deque(keys)
        while pending_cells:
            i, regime, timing, plan = pending_cells.popleft()
            entry, arm = plan.args, plan.arm
            root = roots[i]
            key = i, regime, timing
            for _, completed in references:
                if key not in completed:
                    completed.clear()
            name = "%02d/%s/%s/%s" % (i, regime, timing, arm)
            run_args = (entry, root, name, regime, plan.config, versions, source_manifest_digest)
            run = _new_run(*run_args)
            discarded_attempts = []
            row = dict(root_id=i, regime=regime, timing=timing, arm=arm, mechanism=root["mechanism"],
                       root=root, run=run, seal=plan.seal, safe=False, status="FAIL")
            if probe_builder:
                row["probe"] = CROSSED_PROBE
            if amended:
                # Calibration has its own durable START/FINISH pairs. Only the
                # scored rollout may execute within the attempt manifest pair.
                need_stabilize = prepare_town(root, key, plan, run)
                calibration = entry.calibration_history_v44.get((*key, arm))
                if calibration:
                    row.update(calibration_uid=calibration[-1]["calibration_uid"],
                               calibration_digest=calibration[-1]["sha256"])
                    _verify_calibration_v44(row, entry.calibration_history_v44)
                    calibrated = _calibrated_t0_v44(calibration)
                    if calibrated is not None and t0_ref.get(key) != calibrated:
                        raise ValueError("changed v4/4 B0 calibration reference")
                row.update(entry.v4_protocol_pins)
                _append_durable_v44(entry.attempt_stream, entry.attempt_ledger.start(row))
                writer = _CheckpointWriterV44(entry.checkpoint_stream, run)
                episode = None
            # Shared replay may acquire and reset a worker before any live episode exists.
            prefix_worker = SimpleNamespace(worker_request_pending=False)
            try:
                if not amended:
                    need_stabilize = prepare_town(root, key, plan, run)
                expected_t0 = t0_ref.get(key)
                refs = {}
                check_prefix = (arm in ("B0_emg", "B5", "HEGEL_TREE")
                                and "continuation_policy" not in plan.config)
                if check_prefix:
                    for ref_plan, completed in references:
                        if ref_plan is emg_plan and arm != "HEGEL_TREE":
                            continue
                        if ref_plan is parent_tree_plan and (arm != "HEGEL_TREE" or plan is parent_tree_plan):
                            continue
                        if key in completed:
                            refs[ref_plan.arm] = completed[key]
                candidate = None
                ref_arm = _REUSE_REFERENCE.get(arm)
                with _worker_phase(prefix_worker):
                    # Earlier protocols measured B5 in its own live rollout.
                    if ref_arm in refs and (arm != "B5" or amended):
                        candidate = _try_shared_prefix_reuse(
                            entry, root, name, regime, timing, plan, refs[ref_arm], versions,
                            source_manifest_digest, pool, transparent_cache=transparent_cache)
                    if candidate is None and "HEGEL_TREE" in refs:
                        candidate = _try_shared_prefix_reuse(
                            entry, root, name, regime, timing, plan, refs["HEGEL_TREE"], versions,
                            source_manifest_digest, pool, transparent_cache=transparent_cache,
                            ref_arm_override="HEGEL_TREE")
                if candidate is not None:
                    if (expected_t0 is not None
                            and encode_msg(candidate["run"]["decisions"][0]["observation"]) != expected_t0):
                        raise _PhysXT0Mismatch("shared prefix differed from frozen initial state")
                    if amended:
                        # A verified, command-identical replay has its own attempt
                        # identity. Only the measured physical tape is reused.
                        candidate.update({k: row[k] for k in ("attempt_uid", "attempt_index", "parent_attempt_uid",
                                                              "previous_attempt_uid", *_PROTOCOL_FIELDS_V4)})
                        candidate["run"].pop("physx_t0_retries", None)
                        candidate["run"]["attempt_uid"] = row["attempt_uid"]
                        entry.attempt_ledger.verify_recovery(candidate)
                    row, run = candidate, candidate["run"]
                    continue  # Publish through the same attempt and sidecar path below.
                # External B0 evidence can constrain live observations only, never authorize rollout reuse.
                if (check_prefix and "B0" not in refs and not probe_builder
                        and not getattr(args, "no_shared_prefix_reuse", False)):
                    ext_b0 = t0_ref_b0_rows.get(key)
                    if (ext_b0 is not None and ext_b0["run"].get("versions") == versions
                            and ext_b0["run"].get("source_manifest_digest") == source_manifest_digest):
                        refs["B0"] = ext_b0
                prefix_refs = []
                for ref_name, ref_row in refs.items():
                    with _worker_phase(prefix_worker):
                        source = _prefix_decisions(entry, root, regime, timing, plan, ref_row, versions,
                                                   source_manifest_digest, transparent_cache)
                    if source:
                        if ref_name == "HEGEL_TREE":
                            # The signed /4 inventory names the policy, not its shared worker.
                            ref_name = "empty_v3_T1" if amended else "parent_HEGEL_TREE"
                        ref = (ref_name, source, ref_row["run"].get("verified_transparent_triggers"))
                        if amended:
                            ref += (ref_row["attempt_uid"], _first_contact_tick_v44(ref_row))
                        prefix_refs.append(ref)
                rollout_options = dict(expected_t0_obs=expected_t0)
                if amended:
                    rollout_options.update(protocol_version=_V44, checkpoint_writer=writer)
                if prefix_refs:
                    rollout_options["prefix_refs"] = prefix_refs
                for retries in range(1 if amended else MAX_T0_RETRIES):
                    if not amended:
                        run["physx_t0_retries"] = retries
                    try:
                        with _episode(carla, client, world, entry, root, run,
                                      transparent_cache=transparent_cache) as episode:
                            metrics = _rollout(episode, root, regime, timing, **rollout_options)
                            rear_samples = getattr(episode, "_rear_samples", ())
                            row["metrics"] = metrics
                        break
                    except _PhysXT0Mismatch as exc:
                        if amended:
                            raise
                        # A late sensor callback during close must preserve the failed row.
                        if run.get("collisions") or run.get("scene_contacts") or retries + 1 == MAX_T0_RETRIES:
                            raise
                        if retain_attempts and any(
                                run.get(k) != [] for k in ("collisions", "scene_contacts")):
                            raise
                        discarded_attempts.append(_discarded_retry_attempt(retries, exc, run))
                        if retain_attempts:
                            discarded_attempts[-1].update({k: v for k, v in run.items() if k.endswith("_frame")})
                            # Publish each startup attempt before replacing its
                            # run. The final row separately declares these UIDs.
                            discarded = dict(row, status="DISCARDED", **discarded_attempts[-1])
                            discarded["run"] = {k: v for k, v in run.items() if k != "physx_t0_retries"}
                            _publish_attempt_v4(entry, streams[entry.out_jsonl], discarded, None)
                        run = row["run"] = _new_run(*run_args)
                        if need_stabilize:
                            run["largemap_origin_stabilized"] = True
                safe = _finalize_rollout(run, metrics, regime, rear_samples, plan.seal["settings"])
                if amended:
                    metrics.update(_contact_aware_legality_v44(row))
                    if (metrics.get("terminal_callback_reconciliation_ok") is not True
                            or metrics["contact_legality_class"] == "INVALID_CHRONOLOGY" or writer.failed):
                        raise ValueError("invalid terminal callbacks, applied legality or durable checkpoint")
                    entry.attempt_ledger.verify_recovery(row)
                if arm == "B0" and key not in t0_ref:
                    _freeze_b0_t0(t0_ref, row)
                row.update(status="PASS", safe=safe)
            except BaseException as exc:
                if amended:
                    if _failed_attempt_v44(row, exc, episode, writer,
                                           worker_failed=prefix_worker.worker_request_pending,
                                           ledger=entry.attempt_ledger):
                        pending_cells.appendleft((i, regime, timing, plan))
                        if row["status"] != "DISCARDED" and not run.get("server_confirmed_rpc_timeouts"):
                            current_town = None
                        continue
                    raise
                row.update(error="%s: %s" % (type(exc).__name__, exc))
                raise
            finally:
                if discarded_attempts:
                    run["discarded_retry_attempts"] = discarded_attempts
                for ref_plan, completed in references:
                    if plan is ref_plan and row["status"] == "PASS" and not _observation_only_b0(row):
                        # A bare DEV12 tree sample has no applied trace to replay.
                        if not crossed and plan is parent_tree_plan and _observation_only(row):
                            continue
                        completed[key] = row
                if retain_attempts:
                    baseline = _publish_attempt_v4(entry, streams[entry.out_jsonl], row,
                                                   baselines.get(key) if baselines else None,
                                                   writer=writer if amended else None)
                    if baselines is not None and arm == "B0" and row["status"] == "PASS" and (baseline or amended):
                        baselines[key] = baseline or _baseline(run, final_row=row)
                else:
                    attempt = telemetry.build_episode_manifest(row)
                    row.update({field: attempt[field] for field in telemetry.JOIN_KEYS})
                    _append_jsonl_row(streams[entry.out_jsonl], row, entry.out_jsonl.suffix == ".gz")
                    if baselines is not None and arm == "B0" and row["status"] == "PASS":
                        baselines[key] = _baseline(run, final_row=row)
                    if entry.telemetry_dir:
                        _write_telemetry(entry.telemetry_dir, attempt, row, baselines.get(key), entry.worker_python)
                shared = run.get("shared_prefix_execution")
                suffix = " [shared-prefix=%s]" % shared["reference_arm"] if shared else ""
                if args.partition in SEALED_PARTITIONS:
                    print(name, row["status"], flush=True)
                else:
                    print(name, row["status"], "safe=%s%s" % (row["safe"], suffix), flush=True)


_CERT_DIGESTS = ("require_cert_file_sha256", "require_cert_canonical_sha256", "require_sampling_frame_digest",
                 "excluded_dev_v2_sha256", "excluded_dev_crit_v1_sha256")
_CERT_PATHS = ("excluded_family_uids_json", "source_cert_cohort", "discover_manifest", "dev_criticality_manifest")
_CERT_INPUTS = ("require_cert_manifest_sha256", *_CERT_DIGESTS, *_CERT_PATHS)
_OVERLAY_PATHS = ("registration_json", "confirmation_report_json", "selection_lock_json", "dual_dev_evidence_json",
                  "replication_report_json", "manifest_v3", "manifest_v4", "signing_key_file", *_CERT_PATHS)


def _aggregation_options(args):
    # Keep direct dispatch and the isolated interpreter on the same argument list.
    options = {name: getattr(args, name) for name in (
        *_CERT_INPUTS, "cert_allocation", "incremental_overlay", "registration_json", "confirmation_report_json",
        "selection_lock_json", "expected_selection_lock_digest", "dual_dev_evidence_json",
        "require_manifest_sha256", "tree_json", "leaf_support_json", "partition", "allow_sealed_replication",
        "regimes")}
    if getattr(args, "dev_stress", False):
        options["partition"] = "dev_stress"
    family = _PROTOCOL_FAMILIES.get(args.protocol_version)
    if family == "v4":
        _pinned_registration(args)
    if family in ("v3", "v4") or args.replication_report_json:
        options.update(protocol_version=getattr(args, "protocol_version_exact", args.protocol_version),
                       replication_report_json=args.replication_report_json,
                       official_xmls=args.official_xmls, signing_key_file=args.signing_key_file,
                       follower_cohort=args.follower_cohort)
    if family == "v4":
        options["expected_registration_digest"] = getattr(args, "expected_registration_digest", None)
        if getattr(args, "cumulative_journal_jsonl", None):
            options["cumulative_journal_jsonl"] = args.cumulative_journal_jsonl
        options["xodr_root"] = args.xodr_root
        options["telemetry_dir"] = args.telemetry_dir
    return options


def _aggregation_command(args, paths):
    cmd = [args.worker_python, "-I", "-B", "-u", str(Path(__file__).resolve()),
           "--aggregate-only", "--aggregation-worker", "--in-jsonl", *map(str, paths)]
    options = dict(_aggregation_options(args), timing_twins=args.timing_twins, summary_json=args.summary_json,
                   manifest_v2=args.manifest_v2, manifest_criticality_v1=args.manifest_criticality_v1,
                   manifest_cert_cohort=args.manifest_cert_cohort, manifest_v3=args.manifest_v3,
                   manifest_v4=args.manifest_v4)
    official = options.pop("official_xmls", None)
    if official:
        cmd.extend(["--official-xmls", *map(str, official)])
    for name, value in options.items():
        if value is not None and value is not False:
            cmd.append("--" + name.replace("_", "-"))
            if value is not True:
                cmd.append(str(value))
    return cmd


def _matrix_parser(*, description=__doc__, probe=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=20000)
    parser.add_argument("--tm-port", type=int, default=8000)
    parser.add_argument("--worker-python", action=_ExplicitOption,
                        default=sys.executable if sys.version_info >= (3, 10) else "python3.11")
    parser.add_argument("--no-rendering-rollout", action="store_true",
                        help="disable rendering outside live depth verification")
    parser.add_argument("--corridor-triggers-cache", type=Path, help="sealed GPU depth proofs")
    parser.add_argument("--require-cached-triggers", action="store_true",
                        help="fail before any depth camera check on a cache miss")
    parser.add_argument("--arm-batch-json", type=Path, help="run arm-batch/1 entries grouped by town")
    parser.add_argument("--no-shared-prefix-reuse", action="store_true",
                        help="disable rollout reuse and pre-divergence prefix retries")
    parser.add_argument("--official-xmls", nargs="+", type=Path, action=_ExplicitOption,
                        default=[] if probe else [Path("bench2drive220.xml"), Path("bench2drive_0.0.4_val.xml")])
    parser.add_argument("--manifest-criticality-v1", type=Path, required=probe,
                        help="read a sealed dev-criticality/1 design")
    parser.add_argument("--preflight-only", action="store_true", help="verify design and policy seals offline")
    parser.add_argument("--incremental-overlay", action="store_true")
    parser.add_argument("--protocol-version", choices=(*_PROTOCOL_FAMILIES, _EMPIRICAL_VERSION),
                        help="require a matching protocol (default: detect from registration)")
    parser.add_argument("--expected-selection-lock-digest", metavar="SHA256")
    parser.add_argument("--expected-registration-digest", help=argparse.SUPPRESS)
    parser.add_argument("--require-manifest-sha256")
    parser.add_argument("--excluded-dev-digests", nargs=2, metavar=("DEV_V2", "DEV_CRIT_V1"))
    for name in _CERT_DIGESTS:
        parser.add_argument("--" + name.replace("_", "-"), metavar="SHA256")
    for name in _OVERLAY_PATHS:
        parser.add_argument("--" + name.replace("_", "-"), type=Path)
    if probe:
        parser.add_argument("--partition", choices=("dev_criticality",), default="dev_criticality")
        parser.set_defaults(xodr_root=None, roots_cache=None, manifest_v2=None, smoke_jsonl=[],
                            manifest_cert_cohort=None, require_cert_manifest_sha256=None,
                            prehistory_s=criticality.PREHISTORY_S, allow_sealed_replication=False,
                            export_corridor_triggers_cache=None, discover_prior_probe=False,
                            continuation_request_json=None, continuation_out_jsonl=None,
                            summary_json=None, aggregate_only=False, in_jsonl=None)
    else:
        parser.add_argument("--export-corridor-triggers-cache", type=Path, metavar="OUT_JSON",
                            help="export depth proofs offline from --in-jsonl shards")
        parser.add_argument("--xodr-root", type=Path, help="CARLA Maps directory for CPU discovery")
        parser.add_argument("--roots-cache", type=Path, help="read or atomically create the sealed DEV12 JSON")
        parser.add_argument("--manifest-v2", type=Path, help="read or create a sealed crossed dev-roots/2 design")
        parser.add_argument("--manifest-cert-cohort", type=Path, help="read a cert-cohort-unopened/1 design")
        parser.add_argument("--require-cert-manifest-sha256", metavar="SHA256",
                            help="required canonical or file SHA-256 for --manifest-cert-cohort")
        parser.add_argument("--cert-allocation", choices=("joint_95", "separate_99_95"), default="joint_95",
                            help="certification confidence allocation (default: joint_95)")
        parser.add_argument("--allow-sealed-replication", action="store_true")
        parser.add_argument("--smoke-jsonl", type=Path, nargs="+", default=[],
                            help="prior smoke shards to pin in discover when creating --manifest-v2")
        parser.add_argument("--partition", choices=(*ALLOWED_REGIMES, *VERSIONED_SELECTIONS, "dev_stress"),
                            default="discover")
        parser.add_argument("--prehistory-s", type=float, default=0.,
                            help="causal approach in seconds (legacy 0, new crossed design defaults to 3.5)")
        parser.add_argument("--discover-prior-probe", action="store_true")
        parser.add_argument("--continuation-request-json", type=Path)
        parser.add_argument("--continuation-out-jsonl", type=Path)
        parser.add_argument("--anchor-version", choices=ANCHOR_VERSIONS,
                            help="bind continuation rows to the online loop's anchor rule")
        parser.add_argument("--summary-json", type=Path)
        parser.add_argument("--aggregate-only", action="store_true")
        parser.add_argument("--aggregation-worker", action="store_true", help=argparse.SUPPRESS)
        parser.add_argument("--in-jsonl", nargs="+", type=Path)
    parser.add_argument("--follower-cohort", action=_ExplicitOption, choices=FOLLOWER_COHORTS,
                        default="irreversible_legacy")
    parser.add_argument("--tree-json", type=Path)
    parser.add_argument("--leaf-support-json", type=Path)
    parser.add_argument("--library-version", choices=("v1", "v2", "v3"),
                        help="pin the action library (default: inherit tree tag, otherwise v1)")
    parser.add_argument("--include-lane-geometry", action="store_true",
                        help="include map and box geometry on every arm for coupled comparisons with v3")
    parser.add_argument("--lane-verifier-version", choices=("legacy", "actual_v1"),
                        help="default to legacy for v1/v2 and actual_v1 for v3")
    parser.add_argument("--monitor-version", choices=("legacy_v0", "predictive_v1"),
                        help="use predictive_v1 by default for v3 and for v2 tree and comparator runs")
    parser.add_argument("--wait-mode", choices=WAIT_MODES, default="full_wait", action=_WaitModeAction)
    parser.add_argument("--enable-owned-revision", action="store_true")
    parser.add_argument("--revision-yield-bank", action="store_true",
                        help="allow verified braking/yield fallback with --enable-owned-revision on HEGEL_TREE")
    parser.add_argument("--enable-protective-handoff", action="store_true")
    parser.add_argument("--enable-track-memory", action="store_true",
                        help="retain short-lived monitor tracks on B0_emg, B5, G6 and HEGEL_TREE")
    parser.add_argument("--enable-v5-hidden-physics", action="store_true",
                        help="use causal front braking estimates and hidden stop checks on HEGEL_TREE")
    parser.add_argument("--enable-v5-locus-latch", action="store_true",
                        help="retain physical vetoes across transient support exits on HEGEL_TREE")
    parser.add_argument("--enable-v5-unified-initiation", action="store_true",
                        help="verify deeper yield contracts before activation on authorized HEGEL_TREE leaves")
    parser.add_argument("--enable-v52-shared-profile", action="store_true",
                        help="use shared braking profiles, degraded owned revisions and protective handoff on HEGEL_TREE")
    parser.add_argument("--enable-v52-arrival-window", action="store_true",
                        help="verify persistent multi-speed hidden crossing windows on HEGEL_TREE")
    parser.add_argument("--enable-v52-early-handback", action="store_true",
                        help="preview safe early recovery from owned braking on HEGEL_TREE")
    parser.add_argument("--enable-v52-certified-recovery", action="store_true",
                        help="verify owned progress pulses and their braking backups on HEGEL_TREE")
    parser.add_argument("--enable-v52-obligation-monitor", action="store_true",
                        help="track hidden crossing obligations across ownership changes on HEGEL_TREE")
    parser.add_argument("--revision-cost", type=float, default=0.)
    recovery = parser.add_mutually_exclusive_group()
    recovery.add_argument("--conditional-recovery", dest="conditional_recovery", action="store_true")
    recovery.add_argument("--no-conditional-recovery", dest="conditional_recovery", action="store_false")
    parser.set_defaults(conditional_recovery=None)
    parser.add_argument("--rear-mode", choices=("hard_stop_legacy", "candidate_conditioned"),
                        default="hard_stop_legacy")
    parser.add_argument("--clean-projection", action="store_true")
    parser.add_argument("--action-consistent", action="store_true")
    parser.add_argument("--telemetry-dir", type=Path)
    parser.add_argument("--t0-reference-jsonl", type=Path, action="append",
                        help="match B0 initial observations and eligible live prefixes (repeat for multiple shards)")
    parser.add_argument("--towns", default=",".join(TOWNS), help="comma-separated discovery towns")
    parser.add_argument("--arms", default=DEFAULT_ARMS)
    parser.add_argument("--roots", help=("development corridor indices (all mechanisms)" if probe
                                         else "indices in the requested partition (all by default)"))
    parser.add_argument("--regimes")
    parser.add_argument("--timing-twins", nargs="?", const="exogenous,native")
    parser.add_argument("--prior-model-json", type=Path)
    parser.add_argument("--allow-learned-residual", action="store_true",
                        help="enable the learned residual ablation for HEGEL_TREE")
    parser.add_argument("--require-prior-digest", metavar="SHA256",
                        help="require this SHA-256 digest of --prior-model-json before any rollout")
    parser.add_argument("--out-jsonl", type=Path)
    parser.add_argument("--cumulative-journal-jsonl", type=Path,
                        help="v4/4 attempt journal shared by this invocation (default per output shard)")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retain-dev-retries", action="store_true",
                        help="retain separate startup attempts for Discover, DEV-Criticality and DEV-Stress")
    return parser


def main(argv=None):
    parser = _matrix_parser()
    return _run_cli(parser, parser.parse_args(argv))


def _run_cli(parser, args):
    if getattr(args, "retain_dev_retries", False) and args.partition not in ("discover", "dev_criticality", "dev_stress"):
        parser.error("--retain-dev-retries requires a DEV partition")
    if args.partition == "dev_stress":
        # Stress is a DEV-only criticality design, with its own signed assignment pin.
        if not args.manifest_criticality_v1:
            parser.error("dev_stress requires --manifest-criticality-v1")
        args.partition = "dev_criticality"
        args.dev_stress = True
    if args.excluded_dev_digests:
        if args.excluded_dev_v2_sha256 or args.excluded_dev_crit_v1_sha256:
            parser.error("specify the two DEV exclusion digests only once")
        args.excluded_dev_v2_sha256, args.excluded_dev_crit_v1_sha256 = args.excluded_dev_digests
    try:
        _stage_regimes(args)
    except ValueError as exc:
        parser.error(str(exc))
    args.lane_verifier_version_explicit = args.lane_verifier_version is not None
    if not args.lane_verifier_version_explicit:
        args.lane_verifier_version = "legacy"
    if args.partition in criticality.PARTITIONS:
        criticality.assert_partition_allowed(args.partition, allow_sealed_replication=args.allow_sealed_replication)
        if not args.manifest_criticality_v1 and not args.manifest_v3:
            parser.error("criticality partitions require --manifest-criticality-v1")
    if args.manifest_criticality_v1:
        if args.manifest_v2 or args.roots_cache or args.partition not in criticality.PARTITIONS:
            parser.error("use --manifest-criticality-v1 only with a criticality partition and no other design")
        if args.prehistory_s not in (0., criticality.PREHISTORY_S):
            parser.error("criticality prehistory is fixed at 3.5 s")
    continuation = bool(args.continuation_request_json or args.continuation_out_jsonl)
    if not args.arm_batch_json and (args.revision_yield_bank or any(getattr(args, k, False) for k in V5_SWITCH_ARMS)):
        try:
            arms = ("HEGEL_TREE",) if continuation else _csv(args.arms, MATRIX_ARMS)
            _validate_revision_yield_bank(args, arms)
            _enabled_v5_switches(args, arms)
        except ValueError as exc:
            parser.error(str(exc))
    if args.require_cached_triggers and not args.corridor_triggers_cache:
        parser.error("--require-cached-triggers requires --corridor-triggers-cache")
    if args.arm_batch_json and (args.out_jsonl or args.aggregate_only or continuation
                                or args.export_corridor_triggers_cache):
        parser.error("--arm-batch-json requires a separate live run")
    if args.export_corridor_triggers_cache and (args.preflight_only or not args.in_jsonl or args.out_jsonl or continuation
                                                or args.aggregate_only or args.corridor_triggers_cache
                                                or args.summary_json):
        parser.error("--export-corridor-triggers-cache requires a separate offline run with --in-jsonl")
    if args.timing_twins is None and not args.aggregate_only:
        args.timing_twins = "exogenous"
    if args.discover_prior_probe or continuation:
        _require_training_design(args)
    args.towns = tuple(t.strip() for t in args.towns.split(","))
    for path in args.official_xmls:
        assert_official_xml_path(path)
    overlay_inputs = [getattr(args, k) for k in _OVERLAY_PATHS if getattr(args, k, None)]
    sidecars = [args.telemetry_dir / name for name in SIDECARS] if args.telemetry_dir else []
    for path in (args.xodr_root, args.roots_cache, args.prior_model_json, args.out_jsonl,
                 args.leaf_support_json, args.continuation_request_json, args.continuation_out_jsonl,
                 args.tree_json, args.manifest_v2, args.manifest_criticality_v1, args.manifest_cert_cohort,
                 args.telemetry_dir,
                 args.arm_batch_json, args.corridor_triggers_cache, args.export_corridor_triggers_cache,
                 *sidecars, *overlay_inputs, *args.smoke_jsonl,
                 *_reference_paths(args.t0_reference_jsonl), args.summary_json, *(args.in_jsonl or ())):
        if path is not None:
            assert_no_forbidden_eval_path(path)
    outputs = [p.resolve() for p in (args.roots_cache, args.manifest_v2, args.out_jsonl,
                                      args.continuation_out_jsonl, args.summary_json,
                                      args.export_corridor_triggers_cache,
                                      args.telemetry_dir, *sidecars) if p]
    if args.out_jsonl and (args.protocol_version == "v4" or getattr(args, "retain_dev_retries", False)):
        outputs.append(_attempt_manifest_path_v4(args.out_jsonl).resolve())
        if getattr(args, "protocol_version_exact", None) == _V44:
            outputs.append(_checkpoint_path_v44(args.out_jsonl).resolve())
            outputs.append(_calibration_path_v44(args.out_jsonl).resolve())
            outputs.append(_cumulative_journal_path_v1(args))
    inputs = _input_paths(args) + [p.resolve() for p in overlay_inputs]
    if len(set(outputs)) != len(outputs) or set(outputs).intersection(inputs):
        parser.error("cache, shard and summary paths must be distinct from one another and input files")
    if not math.isfinite(args.prehistory_s) or (args.prehistory_s and args.prehistory_s < 3.5):
        parser.error("--prehistory-s must be zero or at least 3.5 seconds")
    if args.roots_cache and (args.manifest_v2 or args.prehistory_s):
        parser.error("legacy --roots-cache has no upstream extension, use --manifest-v2")
    if args.smoke_jsonl and not args.manifest_v2:
        parser.error("--smoke-jsonl requires --manifest-v2")
    design_path = (args.manifest_v4 or args.manifest_v3 or args.manifest_v2
                   or args.manifest_criticality_v1 or args.manifest_cert_cohort)
    if args.partition != "discover" and not design_path:
        parser.error("selection and confirmation require --manifest-v2")
    if args.export_corridor_triggers_cache:
        _export_corridor_triggers_cache(args.in_jsonl, args.export_corridor_triggers_cache)
        return 0
    if args.corridor_triggers_cache:
        args.cached_triggers = _load_corridor_triggers_cache(args.corridor_triggers_cache)
    if args.preflight_only:
        if continuation or args.aggregate_only or args.in_jsonl:
            parser.error("--preflight-only does not consume trajectories or produce summaries")
        if args.arm_batch_json:
            _run_matrix_batch(args)
        else:
            _run_matrix(args)
        return 0
    if continuation:
        if (not args.continuation_request_json or not args.continuation_out_jsonl
                or args.out_jsonl or args.summary_json or args.aggregate_only or args.resume):
            parser.error("use --continuation-request-json and --continuation-out-jsonl as a separate run")
        _run_continuations(args)
        return 0
    if args.aggregate_only:
        # A 3.8 launcher can itself be isolated. Only prevent recursive dispatch
        # when the designated aggregation interpreter is too old.
        if sys.version_info < (3, 10) and args.aggregation_worker:
            parser.error("the isolated aggregation worker requires Python 3.10+")
        if not args.in_jsonl or not args.summary_json:
            parser.error("--aggregate-only requires --in-jsonl and --summary-json")
        paths = args.in_jsonl
    elif args.arm_batch_json:
        paths = _run_matrix_batch(args)
    else:
        if (not args.out_jsonl and args.manifest_v2 and not args.summary_json
                and args.protocol_version not in ("v3", "v4")):
            _require_registered_manifest(args.partition, args.manifest_v2)
            if not args.xodr_root and not args.manifest_v2.exists():
                parser.error("creating a manifest without a server requires --xodr-root")
            _v2_manifest(args, None)
            return 0
        if not args.out_jsonl and args.roots_cache and not args.summary_json:
            if not args.xodr_root and not args.roots_cache.exists():
                parser.error("creating a cache without a server requires --xodr-root")
            discover_firewalled_dev12_roots(None, args.official_xmls, args.towns,
                                            xodr_root=args.xodr_root, roots_cache=args.roots_cache)
            return 0
        if not args.out_jsonl:
            parser.error("live collection requires --out-jsonl")
        paths = [args.out_jsonl]
        _run_matrix(args)
    if args.summary_json:
        registered_worker = args.protocol_version in ("v3", "v4")
        in_worker = args.aggregation_worker and os.environ.get("HC_V3_AGG_IN_WORKER") == "1"
        if (registered_worker and not in_worker
                and (getattr(args, "worker_python_explicit", False) or sys.version_info < (3, 10))):
            subprocess.run(_aggregation_command(args, paths), check=True,
                           env=dict(worker_environment(), HC_V3_AGG_IN_WORKER="1"))
        elif sys.version_info < (3, 10):
            subprocess.run(_aggregation_command(args, paths), check=True)
        else:
            report = aggregate_jsonl(paths, args.summary_json, expected_manifest=design_path,
                                     timings=args.timing_twins, **_aggregation_options(args))
            if report.get("status") == "STOP_INVALID_PANEL":
                return 1
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--verify-dev-stress-pin"]:
        _check_dev_stress_pin(decode_msg(sys.stdin.readline()))
        sys.exit(0)
    if sys.argv[1:] == ["--verify-overlay-preflight"]:
        request = decode_msg(sys.stdin.readline())
        result = _preflight_seals(worker_python=None, **request)
        if _PROTOCOL_FAMILIES.get(request.get("protocol_version")) == "v4":
            sys.stdout.write(encode_msg(result if isinstance(result, dict) else dict(reset_digests=result)))
        sys.exit(0)
    if sys.argv[1:] == ["--verify-ref-seal"]:
        _check_recorded_seal(**decode_msg(sys.stdin.readline()))
        sys.exit(0)
    if sys.argv[1:] == ["--verify-attempt-worker"]:
        if sys.version_info < (3, 10):
            raise SystemExit("v4/4 attempt verification requires Python 3.10+")
        _verify_attempt_worker_v44(**decode_msg(sys.stdin.readline()))
        sys.exit(0)
    if sys.argv[1:] == ["--verify-shared-prefix"]:
        _verify_shared_prefix(**decode_msg(sys.stdin.readline()))
        sys.exit(0)
    if sys.argv[1:] == ["--verify-anchor"]:
        _trace(**decode_msg(sys.stdin.readline()))
        sys.exit(0)
    # WorkerProcessClient starts an isolated script without CLI arguments.
    if sys.flags.isolated and len(sys.argv) == 1:
        _serve_tree_worker()
        sys.exit(0)
    if sys.argv[1:] == ["--bank-diagnostics"]:
        request = decode_msg(sys.stdin.readline())
        sys.stdout.write(encode_msg(dict(results=list(_bank_diagnostics(request)))))
        sys.exit(0)
    sys.exit(main())
