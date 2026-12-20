"""E9 frozen A1 decisions, terminal scoring and isolated navtrain adaptation."""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import copy
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import time
from types import FunctionType, MappingProxyType

import numpy as np

from ..layer15 import cache_io, rif_eval
from ..layer15.features import WOTE
from . import clopper_pearson_upper, file_sha256, json_bytes
from .navhard_two_stage_agg import aggregate_two_stage, final_score, pair_comfort

ARMS = ("A", "M_00", "ShortlistFixed", "CalibratedReward", "StrongFlat",
        "M_01", "M_10", "D", "EvoAD_Frozen_Matched")
TRACK_B = ("HegelDrive2D_TrackB_A1", "EvoAD_TrackB_A1_Matched", "EvoAD_TrackB_Native_PAR")
DEV = {"train_discovery", "train_bridge"}
STREAM = {"train_stream", "navtrain_stream"}
K = 15
SIMILARITY = .90
METRICS = dict(score="score", NC="no_at_fault_collisions", DAC="drivable_area_compliance",
               EP="ego_progress", TTC="time_to_collision_within_bound", comfort="history_comfort",
               DDC="driving_direction_compliance", TLC="traffic_light_compliance", LK="lane_keeping",
               two_frame_extended_comfort="two_frame_extended_comfort")


def validate_navtrain(rows, allowed, excluded=()):
    """Check every identity before opening tensors, labels or metric caches."""
    if not rows:
        raise ValueError("Empty navtrain cohort")
    forbidden = {key: {r[key] for r in excluded} for key in ("token", "parent_trip", "log_name")}
    allowed_sources = set(allowed) | {"navtrain"}
    if "train_bridge" in allowed:
        allowed_sources.add("train_calibration")
    if "train_lockbox" in allowed:
        allowed_sources.update({"train_verification", "train_locked_dev"})
    seen = set()
    for row in rows:
        token = row.get("token")
        if (row.get("split") not in allowed or row.get("dataset", "navtrain") != "navtrain"
                or any(row.get(key, "navtrain") not in allowed_sources
                       for key in ("source_split", "dataset_split"))
                or not token or token in seen or row.get("is_test")
                or str(token).lower().startswith("test")
                or (excluded and any(not row.get(k) for k in forbidden))
                or any(row.get(k) in values for k, values in forbidden.items())
                or any(s in str(row.get(k, "")).lower()
                       for k in ("token", "log_name", "parent_trip")
                       for s in ("navtest", "navhard", "halos", "test_", "test-"))):
            raise ValueError(f"Disallowed or overlapping navtrain split/token {token}")
        seen.add(token)


def read_roots(path):
    """Keep the manifest order. Never infer a dataset from a file name."""
    payload = json.loads(Path(path).read_bytes())
    rows = payload.get("roots") if isinstance(payload, dict) else payload
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected roots array")
    tokens = set()
    for row in rows:
        if isinstance(payload, dict):
            for key in ("dataset", "split", "source_split", "dataset_split", "is_test"):
                if key in payload and row.get(key, payload[key]) != payload[key]:
                    raise ValueError(f"Conflicting {key} in root manifest")
            if row.get("split") in STREAM:
                validate_navtrain([dict(payload, **row)], STREAM)
            elif payload.get("dataset", row.get("split")) != row.get("split"):
                raise ValueError("Conflicting dataset in root manifest")
        for key in ("token", "parent_trip", "log_name", "split"):
            name = row.get(key)
            if (not isinstance(name, str) or not name or Path(name).name != name
                    or name == ".." or "\\" in name):
                raise ValueError(f"Invalid root {key}")
        if row["token"] in tokens:
            raise ValueError("Duplicate token in roots")
        tokens.add(row["token"])
    return rows


def _vector(bank, keys):
    values = np.array([bank.scene[k] for k in keys], dtype=np.float64)
    return values / max(np.linalg.norm(values), 1e-12)


def _neighbors(vectors, query):
    similarity = vectors @ query
    order = np.argsort(-similarity, kind="stable")[:5]
    return [int(i) for i in order if similarity[i] >= SIMILARITY]


def _preference(bank, pick):
    from ..layer15 import bridge_e8 as e8

    # Some safe anchors cannot be produced by any named expert. Transfer their
    # interleaved rank, never a candidate ID from an unrelated scene.
    for expert, i in e8._choices(bank, {}).items():
        if expert != "A" and i == pick:
            return expert
    return "rank/" + str(bank.shortlist.tolist().index(pick))


def _repair(bank, expert, coefficients):
    from ..layer15 import bridge_e8 as e8

    if expert.startswith("rank/"):
        scores = bank.candidate["final_reward"].copy()
        scores[bank.shortlist[int(expert.split("/")[1])]] = np.inf
    else:
        scores = e8._rank(bank, expert, coefficients)
    return e8._repair(bank, scores)


@dataclass(frozen=True)
class FrozenMemory:
    keys: tuple
    vectors: np.ndarray
    actions: tuple

    def retrieve(self, bank):
        ids = _neighbors(self.vectors, _vector(bank, self.keys))
        if not ids:
            return "SharedShield", 0
        return Counter(self.actions[i] for i in ids).most_common(1)[0][0], len(ids)


def build_failure_memory(roots, banks, labels):
    """Offline LogReplay failures. Both continuation collision flags veto a correction."""
    validate_navtrain(roots, DEV)
    from ..layer15 import bridge_e8 as e8

    tokens = [r["token"] for r in roots]
    if tokens != labels["tokens"].tolist() or len(banks) != len(tokens):
        raise ValueError("Expected only aligned development labels")
    keys = tuple(sorted(banks[0].scene))
    vectors, actions = [], []
    for j, bank in enumerate(banks):
        targets = e8._shortlist_targets(labels, j, bank, "A1")
        scores = targets["replay_scores"]
        base = scores[bank.base]
        if base >= .80:
            continue
        safe = [i for i in bank.shortlist if scores[i] - base >= .05 - 1e-12
                and not targets["b0_collision"][i] and not targets["b1_collision"][i]
                and e8._admissible(bank, i)]
        if safe:
            vectors.append(_vector(bank, keys))
            actions.append(_preference(bank, max(safe, key=scores.__getitem__)))
    matrix = np.asarray(vectors, dtype=float).reshape(-1, len(keys))
    matrix.setflags(write=False)
    return FrozenMemory(keys, matrix, tuple(actions))


@dataclass(frozen=True)
class FrozenPolicy:
    policy_sha256: str
    shortlist_k: int
    feature_keys: tuple
    coefficients: dict
    policies: dict
    memory: FrozenMemory
    provenance: dict
    training_roots: tuple


def _reconstruct(roots, data, labels, seed):
    """Capture the fitted objects at E8's evaluation boundary without patching E8.

    E8 returns summaries and decisions, but discards the model objects. A private
    global namespace for the unchanged fit function lets us observe its arguments
    to _evaluate_frozen. The original evaluator still produces the parity witness.
    """
    from ..layer15 import bridge_e8 as e8

    fitted = {}

    def evaluate(roots, indices, raw, gt, targets, regime, seed, policies, coefficients, shortlist_k):
        fitted.update(policies=policies, coefficients=coefficients)
        return e8._evaluate_frozen(roots, indices, raw, gt, targets, regime, seed,
                                   policies, coefficients, shortlist_k)

    original = e8.fit_and_evaluate
    fit = FunctionType(original.__code__, dict(original.__globals__, _evaluate_frozen=evaluate),
                       original.__name__, original.__defaults__, original.__closure__)
    summary, decisions = fit(roots, data, regime="A1", seed=seed, shortlist_k=K, shortlist_labels=labels)
    return fitted["policies"], fitted["coefficients"], summary, decisions


def load_frozen_policy(policy_json, navtrain_roots, *, features_dir=None, labels_npz=None,
                       expected_sha256=None, features_sha256=None, excluded_tokens=()):
    """Reproduce the actual multi-regime E8 A1 archive using navtrain alone."""
    from ..layer15 import bridge_e8 as e8, shards

    path = Path(policy_json)
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    if expected_sha256 and digest != expected_sha256:
        raise ValueError("Frozen policy SHA-256 mismatch")
    doc = json.loads(raw)
    frozen = doc.get("regimes", {}).get("A1", {})
    if (frozen.get("shortlist_k") != K or frozen.get("multi_regime") is not True
            or not {"ShortlistFixed", "M_01", "D"} <= frozen.get("audit", {}).keys()
            or not {"folds", "guard_D", "frozen_transfer_matrix"} <= frozen.keys()
            or not {"selected_sha256", "shortlist_labels_sha256", "seed"} <= doc.keys()):
        raise ValueError("Incomplete frozen E8 Top-15 A1 artifact")
    manifest = json.loads(Path(navtrain_roots).read_bytes())
    if isinstance(manifest, dict) and "roots" in manifest:
        if (manifest.get("dataset", "navtrain") != "navtrain" or manifest.get("is_test")
                or any(manifest.get(k, "navtrain") != "navtrain"
                       for k in ("source_split", "split", "dataset_split"))):
            raise ValueError("Expected a navtrain E8 manifest")
    roots = cache_io.load_roots(navtrain_roots)
    if set(excluded_tokens).intersection(r["token"] for r in roots):
        raise ValueError("Evaluation and E8 tokens overlap")
    held = cache_io.eval_split_name(roots)
    validate_navtrain(roots, DEV | {held})
    evaluation = [r for r in roots if r["split"] == held]
    if (doc.get("eval_split") != held or any(
            doc.get(k) != v for k, v in shards._metadata(roots, evaluation).items())):
        raise ValueError("E8 frozen root digest mismatch")
    directory = Path(features_dir or path.parent)
    label_path = Path(labels_npz or path.parent / shards.SHORTLIST_LABELS)
    if file_sha256(label_path) != doc["shortlist_labels_sha256"]:
        raise ValueError("E8 label SHA-256 mismatch")
    labels, _ = shards._read_shortlist_labels(label_path, roots, directory, K)
    data, meta = shards._read_features(directory, roots, (*WOTE, "gt", "gt_keys"))
    if features_sha256 and meta["features_sha256"] != features_sha256:
        raise ValueError("E8 features SHA-256 mismatch")
    policies, coefficients, summary, decisions = _reconstruct(roots, data, labels, doc["seed"])
    for key in ("folds", "audit", "guard_D", "expanded_picks", "vertical_transfer_status"):
        if json_bytes(summary[key]) != json_bytes(frozen.get(key)):
            raise ValueError(f"Frozen E8 {key} drift")
    if not doc.get("replay_sha256") and json_bytes(summary["frozen_transfer_matrix"]) != json_bytes(
            frozen["frozen_transfer_matrix"]):
        raise ValueError("Frozen E8 transfer matrix drift")

    selected = path.parent / shards.SELECTED
    if selected.exists():
        if file_sha256(selected) != doc["selected_sha256"]:
            raise ValueError("Frozen E8 selected SHA-256 mismatch")
        with np.load(selected, allow_pickle=False) as archive:
            i = archive["regimes"].tolist().index("A1")
            if (archive["arms"].tolist() != list(e8.ARMS)
                    or archive["tokens"].tolist() != [r["token"] for r in evaluation]
                    or any(not np.array_equal(archive[key][:, i], decisions[key])
                           for key in ("indices", "trajectories"))):
                raise ValueError("Frozen E8 decision drift")
    elif not features_sha256 or doc.get("replay_sha256"):
        raise ValueError("E8 needs the selected decisions or a pinned feature SHA-256 and transfer summary")

    dev = [i for i, row in enumerate(roots) if row["split"] in DEV]
    banks = [e8._bank({k: data[k][i] for k in WOTE}, "A1", K) for i in dev]
    memory = build_failure_memory([roots[i] for i in dev], banks, labels)
    if (not memory.keys or policies["ShortlistFixed"] not in e8._POLICY_EXPERTS[1:]
            or any(policies[a].sensor != "WoTE" for a in ("D", "M_01"))
            or not isinstance(policies["D"].vertical, dict)):
        raise ValueError("Missing frozen expert, vertical cells or deployable tree")
    for arm in ("CalibratedReward", "StrongFlat"):
        beta = coefficients[arm]
        if beta.shape != (e8._design(banks[0], arm == "StrongFlat").shape[1],) or not np.isfinite(beta).all():
            raise ValueError(f"Invalid {arm} weights")
        beta.setflags(write=False)
    provenance = dict(policy_sha256=digest, features_sha256=meta["features_sha256"],
                      labels_sha256=doc["shortlist_labels_sha256"], roots_sha256=doc["roots_sha256"],
                      selected_verified=selected.exists(), feature_keys=list(memory.keys), shortlist_k=K,
                      memory_size=len(memory.actions), memory_k=5, similarity_threshold=SIMILARITY,
                      memory_sha256=sha256(memory.vectors.tobytes() + json_bytes(memory.actions)).hexdigest(),
                      ridge_sha256={a: sha256(v.tobytes()).hexdigest() for a, v in coefficients.items()})
    deployable = {a: policies[a] for a in ("M_01", "D", "ShortlistFixed")}
    return FrozenPolicy(digest, K, memory.keys, MappingProxyType(coefficients),
                        MappingProxyType(deployable), memory, provenance, tuple(roots[i] for i in dev))


def _select(raw, policy, arm):
    from ..layer15 import bridge_e8 as e8

    models, coef = policy.policies, policy.coefficients
    if arm == "A":
        return int(np.argmax(raw["final_rewards"][:256])), {"expert": "A"}
    if arm == "D":
        trace = {}
        _, pick, bits, state, _ = e8._deploy(raw, "A1", models["D"], coef, K, trace)
        return pick, dict(state=state, bits=list(bits), child=trace["D"])
    bank = e8._bank(raw, "A1", K)
    diagnostic = {}
    if arm == "M_01":
        expert, bits = models[arm].choose(bank, bank.scene)
        diagnostic["bits"] = list(bits)
    elif arm == "M_10":
        tree = models["D"]
        bits = e8._bits(tree.predicates, e8._chart("WoTE", bank.scene))
        expert = tree.vertical.get(bits, bank.incumbent)
        diagnostic["bits"] = list(bits)
    elif arm == "EvoAD_Frozen_Matched":
        expert, diagnostic["neighbors"] = policy.memory.retrieve(bank)
    elif arm == "ShortlistFixed":
        expert = models[arm]
    else:
        expert = bank.incumbent if arm == "M_00" else arm
    pick = _repair(bank, expert, coef)
    return bank.base if pick is None else pick, dict(diagnostic, expert=expert, fallback=pick is None)


def infer_root(raw, policy):
    """No metadata or scores cross this boundary. Time independent, complete arm calls."""
    if set(raw) != set(WOTE) or raw["all_trajectory"].shape != (256, 8, 3):
        raise ValueError("Expected only the five WoTE tensors")
    decisions = {}
    for arm in ARMS:
        start = time.perf_counter_ns()
        pick, route = _select(raw, policy, arm)
        poses = raw["all_trajectory"][pick].copy()
        elapsed = time.perf_counter_ns() - start
        # Untimed replay covers the actual deployable selector and guard.
        again, trace = _select(raw, policy, arm)
        decisions[arm] = dict(index=pick, trajectory=poses.tolist(), latency_ms=elapsed/1e6,
                              route=route, deterministic=(pick == again and route == trace
                              and poses.tobytes() == raw["all_trajectory"][again].tobytes()))
    return decisions


@lru_cache(maxsize=2)
def _cache_index(directory):
    from navsim.common.dataloader import MetricCacheLoader
    return MetricCacheLoader(directory)


def _metric_cache(directory, root):
    directory = Path(directory)
    if (directory / "metadata").is_dir():
        return _cache_index(directory).get_from_token(root["token"])
    return cache_io.read_metric_cache(directory, root)


def official_score(cache, poses, frame, maps_root=None, traffic_mode=None):
    """One independent v2 call. PDM's scalar predates the human filter and comfort."""
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer, PDMScorerConfig
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
    from navsim.traffic_agents_policies.log_replay_traffic_agents import LogReplayTrafficAgents
    from nuplan.common.actor_state.state_representation import StateSE2
    from nuplan.common.geometry.convert import relative_to_absolute_poses
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

    if cache.scene_type.name != frame:
        raise ValueError("Mapping and NAVSIM scene type disagree")
    scene = copy(cache)
    scene.observation = copy(cache.observation)
    sampling = TrajectorySampling(num_poses=40, interval_length=.1)
    simulator = PDMSimulator(sampling)
    scorer = PDMScorer(sampling, PDMScorerConfig(human_penalty_filter=True))
    mode = traffic_mode or ("non_reactive" if frame == "ORIGINAL" else "reactive")
    if mode not in ("non_reactive", "reactive"):
        raise ValueError(f"Unsupported traffic_mode: {mode}")
    traffic = (LogReplayTrafficAgents(sampling) if mode == "non_reactive"
               else rif_eval._idm_policy(sampling, maps_root))
    try:
        result, states = pdm_score(scene, Trajectory(poses=poses), sampling, simulator, scorer, traffic)
    except (AssertionError, ArithmeticError, ValueError) as exc:
        return dict(valid=False, reason=f"{type(exc).__name__} {exc}")
    start = scene.ego_state.rear_axle
    end = relative_to_absolute_poses(start, [StateSE2(*poses[-1])])[0]
    row = result.iloc[0]
    fields = [k for k in METRICS.values() if k not in ("score", "two_frame_extended_comfort")]
    return dict({k: float(row[k]) for k in fields}, valid=True, frame_type=frame, log_name=scene.log_name,
                start_time=float(scene.timepoint.time_s), endpoint_x=float(end.x), endpoint_y=float(end.y),
                start_point_x=float(start.x), start_point_y=float(start.y),
                ego_simulated_states=np.asarray(states).tolist(),
                multiplicative_metrics_prod=float(row["multiplicative_metrics_prod"]),
                weighted_metrics=np.asarray(row["weighted_metrics"]).tolist(),
                weighted_metrics_array=np.asarray(row["weighted_metrics_array"]).tolist())


def score_root(job):
    if len(job) == 6:
        root, trajectories, frame, directory, maps_root, traffic_mode = job
    else:
        root, trajectories, frame, directory, maps_root = job
        traffic_mode = None
    try:
        cache = _metric_cache(directory, root)
    except (KeyError, FileNotFoundError) as exc:
        record = dict(token=root["token"], valid=False, reason=f"Missing metric cache {exc}")
        return dict(token=root["token"], records=[record], assignment=dict.fromkeys(trajectories, 0))
    if cache.log_name != root["log_name"]:
        raise ValueError("Metric cache log mismatch")
    # Keep just one state array per distinct path, even on disk.
    index, records, assignment = {}, [], {}
    for name, trajectory in trajectories.items():
        poses = rif_eval._poses(trajectory)
        key = poses.tobytes()
        if key not in index:
            row = (official_score(cache, poses, frame, maps_root) if traffic_mode is None
                   else official_score(cache, poses, frame, maps_root, traffic_mode=traffic_mode))
            index[key] = len(records)
            records.append(dict(row, token=root["token"]))
        assignment[name] = index[key]
    return dict(token=root["token"], records=records, assignment=assignment)


def read_mappings(path, roots):
    raw = json.loads(Path(path).read_bytes())
    if isinstance(raw, dict):
        raw = raw["reactive_all_mapping"]
    groups, frames = {}, {}
    for now, prev, branches in raw:
        if (now, prev) in groups or not branches:
            raise ValueError("Duplicate or empty two-stage mapping")
        groups[now, prev] = [tuple(pair) for pair in branches]
        for frame, pairs in (("ORIGINAL", [(now, prev)]), ("SYNTHETIC", branches)):
            for first, second in pairs:
                for token in (first, second):
                    if frames.setdefault(token, frame) != frame:
                        raise ValueError("Ambiguous scene stage")
    if set(frames) != {r["token"] for r in roots}:
        raise ValueError("Mapping does not match the frozen two-stage roots")
    return groups, frames


def one_stage(records, comfort_fn=None):
    """Restore adjacent-frame pairs *after* merging, including across shard boundaries."""
    logs = defaultdict(list)
    for row in records:
        if row["valid"]:
            logs[row["log_name"]].append(row)
    by_token = {}
    for group in logs.values():
        prev = None
        for row in sorted(group, key=lambda r: r["start_time"]):
            comfort = None
            if prev is not None and row["start_time"] - prev["start_time"] <= .55:
                comfort = pair_comfort(row, prev, comfort_fn=comfort_fn)
            by_token[row["token"]] = dict(row, score=final_score(row, comfort),
                                          two_frame_extended_comfort=comfort)
            prev = row
    return by_token


def factorial(means):
    best = max((a for a in means if a != "D"), key=means.__getitem__)
    return dict(I_VH=means["D"] - means["M_01"] - means["M_10"] + means["M_00"],
                strongest_comparator=best, incremental_gain=means["D"] - means[best])


def paired_inference(values, parents, repetitions=2000, seed=20261220):
    """Resample trips jointly across all arms. Re-select the strongest arm in each draw."""
    from ..layer15 import bridge_e8 as e8

    if repetitions < 1 or not len(parents):
        raise ValueError("Need positive bootstrap size and paired observations")
    x = np.column_stack([values[a] for a in ARMS])
    if len(x) != len(parents) or not np.isfinite(x).all():
        raise ValueError("Unpaired or invalid scores")
    _, cluster = np.unique(parents, return_inverse=True)
    counts = np.bincount(cluster)
    n = len(counts)
    sums = np.zeros((n, len(ARMS)))
    np.add.at(sums, cluster, x)
    means = dict(zip(ARMS, x.mean(axis=0).tolist()))
    rng = np.random.default_rng(seed)
    # A replicate can include unequal-sized trips. Normalize by sampled root count.
    draws = np.empty((repetitions, len(ARMS)))
    for i in range(repetitions):
        ids = rng.integers(n, size=n)
        draws[i] = sums[ids].sum(axis=0)/counts[ids].sum()

    def interval(samples):
        return np.percentile(samples, [2.5, 97.5]).tolist() if n > 1 else None

    d = dict(zip(ARMS, draws.T))
    ci = {"I_VH": interval(d["D"] - d["M_01"] - d["M_10"] + d["M_00"]),
          "incremental_gain": interval(d["D"] - np.maximum.reduce([d[a] for a in ARMS if a != "D"]))}
    paired = {}
    for j, a in enumerate(ARMS):
        if a == "A":
            continue
        gains = x[:, j] - x[:, 0]
        stats = e8._clustered(gains, parents, np.ones(len(x)))
        se = stats["se"] if n > 1 else None
        paired[a] = dict(mean=stats["mean"], cluster_se=se,
                         cluster_ci95=[stats["mean"] + z*se for z in (-1.96, 1.96)] if n > 1 else None,
                         bootstrap_ci95=interval(d[a]-d["A"]))
        if a != "D":
            ci["D_minus_" + a] = interval(d["D"] - d[a])
    return dict(J=means, **factorial(means), n_clusters=n, paired_vs_A=paired, bootstrap_ci95=ci,
                bootstrap_repetitions=repetitions, seed=seed)


def _latencies(decisions):
    result = {}
    for arm in ARMS:
        times = np.asarray([row[arm]["latency_ms"] for row in decisions])
        result[arm] = dict(zip(("P50", "P95", "P99", "Max"), np.percentile(times, [50, 95, 99, 100]).tolist()),
                           fraction_over_5ms=float(np.mean(times > 5.)))
    return result


def _retention(units, scores, decisions, latencies, severe, hard_default):
    # Cohorts must be declared independently of any policy's outcomes.
    nominal = [i for i, r in enumerate(units) if r.get("nominal", r.get("stratum") == "nominal")]
    hard = [i for i, r in enumerate(units) if r.get("hard", hard_default or r.get("stratum") == "hard")]
    gain = np.subtract(scores["D"], scores["A"])
    n = len(nominal)
    k = int(np.count_nonzero(gain[nominal] < 0.))
    violations = sum(not d["D"]["deterministic"] for d in decisions)
    return dict(
        L1=dict(n=len(hard), mean_gain=float(gain[hard].mean()) if hard else None,
                passed=bool(gain[hard].mean() > 0.) if hard else None),
        L2=dict(k=k, n=n, observed_harm_rate=k/n if n else None,
                deterministic_zero_harm=(k == 0 if n else None),
                exact_equal_count=int(np.count_nonzero(gain[nominal] == 0.)),
                population_ucb95=clopper_pearson_upper(k, n), passed=(k == 0 if n else None)),
        L3=dict(new_at_fault_collisions=severe, passed=severe == 0),
        L4=dict(budget_ms=5., max_ms=latencies["D"]["Max"], passed=latencies["D"]["Max"] < 5.),
        L5=dict(mismatches=violations, passed=violations == 0,
                by_arm={a: sum(not d[a]["deterministic"] for d in decisions) for a in ARMS}))


def summarize(roots, decisions, results, mappings=None, repetitions=2000, seed=20261220):
    """Use a common complete-case population across every arm and paired contrast."""
    if (len(decisions) != len(roots) or [r["token"] for r in roots] != [r["token"] for r in results]):
        raise ValueError("Unaligned terminal records")
    records = {a: {r["token"]: r["records"][r["assignment"][a]] for r in results} for a in ARMS}
    errors = {a: {t: row.get("reason", "invalid") for t, row in table.items() if not row["valid"]}
              for a, table in records.items()}
    invalid = {t for failures in errors.values() for t in failures}
    for arm in records.values():
        for token in invalid:
            arm[token] = dict(arm[token], valid=False)
    metrics, scores, diagnostics = {}, {}, {}
    if mappings is None:
        units = [r for r in roots if r["token"] not in invalid]
        if not units:
            raise ValueError("No valid one-stage roots")
        for arm, table in records.items():
            by_token = one_stage(table.values())
            scores[arm] = [by_token[r["token"]]["score"] for r in units]
            metrics[arm] = {}
            for key, col in METRICS.items():
                vals = [row[col] for row in by_token.values() if row[col] is not None]
                metrics[arm][key] = float(np.mean(vals)) if vals else None
        valid_tokens = {r["token"] for r in units}
    else:
        root_by_token = {r["token"]: r for r in roots}
        groups = None
        for arm, table in records.items():
            report = aggregate_two_stage(mappings, table, records["A"])
            identities = [(g["now_token"], g["prev_token"]) for g in report["groups"]]
            if not identities or groups is not None and groups != identities:
                raise ValueError("No common valid two-stage mapping population")
            groups = identities
            diagnostics[arm] = report
            scores[arm] = [g["J_official"] for g in report["groups"]]
            metrics[arm] = {key: report["metrics"][col] for key, col in METRICS.items()}
        units = [root_by_token[now] for now, _ in groups]
        valid_tokens = {t for pair in groups for branch in [pair, *mappings[pair]] for t in branch}
    severe = sum(int(records["A"][t]["no_at_fault_collisions"] == 1.
                     and records["D"][t]["no_at_fault_collisions"] < 1.) for t in valid_tokens)
    latency = _latencies(decisions)
    return dict(track="A", authority="A1", aliases={"M_00": "SharedShield", "D": "M_11"},
                n_roots=len(roots), n_units=len(units), invalid_tokens=sorted(invalid), errors=errors,
                metrics=metrics, latency_ms=latency, two_stage=diagnostics,
                retention=_retention(units, scores, decisions, latency, severe, mappings is not None),
                **paired_inference(scores, [r["parent_trip"] for r in units], repetitions, seed))


def _cell(bank, policy):
    from ..layer15 import bridge_e8 as e8

    bits = e8._bits(policy.policies["D"].predicates, e8._chart("WoTE", bank.scene))
    return bank.command, int(bank.scene["speed"] // 8), bits


def _adjust(bank, correction):
    """Apply a bounded local terminal correction along the original path's tangent/normal."""
    from ..layer15 import bridge_e8 as e8

    base = bank.poses[bank.base].astype(float)
    u = np.arange(1, 9) / 8.
    c, s = np.cos(base[:, 2]), np.sin(base[:, 2])
    dx, dy = np.clip(correction, [-2., -.6], [2., .6])
    delta = np.column_stack((dx*c - dy*s, dx*s + dy*c)) * (u*u*(3.-2.*u))[:, None]
    limits = e8.SHIELD.limits
    for scale in (1., .5, .25):
        xy = base[:, :2] + scale*delta
        step = np.diff(xy, axis=0, prepend=np.zeros((1, 2)))
        v = np.linalg.norm(step, axis=1) / .5
        a = np.diff(v, prepend=bank.scene["speed"]) / .5
        yaw = np.where(v > .01, np.arctan2(step[:, 1], step[:, 0]), base[:, 2])
        turn = np.diff(np.unwrap(np.r_[0., yaw]))
        if (np.all(v <= limits.max_speed) and np.all(a >= -limits.max_braking)
                and np.all(a <= limits.max_acceleration)
                and np.all(abs(turn)*v/.5 <= limits.max_lateral_acceleration)
                and np.all(abs(turn) < np.pi/2)):
            return np.column_stack((xy, yaw))
    return None


def _adaptive_action(arm, bank, raw, policy, memory):
    if arm == TRACK_B[0]:
        # Local rule replacement only in cells containing observed counterexamples.
        cell = _cell(bank, policy)
        gains = Counter()
        for event in memory:
            if event["cell"] == cell:
                gains[event["expert"]] += event["gain"]
        if gains:
            pick = _repair(bank, gains.most_common(1)[0][0], policy.coefficients)
            if pick is not None:
                return bank.poses[pick], "cell"
        return bank.poses[_select(raw, policy, "D")[0]], "D"

    ids = _neighbors(np.stack([e["vector"] for e in memory]), _vector(bank, policy.feature_keys)) if memory else []
    if ids and arm == TRACK_B[2]:
        adjusted = _adjust(bank, memory[ids[0]]["correction"])
        if adjusted is not None:
            return adjusted, "PAR"
    # Failure-aware candidate evaluation uses only predicted heads and prior gains.
    choices = {}
    for j in ids:
        event = memory[j]
        pick = _repair(bank, event["expert"], {})
        if pick is not None:
            choices[pick] = max(choices.get(pick, 0.), event["gain"])
    if choices:
        pick = max(choices, key=lambda i: bank.candidate["pdm_hat"][i] + choices[i])
        return bank.poses[pick], "retrieved"
    pick = _repair(bank, "SharedShield", {})
    return bank.poses[bank.base if pick is None else pick], "SharedShield"


def _feedback(result, name):
    row = result["records"][result["assignment"][name]]
    if not row["valid"]:
        raise ValueError("Invalid Track B feedback")
    return final_score(row, None), row["no_at_fault_collisions"]


def run_track_b(roots, policy, cache_dir, metric_cache_dir, *, rounds=3, capacity=256,
                workers=1, shard_idx=0, num_shards=1):
    """Predict a whole batch before querying its common slate and released decisions."""
    validate_navtrain(roots, STREAM, policy.training_roots)
    from ..layer15 import bridge_e8 as e8, shards

    stream = shards._partition(roots, shard_idx, num_shards)
    if not 1 <= rounds <= len(stream) or capacity < 1 or workers < 1:
        raise ValueError("Invalid stream size, rounds or memory capacity")
    memory = {arm: [] for arm in TRACK_B}
    report = {arm: dict(authority="A2_PAR_NATIVE" if arm == TRACK_B[2] else "A1",
                        rounds=[], feedback_calls=0) for arm in TRACK_B}
    for number, indices in enumerate(np.array_split(np.arange(len(stream)), rounds), 1):
        rows = [stream[i] for i in indices]
        inputs = dict(cache_io.load_wote(cache_dir, roots, [r["token"] for r in rows]))
        scheduled, banks, routes = [], [], []
        for root in rows:
            raw = inputs[root["token"]]
            bank = e8._bank(raw, "A1", K)
            actions = {str(i): bank.poses[i] for i in bank.shortlist}
            trace = {}
            for arm in TRACK_B:
                actions[arm], trace[arm] = _adaptive_action(arm, bank, raw, policy, memory[arm])
            scheduled.append((root, actions, "ORIGINAL", metric_cache_dir, None))
            banks.append(bank)
            routes.append(trace)
        # The common K calls and one outcome per arm are charged equally even on cache hits.
        outcomes = shards._jobs(score_root, scheduled, workers)
        for arm in TRACK_B:
            pending, scores = [], []
            for bank, outcome in zip(banks, outcomes):
                score, collision_free = _feedback(outcome, arm)
                scores.append(score)
                slate = {i: _feedback(outcome, str(i)) for i in bank.shortlist}
                safe = [i for i in bank.shortlist if slate[i][1] == 1. and e8._admissible(bank, i)]
                if not safe:
                    continue
                best = max(safe, key=lambda i: slate[i][0])
                gain = slate[best][0] - score
                if gain >= .05 - 1e-12 or (collision_free < 1. and gain > 0.):
                    pending.append(dict(cell=_cell(bank, policy), vector=_vector(bank, policy.feature_keys),
                                        expert=_preference(bank, best), gain=gain,
                                        correction=bank.poses[best, -1, :2] - bank.poses[bank.base, -1, :2]))
            before = len(memory[arm])
            memory[arm] = (memory[arm] + pending)[-capacity:]
            calls = len(rows)*(K+1)
            report[arm]["feedback_calls"] += calls
            report[arm]["rounds"].append(dict(round=number, n=len(rows), J=float(np.mean(scores)),
                feedback_calls=calls, memory_before=before, memory_after=len(memory[arm]),
                counterexamples=len(pending), routes=dict(Counter(t[arm] for t in routes))))
    return dict(track="B", dataset="navtrain", reflection_rounds=rounds, memory_capacity=capacity,
                stream_tokens=[r["token"] for r in stream], arms=report,
                feedback="LogReplay Top-15 and one executed path per arm per root, no paired comfort",
                ranked_with_track_a=False)

