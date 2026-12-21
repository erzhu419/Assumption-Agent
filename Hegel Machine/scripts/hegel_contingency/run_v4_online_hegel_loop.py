"""Run at most three Discover rounds on a sealed, exogenous E/N/R/E_R panel.

Use --roots as in run_carla_dev12_matrix.py (indices within Discover). Supply
one immutable B0/B5 matrix shard, optionally covering a superset of these
indices. The follower cohort is inherited from that shard. Each new tree gets
a Discover probe for fitting and a separate guarded rollout for scoring.

--dry-run-replay [DIR] reads saved matrix JSONL files instead of calling CARLA.
DIR defaults to the B0/B5 shard's directory. Expected stems are T_0_probe,
incumbent_K, continuations_K, candidate_K_probe and candidate_K (K starts at
zero, omit unused stages). Use a fresh --out-dir. Replay still checks manifest,
receipts, fitted support, branch prefixes and outcomes. No Codex calls in replay.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, is_dataclass, replace
from enum import Enum
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))
import run_carla_dev12_matrix as matrix
from hegel_contingency import continuation_bank as bank, dev_manifest_v2, tree_guard
from hegel_contingency import tree_promotion, tree_proposer, tree_revision, tree_runtime
from hegel_contingency.firewall import assert_no_forbidden_eval_path, assert_official_xml_path
from hegel_contingency.guard import SupportSample
from hegel_contingency.receipts import canonical_digest
from hegel_contingency.tree_compile import compile_tree
from hegel_contingency.tree_schema import parse, tree_digest

REGIMES = bank.DISCOVER_REGIMES
DIMENSIONS = ("overlap_bp", "edge_proximity_bp")
ARM = "HEGEL_TREE"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("init-tree-json", "manifest-v2", "b0-b5-shard", "out-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--official-xmls", type=Path, nargs="+", required=True)
    parser.add_argument("--arm-name", required=True)
    parser.add_argument("--library-version", choices=("v1", "v2"), default="v2")
    parser.add_argument("--rounds", type=int, choices=range(1, 4), default=3)
    parser.add_argument("--proposer-backend", choices=("deterministic", "codex_cli"),
                        default="deterministic")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=20000)
    parser.add_argument("--tm-port", type=int, default=8000)
    parser.add_argument("--carla-python", default="python3.8")
    parser.add_argument("--worker-python", default=sys.executable)
    parser.add_argument("--roots")
    parser.add_argument("--dry-run-replay", nargs="?", const=True, type=Path)
    args = parser.parse_args(argv)
    if args.dry_run_replay is True:
        args.dry_run_replay = args.b0_b5_shard.parent
    if args.dry_run_replay and args.proposer_backend != "deterministic":
        parser.error("replay requires the deterministic proposer")
    return args


def _digest(path):
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json(value):
    """Record veto scores and infinite regret without emitting invalid JSON."""
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value):
        return _json(asdict(value))
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    if isinstance(value, (list, tuple)):
        return [_json(v) for v in value]
    if isinstance(value, dict):
        return {k: _json(v) for k, v in value.items()}
    if isinstance(value, float) and not isfinite(value):
        return {float("inf"): "inf", -float("inf"): "-inf"}[value]
    return value


def _write(path, data):
    assert_no_forbidden_eval_path(path)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(_json(data), stream, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return path


def _sample_rows(row):
    root = row["root"]["family_uid"]
    for tick in row["run"]["decisions"]:
        r = tick["receipt"]
        if r["history_ready"] and r["route_status"] in ("PASS", "REQUEST"):
            snapshot = r["snapshot"]
            if all(k in snapshot for k in DIMENSIONS):
                yield SupportSample(root, ("tree",), r["node_path"],
                                    tuple(snapshot[k] for k in DIMENSIONS))


def _fit_support(tree, samples, towns, library_version):
    compiled = compile_tree(tree, library_version=library_version)
    fits = tree_guard.fit_leaf_guards(
        samples, compiled=compiled, training_roots=towns, root_to_town=towns) if samples else {}
    leaves = {}
    for path in compiled.leaf_paths:
        fit = fits.get(path)
        families = fit.n_families if fit else 0
        town_count = fit.n_towns if fit else 0
        entry = leaves[path] = dict(
            status=fit.status.value if fit else "SHADOW_SPARSE",
            eligible=bool(fit and fit.eligible), n_families=families, n_towns=town_count,
            n_independent_roots=families, n_distinct_towns=town_count)
        if fit and fit.eligible:
            region = fit.region
            entry.update(dimensions=DIMENSIONS, category=region.category,
                         center=list(region.center), covariance=region.covariance,
                         shrinkage=region.shrinkage)
    return dict(tree_sha256=compiled.tree_sha256,
                compiled_bytecode_digest=compiled.compiled_bytecode_digest, leaves=leaves)


def _support_ok(tree, support, version):
    # A PASS-only leaf never needs authority to actuate.
    return all(support["leaves"][row[1]]["status"] == "ACTIVE_ELIGIBLE"
               for row in compile_tree(tree, library_version=version).bytecode
               if row[0] == "L" and any(row[2][:3]))


def _choose_anchor(decisions):
    """First actionable, history-ready leaf entry, before any maneuver owns control."""
    for i, tick in enumerate(decisions):
        r = tick["receipt"]
        if (r["history_ready"] and r["route_status"] in ("PASS", "REQUEST")
                and r.get("leaf_support_state") == "ACTIVE"
                and all(k in r["snapshot"] for k in DIMENSIONS)
                and r["j_base"] is not None and not r["emergency_active"]
                and (i == 0 or decisions[i - 1]["receipt"]["phase"] == "BASE")):
            return i
    return None


def _burden(base, motion):
    """Normalize lost distance by cruise distance and control effort by elapsed time."""
    b = matrix._benign_burden(base["motion"], motion)
    effort = (b["prehistory_extra_brake_s"] or 0.) + (b["prehistory_steer_delta_s"] or 0.)
    return (b["speed_deficit_m"] / matrix.fixtures.F08_EGO_SPEED + effort) / b["horizon_seconds"]


def _name(key):
    return "/".join(key)


def _dev_gate(parent, candidate, b0, *, b5, noncontact_failures, support_ok, panel_complete):
    entry = tree_promotion.evaluate_dev_promotion(
        parent, candidate, b0, b5_rescue_ids=b5, support_ok=support_ok, panel_complete=panel_complete)
    # Keep actual outcomes for residuals and parent regressions. Only B0
    # contact rescues contribute to the frozen-reference wins and D_E.
    if entry.vs_b0.wins & noncontact_failures:
        credited = {e.episode_id: replace(e, safe=False) if e.episode_id in noncontact_failures else e
                    for e in candidate}
        entry = replace(entry, vs_b0=tree_promotion._compare({e.episode_id: e for e in b0}, credited))
    return entry


class DiscoverPanel:
    """The manifest fixes the denominator before any candidate is run."""

    def __init__(self, args):
        self.args = args
        self.version = args.library_version
        self.out = args.out_dir
        manifest = dev_manifest_v2.load_manifest_v2(args.manifest_v2, official_xmls=args.official_xmls)
        self.manifest_digest = manifest["sha256"]
        available = matrix._partition_roots(manifest, "discover")
        indices = matrix.parse_roots(args.roots or ":", len(available))
        self.roots = {str(r["root_id"]): r for r in available}
        self.keys = {(str(available[i]["root_id"]), r, "exogenous") for i in indices for r in REGIMES}
        self.towns = {available[i]["family_uid"]: available[i]["town"] for i in indices}
        self.stack = None
        self.cost = 0
        self.reference_digest = _digest(args.b0_b5_shard)
        self.reference = self._load(args.b0_b5_shard, {"B0", "B5"})
        self.b0 = []
        self.b5 = set()
        self.noncontact_failures = set()
        for key, pair in sorted(self.reference.items()):
            base = pair["B0"]
            # _load verified execution and tracking even for timeouts and lane exits.
            self.b0.append(tree_promotion.DevEpisodeOutcome(
                _name(key), base["family_uid"], key[1], base["safe"], verified=True))
            if not base["safe"] and not base["rescue_eligible"]:
                self.noncontact_failures.add(_name(key))
            if not pair["B5"]["coupling"].coupled_through_divergence:
                raise ValueError("uncoupled frozen B5 reference")
            if matrix._paired_outcome(key, pair, "B5").b5_rescued:
                self.b5.add(_name(key))

    def _load(self, path, arms, *, tree=None, support=None, samples=None, anchors=None):
        compiled = compile_tree(tree, library_version=self.version) if tree else None
        support_sha = support_digest = None
        if support:
            raw = support.read_bytes()
            support_sha = sha256(raw).hexdigest()
            support_digest = canonical_digest(matrix.decode_msg(raw))

        def observe(row):
            run, root = row["run"], row["root"]
            rid = str(row["root_id"])
            key = rid, row["regime"], row["timing"]
            if (root.get("partition") != "discover" or row.get("partition", "discover") != "discover"
                    or "regimes" in row or row["regime"] not in REGIMES or row["timing"] != "exogenous"
                    or row["arm"] not in arms or row["status"] != "PASS"
                    or root != self.roots.get(rid) or row["mechanism"] != root["mechanism"]
                    or run["source_manifest_digest"] != self.manifest_digest
                    or run["seed"] != matrix.fixtures.SEED + int(rid)
                    or run["prehistory_s"] != root["prehistory_s"]):
                raise ValueError("episode outside sealed Discover panel or failed attempt")
            if (run["follower_cohort"] not in matrix.FOLLOWER_COHORTS or any(
                    run["versions"].get(k, "").split("-")[0] != "0.9.15" for k in ("client", "server"))):
                raise ValueError("unknown follower cohort or incompatible CARLA version")
            metrics = row["metrics"]
            if (not metrics["script_executed"] or not metrics["follower_tracking_ok"]
                    or not matrix._follower_tracking_ok(row["regime"], run["timeline"], metrics)
                    or row["safe"] != matrix._is_safe(metrics, run["collisions"])):
                raise ValueError("unverified Discover outcome")
            stack = (run["follower_cohort"], run["versions"], row["seal"]["sources"],
                     row["seal"]["code_commit"])
            if self.stack is None:
                self.stack = stack
            elif self.stack != stack:
                raise ValueError("stack differs from frozen B0/B5 shard")
            config = run["config"]
            if not compiled:
                if config.get("action_consistent"):
                    raise ValueError("action-consistent comparator in frozen shard")
                return
            if (key not in self.keys or run["tree_sha256"] != compiled.tree_sha256
                    or run["compiled_bytecode_digest"] != compiled.compiled_bytecode_digest
                    or run["leaf_support_digest"] != support_digest
                    or config["library_version"] != self.version
                    or config.get("discover_prior_probe", False) != (samples is not None)
                    or row["seal"]["settings"].get("leaf_support_sha256") != support_sha):
                raise ValueError("unexpected Discover tree, support, library or episode")
            decisions = run["decisions"]
            for i, tick in enumerate(decisions):
                if tick["observation"]["decision_ns"] != i * 50_000_000:
                    raise ValueError("expected unbroken 20 Hz Discover decisions")
                receipt = tick["receipt"]
                route = tree_runtime.route(compiled, receipt["snapshot"], receipt["occluder_sign"])
                if (receipt["node_path"], receipt["raw_route_status"], receipt["raw_mask"]) != (
                        route.path, route.status, route.mask):
                    raise ValueError("route disagrees with causal snapshot")
            if samples is not None:
                samples.extend(_sample_rows(row))
            if anchors is not None:
                index = _choose_anchor(decisions)
                if index is not None:
                    anchors[key] = decisions[:index + 1]

        panels, seals, _, failures = matrix._load_panels([path], on_row=observe)
        if failures or any(set(panels.get(k, {})) != arms for k in self.keys):
            raise ValueError("incomplete Discover matrix")
        if support is not None:
            self.policy_digest = seals[ARM].digest()
        return {key: panels[key] for key in sorted(self.keys)}

    def run(self, stem, tree_path, *, support=None, requests=None):
        args = self.args
        path = (args.dry_run_replay or self.out) / (stem + ".jsonl")
        assert_no_forbidden_eval_path(path)
        cmd = [args.carla_python, "-B", str(Path(matrix.__file__)), "--worker-python", args.worker_python,
               "--host", args.host, "--port", str(args.port), "--tm-port", str(args.tm_port),
               "--manifest-v2", str(args.manifest_v2), "--partition", "discover",
               "--official-xmls", *map(str, args.official_xmls), "--roots", args.roots or ":",
               "--follower-cohort", self.stack[0], "--regimes", ",".join(REGIMES),
               "--timing-twins", "exogenous", "--library-version", self.version,
               "--arms", ARM, "--tree-json", str(tree_path)]
        cmd += ["--leaf-support-json", str(support)] if support else ["--discover-prior-probe"]
        if requests:
            request = _write(self.out / (stem + "_request.json"), {"requests": requests})
            cmd += ["--continuation-request-json", str(request), "--continuation-out-jsonl", str(path)]
            self.cost += sum(len(r["policies"]) for r in requests)
        else:
            cmd += ["--out-jsonl", str(path), "--t0-reference-jsonl", str(args.b0_b5_shard)]
            self.cost += len(self.keys)
        if not args.dry_run_replay:
            subprocess.run(cmd, check=True)
        return path

    def probe(self, stem, tree, tree_path):
        samples = []
        shard = self.run(stem + "_probe", tree_path)
        trials = self._load(shard, {ARM}, tree=tree, samples=samples)
        for key, panel in trials.items():
            coupling = matrix._couple(self.reference[key]["B0"], panel[ARM])
            if not coupling.coupled_through_divergence:
                raise ValueError(f"uncoupled Discover probe: {key}")
        return _fit_support(tree, samples, self.towns, self.version)

    def evaluate(self, stem, tree, tree_path, support, *, collect_anchors=False):
        anchors = {} if collect_anchors else None
        shard = self.run(stem, tree_path, support=support)
        trials = self._load(shard, {ARM}, tree=tree, support=support, anchors=anchors)
        outcomes, requests, skipped = [], [], []
        for key, panel in trials.items():
            base, trial = self.reference[key]["B0"], panel[ARM]
            coupling = matrix._couple(base, trial)
            burden = _burden(base, trial["motion"]) if key[1] in ("N", "R") else 0.
            outcome = tree_promotion.DevEpisodeOutcome(
                _name(key), base["family_uid"], key[1], trial["safe"],
                protected_harm=bool(trial["contacts"] - base["contacts"]),
                verified=coupling.coupled_through_divergence, burden=burden,
                target_residual=float(not trial["safe"]) + burden)
            outcomes.append(outcome)
            if not collect_anchors or (outcome.safe and burden <= .05):
                continue
            if not outcome.verified or key not in anchors:
                skipped.append(outcome.episode_id)
                continue
            prefix = anchors[key]
            requests.append(dict(
                partition="discover", root_id=int(key[0]), regime=key[1], timing=key[2],
                world_id=outcome.episode_id, anchor_tick=len(prefix) - 1,
                anchor_trace_decisions=prefix, tree_sha256=tree_digest(tree),
                policies=bank.continuation_policies(self.version), library_version=self.version))
        return outcomes, requests, skipped

    def gate(self, parent, candidate, support_ok):
        return _dev_gate(
            parent, candidate, self.b0, b5=self.b5, noncontact_failures=self.noncontact_failures,
            support_ok=support_ok,
            panel_complete=len(parent) == len(candidate) == len(self.keys))

    def diagnose(self, k, tree_path, support, parent, requests):
        if not requests:
            return [], []
        path = self.run(f"continuations_{k}", tree_path, support=support, requests=requests)
        current = {e.episode_id: e for e in parent}
        anchors = {req["world_id"]: req for req in requests}
        policies = bank.continuation_policies(self.version)
        compiled = compile_tree(parse(tree_path.read_bytes()), library_version=self.version,
                                allow_priority=False)
        compiled_bank = {p: compile_tree(dict(schema="hegel-tree/1", root=dict(
            leaf=bank.continuation_action(p, self.version))), library_version=self.version) for p in policies}
        records, features, seen = defaultdict(dict), {}, set()
        for row in matrix.iter_jsonl(path):
            world_id, policy = row["world_id"], row["policy"]
            anchor = anchors.get(world_id)
            if (anchor is None or row["partition"] != "discover" or "regimes" in row
                    or row["regime"] not in REGIMES
                    or row["tree_sha256"] != compiled.tree_sha256
                    or row["source_manifest_digest"] != self.manifest_digest
                    or row["scenario_id"] != anchor["root_id"]
                    or (row["follower_cohort"], row["versions"]) != self.stack[:2]
                    or row["timeline"].get("follower_cohort", "irreversible_legacy") != self.stack[0]
                    or row["root_id"] != current[world_id].root_id or policy not in policies
                    or (world_id, policy) in seen or any(row[key] != anchor[key] for key in (
                        "regime", "timing", "tree_sha256", "anchor_tick", "library_version"))):
                raise ValueError("continuation outside requested Discover panel")
            seen.add((world_id, policy))
            index = row["anchor_tick"]
            prefix, branch = anchor["anchor_trace_decisions"], row["branch_trace"]
            matrix._trace(branch, ARM, None, anchor["tree_sha256"])
            receipt = prefix[index]["receipt"]
            digest = bank.verify_common_prefix(prefix, branch, index)
            if (row["prefix_digest"] != digest or len(branch) <= index
                    or branch[index]["receipt"]["observation_digest"] != receipt["observation_digest"]
                    or any(prefix[i]["receipt"]["trace_digest"] != branch[i]["receipt"]["trace_digest"]
                           for i in range(index))
                    or any(tick["observation"]["decision_ns"] != i * 50_000_000
                           or tick["receipt"]["support_digest"] != receipt["support_digest"]
                           or any(tick["receipt"][k] != receipt[k] for k in matrix._TREE_AUTHORITY_FIELDS)
                           or tick["receipt"]["discover_prior_probe"] is not False
                           or tick["receipt"]["continuation_policy"] != (policy if i >= index else None)
                           for i, tick in enumerate(branch))):
                raise ValueError("unverified branch prefix, observation or applied policy")
            for tick in branch[index:]:
                measured = tick["receipt"]
                snapshot, sign = measured["snapshot"], measured["occluder_sign"]
                leaf = tree_runtime.route(compiled, snapshot, sign)
                action = (leaf if leaf.status == "UNKNOWN" else
                          tree_runtime.route(compiled_bank[policy], snapshot, sign))
                effective = (measured["route_status"], measured["mask"])
                expected = (action.status, action.mask)
                if (measured["node_path"] != leaf.path
                        or (measured["raw_route_status"], measured["raw_mask"]) != expected
                        or (effective != expected and not matrix._unsupported_request(measured))):
                    raise ValueError("branch mask disagrees with requested bank action")
            if row["metrics"]["follower_tracking_ok"] and not matrix._follower_tracking_ok(
                    row["regime"], row["timeline"], row["metrics"]):
                raise ValueError("invalid follower tracking in branch evidence")
            outcome = matrix._continuation_outcome(
                row["safe"], row["metrics"], row["collisions"], anchor_receipt=branch[index]["receipt"])
            record = bank.ContinuationRecord(world_id, row["root_id"], index, digest, policy, **outcome)
            if any(row[key] != value for key, value in asdict(record).items()):
                raise ValueError("reported branch result disagrees with measured outcome")
            # Use exactly the same benign burden on both sides of the Class A comparison.
            if record.status == bank.FEASIBLE and row["regime"] in ("N", "R"):
                rid = str(anchor["root_id"])
                base = self.reference[rid, row["regime"], row["timing"]]["B0"]
                motion = matrix.telemetry.reference_motion(
                    dict(decisions=branch, prehistory_s=self.roots[rid]["prehistory_s"]))
                record = replace(record, loss=record.loss + _burden(base, motion))
            records[world_id][policy] = record
            incumbent = current[world_id]
            features[world_id] = dict(group_key=(anchor["tree_sha256"], receipt["node_path"]),
                                      snapshot=receipt["snapshot"], partition="discover",
                                      regime=row["regime"], library_version=self.version,
                                      current_loss=incumbent.residual)
        if len(seen) != len(requests) * len(policies):
            raise ValueError("missing continuation branches")
        groups = defaultdict(list)
        evidence = []
        for world_id, outcomes in sorted(records.items()):
            first = outcomes[policies[0]]
            entry = dict(world_id=world_id, root_id=first.root_id, anchor_tick=first.anchor_tick,
                         prefix_digest=first.prefix_digest, **features[world_id],
                         records=[asdict(outcomes[p]) for p in policies])
            groups[entry["group_key"][1]].append(entry)
            evidence.append(entry)
        ancestors = _ancestor_features_by_leaf(compiled)
        diagnoses = [_diagnose_group(path, rows, self.version, ancestors)
                     for path, rows in sorted(groups.items())]
        return diagnoses, evidence


def _ancestor_features_by_leaf(compiled):
    return {path: {row[2] for row in compiled.bytecode if row[0] == "P" and path.startswith(row[1])}
            for path in compiled.leaf_paths}


def _diagnose_group(path, evidence, version, ancestor_features_by_leaf=None):
    """Rebuild the same typed, prefix-bound worlds at diagnosis and proposal time."""
    worlds = []
    for row in evidence:
        if (row["partition"] != "discover" or "regimes" in row or row["regime"] not in REGIMES
                or row["library_version"] != version):
            raise ValueError("unbound residual witness")
        records = {r["policy"]: bank.ContinuationRecord(**r) for r in row["records"]}
        if not records or len(records) != len(row["records"]):
            raise ValueError("expected distinct continuation records")
        first = next(iter(records.values()))
        world = bank.ContinuationWorld(
            row["world_id"], row.get("root_id", first.root_id), row.get("anchor_tick", first.anchor_tick),
            row.get("prefix_digest", first.prefix_digest), row["group_key"], {}, records,
            partition=row["partition"], regime=row["regime"], library_version=version,
            current_loss=row["current_loss"])
        snapshot = row.get("snapshot")
        worlds.append(world.to_revision_world(
            features=snapshot, twin_id=canonical_digest([world.prefix_digest, snapshot])))
    return tree_revision.diagnose_leaf_residuals(
        path, worlds, library_version=version, ancestor_features_by_leaf=ancestor_features_by_leaf)


def _measured_patch(parent, witness, worlds, version):
    """Choose a measured replacement, or minimize worst regret on each side of a split."""
    patch = dict(schema="tree-patch/1", parent=parent, target=witness.leaf_path,
                 evidence=witness.evidence_digest)
    if version == "v2":
        patch["library_version"] = version
    if witness.replacement_policy:
        return dict(patch, op="REPLACE", action=bank.continuation_action(witness.replacement_policy, version))
    test = tree_proposer._witness(witness)["test"]

    def best(side):
        rows = [w["records"] for w in worlds if (w["snapshot"][test["feature"]] >= test["ge"]) == side]
        losses = [{r["policy"]: r["loss"] for r in records if r["status"] == bank.FEASIBLE}
                  for records in rows]
        shared = set.intersection(*({r["policy"] for r in records if r["acceptable"]} for records in rows))
        if not shared:
            return None
        policy = min(shared, key=lambda p: (max(row[p] - min(row.values()) for row in losses), p))
        return bank.continuation_action(policy, version)

    no, yes = best(False), best(True)
    if not no or not yes:
        return {}  # No acceptable measured split. Charge the rejected attempt.
    return dict(patch, op="SPLIT", test=test, no=no, yes=yes)


class _MeasuredBackend:
    """Keep the measured actions local and use the native Scheme A validator."""

    def bind(self, parent, witness, worlds, version):
        self.patch = _measured_patch(parent, witness, worlds, version)
        return canonical_digest(self.patch)

    def __call__(self, prompt):
        return json.dumps(self.patch)


def _proposer(args):
    budget = tree_proposer.ProposerBudget(max_rounds=args.rounds, max_accepted_per_round=1)
    if args.proposer_backend == "codex_cli":
        from run_offline_t0_synthesis import _codex_cli, MODEL
        return tree_proposer.SchemeAProposer(_codex_cli, model_id=MODEL, budget=budget)
    return tree_proposer.SchemeAProposer(_MeasuredBackend(), model_id="deterministic", budget=budget)


def _propose(proposer, tree, diagnoses, evidence, version):
    """Authorize exactly one authenticated A/B witness per proposal."""
    classes = tree_revision.ResidualClass
    witnesses = [d for d in diagnoses if d.residual_class in
                 (classes.CLASS_A_REPLACE, classes.CLASS_B_SPLIT)]
    if not witnesses:
        return None
    compiled = compile_tree(tree, library_version=version, allow_priority=False)
    ancestors = _ancestor_features_by_leaf(compiled)
    measured = isinstance(proposer.llm_callable, _MeasuredBackend)
    rejected = set()
    limit = proposer.budget.max_candidates_per_slot
    for i in range(len(witnesses) if measured else limit):
        if proposer.exhausted or len(rejected) >= limit:
            break
        witness = witnesses[i % len(witnesses)]
        path = witness.leaf_path
        bound = [w for w in evidence if w["group_key"] == (compiled.tree_sha256, path)]
        if (path not in compiled.leaf_paths or not bound
                or set(witness.witness_world_ids) != {w["world_id"] for w in bound}
                or _diagnose_group(path, bound, version, ancestors) != witness):
            raise ValueError("unbound residual witness")
        # Authorize exactly the diagnosis digest. Retain the complete local
        # evidence binding in the ledger without sending outcomes to the model.
        digest = canonical_digest(dict(witness=_json(witness), evidence=bound))
        if measured:
            patch_digest = proposer.llm_callable.bind(compiled.tree_sha256, witness, bound, version)
            if patch_digest in rejected:
                continue
        proposal = proposer.propose(tree, allowed_evidence={witness.evidence_digest},
                                    witnesses=[witness], library_version=version)
        proposer.provenance[-1]["bound_evidence_sha256"] = digest
        if proposal is not None:
            compile_tree(proposal, library_version=version, allow_priority=False)
            return proposal
        if measured:
            rejected.add(patch_digest)
    # Scheme A normally closes a slot on acceptance or after its last retry.
    # Close a partially used deterministic slot without charging duplicate edits.
    if measured and proposer._attempt:
        proposer._slots += 1
        proposer._attempt = 0
    return None


def _ledger(entry):
    return dict(**_json(entry), b5_retention=entry.b5_retention,
                retained_b5_rescue_ids=sorted(entry.retained_b5_rescue_ids),
                safety_score=entry.safety_score())


def run_loop(args):
    for path in (args.init_tree_json, args.manifest_v2, args.b0_b5_shard, args.out_dir, args.dry_run_replay):
        if path is not None:
            assert_no_forbidden_eval_path(path)
    for xml in args.official_xmls:
        assert_official_xml_path(xml)
    tree = parse(args.init_tree_json.read_bytes())
    version = args.library_version
    if compile_tree(tree, allow_priority=False).library_version != version:
        raise ValueError("initial tree and library version disagree")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    panel = DiscoverPanel(args)
    proposer = _proposer(args)
    tree_path = _write(panel.out / "T_0.json", tree)
    support = panel.probe("T_0", tree, tree_path)
    support_path = _write(panel.out / "leaf_support_0.json", support)
    curve, rounds = [], []
    for k in range(args.rounds):
        parent, requests, skipped = panel.evaluate(
            f"incumbent_{k}", tree, tree_path, support_path, collect_anchors=True)
        baseline = panel.gate(parent, parent, _support_ok(tree, support, version))
        if not curve:
            curve.append((0, baseline.safety_score()))
        diagnoses, evidence = panel.diagnose(k, tree_path, support_path, parent, requests)
        start = len(proposer.provenance)
        candidate = _propose(proposer, tree, diagnoses, evidence, version)
        ledger = dict(round=k, parent_sha256=tree_digest(tree), parent_support_sha256=_digest(support_path),
                      incumbent=parent, incumbent_vs_b0=baseline.vs_b0,
                      skipped_residuals=skipped, diagnoses=diagnoses, evidence=evidence,
                      proposals=proposer.provenance[start:], status="NO_ADMISSIBLE_PROPOSAL")
        score = baseline.safety_score()
        if candidate is not None:
            stem = f"candidate_{k}"
            candidate_path = _write(panel.out / (stem + ".json"), candidate)
            fitted = panel.probe(stem, candidate, candidate_path)
            fitted_path = _write(panel.out / (stem + "_support.json"), fitted)
            trial, _, _ = panel.evaluate(stem, candidate, candidate_path, fitted_path)
            verdict = panel.gate(parent, trial, _support_ok(candidate, fitted, version))
            ledger.update(candidate_sha256=tree_digest(candidate), candidate=trial,
                          promotion=_ledger(verdict), status=verdict.status.value)
            if verdict.status == tree_promotion.PromotionStatus.ADMITTED_FOR_DEV:
                # Bind the guarded worker seal and the inputs needed to replay admission.
                ledger.update(policy_digest=panel.policy_digest, b0=panel.b0,
                              noncontact_failures=panel.noncontact_failures)
                tree, support = candidate, fitted
                score = verdict.safety_score()
        tree_path = _write(panel.out / f"T_{k + 1}.json", tree)
        support_path = _write(panel.out / f"leaf_support_{k + 1}.json", support)
        curve.append((panel.cost, score))
        ledger.update(tree_sha256=tree_digest(tree), support_sha256=_digest(support_path),
                      cumulative_rollouts=panel.cost, V_k=score,
                      AULC=tree_promotion.compute_aulc(curve, normalize=True))
        path = _write(panel.out / f"round_{k}.json", ledger)
        rounds.append(dict(round=k, status=ledger["status"], file=path.name, sha256=_digest(path)))
    if _digest(args.b0_b5_shard) != panel.reference_digest:
        raise ValueError("frozen reference shard changed during refinement")
    result = dict(arm_name=args.arm_name, partition="discover", regimes=REGIMES, timing="exogenous",
                  follower_cohort=panel.stack[0], carla_versions=panel.stack[1],
                  sources_sha256=canonical_digest(panel.stack[2]), code_commit=panel.stack[3],
                  orchestrator_sha256=_digest(Path(__file__)), proposer_budget=asdict(proposer.budget),
                  library_version=version, proposer_backend=args.proposer_backend, rounds=rounds,
                  dry_run_replay=bool(args.dry_run_replay), manifest_sha256=panel.manifest_digest,
                  b0_b5_sha256=panel.reference_digest, b5_rescue_ids=sorted(panel.b5),
                  tree_sha256=tree_digest(tree), leaf_support_sha256=_digest(support_path),
                  V_k=[s for _, s in curve], cumulative_rollouts=[n for n, _ in curve],
                  AULC=tree_promotion.compute_aulc(curve, normalize=True))
    _write(panel.out / "ledger.json", result)
    return _json(result)


def main(argv=None):
    print(json.dumps(run_loop(parse_args(argv)), sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
