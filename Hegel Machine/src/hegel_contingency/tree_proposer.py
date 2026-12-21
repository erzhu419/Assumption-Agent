"""Scheme A proposes atomic edits. A valid edit has no release authority."""
from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
from hashlib import sha256
from itertools import product
import json
import re

from .receipts import canonical_digest


def _require(condition, message="invalid tree or patch"):
    if not condition:
        raise ValueError(message)


def _keys(obj, *names):
    _require(isinstance(obj, dict) and obj.keys() == set(names), "undeclared or missing fields")


def _digest(value):
    _require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), "expected SHA-256")


def _address(value):
    _require(isinstance(value, str) and re.fullmatch("[01]{0,3}", value), "invalid target")


def _predicate(test, features):
    _keys(test, "feature", "ge")
    f, k = test["feature"], test["ge"]
    _require(type(f) is str and f in features and type(k) is int and k in CUTS[f],
             "undeclared predicate")


try:
    from .tree_schema import EMPTY_TREE, CUTS, FRONT, parse, validate_tree, validate_patch, tree_digest
    from .tree_compile import compile_tree, apply_patch
except ModuleNotFoundError as exc:
    # Standalone Stream A only. Never bypass an installed compiler's missing dependency.
    if exc.name != __package__ + ".tree_schema":
        raise
    EMPTY_TREE = {"schema": "hegel-tree/1", "root": {"leaf": {"mode": "PASS"}}}
    CUTS = dict(heavy=[1], overlap_bp=[1000, 3000, 6000], edge_proximity_bp=[8500, 9350, 9750],
                expansion_milli=[100, 250, 500], closing_milli=[25, 50, 100], emerged=[1],
                priority_bp=[5000, 7500, 9000], rear_ref_mm=[0, 1000, 3000],
                left_clear=[1], right_clear=[1], vop500_bp=[250, 500, 1000])
    FRONT = frozenset(("heavy", "overlap_bp", "edge_proximity_bp", "expansion_milli",
                       "closing_milli", "emerged"))
    tree_digest = canonical_digest

    def parse(raw):
        def unique(pairs):
            _require(len(dict(pairs)) == len(pairs), "duplicate key")
            return dict(pairs)

        def reject(_):
            raise ValueError("noninteger number")

        _require(type(raw) is bytes and len(raw) <= 16384, "expected <=16 KiB of UTF-8")
        try:
            return json.loads(raw.decode(), object_pairs_hook=unique,
                              parse_float=reject, parse_constant=reject)
        except RecursionError as error:
            raise ValueError("excessive nesting") from error

    def _action(a):
        if a == {"mode": "PASS"}:
            return
        _keys(a, "mode", "dv", "lat", "duration", "gate")
        _require(a["mode"] == "PREP" and a["dv"] in ("LIGHT", "FIRM", "ANY")
                 and a["lat"] in ("ZERO", "AWAY", "ANY")
                 and a["duration"] in ("EARLY", "FULL", "ANY")
                 and a["gate"] in ("STANDARD", "STRICT"))

    def validate_patch(patch):
        p = parse(json.dumps(patch, allow_nan=False).encode())
        common = ("schema", "parent", "target", "evidence", "op")
        _require(isinstance(p, dict) and p.get("schema") == "tree-patch/1")
        if p.get("op") == "REPLACE":
            _keys(p, *common, "action")
            _action(p["action"])
        else:
            _keys(p, *common, "test", "no", "yes")
            _require(p["op"] == "SPLIT")
            _predicate(p["test"], CUTS)
            _action(p["no"])
            _action(p["yes"])
        _digest(p["parent"])
        _digest(p["evidence"])
        _address(p["target"])
        return p

    def validate_tree(tree):
        def visit(n):
            if isinstance(n, dict) and "leaf" in n:
                _keys(n, "leaf")
                _action(n["leaf"])
            else:
                _keys(n, "test", "no", "yes")
                _predicate(n["test"], CUTS)
                visit(n["no"])
                visit(n["yes"])

        t = parse(json.dumps(tree, allow_nan=False).encode())
        _keys(t, "schema", "root")
        _require(t["schema"] == "hegel-tree/1")
        visit(t["root"])
        return t

    def _masks(a):
        if a["mode"] == "PASS":
            return (0,) * 5
        grid = tuple(product(("LIGHT", "LIGHT", "FIRM", "FIRM"), (-1, 0, 1), ("EARLY", "FULL")))
        bits = tuple(sum(1 << i for i, (v, y, d) in enumerate(grid)
                         if a["dv"] in ("ANY", v) and a["duration"] in ("ANY", d)
                         and (a["lat"] == "ANY" or (a["lat"] == "ZERO" and not y)
                              or (a["lat"] == "AWAY" and s*y < 0))) for s in (-1, 0, 1))
        return bits + (500 if a["gate"] == "STANDARD" else 1000,) * 2

    def compile_tree(tree, *, offline=False, allow_priority=True):
        code = []

        def visit(n, path, used):
            pc = len(code)
            if "leaf" in n:
                code.append(("L", path, _masks(n["leaf"])))
            else:
                f = n["test"]["feature"]
                _require(len(path) < (2 if offline else 3) and f not in used, "depth or repeat")
                _require((not offline or f in FRONT) and (allow_priority or f != "priority_bp"))
                code.append(None)
                code[pc] = ("P", path, f, n["test"]["ge"],
                            visit(n["no"], path + "0", used | {f}),
                            visit(n["yes"], path + "1", used | {f}))
            return pc

        visit(validate_tree(tree)["root"], "", set())
        _require(len(code) <= (5 if offline else 11), "leaf cap")
        return tuple(code)

    def apply_patch(tree, patch, *, allowed_evidence, offline=False, allow_priority=True):
        compile_tree(tree, offline=offline, allow_priority=allow_priority)
        p = validate_patch(patch)
        _require(p["parent"] == tree_digest(tree) and not isinstance(allowed_evidence, str)
                 and p["evidence"] in allowed_evidence,
                 "stale parent or unauthorized evidence")
        result = validate_tree(tree)  # Detach even aliased Python subtrees.
        node = result["root"]
        for bit in p["target"]:
            _require("leaf" not in node, "path below leaf")
            node = node["yes" if bit == "1" else "no"]
        _require("leaf" in node, "expected leaf")
        if p["op"] == "REPLACE":
            _require(node["leaf"] != p["action"], "no change")
            node["leaf"] = p["action"]
        else:
            _require(p["yes"] != p["no"], "vacuous split")
            node.clear()
            node.update(test=p["test"], no={"leaf": p["no"]}, yes={"leaf": p["yes"]})
        compile_tree(result, offline=offline, allow_priority=allow_priority)
        return result


SUMMARY_FIELDS = ("edge_proximity", "corridor_overlap", "expansion", "lateral_convergence",
                  "partial_emergence", "local_density", "occluder_persistence")


@dataclass(frozen=True, slots=True)
class ProposerBudget:
    """Locked limits per arm. An accepted candidate closes its edit slot."""
    max_rounds: int = 3
    max_accepted_per_round: int = 2
    max_candidates_per_slot: int = 4
    max_total_patches: int = 24

    def __post_init__(self):
        for value, cap in zip(asdict(self).values(), (3, 2, 4, 24)):
            _require(type(value) is int and 0 < value <= cap, "invalid proposal budget")


def _check_counts(obj, *names):
    _require(all(type(obj[k]) is int and obj[k] >= 0 for k in names), "invalid counts")


def _witness(witness):
    """Project Stream D ResidualDiagnosis without copying world IDs, losses or policy names.

    Only Discover diagnoses may cross this boundary. Raw evaluation rows and
    arbitrary prose are never prompt inputs.
    """
    if is_dataclass(witness):
        classes = {"CLASS_A_REPLACE": "A", "CLASS_B_SPLIT": "B"}
        kind = classes.get(getattr(witness, "residual_class", None))
        _require(kind is not None and not hasattr(witness, "regime"), "expected Discover A/B")
        ids = witness.witness_world_ids
        _require(not any(re.search(r"(?:^|[^A-Za-z0-9])T(?:$|[^A-Za-z0-9])", uid) for uid in ids),
                 "confirmation witnesses are sealed")
        item = {"class": kind, "target": witness.leaf_path, "count": len(ids)}
        if kind == "B" and witness.best_split is not None:
            match = re.fullmatch(r"([a-z0-9_]+)>=(\d+)", witness.best_split.predicate)
            _require(match, "unrecognized split")
            item["test"] = {"feature": match[1], "ge": int(match[2])}
    else:
        item = witness
    _require(type(item) is dict, "expected a witness")
    if "test" in item:
        _keys(item, "class", "target", "count", "test")
        _require(item["class"] == "B")
        _predicate(item["test"], CUTS)
    else:
        _keys(item, "class", "target", "count")
    _require(item["class"] in ("A", "B"), "expected Class A/B")
    _check_counts(item, "count")
    _require(item["count"] > 0, "empty witness")
    _address(item["target"])
    return item


class ProposalPromptBuilder:
    """Closed prompt schemas. No caller-supplied free text, metadata or paths."""

    @staticmethod
    def _prompt(tree, allowed_evidence, offline, allow_priority, instruction, **context):
        compile_tree(tree, offline=offline, allow_priority=allow_priority)
        _require("library_version" not in tree, "expected the original action library")
        _require(allowed_evidence and not isinstance(allowed_evidence, str), "missing evidence")
        for value in allowed_evidence:
            _digest(value)
        cuts = {k: v for k, v in CUTS.items() if (not offline or k in FRONT)
                and (k != "priority_bp" or allow_priority)}
        payload = dict(tree=tree, parent=tree_digest(tree), allowed_evidence=sorted(allowed_evidence),
                       cuts=cuts, depth_limit=2 if offline else 3, leaf_limit=3 if offline else 6,
                       **context)
        return (
            "Use only the supplied data. Do not use tools. " + instruction + "\n"
            "Return one JSON object, no markdown, comments, extra fields or floating numbers. "
            "Use schema \"tree-patch/1\", parent exactly as supplied, evidence from allowed_evidence, "
            "and target a leaf by binary path (root \"\", no 0, yes 1). "
            "For op SPLIT include test {\"feature\":name,\"ge\":integer_cut} from cuts and two "
            "distinct actions in no and yes. Never repeat a feature on a path. "
            "For op REPLACE include a changed action in action. "
            "An action is {\"mode\":\"PASS\"} or an object with mode PREP, dv LIGHT/FIRM/ANY, "
            "lat ZERO/AWAY/ANY, duration EARLY/FULL/ANY and gate STANDARD/STRICT. "
            "Preparation only requests further checks.\n" +
            json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":")))

    @classmethod
    def offline(cls, tree, *, allowed_evidence, clusters=(), candidates=(), text_only=False):
        clusters, candidates = tuple(clusters), tuple(candidates)
        _require(not text_only or (not clusters and not candidates), "text-only arm received data")
        for cluster in clusters:
            _keys(cluster, "digest", "centroid", "positives", "controls")
            _digest(cluster["digest"])
            _check_counts(cluster, "positives", "controls")
            _keys(cluster["centroid"], *SUMMARY_FIELDS)
            _require(all(type(v) in (int, float) for v in cluster["centroid"].values()))
        for candidate in candidates:
            _keys(candidate, "target", "test", "evidence", "cluster_digest", "direction",
                  "positive_groups", "control_groups", "consistent_folds")
            _predicate(candidate["test"], FRONT)
            _address(candidate["target"])
            _digest(candidate["cluster_digest"])
            _require(any(c["digest"] == candidate["cluster_digest"] for c in clusters),
                     "unregistered cluster")
            _digest(candidate["evidence"])
            _require(candidate["evidence"] in allowed_evidence and
                     candidate["direction"] in ("yes", "no"))
            _check_counts(candidate, "positive_groups", "control_groups", "consistent_folds")
        instruction = "Propose one initial front-only SPLIT using general driving knowledge."
        if not text_only:
            instruction = ("Use the precursor clusters and matched controls. Choose one supported "
                           "SPLIT, copying its target, test and evidence. Direction names the branch "
                           "enriched for incidents. Contrast it with the other branch.")
        return cls._prompt(tree, allowed_evidence, True, False, instruction,
                           clusters=clusters, candidates=candidates)

    @classmethod
    def online(cls, tree, *, allowed_evidence, witnesses=(), allow_priority=False):
        clean = [_witness(w) for w in witnesses]
        _require(allow_priority or not any(w.get("test", {}).get("feature") == "priority_bp"
                                           for w in clean), "priority disabled")
        return cls._prompt(tree, allowed_evidence, False, allow_priority,
                           "Repair a Discover witness. For A use REPLACE to address missed rescue. "
                           "For B use SPLIT to separate conflicting requests.", witnesses=clean)


def _heuristic(tree, allowed, clusters, candidates, witnesses):
    """A reproducible baseline. Its response goes through the same parser and budget."""
    base = dict(schema="tree-patch/1", parent=tree_digest(tree), evidence=min(allowed),
                target="", op="SPLIT")
    prep = dict(mode="PREP", lat="ZERO", dv="LIGHT", duration="FULL", gate="STRICT")
    direction = "yes"
    if candidates:
        best = candidates[0]
        base.update({k: best[k] for k in ("target", "test", "evidence")})
        direction = best["direction"]
        z = next(c["centroid"] for c in clusters if c["digest"] == best["cluster_digest"])
        if z["expansion"] >= .25 or z["lateral_convergence"] >= .05:
            prep.update(dv="FIRM", duration="EARLY")
    elif witnesses:
        first = witnesses[0]
        base.update(target=first["target"])
        if first["class"] == "A":
            return dict(base, op="REPLACE", action=prep)
        base.update(test=first.get("test", dict(feature="rear_ref_mm", ge=1000)))
    elif "leaf" in tree["root"]:
        base.update(test=dict(feature="expansion_milli", ge=250))
    else:
        base.update(target="1", test=dict(feature="overlap_bp", ge=3000))
        prep.update(dv="FIRM")
    base[direction] = prep
    base["no" if direction == "yes" else "yes"] = dict(mode="PASS")
    return base


def _check_binding(patch, candidates, witnesses):
    """A supported digest cannot be borrowed to introduce an untested split."""
    if candidates:
        _require(patch["op"] == "SPLIT" and any(
            all(patch[key] == c[key] for key in ("evidence", "target", "test"))
            for c in candidates), "unsupported split")
    if witnesses:
        _require(any(w["target"] == patch["target"] and
                     patch["op"] == ("REPLACE" if w["class"] == "A" else "SPLIT")
                     and ("test" not in w or patch.get("test") == w["test"])
                     for w in witnesses), "unwitnessed revision")


class SchemeAProposer:
    """One instance per arm. Calls consume successive slots, including every rejection.

    The caller owns evidence authorization. The returned tree is a proposal for
    independent verification. No model code runs in the router.
    """

    def __init__(self, llm_callable=None, *, model_id=None, budget=None):
        _require(budget is None or type(budget) is ProposerBudget, "invalid proposer budget")
        self.llm_callable = llm_callable
        self.model_id = model_id or ("deterministic" if llm_callable is None else "external")
        self.budget = budget or ProposerBudget()
        self.provenance = []
        self.total_patches = self._slots = self._attempt = 0

    @property
    def exhausted(self):
        return (self.total_patches >= self.budget.max_total_patches
                or self._slots >= self.budget.max_rounds * self.budget.max_accepted_per_round)

    def propose(self, tree, *, allowed_evidence, offline=False, clusters=(), candidates=(),
                text_only=False, witnesses=(), allow_priority=False):
        """Return the revised tree, or None for a rejected or exhausted attempt."""
        if self.exhausted:
            return None
        _require(not isinstance(allowed_evidence, str), "expected evidence collection")
        allowed = frozenset(allowed_evidence)
        clusters, candidates = tuple(clusters), tuple(candidates)
        witnesses = tuple(_witness(w) for w in witnesses)
        if offline:
            _require(not witnesses, "online witnesses in offline arm")
            prompt = ProposalPromptBuilder.offline(tree, allowed_evidence=allowed, clusters=clusters,
                                                   candidates=candidates, text_only=text_only)
        else:
            _require(not (clusters or candidates or text_only), "offline data in online arm")
            prompt = ProposalPromptBuilder.online(tree, allowed_evidence=allowed,
                                                  witnesses=witnesses, allow_priority=allow_priority)
        round_no, slot = divmod(self._slots, self.budget.max_accepted_per_round)
        self.total_patches += 1
        self._attempt += 1
        log = dict(proposal_id=self.total_patches, round=round_no + 1, slot=slot + 1,
                   attempt=self._attempt, model_id=self.model_id, parent=tree_digest(tree),
                   arm="text_only" if text_only else "video" if offline else "online",
                   prompt_sha256=sha256(prompt.encode()).hexdigest(), raw_response_sha256=None,
                   patch_digest=None, validation_status="BACKEND_ERROR")
        self.provenance.append(log)
        try:
            if self.llm_callable is None:
                response = json.dumps(_heuristic(tree, allowed, clusters, candidates, witnesses),
                                      sort_keys=True, separators=(",", ":"))
            else:
                response = self.llm_callable(prompt)
            log["validation_status"] = "MALFORMED"
            _require(type(response) is str, "expected text")
            raw = response.encode("utf8", errors="surrogatepass")
            log["raw_response_sha256"] = sha256(raw).hexdigest()
            patch = parse(raw)
            log["validation_status"] = "INVALID_PATCH"
            log["patch_digest"] = canonical_digest(patch)
            validate_patch(patch)
            _require("library_version" not in patch, "undeclared action library")
            log.update(validation_status="REJECTED", patch=patch)
            revised = apply_patch(tree, patch, allowed_evidence=allowed,
                                  offline=offline, allow_priority=allow_priority)
            _check_binding(patch, candidates, witnesses)
            log.update(validation_status="ACCEPTED", tree_sha256=tree_digest(revised))
            return revised
        except (ValueError, TypeError, KeyError, RecursionError, OverflowError):
            # Never echo a raw model response or an exception containing it.
            if log["validation_status"] == "BACKEND_ERROR":
                raise
            return None
        finally:
            if (log["validation_status"] == "ACCEPTED"
                    or self._attempt == self.budget.max_candidates_per_slot):
                self._slots += 1
                self._attempt = 0

