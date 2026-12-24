"""Scheme A proposes atomic edits. A valid edit has no release authority."""
from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
from hashlib import sha256
import json
import re

from .continuation_bank import DevelopmentScope, _require_discover
from .receipts import canonical_digest
from .tree_compile import compile_tree, apply_patch
from .tree_schema import (
    EMPTY_TREE, CUTS, FRONT, _check_test, cuts_for_version, parse, validate_tree, validate_patch, tree_digest,
)


def _require(condition, message="invalid tree or patch"):
    if not condition:
        raise ValueError(message)


def _keys(obj, *names):
    _require(isinstance(obj, dict) and obj.keys() == set(names), "undeclared or missing fields")


def _digest(value):
    _require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), "expected SHA-256")


def _address(value):
    _require(isinstance(value, str) and re.fullmatch("[01]{0,3}", value), "invalid target")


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


def _evidence(values):
    _require(values is not None and not isinstance(values, str), "expected evidence collection")
    values = tuple(values)
    _require(values, "missing evidence")
    for value in values:
        _digest(value)
    return frozenset(values)


def _check_library(obj, library_version):
    # The compiler supports explicit upgrades. Proposals must stay in one library.
    _require(type(obj) is dict and library_version in ("v1", "v2", "v3")
             and obj.get("library_version", "v1") == library_version,
             "action library mismatch")


def _scope(witness):
    data = witness.get("scope") if type(witness) is dict else getattr(witness, "scope", None)
    return DevelopmentScope.from_dict(data) if data is not None else None


def _witness(witness, library_version="v1"):
    """Project Stream D ResidualDiagnosis without copying world IDs, losses or policy names.

    Only developmental diagnoses may cross this boundary. Raw evaluation rows and
    arbitrary prose are never prompt inputs.
    """
    if type(witness) is dict:
        item = witness.copy()
        _require_discover(item.pop("partition", None), _scope(witness), regimes=item.pop("regimes", None) or ())
        item.pop("scope", None)
    else:
        _require(is_dataclass(witness) and not isinstance(witness, type), "expected a witness")
        regimes = getattr(witness, "regimes", None) or ()
        _require_discover(getattr(witness, "partition", None), _scope(witness), regimes=regimes)
        regime = getattr(witness, "regime", None)
        _require(regime is None or regime in regimes, "inconsistent witness regime")
        conflict = getattr(witness, "conflict", None)
        if conflict is not None:
            _require(getattr(conflict, "conflict_status", None) in ("CONFLICT", "RESOLVED")
                     and not getattr(conflict, "untested_policies", ()), "incomplete continuation evidence")
        classes = {"CLASS_A_REPLACE": "A", "CLASS_B_SPLIT": "B"}
        kind = classes.get(getattr(witness, "residual_class", None))
        _require(kind is not None, "expected developmental A/B")
        ids = getattr(witness, "witness_world_ids", ())
        _require(isinstance(ids, (tuple, list)), "expected witness IDs")
        item = {"class": kind, "target": getattr(witness, "leaf_path", None), "count": len(ids),
                "evidence_digest": getattr(witness, "evidence_digest", None)}
        split = getattr(witness, "best_split", None)
        if kind == "B" and split is not None:
            match = re.fullmatch(r"([a-z0-9_]+)>=(-?\d+)", getattr(split, "predicate", ""))
            _require(match, "unrecognized split")
            item["test"] = {"feature": match[1], "ge": int(match[2])}
    fields = ("class", "target", "count", "evidence_digest")
    if "test" in item:
        _keys(item, *fields, "test")
        _require(item["class"] == "B")
        _check_test(item["test"], library_version)
        item["test"] = item["test"].copy()
    else:
        _keys(item, *fields)
    _digest(item["evidence_digest"])
    _require(item["class"] in ("A", "B"), "expected Class A/B")
    _check_counts(item, "count")
    _require(item["count"] > 0, "empty witness")
    _address(item["target"])
    return item


class ProposalPromptBuilder:
    """Closed prompt schemas. No caller-supplied free text, metadata or paths."""

    @staticmethod
    def _prompt(tree, allowed_evidence, offline, allow_priority, instruction, library_version, **context):
        _check_library(tree, library_version)
        compile_tree(tree, offline=offline, allow_priority=allow_priority,
                     library_version=library_version)
        dv = "LIGHT/FIRM/ANY"
        if library_version != "v1":
            dv = "ZERO/" + dv
            instruction += (f' Include "library_version":"{library_version}" in the patch. '
                            'Use dv="ZERO" with lat="AWAY" for pure lateral preparation.')
        cuts = {k: v for k, v in cuts_for_version(library_version).items() if (not offline or k in FRONT)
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
            'An action is {"mode":"PASS"} or an object with mode PREP, '
            f"dv {dv}, lat ZERO/AWAY/ANY, duration EARLY/FULL/ANY and gate STANDARD/STRICT. "
            "Preparation only requests further checks.\n" +
            json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":")))

    @classmethod
    def offline(cls, tree, *, allowed_evidence, clusters=(), candidates=(), text_only=False,
                library_version: str = "v1"):
        allowed_evidence = _evidence(allowed_evidence)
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
            _check_test(candidate["test"], library_version)
            _require(candidate["test"]["feature"] in FRONT, "undeclared predicate")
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
        return cls._prompt(tree, allowed_evidence, True, False, instruction, library_version,
                           clusters=clusters, candidates=candidates)

    @classmethod
    def online(cls, tree, *, allowed_evidence, witnesses=(), allow_priority=False,
               library_version: str = "v1"):
        prompt, _ = cls._online_request(tree, _evidence(allowed_evidence), witnesses,
                                        allow_priority, library_version)
        return prompt

    @classmethod
    def _online_request(cls, tree, allowed, witnesses, allow_priority, library_version):
        """Bind the prompt and subsequent patch checks to the same validated witnesses."""
        witnesses = tuple(witnesses)
        clean = tuple(_witness(w, library_version) for w in witnesses)
        _require(clean and {w["evidence_digest"] for w in clean} == allowed,
                 "evidence must match developmental witnesses exactly")
        _require(len({_scope(w) for w in witnesses}) == 1, "SEALED_WITNESS_VIOLATION: mixed scopes")
        _require(allow_priority or not any(w.get("test", {}).get("feature") == "priority_bp"
                                           for w in clean), "priority disabled")
        scope = _scope(witnesses[0])
        partition = scope.partition if scope else "Discover"
        instruction = (f"Repair a {partition} witness. Copy its target and use its evidence_digest "
                       "as evidence. For A use REPLACE to address missed rescue. "
                       "For B use SPLIT to separate conflicting requests.")
        prompt = cls._prompt(tree, allowed, False, allow_priority, instruction, library_version,
                             witnesses=clean)
        return prompt, clean


def _heuristic(tree, allowed, clusters, candidates, witnesses, library_version):
    """A reproducible baseline. Its response goes through the same parser and budget."""
    base = dict(schema="tree-patch/1", parent=tree_digest(tree), evidence=min(allowed),
                target="", op="SPLIT")
    if library_version != "v1":
        base["library_version"] = library_version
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
        base.update(target=first["target"], evidence=first["evidence_digest"])
        if first["class"] == "A":
            return dict(base, op="REPLACE", action=prep)
        base.update(test=first.get("test", dict(feature="rear_ref_mm", ge=1000)))
        if library_version != "v1" and base["test"]["feature"] == "rear_ref_mm":
            lateral = dict(prep, dv="ZERO", lat="AWAY", duration="EARLY")
            return dict(base, no=lateral, yes=prep)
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
        _require(any(w["evidence_digest"] == patch["evidence"] and w["target"] == patch["target"] and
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
                text_only=False, witnesses=(), allow_priority=False, library_version: str = "v1"):
        """Return the revised tree, or None for a rejected or exhausted attempt."""
        if self.exhausted:
            return None
        allowed = _evidence(allowed_evidence)
        clusters, candidates = tuple(clusters), tuple(candidates)
        witnesses = tuple(witnesses)
        scope = _scope(witnesses[0]) if witnesses else None
        if offline:
            _require(not witnesses, "online witnesses in offline arm")
            prompt = ProposalPromptBuilder.offline(tree, allowed_evidence=allowed, clusters=clusters,
                                                   candidates=candidates, text_only=text_only,
                                                   library_version=library_version)
        else:
            _require(not (clusters or candidates or text_only), "offline data in online arm")
            prompt, witnesses = ProposalPromptBuilder._online_request(
                tree, allowed, witnesses, allow_priority, library_version)
        round_no, slot = divmod(self._slots, self.budget.max_accepted_per_round)
        self.total_patches += 1
        self._attempt += 1
        log = dict(proposal_id=self.total_patches, round=round_no + 1, slot=slot + 1,
                   attempt=self._attempt, model_id=self.model_id, parent=tree_digest(tree),
                   arm="text_only" if text_only else "video" if offline else "online",
                   prompt_sha256=sha256(prompt.encode()).hexdigest(), raw_response_sha256=None,
                   patch_digest=None, validation_status="BACKEND_ERROR")
        if scope is not None:
            log.update(partition=scope.partition, scope=asdict(scope))
        self.provenance.append(log)
        try:
            if self.llm_callable is None:
                response = json.dumps(_heuristic(tree, allowed, clusters, candidates, witnesses,
                                                 library_version),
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
            _check_library(patch, library_version)
            validate_patch(patch, library_version=library_version)
            log.update(validation_status="REJECTED", patch=patch)
            _check_binding(patch, candidates, witnesses)
            revised = apply_patch(tree, patch, allowed_evidence=allowed,
                                  offline=offline, allow_priority=allow_priority,
                                  library_version=library_version)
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

