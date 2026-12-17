"""Cold publication audit. No policy, blanket, trial or queue state enters this module."""

from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from types import MappingProxyType

from . import m14_lean_kernel as kernel
from .m14_contracts import (
    CertifiedArtifact, ClientRoute, PublishedManifest, _canonical_bytes, canonical_topo_order,
)


class PublicationFault(AssertionError):
    pass


@dataclass(frozen=True)
class OracleGoal:
    """Independent authorized input. Source order does not break readiness ties."""

    source: str
    target: str
    term: str
    version: str
    cut: tuple[str, ...] = ()
    header: str = ""
    world_id: str = "default"


@dataclass(frozen=True)
class OracleRoute:
    query_id: str
    target: str
    version: str
    digest: str
    helpers: tuple[str, ...] = ()


def reconstruct(clean_base, edit_log, *, with_deleted=False):
    world = dict(clean_base)
    deleted = set()
    for edit in edit_log:
        for name, goal in edit.items():
            if goal is None:
                world.pop(name, None)
                deleted.add(name)
            elif isinstance(goal, OracleGoal):
                world[name] = goal
                deleted.discard(name)
            else:
                raise TypeError("Expected an authorized edit")
    current = MappingProxyType(world)
    return (current, frozenset(deleted)) if with_deleted else current


def _authorized_order(world):
    order = TopologicalSorter({name: goal.cut for name, goal in sorted(world.items())})
    try:
        order.prepare()
    except CycleError:
        # The sorter still yields every independent acyclic component.
        pass
    while order.is_active():
        ready = order.get_ready()
        yield from (name for name in ready if name in world)
        order.done(*ready)


def reference_k(clean_base, edit_log, routes, *, base_epoch=0):
    """Replay each exact term from scratch. Re-elaboration cannot replace a rejected term."""
    world, deleted = reconstruct(clean_base, edit_log, with_deleted=True)
    valid, cuts, receipts = {}, {}, {}
    deps = {n: g.cut for n, g in world.items()}
    for name in _authorized_order(world):
        goal = world[name]
        if any(p not in valid or valid[p].world_id != goal.world_id for p in goal.cut):
            continue
        needs = set(goal.cut).union(*(cuts[p] for p in goal.cut))
        header_declared = kernel.extract_header_decls(goal.header)
        order = canonical_topo_order(needs - header_declared, deps)
        cut = "\n".join(world[parent].source for parent in order)
        source = kernel.check_source_declaration(goal.header, cut, goal.source, name, goal.target)
        if source["timed_out"]:
            raise RuntimeError("Oracle source timeout leaves K validity unknown")
        if not source["ok"]:
            continue
        evidence = kernel.replay_stored_term(goal.header, cut, goal.target, goal.term,
                                             predecessors=order, decl_kind=source["decl_kind"])
        if evidence["timed_out"]:
            raise RuntimeError("Oracle timeout leaves K validity unknown")
        if (not evidence["ok"] or not kernel.predecessors_match(evidence, {p: valid[p] for p in order})
                or any(source[k] != evidence[k] for k in (
                    "target_digest", "checked_term_digest", "body_digest", "decl_kind"))):
            continue
        cuts[name] = needs
        receipts[name] = source, evidence, order
        valid[name] = CertifiedArtifact(
            goal.world_id, name, goal.version, source["decl_kind"], evidence["target_digest"],
            evidence["level_params"], evidence["level_scope"], evidence["dependencies"],
            "m14-lean4.15-standard-axioms", evidence["checked_term_digest"],
            evidence["body_digest"], kernel._environment_digest(goal.header, cut), evidence["axioms"])
    # Header constants may be workspace declarations checked later in the
    # authorized order. Resolve them only after the cold replays, cascading
    # every removal through both local identities and authorized cuts.
    known = world.keys() | deleted

    def coherent(name):
        if not cuts[name] <= valid.keys():
            return False
        source, evidence, order = receipts[name]
        world_id = valid[name].world_id
        parents = {p: valid[p] for p in order}
        # Source elaboration can erase a type ascription before kernel replay.
        return (kernel.workspace_identities_match(source, {}, valid, known, world_id)
                and kernel.workspace_identities_match(evidence, parents, valid, known, world_id))

    while invalid := {name for name in valid if not coherent(name)}:
        for name in invalid:
            del valid[name]
    ready = []
    for key, route in sorted(routes.items()):
        support = {route.target, *route.helpers}
        if (support <= valid.keys() and valid[route.target].decl_version == route.version
                and valid[route.target].expected_type_digest == route.digest
                and len({valid[n].world_id for n in support}) == 1):
            ready.append(ClientRoute(key, route.query_id, route.digest,
                                     tuple(valid[n].artifact_id for n in sorted(support))))
    return PublishedManifest(base_epoch + len(edit_log), None,
                             tuple(valid[n] for n in sorted(valid)), tuple(ready))


def fresh_source_and_build(clean_base, edit_log, check_source, check_build):
    return (check_source(reconstruct(clean_base, edit_log)),
            check_build(reconstruct(clean_base, edit_log)))


def _artifact_key(artifact):
    return artifact.artifact_id, _canonical_bytes(artifact.to_dict())


def _route_keys(routes):
    return {(route.route_id, _canonical_bytes(route.to_dict())) for route in routes}


def audit_finite_budget(published, reference):
    if published.epoch != reference.epoch:
        raise PublicationFault("Stale epoch")
    authorized = {_artifact_key(row) for row in reference.artifacts}
    for row in published.artifacts:
        if _artifact_key(row) not in authorized:
            if any(a.decl_name == row.decl_name for a in reference.artifacts):
                raise PublicationFault("Stale body, target, scope or certificate identity")
            raise PublicationFault("Invalid cached positive")
    if not _route_keys(published.routes) <= _route_keys(reference.routes):
        raise PublicationFault("Unauthorized active route")


def audit_unlimited_drain(published, reference):
    audit_finite_budget(published, reference)
    if (published.b is not None or {_artifact_key(row) for row in published.artifacts}
            != {_artifact_key(row) for row in reference.artifacts}):
        raise PublicationFault("Incomplete unlimited drain")
    if _route_keys(published.routes) != _route_keys(reference.routes):
        raise PublicationFault("Masked valid route")


def audit_dependency_graph(reported_edges, independent_edges, breaking_edit_fn=None):
    for child, parents in independent_edges.items():
        if set(parents) - set(reported_edges.get(child, ())):
            raise PublicationFault("Missing dependency edge")
    if breaking_edit_fn is not None:
        actual, expected = breaking_edit_fn()
        audit_finite_budget(actual, expected)
