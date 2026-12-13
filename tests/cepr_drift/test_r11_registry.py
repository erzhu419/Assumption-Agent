"""Offline custodian checks using synthetic provenance only."""

from dataclasses import asdict, replace
import json

import pytest

from cepr_drift.family_registry import FrozenFamilyRegistry, RegistryCandidate, UnionFind
from cepr_drift.preflight import strict_sha256
from cepr_drift.seal import EXCLUDED_BLOCK_MIN, SealedSeedError


def _candidate(i, *keys, reasons=(), domain="release_preflight"):
    manifest = {"case": i, "provenance": [{"revision": str(i)}]}
    return RegistryCandidate(
        f"f{i}", domain, f"{i:04}", strict_sha256(i), keys or (f"upstream_project:p{i}",),
        not reasons, reasons, strict_sha256(manifest), manifest,
    )


def test_any_ancestry_key_connects_transitively():
    namespaces = (
        "upstream_project", "repo_org", "maintainer_key", "dependency_edge_pkg",
        "fork_or_clone", "common_patch", "client_lineage", "generator_mechanism",
        "topology_ancestry", "lot_lineage",
    )
    keys = [f"{kind}:shared" for kind in namespaces]
    graph = UnionFind()
    graph.add("a", keys[0])
    graph.add("b", keys[-1])
    assert graph.find("a") != graph.find("b")
    graph.add("bridge", [keys[-1], keys[0]])
    assert graph.find("a") == graph.find("b")

    # Each link depends on exactly one key. A rejected bridge cannot merge
    # the independent candidate into this component.
    chain = [_candidate(i, *keys[max(0, i - 1):i + 1]) for i in range(len(keys) + 1)]
    bridge = _candidate(12, keys[0], "upstream_project:p11", reasons=("unavailable",))
    registry = FrozenFamilyRegistry.freeze([bridge, _candidate(11), *reversed(chain)])
    assert registry.components == {"f0": tuple(row.family_id for row in chain), "f11": ("f11",)}
    assert registry.development == ("f0", "f11")
    assert registry.candidates[-1] == bridge
    assert registry.verify_integrity() and not registry.sufficient_support


@pytest.mark.parametrize("count", [0, 7, 8, 19, 20, 22, 23, 25])
def test_exact_phase_boundaries_without_replacement(count):
    candidates = [_candidate(i, domain="warehouse_preflight") for i in range(count)]
    registry = FrozenFamilyRegistry.freeze(reversed(candidates))
    ordered = tuple(c.family_id for c in candidates)
    assert registry.development == ordered[:8]
    assert registry.controlled == ordered[8:20]
    assert registry.conditional_canary == ordered[20:23]
    assert registry.reserve == ordered[23:]
    assert registry.sufficient_support is (count >= 23)
    assert registry.verify_integrity()


def test_component_spanning_all_cutoffs_gets_one_phase_and_one_representative():
    candidates = [_candidate(i) for i in range(26)]
    # The earliest two share a timestamp with reverse family-ID order.
    candidates[0] = replace(candidates[0], immutable_hash="f" * 64)
    candidates[1] = replace(candidates[1], sort_key="0000", immutable_hash="a" * 64)
    for i in (8, 20, 23):
        candidates[i] = replace(candidates[i], ancestry_keys=candidates[1].ancestry_keys)
    registry = FrozenFamilyRegistry.freeze(candidates)
    assert registry.components["f1"] == ("f1", "f8", "f20", "f23")
    assert registry.development[:2] == ("f1", "f0")
    assert len(registry.components) == 23 and registry.sufficient_support
    assert {"f8", "f20", "f23"}.isdisjoint(
        registry.development + registry.controlled + registry.conditional_canary + registry.reserve
    )


def test_lock_is_detached_order_independent_and_covers_exclusions(tmp_path):
    rows = [_candidate(i) for i in range(25)] + [_candidate(30, reasons=("missing",))]
    a = FrozenFamilyRegistry.freeze(rows)
    b = FrozenFamilyRegistry.freeze(reversed(rows))
    rows[0].manifest["provenance"].clear()
    assert a.verify_integrity() and a == b
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    a.save(first)
    b.save(second)
    assert first.read_bytes() == second.read_bytes()
    assert FrozenFamilyRegistry.load(first) == a
    payload = json.loads(first.read_bytes())
    assert payload.pop("registry_commitment") == strict_sha256(payload)
    assert not replace(a, candidates=a.candidates[:-1]).verify_integrity()
    assert not replace(a, controlled=(*a.development, *a.controlled)).verify_integrity()
    a.candidates[-1].manifest["case"] = -1
    assert not a.verify_integrity()
    with pytest.raises(ValueError):
        a.save(first)


@pytest.mark.parametrize("field", ["components", "controlled", "sufficient_support", "dossier"])
def test_rehashed_lock_cannot_reassign_components_or_corrupt_dossiers(tmp_path, field):
    registry = FrozenFamilyRegistry.freeze(_candidate(i) for i in range(24))
    payload = asdict(registry)
    if field == "dossier":
        payload["candidates"][0]["manifest"]["case"] = -1
    elif field == "components":
        payload["components"]["f0"] = ("f0", "f20")
    elif field == "controlled":
        payload["controlled"] = (*registry.controlled[:-1], registry.reserve[0])
    else:
        payload["sufficient_support"] = 1  # JSON boolean and integer must remain distinct.
    del payload["registry_commitment"]
    payload["registry_commitment"] = strict_sha256(payload)
    path = tmp_path / "tampered.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        FrozenFamilyRegistry.load(path)


def test_seal_precedes_eligibility_and_digest_checks(tmp_path):
    row = _candidate(1, reasons=("unavailable",))
    marker = f"block:{EXCLUDED_BLOCK_MIN}"
    with pytest.raises(SealedSeedError):
        replace(row, family_id=marker)
    with pytest.raises(SealedSeedError):
        replace(row, ancestry_keys=(marker,))
    row.manifest["provenance"].append({"ancestry": [marker]})
    with pytest.raises(SealedSeedError):
        FrozenFamilyRegistry.freeze([row])
    path = tmp_path / "sealed.json"
    path.write_text(json.dumps({"candidates": [asdict(row)]}))
    with pytest.raises(SealedSeedError):
        FrozenFamilyRegistry.load(path)
    path.write_text(json.dumps({"components": {"open": ["open", marker]}}))
    with pytest.raises(SealedSeedError):
        FrozenFamilyRegistry.load(path)


def test_malformed_candidates_and_ambiguous_order_are_rejected():
    a, b = _candidate(0), _candidate(1)
    with pytest.raises(ValueError):
        replace(a, eligible=False)
    with pytest.raises(ValueError):
        replace(a, ancestry_keys=())
    with pytest.raises(ValueError):
        FrozenFamilyRegistry.freeze([a, a])
    with pytest.raises(ValueError):
        FrozenFamilyRegistry.freeze([a, replace(b, domain="warehouse_preflight")])
    with pytest.raises(ValueError):
        FrozenFamilyRegistry.freeze([a, replace(b, sort_key=a.sort_key, immutable_hash=a.immutable_hash)])
