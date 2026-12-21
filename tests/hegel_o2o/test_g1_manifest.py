"""G1a release identity, balance, provenance and split boundaries."""

from collections import Counter
from dataclasses import FrozenInstanceError, replace
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import pytest

from hegel_o2o._g1_families import (
    LAMBDA_C_GRID, REGIMES, build_release_manifest, canonical_semantic_signature,
    dev_families, iter_split, load_release_manifest, make_family_spec,
    save_release_manifest, training_families,
)
from hegel_o2o.manifest import Split, SplitCustodyError, parent_for_split
from hegel_o2o.types import FrozenMap, TariffTable


@pytest.fixture(scope="module")
def production():
    started = perf_counter()
    release = build_release_manifest()
    assert perf_counter() - started < 5
    return release


def test_full_release_balance_and_independence(production):
    expected = {Split.TRAIN: 1024, Split.DEV: 256, Split.LOCKED_PILOT: 256}
    assert dict(production.split_counts) == expected
    assert len({s.parent_id for s in production.families}) == sum(expected.values())
    assert len(production.manifest_digest()) == len(production.constraint_spec_digest) == 64
    assert set(production.domain_manifests) == set(REGIMES)
    seen = set()
    for split, n in expected.items():
        cohort = tuple(iter_split(production, split, allow_locked=True))
        assert len(cohort) == n and all(s.split is split for s in cohort)
        signatures = {canonical_semantic_signature(s) for s in cohort}
        assert len(signatures) == n and signatures.isdisjoint(seen)
        seen.update(signatures)
        assert len(production.split_digests[split]) == 64
        for domain, regimes in REGIMES.items():
            rows = [s for s in cohort if s.domain == domain]
            summary = production.domain_manifests[domain]
            assert len(summary.parent_ids) == 512
            assert summary.split_counts[split] == len(rows)
            assert abs(len(rows) * 3 - n) <= 2
            counts = Counter((s.regime, s.lambda_c) for s in rows)
            assert set(counts) == {(r, price) for r in regimes for price in LAMBDA_C_GRID}
            assert max(counts.values()) - min(counts.values()) <= 1


def test_parameter_support_and_nontrivial_inputs(production):
    for domain in REGIMES:
        rows = [s for s in production.families if s.domain == domain]
        assert {s.extra_nodes for s in rows} == set(range(7 if domain == "D1" else 6))
        params = [s.params for s in rows]
        if domain == "D1":
            assert {p["scale"] for p in params} == {10, 20, 25, 50, 100, 120, 200, 250, 500, 1000}
            assert len({(p["legacy_unit"], p["shifted_unit"]) for p in params}) == 8
            assert all(len({p[k] for k in ("checkout_amt", "return_amt", "audit_amt", "probe_amt")})
                       == 4 for p in params)
        elif domain == "D2":
            assert {p["c"] for p in params} == set(range(1, 25))
            assert {len(p["records"]) for p in params} == {2, 3, 4}
            for p in params:
                assert p["n_query"] != p["n_sentinel"]
                assert sorted(p["records"]) != sorted(p["records"], key=lambda row: row[0])
            for s in rows:
                if s.regime == "shift_both":
                    stable = next(o.weight for o in s.obligations_spec if o.obligation_id == "stable")
                    cost = s.tariffs.schema_lift + 2 * s.tariffs.verify
                    assert stable / sum(o.weight for o in s.obligations_spec) / cost == F(20, 27)
        else:
            assert len({p["alpha"] for p in params}) == 4
            assert len({p["gamma"] for p in params}) == 3
            assert len({p["beta"] for p in params}) == 8
            assert len({p["sensor_bias"] for p in params}) == 6
            assert all(len({p["lag_a"], p["lag_b"], 0}) == 3 for p in params)
        demand = [s for s in rows if s.regime == "demand_twin"]
        assert {s.params["world"] for s in demand} == set(range(4))
        assert {s.obligations_spec[0].weight > s.obligations_spec[1].weight
                for s in demand} == {True, False}


def test_family_requires_exact_domain_and_regime_parameters():
    for domain, regimes in REGIMES.items():
        for regime in regimes:
            spec = make_family_spec(domain, regime)
            with pytest.raises(ValueError, match="parameter keys"):
                replace(spec, params={**spec.params, "unused": 1})
            if "world" not in spec.params:
                with pytest.raises(ValueError, match="parameter keys"):
                    replace(spec, params={**spec.params, "world": 0})
            for key in spec.params:
                incomplete = dict(spec.params)
                del incomplete[key]
                with pytest.raises(ValueError, match="parameter keys"):
                    replace(spec, params=incomplete)


def test_signature_ignores_presentation_binds_semantics_and_tariffs():
    spec = make_family_spec("D2", "shift_both", seed=31)
    params = dict(spec.params)
    params["c"] = F(params["c"])
    replica = replace(spec, parent_id="renamed", split=Split.LOCKED_PILOT, alias_seed=99,
                      params=FrozenMap(params), obligations_spec=spec.obligations_spec[::-1])
    identity = canonical_semantic_signature(spec)
    assert canonical_semantic_signature(replica) == identity
    edits = (
        dict(regime="aligned"), dict(params=FrozenMap({**params, "c": 1 + params["c"]})),
        dict(extra_nodes=(spec.extra_nodes + 1) % 6), dict(lambda_c=F(1)),
        dict(budget=F(11, 10)), dict(tariffs=TariffTable(overrides={"D2.verify": F(3, 5)})),
        dict(obligations_spec=(replace(spec.obligations_spec[0], weight=101),
                               *spec.obligations_spec[1:])),
    )
    assert len({identity, *(canonical_semantic_signature(replace(spec, **e)) for e in edits)}) == 8
    with pytest.raises(FrozenInstanceError):
        spec.alias_seed = 9
    with pytest.raises(TypeError):
        spec.params["c"] = 7
    with pytest.raises(TypeError):
        replace(spec, params=FrozenMap({**params, "c": 1.0}))


def test_noisy_and_nominal_controls_share_inputs_and_topology():
    noisy = make_family_spec("D1", "sham_noise", seed=77)
    aligned = make_family_spec("D1", "aligned", seed=77)
    assert 0 < noisy.params["noise"] <= 9
    assert dict(aligned.params) == {**dict(noisy.params), "noise": 0}
    assert noisy.obligations_spec == aligned.obligations_spec
    assert (noisy.extra_nodes, noisy.alias_seed) == (aligned.extra_nodes, aligned.alias_seed)


def test_cross_split_replica_duplicate_id_and_relabel_are_rejected():
    manifest = build_release_manifest(seed=83, train_count=24, dev_count=12, locked_pilot_count=12)
    train, dev = training_families(manifest)[0], dev_families(manifest)[0]
    clones = (
        replace(train, parent_id=dev.parent_id, split=Split.DEV, alias_seed=dev.alias_seed),
        replace(train, parent_id=parent_for_split("replica", Split.TRAIN), alias_seed=166),
        replace(dev, parent_id=train.parent_id),
        replace(dev, split=Split.TRAIN),
        replace(dev, tariffs=TariffTable(probe=8)),
    )
    for clone in clones:
        with pytest.raises(SplitCustodyError):
            replace(manifest, families=(train, clone))
    with pytest.raises(SplitCustodyError):
        replace(train, split=Split.SEALED_D4)
    with pytest.raises(SplitCustodyError):
        replace(train, domain="unknown")


def test_loaders_require_explicit_locked_access_and_are_deterministic():
    release = build_release_manifest(84, 24, 12, 12, confirm_count=6)
    assert release == build_release_manifest(84, 24, 12, 12, confirm_count=6)
    assert release.manifest_digest() != build_release_manifest(85, 24, 12, 12, confirm_count=6).manifest_digest()
    for loader, split, count in ((training_families, Split.TRAIN, 24), (dev_families, Split.DEV, 12)):
        rows = loader(release)
        assert len(rows) == count and {r.split for r in rows} == {split}
    assert {(s.domain, s.regime) for s in training_families(release)} == {
        (domain, regime) for domain, regimes in REGIMES.items() for regime in regimes
    }
    for split in (Split.LOCKED_PILOT, Split.CONFIRM):
        with pytest.raises(SplitCustodyError):
            iter_split(release, split)
        with pytest.raises(SplitCustodyError):
            iter_split(release, split, allow_locked=1)
        rows = tuple(iter_split(release, split, allow_locked=True))
        assert len(rows) == release.split_counts[split] and {r.split for r in rows} == {split}
    with pytest.raises(SplitCustodyError):
        iter_split(release, Split.SEALED_D4, allow_locked=True)


def test_json_roundtrip_and_tampering(production):
    with TemporaryDirectory(dir=Path(__file__).parent) as directory:
        path = Path(directory) / "release.json"
        save_release_manifest(production, path)
        original = path.read_bytes()
        loaded = load_release_manifest(path)
        assert loaded == production and loaded.manifest_digest() == production.manifest_digest()
        save_release_manifest(loaded, path)
        assert path.read_bytes() == original
        data = json.loads(original)
        data["families"][0]["alias_seed"] += 1
        path.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(SplitCustodyError, match="digest"):
            load_release_manifest(path)

        # A recomputed outer checksum cannot legitimize a stale split index.
        del data["manifest_digest"]
        normalized = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
        data["manifest_digest"] = sha256(normalized).hexdigest()
        path.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(SplitCustodyError, match="indices"):
            load_release_manifest(path)
