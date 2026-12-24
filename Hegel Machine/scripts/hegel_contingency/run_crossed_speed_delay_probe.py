"""Run a developmental speed × front-delay probe on DEV-Criticality corridors.

--roots selects zero-based development corridor indices, e.g. 0,2-4. Each
selected corridor keeps all its mechanisms. Use --arm-batch-json or provide
--arms and --out-jsonl. Every shard and telemetry record carries the probe
tag. These synthetic scenarios are ineligible for official evaluation.
"""
import copy
from functools import partial
from itertools import product
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_carla_dev12_matrix as matrix
from hegel_contingency.continuation_bank import DevelopmentScope, DISCOVER_REGIMES
from hegel_contingency import dev_criticality_v1 as criticality
from hegel_contingency.ipc_protocol import make_packet_digest


PROBE = matrix.CROSSED_PROBE
PARTITION = "dev_criticality"


def _axis(values, choices):
    if isinstance(values, str):
        values = [float(value) for value in values.split(",")]
    values = tuple(values)
    if (not values or any(type(value) not in (int, float) or value not in choices for value in values)
            or len(values) != len(set(values))):
        raise ValueError("expected distinct values from %s" % (choices,))
    return tuple(value for value in choices if value in values)


def build_crossed_probe_roots(manifest, *, partition=PARTITION, roots=None,
                              speeds=matrix.PROBE_SPEEDS, delays=matrix.PROBE_DELAYS,
                              hold_actor_speeds_from="S1"):
    """Expand developmental roots bound to the verified manifest's corridors.

    Derive IDs from the entire grid so sharding the corridors or taking an
    axis subset leaves the same cell's identity and simulation seed intact.
    """
    if partition != PARTITION:
        raise ValueError("SEALED_WITNESS_VIOLATION: the probe requires dev_criticality")
    speeds = _axis(speeds, matrix.PROBE_SPEEDS)
    delays = _axis(delays, matrix.PROBE_DELAYS)
    if not isinstance(manifest, dict) or manifest.get("schema") != criticality.SCHEMA:
        raise ValueError("SEALED_WITNESS_VIOLATION: expected a dev-criticality/1 manifest")
    source = manifest["sha256"]
    # Use the corridor assignment before merging scenario fields. A scenario
    # can otherwise overwrite its own family or relabel a sealed corridor.
    by_id = {c["corridor_uid"]: c for c in manifest["corridors"]}
    if len(by_id) != len(manifest["corridors"]):
        raise ValueError("SEALED_WITNESS_VIOLATION: ambiguous corridor assignment")
    development = [c for c in by_id.values() if c.get("partition") == partition]
    sealed = {c.get("family_uid") for c in by_id.values() if c.get("partition") == "replication_sealed"}
    scope = DevelopmentScope.from_roots(
        development, manifest_schema=criticality.SCHEMA, manifest_sha256=source,
        partition=partition, experiment_id=PROBE, timing="exogenous", regime_set=DISCOVER_REGIMES)
    sealed_ids = set()
    for scenario in manifest["scenarios"]:
        corridor = by_id.get(scenario.get("corridor_uid"))
        if (not corridor or corridor.get("partition") != scenario.get("partition")
                or not corridor.get("family_uid")
                or scenario.get("family_uid", corridor["family_uid"]) != corridor["family_uid"]):
            raise ValueError("SEALED_WITNESS_VIOLATION: inconsistent scenario and corridor")
        if scenario["partition"] == "replication_sealed":
            sealed_ids.add(scenario["root_id"])
    scenarios = matrix._partition_roots(manifest, partition)
    for scenario in scenarios:
        family = scenario.get("family_uid")
        scope.assert_family_allowed(family)
        if family in sealed or scenario.get("root_id") in sealed_ids:
            raise ValueError("SEALED_WITNESS_VIOLATION: invalid development corridor or family")
    if not scenarios or any(r.get("partition") != partition or "probe" in r or r.get("regime") == "T"
                            for r in scenarios):
        raise ValueError("SEALED_WITNESS_VIOLATION: expected developmental source scenarios")
    if (any(r.get("source_manifest_digest") != source or type(r.get("root_id")) is not int
            or r["root_id"] < 0 or r.get("prehistory_s", criticality.PREHISTORY_S) != criticality.PREHISTORY_S
            for r in scenarios)
            or len({r["root_id"] for r in scenarios}) != len(scenarios)):
        raise ValueError("expected distinct scenarios from one development manifest")
    corridors = list(dict.fromkeys(r["corridor_uid"] for r in scenarios))
    if roots is not None:
        spec = roots if isinstance(roots, str) else ",".join(map(str, roots))
        corridors = [corridors[i] for i in matrix.parse_roots(spec, len(corridors))]

    grid = list(product(matrix.PROBE_SPEEDS, matrix.PROBE_DELAYS))
    digest = make_packet_digest([PROBE, source, hold_actor_speeds_from, grid])
    result = []
    for scenario in scenarios:
        if scenario["corridor_uid"] not in corridors:
            continue
        for speed, delay in product(speeds, delays):
            profile = matrix._probe_profile(hold_actor_speeds_from, speed, delay)
            source_id = scenario["root_id"]
            variant = "probe-" + make_packet_digest([digest, source_id, profile])
            root = dict(scenario, probe=PROBE, hold_actor_speeds_from=hold_actor_speeds_from,
                        prehistory_s=criticality.PREHISTORY_S,
                        root_id=len(grid) * source_id + grid.index((speed, delay)),
                        source_root_id=source_id, parent_manifest_digest=source,
                        source_manifest_digest=digest, criticality_profile=profile,
                        variant_uid=variant, twin_uid="twin-" + make_packet_digest([variant, "timing"]))
            # A crossed cell has no official stratum, even on the diagonal.
            root.pop("criticality_stratum", None)
            result.append(copy.deepcopy(root))
    return result


def main(argv=None):
    parser = matrix._matrix_parser(description=__doc__, probe=True)
    parser.add_argument("--speeds", default="13,15,16", help="ego speeds in m/s")
    parser.add_argument("--delays", default="0,0.15,0.30", help="front delivery delays in seconds")
    parser.add_argument("--hold-actor-speeds-from", choices=tuple(criticality.STRATA), default="S1")
    args = parser.parse_args(argv)
    args.probe_builder = partial(build_crossed_probe_roots, partition=args.partition, roots=args.roots,
                                 speeds=args.speeds, delays=args.delays,
                                 hold_actor_speeds_from=args.hold_actor_speeds_from)
    return matrix._run_cli(parser, args)


if __name__ == "__main__":
    sys.exit(main())
