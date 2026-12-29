"""Count independent Selection-v4 families using only local geometry and sealed designs."""

import argparse
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from hegel_contingency import selection_v4 as design
from hegel_contingency.firewall import normalize_town
from hegel_contingency.ipc_protocol import encode_msg, make_packet_digest


def _maps(args):
    if args.xodr_dir is not None:
        design.check_geometry_path(args.xodr_dir, None)
        pairs = [(path.stem, path) for path in sorted(args.xodr_dir.rglob("*.xodr"))]
    else:
        pairs = []
        for item in args.xodr:
            town, _, path = item.partition("=")
            if not town or not path:
                raise ValueError("expected --xodr TOWN=PATH")
            pairs.append((town, Path(path)))
    maps, seen = {}, set()
    for name, path in pairs:
        design.check_geometry_path(path, ".xodr")
        town = normalize_town(name)
        if not re.fullmatch(r"Town[0-9]{2,}(HD)?", town):
            raise ValueError(f"invalid OpenDRIVE town {name}")
        if (args.xodr_dir is not None and town in maps and path.stem != maps[town].stem
                and path.read_bytes() == maps[town].read_bytes()):
            # CARLA caches can contain byte-identical TownNN and TownNN_Opt.
            continue
        if town in maps or path.resolve() in seen:
            raise ValueError(f"duplicate OpenDRIVE town or file for {town}")
        maps[town] = path
        seen.add(path.resolve())
    if not maps:
        raise ValueError("no OpenDRIVE maps found")
    return maps


def _write_new(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as output:
        output.write(encode_msg(data))


def _run(args):
    if len(args.official_xml) != 2 or len(args.town11_noncert) not in (1, 2):
        raise ValueError("supply both official XMLs and a Town11 directory, JSON or fixture pair")
    for path in args.official_xml:
        design.check_geometry_path(path, ".xml")
    for path in (args.dev_manifest_v2, args.dev_criticality_v1, args.cert_cohort_n120,
                 args.fresh_selection_v3):
        design.check_geometry_path(path, ".json")
    fixtures = args.town11_noncert
    for path in fixtures:
        design.check_geometry_path(path, None if len(fixtures) == 1 else ".json")

    outputs = [args.output_census_json]
    if args.output_candidate_manifest_json:
        outputs.append(args.output_candidate_manifest_json)
    for path in outputs:
        design.check_geometry_path(path, ".json")
        if path.exists() or path.is_symlink():
            raise ValueError(f"refusing to overwrite existing file {path}")
    if len({p.resolve() for p in outputs}) != len(outputs):
        raise ValueError("census and draft must have distinct output paths")

    maps = _maps(args)
    sources = [
        design.load_exclusion_source_v4(name, source) for name, source in (
            ("dev_manifest_v2", args.dev_manifest_v2),
            ("dev_criticality_v1", args.dev_criticality_v1),
            ("cert_cohort_n120_v1", args.cert_cohort_n120),
            ("town11_noncert_bb67939", fixtures[0] if len(fixtures) == 1 else fixtures),
            ("fresh_selection_v3", args.fresh_selection_v3),
        )
    ]
    want_draft = args.output_candidate_manifest_json is not None
    result = design.compute_offline_geometry_census_v4(
        xodr_by_town=maps, official_xmls=args.official_xml, excluded_manifests=sources,
        allowed_unlisted_towns=args.allowed_unlisted_towns, per_town_cap=args.per_town_cap,
        town_priority=args.town_priority, include_draft=want_draft)
    receipt, draft = result if want_draft else (result, None)
    proof = receipt["exclusion_proof"]
    if (receipt["simulator_rollouts_executed"] != 0
            or [s["corridor_count"] for s in sources] != [29, 36, 131, 2, 24]
            or proof["excluded_manifest_digests"] != {s["name"]: s["sha256"] for s in sources}
            or proof["total_unique_excluded_corridor_uids"] != 222
            or proof["borrowed_cert_reserves"] != 0
            or receipt["sha256"] != make_packet_digest({k: v for k, v in receipt.items() if k != "sha256"})):
        raise ValueError("invalid offline census receipt or exclusion proof")
    _write_new(args.output_census_json, receipt)
    if draft is not None:
        _write_new(args.output_candidate_manifest_json, draft)
    summary = {key: receipt[key] for key in ("recommendation", "greedy_independent_families",
                                              "simulator_rollouts_executed", "sha256")}
    sys.stdout.write(encode_msg(dict(summary, draft_written=draft is not None)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    maps = parser.add_mutually_exclusive_group(required=True)
    maps.add_argument("--xodr-dir", type=Path, help="recursively discover Town*.xodr files")
    maps.add_argument("--xodr", action="append", metavar="TOWN=PATH", help="repeat for each town")
    parser.add_argument("--official-xml", action="extend", nargs="+", type=Path, required=True,
                        help="both Bench2Drive XMLs, used only for geometric exclusion")
    parser.add_argument("--dev-manifest-v2", required=True, type=Path)
    parser.add_argument("--dev-criticality-v1", required=True, type=Path)
    parser.add_argument("--cert-cohort-n120", required=True, type=Path)
    parser.add_argument("--town11-noncert", action="extend", nargs="+", required=True, type=Path,
                        help="fixture directory, combined JSON, or two fixture JSON files")
    parser.add_argument("--fresh-selection-v3", required=True, type=Path)
    parser.add_argument("--allowed-unlisted-towns", action="extend", nargs="+", default=[])
    parser.add_argument("--per-town-cap", type=int)
    parser.add_argument("--town-priority", action="extend", nargs="+", default=[])
    parser.add_argument("--output-census-json", required=True, type=Path, help="new receipt path")
    parser.add_argument("--output-candidate-manifest-json", type=Path,
                        help="write a new unsigned dry-run draft only if a stage is feasible")
    args = parser.parse_args(argv)
    try:
        _run(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
