"""Build the prospective DEV-Criticality-v1 design from local XODRs on CPU."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_carla_dev12_matrix as matrix
from hegel_contingency import dev_criticality_v1 as criticality, dev_manifest_v2 as dev2
from hegel_contingency.firewall import assert_no_forbidden_eval_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xodr-root", type=Path, required=True)
    parser.add_argument("--official-xmls", type=Path, nargs=2, required=True)
    parser.add_argument("--exclude-manifest-v2", type=Path, required=True)
    parser.add_argument("--out-manifest", type=Path, required=True)
    parser.add_argument("--n-dev", type=int, default=24)
    parser.add_argument("--n-replication", type=int, default=12)
    args = parser.parse_args(argv)
    for path in (args.xodr_root, args.out_manifest, args.exclude_manifest_v2):
        assert_no_forbidden_eval_path(path)
    if args.out_manifest.resolve() in {p.resolve() for p in (*args.official_xmls, args.exclude_manifest_v2)}:
        parser.error("output manifest must be distinct from inputs")
    excluded = dev2.load_manifest_v2(args.exclude_manifest_v2, official_xmls=args.official_xmls)
    maps = ((town, matrix._xodr_map(args.xodr_root, town)) for town in dev2.TOWNS)
    corridors = criticality.discover_corridors_criticality_v1(
        maps, args.official_xmls, candidate_fn=matrix._v2_candidates, excluded_manifest=excluded)
    data = criticality.build_manifest_criticality_v1(
        corridors, excluded_manifest=excluded, n_dev=args.n_dev, n_replication=args.n_replication)
    criticality.save_manifest_criticality_v1(args.out_manifest, data)
    counts = {}
    for partition in criticality.PARTITIONS:
        rows = [r for r in data["corridors"] if r["partition"] == partition]
        counts[partition] = dict(total=len(rows), towns=Counter(r["town"] for r in rows),
                                 strata={s: Counter(r["town"] for r in rows if r["criticality_stratum"] == s)
                                         for s in criticality.STRATA})
    print(json.dumps(dict(total_corridors=len(data["corridors"]), eligible_families=len(corridors),
                          total_scenarios=len(data["scenarios"]), partitions=counts, sha256=data["sha256"],
                          excluded_manifest_sha256=data["excluded_manifest_sha256"]), sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
