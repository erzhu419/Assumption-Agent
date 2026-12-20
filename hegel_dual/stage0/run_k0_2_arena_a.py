"""Offline K0-2 Arena A screening. Use --log-path with a copy for rehearsals."""

import argparse
import fcntl
import io
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

from . import arena_a_parsers, k0_admission, k0_catalog
from .k0_admission import (
    AssetHashes, _file_digest, asset_hashes, assign_outer_folds, screen_arena_a,
)
from .k0_catalog import (
    ARENA_A_SOURCES, AdmissionCode, AppendOnlyAdmissionLog, select_arena_a,
)


ROOT = Path("workflow/stage0_k0/raw_cache/arena_a")
LOG = AppendOnlyAdmissionLog().path
OUTPUT = LOG.with_name("k0_2_arena_a_screening.json")
SELECTED = ("1", "3", "4", "5", "6", "7", "8", "R1")
_UCI = "https://archive.ics.uci.edu/static/public/"
_COMPONENTS = {
    "3": ("03_concrete/data.csv", "165/data.csv"),
    "4": ("04_hydraulic/hydraulic.zip", "447/condition+monitoring+of+hydraulic+systems.zip"),
    "5": ("05_gas_drift/gas_drift.zip",
          "270/gas+sensor+array+drift+dataset+at+different+concentrations.zip"),
    "6": ("06_fan_accel/accelerometer.zip", "846/accelerometer.zip"),
    "7": ("07_beijing_aq/beijing_aq.zip", "501/beijing+multi+site+air+quality+data.zip"),
    "R1": ("R1_electricity/electricity.zip", "321/electricityloaddiagrams20112014.zip"),
}


def _assets(rank):
    """The original acquisition URLs are receipt keys only."""
    if rank == "1":
        return {f"https://data.openei.org/files/8378/{name}": ROOT / "01_sandia" / name
                for name in ("AnonDB.csv", "IV.zip")}
    if rank == "2":
        url = ("https://digitalcommons.lib.uconn.edu/cgi/viewcontent.cgi?"
               "filename=3&article=1000&context=reil_datasets&type=additional")
        return {url: ROOT / "02_uconn" / "CyclingParameters.csv"}
    if rank == "8":
        base = "https://catalogue.ceh.ac.uk/datastore/eidchub/9a46d428-958f-4ac1-86eb-94eee70c0955"
        root = ROOT / "08_camels_gb_v2"
        daily = sorted((root / "daily").glob("camels_gb_v2_hydromet_daily_timeseries_*.csv"))
        if len(daily) != 671:
            raise ValueError("incomplete CAMELS daily inventory")
        assets = {f"{base}/Catchment_Timeseries/hydro-meteorological/daily/{p.name}": p
                  for p in daily}
        for part in arena_a_parsers.CAMELS_ATTRIBUTES:
            name = f"camels_gb_v2_{part}_attributes.csv"
            assets[f"{base}/Catchment_Attributes/{name}"] = root / "attributes" / name
        return assets
    local, remote = _COMPONENTS[rank]
    return {_UCI + remote: ROOT / local}


def _receipts(log_path, source, assets):
    """Check source, version, URL, length and digest before parsing any bytes."""
    missing = source.rank == "2"
    code = AdmissionCode.REJ_UNAVAILABLE if missing else AdmissionCode.FETCH_OK
    matches = {}
    with log_path.open(encoding="utf-8") as stream:
        fcntl.flock(stream, fcntl.LOCK_SH)
        for line in stream:
            record = json.loads(line)
            url = record["url"]
            if (record["source"] != source.name or record["tag"] != source.version
                    or url not in assets):
                continue
            if missing and record["code"] == AdmissionCode.FETCH_OK:
                raise ValueError("conflicting UConn acquisition")
            if record["code"] == code:
                matches.setdefault(url, []).append(record)
    verified = {}
    for url, path in assets.items():
        if missing and path.exists():
            raise ValueError("unexpected local UConn asset")
        size = None if missing else path.stat().st_size
        digest = None if missing else _file_digest(path)
        for record in matches.get(url, ()):
            if (record["sha256"] == digest and record["bytes"] == size
                    and type(record["bytes"]) is type(size)):
                verified[url] = record
                break
        else:
            raise ValueError(f"missing matching {code.value} for {source.name} {url}")
    return verified


def _inventory(assets, receipts, hashes):
    inventory = {url: {"path": str(path), "receipt": receipts[url], "members": {}}
                 for url, path in assets.items()}
    for url, name, digest in hashes.members:
        inventory[url]["members"][name] = digest
    return list(inventory.values())


def _nested_hashes(path):
    with ZipFile(path) as outer:
        data = outer.read("PRSA2017_Data_20130301-20170228.zip")
    with ZipFile(io.BytesIO(data)) as inner:
        return {name: sha256(inner.read(name)).hexdigest() for name in sorted(inner.namelist())
                if Path(name).match("PRSA_Data_*.csv")}


def _summarize(rank, rows, bundles):
    labels = dict(bundles)
    counts = Counter(labels.values())
    splits = {label: dict(groups=counts[label], rows=0, core=0, challenge=0)
              for label in ("Cal", "D1", "D2", "Eval")}
    units = set()
    for row in rows:
        units.add(row.unit_id)
        bucket = splits[labels[row.group_id]]
        bucket["rows"] += 1
        bucket["challenge" if row.challenge else "core"] += 1
        f = row.fields
        if rank == "5":
            stamp = f["Batch"]
        elif rank == "7":
            stamp = f'{f["Year"]}-{f["Month"]:02}-{f["Day"]:02}'
        elif rank == "8":
            stamp = f["Date"]
        elif rank == "R1":
            stamp = f["Timestamp"][:10]
        else:
            continue
        bucket["first"] = min(stamp, bucket.get("first", stamp))
        bucket["last"] = max(stamp, bucket.get("last", stamp))
    return dict(rows=len(rows), groups=len(labels), units=len(units), bundles=labels,
                core=sum(s["core"] for s in splits.values()),
                challenge=sum(s["challenge"] for s in splits.values()), splits=splits)


def _screen(source, assets, receipts, log):
    rank = source.rank
    audit = Counter()
    detail = dict(name=source.name, version=source.version, license=source.license,
                  primary_response=source.primary_response, grouping_key=source.grouping_key,
                  challenge_regime=source.challenge_regime, exclusions=source.mandatory_exclusions)
    if rank == "2":
        # The existing rejection was authenticated before reaching the gate.
        # Its absent local component produces a fresh, bound rejection receipt.
        expected = AssetHashes((), (), ())
        tables = {}
    else:
        start = perf_counter()
        parsed = arena_a_parsers.parse_arena_a(rank, assets, audit=audit)
        # Keep one project's canonical rows for hash replay. This also avoids
        # parsing the 15-minute archive twice or retaining its raw matrix.
        tables = {name: tuple(rows) for name, rows in parsed.items()}
        detail["parse_seconds"] = perf_counter() - start
        start = perf_counter()
        expected = asset_hashes(assets, tables)
        detail["hash_seconds"] = perf_counter() - start
        if any(receipts[url]["sha256"] != digest for url, digest in expected.raw):
            raise ValueError(f"asset changed during parsing of {rank}")
        manifest = json.dumps(expected.raw, separators=(",", ":")).encode()
        detail.update(table_sha256=dict(expected.tables)["measurements"], audit=audit,
                      raw_set_sha256=sha256(manifest).hexdigest())
        if rank == "7":
            detail["station_members"] = _nested_hashes(next(iter(assets.values())))
    detail.update(assets=_inventory(assets, receipts, expected), member_count=len(expected.members))
    start = perf_counter()
    result = screen_arena_a(source, assets, license_id=source.license, measured=True,
                            expected=expected, parse=lambda _: tables, log=log)
    detail.update(code=result.code.value, screen_seconds=perf_counter() - start)
    if result.code == AdmissionCode.ELIG_PASS:
        rows = tables["measurements"]
        detail["columns"] = list(rows[0].fields)
        detail.update(_summarize(rank, rows, result.bundles))
    return result, detail


def run(log_path=LOG):
    start = perf_counter()
    log = AppendOnlyAdmissionLog(log_path)
    # Fail before any durable writes if a component or its acquisition is missing.
    inputs = {}
    for source in ARENA_A_SOURCES:
        before = perf_counter()
        assets = _assets(source.rank)
        receipts = _receipts(log_path, source, assets)
        inputs[source.rank] = assets, receipts, perf_counter() - before
        if source.rank == "R1":
            break
    details = {}

    def screen(source):
        before = perf_counter()
        assets, receipts, preflight = inputs[source.rank]
        result, detail = _screen(source, assets, receipts, log)
        detail.update(preflight_seconds=preflight, seconds=perf_counter() - before + preflight)
        details[source.rank] = detail
        print(f"{source.rank} {source.name} {result.code.value} {detail['seconds']:.3f}s", flush=True)
        required = AdmissionCode.REJ_UNAVAILABLE if source.rank == "2" else AdmissionCode.ELIG_PASS
        if result.code != required:
            raise RuntimeError(f"unexpected decision for {source.rank} {result.code.value}")
        return result

    roster = select_arena_a(screen)
    selected = tuple(s.rank for s in roster.selected)
    if roster.status != "PASS" or roster.verified is not True or selected != SELECTED:
        raise RuntimeError("incomplete or unverified Arena A roster")
    folds = assign_outer_folds(roster)
    if len(folds) != 8 or set(folds) != set(SELECTED):
        raise RuntimeError("invalid outer folds")
    for source, records in zip(roster.selected, roster.receipts, strict=True):
        stamps = {record.url: record.timestamp for record in records}
        for asset in details[source.rank]["assets"]:
            asset["screened_at"] = stamps[asset["receipt"]["url"]]
    return dict(status=roster.status, verified=roster.verified, code=roster.code.value,
                selected=selected, attempts=[(s.rank, code.value) for s, code in roster.attempts],
                folds=folds, sources=details, log_path=str(log_path),
                parser_sha256=_file_digest(Path(arena_a_parsers.__file__)),
                admission_sha256=_file_digest(Path(k0_admission.__file__)),
                catalog_sha256=_file_digest(Path(k0_catalog.__file__)),
                runner_sha256=_file_digest(Path(__file__)), seconds=perf_counter() - start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-path", type=Path, default=LOG,
                        help="Append to a scratch copy containing the acquisition receipts")
    args = parser.parse_args()
    report = run(args.log_path)
    output = (OUTPUT if args.log_path.resolve() == LOG.resolve()
              else args.log_path.with_suffix(".screening.json"))
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                      encoding="utf-8")
    print(f"{report['status']} verified={report['verified']} selected={report['selected']} "
          f"folds={report['folds']} {report['seconds']:.3f}s {output}")


if __name__ == "__main__":
    main()
