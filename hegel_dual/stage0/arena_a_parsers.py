"""Frozen Arena A transformations (§1.5A.1 and §1.5F). All dates label targets.

Lag suffixes count back from the target, including the forecast horizon.
Only local files are opened. Splits and sampling never depend on responses.
"""

import csv
import io
import json
from bisect import bisect_right
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from contextlib import ExitStack
from datetime import date, datetime, timedelta
from decimal import Context, Decimal, localcontext
from fractions import Fraction
from hashlib import sha256
from operator import itemgetter
from pathlib import Path
from statistics import median
from zipfile import ZipFile

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

from .k0_admission import ParsedRow, _canonical_id, _number, assign_bundles, resolve_fields
from .k0_catalog import ARENA_A_SOURCES


def _sandia(files, audit):
    modules = {}
    with files["AnonDB.csv"].open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            module = _canonical_id(row["Mod_ID"])
            make, raw_model = row["Make"].strip(), row["Model"].strip()
            model = (f"{_canonical_id(make)}_{_canonical_id(raw_model)}"
                     if make and raw_model else _canonical_id(raw_model or make))
            static = {"Module_ID": module, "Model": model, "Make": row["Make"],
                      "Cell_Wafer_Type": row["Cell_Wafer_Type"]}
            if modules.setdefault(module, static) != static:
                raise ValueError("inconsistent Sandia module identity or static metadata")

    with ZipFile(files["IV.zip"]) as archive:
        curves = {name: _canonical_id(Path(name).name.split("_", 1)[0])
                  for name in sorted(archive.namelist())
                  if name.startswith("IV/") and name.endswith(".csv")}
        if set(curves.values()) != modules.keys():
            raise ValueError("Sandia module inventory mismatch")
        audit["sweeps"] = len(curves)
        models = sorted({m["Model"] for m in modules.values()})
        splits = dict(assign_bundles("1", models))

        def sweep(name):
            with archive.open(name) as member, io.TextIOWrapper(member, encoding="ascii") as text:
                rows = csv.reader(text)
                if next(rows) != ["", "V", "I"]:
                    raise ValueError("unexpected IV columns")
                for _, voltage, current in rows:
                    yield Decimal(voltage), voltage, current

        maxima = {}
        for name, module in curves.items():
            if splits[modules[module]["Model"]] == "Cal":
                peak = max(v for v, _, _ in sweep(name))
                maxima[module] = max(maxima.get(module, peak), peak)
        # Exact even for an even-sized Cal set. All curve maxima survive sampling.
        audit["cal_modules"] = len(maxima)
        knee = Fraction(3, 4) * median(map(Fraction, maxima.values()))
        for name, module in curves.items():
            points = sorted(sweep(name), key=itemgetter(0))  # stable at repeated voltages
            audit["raw_points"] += len(points)
            above = bisect_right(points, knee, key=itemgetter(0))
            keep = set(range(0, len(points), 40))
            keep.update((len(points) - 1, max(0, above - 1), min(above, len(points) - 1)))
            static = modules[module]
            for i in sorted(keep):
                v, voltage, current = points[i]
                _number(voltage)
                _number(current)
                yield ParsedRow({**static, "V": voltage, "I": current}, static["Model"],
                                module, v > knee)


def _recipe_clusters(recipes):
    """Close all L-infinity edges before computing one centroid per component."""
    points = sorted(set(recipes))
    parents = list(range(len(points)))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    tolerance = Fraction(1, 1_000_000)
    start = 0
    for i, point in enumerate(points):
        while point[0] - points[start][0] > tolerance:
            start += 1
        for j in range(start, i):
            if all(abs(point[k] - points[j][k]) <= tolerance for k in range(1, 7)):
                parents[root(i)] = root(j)

    components = defaultdict(list)
    for i, point in enumerate(points):
        components[root(i)].append(point)
    # Multiple curing ages of the same ingredient vector carry no extra weight.
    centers = sorted((tuple(sum(col) / len(group) for col in zip(*group)), group)
                     for group in components.values())
    centroids = sorted({center for center, _ in centers})
    tree = linkage(np.asarray(centroids, dtype=float), method="ward")
    labels = dict(zip(centroids, fcluster(tree, t=24, criterion="maxclust"), strict=True))
    if len(set(labels.values())) != 24:
        raise ValueError("expected 24 Ward clusters")
    return {point: (str(labels[center]), str(i))
            for i, (center, group) in enumerate(centers) for point in group}


def _concrete(files, audit):
    source = next(s for s in ARENA_A_SOURCES if s.rank == "3")
    with files["data.csv"].open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        # The official UCI CSV abbreviates the XLS response heading.
        headers = ["Compressive_Strength" if h.strip().lower() == "concrete compressive strength"
                   else h for h in next(reader)]
        columns = resolve_fields(source, headers)
        rows = []
        for values in reader:
            raw = dict(zip(headers, values, strict=True))
            fields = {aliases[0]: raw[columns[role]] for role, aliases in source.field_aliases}
            recipe = tuple(Fraction(_number(fields[aliases[0]]))
                           for _, aliases in source.field_aliases[:7])
            rows.append((recipe, fields))
    clusters = _recipe_clusters(recipe for recipe, _ in rows)
    for recipe, fields in rows:
        group, unit = clusters[recipe]
        yield ParsedRow(fields, group, unit, _number(fields["Age_days"]) > 28)


_HZ = {"TS1": 1, "TS2": 1, "TS3": 1, "TS4": 1, "VS1": 1,
       "FS1": 10, "FS2": 10, "PS1": 100, "PS2": 100, "PS3": 100,
       "PS4": 100, "PS5": 100, "PS6": 100, "EPS1": 100}


def _hydraulic(files, audit):
    keys = ("cooler", "valve", "pump_leak", "accumulator")
    with ZipFile(files["hydraulic.zip"]) as archive, ExitStack() as stack:
        profile = stack.enter_context(archive.open("profile.txt"))
        channels = [stack.enter_context(archive.open(f"{name}.txt")) for name in _HZ]
        for cycle, (state, *lines) in enumerate(zip(profile, *channels, strict=True)):
            conditions = tuple(map(int, state.split()[:4]))
            cooler, valve, leak, accumulator = conditions
            fields = dict(zip(keys, conditions))
            for (name, hz), line in zip(_HZ.items(), lines, strict=True):
                prefix = line.split(maxsplit=20 * hz)
                if len(prefix) != 20 * hz + 1:
                    raise ValueError("short hydraulic prefix")
                early = np.asarray(prefix[:-1], dtype=float)
                if not np.isfinite(early).all():
                    raise ValueError("nonfinite hydraulic prefix")
                fields[f"{name}_mean"] = float(early.mean())
                fields[f"{name}_std"] = float(early.std())
                if name == "TS1":
                    # The unparsed suffix begins at second 20.
                    suffix = prefix[-1].split()
                    if len(suffix) != 40:
                        raise ValueError("expected 60 TS1 samples")
                    fields["TS1"] = str(sum(_number(s.decode()) for s in suffix[30:]) / 10)
            degraded = cooler < 100 or valve < 100 or leak > 0 or accumulator < 130
            yield ParsedRow(fields, json.dumps(conditions), str(cycle), degraded)


def _gas(files, audit):
    with ZipFile(files["gas_drift.zip"]) as archive:
        for batch in range(1, 11):
            with archive.open(f"batch{batch}.dat") as stream:
                for i, line in enumerate(stream):
                    label, *tokens = line.decode("ascii").split()
                    gas, concentration = label.split(";")
                    fields = {"Batch": batch, "gas_class": gas, "concentration": concentration}
                    if len(tokens) != 128:
                        raise ValueError("expected 128 gas features")
                    for index in range(1, 129, 8):
                        key, value = tokens[index - 1].split(":")
                        if key != str(index):
                            raise ValueError("unexpected gas sensor index")
                        _number(value)
                        fields["S1_f1" if index == 1 else f"f{index}"] = value
                    yield ParsedRow(fields, str(batch), f"b{batch}_{i}", batch >= 7)


def _fan(files, audit):
    records = defaultdict(list)
    axes = ("x", "y", "z")
    with ZipFile(files["accelerometer.zip"]) as archive, archive.open("accelerometer (1).csv") as f:
        with io.TextIOWrapper(f, encoding="ascii", newline="") as stream:
            for row in csv.DictReader(stream):
                key = int(row["wconfid"]), int(row["pctid"])
                records[key].append(tuple(_number(row[k]) for k in axes))
    for (config, speed), samples in sorted(records.items()):
        audit["input_samples"] += len(samples)
        for start in range(0, len(samples), 100):
            window = samples[start:start + 100]
            if len(window) < 50:
                audit["discarded_samples"] += len(window)
                break
            # Form the magnitude from the unrounded sum of squares, before sqrt.
            with localcontext(Context(prec=50)):
                squares = [sum(v * v for v in col) for col in zip(*window)]
                fields = {axis: str((square / len(window)).sqrt())
                          for axis, square in zip(axes, squares)}
                fields.update(wconfid=config, pctid=speed,
                              rms_mag=str((sum(squares) / len(window)).sqrt()))
            yield ParsedRow(fields, json.dumps([config, speed]), f"{config}_{speed}", speed >= 75)


_WEATHER = ("PM2.5", "TEMP", "PRES", "DEWP", "RAIN", "WSPM")
_MISSING = {"", "NA", "NaN", "nan"}
_DAY = timedelta(days=1)


def _station_rows(archive, name, station, cluster, audit):
    hourly = {}
    with archive.open(name) as member, io.TextIOWrapper(member, encoding="ascii") as text:
        reader = csv.reader(text)
        header = next(reader)
        clock = itemgetter(*(header.index(k) for k in ("year", "month", "day", "hour")))
        features = itemgetter(*(header.index(k) for k in _WEATHER))
        identity = header.index("station")
        for row in reader:
            stamp = datetime(*map(int, clock(row)))
            if row[identity] != station or stamp in hourly:
                raise ValueError("inconsistent station or duplicate hour")
            if 2013 <= stamp.year <= 2016:
                hourly[stamp] = features(row)

    lags = [(h, timedelta(hours=h)) for h in range(24, 48)]
    names = [f"{field}_lag_{h}h" for h, _ in lags for field in _WEATHER]
    for stamp in sorted(hourly):
        if stamp.hour or (stamp - lags[-1][1]).year != stamp.year:
            continue
        target = hourly[stamp][0]
        history = [hourly.get(stamp - delta) for _, delta in lags]
        if target in _MISSING or None in history:
            audit["missing_target_or_history"] += 1
            continue
        values = [v for obs in history for v in obs]
        if any(v in _MISSING for v in values):
            audit["missing_target_or_history"] += 1
            continue
        fields = dict(zip(names, values, strict=True))
        fields.update(Station=station, Station_Cluster=cluster, Year=stamp.year,
                      Month=stamp.month, Day=stamp.day, Hour=0)
        fields["PM2.5"] = target
        group = f"{cluster}:{stamp.year}"
        yield ParsedRow(fields, group, station, stamp.month in (11, 12, 1, 2),
                        parent_group_id=group)


def _beijing(files, audit):
    with ZipFile(files["beijing_aq.zip"]) as outer:
        nested = outer.read("PRSA2017_Data_20130301-20170228.zip")
    with ZipFile(io.BytesIO(nested)) as archive:
        stations = sorted((Path(name).stem.split("_")[2], name) for name in archive.namelist()
                          if Path(name).match("PRSA_Data_*.csv"))
        if len(stations) != 12 or len({s for s, _ in stations}) != 12:
            raise ValueError("expected twelve distinct stations")
        for i, (station, name) in enumerate(stations):
            yield from _station_rows(archive, name, station, i // 4, audit)


def _quartiles(rank, ids):
    """Rotate space only. Time always advances from quartile 0 through 3."""
    ordered = sorted(set(ids), key=int)
    n = len(ordered)
    if n < 4:
        raise ValueError("insufficient spatial groups")
    offset = int.from_bytes(sha256(rank.encode()).digest(), "big") % n
    return {key: i * 4 // n for i, key in enumerate(ordered[offset:] + ordered[:offset])}


# The dated land-cover series contributes only its gauge inventory. Hydrometry
# includes full-record flow summaries, so take only the station type.
CAMELS_ATTRIBUTES = {
    "climatic": ("aridity",),
    "humaninfluence": ("num_reservoir",),
    "hydrogeology": ("no_gw_perc",),
    "hydrometry": ("station_type",),
    "landcover": (),
    "soil": ("sand_perc",),
    "topographic": ("area", "elev_mean", "dpsbar"),
}
_HYDROMET = ("precipitation_cehgear", "pet_chess", "temperature_chess", "discharge_spec")


def _landscape(files, gauges):
    static = {gauge: {} for gauge in gauges}
    for name, columns in CAMELS_ATTRIBUTES.items():
        path = files[f"camels_gb_v2_{name}_attributes.csv"]
        with path.open(encoding="utf-8-sig", newline="") as stream:
            seen = set()
            for row in csv.DictReader(stream):
                gauge = _canonical_id(row["gauge_id"])
                if gauge in seen:
                    raise ValueError("duplicate gauge")
                seen.add(gauge)
                static[gauge].update({k: row[k] for k in columns})
            if seen != static.keys():
                raise ValueError("incomplete gauge inventory")
    return static


def _camels(files, audit):
    daily = {}
    for name, path in files.items():
        if name.startswith("camels_gb_v2_hydromet_daily_timeseries_"):
            gauge = str(int(name.split("_")[-2]))
            if gauge in daily:
                raise ValueError("duplicate daily series")
            daily[gauge] = path
    static = _landscape(files, daily)
    audit["input_gauges"] = len(daily)
    regions = {g: str(int(g) // 1000) for g in daily}
    blocks = _quartiles("8", regions.values())
    for gauge in sorted(daily, key=int):
        region = regions[gauge]
        start = 1980 + blocks[region] * 10
        first, stop = date(start, 10, 1), date(start + 10, 10, 1)
        # One series at a time. Decode only the two rows at each fixed offset.
        lines = daily[gauge].read_bytes().splitlines()
        header = lines[0].decode("ascii").split(",")
        if header[0] != "date":
            raise ValueError("expected daily ISO dates")
        indices = [header.index(k) for k in _HYDROMET]
        initial = date.fromisoformat(lines[1][:10].decode("ascii"))
        for delta in range(0, (stop - first).days - 1, 7):
            origin = first + timedelta(days=delta)
            target = origin + _DAY
            i = (origin - initial).days + 1
            if i < 1 or i + 1 >= len(lines):
                continue
            previous = lines[i].decode("ascii").split(",")
            current = lines[i + 1].decode("ascii").split(",")
            if previous[0] != origin.isoformat() or current[0] != target.isoformat():
                raise ValueError("misaligned daily hydrometeorology")
            lag = [previous[j] for j in indices]
            discharge = current[indices[-1]]
            if discharge in _MISSING or any(v in _MISSING for v in lag):
                audit["missing_target_or_history"] += 1
                continue
            for v in (*lag, discharge):
                _number(v)
            fields = {**static[gauge], "Catchment_ID": gauge, "Date": current[0],
                      "Hydrometric_Drainage_Region": region, "discharge_spec": discharge}
            fields.update({f"{k}_lag_1d": v for k, v in zip(_HYDROMET, lag)})
            yield ParsedRow(fields, region, gauge, target.month in (11, 12, 1, 2, 3))


def _dst(day):
    # Last Sunday in March or October in mainland Portugal.
    return day.month in (3, 10) and day.weekday() == 6 and day.day >= 25


def _daily_peaks(stream, width):
    """Stream 96 interval ends per local day, including the following midnight."""
    block = []
    quarter = timedelta(minutes=15)
    last_day = None
    for line in stream:
        stamp, *loads = line.rstrip().replace(",", ".").split(";")
        end = datetime.fromisoformat(stamp.strip('"'))
        if not block:
            midnight = end - quarter
            day = midnight.date()
            if midnight.time() != datetime.min.time() or (last_day and day <= last_day):
                raise ValueError("misaligned electricity day")
        if end != midnight + (len(block) + 1) * quarter or len(loads) != width:
            raise ValueError("misaligned electricity interval")
        block.append(loads)
        if len(block) == 96:
            yield day, [max(map(Decimal, column)) for column in zip(*block)]
            last_day = day
            block.clear()
    if block:
        raise ValueError("incomplete electricity day")


def _electricity(files, audit):
    years = _quartiles("R1", range(16))
    with ZipFile(files["electricity.zip"]) as archive, archive.open("LD2011_2014.txt") as member:
        with io.TextIOWrapper(member, encoding="ascii") as stream:
            clients = next(csv.reader([next(stream)], delimiter=";"))[1:]
            if len(clients) < 16 or len(set(clients)) != len(clients):
                raise ValueError("expected distinct clients")
            clusters = {client: i % 16 for i, client in enumerate(sorted(clients))}
            audit["input_clients"] = len(clients)
            active = set()
            previous_day = previous = None
            for day, peaks in _daily_peaks(stream, len(clients)):
                audit["input_days"] += 1
                if _dst(day):
                    audit["excluded_dst_days"] += 1
                    previous_day = None
                    continue
                contiguous = previous_day == day - _DAY and previous_day.year == day.year
                for i, client in enumerate(clients):
                    cluster = clusters[client]
                    assigned = day.year == 2011 + years[cluster]
                    if client not in active:
                        if peaks[i] != 0:
                            active.add(client)
                        if assigned:
                            audit["through_activation"] += 1
                        continue
                    if not assigned or not contiguous:
                        continue
                    fields = {"Client_ID": client, "Client_Cluster": cluster,
                              "Timestamp": f"{day} 00:00:00", "Load_kW": str(peaks[i]),
                              "Load_kW_lag_1d": str(previous[i])}
                    yield ParsedRow(fields, f"cluster_{cluster}", client,
                                    day.month in (6, 7, 8, 12, 1, 2))
                previous_day, previous = day, peaks


_PARSERS = {"1": _sandia, "3": _concrete, "4": _hydraulic, "5": _gas, "6": _fan,
            "7": _beijing, "8": _camels, "R1": _electricity}


def parse_arena_a(
    rank: str, assets: Mapping[str, Path], *, audit: Counter | None = None,
) -> dict[str, Iterable[ParsedRow]]:
    """Produce a single canonical table from the screened URL-to-file mapping."""
    files = {path.name: path for path in assets.values()}
    if len(files) != len(assets) or rank not in _PARSERS:
        raise ValueError("ambiguous asset names or unsupported source")
    return {"measurements": _PARSERS[rank](files, Counter() if audit is None else audit)}
