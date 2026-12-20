"""Synthetic offline fixtures replayed through the actual K0 Arena A gate."""

import json
from datetime import date, datetime, timedelta
from decimal import Decimal
from functools import partial
from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile

import pytest

from hegel_dual.stage0.arena_a_parsers import parse_arena_a
from hegel_dual.stage0.k0_admission import asset_hashes, screen_arena_a
from hegel_dual.stage0.k0_catalog import ARENA_A_SOURCES, AdmissionCode, AppendOnlyAdmissionLog


SPLITS = ("Cal", "D1", "D2", "Eval")


def _screen(tmp_path, rank, *paths):
    source = next(s for s in ARENA_A_SOURCES if s.rank == rank)
    assets = {p.as_uri(): p for p in paths}
    parse = partial(parse_arena_a, rank)
    (name, records), = parse(assets).items()
    rows = list(records)
    expected = asset_hashes(assets, {name: rows})
    log = AppendOnlyAdmissionLog(tmp_path / "receipts.jsonl")
    for url, digest in expected.raw:
        log.append(source.name, url, digest, assets[url].stat().st_size,
                   AdmissionCode.FETCH_OK, tag=source.version)
    result = screen_arena_a(source, assets, license_id=source.license, measured=True,
                            expected=expected, parse=parse, log=log)
    assert result.code == AdmissionCode.ELIG_PASS
    return rows, dict(result.bundles)


def test_runner_requires_matching_acquisition_or_unavailability(tmp_path):
    from hegel_dual.stage0.run_k0_2_arena_a import _receipts

    source, unavailable = ARENA_A_SOURCES[:2]
    path, absent = tmp_path / "AnonDB.csv", tmp_path / "unavailable"
    path.write_bytes(b"fixture")
    digest, size = sha256(path.read_bytes()).hexdigest(), path.stat().st_size
    log = AppendOnlyAdmissionLog(tmp_path / "receipts.jsonl")
    assets = {path.as_uri(): path}
    for name, tag, length in (("other", source.version, size), (source.name, "other", size),
                              (source.name, source.version, size + 1)):
        log.append(name, path.as_uri(), digest, length, AdmissionCode.FETCH_OK, tag=tag)
        with pytest.raises(ValueError):
            _receipts(log.path, source, assets)
    log.append(source.name, path.as_uri(), digest, size, AdmissionCode.FETCH_OK, tag=source.version)
    assert _receipts(log.path, source, assets).keys() == assets.keys()
    path.write_bytes(b"changed")  # Same byte count, different SHA-256.
    with pytest.raises(ValueError):
        _receipts(log.path, source, assets)
    assets = {absent.as_uri(): absent}
    with pytest.raises(ValueError):
        _receipts(log.path, unavailable, assets)
    log.append(unavailable.name, absent.as_uri(), None, None, AdmissionCode.REJ_UNAVAILABLE,
               tag=unavailable.version)
    assert _receipts(log.path, unavailable, assets).keys() == assets.keys()
    log.append(unavailable.name, absent.as_uri(), digest, size, AdmissionCode.FETCH_OK,
               tag=unavailable.version)
    with pytest.raises(ValueError):
        _receipts(log.path, unavailable, assets)


def test_sandia_repeated_module_cal_maxima_and_exact_knee(tmp_path):
    db, archive = tmp_path / "AnonDB.csv", tmp_path / "IV.zip"
    metadata = ["Mod_ID,Make,Model,Cell_Wafer_Type,Isc_(A),Voc_(V),FF_(percent),IVPath\n"]
    # Models 3_1 and 7_1 are Cal under assign_bundles("1", ["8", "1_1".."7_1"]).
    # Using Model=1 across different Makes also confirms composite Make_Model isolation.
    above = "4.500000000000000000000000001"
    with ZipFile(archive, "w") as curves:
        for i in range(1, 10):
            make = 3 if i == 9 else i
            member = f"IV/{10000 + make}_{make}_1_010{i}2020.csv"
            label = "" if make == 8 else "1"
            metadata.append(f"{10000 + make},{make},{label},mono,901,902,903,./{member}\n")
            upper = {3: "4", 7: "8", 9: "2"}.get(i, above)
            lower = "0" if make in (3, 7) else "4.5"
            points = [upper, lower]
            if i == 1:
                points = ["10", *points] + [f"0.{j:02}" for j in reversed(range(88))]
            data = "".join(f"{j},{v},1.2300\n" for j, v in enumerate(points))
            curves.writestr(member, ",V,I\n" + data)
    db.write_text("".join(metadata))
    rows, splits = _screen(tmp_path, "1", db, archive)
    assert splits["3_1"] == "Cal" and splits["7_1"] == "Cal" and len(splits) == 8
    assert [r.fields["V"] for r in rows if r.unit_id == "10001"] == [
        "0.00", "0.40", "0.80", "4.5", above, "10"]
    assert {r.group_id for r in rows if r.unit_id == "10003"} == {"3_1"}
    assert {str(r.fields["V"]) for r in rows if r.challenge} == {"8", "10", above}
    assert all(str(r.fields["I"]) == "1.2300" for r in rows if r.challenge)
    assert not {"Isc_(A)", "Voc_(V)", "FF_(percent)"} & rows[0].fields.keys()
    db.write_text("".join(metadata).replace("10003,3,1,", "10003,3,2,", 1))
    with pytest.raises(ValueError):
        list(next(iter(parse_arena_a("1", {"db": db, "iv": archive}).values())))


def test_concrete_transitive_decimal_closure_before_ward(tmp_path):
    path = tmp_path / "data.csv"
    header = ("Cement,Blast Furnace Slag,Fly Ash,Water,Superplasticizer,Coarse Aggregate,"
              "Fine Aggregate,Age,Concrete compressive strength\n")
    # The first and third recipes only connect through the second.
    cement = ["1", "1.000001", "1.000002", "1.00000300000000000000001", "1"]
    cement.extend(str(i * i) for i in range(2, 31))
    data = [f"{value},2,3,4,5,6,7,{28 + i},{1000 + i}\n" for i, value in enumerate(cement)]
    path.write_text(header + "".join(data))
    rows, splits = _screen(tmp_path, "3", path)
    assert len(rows) == len(cement) and len(splits) == 24
    assert len({(rows[i].group_id, rows[i].unit_id) for i in (0, 1, 2, 4)}) == 1
    assert rows[3].unit_id != rows[2].unit_id
    assert not rows[0].challenge and rows[1].challenge
    path.write_text(header + "".join(line.rsplit(",", 1)[0] + ",0\n" for line in reversed(data)))
    replay, _ = _screen(tmp_path, "3", path)
    assert [(r.group_id, r.unit_id) for r in rows] == [(r.group_id, r.unit_id) for r in reversed(replay)]


def test_hydraulic_prefix_in_seconds_and_late_ts1_only(tmp_path):
    path = tmp_path / "hydraulic.zip"
    channels = "TS1 TS2 TS3 TS4 PS1 PS2 PS3 PS4 PS5 PS6 FS1 FS2 VS1 EPS1".split()
    with ZipFile(path, "w") as archive:
        archive.writestr("profile.txt", "".join(f"{100-i}\t100\t0\t130\t0\n" for i in range(8)))
        for channel in channels:
            hz = 100 if channel.startswith(("PS", "EPS")) else 10 if channel.startswith("FS") else 1
            tail = list(map(str, range(11, 21))) if channel == "TS1" else ["900"] * (10 * hz)
            samples = ["1"] * (10 * hz) + ["3"] * (10 * hz) + ["800"] * (30 * hz) + tail
            archive.writestr(f"{channel}.txt", ("\t".join(samples) + "\n") * 8)
        for excluded in ("CE", "CP", "SE"):
            archive.writestr(f"{excluded}.txt", "invalid")
    rows, _ = _screen(tmp_path, "4", path)
    assert len(rows) == len({r.unit_id for r in rows}) == 8
    assert json.loads(rows[0].group_id) == [100, 100, 0, 130]
    assert not rows[0].challenge and all(r.challenge for r in rows[1:])
    fields = rows[0].fields
    assert Decimal(fields["TS1"]) == Decimal("15.5")
    assert set(fields) == {"cooler", "valve", "pump_leak", "accumulator", "TS1"} | {
        f"{c}_{s}" for c in channels for s in ("mean", "std")}
    for c in channels:
        assert float(fields[f"{c}_mean"]) == 2 and float(fields[f"{c}_std"]) == 1


def test_gas_batch_order_and_steady_state_allowlist(tmp_path):
    path = tmp_path / "gas_drift.zip"
    with ZipFile(path, "w") as archive:
        for batch in range(10, 0, -1):
            features = " ".join(f"{i}:{100 * i + batch}" for i in range(1, 129))
            archive.writestr(f"batch{batch}.dat", f"2;30.000000 {features}\n")
    rows, splits = _screen(tmp_path, "5", path)
    assert [r.group_id for r in rows] == list(map(str, range(1, 11)))
    assert [splits[r.group_id] for r in rows] == [SPLITS[i * 4 // 10] for i in range(10)]
    assert [r.challenge for r in rows] == [False] * 6 + [True] * 4
    other = range(9, 122, 8)
    for i, row in enumerate(rows, 1):
        fields = row.fields
        assert set(fields) == {"Batch", "S1_f1", "gas_class", "concentration"} | {f"f{j}" for j in other}
        assert int(fields["S1_f1"]) == 100 + i
        assert all(int(fields[f"f{j}"]) == 100 * j + i for j in other)


def test_fan_component_rms_and_complete_record_grouping(tmp_path):
    path = tmp_path / "accelerometer.zip"
    with ZipFile(path, "w") as archive:
        data = ["wconfid,pctid,x,y,z\n"]
        for speed in range(20, 101, 5):
            data.append((f"1,{speed},6,-8,24\n" + f"1,{speed},0,0,0\n" * 3) * 25)
            data.append(f"1,{speed},0,0,1\n" * 100)
            data.append(f"1,{speed},0,0,7\n" * (49 if speed < 75 else 50))
        archive.writestr("accelerometer (1).csv", "".join(data))
    rows, splits = _screen(tmp_path, "6", path)
    assert len(splits) == 17
    for speed in range(20, 101, 5):
        run = [r for r in rows if r.unit_id == f"1_{speed}"]
        assert {r.group_id for r in run} == {json.dumps([1, speed])}
        assert all(r.challenge == (speed >= 75) for r in run)
        assert [float(run[0].fields[c]) for c in "xyz"] == [3, 4, 12]
        assert [float(r.fields["rms_mag"]) for r in run] == ([13, 1, 7] if speed >= 75 else [13, 1])


def test_beijing_only_causal_complete_station_days_in_cluster_years(tmp_path):
    path, nested = tmp_path / "beijing_aq.zip", BytesIO()
    with ZipFile(nested, "w") as archive:
        for i in reversed(range(12)):
            station = f"S{i:02}"
            lines = ["No,year,month,day,hour,PM2.5,PM10,SO2,NO2,CO,O3,"
                     "TEMP,PRES,DEWP,RAIN,wd,WSPM,station\n"]
            for year in range(2013, 2018):
                # Only the forecast targeting hour 48 is valid. Hours 72
                # and 96 lack history, and the target at 120 is missing.
                month = 5 if year % 2 else 12
                for h in range(121):
                    pm = "NA" if h in (30, 120) else i * 1000 + h
                    temp = "NA" if h == 65 else 100 + h
                    lines.append(f"{h},{year},{month},{1+h//24},{h%24},{pm},901,902,903,904,905,"
                                 f"{temp},2,3,4,N,5,{station}\n")
            archive.writestr(f"PRSA_Data_20130301-20170228/PRSA_Data_{station}_20130301-20170228.csv",
                             "".join(lines))
    with ZipFile(path, "w") as archive:
        archive.writestr("data.csv", "invalid")
        archive.writestr("test.csv", "invalid")
        archive.writestr("PRSA2017_Data_20130301-20170228.zip", nested.getvalue())
    rows, splits = _screen(tmp_path, "7", path)
    assert len(rows) == 48 and len(splits) == 12
    for r in rows:
        fields = r.fields
        i, year = int(fields["Station"][1:]), int(fields["Year"])
        assert int(fields["Station_Cluster"]) == i // 4
        assert r.group_id == r.parent_group_id == f"{i // 4}:{year}"
        assert r.unit_id == fields["Station"] and splits[r.group_id] == SPLITS[year - 2013]
        assert (int(fields["Day"]), int(fields["Hour"])) == (3, 0)
        assert int(fields["PM2.5"]) == 1000 * i + 48
        assert not any(k.startswith(("PM10", "SO2", "NO2", "CO", "O3")) for k in fields)
        for lag in range(24, 48):
            assert int(fields[f"PM2.5_lag_{lag}h"]) == 1000 * i + 48 - lag
            assert int(fields[f"TEMP_lag_{lag}h"]) == 100 + 48 - lag


def test_camels_nested_gauges_weekly_stride_and_disjoint_water_years(tmp_path):
    attributes, daily = tmp_path / "attributes", tmp_path / "daily"
    attributes.mkdir()
    daily.mkdir()
    gauges = [1001, 1002, 2001, 3001, 4001, 5001, 6001, 7001, 8001]
    for name, columns in {
        "topographic": "area,elev_mean,dpsbar", "climatic": "aridity", "soil": "sand_perc",
        "humaninfluence": "num_reservoir", "hydrogeology": "no_gw_perc",
        "hydrometry": "station_type,max_daily_flow,q95,q_mean,baseflow_index",
        "landcover": "urban_perc_2022",
    }.items():
        path = attributes / f"camels_gb_v2_{name}_attributes.csv"
        entries = [str(g) + f",{g}" * len(columns.split(",")) for g in gauges]
        path.write_text(f"gauge_id,{columns}\n" + "\n".join(entries) + "\n")
    data = ["date,precipitation_cehgear,precipitation_haduk,pet_chess,peti_chess,pet_hydrope,"
            "peti_hydrope,temperature_chess,temperature_haduk,discharge_spec,discharge_vol\n"]
    day = date(1970, 10, 1)
    while day < date(2022, 10, 1):
        flow = "NaN" if day.month == 1 else day.toordinal()
        data.append(f"{day},{day.day},2,3,4,5,6,7,8,{flow},9\n")
        day += timedelta(days=1)
    content = "".join(data)
    for gauge in gauges:
        path = daily / f"camels_gb_v2_hydromet_daily_timeseries_{gauge}_19701001-20220930.csv"
        path.write_text(content)
    rows, splits = _screen(tmp_path, "8", *sorted(tmp_path.glob("*/*.csv")))
    # SHA-256("8") modulo 8 rotates regions 1..8 by three positions.
    assert splits == {region: SPLITS[i // 2] for i, region in enumerate("45678123")}
    assert {r.unit_id for r in rows} == set(map(str, gauges))
    excluded = {"max_daily_flow", "q95", "q_mean", "baseflow_index", "urban_perc_2022", "discharge_vol"}
    assert excluded.isdisjoint(rows[0].fields)
    for r in rows:
        fields = r.fields
        day = date.fromisoformat(fields["Date"])
        start = 1980 + 10 * SPLITS.index(splits[r.group_id])
        assert date(start, 10, 1) < day < date(start + 10, 10, 1)
        assert (day - date(start, 10, 2)).days % 7 == 0 and day.month != 1
        assert r.group_id == str(int(r.unit_id) // 1000)
        assert int(fields["area"]) == int(r.unit_id)
        assert int(fields["discharge_spec"]) == day.toordinal()
        assert int(fields["discharge_spec_lag_1d"]) == day.toordinal() - 1
        assert int(fields["precipitation_cehgear_lag_1d"]) == (day - timedelta(days=1)).day


def test_electricity_interval_end_peaks_activation_and_dst(tmp_path):
    path = tmp_path / "electricity.zip"
    clients = [f"MT_{i:03}" for i in range(1, 33)]
    lines = ['"";' + ";".join(f'"{c}"' for c in clients) + "\n"]
    transitions = set()
    for year in range(2011, 2015):
        days = [date(year, 1, d) for d in range(1, 5)]
        for month in (3, 10):
            week = [date(year, month, d) for d in range(25, 32)]
            sunday = next(d for d in week if d.weekday() == 6)
            transitions.add(sunday)
            days.extend(sunday + timedelta(days=i) for i in range(-2, 3))
        for day in days:
            for interval in range(1, 97):
                end = datetime.combine(day, datetime.min.time()) + timedelta(minutes=15 * interval)
                # Even IDs activate a day later. Odd IDs peak at midnight.
                odd = f"{day.day},5" if interval == 96 and day >= date(2011, 1, 2) else "0"
                even = f"{day.day},7" if interval == 23 and day >= date(2011, 1, 3) else "0"
                lines.append(f'"{end}"' + f";{odd};{even}" * 16 + "\n")
    with ZipFile(path, "w") as archive:
        archive.writestr("LD2011_2014.txt", "".join(lines))
    rows, splits = _screen(tmp_path, "R1", path)
    # SHA-256("R1") modulo 16 rotates the 16 client clusters by seven.
    assert splits == {f"cluster_{(i + 7) % 16}": SPLITS[i // 4] for i in range(16)}
    assert {r.unit_id for r in rows} == set(clients)
    for r in rows:
        fields = r.fields
        target = datetime.fromisoformat(fields["Timestamp"]).date()
        lag = target - timedelta(days=1)
        cluster = clients.index(r.unit_id) % 16
        assert r.group_id == f"cluster_{cluster}" and int(fields["Client_Cluster"]) == cluster
        assert splits[r.group_id] == SPLITS[target.year - 2011]
        assert target > date(2011, 1, 2 + cluster % 2)
        assert target not in transitions and lag not in transitions
        fraction = 0.5 if cluster % 2 == 0 else 0.7
        assert float(fields["Load_kW"]) == target.day + fraction
        assert float(fields["Load_kW_lag_1d"]) == lag.day + fraction
