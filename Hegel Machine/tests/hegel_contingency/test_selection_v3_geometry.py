"""Synthetic static geometry only. All sources and XML documents are generated in memory."""
from collections import Counter
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import json
from types import SimpleNamespace
import unittest

from hegel_contingency import cert_cohort_adapter, dev_criticality_v1, dev_manifest_v2, selection_v3 as design
from hegel_contingency.ipc_protocol import make_packet_digest


def xmls(y=-50000.):
    return [StringIO("<routes>" + "".join(
        f'<route town="Town12"><waypoint x="{i}" y="{y - j}"/></route>'
        for i in range(count)) + "</routes>") for j, count in enumerate((220, 4))]


def corridor(road, y, town="Town12", n=41):
    return dict(town=town, route=[[5. * i, y, 0.] for i in range(n)],
                rotations=[[0., 0., 0.]] * n, lane_widths=[3.5] * n,
                adjacent_m=3.5, emergence_m=3.5, sign=1, road_ids=[road] * n)


def xodr(y=160.):
    return ('<OpenDRIVE><road><signals><signal type="1000001">'
            f'<positionInertial x="0" y="{-y}"/></signal></signals></road></OpenDRIVE>')


@lru_cache(maxsize=1)
def _documents():
    from test_turn7_preselection_repairs import _synthetic_corridors

    def rows(first, last, n):
        return [corridor(i, -200. * (i - 1), n=n) for i in range(first, last + 1)]
    dev_rows = rows(1, 29, 36)
    for row in dev_rows:
        row["route"][9][0] += .000103  # 45.499897 m remaining at launch
    dev = dev_manifest_v2.build_manifest_v2(dev_rows, official_xmls=xmls())
    crit = dev_criticality_v1.build_manifest_criticality_v1(
        rows(30, 65, 38), excluded_manifest=dev, official_xmls=xmls())
    cert = _synthetic_corridors()
    cert.update(excluded_dev_v2_sha256=dev["sha256"], excluded_dev_crit_v1_sha256=crit["sha256"],
                counts=dict(primary_families=120, reserve_families=11, scenarios=480))
    for i, row in enumerate(cert["corridors"], start=66):
        for part in (row, row["upstream_extension"]):
            part["road_ids"] = [i] * len(part["route"])
    town11 = []
    for road in (197, 198):
        row = corridor(road, 500. * road, "Town11", 36)
        extra = {key: row[key][:10] for key in dev_manifest_v2._SAMPLES}
        for key in extra:
            row[key] = row[key][10:]
        row.update(upstream_extension=extra, family_road_ids=[road], family_uid=f"town11-{road}",
                   corridor_uid=dev_manifest_v2._corridor_uid(row))
        town11.append(reseal(dict(corridors=[row])))
    return dict(dev_manifest_v2=dev, dev_criticality_v1=crit, cert_cohort_n120_v1=reseal(cert),
                town11_noncert_bb67939=town11)


def source_documents():
    return deepcopy(_documents())


@lru_cache(maxsize=1)
def _sources():
    return [design.load_exclusion_source_v3(k, v) for k, v in _documents().items()]


def exclusions(cert_path=None):
    sources = deepcopy(_sources())
    if cert_path is not None:
        sources[2] = design.load_exclusion_source_v3("cert_cohort_n120_v1", cert_path)
    return sources


def candidates():
    return [corridor(1000 + i, 200. * (i + 1)) for i in range(24)]


def build(rows=None, **options):
    if "excluded_manifests" not in options:
        options["excluded_manifests"] = exclusions()
    options.setdefault("official_xmls", xmls())
    if "traffic_light_landmarks" in options:
        options.setdefault("opendrive_sha256_by_town", {
            town: sha256(xodr().encode()).hexdigest() for town in options["traffic_light_landmarks"]})
    else:
        options.setdefault("xodr_by_town", {"Town12": xodr()})
    return design.build_fresh_selection_v3_manifest(candidates() if rows is None else rows, **options)


@lru_cache(maxsize=1)
def _fresh():
    return build()


def fresh_manifest():
    return deepcopy(_fresh())


def reseal(data):
    data["sha256"] = make_packet_digest({k: v for k, v in data.items() if k != "sha256"})
    return data


class TestSelectionGeometry(unittest.TestCase):
    def test_exact_assignment_and_replay(self):
        manifest = fresh_manifest()
        pins = {pin["name"]: pin["sha256"] for pin in exclusions()}
        proof = manifest["exclusion_proof"]
        self.assertEqual(len(manifest["scenarios"]), 96)
        self.assertEqual((manifest["episodes_per_arm"], manifest["logical_arm_cells"]), (384, 1920))
        self.assertEqual(Counter(row["criticality_stratum"] for row in manifest["corridors"]),
                         dict(S0=8, S1=8, S2=8))
        self.assertEqual(len({row["variant_uid"] for row in manifest["scenarios"]}), 96)
        self.assertEqual(proof["excluded_manifest_digests"], pins)
        self.assertEqual(proof["total_unique_excluded_corridor_uids"], 198)
        self.assertEqual(proof["borrowed_cert_reserves"], 0)
        self.assertEqual(proof["partition_counts"]["dev_manifest_v2"],
                         dict(discover=12, selection=4, unopened_confirmation=12, reserve=1))
        self.assertEqual(proof["partition_counts"]["dev_criticality_v1"],
                         dict(dev_criticality=24, replication_sealed=12))
        self.assertEqual(proof["cert_primary_corridor_uids"], sorted(f"corridor-{i}" for i in range(120)))
        self.assertEqual(proof["cert_reserve_corridor_uids"], sorted(f"corridor-{i}" for i in range(120, 131)))
        self.assertEqual(proof["shared_road_ids"], [])
        self.assertEqual(proof["excluded_witness"]["distance_m"], 200.)
        self.assertEqual(proof["mutual_witness"]["distance_m"], 200.)
        self.assertEqual(proof["traffic_light_clearance_witnessed_m"], 40.)
        self.assertIs(design.verify_fresh_selection_v3_manifest(
            manifest, official_xmls=xmls(), expected_excluded_digests=pins), manifest)
        self.assertIs(design.verify_fresh_selection_v3_manifest(manifest), manifest)
        for scenario in manifest["scenarios"]:
            self.assertEqual(scenario["criticality_profile"], design.STRATA[scenario["criticality_stratum"]])
            self.assertEqual(scenario["geometry_prehistory_s"], 4.5)
        rows = candidates()
        for row in rows:
            row.update(safe=False, policy="discard-me", arm="B0")
        shuffled = build(reversed(rows), excluded_manifests=reversed(exclusions()))
        self.assertEqual(shuffled, manifest)

    def test_recomputed_outer_seal_cannot_mask_inconsistency(self):
        verify = design.verify_fresh_selection_v3_manifest
        for change in (
            lambda m: m["scenarios"][0]["criticality_profile"].update(obs_delay_s=.1),
            lambda m: m["scenarios"].pop(),
            lambda m: m["corridors"][0].update(criticality_stratum="S2"),
            lambda m: m["corridors"][0]["firewall"].update(passed=1),
            lambda m: m["exclusion_proof"].update(borrowed_cert_reserves=1),
            lambda m: m["exclusion_proof"]["cert_reserve_corridor_uids"].pop(),
            lambda m: m["exclusion_proof"]["cert_primary_corridor_uids"].__setitem__(0, "corridor-120"),
            lambda m: m["exclusion_proof"]["partition_counts"]["dev_manifest_v2"].update(discover=13),
            lambda m: m["exclusion_proof"]["mutual_witness"].update(distance_m=500.),
            lambda m: m["exclusion_geometry"]["dev_manifest_v2"][0]["road_ids"].append(1000),
            lambda m: m["excluded_manifests"].pop(),
            lambda m: m["traffic_light_landmarks"]["Town12"].append([2., 200.]),
            lambda m: m["corridors"].pop(),
        ):
            manifest = fresh_manifest()
            change(manifest)
            with self.subTest(change=change), self.assertRaises(ValueError):
                verify(reseal(manifest))
        with self.assertRaises(ValueError):
            verify(fresh_manifest(), expected_excluded_digests={})
        with self.assertRaises(ValueError):
            verify(fresh_manifest(), official_xmls=xmls(200.))
        with self.assertRaises(ValueError):
            verify(dict(fresh_manifest(), sha256="0" * 64))

    def test_replay_real_source_layouts_from_files_and_preloaded_cohort(self):
        docs = source_documents()
        town11 = docs["town11_noncert_bb67939"]
        with TemporaryDirectory() as directory:
            def write(name, data):
                path = Path(directory) / (name + ".json")
                path.write_text(json.dumps(data, indent=2))
                return path

            load = design.load_exclusion_source_v3
            for name in ("dev_manifest_v2", "dev_criticality_v1"):
                self.assertEqual(load(name, docs[name]), load(name, write(name, docs[name])))
            files = [write(f"fixtures_f{i}", d) for i, d in enumerate(town11)]
            pair = load("town11_noncert_bb67939", files[::-1])
            self.assertEqual(pair["sha256"], make_packet_digest(sorted(d["sha256"] for d in town11)))
            self.assertEqual(pair, load("town11_noncert_bb67939", town11))
            name = "cert_cohort_n120_v1"
            path = write("cert_cohort_n120_unopened_manifest", docs[name])
            loaded = cert_cohort_adapter.load_cert_cohort_manifest(path)
            source = load(name, path)
            self.assertEqual(source["sha256"], sha256(path.read_bytes()).hexdigest())
            self.assertEqual(design.certification_projection_v3(source["source_documents"]), loaded)
            self.assertEqual(source["corridors"], load(name, loaded)["corridors"])
            self.assertEqual(len(source["corridors"]), 131)
            selection = build(excluded_manifests=exclusions(cert_path=path))
            design.verify_fresh_selection_v3_manifest(selection)
            loaded["reserves"][0]["corridor_uid"] = "forged"
            loaded["assignment_digest"] = cert_cohort_adapter._assignment_digest(loaded)
            with self.assertRaises(ValueError):
                load(name, loaded)

    def test_malformed_source_documents_and_truncated_geometry_fail_closed(self):
        dev, critical, cert, town11 = design.EXCLUDED_COUNTS
        for name, change in (
            (dev, lambda d: d.update(sha256="0" * 64)),
            (critical, lambda d: d.update(sha256="1" * 64)),
            (dev, lambda d: d["corridors"][0].update(partition="selection")),
            (critical, lambda d: d["corridors"][0].update(partition="replication_sealed")),
            (cert, lambda d: d["counts"].update(primary_families=119)),
            (cert, lambda d: d["counts"].update(reserve_families=12)),
            (cert, lambda d: d["corridors"].pop()),
            (cert, lambda d: d["corridors"][-1].update(partition="certification_primary_sealed")),
            (cert, lambda d: d["corridors"][-1]["route"].pop()),
            (town11, lambda d: d.pop()),
            (town11, lambda d: d[0].update(sha256="2" * 64)),
        ):
            docs = source_documents()[name]
            change(docs)
            if name != town11 and docs["sha256"] not in ("0" * 64, "1" * 64):
                reseal(docs)
            with self.subTest(name=name, change=change), self.assertRaises(ValueError):
                design.load_exclusion_source_v3(name, docs)
        row = source_documents()[town11][0]["corridors"][0]
        self.assertGreater(len(row["upstream_extension"]["route"]), 1)
        with self.assertRaises(ValueError):
            design.exclusion_geometry_row(dict(row, route=row["route"][:-1]))
        with self.assertRaises(ValueError):
            design.exclusion_geometry_row(dict(row, upstream_extension={}))

    def test_exclusion_witness_cannot_be_replaced_by_a_rehashed_projection(self):
        source = exclusions()
        projected = source[2]
        row = next(r for r in projected["corridors"] if r["corridor_uid"] == "corridor-130")
        row["upstream_extension"]["route"][0][0] += 1.
        projected["geometry_sha256"] = make_packet_digest(projected["corridors"])
        with self.assertRaises(ValueError):
            build(excluded_manifests=source)
        # Unlisted roads on an upstream sample of the last reserve also exclude same-town candidates.
        docs = source_documents()
        cert = docs["cert_cohort_n120_v1"]
        last = cert["corridors"][-1]
        last["upstream_extension"]["road_ids"][0] = 1000
        # OpenDRIVE road IDs are scoped per town: another town sharing road 1000 is distinct.
        if design.normalize_town(last["town"]) != "Town12":
            source[2] = design.load_exclusion_source_v3("cert_cohort_n120_v1", reseal(cert))
            build(excluded_manifests=source)
        last["town"] = "Town12"
        last["firewall"].update(town="Town12", normalized_town="Town12")
        source[2] = design.load_exclusion_source_v3("cert_cohort_n120_v1", reseal(cert))
        with self.assertRaisesRegex(ValueError, "insufficient independent"):
            build(excluded_manifests=source)

    def test_source_extension_minimums_and_dev_launch_tolerance(self):
        dev, critical, cert, town11 = design.EXCLUDED_COUNTS
        docs = source_documents()
        for name, count, n in ((dev, 29, 10), (town11, 2, 10), (critical, 36, 12), (cert, 131, 12)):
            rows = design.load_exclusion_source_v3(name, docs[name])["corridors"]
            self.assertEqual(len(rows), count)
            self.assertTrue(all(len(r["route"]) == 26 and len(r["upstream_extension"]["route"]) == n
                                for r in rows))

        row = docs[dev]["corridors"][0]
        extra = row["upstream_extension"]
        extra["route"][9][0] = 45.001  # Exactly 1 mm short
        design.exclusion_geometry_row(row)
        extra["route"][9][0] = 45.002
        with self.assertRaisesRegex(ValueError, "45.498 m < 45.5 m"):
            design.exclusion_geometry_row(row)
        extra["route"][9][0] = 45.
        for key in dev_manifest_v2._SAMPLES:
            extra[key].pop(0)
        with self.assertRaisesRegex(ValueError, "insufficient upstream extension"):
            design.exclusion_geometry_row(row)

        # Even an S0 launch must retain the complete 12-point sealed design.
        for row in (docs[critical]["corridors"][0], docs[cert]["corridors"][0], docs[cert]["corridors"][-1]):
            for key in dev_manifest_v2._SAMPLES:
                row["upstream_extension"][key].pop(0)
            with self.subTest(partition=row["partition"]), self.assertRaisesRegex(ValueError, "upstream"):
                design.validate_launch_geometry_v3(row, 13., 3.5)
            design.validate_launch_geometry_v3(dict(row, partition="other"), 13., 3.5)

    def test_source_requires_rotations_and_widths_on_both_legs(self):
        name = "town11_noncert_bb67939"
        for key in ("rotations", "lane_widths"):
            for leg in ("base", "upstream", "both"):
                docs = source_documents()[name]
                row = docs[0]["corridors"][0]
                if leg == "both":
                    del row[key], row["upstream_extension"][key]
                else:
                    part = row if leg == "base" else row["upstream_extension"]
                    part[key].pop()
                reseal(docs[0])
                with self.subTest(key=key, leg=leg), self.assertRaisesRegex(ValueError, key):
                    design.load_exclusion_source_v3(name, docs)

    def test_sealed_reserve_requires_complete_matched_upstream_samples(self):
        name = "cert_cohort_n120_v1"
        for keys in (("route",), ("rotations",), ("lane_widths",), ("road_ids",), dev_manifest_v2._SAMPLES):
            cert = source_documents()[name]
            extra = cert["corridors"][-1]["upstream_extension"]
            self.assertEqual(len(extra["route"]), 12)
            for key in keys:
                extra[key].pop()
            with self.subTest(keys=keys), self.assertRaisesRegex(ValueError, "upstream"):
                design.load_exclusion_source_v3(name, reseal(cert))
        for key in dev_manifest_v2._SAMPLES:
            row = source_documents()[name]["corridors"][-1]
            row["upstream_extension"][key] = "x" * 12
            with self.subTest(key=key), self.assertRaises(ValueError):
                design.exclusion_geometry_row(row)
        row = fresh_manifest()["corridors"][0]
        for key in dev_manifest_v2._SAMPLES:
            row["upstream_extension"][key].pop()
        with self.assertRaisesRegex(ValueError, "upstream"):
            design.exclusion_geometry_row(row)

    def test_real_launch_distance_and_collapsed_upstream_samples(self):
        name = "cert_cohort_n120_v1"
        cert = source_documents()[name]
        row = cert["corridors"][0]
        self.assertEqual(row["criticality_stratum"], "S0")
        row["upstream_extension"]["route"][9][0] += .000160  # 45.499840 m at launch
        design.load_exclusion_source_v3(name, reseal(cert))
        for step, available in ((0., 41.), (1., 44.), (4., 53.)):
            cert = source_documents()[name]
            row = cert["corridors"][2]
            self.assertEqual(row["criticality_stratum"], "S2")
            for i, point in enumerate(row["upstream_extension"]["route"]):
                point[0] = step * (i - 12)
            with self.subTest(step=step), self.assertRaisesRegex(ValueError, f"{available} m < 56.0 m"):
                design.load_exclusion_source_v3(name, reseal(cert))
        cert = source_documents()[name]
        route = cert["corridors"][-1]["upstream_extension"]["route"]
        route[0] = route[1]
        with self.assertRaisesRegex(ValueError, "collapsed"):
            design.load_exclusion_source_v3(name, reseal(cert))

    def test_certification_includes_all_approaches_and_roads(self):
        docs = source_documents()
        dev, critical, cert, town11 = design.EXCLUDED_COUNTS
        for other in (docs[dev]["corridors"][0], docs[critical]["corridors"][-1],
                      docs[town11][0]["corridors"][0], docs[cert]["corridors"][0]):
            sources = exclusions()
            cohort = deepcopy(docs[cert])
            reserve = cohort["corridors"][-1]
            reserve["town"] = "/Game/Carla/Maps/" + other["town"] + "_Opt"
            reserve["firewall"].update(town=reserve["town"], normalized_town=other["town"])
            reserve["upstream_extension"]["road_ids"][0] = other["upstream_extension"]["road_ids"][0]
            sources[2] = design.load_exclusion_source_v3(cert, reseal(cohort))
            with self.subTest(road=other["corridor_uid"]), self.assertRaisesRegex(ValueError, "shares roads"):
                build(excluded_manifests=sources)
            # Only the first upstream sample is near the other corridor's final point.
            cohort = deepcopy(docs[cert])
            reserve = cohort["corridors"][-1]
            reserve["town"] = "/Game/Carla/Maps/" + other["town"] + "_Opt"
            reserve["firewall"].update(town=reserve["town"], normalized_town=other["town"])
            x, y, _ = other["route"][-1]
            for i, point in enumerate(reserve["upstream_extension"]["route"] + reserve["route"]):
                point[:2] = [x + 9.99 + 5. * i, y]
            with self.subTest(point=other["corridor_uid"]), self.assertRaisesRegex(
                    ValueError, "10 m clearance|separation below 10.0 m"):
                sources[2] = design.load_exclusion_source_v3(cert, reseal(cohort))
                build(excluded_manifests=sources)
            for gap in (10., 62.38):
                for i, point in enumerate(reserve["upstream_extension"]["route"] + reserve["route"]):
                    point[0] = x + gap + 5. * i
                sources[2] = design.load_exclusion_source_v3(cert, reseal(cohort))
                build(excluded_manifests=sources)

    def test_exclusion_source_completeness(self):
        for change in (
            lambda s: s.pop(),
            lambda s: s[2]["corridors"].pop(),
            lambda s: s[1].update(sha256=s[0]["sha256"]),
            lambda s: s[3]["corridors"][0].update(corridor_uid="historical-001"),
            lambda s: s[2]["corridors"][0].update(road_ids=[]),
            lambda s: s[2]["corridors"][0].update(route=[[float("nan"), 5.]]),
            lambda s: s[1].update(geometry_sha256="1" * 64),
        ):
            sources = exclusions()
            change(sources)
            with self.subTest(change=change), self.assertRaises(ValueError):
                build(excluded_manifests=sources)

    def test_road_and_direct_clearance_include_all_samples_and_reserves(self):
        reserve_town = design.normalize_town(source_documents()["cert_cohort_n120_v1"]["corridors"][-1]["town"])
        lights = {"Town12": [(0., -900.)], "Town11": [(0., -900.)], reserve_town: [(0., -900.)]}
        for replacement in (
            corridor(1, 200.), corridor(30, 200.), corridor(196, 200., town=reserve_town),
            corridor(198, 200., town="Town11"),
            corridor(1001, 200.), corridor(1000, 149.99), corridor(1000, 250.01),
            corridor(1000, 200., n=38), corridor(1000, 200., n=40),
        ):
            with self.subTest(replacement=replacement["route"][0]), self.assertRaises(ValueError):
                build([replacement] + candidates()[1:], traffic_light_landmarks=lights,
                      allowed_unlisted_towns={"Town11"})
        # OpenDRIVE road ID 198 on Town12 does NOT collide with Town11 road ID 198.
        cross_town = build([corridor(198, 200., town="Town12")] + candidates()[1:],
                           traffic_light_landmarks={"Town12": [(0., -900.)]})
        self.assertEqual(len(cross_town["corridors"]), 24)
        # At exactly 150 m the corridor qualifies. Its first upstream sample
        # is the witness, well before the original 26-point fixture.
        rows = [corridor(1000, 150.)] + candidates()[1:]
        manifest = build(rows, traffic_light_landmarks={"Town12": [(0., -900.)]})
        self.assertEqual(manifest["exclusion_proof"]["min_clearance_witnessed_m"], 150.)
        with self.assertRaises(ValueError):
            build(rows, min_clearance_m=150.001, traffic_light_landmarks={"Town12": [(0., -900.)]})
        # The additional candidate shares a road with an excluded source.
        # Regardless of order, its rejection cannot mask a direct overlap.
        sources = exclusions()
        sources[1]["corridors"][0].update(route=[[0., 199., 0.]])
        with self.assertRaises(ValueError):
            build([corridor(30, 5100.)] + candidates(), excluded_manifests=sources)

    def test_s2_upstream_geometry_and_road_evidence(self):
        row = fresh_manifest()["corridors"][0]
        self.assertEqual(len(row["upstream_extension"]["route"]), 15)
        self.assertGreaterEqual(15 * 5., design.STRATA["S2"]["ego_speed_mps"] * 4.5)
        for change in (
            lambda extra: extra.update(town="Town01"),
            lambda extra: extra.update(road_id=1),
            lambda extra: extra["road_ids"].pop(),
            lambda extra: extra["road_ids"].__setitem__(0, 1),
            lambda extra: extra["road_ids"].__setitem__(0, False),
        ):
            rows = fresh_manifest()["corridors"]
            change(rows[0]["upstream_extension"])
            with self.subTest(change=change), self.assertRaises(ValueError):
                build(rows)
        with self.assertRaises(ValueError):
            build([dict(candidates()[0], town="invalid")] + candidates()[1:])

    def test_static_map_discovery_requests_exact_s2_extension(self):
        # CARLA may return duplicate landmarks at a different lateral offset.
        location = SimpleNamespace(x=0., y=160.25)
        light = SimpleNamespace(type="1000001", transform=SimpleNamespace(location=location))
        town = SimpleNamespace(name="Town12", get_all_landmarks=lambda: [light, light], to_opendrive=xodr)
        maps = [("Town12", town)]
        raw = {"Town12": xodr().encode()}
        self.assertEqual(design.opendrive_traffic_light_landmarks(maps),
                         design.opendrive_xml_traffic_light_landmarks(raw))

        def candidate_fn(road_map, extension_points):
            self.assertIs(road_map, town)
            self.assertEqual(extension_points, 15)
            return candidates()

        observed = design.discover_fresh_selection_v3_manifest(
            maps, xmls(), candidate_fn=candidate_fn, excluded_manifests=exclusions())
        self.assertEqual(observed, fresh_manifest())
        design.verify_fresh_selection_v3_manifest(observed, official_xmls=xmls(), xodr_by_town=raw)
        for pin in ("0" * 64, sha256((xodr() + "\n").encode()).hexdigest()):
            with self.subTest(pin=pin), self.assertRaisesRegex(ValueError, "provenance"):
                design.discover_fresh_selection_v3_manifest(
                    maps, xmls(), candidate_fn=candidate_fn, excluded_manifests=exclusions(),
                    opendrive_sha256_by_town={"Town12": pin})

    def test_xml_light_inventory_and_exact_xml_provenance(self):
        manifest = fresh_manifest()
        digest = sha256(xodr().encode()).hexdigest()
        self.assertEqual(manifest["opendrive_sha256_by_town"], {"Town12": digest})
        self.assertEqual(manifest["official_xml_sha256"], [sha256(f.read().encode()).hexdigest() for f in xmls()])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "Town12.xodr"
            path.write_text(xodr())
            design.verify_fresh_selection_v3_manifest(manifest, xodr_by_town={"Town12": path}, official_xmls=xmls())
            # Equal parsed coordinates are insufficient when the source bytes differ.
            path.write_text(xodr() + "\n")
            with self.assertRaises(ValueError):
                design.verify_fresh_selection_v3_manifest(manifest, xodr_by_town={"Town12": path})
        official = xmls()
        official[0] = StringIO(official[0].read() + "\n")
        with self.assertRaises(ValueError):
            design.verify_fresh_selection_v3_manifest(manifest, official_xmls=official)
        with self.assertRaises(ValueError):
            build(opendrive_sha256_by_town={"Town12": "0" * 64})
        with self.assertRaises(ValueError):
            build(xodr_by_town={"Town12": xodr(161.)})
        with self.assertRaises(ValueError):
            build(traffic_light_landmarks={"Town12": [(0., -900.)]}, opendrive_sha256_by_town=None)
        # A stale inventory can be internally consistent and have the right
        # source pin. Replay from the original map must still reject it.
        stale = build(traffic_light_landmarks={"Town12": [(0., -900.)]})
        with self.assertRaises(ValueError):
            design.verify_fresh_selection_v3_manifest(stale, xodr_by_town={"Town12": xodr()})

    def test_xml_signal_coordinates_and_fail_closed_for_unresolved_lights(self):
        xml = """<OpenDRIVE><road><planView>
            <geometry x="100" y="12" hdg="0" s="0" length="10"><line/></geometry>
            <geometry x="110" y="12" hdg="0" s="10" length="10"><arc curvature="0.1"/></geometry>
            </planView><signals><signal type="206"/>
            <signal type="F" s="6" t="1"/><signal type="1000012" s="10" t="-4"/>
            <signal type="A"><positionInertial x="0" y="13"/></signal>
            </signals></road></OpenDRIVE>"""
        parse = design.opendrive_xml_traffic_light_landmarks
        self.assertEqual(parse({"Town11_Opt": xml}), {"Town11": [(106., -13.), (110., -8.), (0., -13.)]})
        # Real CARLA 0.9.15 OpenDRIVE maps exhibit ~1e-13..1e-16 m s-rounding at segment boundaries.
        ulp_xml = xml.replace('s="6"', 's="-3.9e-13"').replace('s="10"', 's="20.000000000000004"')
        self.assertEqual(len(parse({"Town11": ulp_xml})["Town11"]), 3)
        for invalid in (xml.replace('s="6"', 's="60"'), xml.replace('s="6"', 's="20.001"'),
                        xml.replace('s="6"', 's="nan"'), xml.replace("<line/>", "<spiral/>"), "<OpenDRIVE>"):
            with self.assertRaises(ValueError):
                parse({"Town12": invalid})

    def test_unlisted_town_policy_is_explicit_and_replayed(self):
        rows = [dict(c, town="Town99") for c in candidates()]
        maps = {"Town99": xodr()}
        with self.assertRaises(ValueError):
            build(rows, xodr_by_town=maps, allowed_unlisted_towns={"Town11"})
        manifest = build(rows, xodr_by_town=maps, allowed_unlisted_towns={"Town99"})
        design.verify_fresh_selection_v3_manifest(manifest)
        self.assertEqual(manifest["firewall_policy"]["allowed_unlisted_towns"], ["Town99"])
        manifest["firewall_policy"]["allowed_unlisted_towns"] = []
        with self.assertRaises(ValueError):
            design.verify_fresh_selection_v3_manifest(reseal(manifest))

    def test_official_edges_and_static_lights(self):
        for options in (
            dict(official_xmls=xmls(45.)),  # 155 m to centre, 149 m to the edge
            dict(traffic_light_landmarks={}),
            dict(traffic_light_landmarks={"Town12": []}),
            dict(traffic_light_landmarks={"Town12": [(2.5, 160.01)]}),
            dict(min_clearance_m=149.99), dict(min_clearance_m=float("nan")),
            dict(min_traffic_light_clearance_m=39.99), dict(min_traffic_light_clearance_m=40.01),
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                build(**options)
        static_map = SimpleNamespace(name="Town11", get_all_landmarks=lambda: [])
        with self.assertRaisesRegex(ValueError, "XML export"):
            design.opendrive_traffic_light_landmarks([("Town11", static_map)])
        signals = "".join(f'<signal type="{code}" x="0" y="-160"/>'
                          for code in ("1000001", "1000020", "A", "206"))
        static_map.to_opendrive = lambda: f"<OpenDRIVE><road><signals>{signals}</signals></road></OpenDRIVE>"
        lights = design.opendrive_traffic_light_landmarks([("Town11_Opt", static_map)])
        self.assertEqual(len(lights["Town11"]), 3)
        with self.assertRaises(ValueError):
            design.opendrive_traffic_light_landmarks([("Town12", static_map)])
        rows = [dict(c, town="Town11") for c in candidates()]
        with self.assertRaises(ValueError):
            build(rows, traffic_light_landmarks=lights)
        data = build(rows, traffic_light_landmarks=lights, allowed_unlisted_towns={"Town11"})
        design.verify_fresh_selection_v3_manifest(data, official_xmls=xmls())
        self.assertTrue(all(r["firewall"]["official_routes_checked"] == 0 for r in data["corridors"]))
