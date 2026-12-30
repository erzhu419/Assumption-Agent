"""Synthetic XML and sealed design fixtures. No simulator or evaluation data."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import pytest

from hegel_contingency import dev_manifest_v2 as dev2, selection_v3 as v3, selection_v4 as v4
from hegel_contingency.ipc_protocol import decode_msg, encode_msg, make_packet_digest
import test_selection_v3_geometry as history


def cubic(tag, a, b=0, c=0, d=0, s=0):
    key = "sOffset" if tag == "width" else "s"
    return f'<{tag} {key}="{s}" a="{a}" b="{b}" c="{c}" d="{d}"/>'


def lane(number, kind="driving", width=3.5, *, predecessor=None, successor=None):
    profile = width if isinstance(width, str) else cubic("width", width)
    links = "".join(f'<{key} id="{target}"/>' for key, target in
                    (("predecessor", predecessor), ("successor", successor)) if target is not None)
    if links:
        profile = f"<link>{links}</link>{profile}"
    return f'<lane type="{kind}" id="{number}">{profile}</lane>'


def road(number=3000, y=5000., *, length=200, x=0., hdg=0., shape="<line/>", pitch="", offset="",
         lanes=None, junction=-1, signals="", plan=None):
    if lanes is None:
        lanes = ('<laneSection s="0"><right>' + lane(-1) + lane(-2, "shoulder") + '</right></laneSection>')
    if plan is None:
        plan = f'<geometry s="0" x="{x}" y="{-y}" hdg="{hdg}" length="{length}">{shape}</geometry>'
    return f"""<road id="{number}" junction="{junction}" length="{length}">
        <planView>{plan}</planView><elevationProfile>{pitch}</elevationProfile>
        <lanes>{offset}{lanes}</lanes><signals>{signals}</signals></road>"""


def xml(*roads):
    return ("<OpenDRIVE>" + "".join(roads) + "</OpenDRIVE>").encode()


def town_map(n, *, length=200, light_y=100., start=5000., step=200.):
    lights = f'<road><signals><signal type="F" x="2.5" y="{-light_y}"/></signals></road>'
    return xml(lights, *(road(3000+i, start + i*step, length=length) for i in range(n)))


def extract(**options):
    return v4.extract_xodr_corridor_candidates("Town12_Opt", xml(road(**options)))


def test_coordinate_parity_signal_inventory_and_upstream_split():
    # At hdg=pi/2 the right lane in CARLA travels north in OpenDRIVE, toward -Y.
    signals = ('<signal type="1000001" s="75" t="-1.75"/><signal type="1000020" s="0" t="2"/>'
               '<signal type="A"><positionInertial x="1" y="11"/></signal><signal type="206"/>')
    data = xml(road(x=10, y=-20, hdg=math.pi/2, signals=signals, length=210))
    lights, pins = v3._xodr_inventory({"Town12_Opt": data})
    assert list(v4._lights(v4._parse(data))) == lights["Town12"]
    assert pins["Town12"] == sha256(data).hexdigest()
    rows = v4.extract_xodr_corridor_candidates("Town12_Opt", data)
    assert len(rows) == 3
    first = rows[0]
    assert first["route"][0][:2] == list(lights["Town12"][0])
    assert first["route"][0] == pytest.approx([11.75, -95., 0.])
    assert first["rotations"][0] == pytest.approx([0., -90., 0.])
    assert first["town"] == "Town12" and first["sign"] == 1
    assert len(first["upstream_extension"]["route"]) == v4.S2_EXTENSION_POINTS == 15
    assert len(first["route"]) == 26
    official, _ = v3._firewall(history.xmls())
    for row in rows:
        checked = v3._candidate(row, official, [])
        v3.validate_launch_geometry_v3(checked, 16., 3.5)
    assert len(v4.extract_xodr_corridor_candidates("Town12", data, extension_points=17)) == 1
    with pytest.raises(ValueError):
        v4.extract_xodr_corridor_candidates("Town12", data, extension_points=14)


def test_reverse_lane_lane_offsets_and_both_neighbours():
    sections = ('<laneSection s="0"><left>' + lane(2, "shoulder") + lane(1)
                + '</left><right>' + lane(-1) + '</right></laneSection>')
    rows = extract(lanes=sections, offset=cubic("laneOffset", 1), pitch=cubic("elevation", 1, .02))
    assert [r["sign"] for r in rows] == [-1, -1, 1]
    forward, reverse, outward = rows
    assert forward["upstream_extension"]["route"][0] == [0., 5000.75, 1.]
    assert reverse["upstream_extension"]["route"][0] == [200., 4997.25, 5.]
    assert reverse["route"][-1] == [0., 4997.25, 1.]
    assert reverse["rotations"][0] == pytest.approx([-math.degrees(math.atan(.02)), -180., 0.])
    assert reverse["adjacent_m"] == -3.5 and outward["emergence_m"] == 3.5


def test_piecewise_elevation_lane_widths_and_footprints():
    profile = cubic("elevation", 0) + cubic("elevation", 0, .005, .00001, .0000001, s=100)
    sections = ('<laneSection s="0"><right>' + lane(-1) + lane(-2) + '</right></laneSection>'
                '<laneSection s="100"><right>' + lane(-1)
                + lane(-2, "shoulder", cubic("width", 3) + cubic("width", 3.2, .01, s=25))
                + '</right></laneSection>')
    row = extract(pitch=profile, lanes=sections)[0]
    assert row["route"][-1][-1] == pytest.approx(.7)
    assert row["rotations"][-1][0] == pytest.approx(math.degrees(math.atan(.01)))
    assert row["adjacent_m"] == pytest.approx((3.5 + 3.45) / 2)
    assert row["emergence_m"] == pytest.approx((3.5 + 3.5) / 2)
    assert not extract(pitch=cubic("elevation", 0, math.tan(math.radians(2.001))))
    assert not extract(pitch=cubic("elevation", 0, -.04) + cubic("elevation", 0, s=5))
    assert extract(pitch=cubic("elevation", 0, math.tan(math.radians(2))))
    for primary, adjacent in (
        (lane(-1, width=2.79), lane(-2)), (lane(-1), lane(-2, "sidewalk")),
        (lane(-1), lane(-2, width=2.7)), (lane(-1), lane(-2, width=5.6)),
        (lane(-1, width=2.8), lane(-2, width=2.9)),
        (lane(-1), lane(-2, width=cubic("width", 3.5) + cubic("width", 2, s=140)
                         + cubic("width", 3.5, s=145))),
    ):
        lanes = '<laneSection s="0"><right>' + primary + adjacent + '</right></laneSection>'
        assert not extract(lanes=lanes)
    assert not extract(junction=10)
    assert not extract(length=199.9)


def test_neighbour_only_required_over_actor_footprints():
    approach = '<laneSection s="0"><right>' + lane(-1) + '</right></laneSection>'
    actors = ('<laneSection s="140"><right>' + lane(-1) + lane(-2, "shoulder")
              + '</right></laneSection>')
    assert extract(lanes=approach + actors)
    assert not extract(lanes=approach + actors.replace('s="140"', 's="145"'))


@pytest.mark.parametrize("number", [-1, -2])
def test_discovery_rejects_interior_narrowing_between_five_metre_samples(number):
    profile = (cubic("width", 3.5) + cubic("width", 3.5, -34, 85, s=145.3)
               + cubic("width", 3.5, s=145.7))
    lanes = "".join(lane(n, width=profile if n == number else 3.5) for n in (-1, -2))
    assert not extract(lanes='<laneSection s="0"><right>' + lanes + '</right></laneSection>')


def test_discovery_checks_pitch_between_samples_only_inside_the_window():
    profile = (cubic("elevation", 0) + cubic("elevation", 0, 0, .75, -2.5, s=2.3)
               + cubic("elevation", .01, 0, -.75, 2.5, s=2.5) + cubic("elevation", 0, s=2.7))
    # Only the window starting at s=5 avoids the steep interval.
    row, = extract(length=205, pitch=profile)
    assert row["upstream_extension"]["route"][0][0] == 5.


def test_curves_tangents_and_plan_boundaries():
    arc = extract(shape='<arc curvature="0.00001"/>')[0]
    assert arc["route"][-1][0] == pytest.approx(100001.75 * math.sin(.002))
    assert arc["rotations"][-1][1] == pytest.approx(-math.degrees(.002))
    assert not extract(shape='<arc curvature="0.00003"/>')  # > .45 m lateral
    spiral = extract(shape='<spiral curvStart="0" curvEnd="0.00001"/>')[0]
    assert spiral["rotations"][-1][1] == pytest.approx(-math.degrees(.001))
    assert spiral["route"][-1][1] == pytest.approx(5001.75 - 200*.001/3, abs=2e-6)
    for primitive in (
        '<poly3 a="0" b="0" c=".000005" d="0"/>',
        '<paramPoly3 aU="0" bU="200" cU="0" dU="0" aV="0" bV="0" cV=".2" dV="0" pRange="normalized"/>',
        '<paramPoly3 aU="0" bU="1" cU="0" dU="0" aV="0" bV="0" cV=".000005" dV="0" pRange="arcLength"/>',
    ):
        signals = '<signal type="W" s="200" t="-1.75"/>'
        row = extract(shape=primitive, signals=signals)[0]
        assert row["route"][-1][1] == pytest.approx(5001.55, abs=5e-6)
        assert row["rotations"][-1][1] == pytest.approx(-math.degrees(math.atan(.002)), abs=1e-7)
        root = v4._parse(xml(road(shape=primitive, signals=signals)))
        assert list(v4._lights(root))[0] == pytest.approx(row["route"][-1][:2])
    plan = ('<geometry x="0" y="0" hdg="0" s="0" length="100"><line/></geometry>'
            '<geometry x="100" y="0" hdg="0" s="100" length="100"><line/></geometry>')
    assert extract(plan=plan)[0]["route"][-1] == [200., 1.75, 0.]
    assert not extract(plan=plan.replace('x="100"', 'x="101"'))
    assert not extract(plan=plan.replace('hdg="0" s="100"', 'hdg="0.03" s="100"'))
    with pytest.raises(ValueError):
        extract(shape="<bad/>")
    with pytest.raises(ValueError):
        extract(pitch=cubic("elevation", "nan"))


@pytest.fixture(scope="module")
def sources():
    return history.exclusions() + [v4.load_exclusion_source_v4("fresh_selection_v3", history.fresh_manifest())]


def build(sources, rows=None, **kwargs):
    kwargs.setdefault("official_xmls", history.xmls())
    kwargs.setdefault("xodr_by_town", {"Town12": town_map(24)})
    return v4.build_selection_v4_manifest(rows, excluded_manifests=sources, **kwargs)


@pytest.mark.parametrize("stage,n", [("stage_1a_24", 24), ("stage_1b_15", 15)])
def test_stages_balanced_and_replayed(sources, stage, n):
    maps = {"Town12": town_map(15), "Town11": town_map(15), "Town09": town_map(15)}
    options = dict(xodr_by_town=maps, stage_mode=stage, town_priority=["Town11"],
                   allowed_unlisted_towns=["Town11", "Town09"], per_town_cap=8)
    manifest = build(sources, **options)
    assert manifest["schema"] == "selection-v4/1" and manifest["stage_mode"] == stage
    assert manifest["simulator_rollouts_executed"] == 0
    assert (manifest["n_families"], manifest["n_roots"], manifest["episodes_per_arm"],
            manifest["logical_arm_cells"]) == (n, 4*n, 16*n, 80*n)
    assert v4.verify_sparse_root_bijection_v4(manifest) == list(range(4*n))
    rows = manifest["corridors"]
    assert Counter(row["criticality_stratum"] for row in rows) == dict.fromkeys(v4.STRATA, n//3)
    assert Counter(row["town"] for row in rows) == dict.fromkeys(maps, n//3)
    assert len({row["variant_uid"] for row in manifest["scenarios"]}) == 4*n
    assert all(r["partition"] == "selection_v4" for r in rows + manifest["scenarios"])
    for row in rows:
        v4.validate_launch_geometry_v3(row, 16., 3.5)
    proof = manifest["exclusion_proof"]
    assert proof["total_unique_excluded_corridor_uids"] == 222
    assert proof["borrowed_cert_reserves"] == proof["borrowed_cert_primaries"] == 0
    assert len(proof["cert_primary_corridor_uids"]) == 120
    assert proof["cert_reserve_corridor_uids"] == sorted(f"corridor-{i}" for i in range(120, 131))
    assert proof["partition_counts"] == dict(v3.PARTITION_COUNTS, fresh_selection_v3={"selection_v3": 24})
    assert proof["shared_road_ids"] == []
    assert proof["min_clearance_witnessed_m"] >= 150 and proof["traffic_light_clearance_witnessed_m"] >= 40
    pins = {s["name"]: s["sha256"] for s in sources}
    assert v4.verify_selection_v4_manifest(manifest, expected_excluded_digests=pins) is manifest
    assert v4.verify_selection_v4_manifest(manifest, official_xmls=history.xmls(), xodr_by_town=maps) is manifest
    supplied = [row for town, data in maps.items()
                for row in v4.extract_xodr_corridor_candidates(town, data)]
    reordered = [dict(row, policy="discard", safe=False) for row in reversed(supplied)]
    provided = build(reversed(sources), reordered, **options)
    assert provided["corridors"] == manifest["corridors"]
    assert provided["candidate_source"] == "provided" and manifest["candidate_source"] == "opendrive"
    assert build(sources, supplied, **options) == provided


def test_all_five_exclusions_and_greedy_conflicts(sources):
    # Exact road and distance checks include the *last* cert reserve and the
    # retired v3. Use different towns for equal local IDs to prove town scoping.
    maps = {town: history.xodr(-20000.) for town in ("Town12", "Town11", "Town06")}
    rows = []
    for source in sources:
        for excluded in (source["corridors"][0], source["corridors"][-1]):
            town = excluded["town"]
            rows.append(history.corridor(excluded["road_ids"][0], 150000., town))
            rows.append(history.corridor(8000 + len(rows), excluded["route"][0][1] + 1., town))
    for road_id in (66, 196):  # primary and reserve in Town06
        rows.append(history.corridor(road_id, 150500., "Town06"))
    # The second window on 5000 and either window's near peer must be skipped.
    rows += [history.corridor(5000, 20000.), history.corridor(5000, 20005.),
             history.corridor(5001, 20149.99)]
    rows += [history.corridor(i+6000, 10000.+150*i) for i in range(13)]
    rows += [history.corridor(196, 4950.), history.corridor(9999, 4949.99)]
    manifest = build(sources, rows, xodr_by_town=maps, stage_mode="stage_1b_15",
                     allowed_unlisted_towns=["Town06", "Town11"])
    proof = manifest["exclusion_proof"]
    assert proof["excluded_witness"]["distance_m"] == proof["mutual_witness"]["distance_m"] == 150.
    assert {r["road_ids"][0] for r in manifest["corridors"]} == {196, 5000, *range(6000, 6013)}


def census(sources, maps, **kwargs):
    return v4.compute_offline_geometry_census_v4(
        xodr_by_town=maps, official_xmls=history.xmls(), excluded_manifests=sources, **kwargs)


def test_windows_clearance_lights_official_edges_and_empty_towns(sources):
    # Lights lie *between* 5 m samples, at 39.99 m and exactly 40 m.
    data = xml('<road><signals><signal type="1000001" x="2.5" y="-4961.76"/>'
               '<signal type="W" x="2.5" y="-5161.75"/></signals></road>',
               road(3100), road(3101, 5200.), road(3102, 5400., length=210),
               road(3103, 5600.), road(3104, 5749.99),
               # Distance to closest official route is 155 m, to the -6 m edge 149 m.
               road(3105, -49846.75), road(3106, -49845.75),
               road(3107, 4948.), road(1001, 8000.))
    maps = {"Town12": data, "Town11": town_map(2), "Town13": xml(road()), "Town08": xml()}
    receipt, draft = census(sources, maps, include_draft=True)
    stats = receipt["per_town"]
    assert set(stats) == set(maps)
    assert stats["Town11"]["official_firewall"] == 2
    assert stats["Town13"]["missing_lights"] == 1
    assert stats["Town08"]["candidate_windows"] == 0
    town = stats["Town12"]
    assert town["candidate_windows"] == 11 and town["traffic_light"] == 1
    assert town["shared_road"] == 3 and town["official_firewall"] == 1
    assert town["peer_clearance"] == town["exclusion_clearance"] == 1
    assert town["greedy_independent_families"] == 4
    assert receipt["exclusion_proof"]["traffic_light_clearance_witnessed_m"] == 40.
    assert receipt["stage_mode"] is None and draft is None
    assert receipt["recommendation"] == "INSUFFICIENT_FAMILIES"


def test_census_searches_later_windows_and_applies_caps_after_counting(sources):
    # Only the final sliding window escapes the light behind it.
    raw = xml('<road><signals><signal type="F" x="-30" y="-5001.75"/></signals></road>',
              road(length=210))
    maps = {"Town11": town_map(14), "Town12": town_map(14), "Town13": raw}
    options = dict(allowed_unlisted_towns=["Town11", "Town13"], town_priority=["Town12"])
    receipt = census(sources, maps, **options)
    assert receipt["schema"] == "selection-v4-offline-geometry-census/1"
    assert receipt["simulator_rollouts_executed"] == 0
    assert receipt["sha256"] == make_packet_digest({k: v for k, v in receipt.items() if k != "sha256"})
    assert receipt["recommendation"] == "STAGE_1A_24_FEASIBLE"
    assert receipt["greedy_independent_families"] == 29
    assert receipt["per_town"]["Town13"]["traffic_light"] == 2
    fallback, draft = census(sources, dict(reversed(list(maps.items()))), per_town_cap=8,
                             include_draft=True, **options)
    assert fallback["families_after_cap"] == 17 and fallback["greedy_independent_families"] == 29
    assert fallback["recommendation"] == "STAGE_1B_15_FALLBACK"
    assert draft["stage_mode"] == "stage_1b_15" and draft["dry_run"] and "sha256" not in draft
    assert Counter(r["town"] for r in draft["corridors"]) == dict(Town11=7, Town12=7, Town13=1)
    with pytest.raises(ValueError, match="insufficient independent"):
        build(sources, xodr_by_town=maps, per_town_cap=8, **options)
    with pytest.raises(ValueError):
        build(sources, stage_mode="stage_1b_15", xodr_by_town={"Town11": town_map(15)})
    assert census(sources, {"Town12": town_map(14)})["recommendation"] == "INSUFFICIENT_FAMILIES"


def test_priority_and_geometry_only_order(sources):
    maps = {"Town12": town_map(16, length=225), "Town11": town_map(16, length=225)}
    options = dict(xodr_by_town=maps, allowed_unlisted_towns=["Town11"], stage_mode="stage_1b_15")
    m = build(sources, town_priority=["Town12"], **options)
    assert Counter(r["town"] for r in m["corridors"]) == dict(Town12=8, Town11=7)
    assert all(r["firewall"]["official_routes_checked"] == 0 for r in m["corridors"] if r["town"] == "Town11")
    assert v4.verify_selection_v4_manifest(m) is m
    extracted = [row for town, data in maps.items() for row in v4.extract_xodr_corridor_candidates(town, data)]
    assert build(sources, reversed(extracted), town_priority=["Town12"], **options)["corridors"] == m["corridors"]
    # With both XML inventories, verification repeats the actual window search.
    with patch.object(v4, "_windows", return_value=[]), pytest.raises(ValueError, match="insufficient"):
        v4.verify_selection_v4_manifest(m, xodr_by_town=maps, official_xmls=history.xmls())


def test_invalid_roster_edited_projection_or_xml(sources):
    with pytest.raises(ValueError, match="five"):
        build(sources[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        build(sources + [sources[0]])
    corrupted = deepcopy(sources)
    corrupted[-1]["corridors"][0]["road_ids"].append(99999)
    corrupted[-1]["geometry_sha256"] = make_packet_digest(corrupted[-1]["corridors"])
    with pytest.raises(ValueError, match="projection"):
        build(corrupted)
    for doc in sources:
        invalid = deepcopy(doc["source_documents"])
        if isinstance(invalid, list):
            invalid[0]["sha256"] = "0"*64
        else:
            invalid["sha256"] = "0"*64
        with pytest.raises(ValueError):
            v4.load_exclusion_source_v4(doc["name"], invalid)
    with pytest.raises(ValueError, match="pins"):
        build(sources, official_xmls=history.xmls(-51000.))
    for kwargs in (dict(min_clearance_m=149.99), dict(min_traffic_light_clearance_m=39.99),
                   dict(min_clearance_m=math.nan), dict(per_town_cap=0),
                   dict(town_priority=["Town11", "town11_opt"])):
        with pytest.raises(ValueError):
            build(sources, **kwargs)


def test_resealed_changes_fail_replay(sources):
    manifest = build(sources, stage_mode="stage_1b_15")
    for change in (
        lambda m: m.update(simulator_rollouts_executed=1),
        lambda m: m["exclusion_proof"].update(borrowed_cert_reserves=1),
        lambda m: m["exclusion_proof"]["cert_reserve_corridor_uids"].pop(),
        lambda m: m["corridors"][0].update(criticality_stratum="S2"),
        lambda m: m["scenarios"][0]["criticality_profile"].update(obs_delay_s=1.),
        lambda m: m["exclusion_sources"]["fresh_selection_v3"]["corridors"].pop(),
        lambda m: m["corridors"][0]["upstream_extension"]["route"][9].__setitem__(0, 45.01),
    ):
        altered = deepcopy(manifest)
        change(altered)
        with pytest.raises(ValueError):
            v4.verify_selection_v4_manifest(history.reseal(altered))
    with pytest.raises(ValueError):
        v4.verify_selection_v4_manifest(manifest, expected_excluded_digests={})
    with pytest.raises(ValueError):
        v4.verify_selection_v4_manifest(manifest, xodr_by_town={"Town12": town_map(24) + b"\n"})


def test_forbidden_paths_and_indirect_reads_fail_before_opening(tmp_path):
    forbidden = tmp_path / "halos_eval_only" / "Town12.xodr"
    forbidden.parent.mkdir()
    forbidden.write_bytes(b"unread")
    link = tmp_path / "Town12.xodr"
    link.symlink_to(forbidden)
    with patch.object(Path, "read_bytes", side_effect=AssertionError("unsafe read")):
        for path in (link, forbidden, tmp_path / "bench2drive220.xodr", tmp_path / "episode_1.xodr"):
            with pytest.raises(ValueError, match="FIREWALL_VIOLATION"):
                v4.extract_xodr_corridor_candidates("Town12", path)
        for name in ("HALOS-366.json", "bench2drive_0.0.4_val.json", "episode.json", "shard-3.json",
                     "results.json", "myResults.json", "shardOutput.json", "outcomes.json", "random.jsonl"):
            with pytest.raises(ValueError, match="FIREWALL_VIOLATION"):
                v4.load_exclusion_source_v4("dev_manifest_v2", tmp_path / name)
        with pytest.raises(ValueError, match="FIREWALL_VIOLATION"):
            v4._official([forbidden.with_suffix(".xml"), tmp_path / "bench2drive220.xml"])
        with pytest.raises(ValueError, match="embedded"):
            v4.load_exclusion_source_v4("town11_noncert_bb67939", {"fixtures": ["a.json", "b.json"]})
        with pytest.raises(ValueError, match="town mismatch"):
            v4.extract_xodr_corridor_candidates("Town11", tmp_path / "Town09.xodr")


def test_cli_directory_pairs_byte_pins_and_unsigned_draft(tmp_path):
    script = Path(__file__).resolve().parents[2] / "scripts/hegel_contingency/census_selection_v4_offline.py"
    docs = history.source_documents()
    folder = tmp_path / "town11"
    folder.mkdir()
    pair = docs.pop("town11_noncert_bb67939")
    for i, doc in enumerate(pair):
        (folder / f"fixtures_f{i}.json").write_text(encode_msg(doc))
    bundle = tmp_path / "pair.json"
    bundle.write_text(json.dumps(pair))
    key = "town11_noncert_bb67939"
    assert v4.load_exclusion_source_v4(key, bundle) == v4.load_exclusion_source_v4(key, folder)
    files = []
    for name, stream in zip(("bench2drive220.xml", "bench2drive_0.0.4_val.xml"), history.xmls()):
        path = tmp_path / name
        path.write_text(stream.read())
        files.append(str(path))
    args = [sys.executable, "-B", str(script), "--official-xml", *files, "--town11-noncert", str(folder)]
    docs["fresh_selection_v3"] = history.fresh_manifest()
    for flag, (name, doc) in zip(("--dev-manifest-v2", "--dev-criticality-v1", "--cert-cohort-n120",
                                 "--fresh-selection-v3"), docs.items()):
        path = tmp_path / (name + ".json")
        path.write_text(encode_msg(doc))
        args.extend([flag, str(path)])
    maps = tmp_path / "OpenDrive"
    maps.mkdir()
    town12 = maps / "Town12.xodr"
    town12.write_bytes(town_map(15))
    (maps / "Town12_Opt.xodr").write_bytes(town12.read_bytes())
    output, draft = tmp_path / "census.json", tmp_path / "draft.json"
    cmd = args + ["--xodr-dir", str(maps), "--output-census-json", str(output),
                  "--output-candidate-manifest-json", str(draft)]
    status = decode_msg(subprocess.check_output(cmd))
    receipt, candidate = map(lambda p: decode_msg(p.read_bytes()), (output, draft))
    assert status["draft_written"] and status["simulator_rollouts_executed"] == 0
    assert status["recommendation"] == "STAGE_1B_15_FALLBACK"
    assert output.read_text() == encode_msg(receipt)
    assert receipt["sha256"] == status["sha256"] == make_packet_digest(
        {k: v for k, v in receipt.items() if k != "sha256"})
    assert receipt["exclusion_proof"]["excluded_manifest_digests"]["cert_cohort_n120_v1"] == sha256(
        (tmp_path / "cert_cohort_n120_v1.json").read_bytes()).hexdigest()
    assert "sha256" not in candidate and candidate["dry_run"] and candidate["n_roots"] == 60
    town11 = maps / "Town11.xodr"
    town11.write_bytes(town_map(9))
    output2 = tmp_path / "census2.json"
    cmd = args + ["--xodr", f"Town11={town11}", "--xodr", f"Town12={town12}", "--allowed-unlisted-towns",
                  "Town11", "--output-census-json", str(output2)]
    status = decode_msg(subprocess.check_output(cmd))
    assert status["recommendation"] == "STAGE_1A_24_FEASIBLE" and not status["draft_written"]
    assert set(decode_msg(output2.read_bytes())["per_town"]) == {"Town11", "Town12"}
    assert subprocess.run(cmd, capture_output=True).returncode != 0


def _offline_carla(maps, *, shared_road=False, official_y=-50000.):
    """A straight two-lane map with no Client or server API."""
    from types import SimpleNamespace

    calls = Counter()

    class Waypoint:
        lane_type = "Driving"
        lane_width = 3.5

        def __init__(self, road_id, lane_id, x, y):
            self.road_id, self.lane_id = road_id, lane_id
            self.transform = SimpleNamespace(location=SimpleNamespace(x=x, y=y, z=0.),
                                             rotation=SimpleNamespace(yaw=180. if lane_id > 0 else 0., pitch=0.))

        def next(self, distance):
            assert distance == 5.
            calls["next"] += 1
            p = self.transform.location
            return [Waypoint(self.road_id, self.lane_id, p.x + (distance if self.lane_id < 0 else -distance), p.y)]

        def get_left_lane(self):
            calls["left"] += 1
            p = self.transform.location
            return Waypoint(self.road_id, 1 if self.lane_id == -1 else -1, p.x, p.y - 3.5)

        def get_right_lane(self):
            calls["right"] += 1
            p = self.transform.location
            return Waypoint(self.road_id, -2, p.x, p.y + 3.5)

    class Map:
        def __init__(self, town, xodr_text):
            assert xodr_text == maps[town].read_text()
            self.town = town

        def get_waypoint(self, location, project_to_road=True, lane_type="Driving"):
            assert project_to_road and lane_type == "Driving"
            if location.y < 0:
                assert self.town == "Town12"
                if shared_road and location.x >= 400.:
                    calls["project"] += 1
                    return Waypoint(3000, -2, location.x, official_y + 3.5)
                calls["official"] += 1
                return Waypoint(3000 if shared_road else 999, -1, location.x, official_y)
            calls["project"] += 1
            y = 4950. if self.town == "Town12" else 5005.25
            index = round((location.y - y) / 150.)
            lane_id = -1 if self.town == "Town13" and index in (4, 5) else -2
            return Waypoint(3000 + index, lane_id, location.x, y + 150. * index)

    return SimpleNamespace(Map=Map, Waypoint=Waypoint, calls=calls, LaneType=SimpleNamespace(Driving="Driving"),
                           Location=lambda x, y, z=0.: SimpleNamespace(x=x, y=y, z=z))


@pytest.fixture(scope="module")
def stage1b(tmp_path_factory):
    from importlib.util import module_from_spec, spec_from_file_location
    from types import SimpleNamespace

    script = Path(__file__).resolve().parents[2] / "scripts/hegel_contingency/build_stage1b_manifest_and_crossval.py"
    spec = spec_from_file_location("stage1b_cli", script)
    cli = module_from_spec(spec)
    with patch.dict(sys.modules, carla=None, hegel_contingency=None):
        spec.loader.exec_module(cli)
    folder = tmp_path_factory.mktemp("stage1b")
    documents = dict(history.source_documents(), fresh_selection_v3=history.fresh_manifest())
    files, sources = [], []
    for flag, (name, doc) in zip(("--dev-manifest-v2", "--dev-criticality-v1", "--cert-cohort-n120",
                                  "--town11-noncert", "--fresh-selection-v3"), documents.items()):
        path = folder / (name + ".json")
        path.write_text(json.dumps(doc))
        files.extend([flag, str(path)])
        sources.append(v4.load_exclusion_source_v4(name, path))
    official = [folder / name for name in ("bench2drive220.xml", "bench2drive_0.0.4_val.xml")]
    for path, stream in zip(official, history.xmls()):
        path.write_text(stream.read())
    root = folder / "OpenDrive"
    root.mkdir()
    counts = dict(Town11=7, Town12=2, Town13=6)
    towns = [f"Town{i:02}" for i in range(1, 8)] + ["Town10HD", *counts, "Town15"]
    maps = {town: root / (town + ".xodr") for town in towns}
    lanes = '<laneSection s="0"><right>' + lane(-1) + lane(-2) + '</right></laneSection>'
    single = '<laneSection s="0"><right>' + lane(-1) + '</right></laneSection>'
    for i, (town, path) in enumerate(maps.items()):
        # Exactly 150 m from the last historical Town12 corridor, 150 m
        # between peers, and a light 40 m from the first Town11 segment.
        y = 4944.75 if town == "Town12" else 5000.
        light_y = 4965.25 if town == "Town11" else 100.
        light = f'<signal type="1000020" x="2.5" y="{-light_y}"/>'
        roads = [road(999, -50001.75, length=220+i, lanes=single, signals=light)]
        for j in range(counts.get(town, 0)):
            center = y + 150.*j
            if town == "Town13" and j in (4, 5):
                # An oncoming left lane and a parallel right lane, both starting at base point 13.
                continuation = lane(-1, predecessor=-1)
                side = ("<left>" + lane(1) + "</left><right>" + continuation + "</right>" if j == 4
                        else "<right>" + continuation + lane(-2) + "</right>")
                sections = (single.replace(lane(-1), lane(-1, successor=-1))
                            + '<laneSection s="140">' + side + '</laneSection>')
                roads.append(road(3000+j, center + 3.5, lanes=sections))
            else:
                roads.append(road(3000+j, center, lanes=lanes))
        path.write_bytes(xml(*roads))
    census = v4.compute_offline_geometry_census_v4(
        xodr_by_town=maps, official_xmls=official, excluded_manifests=sources,
        allowed_unlisted_towns=["Town11", "Town13"])
    pin = folder / "census.json"
    pin.write_text(encode_msg(census))
    common = ["--xodr-dir", str(root), "--official-xml", *map(str, official),
              "--census-json", str(pin), "--expected-census-sha256", census["sha256"]]
    manifest = folder / "manifest.json"
    probe = folder / "carla_map_probe.json"
    assert cli.main(["build", *common, *files, "--output-manifest-json", str(manifest)]) == 0
    fake = _offline_carla(maps)
    with patch.dict(sys.modules, carla=fake, hegel_contingency=None):
        assert cli.main(["probe-carla-map", *common, "--manifest-json", str(manifest),
                         "--output-probe-json", str(probe)]) == 0
    assert fake.calls == dict(project=15*41, next=15*(40+4), left=14*5, right=5, official=224)
    return SimpleNamespace(cli=cli, common=common, files=files, manifest_path=manifest, probe_path=probe,
                           manifest=decode_msg(manifest.read_bytes()), probe=decode_msg(probe.read_bytes()),
                           maps=maps, official=official, census=census)


def _verify_cli(stage, output, *, probe=None, common=None):
    return stage.cli.main(["verify-crossval", *(common or stage.common), "--manifest-json",
                           str(stage.manifest_path), "--carla-probe-json", str(probe or stage.probe_path),
                           "--output-receipt-json", str(output)])


def test_stage1b_cli_roundtrip(stage1b, tmp_path, capsys):
    manifest, probe = stage1b.manifest, stage1b.probe
    assert probe["schema"] == v4.PROBE_SCHEMA == "selection-v4-carla-map-probe/2"
    assert probe["official_road_ids"]["Town12"][-1] == [
        dict(road_id=999, lane_id=-1, xyz=[3., -50000., 0.], dist_m=1., is_vertex=True)]
    assert manifest["candidate_source"] == "opendrive" and manifest["stage_mode"] == "stage_1b_15"
    assert Counter(r["town"] for r in manifest["corridors"]) == dict(Town11=7, Town12=2, Town13=6)
    assert Counter(r["criticality_stratum"] for r in manifest["corridors"]) == dict(S0=5, S1=5, S2=5)
    assert (manifest["n_roots"], manifest["episodes_per_arm"], manifest["logical_arm_cells"]) == (60, 240, 1200)
    assert manifest["excluded_manifests"] == stage1b.census["excluded_manifests"]
    assert manifest["exclusion_proof"]["total_unique_excluded_corridor_uids"] == 222
    assert manifest["exclusion_proof"]["borrowed_cert_reserves"] == 0
    assert [len(row["samples"]) for row in probe["corridors"]] == [41] * 15
    path = tmp_path / "receipt.json"
    assert _verify_cli(stage1b, path) == 0
    receipt = decode_msg(path.read_bytes())
    assert path.read_text() == encode_msg(receipt)
    assert receipt["schema"] == v4.CROSSVAL_SCHEMA == "selection-v4-carla-map-crossval/2"
    assert receipt["all_15_passed"] is True
    from hegel_contingency import overlay_v4
    summary = decode_msg(capsys.readouterr().out)
    canonical = overlay_v4.canonical_geometry_receipt_v4(receipt)
    assert summary["packet_sha256"] == receipt["sha256"] != canonical["sha256"]
    assert summary["canonical_registration_digest"] == canonical["sha256"]
    assert summary["geometry_evidence_bundle"] == v4.geometry_evidence_bundle_v4(canonical)
    assert "external_geometry_replay_digest" not in summary
    assert receipt["manifest_sha256"] == manifest["sha256"]
    assert receipt["carla_map_probe_sha256"] == probe["sha256"]
    assert receipt["census_sha256"] == stage1b.census["sha256"]
    assert receipt["excluded_manifest_digests"] == manifest["exclusion_proof"]["excluded_manifest_digests"]
    for doc in (manifest, probe, receipt):
        assert doc["simulator_rollouts_executed"] == 0
        assert doc["sha256"] == make_packet_digest({k: v for k, v in doc.items() if k != "sha256"})
    reports = receipt["corridors"]
    assert [r["corridor_uid"] for r in reports] == [r["corridor_uid"] for r in manifest["corridors"]]
    for report in reports:
        assert report["passed"] is True and report["failures"] == []
        assert report["sha256"] == make_packet_digest({k: v for k, v in report.items() if k != "sha256"})
        assert not any(report["shared_road_ids"].values())
        assert report["metrics"]["matched_successors"] == 40
        assert report["metrics"]["matched_adjacent_successors"] == 4
        assert report["metrics"]["launch_distance_m"] == 56.
        assert report["margins"]["peer_clearance_m"] == 0.
        assert report["margins"]["min_lane_width_m"] == pytest.approx(.7)
    assert reports[0]["margins"]["traffic_light_clearance_m"] == 0.
    assert reports[7]["margins"]["excluded_clearance_m"] == 0.
    assert reports[7]["metrics"]["official_clearance_m"] == 54944.  # Include the -6 m edge.
    with pytest.raises(SystemExit):
        _verify_cli(stage1b, path)  # Receipts are immutable.


def test_geometry_commitment_uses_reviewed_git_object_only(stage1b, tmp_path, monkeypatch):
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    # A newly produced or locally rewritten bundle cannot authorize itself.
    git("init", "--quiet")
    monkeypatch.setattr(v4, "__file__", str(tmp_path / "src/hegel_contingency/selection_v4.py"))
    canonical = v4.canonical_geometry_receipt_v4(_crossval(stage1b, stage1b.probe))
    pin = v4.geometry_evidence_bundle_v4(canonical)
    digest = pin["manifest_sha256"]
    path = tmp_path / v4.GEOMETRY_EVIDENCE_DIRECTORY / (digest + ".json")
    path.parent.mkdir(parents=True)
    path.write_text(encode_msg(pin))
    git("add", str(path))
    with pytest.raises(ValueError, match="independently committed"):
        v4._committed_geometry_evidence_v4(digest)
    git("-c", "user.email=fixture@example.invalid", "-c", "user.name=Fixture",
        "commit", "--no-gpg-sign", "-m", "Pin reconstructed offline geometry")
    path.write_text(encode_msg(dict(pin, canonical_registration_digest="0"*64)))
    assert v4._committed_geometry_evidence_v4(digest) == pin
    with pytest.raises(ValueError, match="independently committed"):
        v4._committed_geometry_evidence_v4("f"*64)


def test_stage1b_cli_rejects_obsolete_crossval_producer(stage1b, tmp_path, capsys):
    output = tmp_path / "receipt.json"
    with patch.object(v4, "CROSSVAL_SCHEMA", "selection-v4-carla-map-crossval/1"), pytest.raises(SystemExit):
        _verify_cli(stage1b, output)
    assert "expected selection-v4-carla-map-crossval/2 receipt" in capsys.readouterr().err
    assert not output.exists()


def test_stage1b_cli_fails_last_lane_and_records_failure(stage1b, tmp_path, capsys):
    data = deepcopy(stage1b.probe)
    data["corridors"][-1]["samples"][-1]["waypoint"]["width_m"] = 2.79
    probe, output = tmp_path / "probe.json", tmp_path / "failure.json"
    probe.write_text(encode_msg(history.reseal(data)))
    assert _verify_cli(stage1b, output, probe=probe) == 1
    receipt = decode_msg(output.read_bytes())
    assert receipt["all_15_passed"] is False and receipt["simulator_rollouts_executed"] == 0
    assert [r["passed"] for r in receipt["corridors"]] == [True]*14 + [False]
    assert receipt["corridors"][-1]["margins"]["min_lane_width_m"] == pytest.approx(-.01)
    summary = decode_msg(capsys.readouterr().out)
    assert summary["packet_sha256"] == receipt["sha256"]
    assert not {"external_geometry_replay_digest", "canonical_registration_digest",
                "geometry_evidence_bundle"}.intersection(summary)
    assert receipt["sha256"] == make_packet_digest({k: v for k, v in receipt.items() if k != "sha256"})


def test_stage1b_cli_rejects_wrong_external_pins(stage1b, tmp_path):
    # Change bytes without changing geometry, including on an unselected map.
    altered_xml = tmp_path / "validation.xml"
    altered_xml.write_bytes(stage1b.official[1].read_bytes() + b"\n")
    maps = tmp_path / "maps"
    maps.mkdir()
    for town, path in stage1b.maps.items():
        (maps / path.name).write_bytes(path.read_bytes() + (b"\n" if town == "Town01" else b""))
    output = tmp_path / "untrusted.json"
    for original, replacement in ((stage1b.official[1], altered_xml), (stage1b.maps["Town01"].parent, maps),
                                  (stage1b.census["sha256"], "0"*64)):
        common = list(stage1b.common)
        common[common.index(str(original))] = str(replacement)
        with pytest.raises(SystemExit):
            _verify_cli(stage1b, output, common=common)
        assert not output.exists()
    files = list(stage1b.files)
    cert = files.index("--cert-cohort-n120") + 1
    changed = tmp_path / "cert.json"
    changed.write_bytes(Path(files[cert]).read_bytes() + b"\n")
    files[cert] = str(changed)
    with pytest.raises(SystemExit):
        stage1b.cli.main(["build", *stage1b.common, *files, "--output-manifest-json", str(output)])
    assert not output.exists()


def test_stage1b_cli_rejects_nonzero_count_and_forbidden_paths(stage1b, tmp_path, capsys):
    probe, output = tmp_path / "probe.json", tmp_path / "receipt.json"
    probe.write_text(encode_msg(history.reseal(dict(stage1b.probe, simulator_rollouts_executed=1))))
    with pytest.raises(SystemExit):
        _verify_cli(stage1b, output, probe=probe)
    forbidden = tmp_path / "episode.json"
    forbidden.symlink_to(stage1b.manifest_path)
    with pytest.raises(SystemExit):
        stage1b.cli.main(["probe-carla-map", *stage1b.common, "--manifest-json", str(forbidden),
                          "--output-probe-json", str(output)])
    assert "FIREWALL_VIOLATION" in capsys.readouterr().err
    assert not output.exists()


def _crossval(stage, probe, manifest=None):
    return v4.cross_validate_selection_v4_corridors(
        manifest or stage.manifest, lambda _: probe, official_xmls=stage.official, xodr_by_town=stage.maps,
        census=stage.census, expected_census_sha256=stage.census["sha256"])


def _stage1b_600m_road(stage1b, sources, tmp_path, *, candidate_y=-50000., alternative_y=-51000.):
    from types import SimpleNamespace

    # The official vertices at x=0..219 use lane -1. Lane -2 only exists
    # at x=400..600, so the entire selected window clears the route by >150 m.
    single = '<laneSection s="0"><right>' + lane(-1) + '</right></laneSection>'
    double = '<laneSection s="0"><right>' + lane(-1) + lane(-2) + '</right></laneSection>'
    maps = dict(stage1b.maps, Town12=tmp_path / "Town12.xodr")
    maps["Town12"].write_bytes(xml(
        road(998, candidate_y - 1.75, length=220, lanes=single, junction=3),
        road(999, alternative_y - 1.75, length=220, lanes=single, signals='<signal type="F" x="2.5" y="-100"/>'),
        road(3000, candidate_y - 1.75, length=600, lanes=single + double.replace('s="0"', 's="400"')),
        road(3001, 5094.75, lanes=double)))
    inputs = dict(xodr_by_town=maps, official_xmls=stage1b.official, excluded_manifests=sources)
    census = v4.compute_offline_geometry_census_v4(**inputs, allowed_unlisted_towns=["Town11", "Town13"])
    manifest = v4.build_stage1b_manifest(**inputs, census=census, expected_census_sha256=census["sha256"])
    stage = SimpleNamespace(manifest=manifest, maps=maps, official=stage1b.official, census=census)
    fake = _offline_carla(maps, shared_road=True, official_y=candidate_y)
    with patch.dict(sys.modules, carla=fake, hegel_contingency=None):
        probe = stage1b.cli._probe(manifest, census, maps, stage.official)
    return stage, probe


def test_stage1b_resealed_official_road_substitution_on_600m_road(stage1b, sources, tmp_path):
    stage, probe = _stage1b_600m_road(stage1b, sources, tmp_path)
    receipt = _crossval(stage, probe)
    assert receipt["all_15_passed"] is False
    assert sum(r["passed"] for r in receipt["corridors"]) == 14
    failed, = [r for r in receipt["corridors"] if not r["passed"]]
    assert failed["town"] == "Town12" and failed["failures"] == ["shared_road_ids"]
    assert failed["metrics"]["official_clearance_m"] == pytest.approx(math.hypot(181., 2.5))
    assert failed["shared_road_ids"]["official"] == [3000]
    assert failed["official_shared_vertex_road_ids"] == [3000]
    assert failed["official_shared_infill_road_ids"] == []
    assert failed["official_min_projection_distance_m_by_road"] == {"3000": 0.}

    for route in probe["official_road_ids"]["Town12"]:
        for observation in route:
            assert observation["road_id"] == 3000
            observation["road_id"] = 999  # Valid driving lane, 1 km away.
    with pytest.raises(ValueError, match="unsealed"):
        _crossval(stage, probe)
    with pytest.raises(ValueError, match="^probe official projection contradicts OpenDRIVE geometry$"):
        _crossval(stage, history.reseal(probe))

    # A coincident junction lane is a possible CARLA answer. Even without
    # any observations naming 3000, its independently sampled footprint vetoes it.
    for route in probe["official_road_ids"]["Town12"]:
        for observation in route:
            observation["road_id"] = 998
    alternate = _crossval(stage, history.reseal(probe))
    assert alternate["all_15_passed"] is False
    assert [r for r in alternate["corridors"] if not r["passed"]] == [failed]


def test_stage1b_closer_candidate_outside_footprint_on_600m_road(stage1b, sources, tmp_path):
    # The first 220 queries lie at y=-50000. Road 3000 is 5 cm beyond
    # the expanded footprint (1.75 + 0.50 m), but 40 cm closer than 999.
    candidate_y, alternative_y = -50000. + 2.30, -50000. + 2.70
    stage, probe = _stage1b_600m_road(stage1b, sources, tmp_path,
                                    candidate_y=candidate_y, alternative_y=alternative_y)
    baseline = _crossval(stage, probe)
    assert baseline["all_15_passed"] is False
    assert sum(r["passed"] for r in baseline["corridors"]) == 14
    failed, = [r for r in baseline["corridors"] if not r["passed"]]
    assert failed["failures"] == ["shared_road_ids"]
    assert failed["metrics"]["official_clearance_m"] == pytest.approx(math.hypot(181., .2))
    assert failed["shared_road_ids"]["official"] == [3000]
    assert failed["official_shared_vertex_road_ids"] == [3000]
    assert failed["official_min_projection_distance_m_by_road"] == {"3000": pytest.approx(2.30)}

    for route in probe["official_road_ids"]["Town12"]:
        for observation in route:
            assert observation["road_id"] == 3000
            observation["road_id"] = 999
            observation["xyz"][1] = alternative_y
            observation["dist_m"] += alternative_y - candidate_y
    assert probe["official_road_ids"]["Town12"][0][0]["dist_m"] == pytest.approx(2.70)
    alternate = _crossval(stage, history.reseal(probe))
    assert alternate["all_15_passed"] is False
    assert alternate["corridors"] == baseline["corridors"]


@pytest.mark.parametrize("candidate, reported, retained", [
    (2.25, .01, True), (2.5, 3., True), (2.5, 2.5, True),
    (2.5 + 1e-9, 2.5, True), (2.5 + 2e-9, 2.5, False), (150., .01, False),
])
def test_official_candidate_distance_boundaries(candidate, reported, retained):
    root = v4._parse(xml(road(3000, candidate - 1.75), road(999, -reported - 1.75)))
    doc = b'<routes><route town="Town11"><waypoint x="0" y="0"/><waypoint x="2" y="0"/></route></routes>'
    observations = [dict(road_id=999, lane_id=-1, xyz=[x, -reported, 0.], dist_m=reported, is_vertex=x != 1)
                    for x in range(3)]
    hits = v4._official_roads("Town11", [doc], [observations], root, {3000})
    expected = {999: reported}
    if retained:
        expected[3000] = candidate
    assert hits.ids == hits.vertices == hits.infill == set(expected)
    assert hits.distances == pytest.approx(expected)


def test_rewritten_official_xyz_and_distance_cannot_hide_a_closer_candidate():
    # The query is 5 cm outside the expanded footprint. The nearest driving
    # projection still counts, and rewriting all three fields must fail.
    root = v4._parse(xml(road(269, -1.75), road(999, 998.25)))
    doc = b'<routes><route town="Town11"><waypoint x="5" y="2.3"/></route></routes>'
    obs = dict(road_id=269, lane_id=-1, xyz=[5., 0., 0.], dist_m=2.3, is_vertex=True)
    assert v4._official_roads("Town11", [doc], [[obs]], root, {269}).vertices == {269}
    obs.update(road_id=999, xyz=[5., 1000., 0.], dist_m=997.7)
    with pytest.raises(ValueError, match="probe official projection contradicts OpenDRIVE geometry"):
        v4._official_roads("Town11", [doc], [[obs]], root, {269})


@pytest.mark.parametrize("height, passed", [(.75, True), (500., False)])
def test_stage1b_adjacent_elevation_even_with_matching_successors(stage1b, height, passed):
    probe = deepcopy(stage1b.probe)
    for sample in probe["corridors"][0]["samples"][28:33]:
        for wp in [sample["adjacent"], *sample["adjacent_next"]]:
            wp["xyz"][2] += height
    receipt = _crossval(stage1b, history.reseal(probe))
    report = receipt["corridors"][0]
    assert receipt["all_15_passed"] is passed
    assert report["metrics"]["matched_adjacent_successors"] == 4
    assert report["metrics"]["max_adjacent_z_error_m"] == height
    assert report["margins"]["max_adjacent_z_error_m"] == .75 - height
    assert report["failures"] == ([] if passed else ["max_adjacent_z_error_m"])


def test_stage1b_rejects_each_bad_corridor_even_with_resealed_observations(stage1b):
    probe = deepcopy(stage1b.probe)
    paths = [r["samples"] for r in probe["corridors"]]
    # Light at x=2.5, 39.99 m from the segment but >40 m from both endpoints.
    for sample in paths[0][:2]:
        sample["waypoint"]["xyz"][1] -= .01
    paths[1][40]["waypoint"]["yaw_deg"] = 1.501
    paths[2][0]["waypoint"]["pitch_deg"] = -2.001
    paths[3][14]["next"][0]["lane_id"] = -3  # Wrong fork at the split.
    paths[4][28]["adjacent"]["width_m"] = 2.799
    paths[5][31]["adjacent_next"].clear()
    paths[6][40]["waypoint"] = None
    paths[7][40]["waypoint"]["xyz"][1] -= .01  # 149.99 m from Fresh Selection-v3.
    paths[8][40]["waypoint"]["road_id"] = 999  # An observed corridor road is also excluded.
    paths[9][3]["waypoint"]["xyz"][1] += .451
    paths[10][31]["adjacent"]["xyz"][1] += .61
    paths[11][9]["waypoint"]["xyz"][0] += .0001  # Less than 56 m from launch.
    paths[12][32]["adjacent"] = None
    paths[13][29]["adjacent"]["driving"] = False
    paths[14][39]["next"].clear()
    receipt = _crossval(stage1b, history.reseal(probe))
    assert receipt["all_15_passed"] is False
    reports = receipt["corridors"]
    expected = ("traffic_light_clearance_m", "max_yaw_error_deg", "max_pitch_deg", "connectedness",
                "min_adjacent_width_m", "adjacent_connectedness", "missing_waypoint",
                "excluded_clearance_m", "shared_road_ids", "max_lateral_drift_m",
                "min_adjacent_offset_m", "launch_distance_m", "missing_adjacent",
                "adjacent_lane", "connectedness")
    for report, key in zip(reports, expected, strict=True):
        assert not report["passed"] and key in report["failures"]
    assert reports[0]["metrics"]["traffic_light_clearance_m"] == pytest.approx(39.99)
    assert reports[7]["metrics"]["excluded_clearance_m"] == pytest.approx(149.99)
    assert reports[8]["shared_road_ids"]["official"] == [999]
    assert reports[9]["metrics"]["peer_clearance_m"] == pytest.approx(149.549)
    assert "peer_clearance_m" in reports[10]["failures"]
    assert "max_projection_residual_m" in reports[9]["failures"]


def test_stage1b_probe_join_preserves_manifest_order(stage1b):
    probe = deepcopy(stage1b.probe)
    probe["corridors"].reverse()
    probe["corridors"][0]["samples"][10]["waypoint"]["width_m"] = 2.79
    receipt = _crossval(stage1b, history.reseal(probe))
    assert [r["corridor_uid"] for r in receipt["corridors"]] == [
        r["corridor_uid"] for r in stage1b.manifest["corridors"]]
    assert [r["passed"] for r in receipt["corridors"]] == [True]*14 + [False]
    # A duplicate in the manifest itself must not collapse two slots into one.
    manifest = dict(stage1b.manifest, corridors=list(stage1b.manifest["corridors"]))
    manifest["corridors"][0] = manifest["corridors"][1]
    with pytest.raises(ValueError):
        v4._crossval_reports(manifest, stage1b.probe, {}, [])


def test_stage1b_rejects_missing_substituted_and_non_numeric_probe_data(stage1b):
    maps = {k: path.read_bytes() for k, path in stage1b.maps.items()}
    xml_docs = [path.read_bytes() for path in stage1b.official]
    for mutate in (
        lambda p: p.update(manifest_sha256="0"*64),
        lambda p: p.update(simulator_rollouts_executed=False),
        lambda p: p["opendrive_sha256_by_town"].pop("Town15"),
        lambda p: p["official_xml_sha256"].reverse(),
        lambda p: p["official_road_ids"]["Town12"].pop(),
        lambda p: p["official_road_ids"]["Town12"][0].clear(),
        lambda p: p["official_road_ids"]["Town12"][0].__setitem__(0, 999),
        lambda p: p["official_road_ids"]["Town12"][0].__setitem__(0, None),
        lambda p: p["official_road_ids"]["Town12"][0][0].update(road_id=None),
        lambda p: p["official_road_ids"]["Town12"][0][0].update(lane_id=-2),
        lambda p: p["official_road_ids"]["Town12"][0][0].update(is_vertex=False),
        lambda p: p["official_road_ids"]["Town12"][0][0].update(is_vertex=1),
        lambda p: p["official_road_ids"]["Town12"][0][0].update(dist_m=.0011),
        lambda p: p["official_road_ids"]["Town12"][0][0].update(xyz=[0., -50000., .501], dist_m=.501),
        lambda p: p["corridors"][0].update(corridor_uid="foreign"),
        lambda p: p["corridors"].__setitem__(0, p["corridors"][1]),
        lambda p: p["corridors"].append(p["corridors"][0]),
        lambda p: p["corridors"].pop(),
        lambda p: p["corridors"][0]["samples"].pop(),
        lambda p: p["corridors"][0]["samples"][0]["waypoint"].update(width_m=True),
        lambda p: p["corridors"][0]["samples"][0]["waypoint"].update(driving=1),
        lambda p: p["corridors"][0]["samples"][0].update(passed=True),
    ):
        probe = deepcopy(stage1b.probe)
        mutate(probe)
        with pytest.raises(ValueError):
            v4._crossval_reports(stage1b.manifest, history.reseal(probe), maps, xml_docs)
    # A single missing extension station cannot be hidden behind a new seal.
    altered = deepcopy(stage1b.manifest)
    altered["corridors"][0]["upstream_extension"]["route"].pop()
    with pytest.raises(ValueError, match="roster"):
        _crossval(stage1b, stage1b.probe, history.reseal(altered))


def test_stage1b_missing_official_waypoint_fails_town(stage1b):
    probe = deepcopy(stage1b.probe)
    with patch.object(stage1b.cli, "_project", return_value=None):
        miss = stage1b.cli._official_projection(None, None, (0., -50000., 0.), True)
    assert miss == dict(road_id=None, lane_id=None, xyz=None, dist_m=None, is_vertex=True)
    probe["official_road_ids"]["Town12"][0][0] = miss
    receipt = _crossval(stage1b, history.reseal(probe))
    assert receipt["all_15_passed"] is False
    for report in receipt["corridors"]:
        assert report["failures"] == (["missing_official_road"] if report["town"] == "Town12" else [])


def test_crossval_distances_include_interiors_and_road_relative_signals():
    line = [(0., 0.), (5., 0.)]
    assert v4._continuous_minimum([line], [[(2.5, 149.99), (2.5, 200.)]]) == 149.99
    assert v4._continuous_minimum([line], [[(2.5, -200.), (2.5, 200.)]]) == 0.
    # These oblique clearances formerly changed the revision seal between Python 3.8 and 3.10.
    for dy in (590.5, 140.5, 2384.):
        assert v4._continuous_minimum([line], [[(-299., dy)]]) == math.sqrt(299.**2 + dy**2)
    lights = ('<signal type="1000002" s="2.5" t="-40"/>'
              '<signal type="F"><positionInertial x="1" y="9"/></signal><signal type="206"/>')
    assert list(v4._replay_lights(v4._parse(xml(road(y=0, signals=lights))))) == [(2.5, 40.), (1., -9.)]


def test_stage1b_checks_official_segment_interior_and_shared_roads(stage1b):
    doc = b"""<routes><route town="Town11"><waypoints>
        <position x="2.5" y="4847.26"/><position x="2.5" y="4849.26"/>
        </waypoints></route></routes>"""
    nodes = v4.ET.fromstring(doc).findall("route/waypoints/position")
    queries = list(stage1b.cli._road_queries(nodes))
    assert queries == [((2.5, 4847.26, 0.), True), ((2.5, 4848.26, 0.), False), ((2.5, 4849.26, 0.), True)]
    official = [[(2.5, 4847.26), (2.5, 4849.26)]]
    root = v4._parse(stage1b.maps["Town11"].read_bytes())
    xyz = [2.5, 5001.75, 0.]
    observations = [dict(road_id=3000, lane_id=-1, xyz=xyz, dist_m=math.dist(p, xyz), is_vertex=vertex)
                    for p, vertex in queries]
    with pytest.raises(ValueError):
        v4._official_roads("Town11", [doc], [observations[::2]], root, {3000})
    ids = v4._official_roads("Town11", [doc], [observations], root, {3000})
    row = stage1b.manifest["corridors"][0]
    samples = stage1b.probe["corridors"][0]["samples"]
    paths = {row["corridor_uid"]: v4._polylines(row, samples)}
    report = v4._corridor_report(row, samples, paths, [], official, ids, [(0., 0.)], set())
    assert report["shared_road_ids"]["official"] == [3000]
    assert report["official_shared_vertex_road_ids"] == report["official_shared_infill_road_ids"] == [3000]
    assert report["official_min_projection_distance_m_by_road"]["3000"] == pytest.approx(152.49)
    assert report["metrics"]["official_clearance_m"] == pytest.approx(149.99)
    assert "official_clearance_m" in report["failures"] and not report["passed"]


def test_official_xodr_hits_survive_an_alternative_junction_projection(stage1b):
    # Every observation legitimately belongs to the steep junction lane 999.
    # Its chord crosses 269 between vertices and ends on 271. Road 270 is overhead.
    root = v4._parse(xml(
        road(999, 7., x=4.25, hdg=-math.pi/2, length=6., junction=3, pitch=cubic("elevation", 1., 1.)),
        road(269, 8.5, length=5., pitch=cubic("elevation", 4.)),
        road(270, 8.5, length=5., pitch=cubic("elevation", 30.)),
        road(271, 11.25, length=5., pitch=cubic("elevation", 7.))))
    doc = b"""<routes><route town="Town11">
        <waypoint x="2.5" y="7" z="1"/><waypoint x="2.5" y="13" z="7"/>
        </route></routes>"""
    nodes = v4.ET.fromstring(doc).findall("route/waypoint")
    observations = [dict(road_id=999, lane_id=-1, xyz=list(p), dist_m=0., is_vertex=vertex)
                    for p, vertex in stage1b.cli._road_queries(nodes)]
    hits = v4._official_roads("Town11", [doc], [observations], root, {269, 270, 271})
    assert hits.ids == {269, 271, 999}
    assert hits.vertices == {271, 999}
    assert hits.infill == {269, 271, 999}
    assert hits.distances == {269: .25, 271: 0., 999: 0.}
    observations[3]["is_vertex"] = True
    with pytest.raises(ValueError, match="invalid official waypoint projection"):
        v4._official_roads("Town11", [doc], [observations], root, {269})


def test_stage1b_checks_lane_identity_and_first_adjacent_heading(stage1b):
    probe = deepcopy(stage1b.probe)
    rows = [r["samples"] for r in probe["corridors"]]
    rows[0][15]["waypoint"]["driving"] = False
    rows[1][0]["waypoint"]["road_id"] = 197  # Historical Town11 road.
    rows[2][0]["waypoint"]["road_id"] = 3003  # Same town as peer.
    rows[4][28]["adjacent"].update(pitch_deg=2.1, yaw_deg=180.)
    for sample in rows[5][28:33]:
        for waypoint in [sample["adjacent"], *sample["adjacent_next"]]:
            waypoint["lane_id"] = -5  # Connected, but not the neighbouring lane.
    rows[6][24]["next"][0]["xyz"][0] += .46
    receipt = _crossval(stage1b, history.reseal(probe))
    reports = receipt["corridors"]
    assert not receipt["all_15_passed"]
    assert "driving_lane" in reports[0]["failures"]
    assert reports[1]["shared_road_ids"]["excluded"] == [197]
    assert reports[2]["shared_road_ids"]["peers"] == reports[3]["shared_road_ids"]["peers"] == [3003]
    assert {"max_adjacent_yaw_error_deg", "max_adjacent_pitch_deg"} <= set(reports[4]["failures"])
    assert "adjacent_lane" in reports[5]["failures"]
    assert reports[6]["margins"]["max_next_residual_m"] == pytest.approx(-.01)


def test_linked_lane_numbers_can_change_across_a_verified_road_boundary(stage1b):
    row = deepcopy(stage1b.manifest["corridors"][0])
    samples = deepcopy(stage1b.probe["corridors"][0]["samples"])
    row["road_ids"][15:] = [777]*11
    for sample in samples:
        for point in (sample["waypoint"], sample["adjacent"], *sample["next"], *sample["adjacent_next"]):
            if point and point["xyz"][0] >= 150.:
                point.update(road_id=777, lane_id=point["lane_id"]-1)
    metrics, failures = v4._sample_metrics(row, samples)
    assert not failures
    assert metrics["matched_successors"] == 40 and metrics["matched_adjacent_successors"] == 4
    samples[30]["waypoint"]["lane_id"] -= 1
    assert "driving_lane" in v4._sample_metrics(row, samples)[1]


# The intermediate road occupies [146,149), inside both the 145..150 m
# sampling interval and the adjacent lane footprint. It is never a 5 m sample.
_LINKED = {
    7000.: (5000, 5001, 5002),   # eligible, ranks second
    7500.: (4000, 1000, 4002),   # retired Fresh Selection road on the connector only
    7720.: (4100, 4101, 4102),   # light 39.99 m from segment interior
    5905.24: (4200, 4201, 4202),  # 149.99 m from last retained Town13 peer
    11050.: (4300, 4301, 4302),  # 50 m from retired Fresh Selection
    8200.: (4400, 4401, 4402),   # 120 m from official route
    8660.: (4500, 4501, 4502),   # official OpenDRIVE road behind another CARLA projection
    9000.: (4600, 4601, 4602),   # eligible, ranks first
}


def _linked_xml(single, double, *, boundaries=(146., 149.)):
    yield road(9998, 8320.-1.75, length=10, lanes=single,
               signals='<signal type="F" x="2.5" y="-7759.99"/>')
    yield road(9999, 8660.-1.75, x=-300., length=10, lanes=single)
    for y, ids in _LINKED.items():
        start = -300. if ids[0] == 4500 else 0.
        for i, (x, end) in enumerate(zip((start, *boundaries), (*boundaries, 200.))):
            lanes = double
            for number in (-1, -2):
                prior = number if i or x < 0 and number == -1 else None
                following = number if i < 2 else None
                lanes = lanes.replace(lane(number), lane(number, predecessor=prior, successor=following))
            if x < 0:
                lanes = (single.replace(lane(-1), lane(-1, successor=-1))
                         + lanes.replace('s="0"', 's="440"'))
            links = ""
            if i:
                links += f'<predecessor elementType="road" elementId="{ids[i-1]}" contactPoint="end"/>'
            if i < 2:
                links += f'<successor elementType="road" elementId="{ids[i+1]}" contactPoint="start"/>'
            fragment = road(ids[i], y-1.75, x=x, length=end-x, lanes=lanes)
            yield fragment.replace("<planView>", f"<link>{links}</link><planView>")


def _submetre_case(stage):
    # The directed traversal crosses road 4601 at [145.3, 145.7]. Neither
    # the five-metre CARLA probe nor any of its one-metre links sees it.
    single = '<laneSection s="0"><right>' + lane(-1) + '</right></laneSection>'
    double = '<laneSection s="0"><right>' + lane(-1) + lane(-2) + '</right></laneSection>'
    fragments = _linked_xml(single, double, boundaries=(145.3, 145.7))
    maps = {k: path.read_bytes() for k, path in stage.maps.items()}
    maps["Town13"] = maps["Town13"].replace(b"</OpenDRIVE>", "".join(fragments).encode() + b"</OpenDRIVE>")

    def substep(wp):
        wp.road_id = 4600 if wp.s < 145.3 else 4601 if wp.s < 145.7 else 4602

    fake = _linked_carla(stage.maps, alter_waypoint=substep)
    town = fake.Map("Town13", stage.maps["Town13"].read_text())
    start = town.get_waypoint(fake.Location(x=0., y=9000.))
    path = [start]
    while len(path) < 41:
        path.append(path[-1].next(5.)[0])
    obs = dict(sign=1, samples=[stage.cli._sample(fake, wp, i, 1) for i, wp in enumerate(path)],
               links=[stage.cli._link(fake, a, b) for a, b in zip(path, path[1:])])
    row = v4._linked_candidate(obs, stage.manifest)
    assert row["family_road_ids"] == [4600, 4602]
    return maps, row, obs


def _submetre_reports(stage, maps, row, obs):
    """Check both selection and a fresh replay with the complete connector inventory."""
    from types import SimpleNamespace

    official = [path.read_bytes() for path in stage.official]
    projections = stage.probe["official_road_ids"]["Town13"]
    candidate = v4._candidate_reports([(row, obs)], stage.manifest, SimpleNamespace(paths=[]),
                                      maps, official, projections)[row["corridor_uid"]]
    manifest, probe = deepcopy(stage.manifest), deepcopy(stage.probe)
    roads = [4600, 4601, 4602]
    manifest["corridors"][9] = dict(row, family_road_ids=roads,
                                    family_uid="family-" + make_packet_digest(["Town13", roads]))
    probe["corridors"][9] = dict(town="Town13", corridor_uid=row["corridor_uid"],
                                  samples=obs["samples"], links=obs["links"])
    replay = v4._crossval_reports(manifest, history.reseal(probe), maps, official)
    assert all(r["passed"] for i, r in enumerate(replay) if i != 9)
    return candidate, replay[9]


@pytest.mark.parametrize("declared,swapped", [("8", True), ("-1", True), ("-1", False), ("9", False)])
def test_direct_road_links_cannot_override_junction_lane_links(stage1b, declared, swapped):
    maps, row, obs = _submetre_case(stage1b)
    root = v4._parse(maps["Town13"])
    root.find("road[@id='4601']").set("junction", declared)
    junction = v4.ET.SubElement(root, "junction", id="8")
    connection = v4.ET.SubElement(junction, "connection", incomingRoad="4600",
                                  connectingRoad="4601", contactPoint="start")
    # Reciprocal direct road links retain -1 -> -1 and -2 -> -2 at 145.3 m.
    for source, target in (("-1", "-2"), ("-2", "-1")):
        v4.ET.SubElement(connection, "laneLink", {"from": source, "to": target if swapped else source})
    maps["Town13"] = v4.ET.tostring(root)
    for report in _submetre_reports(stage1b, maps, row, obs):
        assert not report["passed"]
        assert "linked_opendrive_continuity" in report["failures"]


def test_connector_ownership_applies_even_without_a_road_transition():
    connection = ('<connection incomingRoad="4600" connectingRoad="4601" contactPoint="start">'
                  '<laneLink from="-1" to="-1"/></connection>')
    data = xml(road(4601), f'<junction id="8">{connection}</junction>')
    assert not v4.extract_xodr_corridor_candidates("Town13", data)
    root = v4._parse(data)
    state = (4601, 0, -1)

    def walk():
        return v4._DirectedTopology(root).walk((state, 1.), (state, 2.), 1., set())

    with pytest.raises(ValueError, match="junction membership"):
        walk()
    root.find("road").set("junction", "8")
    assert walk() == (3.5, 0.)
    root.append(v4.ET.fromstring(f'<junction id="9">{connection}</junction>'))
    with pytest.raises(ValueError, match="junction membership"):
        walk()


@pytest.mark.parametrize("source,target,contact", [("4601", "4602", "start"), ("4602", "4601", "end")])
def test_direct_connector_exit_requires_consistent_junction_lane(stage1b, source, target, contact):
    maps, _, _ = _submetre_case(stage1b)
    root = v4._parse(maps["Town13"])
    root.find("road[@id='4601']").set("junction", "8")
    junction = v4.ET.SubElement(root, "junction", id="8")
    entry = v4.ET.SubElement(junction, "connection", incomingRoad="4600",
                             connectingRoad="4601", contactPoint="start")

    def exit_lane():
        return v4._DirectedTopology(root)._next((4601, 0, -1))

    v4.ET.SubElement(entry, "laneLink", {"from": "-2", "to": "-2"})
    with pytest.raises(ValueError):
        exit_lane()
    v4.ET.SubElement(entry, "laneLink", {"from": "-1", "to": "-1"})
    assert exit_lane() == (4602, 0, -1)
    outgoing = v4.ET.SubElement(junction, "connection", incomingRoad=source,
                                connectingRoad=target, contactPoint=contact)
    with pytest.raises(ValueError):
        exit_lane()
    link = v4.ET.SubElement(outgoing, "laneLink", {"from": "-1", "to": "-2"})
    with pytest.raises(ValueError):
        exit_lane()
    link.set("to", "-1")
    if target == "4602":
        # An explicit forward exit also declares 4602 as a connector.
        with pytest.raises(ValueError):
            exit_lane()
        root.find("road[@id='4602']").set("junction", "8")
    assert exit_lane() == (4602, 0, -1)
    incoming = root.find("road[@id='4600']/lanes/laneSection/right/lane[@id='-1']/link/successor")
    incoming.set("id", "-2")
    with pytest.raises(ValueError):
        exit_lane()
    incoming.set("id", "-1")
    v4.ET.SubElement(outgoing, "laneLink", {"from": "-1", "to": "-2"})
    with pytest.raises(ValueError):
        exit_lane()


@pytest.mark.parametrize("lane_id,metric", [(-1, "min_lane_width_m"), (-2, "min_adjacent_width_m")])
def test_submetre_connector_interior_width_veto(stage1b, lane_id, metric):
    maps, row, obs = _submetre_case(stage1b)
    root = v4._parse(maps["Town13"])
    connector = root.find("road[@id='4601']")
    assert float(connector.get("length")) == pytest.approx(.4)
    # 3.5 - 34s + 85s² has width 3.5 at both ends and 0.1 at s = 0.2.
    width = connector.find(f"lanes/laneSection/right/lane[@id='{lane_id}']/width")
    width.attrib.update(b="-34", c="85")
    maps["Town13"] = v4.ET.tostring(root)
    for report in _submetre_reports(stage1b, maps, row, obs):
        assert not report["passed"] and report["failures"] == [metric]
        assert report["metrics"][metric] == pytest.approx(.1, abs=1e-6)
        assert report["margins"][metric] == pytest.approx(-2.7)


def test_submetre_connector_interior_pitch_veto(stage1b):
    maps, row, obs = _submetre_case(stage1b)
    root = v4._parse(maps["Town13"])
    connector = root.find("road[@id='4601']")
    length = float(connector.get("length"))
    assert length == pytest.approx(.4)
    # Two smooth cubic pieces rise 1 cm then fall. The only nonzero
    # extrema of the slope are +0.075 at 0.1 m and -0.075 at 0.3 m.
    profile = connector.find("elevationProfile")
    profile.append(v4.ET.fromstring(cubic("elevation", 0, 0, .75, -2.5)))
    profile.append(v4.ET.fromstring(cubic("elevation", .01, 0, -.75, 2.5, s=.2)))
    records = v4._profile(profile)
    for s in (0., length):
        assert v4._evaluate(records, s) == pytest.approx((0., 0.))
    maps["Town13"] = v4.ET.tostring(root)
    for report in _submetre_reports(stage1b, maps, row, obs):
        assert not report["passed"]
        assert report["failures"] == ["max_adjacent_pitch_deg", "max_pitch_deg"]
        for metric in report["failures"]:
            assert report["metrics"][metric] == pytest.approx(math.degrees(math.atan(.075)))
            assert report["margins"][metric] == pytest.approx(2. - math.degrees(math.atan(.075)))


def test_submetre_connector_veto_in_candidate_and_cross_validation(stage1b):
    from types import SimpleNamespace

    maps, row, obs = _submetre_case(stage1b)
    official = [path.read_bytes() for path in stage1b.official]
    # The official route and retired corridor are both geometrically distant.
    # Only the reconstructed road identity can establish these conflicts.
    route = b'<route town="Town13"><waypoint x="1" y="-50000" road_id="4601"/></route>'
    official[0] = official[0].replace(b"</routes>", route + b"</routes>")
    projections = [[dict(road_id=999, lane_id=-1, xyz=[1., -50000., 0.], dist_m=0., is_vertex=True)]]
    excluded = dict(history.corridor(4601, 20000., "Town13"), corridor_uid="retired")
    candidates = v4._candidate_reports([(row, obs)], stage1b.manifest, SimpleNamespace(paths=[v3._path(excluded)]),
                                       maps, official, projections)
    rejected = candidates[row["corridor_uid"]]
    assert not rejected["passed"]
    assert rejected["traversed_road_ids"] == [4600, 4601, 4602]
    assert rejected["shared_road_ids"] == dict(official=[4601], excluded=[4601], peers=[])
    assert rejected["failures"] == ["shared_road_ids"]

    manifest, probe = deepcopy(stage1b.manifest), deepcopy(stage1b.probe)
    # Even a manifest omitting the connector cannot hide it during fresh replay.
    manifest["corridors"][9] = row
    manifest["exclusion_geometry"]["fresh_selection_v3"].append(excluded)
    probe["official_road_ids"]["Town13"] = projections
    probe["corridors"][9] = dict(town="Town13", corridor_uid=row["corridor_uid"],
                                  samples=obs["samples"], links=obs["links"])
    report = v4._crossval_reports(manifest, history.reseal(probe), maps, official)[9]
    assert report["traversed_road_ids"] == [4600, 4601, 4602]
    assert report["shared_road_ids"] == rejected["shared_road_ids"]
    assert report["failures"] == ["linked_road_ids", "shared_road_ids"]


def test_inconsistent_directed_lane_succession_and_junction_fork(stage1b):
    maps, row, obs = _submetre_case(stage1b)
    root = v4._parse(maps["Town13"])

    def check():
        complete, traversal = v4._complete_candidate(row, obs, v4._DirectedTopology(root))
        return complete, traversal.failures

    source = root.find("road[@id='4600']")
    connector = root.find("road[@id='4601']")
    target = root.find("road[@id='4602']")
    successor = source.find("lanes/laneSection/right/lane[@id='-1']/link/successor")
    successor.set("id", "-2")
    assert "linked_opendrive_continuity" in check()[1]
    successor.set("id", "-1")
    source.find("link/successor").set("contactPoint", "end")
    assert "linked_opendrive_continuity" in check()[1]
    source.find("link/successor").attrib = dict(elementType="junction", elementId="8")
    connector.set("junction", "8")
    target.find("link/predecessor").attrib = dict(elementType="junction", elementId="8")
    junction = v4.ET.SubElement(root, "junction", id="8")
    connection = v4.ET.SubElement(junction, "connection", incomingRoad="4600",
                                  connectingRoad="4601", contactPoint="start")
    for number in ("-1", "-2"):
        v4.ET.SubElement(connection, "laneLink", {"from": number, "to": number})
    complete, failures = check()
    assert not failures and complete["family_road_ids"] == [4600, 4601, 4602]
    # A second connector from a different incoming lane merges into the same exit.
    parallel = deepcopy(connector)
    parallel.set("id", "4603")
    root.append(parallel)
    assert "linked_opendrive_continuity" in check()[1]
    root.remove(parallel)
    # A fork can rejoin within the sub-metre interval before any next() query.
    v4.ET.SubElement(connection, "laneLink", {"from": "-1", "to": "-2"})
    assert "linked_opendrive_continuity" in check()[1]


def test_positive_lane_traverses_sections_in_decreasing_station_order():
    sections = ('<laneSection s="0"><left>' + lane(1, successor=1) + '</left></laneSection>'
                '<laneSection s="100"><left>' + lane(1, predecessor=1) + '</left></laneSection>')
    topology = v4._DirectedTopology(v4._parse(xml(road(lanes=sections))))
    a = topology.locate(dict(road_id=3000, lane_id=1, xyz=[102., 4998.25, 0.], yaw_deg=180.))
    b = topology.locate(dict(road_id=3000, lane_id=1, xyz=[97., 4998.25, 0.], yaw_deg=180.))
    topology.walk(a, b, 5., set())
    with pytest.raises(ValueError):
        topology.walk(b, a, 5., set())
    with pytest.raises(ValueError):
        topology.locate(dict(road_id=3000, lane_id=1, xyz=[102., 4998.25, 0.], yaw_deg=0.))


def test_reverse_traversal_clips_each_section_local_width_polynomial():
    # In the second section the cubic's derivative vanishes at 1/16 and 3/8.
    # Its minimum at the second root is below both endpoints of the record.
    profile = (cubic("width", 3.5) + cubic("width", 3.5, 4.5, -42, 64, s=1.25)
               + cubic("width", 3.5, s=1.75) + cubic("width", .2, s=4.))
    sections = ('<laneSection s="0"><left>' + lane(1, successor=1) + '</left></laneSection>'
                '<laneSection s="100"><left>' + lane(1, width=profile, predecessor=1) + '</left></laneSection>')
    topology = v4._DirectedTopology(v4._parse(xml(road(lanes=sections))))
    state = (3000, 1, 1)
    assert topology.walk((state, 102.), ((3000, 0, 1), 97.), 5., set()) == pytest.approx((2.65625, 0.))
    assert topology.walk((state, 103.), (state, 102.), 1., set()) == (3.5, 0.)
    assert topology.walk((state, 101.5), (state, 101.25), .25, set()) == (3., 0.)


def test_reverse_traversal_clips_road_relative_pitch_at_both_ends():
    lanes = ('<laneSection s="0"><left>' + lane(1, successor=1) + '</left></laneSection>'
             '<laneSection s="100"><left>' + lane(1, predecessor=1) + '</left></laneSection>')
    profile = (cubic("elevation", 0, .1) + cubic("elevation", 0, 0, -.01, s=99.)
               + cubic("elevation", 0, 0, .75, -2.5, s=101.))
    topology = v4._DirectedTopology(v4._parse(xml(road(lanes=lanes, pitch=profile))))
    state = (3000, 1, 1)
    # The slope just before s=101 is -0.04. The following cubic starts
    # flat and reaches its maximum at s=101.1, beyond the clipped walk.
    _, pitch = topology.walk((state, 101.01), ((3000, 0, 1), 99.5), 1.51, set())
    assert pitch == pytest.approx(math.degrees(math.atan(.04)))
    _, pitch = topology.walk((state, 101.2), (state, 101.15), .05, set())
    assert pitch == pytest.approx(math.degrees(math.atan(.05625)))


def test_lane_sign_changes_at_end_to_end_road_contact():
    outgoing = '<laneSection s="0"><right>' + lane(-1, successor=1) + '</right></laneSection>'
    incoming = '<laneSection s="0"><left>' + lane(1, successor=-1) + '</left></laneSection>'
    root = v4._parse(xml(road(1, length=5., lanes=outgoing),
                         road(2, x=10., length=5., hdg=math.pi, lanes=incoming)))
    for node, target in zip(root.findall("road"), ("2", "1")):
        v4.ET.SubElement(v4.ET.SubElement(node, "link"), "successor", elementType="road",
                         elementId=target, contactPoint="end")
    topology = v4._DirectedTopology(root)
    a = topology.locate(dict(road_id=1, lane_id=-1, xyz=[4., 5001.75, 0.], yaw_deg=0.))
    b = topology.locate(dict(road_id=2, lane_id=1, xyz=[6., 5001.75, 0.], yaw_deg=0.))
    roads = {1}
    topology.walk(a, b, 2., roads)
    assert roads == {1, 2}


def _linked_carla(maps, *, rejected_only=False, alter_waypoint=None):
    fake = _offline_carla(maps)

    class LinkedWaypoint(fake.Waypoint):
        is_junction = False

        def __init__(self, x, y, lane_id=-1):
            self.y = y
            self.s = x
            number = _LINKED[y][int(x >= 146.) + int(x >= 149.)]
            super().__init__(number, lane_id, x, y if lane_id == -1 else y+3.5)
            self.transform.rotation.roll = 0.
            # Exhaustion needs the same eight UIDs. Reject both otherwise
            # eligible rows via a real, independently measured footprint defect.
            if rejected_only and lane_id == -2 and y in (7000., 9000.) and x == 150.:
                self.transform.location.z = .751
            if alter_waypoint:
                alter_waypoint(self)

        def next(self, distance):
            assert distance == 5. or 0 < distance <= 1.
            fake.calls["step" if distance <= 1. else "next"] += 1
            x = self.s + distance
            return [LinkedWaypoint(x, self.y, self.lane_id)] if x <= 200. else []

        def previous(self, distance):
            assert distance == 5.
            fake.calls["previous"] += 1
            return [LinkedWaypoint(self.s-distance, self.y)] if self.s >= distance else []

        def get_left_lane(self):
            return None

        def get_right_lane(self):
            return LinkedWaypoint(self.s, self.y, -2)

    class Map(fake.Map):
        def generate_waypoints(self, distance):
            assert self.town == "Town13" and distance == 5.
            return [LinkedWaypoint(x, y) for x in (0., 75.) for y in _LINKED]

        def get_waypoint(self, location, **kwargs):
            x, y = location.x, location.y
            if self.town == "Town11":
                if x < 0:
                    return fake.Waypoint(269, -1, x, y)
                wp = super().get_waypoint(location, **kwargs)
                wp.road_id += 265 - 3000
                return wp
            if self.town == "Town13":
                if x < 0 or y == 8320.:
                    return fake.Waypoint(9999 if x < 0 else 9998, -1, x, y)
                if y in _LINKED:
                    return LinkedWaypoint(x, y)
            return super().get_waypoint(location, **kwargs)

    fake.Map = Map
    return fake


def _historical_uids():
    return tuple("corridor-" + make_packet_digest(["Town13", [[5.*i, y, 0.] for i in range(15, 41)], 1])
                 for y in _LINKED)


def test_turn14_carla_census_pins_and_producer(stage1b):
    cli = stage1b.cli
    historical = cli._turn14_carla_census()
    assert historical["sha256"] == v4.canonical_digest({k: v for k, v in historical.items() if k != "sha256"})
    assert historical["sha256"] == cli.TURN14_CARLA_CENSUS_SHA256 == v4.TURN14_CARLA_CENSUS_SHA256
    assert historical["candidate_source"] == cli.TURN14_CARLA_SOURCE == v4.TURN14_CARLA_SOURCE
    town = historical["per_town"]["Town13"]
    assert tuple(town["corridor_uids"]) == cli.TURN14_TOWN13_UIDS == v4.TURN14_TOWN13_UIDS
    assert len(set(town["corridor_uids"])) == 8
    assert town["candidate_windows"] == v4.TURN14_TOWN13_WINDOWS
    pure = cli._read_sealed(cli._CENSUS, v4.CENSUS_SCHEMA)
    assert historical["official_xml_sha256"] == pure["official_xml_sha256"]
    assert historical["excluded_manifests"] == pure["excluded_manifests"]
    for name, digest in historical["opendrive_sha256_by_town"].items():
        assert pure["opendrive_sha256_by_town"][name] == digest


def test_town13_producer_matches_turn14_v2_candidate_identities(stage1b):
    from test_turn8_overlay_wiring import matrix

    fake = _linked_carla(stage1b.maps)
    road_map = fake.Map("Town13", stage1b.maps["Town13"].read_text())
    uids = [dev2._corridor_uid(dict(row, town="Town13")) for row in matrix._v2_candidates(road_map, 15)]
    assert sorted(uids) == sorted(_historical_uids())
    with patch.object(stage1b.cli, "TURN14_TOWN13_UIDS", tuple(uids)):
        raw = stage1b.cli._raw_candidates(fake, road_map)
    assert len(uids) == raw["candidate_windows"] == 8
    assert uids == [r["corridor_uid"] for r in raw["turn14_audit"]]


def test_town13_extractor_rejects_invalid_linked_windows_before_sealing(stage1b):
    def invalidate(wp):
        # Give each otherwise valid window exactly one geometry defect.
        if wp.lane_id == -1 and wp.s == 147. and wp.y == 7000.:
            wp.lane_width = 2.79  # Only a one-metre substep sees this.
        elif wp.lane_id == -1 and wp.s == 25.:
            if wp.y == 7500.:
                wp.transform.rotation.pitch = 2.01
            if wp.y == 7720.:
                wp.transform.rotation.yaw = -1.51
            if wp.y == 5905.24:
                wp.transform.location.y += .46
        elif wp.lane_id == -2 and wp.s == 150.:
            if wp.y == 11050.:
                wp.transform.location.z = .751
            if wp.y == 8200.:
                wp.lane_type = "Shoulder"
            if wp.y == 8660.:
                wp.lane_width = 2.799
            if wp.y == 9000.:
                wp.transform.location.y += 1.01

    fake = _linked_carla(stage1b.maps, alter_waypoint=invalidate)
    road_map = fake.Map("Town13", stage1b.maps["Town13"].read_text())
    with patch.object(stage1b.cli, "TURN14_TOWN13_UIDS", _historical_uids()), pytest.raises(
            ValueError, match="missing Turn-14"):
        stage1b.cli._raw_candidates(fake, road_map)


@pytest.fixture(scope="module")
def archived_stage1b(stage1b, tmp_path_factory):
    """Reproduce the sole slot-4 rejection with actual synthetic XML and a second map projection."""
    from types import SimpleNamespace

    folder = tmp_path_factory.mktemp("archive")
    single = '<laneSection s="0"><right>' + lane(-1) + '</right></laneSection>'
    double = '<laneSection s="0"><right>' + lane(-1) + lane(-2) + '</right></laneSection>'
    maps = dict(stage1b.maps, Town11=folder / "Town11.xodr", Town13=folder / "Town13.xodr")
    # Road 269 reaches the distant official point, but its second lane starts at x=0.
    roads = [road(999, -50001.75, lanes=single, signals='<signal type="F" x="2.5" y="-100"/>')]
    for i in range(7):
        y = 5000. + 150.*i
        if i == 4:
            roads.append(road(269, y, x=-300., length=500., lanes=single + double.replace('s="0"', 's="300"')))
        else:
            roads.append(road(265+i, y, lanes=double))
    maps["Town11"].write_bytes(xml(*roads))
    maps["Town13"].write_text(stage1b.maps["Town13"].read_text().replace(
        "</OpenDRIVE>", "".join(_linked_xml(single, double)) + "</OpenDRIVE>"))
    added = ('<route town="Town11"><waypoint x="-299" y="5601.75"/></route>'
             '<route town="Town13"><waypoint x="-299" y="8660"/></route>'
             '<route town="Town13"><waypoint x="2.5" y="8320"/></route>')
    official = [folder / stage1b.official[0].name, stage1b.official[1]]
    official[0].write_text(stage1b.official[0].read_text().replace("</routes>", added + "</routes>"))
    candidates = history.candidates()
    candidates[0] = history.corridor(1000, 11000., "Town13")
    fresh = history.build(candidates, official_xmls=official,
                          xodr_by_town={"Town12": history.xodr(), "Town13": history.xodr()})
    files = list(stage1b.files)
    retired = folder / "fresh.json"
    retired.write_text(encode_msg(fresh))
    files[files.index("--fresh-selection-v3")+1] = str(retired)
    sources = [v4.load_exclusion_source_v4(name, path)
               for name, path in zip(v4.EXCLUDED_COUNTS, files[1::2], strict=True)]
    census = v4.compute_offline_geometry_census_v4(
        xodr_by_town=maps, official_xmls=official, excluded_manifests=sources)
    pin = folder / "census.json"
    pin.write_text(encode_msg(census))
    common = [arg for k, v in maps.items() for arg in ("--xodr", f"{k}={v}")]
    common += ["--official-xml", *map(str, official), "--census-json", str(pin),
               "--expected-census-sha256", census["sha256"]]
    manifest_path, failed = folder / "archive.json", folder / "failed.json"
    cli = stage1b.cli
    assert cli.main(["build", *common, *files, "--output-manifest-json", str(manifest_path)]) == 0
    manifest = decode_msg(manifest_path.read_bytes())
    with patch.dict(sys.modules, carla=_linked_carla(maps), hegel_contingency=None):
        probe = cli._probe(manifest, census, maps, official)
    stage = SimpleNamespace(cli=cli, manifest=manifest, maps=maps, official=official, census=census, common=common)
    receipt = _crossval(stage, probe)
    assert [i for i, r in enumerate(receipt["corridors"]) if not r["passed"]] == [4]
    assert receipt["corridors"][4]["shared_road_ids"]["official"] == [269]
    failed.write_text(encode_msg(receipt))
    stage.files = [*files, "--archived-manifest-json", str(manifest_path), "--failed-crossval-json", str(failed)]
    # Pin a synthetic historical CARLA producer independently of each new extraction.
    uids = _historical_uids()
    historical = dict(census, schema="selection-v4-carla-map-offline-census/1",
                      candidate_source="carla_map_v2_candidates_offline",
                      per_town={"Town13": dict(corridor_uids=uids, candidate_windows=8)})
    historical_path = folder / "historical_carla_census.json"
    historical["sha256"] = v4.canonical_digest({k: v for k, v in historical.items() if k != "sha256"})
    historical_path.write_text(encode_msg(historical))
    historical_file_sha = sha256(historical_path.read_bytes()).hexdigest()
    pins = dict(TURN14_CARLA_CENSUS_SHA256=historical["sha256"], TURN14_TOWN13_UIDS=uids)
    with patch.multiple(v4, ARCHIVED_MANIFEST_SHA256=manifest["sha256"], FAILED_CROSSVAL_SHA256=receipt["sha256"],
                        TURN14_TOWN13_WINDOWS=8, **pins), patch.multiple(
            cli, _CARLA_CENSUS=historical_path, _CARLA_CENSUS_FILE_SHA256=historical_file_sha, **pins):
        yield stage


def _extract_town13(stage, folder, *, rejected_only=False):
    path = folder / "carla_map_town13_candidates.json"
    fake = _linked_carla(stage.maps, rejected_only=rejected_only)
    with patch.dict(sys.modules, carla=fake, hegel_contingency=None):
        assert stage.cli.main(["extract-town13-candidates", *stage.common, "--output-candidates-json", str(path)]) == 0
    raw = decode_msg(path.read_bytes())
    assert raw["schema"] == "selection-v4-carla-map-town13-candidates/2"
    assert raw["sha256"] == make_packet_digest({k: v for k, v in raw.items() if k != "sha256"})
    assert raw["simulator_rollouts_executed"] == 0
    assert len(raw["candidates"]) == 8
    assert [r["corridor_uid"] for r in raw["turn14_audit"]] == list(v4.TURN14_TOWN13_UIDS)
    assert fake.calls["step"] > 0 and fake.calls["previous"] > 0
    return ["--candidates-json", str(path), "--expected-candidates-sha256", raw["sha256"]]


def _replacement_roundtrip(stage, folder, command, *extra):
    from hegel_contingency import certification, overlay_v4

    manifest_path = folder / "manifest.json"
    probe_path = folder / "probe.json"
    output = folder / "receipt.json"
    assert stage.cli.main([command, *stage.common, *stage.files, *extra,
                           "--output-manifest-json", str(manifest_path)]) == 0
    with patch.dict(sys.modules, carla=_linked_carla(stage.maps), hegel_contingency=None):
        assert stage.cli.main(["probe-carla-map", *stage.common, "--manifest-json", str(manifest_path),
                               "--output-probe-json", str(probe_path)]) == 0
    assert stage.cli.main(["verify-crossval", *stage.common, "--manifest-json", str(manifest_path),
                           "--carla-probe-json", str(probe_path), "--output-receipt-json", str(output)]) == 0
    manifest, probe, receipt = [decode_msg(path.read_bytes()) for path in (manifest_path, probe_path, output)]
    assert manifest["schema"] == "selection-v4/2"
    assert manifest["exclusion_proof"]["total_unique_excluded_corridor_uids"] == 222
    assert receipt["schema"] == "selection-v4-carla-map-crossval/2"
    assert receipt["stage_mode"] == manifest["stage_mode"]
    assert receipt["all_passed"] is True
    assert receipt["manifest_sha256"] == probe["manifest_sha256"] == manifest["sha256"]
    assert receipt["carla_map_probe_sha256"] == probe["sha256"]
    for doc in (manifest, probe, receipt):
        assert doc["simulator_rollouts_executed"] == 0
        assert doc["sha256"] == make_packet_digest({k: v for k, v in doc.items() if k != "sha256"})
    canonical = overlay_v4.canonical_geometry_receipt_v4(receipt)
    pin = v4.geometry_evidence_bundle_v4(canonical)
    with patch.object(v4, "_committed_geometry_evidence_v4", return_value=pin):
        projection = overlay_v4.project_selection_manifest_v4(manifest, stage="1B")
        assert projection["stage_mode"] == manifest["stage_mode"]
        assert projection["cells_per_arm"] == manifest["episodes_per_arm"]
        assert set(projection["roots"]) == {str(s["root_id"]) for s in manifest["scenarios"]}
        certification.verify_geometry_replay_v4(dict(
            stage="1B", selection_manifest=manifest, geometry_evidence_bundle=pin, external_geometry_replay_receipt=canonical,
            external_geometry_replay_digest=canonical["sha256"], **overlay_v4._geometry_bindings(manifest, projection)))
    inventory = v4.geometry_inventory_v4(manifest)
    assert [r["corridor_uid"] for r in receipt["corridors"]] == list(inventory)
    for row in receipt["corridors"]:
        assert row["passed"] and inventory[row["corridor_uid"]].items() <= row.items()
    return manifest, probe, receipt


def _assert_retained(original, rebuilt, omitted):
    keep = [i for i in range(15) if i not in omitted]
    for key, size in (("corridors", 1), ("scenarios", 4)):
        expected = [row for i, row in enumerate(original[key]) if i//size in keep]
        retained = [row for i, row in enumerate(rebuilt[key]) if rebuilt["n_families"] == 12 or i//size in keep]
        assert len(retained) == len(keep) * size
        assert list(map(encode_msg, retained)) == list(map(encode_msg, expected))


def test_stage1b_2c_linked_replacement_preserves_slot_order_and_all_other_roots(archived_stage1b, tmp_path):
    stage = archived_stage1b
    flags = _extract_town13(stage, tmp_path)
    # The historical ordering puts an eligible candidate before the real winner.
    manifest, probe, receipt = _replacement_roundtrip(stage, tmp_path, "build-2c", *flags)
    revision = manifest["revision"]
    assert revision["candidates_sha256"] == flags[-1] == revision["candidate_evidence"]["sha256"]
    audit = revision["turn14_audit"]
    assert [r["corridor_uid"] for r in audit] == list(v4.TURN14_TOWN13_UIDS)
    assert audit[1]["shared_road_ids"]["excluded"] == [1000]
    assert audit[6]["shared_road_ids"]["official"] == [4500]
    assert [r["rank"] for r in revision["ranked_summary"]] == list(range(1, 9))
    assert [r["report_sha256"] for r in revision["ranked_summary"] if r["eligible"]] == [
        audit[-1]["sha256"], audit[0]["sha256"]]
    for mutate in (lambda rev: rev.update(candidates_sha256="0"*64),
                   lambda rev: rev["ranked_summary"].reverse(),
                   lambda rev: rev["turn14_audit"].pop(),
                   lambda rev: rev["candidate_evidence"]["candidates"].pop()):
        altered = deepcopy(manifest)
        mutate(altered["revision"])
        with pytest.raises(ValueError):
            v4.verify_selection_v4_manifest(history.reseal(altered), official_xmls=stage.official,
                                            xodr_by_town=stage.maps)
    assert manifest["stage_mode"] == "stage_1b_15_2c"
    assert v4.verify_sparse_root_bijection_v4(manifest) == list(range(60))
    assert manifest["candidate_source"] == "opendrive+carla_map_linked"
    assert Counter(r["town"] for r in manifest["corridors"]) == dict(Town11=6, Town12=2, Town13=7)
    assert Counter(r["criticality_stratum"] for r in manifest["corridors"]) == dict(S0=5, S1=5, S2=5)
    assert (manifest["n_families"], manifest["n_roots"], manifest["episodes_per_arm"],
            manifest["logical_arm_cells"]) == (15, 60, 240, 1200)
    _assert_retained(stage.manifest, manifest, {4})
    replacement = manifest["corridors"][4]
    assert replacement["town"] == "Town13" and replacement["criticality_stratum"] == "S1"
    assert replacement["family_road_ids"] == [4600, 4601, 4602]
    assert dev2._all(replacement, "road_ids") == [4600]*30 + [4602]*11
    assert manifest["scenarios"] == v4.build_crossed_scenarios_criticality_v1(manifest["corridors"])
    assert receipt["all_15_passed"] is True and len(receipt["corridors"]) == 15
    linked = next(r for r in probe["corridors"] if r["corridor_uid"] == replacement["corridor_uid"])
    assert {p["road_id"] for p in linked["links"][29]} == {4601, 4602}
    assert linked["samples"][29]["next"][0]["road_id"] == 4602
    assert linked["samples"][29]["adjacent_next"][0]["road_id"] == 4602

    maps = {k: v.read_bytes() for k, v in stage.maps.items()}
    xml_docs = [path.read_bytes() for path in stage.official]
    for mutate, failure in (
        (lambda r: r["samples"][29]["next"].clear(), "connectedness"),
        (lambda r: r["samples"][29]["adjacent_next"].clear(), "adjacent_connectedness"),
        (lambda r: r["samples"][30]["waypoint"].update(road_id=4600), "driving_lane"),
        (lambda r: r["links"][29][1].update(road_id=1000), "shared_road_ids"),
        (lambda r: r["links"][29].clear(), "missing_link"),
    ):
        altered = deepcopy(probe)
        mutate(altered["corridors"][probe["corridors"].index(linked)])
        reports = v4._crossval_reports(manifest, history.reseal(altered), maps, xml_docs)
        assert not reports[4]["passed"] and failure in reports[4]["failures"]
    # Touching centrelines alone cannot prove an OpenDRIVE connection.
    maps["Town13"] = maps["Town13"].replace(b'elementId="4601"', b'elementId="777"').replace(
        b'elementId="4602"', b'elementId="778"')
    reports = v4._crossval_reports(manifest, probe, maps, xml_docs)
    assert "linked_opendrive_continuity" in reports[4]["failures"]


def test_stage1b_2a_preserves_sparse_root_ids_and_matches_automatic_fallback(archived_stage1b, tmp_path):
    stage = archived_stage1b
    flags = _extract_town13(stage, tmp_path, rejected_only=True)
    manifest, _, receipt = _replacement_roundtrip(stage, tmp_path, "build-2a", *flags)
    revision = manifest["revision"]
    report = revision["exhaustion_report"]
    assert v4._seal_matches(report, report["sha256"])
    assert report["ranked_sha256"] == make_packet_digest(revision["ranked_summary"])
    assert report["candidates_sha256"] == flags[-1]
    assert set(report["rejections"]) == set(v4.TURN14_TOWN13_UIDS)
    assert all(report["rejections"].values()) and not any(r["passed"] for r in revision["turn14_audit"])
    assert "max_adjacent_z_error_m" in report["rejections"][v4.TURN14_TOWN13_UIDS[0]]
    altered = deepcopy(manifest)
    altered["revision"].pop("exhaustion_report")
    with pytest.raises(ValueError):
        v4.verify_selection_v4_manifest(history.reseal(altered), official_xmls=stage.official, xodr_by_town=stage.maps)
    assert manifest["stage_mode"] == "stage_1b_12_2a" and manifest["candidate_source"] == "opendrive"
    assert Counter(r["town"] for r in manifest["corridors"]) == dict(Town11=6, Town12=2, Town13=4)
    assert Counter(r["criticality_stratum"] for r in manifest["corridors"]) == dict(S0=4, S1=4, S2=4)
    assert (manifest["n_families"], manifest["n_roots"], manifest["episodes_per_arm"],
            manifest["logical_arm_cells"]) == (12, 48, 192, 960)
    _assert_retained(stage.manifest, manifest, {4, 12, 14})
    assert len(receipt["corridors"]) == 12 and not receipt.get("all_15_passed")
    path = tmp_path / "fallback.json"
    args = ["build-2c", *stage.common, *stage.files, *flags, "--output-manifest-json", str(path)]
    with pytest.raises(SystemExit):
        stage.cli.main(args)
    assert not path.exists()
    assert stage.cli.main([*args, "--auto-fallback"]) == 0
    assert decode_msg(path.read_bytes()) == manifest


@pytest.fixture(scope="module")
def sparse_2a_manifest():
    path = (Path(__file__).resolve().parents[2] / "docs/hegel_contingency/turn16_receipts"
            / "t16_stage1b_manifest_v4_2.json")
    manifest = decode_msg(path.read_bytes())
    assert manifest["sha256"] == "0f6190f64a06bd6f5682ecc5fc9b83ae33d7f52977e7fa22ebd8978db4c5979f"
    return manifest


def test_sparse_root_bijection_preserves_episode_keys_and_runner_seeds(sparse_2a_manifest):
    from types import SimpleNamespace
    from hegel_contingency import overlay_screen

    matrix = overlay_screen._scripts().matrix
    doc = sparse_2a_manifest
    roots = matrix._partition_roots(doc, "selection_v4")
    ids = v4.verify_sparse_root_bijection_v4(doc)
    assert ids == [*range(16), *range(20, 48), *range(52, 56)]
    assert ids == [r["root_id"] for r in roots]
    assert len(set(ids)) == 48
    episodes = {(i, regime, "exogenous") for i in ids for regime in matrix._allowed_regimes("selection_v4")}
    assert len(episodes) == 192
    assert len({(ep, arm) for ep in episodes for arm in ("B0", "B0_emg", "B5", "empty_v3_T1", "V5_full")}) == 960
    positions = [44, 45, 46, 47, 15, 16, 17]
    selected = matrix._selection_v4_root_ids(doc, "44:48,15-17")
    assert selected == [52, 53, 54, 55, 15, 20, 21]
    with pytest.raises(ValueError):
        matrix._selection_v4_root_ids(doc, "15-17,16")
    args = SimpleNamespace(prehistory_s=3.5, follower_cohort="continuous_gap_delayed", tm_port=8000)
    for position, root_id in zip(positions, selected):
        root = roots[position]
        run = matrix._new_run(args, root, "B0", "E", {}, {}, doc["sha256"])
        assert run["seed"] == matrix.fixtures.SEED + root_id
        assert root["variant_uid"] == doc["scenarios"][position]["variant_uid"]


@pytest.mark.parametrize("positions", [[], [0, 16, 16], [-1], [48], [True], [1.0]])
def test_sparse_root_bijection_rejects_bad_positions(sparse_2a_manifest, positions):
    with pytest.raises(ValueError, match="positions"):
        v4.verify_sparse_root_bijection_v4(sparse_2a_manifest, selected_positions=positions)


@pytest.mark.parametrize("change", [
    {"root_id": 16}, {"root_id": 48}, {"root_id": 56}, {"root_id": 21},
    {"root_id": 20.0}, {"seed": 419 + 16}, {"variant_uid": "renumbered"}, {"mechanism": "adj_cut_in"},
])
def test_sparse_root_bijection_rejects_resealed_identity_changes(sparse_2a_manifest, change):
    # Even a shard restricted to position 0 must reject corruption elsewhere.
    doc = sparse_2a_manifest
    scenarios = list(doc["scenarios"])
    scenarios[16] = dict(scenarios[16], **change)
    seal = make_packet_digest(dict(corridor_sha256=doc["corridor_sha256"], scenarios=scenarios))
    altered = history.reseal(dict(doc, scenarios=scenarios, scenario_sha256=seal))
    with pytest.raises(ValueError, match="identity"):
        v4.verify_sparse_root_bijection_v4(altered, selected_positions=[0])


def test_stage1b_2a_rejects_substituted_archive_receipt(archived_stage1b, tmp_path):
    stage = archived_stage1b
    files = list(stage.files)
    index = files.index("--failed-crossval-json") + 1
    altered = decode_msg(Path(files[index]).read_bytes())
    altered["corridors"][0].update(passed=False, failures=["missing_waypoint"])
    history.reseal(altered["corridors"][0])
    files[index] = str(tmp_path / "altered.json")
    Path(files[index]).write_text(encode_msg(history.reseal(altered)))
    flags = _extract_town13(stage, tmp_path, rejected_only=True)
    output = tmp_path / "manifest.json"
    with pytest.raises(SystemExit):
        stage.cli.main(["build-2a", *stage.common, *files, *flags, "--output-manifest-json", str(output)])
    assert not output.exists()
    with patch.object(v4, "FAILED_CROSSVAL_SHA256", altered["sha256"]), pytest.raises(ValueError):
        v4._verify_archive(stage.manifest, altered, stage.census)


def test_stage1b_2c_rejects_substituted_extraction_pins_and_observations(archived_stage1b, tmp_path):
    stage = archived_stage1b
    _, path, _, _ = _extract_town13(stage, tmp_path)
    raw = decode_msg(Path(path).read_bytes())
    for mutate in (
        lambda d: d.update(opendrive_sha256="0"*64),
        lambda d: d["official_xml_sha256"].reverse(),
        lambda d: d.update(simulator_rollouts_executed=1),
        lambda d: d.update(candidate_windows=7),
        lambda d: d.update(candidate_source="opendrive"),
        lambda d: d.update(turn14_census_sha256=stage.census["sha256"]),
        lambda d: d["turn14_audit"].pop(),
        lambda d: d["candidates"][0]["samples"][0]["waypoint"].update(road_id=42),
        lambda d: d["candidates"][0]["links"].__setitem__(0, True),
    ):
        altered = deepcopy(raw)
        mutate(altered)
        history.reseal(altered)
        with pytest.raises(ValueError):
            v4._town13_windows(altered, stage.manifest, altered["sha256"])


def test_stage1b_neither_fallback_can_hide_candidates(archived_stage1b, tmp_path):
    stage = archived_stage1b
    flags = _extract_town13(stage, tmp_path)
    raw = decode_msg(Path(flags[1]).read_bytes())
    output = tmp_path / "forbidden.json"

    def reject(command, options):
        with pytest.raises(SystemExit):
            stage.cli.main([*command, *stage.common, *stage.files, *options, "--output-manifest-json", str(output)])
        assert not output.exists()

    reject(["build-2a"], flags)  # Two admissible replacements remain.
    reject(["build-2c"], [*flags[:-1], "0"*64])
    for command in (["build-2a"], ["build-2c", "--auto-fallback"]):
        reject(command, [])
        for candidates in ([], raw["candidates"][1:-1], [raw["candidates"][1]] * 8):
            altered = history.reseal(dict(raw, candidates=candidates))
            forged = tmp_path / "forged.json"
            forged.write_text(encode_msg(altered))
            reject(command, [flags[0], str(forged), flags[2], altered["sha256"]])


def _r4_junction_pair(root):
    source = root.find("road[@id='4600']")
    target = root.find("road[@id='4602']")
    source.find("link/successor").attrib = dict(elementType="junction", elementId="8")
    target.find("link/predecessor").attrib = dict(elementType="junction", elementId="8")
    connector = root.find("road[@id='4601']")
    connector.set("junction", "8")
    parallel = deepcopy(connector)
    parallel.attrib.update(id="4701", junction="9")
    root.append(parallel)
    for node in (connector, parallel):
        junction = v4.ET.SubElement(root, "junction", id=node.get("junction"))
        connection = v4.ET.SubElement(junction, "connection", incomingRoad="4600",
                                      connectingRoad=node.get("id"), contactPoint="start")
        for number in ("-1", "-2"):
            v4.ET.SubElement(connection, "laneLink", {"from": number, "to": number})


def test_r4_cross_junction_fork_and_independent_exit_collisions(stage1b):
    maps, row, obs = _submetre_case(stage1b)
    root = v4._parse(maps["Town13"])
    _r4_junction_pair(root)
    topology = v4._DirectedTopology(root)
    with pytest.raises(ValueError, match="junction lane mapping"):
        topology._next((4600, 0, -1))
    with pytest.raises(ValueError, match="ambiguous junction exit"):
        topology._next((4601, 0, -1))
    maps["Town13"] = v4.ET.tostring(root)
    for report in _submetre_reports(stage1b, maps, row, obs):
        assert not report["passed"] and "linked_opendrive_continuity" in report["failures"]

    parallel = root.find("road[@id='4701']")
    duplicate = root.find("junction[@id='9']/connection")
    duplicate.set("incomingRoad", "4800")
    duplicate.set("connectingRoad", "4601")
    with pytest.raises(ValueError, match="junction lane mapping"):
        v4._DirectedTopology(root)._connection(8, 4600, -1)
    root.remove(root.find("junction[@id='9']"))
    parallel.set("junction", "-1")
    parallel.find("link/predecessor").set("elementId", "4800")
    with pytest.raises(ValueError, match="ambiguous junction exit"):
        v4._DirectedTopology(root)._next((4601, 0, -1))
    parallel.find("lanes/laneSection/right/lane[@id='-1']/link/successor").set("id", "-3")
    assert v4._DirectedTopology(root)._next((4601, 0, -1)) == (4602, 0, -1)


def test_r4_direct_transition_rejects_independent_junction_claims(stage1b):
    maps, _, _ = _submetre_case(stage1b)
    root = v4._parse(maps["Town13"])
    parallel = deepcopy(root.find("road[@id='4601']"))
    parallel.attrib.update(id="4701", junction="9")
    parallel.find("link/predecessor").set("elementId", "4800")
    root.append(parallel)
    with pytest.raises(ValueError, match="ambiguous junction exit"):
        v4._DirectedTopology(root)._next((4601, 0, -1))
    junction = v4.ET.SubElement(root, "junction", id="9")
    connection = v4.ET.SubElement(junction, "connection", incomingRoad="4600",
                                  connectingRoad="4701", contactPoint="start")
    v4.ET.SubElement(connection, "laneLink", {"from": "-1", "to": "-1"})
    with pytest.raises(ValueError, match="junction entry"):
        v4._DirectedTopology(root)._next((4600, 0, -1))
    assert v4._DirectedTopology(root)._next((4600, 0, -2)) == (4601, 0, -2)


def test_r4_parallel_junction_branches_on_disjoint_driving_lanes(stage1b):
    maps, _, _ = _submetre_case(stage1b)
    root = v4._parse(maps["Town13"])
    _r4_junction_pair(root)
    junction = root.find("junction[@id='8']")
    junction.append(root.find("junction[@id='9']/connection"))
    root.remove(root.find("junction[@id='9']"))
    for connection, unused in zip(junction, ("-2", "-1")):
        connection.remove(connection.find(f"laneLink[@from='{unused}']"))
        connector = root.find(f"road[@id='{connection.get('connectingRoad')}']")
        connector.set("junction", "8")
        connector.find(f"lanes/laneSection/right/lane[@id='{unused}']").set("type", "shoulder")
    topology = v4._DirectedTopology(root)
    for number, connector in ((-1, 4601), (-2, 4701)):
        assert topology._next((4600, 0, number)) == (connector, 0, number)
        assert topology._next((connector, 0, number)) == (4602, 0, number)


def _r4_offset_bump(connector, start=0.):
    lanes = connector.find("lanes")
    lanes.insert(0, v4.ET.fromstring(cubic("laneOffset", 0, 0, .75, -2.5, s=start)))
    lanes.insert(1, v4.ET.fromstring(cubic("laneOffset", .01, 0, -.75, 2.5, s=start+.2)))
    if start:
        lanes.insert(2, v4.ET.fromstring(cubic("laneOffset", 0, s=start+.4)))


@pytest.mark.parametrize("defect", ["cross_junction", "lane_offset"])
def test_r4_stage1b_2c_rejects_rank_seven_connector(stage1b, tmp_path_factory, tmp_path, defect):
    original = _linked_xml

    def modified_roads(single, double):
        root = v4._parse(xml(*original(single, double)))
        if defect == "cross_junction":
            _r4_junction_pair(root)
        else:
            connector = root.find("road[@id='4601']")
            _r4_offset_bump(connector, .3)
            v4.ET.SubElement(connector.find("signals"), "signal", type="F", x="146.5", y="-8959.995")
        return [v4.ET.tostring(node, encoding="unicode") for node in root]

    with patch(f"{__name__}._linked_xml", modified_roads):
        archive = archived_stage1b.__wrapped__(stage1b, tmp_path_factory)
        try:
            stage = next(archive)
            flags = _extract_town13(stage, tmp_path)
            manifest, _, receipt = _replacement_roundtrip(stage, tmp_path, "build-2c", *flags)
        finally:
            archive.close()
    rejected = manifest["revision"]["ranked_summary"][6]
    assert rejected["rank"] == 7 and rejected["corridor_uid"] == _historical_uids()[-1]
    assert not rejected["eligible"]
    if defect == "cross_junction":
        assert "linked_opendrive_continuity" in rejected["failures"]
    else:
        assert rejected["failures"] == ["max_yaw_error_deg", "traffic_light_clearance_m"]
        metrics = manifest["revision"]["turn14_audit"][-1]["metrics"]
        assert metrics["max_yaw_error_deg"] == pytest.approx(math.degrees(math.atan(.075)))
        assert metrics["traffic_light_clearance_m"] <= 39.995
    assert manifest["corridors"][4]["family_road_ids"] == [5000, 5001, 5002]
    assert receipt["all_15_passed"]


def test_r4_submetre_lane_offset_yaw_drift_and_light_clearance(stage1b):
    maps, row, obs = _submetre_case(stage1b)
    root = v4._parse(maps["Town13"])
    connector = root.find("road[@id='4601']")
    v4.ET.SubElement(connector.find("signals"), "signal", type="F", x="145.5", y="-8959.995")
    maps["Town13"] = v4.ET.tostring(root)
    for report in _submetre_reports(stage1b, maps, row, obs):
        assert report["passed"] and report["metrics"]["max_yaw_error_deg"] == 0.
        assert report["metrics"]["traffic_light_clearance_m"] == pytest.approx(40.005)
    _r4_offset_bump(connector)
    maps["Town13"] = v4.ET.tostring(root)
    for report in _submetre_reports(stage1b, maps, row, obs):
        assert report["failures"] == ["max_yaw_error_deg", "traffic_light_clearance_m"]
        metrics = report["metrics"]
        assert metrics["max_yaw_error_deg"] == pytest.approx(math.degrees(math.atan(.075)), abs=1e-10)
        assert metrics["max_lateral_drift_m"] == pytest.approx(.01)
        assert metrics["max_adjacent_yaw_error_deg"] == pytest.approx(0.)
        assert metrics["traffic_light_clearance_m"] == pytest.approx(39.995, abs=1e-10)
        assert metrics["traffic_light_clearance_m"] <= 39.995


@pytest.mark.parametrize("number", [-1, -2])
def test_r4_submetre_width_yaw_above_minimum_width(stage1b, number):
    maps, row, obs = _submetre_case(stage1b)
    root = v4._parse(maps["Town13"])
    element = root.find(f"road[@id='4601']/lanes/laneSection/right/lane[@id='{number}']")
    element.remove(element.find("width"))
    element.append(v4.ET.fromstring(cubic("width", 3.5, 0, 1.5, -5)))
    element.append(v4.ET.fromstring(cubic("width", 3.52, 0, -1.5, 5, s=.2)))
    maps["Town13"] = v4.ET.tostring(root)
    for report in _submetre_reports(stage1b, maps, row, obs):
        metrics = report["metrics"]
        assert metrics["min_lane_width_m"] == pytest.approx(3.5)
        assert metrics["min_adjacent_width_m"] == pytest.approx(3.5)
        yaw = math.degrees(math.atan(.075))
        assert metrics["max_yaw_error_deg"] == pytest.approx(yaw if number == -1 else 0.)
        assert metrics["max_adjacent_yaw_error_deg"] == pytest.approx(
            math.degrees(math.atan(.15))-yaw if number == -1 else yaw)
        assert "max_adjacent_yaw_error_deg" in report["failures"]


def test_r4_two_way_connector_opposite_ends():
    def section():
        forward = lane(-1, predecessor=-1, successor=-1)
        reverse = lane(1, predecessor=1, successor=1)
        return f'<laneSection s="0"><left>{reverse}</left><right>{forward}</right></laneSection>'

    root = v4._parse(xml(*(road(n, x=5.*n, length=5., lanes=section()) for n in (1, 2, 3))))
    first, connector, last = root.findall("road")
    connector.set("junction", "8")
    links = v4.ET.SubElement(connector, "link")
    junction = v4.ET.SubElement(root, "junction", id="8")
    for node, side, back, number, contact, departure in (
        (first, "successor", "predecessor", "-1", "start", "end"),
        (last, "predecessor", "successor", "1", "end", "start"),
    ):
        v4.ET.SubElement(v4.ET.SubElement(node, "link"), side, elementType="junction", elementId="8")
        v4.ET.SubElement(links, back, elementType="road", elementId=node.get("id"), contactPoint=departure)
        connection = v4.ET.SubElement(junction, "connection", incomingRoad=node.get("id"),
                                     connectingRoad="2", contactPoint=contact)
        v4.ET.SubElement(connection, "laneLink", {"from": number, "to": number})
    topology = v4._DirectedTopology(root)
    for source, target, number in ((1, 3, -1), (3, 1, 1)):
        mid = topology._next((source, 0, number))
        assert mid == (2, 0, number)
        assert topology._next(mid) == (target, 0, number)


@pytest.mark.parametrize("shape", [
    '<arc curvature=".01"/>',
    '<spiral curvStart="0" curvEnd=".02"/>',
    '<poly3 a="0" b="0" c=".005" d="0"/>',
    '<paramPoly3 aU="0" bU="2" cU="0" dU="0" aV="0" bV="0" cV=".02" dV="0"/>',
])
def test_r4_curved_opposing_centreline_chord_error(shape):
    lanes = '<laneSection s="0"><left>' + lane(1) + '</left><right>' + lane(-1) + '</right></laneSection>'
    driving = v4._DrivingRoad(v4.ET.fromstring(road(length=2., lanes=lanes, shape=shape)))
    poses = list(driving.centreline(0, 1, 2., 0., primary=-1))
    assert len(poses) > 2
    for _, yaw, aligned in poses:
        assert v4._angle(yaw, aligned) == pytest.approx(0., abs=1e-10)
    for i, ((a, _, _), (b, _, _)) in enumerate(zip(poses, poses[1:])):
        station = 2. - 2.*(i+.5)/(len(poses)-1)
        x, y, h, _, _ = v4._reference(driving.plan[0], station)
        exact = x - 1.75*math.sin(h), -(y + 1.75*math.cos(h))
        assert v4._point_distance(exact, a, b) < 1e-6


def test_r4_shifted_inner_width_and_offset_extrema_across_plan_knots():
    inner = cubic("width", 3.5, -.01)
    outer = cubic("width", 3.5) + cubic("width", 3.5, -.04, .4, s=.1)
    sections = ('<laneSection s="0"><right>' + lane(-1) + '</right></laneSection>'
                '<laneSection s="1"><right>' + lane(-1, width=inner)
                + lane(-2, width=outer) + '</right></laneSection>')
    offset = cubic("laneOffset", 0., .01, s=1.05)
    plan = ('<geometry x="0" y="0" hdg="0" s="0" length="1.15"><line/></geometry>'
            '<geometry x="1.15" y="0" hdg="0" s="1.15" length=".85"><line/></geometry>')
    node = v4.ET.fromstring(road(lanes=sections, offset=offset, length=2., plan=plan))
    poses = list(v4._DrivingRoad(node).centreline(1, -2, 1., 1.3))
    assert {1., 1.05, 1.1, 1.15, 1.3}.issubset({xy[0] for xy, _, _ in poses})
    (x, y), yaw, _ = min(poses, key=lambda pose: pose[0][1])
    assert (x, y, yaw) == pytest.approx((1.2, 5.2465, 0.))


def test_r4_continuous_centreline_checks_retired_peer_and_official_clearances(stage1b):
    from types import SimpleNamespace

    maps, row, obs = _submetre_case(stage1b)
    root = v4._parse(maps["Town13"])
    _r4_offset_bump(root.find("road[@id='4601']"))
    row, traversal = v4._complete_candidate(row, obs, v4._DirectedTopology(root))
    paths = {row["corridor_uid"]: v4._polylines(row, obs["samples"], obs["links"], traversal)}
    retired = SimpleNamespace(points=[(145.5, 8849.995)], roads=set())
    paths["peer"] = [(retired.points, ())]
    official = [[(145.5, 8843.995)]]
    report = v4._corridor_report(row, obs["samples"], paths, [retired], official,
                                 v4._OfficialRoads(set(), set(), set(), {}), [(0., 0.)], set(),
                                 links=obs["links"], traversal=traversal)
    for key in ("excluded_clearance_m", "peer_clearance_m", "official_clearance_m"):
        assert key in report["failures"]
        assert report["metrics"][key] == pytest.approx(149.995, abs=1e-9)
