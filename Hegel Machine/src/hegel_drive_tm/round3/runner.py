"""Round 3 IDM-only DEV execution and append-free receipt writer."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
from time import monotonic, process_time

if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
import scipy
import shapely

from .. import allowlist, panel_a, verifier
from ..phase1 import fibers, reaudit_gate0
from ..runner import PACKAGE, TESTS, _seal, encode
from . import alt_sim_v31, discovery, lane_auth, policies_v31, stats
from . import controlled_histories as histories

MODES = ("canary", "cohort_check", "gate_a_idm", "gate_b_idm")
ROOT = allowlist.DATA.parent
PROTOCOL = (ROOT / "workflow/03_diagnosis/batch_002_phase1-twins-and-fchart/attachments"
            / "HegelDrive_TM_Round3_Decision_Protocol.md")


def _sources():
    paths = [PROTOCOL, *PACKAGE.rglob("*.py"), *TESTS.glob("*.py")]
    return {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def _lock(mode, workers, blocks, slots, orders):
    return dict(protocol="Round 3 Stage 3A IDM DEV", mode=mode, workers=workers,
                created=datetime.now(timezone.utc).isoformat(), source=_sources(),
                geometry=allowlist.manifest(), geometry_manifest_sha256=allowlist.MANIFEST_SHA256,
                lane_auth=lane_auth.manifest(), lane_manifest_sha256=lane_auth.MANIFEST_SHA256,
                gate0_allocation_sha256=reaudit_gate0.DIGESTS["lock.json"],
                allocation=[b.lock() for b in blocks], history_slots=[b.token for b in slots],
                schedule=orders, discovery=discovery.LOCK, policies=policies_v31.LOCK,
                E3=alt_sim_v31.LOCK, anchor=histories.ANCHOR_LOCK, narrow=fibers.LOCK,
                widened=histories.CONTROLLED_LOCK, switch=dict(ticks=[20, 98], bits=histories.BITS),
                inference=stats.LOCK, tolerances=verifier.TOLERANCES, query_tol=verifier.QUERY_TOL,
                normal_angle=verifier.NORMAL_ANGLE, audit_normal=verifier.AUDIT_NORMAL_TOL,
                audit_closing=verifier.AUDIT_CLOSING_TOL, tie="censor ego-specific hit",
                clock="process_time", cpu_projection="worker CPU / 24, excludes IPC and setup",
                stop="no early pass, no replacement, unknown endpoints after futility",
                environment=dict(python=platform.python_version(), numpy=np.__version__,
                                 scipy=scipy.__version__, shapely=shapely.__version__,
                                 geos=shapely.geos_version_string, host=platform.node(),
                                 platform=platform.platform(), affinity=sorted(os.sched_getaffinity(0)),
                                 threads_per_worker=1))


def _record(path, value):
    data = encode(value).encode("utf8")
    if path.suffix == ".gz":
        data = gzip.compress(data, compresslevel=1, mtime=0)
    return _seal(path, data)


def _read(path, digest):
    data = path.read_bytes()
    if path.is_symlink() or sha256(data).hexdigest() != digest or path.stat().st_mode & 0o222:
        raise ValueError("unsealed input " + str(path))
    return json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)


def _generate(job):
    """Worker input contains only locked geometry, schedule and geometric anchors."""
    block, orders, slot, mode, path = job
    start = process_time()
    a, b = mode in ("gate_a_idm", "canary"), mode in ("gate_b_idm", "canary")
    proposals = discovery.generate_block(block, orders) if a else []
    address = []
    if a and slot:
        anchor = slot["selected"]["U"]
        address = discovery.address_block(block, anchor["z"] if anchor else None)
    record = histories.generate_fibers(block, slot) if b else None
    invalid = sum(r["invalid"] for r in proposals + address)
    if record:
        invalid += sum(f["diagnostics"]["invalid_witnesses"] for g in record["groups"].values()
                       for f in g["families"].values())
    content = dict(token=block.token, proposals=proposals, address=address, fibers=record)
    digest = _record(path, content)
    return dict(token=block.token, digest=digest, invalid=invalid, proposals=len(proposals),
                proposal_hashes=[r["proposal_hash"] for r in proposals],
                address=[discovery.summary_row(r) for r in address],
                history=histories.history_row(record) if record else None,
                cpu_s=process_time()-start)


def _canary_blind(block, order):
    """Repeat identical synthetic proposals with the online APIs unavailable."""
    from unittest.mock import patch

    arms = ("F_S", "F_L", "F_D", "Z_S", "H_D")
    before = discovery.generate_block(block, [order], arms=arms)
    with patch.object(policies_v31, "_evaluate", side_effect=AssertionError("label access")), \
            patch.object(alt_sim_v31, "evaluate_plan", side_effect=AssertionError("label access")):
        after = discovery.generate_block(block, [order], arms=arms)
    return sum(x["proposal_hash"] != y["proposal_hash"] for x, y in zip(before, after))


def _score(job):
    block, src, digest, dst, canary = job
    data = _read(src, digest)
    if data["token"] != block.token:
        raise ValueError("unpaired donor")
    start = process_time()
    summary, ledger, integrity = [], [], Counter()
    for proposal in data["proposals"]:
        row = discovery.score_proposal(block, proposal)
        summary.append(discovery.summary_row(row))
        ledger.append({k: v for k, v in row.items()
                       if k not in proposal or k in ("proposal_hash", "cpu_s", "calls")})
        worlds = ([row["root"]] if row["root"] else []) + row["probes"]
        integrity.update(histories._integrity([w for w in worlds if "modes" in w]))
    evaluated, panels, costs = {}, {}, Counter()
    record = data["fibers"]
    if record:
        for key, group in record["groups"].items():
            result = evaluated[key] = {}
            costs["generation_cpu_s"] += group["cpu_s"]
            for family in group["families"]:
                force = canary and family == "widened" and "D" in group["selectors"]
                ev = result[family] = histories.evaluate_histories(block, group, family, force_e3=force)
                integrity.update(ev["integrity"])
                for k in ("primary_cpu_s", "E3_cpu_s", "switch_cpu_s"):
                    costs[k] += ev[k]
                costs["E3_panels"] += int(ev["E3"] is not None)
                costs["histories"] += len(ev["worlds"])
        panels = {f: histories.history_row(record, evaluated, f) for f in ("widened", "narrow")}
    digest = _record(dst, dict(token=block.token, proposals_sha256=digest,
                               discovery=ledger, histories=evaluated))
    return dict(token=block.token, digest=digest, summary=summary, history=panels,
                integrity=dict(integrity), costs=dict(costs), cpu_s=process_time()-start)


def _panels(blocks, mode):
    full = discovery.schedule(blocks)
    if mode == "canary":
        parents = list(dict.fromkeys(b.parent for b in blocks))[:2]
        mapped = fibers.select_blocks([b for b in blocks if b.parent in parents], 1)
        synthetic = [panel_a.fixture(i, 6 if i == 2 else 1) for i in range(4)]
        full.update(discovery.schedule(synthetic))
        blocks = synthetic + mapped
        return blocks, blocks, {b.token: full[b.token][:1] for b in blocks}
    return blocks, fibers.select_blocks(blocks), full


def _history_summary(rows):
    result = {}
    for name in histories.SELECTORS:
        counts = Counter()
        panel = [r[name] for r in rows]
        for value in panel:
            for k, v in value.items():
                if isinstance(v, (bool, np.bool_)):
                    counts[k] += int(v)
        result[name] = dict(counts, slots=len(panel),
                            history_counts=dict(Counter(p["count"] for p in panel)))
    return result


def _generate_batches(pool, jobs, anchors, workers, mode, report):
    """Only bounds from geometry and allocation enter the generation phase."""
    generated = []
    for i in range(0, len(jobs), workers):
        if mode == "gate_b_idm":
            bound = stats.possible_b1(anchors, [r["history"] for r in generated])
            if bound["decision"] == "FUTILITY_STOP":
                report["gates"]["B1_upper"] = bound
                report.update(decision="FUTILITY_STOP", unmeasured_slots=len(jobs)-i)
                break
        batch = list(pool.map(_generate, jobs[i:i+workers]))
        generated.extend(batch)
        if any(r["invalid"] for r in batch):
            break
    return generated


def _projection(a, address, b, anchors):
    # The same 400-slot pool and the same 400 requests are reused in the
    # actual studies. Account independently for the two fixed controls.
    costs = {name: sum(r["cpu_s"] for r in a if r["arm"] == name) / anchors["slots"]
             for name in discovery.ARMS}
    pool = 400*anchors["cpu_s"]/anchors["slots"]
    discovery_s = sum(costs[k]*(500 if k in discovery.INDEPENDENT else 4000) for k in costs)
    exact_s = 400*sum(r["cpu_s"] for r in address)/anchors["slots"]
    b_s = 400*sum(b[k] for k in ("generation_cpu_s", "primary_cpu_s", "E3_cpu_s",
                                "switch_cpu_s"))/anchors["slots"]
    return dict(gate_a_cpu_s=pool+discovery_s+exact_s, gate_a_24_core_s=(pool+discovery_s+exact_s)/24,
                gate_b_cpu_s=pool+b_s, gate_b_24_core_s=(pool+b_s)/24, per_arm_cpu_s=costs,
                assumption="ideal scaling at measured CPU, including forced canary E3. "
                "Excludes overhead, early stops and unobserved switch cost.")


def _finish(out, report, hashes):
    hashes["report.json"] = _record(out/"report.json", report)
    lines = ["# HegelDrive TM Round 3", "", f"IDM DEV · {report['mode']} · {report['decision']}",
             "", f"Measured wall time was {report['wall_s']:.2f} seconds.",
             f"The anchor panel used {report['anchors']['slots']} slots and zero planner calls.",
             "", "| Selector | Accepted | Rate |", "|---|---:|---:|"]
    for name, count in report["anchors"]["accepted"].items():
        lines.append(f"| {name} | {count} | {report['anchors']['rates'][name]:.2%} |")
    for gate, result in report["gates"].items():
        lines.append(f"\n{gate} **{result['decision']}**")
    lines += ["", "Unmeasured endpoints remain unknown. Native PDM qualification is pending.",
              "", f"Lock `{hashes['lock.json']}`", "", f"Report `{hashes['report.json']}`"]
    hashes["receipt.md"] = _seal(out/"receipt.md", ("\n".join(lines)+"\n").encode())
    content = "".join(f"{digest}  {key}\n" for key, digest in sorted(hashes.items()))
    _seal(out/"SHA256SUMS", content.encode())


def _score_batches(blocks, out, manifest, canary, workers, hashes, report):
    a_rows, b_rows = [], {"narrow": [], "widened": []}
    costs = Counter()
    integrity = Counter(report["integrity"])
    lane_auth.load_pack()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for offset in range(0, len(blocks), workers):
            batch = blocks[offset:offset+workers]
            jobs = [(b, out/"generation"/(b.token+".json.gz"), manifest[b.token]["digest"],
                     out/"labels"/(b.token+".json.gz"), canary) for b in batch]
            for result in pool.map(_score, jobs):
                hashes["labels/"+result["token"]+".json.gz"] = result["digest"]
                a_rows.extend(result["summary"])
                for f, row in result["history"].items():
                    b_rows[f].append(row)
                costs.update(result["costs"])
                integrity.update(result["integrity"])
            if any(integrity.values()):
                report.update(decision="FAIL", reason="execution integrity")
                break
            if not canary:
                failed = (stats.futility_a(a_rows) if a_rows else
                          stats.futility_b(b_rows["widened"]))
                if failed:
                    report.update(decision="FUTILITY_STOP", impossible=failed)
                    break
    report.update(integrity=dict(integrity), history_costs=dict(costs))
    if a_rows:
        report["discovery"] = discovery.discovery_report(a_rows)
        report["runs"] = len(a_rows)
    if b_rows["widened"]:
        report["histories"] = {f: _history_summary(rows) for f, rows in b_rows.items()}
        report["history_slots_scored"] = len(b_rows["widened"])
    return a_rows, b_rows["widened"], costs


def run(mode, workers, out):
    if mode not in MODES or workers < 1:
        raise ValueError("unlocked mode or worker count")
    start = monotonic()
    canary = mode == "canary"
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    blocks, slots, orders = _panels(reaudit_gate0.frozen_blocks(), mode)
    lock = _lock(mode, workers, blocks, slots, orders)
    hashes = {"lock.json": _record(out/"lock.json", lock)}
    gates = {}
    report = dict(mode=mode, decision="UNKNOWN", gates=gates, workers=workers,
                  integrity=dict(invalid_witnesses=0, proposal_mismatches=0),
                  scope="IDM-side DEV only. No cross-planner pass.")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        anchors = list(pool.map(histories.anchor_pool, slots))
        hashes["anchors.json"] = _record(out/"anchors.json", anchors)
        report["anchors"] = histories.overlap_report(anchors)
        if not canary:
            gates["B0"] = stats.gate_b0(report["anchors"])
            if mode == "cohort_check" or gates["B0"]["decision"] != "PASS":
                report["decision"] = gates["B0"]["decision"]
        if report["decision"] == "UNKNOWN":
            (out/"generation").mkdir()
            inputs = {s["token"]: s for s in anchors}
            if mode == "gate_b_idm":
                blocks = slots
            jobs = [(b, orders[b.token], inputs.get(b.token), mode,
                     out/"generation"/(b.token+".json.gz")) for b in blocks]
            generated = _generate_batches(pool, jobs, anchors, workers, mode, report)
            if canary:
                fixture = blocks[2]
                report["integrity"]["proposal_mismatches"] = pool.submit(
                    _canary_blind, fixture, orders[fixture.token][0]).result()
            manifest = {r["token"]: r for r in generated}
            if (len(manifest) != len(blocks) and report["decision"] == "UNKNOWN"
                    and not any(r["invalid"] for r in generated)):
                raise ValueError("incomplete generation")
            for token, r in manifest.items():
                hashes["generation/"+token+".json.gz"] = r["digest"]
            hashes["generation.json"] = _record(out/"generation.json", manifest)
            report["integrity"]["invalid_witnesses"] = sum(r["invalid"] for r in generated)
            report["generation_cpu_s"] = sum(r["cpu_s"] for r in generated)
            address = [x for r in generated for x in r["address"]]
            if address:
                report["addressability"] = discovery.address_report(address)
            if any(report["integrity"].values()):
                report.update(decision="FAIL", reason="generation integrity")
            elif mode == "gate_b_idm":
                support = [r["history"] for r in generated]
                report["generated_support"] = _history_summary(support)
                if len(support) == 400:
                    gates["B1_generation"] = stats.gate_b1(support, before_scoring=True)
                    gates["B1_upper"] = stats.possible_b1(anchors, support)
                    if gates["B1_upper"]["decision"] != "PASS":
                        report["decision"] = "FUTILITY_STOP"
    report["before_scoring_wall_s"] = monotonic()-start
    if report["decision"] == "UNKNOWN":
        manifest = _read(out/"generation.json", hashes["generation.json"])
        (out/"labels").mkdir()
        a, b, costs = _score_batches(blocks, out, manifest, canary, workers, hashes, report)
        if report["decision"] == "UNKNOWN":
            if canary:
                report["projection"] = _projection(a, address, costs, report["anchors"])
                report["decision"] = "PASS"
            elif mode == "gate_a_idm":
                gates.update(A=stats.gate_a_idm(a), legacy=stats.legacy_idm(a), C=stats.gate_c_idm(a))
                report["decision"] = gates["A"]["decision"]
            else:
                gates.update(B1=stats.gate_b1(b), B2=stats.gate_b2_idm(b),
                             B3=stats.gate_b3_idm(b), B4=stats.gate_b4_idm(b))
                report["decision"] = ("PASS" if all(g["decision"] == "PASS" for g in gates.values())
                                      else "FAIL")
    if _sources() != lock["source"]:
        raise ValueError("source changed during run")
    report["wall_s"] = monotonic()-start
    _finish(out, report, hashes)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=MODES)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.mode, args.workers, args.out)
    print(encode(dict(mode=args.mode, decision=report["decision"], out=str(args.out),
                      wall_s=report["wall_s"], integrity=report["integrity"],
                      anchors=report["anchors"]["accepted"], projection=report.get("projection"))))


if __name__ == "__main__":
    main()
