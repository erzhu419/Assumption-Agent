"""Render an offline M0 handoff from one verified snapshot of the signed artifacts."""

import argparse
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path

from .attestation import verified_snapshot

HANDOFF = "m0_handoff_summary.md"


def _require(condition, label):
    if not condition:
        raise ValueError(f"handoff reconciliation failed for {label}")


def _table(header, rows):
    def row(cells):
        return "| " + " | ".join(map(str, cells)) + " |"

    return "\n".join([row(header), row(["---"] * len(header)), *map(row, rows)])


def _solves(cases):
    clients = [c for case in cases for c in case["details"]["clients"].values()]
    return dict(solved=sum(c["proved"] for c in clients), total=len(clients))


def d2_summary(cases):
    """Count distinct measured hulls and proved clients per physical D2 arm."""
    arms = {}
    for key, case in cases.items():
        stream, prior, block, arm = key.split("/")
        if block == "D2":
            arms.setdefault(arm, {})[stream, prior] = case
    summary = {}
    for arm, rows in sorted(arms.items()):
        measurements = rows["A1", "Corrupt"]["acquisitions"]
        hulls = {tuple(a["context"]) for a in measurements if a["query"] == "measure"}
        _require(len(hulls) == len(measurements), "distinct hull acquisitions")
        summary[arm] = {
            "A1/Corrupt/D2": dict(hulls=len(hulls)),
            "B1/Corrupt/D2": _solves([rows["B1", "Corrupt"]]),
            "B2/Corrupt/D2": _solves([rows["B2", "Corrupt"]]),
            "B/D2": _solves(case for (s, _), case in rows.items() if s.startswith("B")),
        }
    return summary


def _d2(sheet, cases):
    summary = d2_summary(cases)
    _require(summary and summary == sheet["d2_summary"], "D2 acquisitions and solves")
    rows = []
    for arm, entries in summary.items():
        for key, data in entries.items():
            if "hulls" in data:
                count = data["hulls"]
                value = f"{count} hull" if count == 1 else f"{count} hulls"
            else:
                value = f"{data['solved']}/{data['total']}"
            rows.append((f"{key}/{arm}", value))
    return _table(("Run or pool", "Measured hulls or solved clients"), rows)


def _resources(sheet, ledger):
    runs = ledger["runs"].values()
    meters = [m for run in runs for m in run["checker"].values()]
    values = {
        "executions": len(runs),
        "physical_units": sum(r["units"] for r in runs),
        "logical_units": sum(r["units"] * r["logical_copies"] for r in runs),
        "checker_requests": sum(m["calls"] for m in meters),
        "native_compilations": sum(m["compilations"] for m in meters),
        "bundled_compilations": sum(r["bundled_compilations"] for r in runs),
    }
    aliases = {"checker_requests": "checker_calls", "native_compilations": "compilations"}
    for field, value in values.items():
        _require(value == ledger[aliases.get(field, field)] == sheet[field], field)
        if field in aliases and field in ledger:
            _require(ledger[field] == value, field)
    _require(values["native_compilations"] == sum(r["compilations"] for r in runs), "native checks")
    return _table(("Resource", "Total"), values.items())


def _predictions(sheet, ledger, cases, events):
    paid = Counter(row["run"] for row in events if row["event"]["action"]["op"] == "REQUEST_PROBE"
                   and row["event"]["charged"])
    totals = Counter()
    for key, case in cases.items():
        if not key.startswith("A"):
            continue
        details = case["details"]
        groups = details["predictions"].values()
        phases = Counter(p["phase"] for p in groups if p["commitment_digest"])
        _require(phases["probe"] == paid[key] and phases["probe"] + phases["terminal"] == len(groups),
                 f"commitment coverage in {key}")
        counts = dict(prediction_rows_reconciled=sum(len(p["values"]) for p in groups),
                      probe_commitments_reconciled=phases["probe"],
                      terminal_commitments_reconciled=phases["terminal"],
                      fits_reconciled=len(details["fits"]),
                      returns_reconciled=int(Fraction(case["reward"]) == -Fraction(str(details["loss"]["total"]))))
        _require(counts["returns_reconciled"] and all(ledger["runs"][key][k] == v for k, v in counts.items()),
                 f"prediction audit in {key}")
        totals.update(counts)
    labels = dict(prediction_rows_reconciled="Numerically reconstructed predictions",
                  probe_commitments_reconciled="Paid pre-reveal commitment digests",
                  terminal_commitments_reconciled="Unopened terminal commitment digests",
                  fits_reconciled="SVD fits", returns_reconciled="Episode returns")
    rows = []
    for key, label in labels.items():
        _require(totals[key] == ledger[key] == sheet[key], key)
        rows.append((label, f"{sheet[key]:,}/{totals[key]:,}"))
    return _table(("Arena A audit", "Verified / recorded"), rows)


def _links(sheet, ledger, events, certificates, streams):
    by_stream = {s: Counter() for s in streams}
    history = {}
    for row in events:
        key, index, event = row["run"], row["index"], row["event"]
        history[key, index] = event
        link = row["features"]["checked_neg_link"]
        if not link:
            continue
        prior = ledger["runs"][key]["steps"][index]["map_verified_at"]
        _require(prior is not None and prior < index and (key, prior) in history, "prior verification")
        earlier = history[key, prior]
        receipt = earlier["observation"]["receipt"]
        _require(earlier["verdict"] == "T_MINUS_C0" and receipt in certificates[key]["maps"]
                 and receipt["verified"] and receipt["receipt_id"] == link["map_receipt"]
                 and receipt["witness_id"] == link["witness_id"] and link["target_claim"] in receipt["map_targets"],
                 "checked_neg_link receipt")
        stream, _, block, _ = key.split("/")
        counts = by_stream[stream]
        counts.update((block, event["action"]["op"], "prior_verified"))
        counts["refused"] += event["verdict"] == "TRANSPORT_REFUSED"
    total = sum(by_stream.values(), Counter())
    stats = sheet["checked_neg_links"]
    _require(stats == ledger["checked_neg_links"]
             and stats["occurrences"] == stats["prior_verified"] == total["prior_verified"]
             and stats["refused"] == total["refused"], "checked_neg_link counts")
    columns = ("D1", "D2", "Eval", "REUSE_WITNESS", "REQUEST_PROBE", "prior_verified", "refused")
    by_stream["Total"] = total
    return (f"Prior-verified checked_neg_link occurrences **{stats['prior_verified']}/{stats['occurrences']}**\n\n"
            + _table(("Stream", *columns), ((s, *(c[k] for k in columns)) for s, c in by_stream.items())))


def _margins(sheet, training):
    groups = {}
    for arena, table in training.items():
        data = table["opportunities"]
        deltas = data["margin_deltas"]
        _require(deltas == data["prior_verified_margin_deltas"], "D1 margin provenance")
        _require(sum(bool(Fraction(v)) for v in deltas.values()) == sheet["native"][arena]["nonzero_margins"],
                 "D1 nonzero margins")
        for pair, delta in deltas.items():
            groups.setdefault((arena, delta), []).append(pair)
    return _table(("Arena", "Exact margin shift", "Pairs", "Left minus right"),
                  ((a, d, len(pairs), ", ".join(pairs)) for (a, d), pairs in groups.items()))


def _checkpoints(manifest, training, cases):
    streams = manifest["streams"]
    rows = []
    for label in manifest["checkpoints"]:
        policies = {a: t["checkpoints"][label] for a, t in training.items()}
        values = []
        for stream in streams:
            sample = [cases[f"{stream}/{p}/Eval/{label}"] for p in manifest["interventions"]]
            _require(all(c["policy"] == policies[stream[0]] for c in sample), "Eval checkpoint")
            if stream.startswith("A"):
                values.append(-sum(Fraction(c["reward"]) for c in sample) / len(sample))
            else:
                result = _solves(sample)
                values.append(f"{result['solved']}/{result['total']}")
        rows.append((label, *policies.values(), *values))
    return _table(("Checkpoint", *(f"{a} policy" for a in training), *streams), rows)


def _checks(sheet, diagnostics):
    passed = [name for name, d in diagnostics.items() if d["passed"]]
    _require(passed == sheet["diagnostics"] and len(passed) == sheet["diagnostics_passed"], "diagnostics")
    rows = [(name, "PASS" if d["passed"] else "FAIL") for name, d in diagnostics.items()]
    controls = []
    for name in ("T2-04A", "T2-04B", "T2-02"):
        check = sheet["closure_checks"][name]
        if name == "T2-02":
            result = f"tampered_vector_rejected = {check['tampered_vector_rejected']}"
        else:
            result = f"{check['verdict']}, evidence_writes = {check['evidence_writes']}"
        controls.append((name, "PASS" if check["passed"] else "FAIL", result))
    return (_table(("Diagnostic", "Result"), rows) + "\n\n"
            + _table(("Closure check", "Result", "Observation"), controls))


def _report(sheet, raw):
    manifest = json.loads(raw["design_and_split_manifest.json"])
    ledger = json.loads(raw["resource_ledger_176.json"])
    events = [json.loads(line) for line in raw["canonical_event_logs.jsonl"].splitlines()]
    cases = json.loads(raw["per_case_outcomes.json"])
    certificates = json.loads(raw["certificate_and_dependency_index.json"])
    training = json.loads(raw["policy_checkpoints_and_scores.json"])
    diagnostics = json.loads(raw["diagnostics_d01_d11.json"])
    parity = json.loads(raw["replay_support_and_parity_table.json"])
    trust = json.loads(raw["trust_root_and_closure_record.json"])
    _require(cases.keys() == ledger["runs"].keys() == certificates.keys() == parity["traces"].keys(), "run IDs")
    _require(len(parity["mismatches"]) == sheet["flat_exact_mismatches"], "parity")
    for field in ("stage0_protocol_path", "stage0_protocol_sha256"):
        _require(manifest[field] == sheet[field], field)
    return "\n\n".join((
        f"# M0 handoff · {manifest['protocol']} · {sheet['verdict']}",
        f"{sheet['scope']}. Revision `{sheet['git_head_sha']}`. Clean revision **{sheet['criteria']['clean_revision']}**.",
        f"Verified {sheet['attestation']['signing_algorithm']} signature and {len(raw)} artifact hashes. "
        f"Signed payload SHA-256 `{sheet['attestation']['signed_payload_sha256']}`.",
        _table(("Protocol", "SHA-256"), ((sheet[p + "path"], sheet[p + "sha256"])
                                       for p in ("protocol_", "stage0_protocol_"))),
        "## Resource ledger", _resources(sheet, ledger),
        f"Flat-Exact mismatches **{len(parity['mismatches'])}**. Native replay passed **{trust['native_replay']['passed']}**. "
        f"LLM calls **{sheet['llm_calls']}**. Spend **${sheet['spend_usd']}**.",
        "## D2 acquisitions and solves",
        "B/D2 pools all interventions and streams. Corrupt rows are per stream.",
        _d2(sheet, cases),
        "## Negative link provenance", _links(sheet, ledger, events, certificates, manifest["streams"]),
        "## D1 pairwise margin shifts", "Each shift is the full-view margin minus the masked-view margin.",
        _margins(sheet, training),
        "## Frozen Eval checkpoints", "Arena A reports mean loss. Arena B reports clients solved over all clients.",
        _checkpoints(manifest, training, cases),
        "## Prediction reconciliation", _predictions(sheet, ledger, cases, events),
        "## Diagnostics and closure", _checks(sheet, diagnostics),
    )) + "\n"


def render_handoff(out_dir, *, require_clean_git=False):
    """Verify before rendering. No source tree, external archive or signing key is read."""
    out = Path(out_dir)
    sheet, raw = verified_snapshot(out / "m0_decision_sheet.json", require_clean_git=require_clean_git)
    text = _report(sheet, raw)
    path = out / HANDOFF
    _require(not path.is_symlink(), "handoff destination")
    path.write_text(text, encoding="utf-8")
    return text


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--allow-dirty-dev", action="store_true")
    args = parser.parse_args(argv)
    render_handoff(args.out_dir, require_clean_git=not args.allow_dirty_dev)


if __name__ == "__main__":
    main()
