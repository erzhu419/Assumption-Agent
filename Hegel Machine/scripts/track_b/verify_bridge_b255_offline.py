"""Rehearse the inactive B255 bridge against sealed evidence and synthetic rows only."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from hegel_machine.track_b.bridge_b255 import (
    B, CAPS, HOLDS, PROTOCOL, canonical, digest, pair_name, require, simulate_rows,
)
from hegel_machine.track_b.bridge_eval import evaluate_days, load_knots
from hegel_machine.track_b.bridge_ledger import DryRunJournal, build_ledger, order_commitment, refuse_live
from hegel_machine.track_b.bridge_replay import fixture_timing, public_trace, replay, request_envelopes, shadow_audit
from hegel_machine.track_b.bridge_timing import audit_plans, host_allowance
from hegel_machine.track_b.p0_closure import PILOT_DIR


OUTPUT = PILOT_DIR / "bridge_b255"
# Synthetic dates and fixed rehearsal seed only. No booking or future order release.
DATES = dict(B1="2026-12-01T11:00Z", B2="2026-12-02T11:00Z", B3="2026-12-03T11:00Z", B4="2026-12-04T11:00Z")
SEED = 20261220


def _write(path, value):
    data = canonical(value) + b"\n"
    with path.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    return sha256(data).hexdigest()


def _privacy(rows):
    checked = set()
    for arm in ("align", "probe"):
        prefix = next(r for r in rows if r["label"] == arm + "/prefix")
        diagnostic = next(r for r in rows if r["label"] == "probe/diagnostic") if arm == "probe" else None
        original = canonical(public_trace(arm, prefix, diagnostic))
        for field in (prefix.keys() - {"vis_3"}) | {"seed", "id", "previous_arm", "restoration", "private_state"}:
            first = dict(prefix, **{field: object()})
            second = None if diagnostic is None else dict(diagnostic, **{field: object()})
            require(canonical(public_trace(arm, first, second)) == original, "private projection changed")
            checked.add(field)
    return sorted(checked)


def _branches(knots):
    cases = {}
    for first in (False, True):
        for action in (-B, 0, B):
            name = pair_name(first, action)
            rows = simulate_rows(name, knots)
            trial = replay(name, rows, knots)
            require(trial["received"] == 5 and trial["passed"] == (action == B)
                    and trial["public"]["probe"]["decision"]["ticks"] == action
                    and trial["objective_audit_passed"], "unexpected B4 branch outcome")
            cases[name] = dict(shadow=shadow_audit(first, action, knots), counterfactual=True,
                               discrimination_passed=trial["discrimination_passed"],
                               private_fields_perturbed=_privacy(rows), D_lock=trial["D_lock"])
    return cases


def _scenario(stage, ledger, order, knots, fail_at=None):
    """A separate journal for each counterfactual. No progression after detection."""
    journal_dir = stage / (fail_at or "positive")
    journal_dir.mkdir()
    journal = DryRunJournal(journal_dir, ledger, order)
    days, screens, files = {}, {}, {}
    for block, cap in CAPS.items():
        name = pair_name(order["probe_first"], B) if block == "B4" else block
        payload = canonical(request_envelopes(name, simulate_rows(name, knots)))
        timing = fixture_timing(name)
        before = journal.snapshot()["wallet"]
        start = perf_counter()
        journal.begin(block, when=DATES[block], wallet=before, fresh=True)
        responses = json.loads(payload)
        if fail_at == block:
            rows = [row for response in responses for row in response]
            if block == "B4":
                next(r for r in rows if r["label"] == "probe/prefix")["vis_3"] = 0
            elif block == "B1":
                next(r for r in rows if r["label"].endswith("challenge/witness"))["vis_3"] += 20
            else:
                next(r for r in rows if r["label"].endswith("/cell"))["ir_3"] = 719
        trial = replay(name, responses, knots, timing=timing)
        require(trial["passed"] == (block != fail_at), "unexpected rehearsal result")
        if block == fail_at == "B4":
            require(not trial["diagnostic_reached"], "failed prefix did not stop pair")
        if block == fail_at and block in ("B2", "B3"):
            require(trial["received"] == 1, "advanced after failed sweep")
        # Only envelopes actually reached by replay can enter the journal.
        receipt = journal.reconcile(block, wallet_after=before-cap, charge=cap, refund=0, passed=trial["passed"],
                                    rows=responses[:trial["received"]], plan_name=name, timing=timing, screen=trial)
        if block in ("B2", "B3") and trial["passed"]:
            days[block] = trial
        if block == "B3" and trial["passed"]:
            screens["two_day"] = evaluate_days(days["B2"], days["B3"], receipts=journal.snapshot()["records"])
            require(screens["two_day"]["passed"], "failed two-day screen")
        screens[block] = dict(passed=trial["passed"], name=name, requests=trial["received"],
                              synthetic_wallet_debit=receipt["net_debit"],
                              raw_sha256=receipt["raw_sha256"], host_bound_s=host_allowance(name))
        if fail_at is None or fail_at == block:
            prefix = block if fail_at is None else f"failure_{block}"
            screen_out = {k: v for k, v in trial.items() if k not in ("private", "public")}
            for field, value in (("private", trial["private"]), ("screen", screen_out), ("public", trial["public"])):
                filename = f"{prefix}_{field}.json"
                files[filename] = _write(stage / filename, value)
        # Persist the tested ceiling only. Runtime sampling noise cannot alter a successful manifest.
        require(perf_counter() - start <= host_allowance(name), "host allowance exceeded, review required")
        if block == fail_at:
            break
    state = journal.snapshot()
    require(state["frozen"] == (fail_at is not None)
            and state["gross_reserved"] == ledger["blocks"][fail_at or "B4"]["cumulative_cap"],
            "rehearsal exceeded intended gross")
    return dict(screens=screens, journal=state, files=files)


def _verify_exports(directory, success, failures):
    """Reconstruct all eight sealed screens from the exact files about to be published."""
    records = success["journal"]["records"]
    days = {}
    for block in CAPS:
        failed = failures[block]["journal"]["records"][block]
        for prefix, receipt in ((block, records[block]), (f"failure_{block}", failed)):
            screen, private, public = (json.loads((directory / f"{prefix}_{part}.json").read_bytes())
                                       for part in ("screen", "private", "public"))
            full = dict(screen, private=private, public=public)
            require(digest(full) == receipt["screen_sha256"], f"changed {prefix} export")
            if prefix in ("B2", "B3"):
                days[block] = full
    combined = evaluate_days(days["B2"], days["B3"], receipts=records)
    require(combined.get("b255_evaluator_screen_passed") is True
            and combined == success["screens"]["two_day"], "published days failed receipt verification")


def verify():
    ledger = build_ledger()
    order = order_commitment(ledger, SEED)
    try:
        refuse_live(ledger)
    except PermissionError:
        pass
    else:
        raise ValueError("live guard failed")
    knots = load_knots(PILOT_DIR / "live_lt_aeon_dlpv_c3_v2/pilot_calibration.json")
    manifest, timing = audit_plans()
    require(OUTPUT.resolve() == OUTPUT, "redirected output")
    OUTPUT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT) as directory:
        stage = Path(directory)
        files = {}
        for filename, value in (("bridge_ledger_inactive_v1.json", ledger), ("order_commitment.json", order),
                                ("plan_manifest.json", manifest), ("timing_watchdog_audit.json", timing),
                                ("branch_audit.json", _branches(knots))):
            files[filename] = _write(stage / filename, value)
        success = _scenario(stage, ledger, order, knots)
        failures = {block: _scenario(stage, ledger, order, knots, block) for block in CAPS}
        _verify_exports(stage, success, failures)
        for run in (success, *failures.values()):
            files.update(run.pop("files"))
        summary = dict(**HOLDS, bridge_protocol=PROTOCOL, synthetic=True, transport=False, spend=0,
                       order=order, prefix_decision_required=True, q4_accepted=False,
                       timing_comparisons=timing["comparisons"], positive=success, negative=failures,
                       host_allowances_verified=True, round_trip_verified=True, rehearsal_passed=True, sha256=files)
        require(digest(ledger) == digest(build_ledger()), "preflight changed during rehearsal")
        _write(stage / "rehearsal_summary.json", summary)
        # Publish the summary last. A partial replacement cannot verify against its hashes.
        for name in [*files, "rehearsal_summary.json"]:
            os.replace(stage / name, OUTPUT / name)
    return summary


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    try:
        summary = verify()
    except (Exception, KeyboardInterrupt):
        print("Offline bridge verification failed. No authority or retry.", file=sys.stderr)
        return 1
    print(f"{summary['timing_comparisons']} timing comparisons passed. Synthetic B1–B4 and stop cases passed.")
    print("Inactive bridge. No transport or spending authority.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
