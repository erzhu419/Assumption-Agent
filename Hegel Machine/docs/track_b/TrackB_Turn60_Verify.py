#!/usr/bin/env python3
"""Turn 60 read-only evidence verifier. Run in a clean environment with the Track B dependencies.

python -B -W error TrackB_Turn60_Verify.py "Hegel Machine" /path/to/four/files

Keep the archive next to this script. Use original filenames and exact input bytes.
The default replay uses the submitted predictions only at the 95 observed branch/IR
keys. It cannot authenticate the C3-v2 calibration or the complete private seal.
Supply --calibration for an independent prediction check. On the original operator
worktree --sealed-campaign also calls the stock local seal verifier, including its
private calibration, campaign location and authority checks. No grant is emitted.
"""
import argparse
import csv
from decimal import Decimal as D
from hashlib import sha256
from io import StringIO
import json
import math
from pathlib import Path
from statistics import fmean
import sys

PIN = "d61135f228cd093e32cf000541b5c4d12b61dabcf2cc76db3bb6091b783ebbad"
COMMIT = "beacff2c2152bff266bb3ddc2a53f03cba78fc3c"
ARCHIVE = "TRACKB_TURN60_B2_R2_ARCHIVE.json"
RAW = "raw_sdk_response_req0.csv"
BUNDLE = "b2_r2_verification_bundle.json"
GOV = "240_b2_r2_120s_live_governance_waiver_and_budget_exception.md"


def offline(event, args):
    if event.startswith("socket."):
        raise RuntimeError("Network access disabled for offline readback")


def sha(data):
    return sha256(data).hexdigest()


def checked(path, expected):
    data = path.read_bytes()
    if sha(data) != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    return data


def lineage(a, old52, old55, bill, final, digest):
    chain = a["lineage"]
    assert len(chain) == 4 and len({z["session_id"] for z in chain}) == 4
    for item in chain[:2]:
        source = old55["b1_attempts"][item["campaign_dir_name"]]
        assert digest(old52["attempts"][source["turn52_key"]]) == source["turn52_entry_sha256"]
        assert all(item[k] == v for k, v in source.items() if k in item)
    prev = old55["b2_attempt_1"]
    assert chain[2]["disposition"] == prev["disposition"].upper()
    assert all(chain[2][k] == v for k, v in prev.items() if k in chain[2] and k != "disposition")
    assert chain[3]["session_id"] == bill["session_id"]
    assert chain[3]["receipt_sha256"] == final["receipt_sha256"]
    assert [z["matched"] for z in chain] == [False, True, False, True]
    assert [z["passed"] for z in chain] == [False, True, False, False]
    path, gross, refunded = [484], 0, 0
    for z in chain:
        assert z["frozen"] and z["slot_consumed"] and z["wallet_before"] == path[-1]
        assert z["balance_after_charge"] == path[-1] - z["charge"]
        assert z["wallet_after"] == z["balance_after_charge"] + z["refund"]
        assert z["charge"] - z["refund"] == z["net_debit"]
        gross += z["charge"]
        refunded += z["refund"]
        path.extend([z["balance_after_charge"], z["wallet_after"]])
    assert a["budget_history"] == dict(wallet_path=path, gross=gross, refunded=refunded, net=gross-refunded)
    assert (gross, refunded, gross-refunded, path[-1]) == (410, 263, 147, 337)
    print("Historical cash flows", path, "gross", gross, "refunds", refunded)


def observed_only(ev, rows, recorded):
    # These are submitted model outputs, never fitted to the observed VIS values.
    # The object is restricted to this exact input vector. No unseen value is evaluated.
    observed = {"pos": {}, "neg": {}}
    lit = [r for r in rows if r["label"] != "blank"]
    assert len(lit) == 172
    for r, out in zip(lit, recorded["rows"], strict=True):
        branch = ev._branch(r)
        assert branch == out["branch"] and math.isfinite(out["f"])
        assert all(r[k] == out[k] for k in ("index", "request", "local", "label"))
        assert observed[branch].setdefault(r["ir_3"], out["f"]) == out["f"]
    curves = {}
    for name, pairs in observed.items():
        xs = tuple(sorted(pairs))
        ys = tuple(pairs[k] for k in xs)
        assert len(xs) == {"pos": 49, "neg": 46}[name] and list(ys) == sorted(ys)
        curves[name] = ev._Curve(xs, ys, (xs[0], xs[-1]))
    assert all(r["ir_3"] in observed[ev._branch(r)] for r in lit)
    return curves


def score(x, pin, live, b, ev, rows, curves):
    d = x["b2_day"]
    s = ev.evaluate_sweep("B2", rows, curves)
    assert b.canonical(s) == b.canonical(d["failed_sweep"])
    assert b.digest(s) == pin["sweep_sha256"] and not live._sweep_ok(s)
    for k in ("D_lock_partial", "cells", "failures"):
        assert s[k] == pin[k] == x["request0_physics_summary"][k]
    assert len(s["failures"]) == 6 and s["missing_sweeps"] == ["-1"]
    scores = s["rows"]
    # Rebuild the nominal join independently from the ordered frame map.
    index = {(r["label"], r["local"]): r for r in rows}
    for z in scores:
        r = rows[z["index"]]
        anchor = index[(r["label"].replace("/R/", "/N/"), r["local"])]
        assert anchor["index"] == z.get("partner_index", z["index"])
        assert z["V"] == anchor["vis_3"] and z["e"] == (z["f"] - z["V"]) / b.SCALE
        assert z["worst_count_residual"] < .04
        if z["censored"]:
            assert b.crossed(r)
    assert sum(z["censored"] for z in scores) == 21
    assert [sum(q(z["e"]) for z in scores) for q in
            (lambda v: v > 0, lambda v: v < 0, lambda v: v == 0)] == [146, 25, 1]
    pairs = [abs(z["prediction_diff"]) for z in scores if "prediction_diff" in z]
    assert len(pairs) == 38 and max(pairs) < .04 and sum(v >= .01 for v in pairs) == 1
    assert max(pairs) == pin["max_abs_matched_individual"]
    cells = s["cells"]
    assert len(cells) == 14 and all(c["mean"] > 0 for c in cells.values())
    off = [v for k, v in cells.items() if k.endswith("/cell") and "/+0.0000/" not in k]
    assert len(off) == 10 and all(abs(v["mean"]) < .01 for v in off)
    for k in ("1", "12"):
        m = s["D_lock_partial"][k]
        assert m["weighted_worst"] < .01 and all(z["worst"] < .01 for z in m["states"].values())
    groups = b.groups(scores)
    for label in ("open", "+1/+0.0000/R/cell", "+1/+0.0000/N/cell", "close"):
        group = groups[label]
        raw = [rows[z["index"]] for z in group]
        cell = cells["+1/"+label if label in ("open", "close") else label]
        assert fmean(z["e"] for z in group) == cell["mean"]
        assert fmean(z["e"] for z in group[-4:]) == cell["last_four_mean"]
        ratio = fmean(z["V"]/z["f"] for z in group)
        assert round(ratio, 6) == x["request0_physics_summary"]["zero_degree_chronological_groups"][label]["mean_V_over_f"]
        print(label, "mean e", cell["mean"], "last4", cell["last_four_mean"],
              "raw VIS", fmean(r["vis_3"] for r in raw), "V/f", ratio)
    print("PASS 176 rows validated, 172 scored, 21 censored,", len(pairs), "matched pairs")
    return s


def timing_and_replay(live, b, x, rows, curves, s, pin):
    t = x["timing_and_settlement_summary"]
    d = x["b2_day"]
    assert t["interruption"] is t["close_interruption"] is None and t["breach"] == "sweep"
    assert not any(t[k] for k in ("local_errors", "clock_errors", "deferred_interrupt"))
    assert t["req0_csv_roundtrip_verified"] and 0 < t["req0_wall_s"] < 54
    assert 0 <= t["req0_host_s"] <= 1 and 0 < t["close_s_actual"] <= 6
    elapsed = lambda key, key2: live._utc_epoch(t[key2])-live._utc_epoch(t[key])
    assert elapsed("req0_t_send_utc", "req0_t_recv_utc") == D(str(t["req0_wall_s"]))
    assert elapsed("open_checked_utc", "t_open_utc") == D(str(t["boot_s_recorded"]))
    assert elapsed("req0_t_recv_utc", "t_close_start_utc") == D(str(t["req0_host_s"]))
    assert max(5., t["preopen_actual_s"]) == t["preopen_charged_s"]
    assert elapsed("t_close_start_utc", "t_close_end_utc") <= D(str(t["close_s_actual"]))
    schedule, wires = live._plan()
    dispatch = x["events_jsonl"][1]
    assert dispatch["request"] == dispatch["retries"] == 0 and dispatch["session_id"] == x["session_id"]
    assert dispatch["plan_digest"] == b.digest(wires[0]) == pin["request_wire_sha256s"][0]
    boot = t["boot_s_recorded"]
    rates = live.derive_timing("B2", 0, rows, t["req0_wall_s"], live.STRESS.observe(boot=boot))
    assert rates == t["req0_observation"]
    # A failed sweep never releases the second request. The integer cap wins _cutoffs.
    entry = dict(request=0, steps_sha256=b.digest(schedule[0]), wall_s=t["req0_wall_s"],
                 host_s=t["req0_host_s"], evaluation_s=t["req0_evaluation_s"],
                 policy_cpu_s=t["req0_policy_cpu_s"], release_to_dispatch_s=0.0,
                 observed=dict(rates, boot=boot))
    timing = dict(synthetic=False, preopen_s=t["preopen_charged_s"], boot_s=boot,
                  close_s=t["close_s_charged"], deadline_s=120, requests=[entry],
                  positions_verified=True, fresh=True, ambiguous=False)
    assert b.digest(timing) == x["transition_1"]["state"]["timing_sha256"] == pin["timing_sha256"]
    assert b.CAPS["B2"] == 110
    runs = {120: live._b2_replay([rows], curves, timing=timing, cap_s=120),
            110: live.bridge_replay.replay("B2", [rows], curves, timing=timing)}
    for cap, run in runs.items():
        ref = d if cap == 120 else d["frozen_110s_counterfactual"]
        assert b.digest(run) == ref["replay_sha256"]
        assert run["stopped"] and not run["passed"] and run["failed_sweep"] == s
        assert run["attempted"] == run["received"] == 1 and run["retries"] == 0
        margins = [j["margin_s"] for j in run["private"]["boundaries"]]
        assert len(margins) == 2 and min(margins) > 0
        print("PASS replay", cap, b.digest(run), "margins", margins)
    assert runs[120]["private"]["boundaries"] == d["boundaries"]
    assert d["boundaries"][0] == t["boot_admission"] and b.CAPS["B2"] == 110
    assert not d["complete"] and d["day_digest"] is None and d["missing_sweeps"] == ["-1"]
    assert d["failures"] == ["Incomplete B2 day"] and not d["passed"]
    assert all(d[k] == v for k, v in live._dates(t).items())
    return timing


def transactions(x, pin, attempt, live, b, earlier):
    s = x["timing_and_settlement_summary"]
    bill = x["b2_billing_reconciliation"]
    sid = x["session_id"]
    pre, post = (s[k+"_transaction_ids"] for k in ("preflight", "postflight"))
    assert pre == x["transition_0"]["state"]["preflight_transaction_ids"]
    assert len(pre) == len(set(pre)) == len(post) == len(set(post)) == 20
    assert pre[:2] == [attempt["reconciliation_transaction_id"], attempt["charge_transaction_id"]]
    assert b.digest(pre) == attempt["postflight_transaction_ids_sha256"]
    for when, ids in (("preflight", pre), ("postflight", post)):
        key = when+"_transaction_ids_sha256"
        assert b.digest(ids) == s[key] == pin[key]
    if earlier is not None:
        assert earlier["timing_and_settlement_summary"]["postflight_transaction_ids"] == pre
    fresh = s["fresh_transactions"]
    assert fresh == bill["transactions"] == pin["transactions"] and len(fresh) == 2
    assert post == live._transaction_ids(fresh) + pre[:18] and not set(pre).intersection(post[:2])
    assert all(item["session_id"] == sid for item in fresh)
    assert live._charge(fresh[1], sid) and fresh[0]["kind"] == "reconciliation"
    assert [(r["amount"], r["balance_after"]) for r in reversed(fresh)] == [(-120, 270), (67, 337)]
    assert bill["matched"] and bill["session_id"] == sid
    assert [bill[k] for k in ("wallet_before","charge","refund","net_debit","wallet_after")] == [390,120,67,53,337]
    assert not bill["opening_uncertain"] and not bill["opening_refused"]
    assert s["active_session_count"] == s["active_experiment_count"] == 0
    echo = s["stop_response"]
    assert echo == s["http_stop_response"] and echo["session_id"] == sid
    assert live.b1._identity_agrees(live.b1._session_identity(echo), sid) and live.b1._identity_agrees(s["opening_identity"], sid)
    assert {k:echo[k] for k in s["opening_timing"]} == s["opening_timing"]
    start, end = (D(str(echo[k])) for k in ("started_on", "expires_on"))
    assert end - start == echo["duration_seconds"] == 120
    times = [live._utc_epoch(s[k]) for k in ("t_open_utc","req0_t_send_utc","req0_t_recv_utc",
                                                "t_close_start_utc","t_close_invoke_utc","t_close_end_utc")]
    assert live._utc_epoch(s["open_checked_utc"]) <= start < min(times)
    assert times == sorted(times) and times[-1] < end and times[2]+6 <= end
    utc_remaining = end - times[-2]
    reported = D(s["lifetime_at_close_invoke_remaining_s"])
    unused = D(str(echo["unused_seconds"]))
    assert s["cross_host_skew_s_bound"] == 0 and unused == D("67.771")
    assert 0 <= unused <= min(D(120), reported) and reported <= utc_remaining == D(pin["utc_remaining_s"])
    assert unused - reported == D(s["unused_seconds_minus_local_remaining_s"])
    assert math.floor(unused) == echo["refund"] == bill["refund"]
    print("PASS ordered ID rollover and settlement evidence. Remaining UTC", utc_remaining,
          "reported multi-clock", reported, "refund headroom", reported-unused)


def custody(a, x, live, b, schema, timing, data):
    pin = a["b2_r2_evidence"]
    g, s = x["b2_grant_copy"], x["timing_and_settlement_summary"]
    first, last, ack = x["transition_0"], x["transition_1"], x["transition_1_committed"]
    intent, final = first["state"], last["state"]
    p, day, bill = x["b2_public"], x["b2_day"], x["b2_billing_reconciliation"]
    manifest, events, files = x["b2_custody_manifest"], x["events_jsonl"], x["output_file_sha256"]
    assert x["approved_transport_commit"] == g["approved_transport_commit"] == COMMIT
    assert x["live_b2_code_sha256"] == live.compute_live_b2_code_hashes() == a["live_b2_code_sha256"]
    assert g["campaign_dir"] == intent["campaign_root"] == intent["authority_root"]
    assert Path(g["campaign_dir"]).name == pin["campaign_dir_name"] == x["campaign_dir_name"]
    assert g["host_allowance_s"] == 1 and g["cross_host_skew_s"] == 0
    assert g["host_ntp_sync_evidence"] == s["host_ntp_sync_evidence"] == pin["host_ntp_sync_evidence"]
    assert intent["host_ntp_sync_evidence_sha256"] == b.digest(s["host_ntp_sync_evidence"])
    assert intent["budget_exception"] == dict(live._BUDGET, evidence_sha256=b.digest(g["budget_exception_evidence"]))
    for key in ("preflight_utc", "open_checked_utc"):
        live.validate_b2_grant(g, now_utc=s[key])
    gov = data[GOV].decode("utf-8")
    for token in (COMMIT, pin["waiver_id"], pin["budget_exception_id"], pin["operator_go_utc"],
                  g["host_ntp_sync_evidence"]["observed_utc"], *a["live_b2_code_sha256"].values()):
        assert token in gov
    assert all(pin[k] in g["operator_authorization_ref"] for k in ("waiver_id","operator_go_utc"))
    assert all(pin["waiver_id"] in g[k] for k in ("provider_limits_evidence","readback_and_start_positions_evidence"))
    assert live._utc(pin["operator_go_utc"]) < live._utc(s["preflight_utc"])
    for key, val in live._SUPERSESSION.items():
        assert g[key] == intent[key] == final[key] == pin[key] == val
    assert first == live._transition(live._GENESIS, intent) and last == live._transition(intent, final)
    for name, obj in (("transition-0.json",first),("transition-1.json",last),("transition-1.committed",ack)):
        assert b.digest(obj) == x["transition_file_sha256"][name] == pin["transition_file_sha256"][name]
    assert live.b1._acknowledgment(b.canonical(last), final["receipt_sha256"]) == b.canonical(ack)
    assert first["sha256"] == manifest["intent_sha256"] == b.digest(intent) == pin["intent_sha256"]
    assert [ev["event"] for ev in events] == ["intent","dispatch","raw_sealed","closed"]
    inspection = events[0]["inspection"]
    assert live.b1._check_device(inspection) == inspection and inspection["idle"]
    assert live.b1._position_evidence(g, inspection)["effective_positions_verified"]
    assert events[0] == live._intent_event(dict(s, inspection=inspection, t_preflight=events[0]["t_preflight"]), g)
    assert events[2] == live._raw_event(dict(request=0, schema=schema, raw_filename=RAW, raw_sdk_sha256=sha(data[RAW])))
    assert events[-1]["reconciled"] and events[-1]["frozen"]
    assert set(files) == live._FILES | {RAW, "b2_custody_manifest.json"}
    assert files == pin["output_file_sha256"] == dict(manifest["sha256"], **{"b2_custody_manifest.json":b.digest(manifest)})
    for name, h in files.items():
        if name == "b2_private.json":
            assert h == events[-1]["private_sha256"] == final["private_sha256"] == pin["private_sha256"]
            continue  # commitment only, unless full original campaign verification is requested
        content = (data[RAW] if name == RAW else
                   b"".join(b.canonical(ev)+b"\n" for ev in events) if name == "events.jsonl" else
                   b.canonical(x[name.removesuffix(".json")]))
        assert sha(content) == h, name
    assert p == pin["public"] and p["planned"] == 2 and p["attempted"] == p["received"] == 1
    assert p["retries"] == 0 and p["frozen"] and p["reconciled"] and not p["passed"]
    assert p["day_digest"] is None and p["missing_sweeps"] == ["-1"]
    assert all(p[k] == v for k, v in live._HOLDS.items())
    receipt = dict(p, grant_sha256=g["grant_sha256"], session_id=x["session_id"],
                   private_sha256=files["b2_private.json"], timing_sha256=b.digest(timing),
                   raw_sdk_sha256=[sha(data[RAW])], replay_sha256=day["replay_sha256"],
                   day_sha256=b.digest(day), billing_sha256=b.digest(bill),
                   manifest_sha256=b.digest(manifest), **live._SUPERSESSION)
    for k in ("wallet_before","wallet_after","charge","refund","net_debit"):
        receipt[k] = bill[k]
    assert b.digest(receipt) == pin["receipt_sha256"] == ack["receipt_sha256"]
    assert b.canonical(dict(intent, **receipt, receipt_sha256=b.digest(receipt))) == b.canonical(final)
    print("PASS 3 transitions, 7 supplied output payloads, private commitment, receipt and historical grant")


def b1_reference(folder, review, live, b, ev, rows, knots):
    inputs = {k:checked(folder/k, h) for k,h in review["inputs_sha256"].items()}
    rec = json.loads(inputs["b1_live_verification_bundle.json"])["attempt_2_b1_r2_pass"]
    text = inputs["b1_r2_raw_sdk_response_csv.txt"].decode()
    samples = []
    for raw, target in zip(csv.DictReader(StringIO(text, newline="")), b.frame_map("B1"), strict=True):
        vals = {k:(int(D(v)) if k in live.b1.DISCRETE_INT_COLUMNS else float(v)) for k,v in raw.items()}
        assert all(D(str(vals[k])) == D(v) for k,v in raw.items())
        samples.append(dict(vals, **{k:target[k] for k in b.ROW_METADATA}))
    run = live.bridge_replay.replay("B1", [samples], None, timing=rec["timing_and_clock_summary"]["timing"])
    assert b.digest(run) == rec["b1_screen_summary"]["replay_sha256"] == review["b1_r2_replay_sha256"]
    assert run["passed"] and len(run["comparisons"]) == 6 and all(c["passed"] for c in run["comparisons"])
    high = [r for r in samples if r["ir_3"] >= 650]
    opening = b.groups(rows)["open"]
    assert len(high) == 218 and len(opening) == 16
    assert all(ev._branch(r) == "pos" and r["diode_vis_3"] == 1 for r in high+opening)
    common = sorted({r["ir_3"] for r in high} & {r["ir_3"] for r in opening})
    def mean_at(seq, ir):
        return fmean(z["vis_3"] for z in seq if z["ir_3"] == ir)
    diffs = [mean_at(opening, u)-mean_at(high, u) for u in common]
    assert len(diffs) == 7 and max(diffs) < 0
    print("PASS B1-r2 conditioning 6/6. Exploratory equal-IR mean VIS differences",
          list(zip(common,diffs)), "equal-bin average", fmean(diffs))
    if knots is not None:
        ratios = [r["vis_3"]/ev.predict(r, knots) for r in high]
        errors = [(ev.predict(r, knots)-r["vis_3"])/b.SCALE for r in high]
        print("Original calibration, B1 high-IR V/f and e", fmean(ratios), fmean(errors))


def main():
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    sys.dont_write_bytecode = True
    sys.addaudithook(offline)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="Hegel Machine directory at the reviewed commit")
    parser.add_argument("evidence", type=Path, help="Directory with the four original Turn 60 attachments")
    parser.add_argument("--archive", type=Path, default=Path(__file__).with_name(ARCHIVE))
    parser.add_argument("--calibration", type=Path, help="Original pinned C3-v2 pilot_calibration.json")
    parser.add_argument("--sealed-campaign", type=Path, help="Original operator B2-r2 campaign root")
    parser.add_argument("--b1-evidence", type=Path, help="Directory with original Turn 52 bundle and TXT")
    parser.add_argument("--attempt1", type=Path, help="Original Turn 55 b2_attempt1_verification_bundle.json")
    args = parser.parse_args()
    root = args.root.resolve()
    raw_archive = checked(args.archive, PIN)
    a = json.loads(raw_archive)
    assert not a["authorized"] and a["permitted_gross"] == 0 and a["approved_transport_commit"] == COMMIT
    assert all(a[z] == "HOLD" for z in ("b3", "b4", "p1")) and a["b2_r2"] == "CLOSED"
    data = {k:checked(args.evidence/k,h) for k,h in a["inputs_sha256"].items()}
    assert {k:len(v) for k,v in data.items()} == a["input_bytes"]
    old = {Path(k).name:json.loads(checked(root/k,h)) for k,h in a["predecessor_files_sha256"].items()}
    old52, old55 = old["TRACKB_TURN52_B1_PREDECESSOR.json"], old["TRACKB_TURN55_B2_PREDECESSOR.json"]
    frozen = old52["turn26_file_sha256"]
    assert len(frozen) == 45
    for k, h in {**frozen, **a["b1_live_code_sha256"], **a["live_b2_code_sha256"]}.items():
        checked(root/k, h)
    sys.path[:0] = [str(root/"src"), str(root/"scripts")]
    from hegel_machine.track_b import bridge_b255 as b, bridge_eval as ev, live_b2_transport as live
    assert live._CODE_ROOT.resolve() == root and b.canonical(a) == raw_archive
    assert live._predecessor() == (old52, old55["b2_attempt_1"])
    print("PASS input hashes, code and predecessor pins. pandas", live.pd.__version__)
    x = json.loads(data[BUNDLE], object_pairs_hook=live._unique)
    pin = a["b2_r2_evidence"]
    assert b.digest(x["timing_and_settlement_summary"]) == pin["clock_summary_sha256"]
    assert x["session_id"] == pin["session_id"]
    txt = data[RAW].decode("utf-8")
    schema, rows = live._numeric_rows(0, live._read_csv_exact(txt), txt)
    assert schema["shape"] == [176,100] and b.digest(schema) == pin["csv_schema_sha256"]
    b.validate_request("B2", 0, rows)
    cal = args.calibration or (live._CALIBRATION if args.sealed_campaign else None)
    knots = ev.load_knots(cal) if cal else None
    if knots is None:
        curves = observed_only(ev, rows, x["b2_day"]["failed_sweep"])
        print("CONDITIONAL on 95 recorded predictions. Original calibration bytes unavailable in this mode.")
    else:
        curves = knots
        print("Original pinned C3-v2 calibration loaded. Predictions will be regenerated from raw inputs.")
    s = score(x, pin, live, b, ev, rows, curves)
    timing = timing_and_replay(live, b, x, rows, curves, s, pin)
    custody(a, x, live, b, schema, timing, data)
    earlier = None
    if args.attempt1:
        earlier = json.loads(checked(args.attempt1, old55["inputs_sha256"]["b2_attempt1_verification_bundle.json"]))
    transactions(x, pin, old55["b2_attempt_1"], live, b, earlier)
    lineage(a, old52, old55, x["b2_billing_reconciliation"], x["transition_1"]["state"], b.digest)
    if args.b1_evidence:
        b1_reference(args.b1_evidence, old52, live, b, ev, rows, knots)
    if args.sealed_campaign:
        campaign = args.sealed_campaign.absolute()
        assert str(campaign) == x["b2_grant_copy"]["campaign_dir"]
        public = live.verify_b2_sealed_bundle(campaign/"b2", campaign)
        assert b.canonical(public) == b.canonical(x["b2_public"])
        print("PASS original private seal and full transport readback")
    else:
        print("Private campaign and full multi-clock trace were not independently replayed.")
    print("FORENSIC CHECK PASSED", a["disposition"], "B3/B4/P1 HOLD. No authority.")


if __name__ == "__main__":
    main()
