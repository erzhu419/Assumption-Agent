"""Serial B2 memory × repair campaign. Only run() can start the live study."""
from dataclasses import asdict
from functools import partial
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from time import monotonic

from . import ab_panel as panel, checkpoint as cp, cli_client, lean_preflight, lean_verifier
from . import local_retry, paired
from .ab_decision import contrasts
from .runner import extract_proof_body

CATALOGUE = paired.ROOT/"workflow/03_diagnosis/batch_025_one_check_repair/catalogue.json"


def catalogue():
    names = json.loads(CATALOGUE.read_text())
    if cp.digest(names) != local_retry.CATALOGUE or len(names) != 1329:
        raise ValueError("Frozen repair catalogue changed")
    return names


def _duration(x):
    if type(x) not in (int, float) or not isfinite(x) or x < 0:
        raise ValueError("Invalid measured duration")
    return x


def _validate_response(r):
    usage = r["usage"]
    if (not isinstance(r["text"], str) or set(usage) != set(cli_client.USAGE_KEYS)
            or any(type(x) is not int or x < 0 for x in usage.values())
            or usage["cached_input_tokens"] > usage["input_tokens"]
            or usage["reasoning_output_tokens"] > usage["output_tokens"]):
        raise ValueError("Invalid response or usage")
    _duration(r["elapsed_sec"])


def _extract(text):
    try:
        return extract_proof_body(text), None
    except ValueError as exc:
        msg = str(exc)[:2500]
        error = dict(line=None, col=None, category="syntax", message=msg, unsolved_goal_snippet="")
        return "", asdict(lean_verifier.LeanVerifyResult(False, False, [error], 0, msg))


def _validated(v):
    result = lean_verifier.LeanVerifyResult(**v)
    if (type(result.proved) is not bool or type(result.timed_out) is not bool
            or result.proved and (result.errors or result.timed_out)):
        raise ValueError("Invalid proof status")
    lean_preflight.ensure_verification(result)
    return v


def _verify(row, body, verify):
    start = monotonic()
    result = verify(row["header"], row["formal_statement"], body)
    return _validated(asdict(result)), monotonic()-start


def _proposal(row, arm, body, v, names):
    if (arm.endswith("R0") or not body or v["proved"] or v["timed_out"]
            or v["raw_output"].endswith("… [clipped]")):
        return None
    edit = local_retry.propose(row, body, v["raw_output"], names)
    if edit is None:
        return None
    rule, direct, _ = edit
    return dict(rule=rule, body=direct, sha256=panel.fingerprint(direct))


def _original(row, arm, text, names, verify):
    body, v = _extract(text)
    seconds = 0.
    if body:
        v, seconds = _verify(row, body, verify)
    return dict(model_proof_body=body, model_verification=v, model_check_seconds=seconds,
                candidate=_proposal(row, arm, body, v, names))


def _check_original(row, arm, text, original, names):
    body, syntax = _extract(text)
    v = _validated(original["model_verification"])
    seconds = _duration(original["model_check_seconds"])
    if (original["model_proof_body"] != body or syntax and (v != syntax or seconds != 0)
            or original["candidate"] != _proposal(row, arm, body, v, names)):
        raise ValueError("Inconsistent original proof or direct repair")


def _effective(original, repair):
    # Preserve original diagnostics on a failed repair. Never show the edited script to the model.
    if (repair is None) != (original["candidate"] is None):
        raise ValueError("Missing or unexpected repair verification")
    if repair is not None and _validated(repair)["proved"]:
        return repair
    return original["model_verification"]


def _outcome(original, repair):
    v = _effective(original, repair)
    rescued = repair is not None and repair["proved"]
    body = original["candidate"]["body"] if rescued else original["model_proof_body"]
    return dict(verification=v, proof_body=body, proof_source="repair" if rescued else "model")


def _key(row, target, arm, seq, ordinal):
    text = panel.prompt(row, target, arm, seq)
    sha = panel.fingerprint(text)
    if not seq and sha != target["first"][arm]:
        raise ValueError("Incorrect first prompt")
    return text, dict(ordinal=ordinal, turn=len(seq)+1, prompt_sha256=sha,
                      prompt_bytes=len(text.encode()))


def _same_key(a, key):
    if cp.digest({k: a[k] for k in key}) != cp.digest(key):
        raise ValueError("Inconsistent turn, prompt or call number")


def _replay(row, target, record, names, ordinal):
    if "verification_in_progress" in record:
        raise ValueError("Interrupted Lean check, reconcile its verdict and cost before continuing")
    arm = record["arm"]
    prior = []
    for a in record["attempts"]:
        _, key = _key(row, target, arm, prior, ordinal)
        _same_key(a, key)
        _validate_response(dict(text=a["response"], usage=a["usage"], elapsed_sec=a["elapsed_sec"]))
        _check_original(row, arm, a["response"], a, names)
        outcome = _outcome(a, a["repair_verification"])
        if any(a[k] != v for k, v in outcome.items()):
            raise ValueError("Inconsistent proof outcome")
        if _duration(a["repair_seconds"]) and not a["candidate"]:
            raise ValueError("Unscheduled repair")
        if (type(a["recovered"]) is not bool or
                _duration(a["wall_seconds"]) < a["model_check_seconds"]+a["repair_seconds"]):
            raise ValueError("Invalid trajectory timing")
        prior.append(a)
        ordinal += 1
    if "received" in record:
        rec = record["received"]
        _, key = _key(row, target, arm, prior, ordinal)
        _same_key(rec, key)
        _validate_response(rec["response"])
        _duration(rec["wall_seconds"])
        if "original" in rec:
            _check_original(row, arm, rec["response"]["text"], rec["original"], names)
        ordinal += 1
    return ordinal


def _turn(path, record, row, target, names, request, verify, ordinal):
    start = monotonic()
    seq, arm = record["attempts"], record["arm"]
    text, key = _key(row, target, arm, seq, ordinal)
    recovered = "received" in record
    if recovered:
        rec = record["received"]
        _same_key(rec, key)
        prior_wall = rec["wall_seconds"]
    else:
        # Persist both the reservation and the external count before entering the client.
        # A pending turn is never retried automatically, even after a client exception.
        cp.save(path, dict(record, pending_turn=key["turn"], pending_prompt_sha256=key["prompt_sha256"]))
        cp.write_json(path.parent/"charged.json", dict(count=ordinal, protocol=record["protocol_sha256"]))
        reply = asdict(request(text, effort=panel.AB_EFFORT))
        rec = dict(**key, response=reply, wall_seconds=monotonic()-start)
        record["received"] = rec
        cp.save(path, record)
        prior_wall = 0.
    reply = rec["response"]
    _validate_response(reply)

    # The next completed checkpoint replaces this marker. A timeout or other
    # verdict lost between Lean returning and that write must never be retried.
    def guarded_verify(header, statement, body):
        phase = "repair" if "original" in rec else "original"
        marker = dict(phase=phase, ordinal=ordinal, turn=key["turn"],
                      body_sha256=panel.fingerprint(body))
        cp.save(path, dict(record, verification_in_progress=marker))
        return verify(header, statement, body)

    if "original" not in rec:
        rec["original"] = _original(row, arm, reply["text"], names, guarded_verify)
        rec["wall_seconds"] = prior_wall + (monotonic()-start)
        cp.save(path, record)
    original = rec["original"]
    repair, seconds = None, 0.
    if original["candidate"]:
        repair, seconds = _verify(row, original["candidate"]["body"], guarded_verify)
    seq.append(dict(**key, response=reply["text"], usage=reply["usage"],
                    elapsed_sec=reply["elapsed_sec"], **original,
                    repair_verification=repair, repair_seconds=seconds,
                    **_outcome(original, repair), recovered=recovered,
                    wall_seconds=prior_wall+(monotonic()-start)))
    del record["received"]
    cp.save(path, record)


def _row(record):
    seq, arm = record["attempts"], record["arm"]
    return dict(id=record["theorem_id"], memory=arm.startswith("M1"), repair=arm.endswith("R1"),
                calls=len(seq), proved=seq[-1]["verification"]["proved"],
                proposed=sum(a["candidate"] is not None for a in seq),
                rescued=any((a["repair_verification"] or {}).get("proved", False) for a in seq),
                timeout=any(v and v["timed_out"] for a in seq
                            for v in (a["model_verification"], a["repair_verification"])),
                model_seconds=sum(a["elapsed_sec"] for a in seq),
                lean_seconds=sum(a["model_check_seconds"]+a["repair_seconds"] for a in seq),
                wall_seconds=sum(a["wall_seconds"] for a in seq),
                **{k: sum(a["usage"][k] for a in seq) for k in cli_client.USAGE_KEYS})


def _execute(directory, config, rows, names, request, verify):
    design = config["paired"]
    targets = design["targets"]
    if (len(rows) != panel.N or config["turns"] != panel.TURNS or design["calls"] != 160
            or config["arms"] != list(panel.ARMS) or config["effort"] != panel.AB_EFFORT
            or (design.get("model"), design.get("account")) != (panel.AB_MODEL, panel.ACCOUNT)
            or design["turns"] != config["turns"] or design["effort"] != config["effort"]):
        raise ValueError("Unexpected campaign dimensions")
    if config["source"] == "live":
        for key in ("model", "account", "effort"):
            if config["runtime"][key] != design[key]:
                raise ValueError("CLI binding differs from the frozen campaign")
    order = panel.orders([r["id"] for r in rows])
    carried = 0
    if "amendment" in config:
        from .ab_partial import partial_contrasts
        from .ab_continue import _amend, SUBDIR
        expected, amendment = _amend(panel.load()[1])
        if (cp.digest(design) != cp.digest(expected)
                or cp.digest(config["amendment"]) != cp.digest(amendment)
                or directory != paired.LIVE_DIR/SUBDIR):
            raise ValueError("Continuation differs from the registered suffix")
        carried = amendment["carried_charge"]
        order[rows[0]["id"]] = order[rows[0]["id"]][1:]
    jobs = []
    for i, (row, target) in enumerate(zip(rows, targets, strict=True), 1):
        if target["order"] != order[row["id"]]:
            raise ValueError("Incorrect block order")
        for arm in target["order"]:
            _key(row, target, arm, [], 1)
            jobs.append((directory/f"{i:03d}-{arm}.json", row, target, arm))
    with cp.locked_run(directory, config, rows) as (signature, saved):
        charged = directory/"charged.json"
        count = carried
        for path, row, target, arm in jobs:
            if path in saved:
                count = _replay(row, target, saved[path], names, count+1)-1
        if count > carried or charged.exists():
            if json.loads(charged.read_text()) != dict(count=count, protocol=signature):
                raise ValueError("Receipt count differs from charge ledger")
        summary = directory/"summary.json"
        marker = directory/"reopened.json"
        if saved and not summary.exists() and not marker.exists():
            cp.write_json(marker, dict(protocol=signature, first_reopen_count=count))
        if marker.exists() and json.loads(marker.read_text())["protocol"] != signature:
            raise ValueError("Restart marker differs from the campaign")
        records = []
        for path, row, target, arm in jobs:
            record = saved.get(path, dict(theorem_id=row["id"], domain_tags=row["domain_tags"],
                                          arm=arm, mode=config["mode"], protocol_sha256=signature,
                                          attempts=[]))
            seq = record["attempts"]
            while len(seq) < panel.TURNS and not (seq and seq[-1]["verification"]["proved"]):
                if "received" not in record:
                    count += 1
                if count > design["calls"] or (carried and count > carried+amendment["new_call_limit"]):
                    raise ValueError("Campaign limit exceeded")
                _turn(path, record, row, target, names, request, verify, count)
            records.append(record)
        values = [_row(r) for r in records]
        if count != carried + sum(v["calls"] for v in values):
            raise ValueError("Unaccounted charge")
        resumed = [a["ordinal"] for r in records for a in r["attempts"] if a["recovered"]]
        report = dict(protocol_sha256=signature, source=config["source"], rows=values,
                      calls=count, recovered=resumed,
                      uninterrupted_timing=not (resumed or marker.exists()),
                      timing_scope="Recorded active turn segments only. Excludes setup, replay, "
                                   "final checkpoint writes and abandoned verification segments.",
                      memory_bytes={t["id"]: [len(panel.suffix(t["lines"], first).encode())
                                             for first in (True, False)] for t in targets},
                      analysis=partial_contrasts(values, rows[0]["id"]) if carried else contrasts(values))
        if carried:
            report.update(carried_charge=carried, completed_calls=count-carried,
                          uninterrupted_timing=False,
                          timing_scope="Observed suffix only. Excludes the interrupted parent call, "
                                       "setup, replay and final writes. Parent usage unknown.")
        if summary.exists():
            if json.loads(summary.read_text()) != report:
                raise ValueError("Campaign summary changed")
        else:
            cp.write_json(summary, report)
        return report


def run():
    """Fixed campaign for an independently audited host. No user-settable runtime overrides."""
    directory = paired.LIVE_DIR
    paired.bind_campaign(directory)
    rows, design = panel.load()
    names = catalogue()
    config = cp.protocol("live", panel.ARMS, panel.TURNS, panel.AB_EFFORT, rows, paired=design)
    for module in ("ab_runner", "ab_panel", "ab_metrics", "ab_decision",
                   "local_retry", "diagnostic_repair", "one_check"):
        config["code"][module] = sha256(Path(__file__).with_name(module+".py").read_bytes()).hexdigest()
    config["source"] = "live"
    config["reviewed_head"] = paired.require_review()
    config["lean"] = lean_preflight.preflight()
    config["runtime"] = cli_client.validate_cli_pin(panel.AB_EFFORT, model=panel.AB_MODEL)
    request = partial(cli_client.live_response, model=panel.AB_MODEL)
    return _execute(directory, config, rows, names, request, lean_verifier.verify_proof)


if __name__ == "__main__":
    result = run()
    print(json.dumps(dict(calls=result["calls"], protocol_sha256=result["protocol_sha256"])))
