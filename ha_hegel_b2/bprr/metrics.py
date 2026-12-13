"""Accounting over completed, paired trajectories. No verifier or model calls."""

from math import fsum, isclose, isfinite

from ..cli_client import USAGE_KEYS

TURNS = 4
_ACTIONS = {"whole": ("WHOLE_THEOREM_REFUTED", "TERMINATE_THEOREM_REFUTED"),
            "local": ("SUBGOAL_REFUTED", "PRUNE_SUBGOAL_CONTINUE_MAIN"),
            "sidecar": ("PREMISE_VACUOUS", "SIDECAR_FLAG_VACUOUS")}
_MODES = {"whole": "whole", "local": "sub", "sidecar": "vacuous"}
_STANDARD = frozenset({"propext", "Classical.choice", "Quot.sound"})
_DECISION_TIME = ("model_sec", "lean_verify_sec", "lean_repair_sec", "lean_refute_sec")
_TIME = (*_DECISION_TIME, "lean_vacuity_sec")
_COUNT = ("calls", *USAGE_KEYS, "tokens", "repair_checks", "refute_checks", "vacuity_checks",
          "context_unsupported_turns")
_FLAGS = ("proved", "certified_refuted", "sidecar_vacuous", "early_false_subgoal")
_TOTAL = (*_COUNT, *_TIME, "decision_active_sec", "audit_active_sec", *_FLAGS)
_PAIRS = (("11", "10"), ("11", "00"), ("10", "00"), ("01", "00"), ("11", "Stop-at-2"))


def duration(sec):
    if type(sec) not in (float, int) or not isfinite(sec) or sec < 0:
        raise ValueError("Invalid duration")
    return sec


def validate_response(response):
    usage = response["usage"]
    if (not isinstance(response["text"], str) or set(usage) != set(USAGE_KEYS)
            or any(type(x) is not int or x < 0 for x in usage.values())
            or usage["cached_input_tokens"] > usage["input_tokens"]
            or usage["reasoning_output_tokens"] > usage["output_tokens"]):
        raise ValueError("Invalid model response or token subsets")
    duration(response["elapsed_sec"])


def effective(attempt):
    repair = attempt.get("repair")
    return repair if repair and repair["repaired"] else attempt["original"]


def authorize_certificate(cert, role):
    certified = cert["certified"]
    if type(certified) is not bool:
        raise ValueError("Invalid certificate verdict")
    pair = _ACTIONS[role] if certified else ("NONE", "NONE")
    if (cert["kind"], cert["action"]) != pair:
        raise ValueError("Certificate scope/action mismatch")
    if certified:
        if cert["certificate_source"] != "kernel_certified" or not cert["checks"]:
            raise ValueError("Invalid certificate evidence")
    elif cert["certificate_source"] != "" or (role == "local" and cert.get("feedback")):
        raise ValueError("Uncertified intervention has a certificate source or feedback")
    # A sidecar is itself a CertificateResult. An intervention wraps the
    # individual candidates, so check its decision against the winning proof.
    evidence = cert
    if role != "sidecar":
        winners = [r["certificate"] for r in cert["ledger"] if r["certificate"]["certified"]]
        if len(winners) != int(certified):
            raise ValueError("Mismatched refutation evidence")
        if winners:
            evidence = winners[0]
            if any(evidence[k] != cert.get(k)
                   for k in ("kind", "action", "certificate_source", "witness")):
                raise ValueError("Changed intervention evidence")
    if certified:
        ledger = evidence.get("ledger")
        if (evidence["certified"] is not True or not evidence["checks"]
                or evidence["status"] != "kernel_certified"
                or set(evidence["axioms"]) - _STANDARD
                or not isinstance(ledger, (list, tuple))
                or not any(isinstance(check, dict) and check.get("mode") == _MODES[role]
                           and check.get("status") == "kernel_certified" for check in ledger)):
            raise ValueError("Invalid certificate evidence")


def _certified(attempt, field, action):
    result = attempt.get(field)
    return bool(result and result["certified"] and result["action"] == action)


def finished(seq):
    return len(seq) == TURNS or bool(seq and (
        effective(seq[-1])["verification"]["proved"] or
        _certified(seq[-1], "refute", "TERMINATE_THEOREM_REFUTED")))


def _sum(rows, keys):
    return {key: (fsum if key.endswith("_sec") else sum)(r[key] for r in rows) for key in keys}


def _with_active_total(row):
    # Add the reported components once, avoiding a second rounding of trajectory totals.
    row["total_active_sec"] = fsum((row["decision_active_sec"], row["audit_active_sec"]))
    return row


def check_ledger(phase):
    if (len(phase["ledger"]) != phase["checks"] or
            not isclose(fsum(duration(r["elapsed_sec"]) for r in phase["ledger"]),
                        duration(phase["elapsed_sec"]))):
        raise ValueError("Inconsistent Lean check ledger")


def turn_cost(attempt):
    response = attempt["response"]
    validate_response(response)
    cost = dict(response["usage"], model_sec=response["elapsed_sec"], calls=1,
                lean_verify_sec=duration(attempt["original"]["elapsed_sec"]))
    cost["tokens"] = cost["input_tokens"] + cost["output_tokens"]
    for key in ("repair", "refute", "vacuity"):
        phase = attempt.get(key) or {"elapsed_sec": 0., "checks": 0, "ledger": []}
        checks = phase["checks"]
        if type(checks) is not int or not 0 <= checks <= (1 if key == "vacuity" else 2):
            raise ValueError(f"Invalid {key} check budget")
        if key == "refute":
            certificates = [entry["certificate"] for entry in phase["ledger"]]
            for cert in certificates:
                check_ledger(cert)
            check_ledger(dict(phase, ledger=[r for c in certificates for r in c["ledger"]]))
            if attempt.get("refute") is not None:
                role = ("whole" if phase.get("action") == "TERMINATE_THEOREM_REFUTED"
                        or ("feedback" not in phase and not phase.get("certified")) else "local")
                authorize_certificate(phase, role)
        else:
            check_ledger(phase)
            if key == "vacuity" and attempt.get("vacuity") is not None:
                authorize_certificate(phase, "sidecar")
        cost[key + "_checks"] = checks
        cost["lean_" + key + "_sec"] = duration(phase["elapsed_sec"])
    cost["context_unsupported_turns"] = int(bool((attempt.get("refute") or {}).get("context_unsupported")))
    return cost


def trajectory(record, *, stop_at_2=False):
    """Truncate the observed baseline, including exactly the costs incurred by then."""
    seq = record["attempts"]
    if (not 1 <= len(seq) <= TURNS or not finished(seq) or
            any(finished(seq[:i]) for i in range(1, len(seq)))):
        raise ValueError("Incomplete trajectory or continuation after a terminal verdict")
    if stop_at_2:
        if record["arm"] != "00":
            raise ValueError("Stop-at-2 requires a 00 trajectory")
        seq = seq[:2]
    totals = _sum([turn_cost(a) for a in seq], (*_COUNT, *_TIME))
    totals["decision_active_sec"] = fsum(totals[k] for k in _DECISION_TIME)
    totals["audit_active_sec"] = totals["lean_vacuity_sec"]
    _with_active_total(totals)
    early_kernel = []
    early_witness_only = False
    for a in seq:
        if a["turn"] >= TURNS:
            continue
        if _certified(a, "refute", "PRUNE_SUBGOAL_CONTINUE_MAIN"):
            source = a["refute"]["certificate_source"]
            if source == "kernel_certified":
                early_kernel.append(source)
        elif (a.get("refute") or {}).get("witness"):
            early_witness_only = True
    return dict(totals, id=record["theorem_id"], arm="Stop-at-2" if stop_at_2 else record["arm"],
                proved=effective(seq[-1])["verification"]["proved"],
                certified_refuted=_certified(seq[-1], "refute", "TERMINATE_THEOREM_REFUTED"),
                sidecar_vacuous=_certified(seq[-1], "vacuity", "SIDECAR_FLAG_VACUOUS"),
                early_false_subgoal=bool(early_kernel), early_sources=early_kernel,
                early_plausible_witness_only=early_witness_only and not early_kernel)


def summarize(records, *, stage, arms, index_prep_sec=0.0):
    """Report actual debits separately from the offline baseline and paired deltas."""
    index_prep_sec = duration(index_prep_sec)
    blocks = {}
    rows = []
    for record in records:
        row = trajectory(record)
        rows.append(row)
        block = blocks.setdefault(row["id"], {})
        arm = row["arm"]
        if arm in block or arm not in arms:
            raise ValueError("Duplicate or unexpected arm")
        block[arm] = row
        if arm == "00":
            block["Stop-at-2"] = trajectory(record, stop_at_2=True)
    if not blocks or any(set(b) != {*arms, "Stop-at-2"} for b in blocks.values()):
        raise ValueError("Expected complete paired blocks")
    by_arm = {arm: _with_active_total(_sum([b[arm] for b in blocks.values()], _TOTAL))
              for arm in (*arms, "Stop-at-2")}
    rates = {arm: dict(proved_rate=counts["proved"] / len(blocks),
                       refutation_coverage_rate=counts["certified_refuted"] / len(blocks),
                       sidecar_vacuous_rate=counts["sidecar_vacuous"] / len(blocks))
             for arm, counts in by_arm.items()}
    contrasts = {}
    for x, y in _PAIRS:
        if x not in by_arm or y not in by_arm:
            continue
        deltas = {k: [b[x][k] - b[y][k] for b in blocks.values()] for k in _TOTAL}
        contrasts[f"{x} vs {y}"] = dict(
            n=len(blocks), mean_delta=_with_active_total({k: fsum(v) / len(v) for k, v in deltas.items()}),
            wins=sum(d > 0 for d in deltas["proved"]), losses=sum(d < 0 for d in deltas["proved"]))
    totals = _with_active_total(_sum(rows, _TOTAL))
    report = dict(stage=stage, problems=len(blocks), rows=rows, arms=by_arm, rates=rates,
                  calls=totals["calls"], totals=totals, contrasts=contrasts,
                  index_prep_sec=index_prep_sec,
                  total_campaign_active_sec=fsum((totals["total_active_sec"], index_prep_sec)),
                  stop_at_2=[b["Stop-at-2"] for b in blocks.values()])
    if stage == "b_diag":
        kernel_ids = sorted({r["id"] for r in rows if r["early_false_subgoal"]})
        witness_only_ids = sorted({r["id"] for r in rows if r["early_plausible_witness_only"]}
                                  - set(kernel_ids))
        unsupported_ids = sorted({r["id"] for r in rows if r["context_unsupported_turns"] > 0})
        report["expansion_gate"] = dict(count=len(kernel_ids), ids=kernel_ids, threshold=3,
                                        passed=len(kernel_ids) >= 3, kernel_ids=kernel_ids,
                                        witness_only_ids=witness_only_ids,
                                        context_unsupported_ids=unsupported_ids,
                                        context_unsupported_turns=totals["context_unsupported_turns"])
    return report
