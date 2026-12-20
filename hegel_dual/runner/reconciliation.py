"""Reconcile native adapter outputs with the charged canonical action tape."""

from collections import Counter

from ..core.schema import canonical_semantic_hash as digest


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def audit_predictions(groups, keys, outcome, events):
    """Reconstruct the last usable fit at each group commitment."""
    fits = {fit["fit_id"]: fit for fit in outcome["fits"]}
    predictions = outcome["predictions"]
    _require(len(fits) == len(outcome["fits"]) and None not in fits, "duplicate or absent fit ID")
    _require(groups.keys() == predictions.keys(), "missing committed predictions")
    slots = {digest(keys[k]): k for k in groups}
    released = []
    active = None
    completed = 0

    def reconcile(key):
        pred = predictions[key]
        fit_id = pred["fit_id"]
        _require(fit_id == active and (pred["model"] == "fit") == (fit_id is not None),
                 "prediction does not use the active fit")
        trained = fits[fit_id]["groups"] if fit_id is not None else ()
        _require(tuple(pred["trained_on"]) == tuple(trained) and key not in trained,
                 "prediction training groups differ or include self")
        _require(len(pred["values"]) == len(groups[key]), "unserved prediction rows")

    for e in events:
        if e.verdict == "BUDGET_EXHAUSTED":
            continue
        if e.action.op == "REQUEST_PROBE":
            key = slots[e.action.probe_slot]
            reconcile(key)
            released.append(key)
        elif e.action.op == "ATTEMPT_CANDIDATE" and e.action.claim_id == "f":
            fit = outcome["fits"][completed]
            _require(tuple(fit["groups"]) == tuple(fit["trained_on"]) == tuple(released)
                     and e.observation.payload == digest(fit), "fit differs from released tape")
            completed += 1
            active = fit["fit_id"] if fit["committed"] else None
    for key in groups.keys() - set(released):
        reconcile(key)
    rows = sum(len(p["values"]) for p in predictions.values())
    _require(rows == outcome["rows_scored"] and completed == len(fits), "unmatched row or fit")
    return rows


def audit_maps(checks, events):
    indices = [i for i, e in enumerate(events) if e.action.op == "REUSE_WITNESS" and e.charged]
    _require(indices == [r["event_index"] for r in checks], "unreserved or missing archive map check")
    for i, check in zip(indices, checks, strict=True):
        event = events[i]
        expected = "T_MINUS_C0" if check["entailment_checked"] else "TRANSPORT_REFUSED"
        _require(event.action.claim_id == check["target"] and event.action.guard_id == check["map_id"]
                 and event.charged == (1 if check["cached"] else 2)
                 and event.observation.payload == digest(check) and event.verdict == expected,
                 "archive map does not match the recorded decision")


def audit_compilations(checks, usage, events, costs):
    """One scoped proof compilation per paid native check, including failed maps."""
    indices = [i for i, e in enumerate(events)
               if e.action.op not in ("OFFER_PRIOR", "ABSTAIN_OR_STOP") and e.charged]
    _require(indices == [r["action_index"] for r in checks], "unreserved or missing Lean check")
    calls, compilations = Counter(), Counter()
    for i, item in zip(indices, checks, strict=True):
        event, cost, check = events[i], costs[i], item["check"]
        client = item["client"]
        _require(event.action == item["action"] and client == (event.action.claim_id or event.action.probe_slot)
                 and event.charged == cost["reserved"] and event.observation.payload == digest(check)
                 and item["compilations"] == cost["compilations"] == 1
                 and 0 < item["calls"] == check["requests"] == sum(check["breakdown"].values()),
                 "Lean compilation or meter differs from reservation")
        calls[client] += item["calls"]
        compilations[client] += item["compilations"]
    _require(sum(r["compilations"] for r in costs) == len(indices)
             and usage.keys() == calls.keys()
             and all(v["compilations"] == compilations[k]
                     and v["calls"] == calls[k] == sum(v["breakdown"].values())
                     for k, v in usage.items()), "unmatched Lean compilations or requests")
    return len(indices)
