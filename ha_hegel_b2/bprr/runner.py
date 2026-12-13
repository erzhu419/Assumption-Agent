"""Serial BPRR runner. A lost request or Lean verdict requires reconciliation.

Run with python3 -m ha_hegel_b2.bprr.runner --stage a --out-dir /tmp/bprr-a.
The default mock client still uses the sandboxed Lean verifier.
"""

import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import subprocess
from time import monotonic

from .. import checkpoint as cp, lean_box, lean_preflight, lean_verifier as lean
from . import client, metrics, panels, refute, repair, scope

_HERE = Path(__file__).parent
_LIVE_ARMS = {"b_diag": ("00", "01"), "a": panels.ARMS}
_LIVE_MAX_CALLS = {"b_diag": 96, "a": 512}
_LIVE_TOTAL_BUDGET = 608
_LIVE_ROOT = _HERE.parents[1] / "workflow" / "01_bprr_live"
_LIVE_ACCOUNT_DIR = Path.home() / ".cache" / "ha_hegel_b2_bprr_live"
_LIVE_STAGE_DIRS = {"b_diag": "stage_b1_putnam12", "a": "stage_a_proofnet32"}
_MOCK = ("first | assumption | rfl | simp", "first | omega | norm_num",
         "first | ring | positivity", "first | contradiction | exact True.intro")
_F_INSTRUCTION = ("If the statement is false, instead return one ```lean-refute block.\n"
                  "Give tactics for the negation of the entire declaration with all binders closed.")
_ACTIONS = {"whole": ("WHOLE_THEOREM_REFUTED", "TERMINATE_THEOREM_REFUTED"),
            "local": ("SUBGOAL_REFUTED", "PRUNE_SUBGOAL_CONTINUE_MAIN"),
            "sidecar": ("PREMISE_VACUOUS", "SIDECAR_FLAG_VACUOUS")}


def prompt(row, stage, arm, seq):
    parts = ["Prove the declaration in Lean 4.15.0. Return only a Lean tactic body. "
             "Use sound Mathlib tactics and no placeholders."]
    if stage == "a":
        parts.append(_F_INSTRUCTION)
    if row.get("nl_statement"):
        parts.append(row["nl_statement"])
    parts.append(row["header"] + "\n\n" + row["formal_statement"])
    if seq:
        last = metrics.effective(seq[-1])
        parts.extend(["Previous attempt\n" + last["body"],
                      "Lean diagnostics\n" + last["verification"]["raw_output"]])
        prefix = max((metrics.effective(a)["verification"]["verified_prefix"] for a in seq),
                     key=len)
        intervention = seq[-1].get("refute")
        if (stage == "b_diag" and arm[1] == "1" and intervention and intervention["certified"]
                and intervention["certificate_source"] == "kernel_certified"):
            prefix = intervention["verified_prefix"]
            parts.append(intervention["feedback"])
        if prefix:
            parts.append("Verified prefix\n" + prefix)
    return "\n\n".join(parts)


def _request(text, turn, config):
    client.check_binding(config["model"], config["effort"])
    if config["mode"] == "mock":
        return client.LLMResponse(_MOCK[turn-1], dict.fromkeys(client.USAGE_KEYS, 0), 0.)
    return client.live_response(text, model=config["model"], effort=config["effort"],
                                timeout=client.TIMEOUT)


def live_stage_dir(stage):
    return _LIVE_ROOT / _LIVE_STAGE_DIRS[stage]


def _git_clean_head(repo_root=None):
    root = _HERE.parents[1] if repo_root is None else repo_root
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).removesuffix("\n")
    if not re.fullmatch(r"[0-9a-f]{40}", head):
        raise ValueError("Invalid Git HEAD")
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all"],
                               cwd=root, text=True):
        raise ValueError("Live runs require a clean Git working tree")
    return head


def _protocol(stage, mode, arms, model, effort, rows, approved_commit=None):
    if mode not in ("mock", "live") or stage not in ("a", "b_diag"):
        raise ValueError("Unknown mode or stage")
    client.check_binding(model, effort)
    if mode == "live":
        if (not isinstance(approved_commit, str) or not re.fullmatch(r"[0-9a-f]{40}", approved_commit)
                or approved_commit != _git_clean_head()):
            raise ValueError("Live runs require the approved commit at HEAD")
        if len(rows) * len(arms) * metrics.TURNS > _LIVE_MAX_CALLS[stage]:
            raise ValueError("Live stage exceeds its call budget")
    # Include the BPRR client and the frozen helpers it imports.
    files = [*_HERE.glob("*.py"), *(_HERE / "lean").glob("*.lean"), panels.PANELS[stage]]
    files += [_HERE.parent / (name + ".py") for name in (
        "checkpoint", "cli_client", "lean_box", "lean_preflight", "lean_verifier", "runtime_static")]
    code = {str(p.relative_to(_HERE.parent)): sha256(p.read_bytes()).hexdigest() for p in files}
    config = dict(schema=2, stage=stage, mode=mode, arms=list(arms), turns=metrics.TURNS,
                  model=model, effort=effort, timeout=client.TIMEOUT, route=client.ROUTE,
                  code=code, panel_sha256=panels.PANEL_SHA256[stage], rows_sha256=cp.digest(rows),
                  executables=lean_box.runtime_digests())
    if mode == "live":
        config.update(approved_commit=approved_commit, max_calls=_LIVE_MAX_CALLS[stage])
        config["lean"] = lean_preflight.preflight()
        runtime = client.validate_cli_pin(effort, model=model)
        if (runtime["account"], runtime["model"], runtime["effort"]) != ("zl701465", model, effort):
            raise ValueError("Runtime binding drift")
        config["runtime"] = runtime
    return dict(config, protocol_sha256=cp.digest(config))


@contextmanager
def _live_account_lock(account="zl701465"):
    if _LIVE_ACCOUNT_DIR.absolute() != _LIVE_ACCOUNT_DIR.resolve():
        raise ValueError("Expected an unaliased live account directory")
    _LIVE_ACCOUNT_DIR.mkdir(mode=0o700, exist_ok=True, parents=True)
    path = _LIVE_ACCOUNT_DIR / f"account_{account}.lock"
    if path.is_symlink():
        raise ValueError("Unexpected live account lock alias")
    with open(path, "a", opener=lambda p, f: os.open(p, f | os.O_NOFOLLOW)) as lock:
        info = os.fstat(lock.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("Unexpected live account lock or alias")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


@contextmanager
def _locked(directory):
    directory.mkdir(exist_ok=True, parents=True)
    if directory.absolute() != directory.resolve():
        raise ValueError("Expected an unaliased output directory")
    with open(directory / "run.lock", "a", opener=lambda p, f: os.open(p, f | os.O_NOFOLLOW)) as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any(p.is_symlink() or not p.is_file() or p.stat().st_nlink != 1
               for p in directory.iterdir()):
            raise ValueError("Unexpected output entry or alias")
        yield


def _read(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.pop("receipt_sha256", None) != cp.digest(data):
        raise ValueError("Receipt digest mismatch in " + path.name)
    return data


def _live_registration(path, directory, config):
    """Check the proposed reservation under the account lock before restoring any work."""
    if path.is_symlink() or (path.exists() and (not path.is_file() or path.stat().st_nlink != 1)):
        raise ValueError("Unexpected live registry or alias")
    registry = _read(path) if path.exists() else {}
    stage = config["stage"]
    entry = dict(out_dir=str(directory.resolve()), approved_commit=config["approved_commit"],
                 protocol_sha256=config["protocol_sha256"], max_calls=config["max_calls"],
                 status="in_progress", dispatched_calls=0, committed_calls=0)
    for other, registered in registry.items():
        dispatched = registered.get("dispatched_calls")
        committed = registered.get("committed_calls")
        limit = registered.get("max_calls")
        if (type(dispatched) is not int or type(committed) is not int or type(limit) is not int
                or limit != _LIVE_MAX_CALLS.get(other) or not 0 <= committed <= dispatched <= limit
                or registered.get("status") not in ("in_progress", "completed")):
            raise ValueError("Invalid live registry call progress")
        if other == stage:
            entry.update(dispatched_calls=dispatched, committed_calls=committed)
            continue
        if registered.get("out_dir") == entry["out_dir"]:
            raise ValueError("Live registry directory collision across stages")
        other_dir = Path(registered["out_dir"])
        if dispatched != committed or (registered["status"] == "in_progress" and
                any((other_dir / name).exists() for name in ("pending.json", "index_prep.pending"))):
            raise ValueError(f"Another live stage ({other}) has an unresolved pending operation; "
                             f"reconcile before starting {stage}")
    if stage in registry:
        if registry[stage]["status"] == "completed":
            raise ValueError("Live stage already completed")
        if registry[stage] != entry:
            raise ValueError("Live registry does not match the requested stage")
        if not (directory / "protocol.json").is_file():
            raise ValueError("Missing protocol for registered live stage")
    registry[stage] = entry
    if sum(r["max_calls"] for r in registry.values()) > _LIVE_TOTAL_BUDGET:
        raise ValueError("Total live call budget exceeded")
    return registry


def _check_proof(data):
    result = lean.LeanVerifyResult(**data)
    if (type(result.proved) is not bool or type(result.timed_out) is not bool
            or result.proved and (result.timed_out or result.errors)):
        raise ValueError("Invalid Lean verdict")
    lean_preflight.ensure_verification(result)
    return result


def _authorize(cert, role):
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
        expected_mode = {"whole": "whole", "local": "sub", "sidecar": "vacuous"}[role]
        if (evidence["certified"] is not True or not evidence["checks"]
                or evidence["status"] != "kernel_certified"
                or set(evidence["axioms"]) - scope._STANDARD
                or not isinstance(ledger, (list, tuple))
                or not any(isinstance(check, dict) and check.get("mode") == expected_mode
                           and check.get("status") == "kernel_certified" for check in ledger)):
            raise ValueError("Invalid certificate evidence")


def _original(header, statement, body):
    start = monotonic()
    result = lean.verify_proof(header, statement, body)
    return dict(body=body, verification=asdict(result), elapsed_sec=monotonic() - start)


def _repair(header, statement, body, verification):
    success, candidate, result, meta = repair.attempt_local_repair(header, statement, body, verification)
    return dict(meta, repaired=success, body=candidate, verification=asdict(result) if result else None)


def _phases(config, row, arm, seq, attempt, pending=None):
    """Run missing phases or validate a saved prefix. Replay never starts Lean."""
    def phase(key, compute):
        if key not in attempt:
            if pending is None:
                raise ValueError("Missing " + key + " receipt")
            cp.save(pending, dict(attempt, verification_in_progress=key))
            attempt[key] = compute()
            cp.save(pending, attempt)
        return attempt[key]

    metrics.validate_response(attempt["response"])
    raw = attempt["response"]["text"]
    header, statement = row["header"], row["formal_statement"]
    body = refute.extract_proof_body(raw)
    original = phase("original", lambda: _original(header, statement, body))
    if original["body"] != body:
        raise ValueError("Positive proof body changed")
    result = _check_proof(original["verification"])
    if arm[0] == "1" and body and not result.proved:
        edit = phase("repair", lambda: _repair(header, statement, body, result))
        if edit["repaired"]:
            if (not edit["checks"] or not edit["body"] or
                    not _check_proof(edit["verification"]).proved):
                raise ValueError("Unverified local repair")
        elif edit["body"] is not None or edit["verification"] is not None:
            raise ValueError("Failed repair leaked into trajectory")
    elif "repair" in attempt:
        raise ValueError("Unexpected repair")

    effective = metrics.effective(attempt)
    proved = effective["verification"]["proved"]
    if arm[1] == "1" and not proved:
        whole = config["stage"] == "a"

        def refutation():
            if whole:
                return asdict(refute.attempt_whole_refutation(header, statement, raw, body, result))
            return asdict(refute.attempt_subgoal_refutation(header, statement, body, result))

        intervention = phase("refute", refutation)
        _authorize(intervention, "whole" if whole else "local")
    elif "refute" in attempt:
        raise ValueError("Unexpected refutation")

    # Audit exactly once per completed trajectory, after the terminal decision.
    if metrics.finished(seq + [attempt]):
        audit = phase("vacuity", lambda: asdict(scope.audit_premise_vacuity(
            header, statement, verified_proof_body=effective["body"] if proved else None)))
        _authorize(audit, "sidecar")
    elif "vacuity" in attempt:
        raise ValueError("Premature sidecar audit")
    metrics.turn_cost(attempt)


def _key(row, arm, seq, config, head):
    text = prompt(row, config["stage"], arm, seq)
    return text, dict(theorem_id=row["id"], arm=arm, protocol_sha256=config["protocol_sha256"],
                      turn=len(seq)+1, ordinal=head["count"]+1, previous=head["sha256"],
                      prompt_sha256=sha256(text.encode()).hexdigest())


def _match(attempt, key):
    if any(attempt.get(k) != v for k, v in key.items()):
        raise ValueError("Invalid receipt order, identity or prompt")


def _next(attempt):
    return dict(count=attempt["ordinal"], sha256=cp.digest(attempt))


def _restore(directory, config, jobs):
    """Check the entire chain before issuing any new request, including a lost tail."""
    protocol = directory / "protocol.json"
    summary = directory / "summary.json"
    pending = directory / "pending.json"
    cursor = directory / "cursor.json"
    prep_marker = directory / "index_prep.pending"
    if prep_marker.exists():
        raise ValueError("Interrupted public index preparation. Reconcile before continuing.")
    fresh = not protocol.exists()
    index_prep_sec = 0.
    if not fresh:
        stored = _read(protocol)
        index_prep_sec = metrics.duration(stored.pop("index_prep_sec"))
        if stored != config:
            raise ValueError("Protocol drift. Use a different directory.")
    elif any(directory.glob("*.json")):
        raise ValueError("Receipts without a protocol")
    initial = dict(count=0, sha256=config["protocol_sha256"])
    head = previous = initial
    saved = {}
    incomplete = False
    found = set(directory.glob("*.json")) - {protocol, summary, cursor, pending}
    for path, row, arm in jobs:
        if path not in found:
            incomplete = True
            continue
        if incomplete:
            raise ValueError("Receipt after an incomplete cell")
        found.remove(path)
        record = _read(path)
        if (record["theorem_id"], record["arm"], record["protocol_sha256"]) != (
                row["id"], arm, config["protocol_sha256"]):
            raise ValueError("Wrong cell identity")
        prior = []
        if not record["attempts"]:
            raise ValueError("Empty cell receipt")
        for attempt in record["attempts"]:
            if metrics.finished(prior):
                raise ValueError("Attempt after termination")
            _match(attempt, _key(row, arm, prior, config, head)[1])
            _phases(config, row, arm, prior, attempt)
            prior.append(attempt)
            previous, head = head, _next(attempt)
        saved[path] = record
        incomplete = not metrics.finished(prior)
    if found or incomplete and summary.exists():
        raise ValueError("Unexpected or missing cell receipts")

    committed = _read(cursor) if cursor.exists() else initial
    active = _read(pending) if pending.exists() else None
    # Crash between atomic cell replacement, cursor advance and journal removal.
    if active and head != initial and cp.digest(active) == head["sha256"]:
        if committed not in (head, previous):
            raise ValueError("Cursor mismatch at interrupted commit")
        cp.save(cursor, head)
        pending.unlink()
        active = None
    elif committed != head:
        raise ValueError("Missing or changed receipt at committed cursor")
    if active is not None:
        if not incomplete:
            raise ValueError("Pending work after a completed run")
        if "response" not in active:
            raise ValueError("Interrupted pending request. Reconcile before resending.")
        if "verification_in_progress" in active:
            raise ValueError("Interrupted Lean " + active["verification_in_progress"] +
                             ". Reconcile the verdict and cost before continuing.")

    return saved, active, head, index_prep_sec


def _prepare_index(directory, config, jobs, saved, index_prep_sec, fresh):
    # Keep measured costs in the authenticated receipt, outside the stable
    # protocol hash used by every turn. A cold process resuming unfinished
    # repair work must also bill its reload. Closed replay does no index work.
    needs_index = any(arm[0] == "1" and
                      (path not in saved or not metrics.finished(saved[path]["attempts"]))
                      for path, _, arm in jobs)
    if needs_index and (fresh or not repair.index_ready()):
        prep_marker = directory / "index_prep.pending"
        cp.save(prep_marker, dict(protocol_sha256=config["protocol_sha256"], phase="index_prep"))
        start = monotonic()
        repair.prepare_index()
        index_prep_sec += metrics.duration(monotonic() - start)
        cp.save(directory / "protocol.json", dict(config, index_prep_sec=index_prep_sec))
        prep_marker.unlink()
    return index_prep_sec


def _execute(directory, config, rows, arms):
    jobs = [(directory / f"{i:03d}-{arm}.json", row, arm)
            for i, row in enumerate(rows, 1) for arm in row["order"] if arm in arms]
    registry_path = _LIVE_ACCOUNT_DIR / "live_registry.json"
    live = config["mode"] == "live"
    if live:
        registry = _live_registration(registry_path, directory, config)
    saved, active, head, index_prep_sec = _restore(directory, config, jobs)
    protocol = directory / "protocol.json"
    fresh = not protocol.exists()
    if fresh:
        cp.save(protocol, dict(config, index_prep_sec=index_prep_sec))
    if live:
        entry = registry[config["stage"]]
        # Crash between atomic receipt/cursor commit and registry committed_calls advance.
        if (active is None and head["count"] == entry["dispatched_calls"]
                and head["count"] == entry["committed_calls"] + 1):
            entry["committed_calls"] = head["count"]
        if (head["count"] != entry["committed_calls"] or
                entry["dispatched_calls"] != entry["committed_calls"] + int(active is not None)):
            raise ValueError("Live registry call progress disagrees with restored receipts")
        # Reserve after the protocol is durable, before even the first index preparation.
        cp.save(registry_path, registry)
    index_prep_sec = _prepare_index(directory, config, jobs, saved, index_prep_sec, fresh)
    pending = directory / "pending.json"
    records = []
    for path, row, arm in jobs:
        record = saved.get(path, dict(theorem_id=row["id"], arm=arm, attempts=[],
                                      protocol_sha256=config["protocol_sha256"]))
        seq = record["attempts"]
        while not metrics.finished(seq):
            text, key = _key(row, arm, seq, config, head)
            if active is None:
                if live:
                    if _git_clean_head() != config["approved_commit"]:
                        raise ValueError("Live runs require the approved commit at HEAD")
                    if key["ordinal"] > config["max_calls"]:
                        raise ValueError("Live request exceeds the stage call budget")
                cp.save(pending, key)
                if live:
                    if entry["dispatched_calls"] + 1 > config["max_calls"]:
                        raise ValueError("Live request exceeds the stage call budget")
                    entry["dispatched_calls"] += 1
                    cp.save(registry_path, registry)
                reply = _request(text, key["turn"], config)
                active = dict(key, response=asdict(reply))
                cp.save(pending, active)
            _match(active, key)
            _phases(config, row, arm, seq, active, pending)
            seq.append(active)
            cp.save(path, record)
            head = _next(active)
            cp.save(directory / "cursor.json", head)
            pending.unlink()
            if live:
                entry["committed_calls"] = head["count"]
                cp.save(registry_path, registry)
            active = None
        records.append(record)
    report = metrics.summarize(records, stage=config["stage"], arms=arms,
                               index_prep_sec=index_prep_sec)
    if report["calls"] != head["count"]:
        raise ValueError("Unaccounted calls")
    report.update(protocol_sha256=config["protocol_sha256"], mode=config["mode"])
    summary = directory / "summary.json"
    if summary.exists():
        if json.loads(summary.read_text()) != report:
            raise ValueError("Changed run summary")
    else:
        cp.write_json(summary, report)
    if live:
        entry["status"] = "completed"
        cp.save(registry_path, registry)
    return report


def run(out_dir, *, stage="a", mode="mock", arms=None, model=client.AB_MODEL,
        effort=client.AB_EFFORT, approved_commit=None):
    """Execute or resume a complete frozen design in a dedicated output directory."""
    client.check_binding(model, effort)
    if isinstance(arms, str):
        arms = arms.split(",")
    if stage not in _LIVE_ARMS or mode not in ("mock", "live"):
        raise ValueError("Unknown mode or stage")
    default = _LIVE_ARMS[stage]
    arms = default if arms is None else tuple(arms)
    directory = Path(out_dir)
    if mode == "live":
        if arms != _LIVE_ARMS[stage]:
            raise ValueError("Wrong arms for live stage")
        canonical = live_stage_dir(stage)
        if not (directory.absolute() == directory.resolve() == canonical.resolve()
                == canonical.absolute()):
            raise ValueError("Expected the canonical live stage directory")
    elif arms not in (default, panels.ARMS):
        raise ValueError("Expected the full factorial or Stage B diagnostic pair")
    account_lock = _live_account_lock() if mode == "live" else nullcontext()
    with account_lock, _locked(directory):
        rows = panels.load_panel(stage)
        config = _protocol(stage, mode, arms, model, effort, rows, approved_commit)
        return _execute(directory, config, rows, arms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["a", "b_diag"], required=True)
    parser.add_argument("--mode", choices=["mock", "live"], default="mock")
    parser.add_argument("--arms", choices=["00,01", "00,10,01,11"])
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--approved-commit")
    parser.add_argument("--model", default=client.AB_MODEL)
    parser.add_argument("--effort", default=client.AB_EFFORT)
    report = run(**vars(parser.parse_args()))
    print(json.dumps({k: v for k, v in report.items() if k not in {"rows", "stop_at_2"}}, indent=2))


if __name__ == "__main__":
    main()
