"""Inactive B255 funding record and a separate append-only rehearsal journal.

No journal entry grants authority. Even an edited ledger cannot enable a session.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
import fcntl
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
from types import MappingProxyType
from zoneinfo import ZoneInfo

from .bridge_b255 import B, CAPS, HOLDS, PROTOCOL, canonical, digest, pair_name, plans, require
from .bridge_eval import CALIBRATION_SHA256, DAY_FIELDS, day_digest, load_knots
from .bridge_replay import InterruptionEvent, replay, validate_interruption
from .bridge_timing import FIXTURE, FIXTURE_SHA256
from .p0_closure import PILOT_DIR, build_p0_closure, validate_inactive_p1_ledger


_PARENT_COMMIT = "0bcaa7c41de9f480e4ea59ece454966495176613"
_CLOSURE_SHA256 = "67a156f1edb27abd9ee2c9b9dd0cd3342c6a32c12fbbe01d9df42e83e4d8eff3"
_P1_SHA256 = "1f43a927236fcc50790456e94f8a501c989d09c67e0b4e6a783f0689ce1793d9"
_CALIBRATION = PILOT_DIR / "live_lt_aeon_dlpv_c3_v2/pilot_calibration.json"
_ROOT = Path(__file__).resolve().parents[3]
_ZURICH = ZoneInfo("Europe/Zurich")


def _read(path):
    require(path.resolve() == path and path.is_file(), "missing or redirected bridge input")
    return path.read_bytes()


def _sealed_json(path, expected):
    raw = _read(path)
    require(sha256(raw).hexdigest() == expected, f"changed seal for {path.name}")
    return json.loads(raw)


def build_ledger():
    """Check the 68 files, mirrors and certificate digests before issuing an inactive record."""
    closure = _sealed_json(PILOT_DIR / "closures/p0_optical_closure_v1.json", _CLOSURE_SHA256)
    validate_inactive_p1_ledger(_sealed_json(PILOT_DIR / "closures/p1_budget_ledger_inactive_v1.json", _P1_SHA256))
    require(canonical(build_p0_closure()) == canonical(closure) and closure["archive_custody_verified"]
            and closure["verified_file_count"] == 68, "unverified P0 custody")
    require(version("causalchamber") == closure["software"]["causalchamber"] == "1.0.0",
            "changed SDK version")
    load_knots(_CALIBRATION)
    reference = _sealed_json(FIXTURE, FIXTURE_SHA256)["blocks"]
    schedules = plans()
    require(canonical(schedules) == canonical({k: v["requests"] for k, v in reference.items()}),
            "bridge schedules changed")
    sources = [*Path(__file__).parent.glob("bridge*.py"), *_ROOT.glob("tests/test_track_b_bridge*.py"),
               _ROOT / "scripts/track_b/verify_bridge_b255_offline.py"]
    sources.extend(Path(__file__).parent / name for name in ("p0_closure.py", "remote_pilot.py", "p1_planning.py"))
    hashes = {str(p.relative_to(_ROOT)): sha256(_read(p)).hexdigest() for p in sorted(sources)}
    require(list(CAPS.items()) == [("B1", 90), ("B2", 110), ("B3", 110), ("B4", 90)],
            "changed block funding")
    wallet = closure["wallet_balance_reference"]
    gross = 0
    blocks = {}
    for name, cap in CAPS.items():
        gross += cap
        blocks[name] = dict(cap=cap, cumulative_cap=gross, wallet_floor=wallet - gross)
    funded = (gross * 100 + 84) // 85
    return dict(
        **HOLDS, version="bridge_ledger_inactive_v1", bridge_protocol=PROTOCOL, status="inactive",
        permitted_gross=0, gross_reserved=0, attempts=0, retries=0, purchases=0,
        max_bookable_gross=gross, funded_envelope=funded, contingency_credits=funded - gross,
        outside_envelope_credits=wallet - funded, expected_initial_wallet=wallet, blocks=blocks,
        allow_replenishment=False, allow_cross_block_transfer=False, allow_auto_chaining=False,
        allow_p0_reset_exemption=False, allow_p1_transfer=False,
        p0_closure_sha256=_CLOSURE_SHA256, p1_inactive_sha256=_P1_SHA256,
        parent_certificates=closure["certificates"], calibration_sha256=CALIBRATION_SHA256,
        chamber_id=closure["chamber_id"], config=closure["config"], config_version=closure["config_version"],
        sdk_version="1.0.0", codebase_version=closure["codebase_version"], interactive=True,
        parent_commit=_PARENT_COMMIT, source_sha256=hashes, executable_bundle_sha256=digest(hashes),
        reviewed_commit_bound_externally=True, plan_fixture_sha256=FIXTURE_SHA256,
        plan_sha256={name: digest(plan) for name, plan in schedules.items()},
    )


def bind_executable_commit(ledger: dict, commit_sha: str) -> MappingProxyType:
    """Snapshot an externally reviewed commit without changing the ledger it binds."""
    require(type(commit_sha) is str and re.fullmatch(r"[0-9a-f]{40}", commit_sha), "invalid reviewed commit")
    sources = ledger.get("source_sha256")
    require(ledger.get("parent_commit") == _PARENT_COMMIT and ledger.get("reviewed_commit_bound_externally") is True
            and isinstance(sources, dict) and sources
            and all(type(v) is str and re.fullmatch(r"[0-9a-f]{64}", v) for v in sources.values())
            and ledger.get("executable_bundle_sha256") == digest(sources), "invalid source binding")
    return MappingProxyType(dict(ledger_sha256=digest(ledger), parent_commit=_PARENT_COMMIT,
                                 executable_bundle_sha256=ledger["executable_bundle_sha256"],
                                 source_sha256=MappingProxyType(dict(sources)), reviewed_commit=commit_sha))


def refuse_live(ledger):
    if ledger.get("authorized") is not True:
        raise PermissionError("Inactive bridge ledger")
    raise PermissionError("Offline rehearsal has no live execution path")


def order_commitment(ledger, seed: int):
    """Freeze one pseudorandom bit separately from the actions it will govern."""
    require(type(seed) is int and 0 <= seed < 2**256, "expected unsigned 256-bit seed")
    bit = sha256(PROTOCOL.encode() + seed.to_bytes(32, "big")).digest()[0] & 1
    return dict(seed=seed, algorithm="SHA-256(protocol UTF-8 || seed uint256 big-endian), byte 0 low bit",
                order_bit=bit, probe_first=bool(bit), ledger_sha256=digest(ledger))


def _utc(value):
    value = datetime.fromisoformat(value) if isinstance(value, str) else value
    require(isinstance(value, datetime) and value.utcoffset() is not None, "timezone-aware instant required")
    return value.astimezone(UTC)


def check_day_separation(earlier, later):
    start, stop = _utc(earlier), _utc(later)
    require(stop - start >= timedelta(hours=24)
            and start.astimezone(_ZURICH).date() != stop.astimezone(_ZURICH).date(),
            "separate Zurich dates at least 24 hours apart required")


def _screen_evidence(screen):
    """Derive the same receipt fields when sealing and when checking a replay."""
    private = screen["private"]
    parts = private["raw"]
    require(isinstance(parts, list), "invalid raw request list")
    require(type(screen["received"]) is int and len(parts) == screen["received"], "missing sealed request envelope")
    hashes = []
    rows = []
    for q, part in enumerate(parts):
        require(type(part["request"]) is int and part["request"] == q
                and isinstance(part["rows"], list), "invalid request envelope")
        hashes.append(digest(part["rows"]))
        require(hashes[-1] == part["sha256"], "changed request payload")
        rows.extend(part["rows"])
    return dict(raw_sha256=digest(rows), row_count=len(rows), planned=screen["planned"],
                attempted=screen["attempted"], received=screen["received"],
                request_counts=[len(part["rows"]) for part in parts], request_sha256=hashes,
                timing=private["timing"], timing_sha256=digest(private["timing"]),
                boundaries=private["boundaries"], screen_sha256=digest(screen))


def _check_day_metadata(report, block, count):
    """Day-only projections may carry only consistent, complete replay metadata."""
    expected = dict(**HOLDS, name=block, stopped=False, planned=count, attempted=count, received=count,
                    retries=0, missing_sweeps=[], diagnostic_reached=False, prefix_decision_required=False)
    require(report.keys() <= DAY_FIELDS | expected.keys() | {"private", "public"}
            and ("private" in report) == ("public" in report), "unknown or partial day evidence")
    for key in report.keys() & expected.keys():
        value = expected[key]
        require(type(report[key]) is type(value) and report[key] == value, "contradictory day metadata")


def verify_day_receipts(receipts, b2, b3):
    """Check the complete conditioning and day chain before issuing a joint screen."""
    schedules = plans()
    prior = None
    for block, report in (("B1", None), ("B2", b2), ("B3", b3)):
        receipt = receipts[block]
        plan = schedules[block]
        require(receipt["receipt_sha256"] == digest({k: v for k, v in receipt.items() if k != "receipt_sha256"})
                and receipt["block"] == receipt["plan_name"] == block
                and receipt["plan_sha256"] == digest(plan)
                and receipt["reconciled"] is receipt["passed"] is True
                and all(type(receipt[k]) is int and receipt[k] == len(plan)
                        for k in ("planned", "attempted", "received"))
                and not {"interruption", "transport_diagnostic"} & receipt.keys()
                and receipt["prior_receipt_sha256"] == (None if prior is None else prior["receipt_sha256"])
                and receipt["request_counts"] == [sum(n for op, n, _ in req if op == "MSR") for req in plan]
                and len(receipt["request_sha256"]) == len(plan)
                and len(receipt["boundaries"]) == len(plan) + 1
                and receipt["timing_sha256"] == digest(receipt["timing"]),
                "invalid day receipt")
        if prior is None:
            require(receipt["conditioning_screen_passed"] is True, "missing B1 prerequisite")
        else:
            _check_day_metadata(report, block, len(plan))
            require(_utc(receipt["when"]) > _utc(prior["when"])
                    and receipt["wallet_before"] == prior["wallet_after"]
                    and receipt["plan_sha256"] == report["plan_sha256"]
                    and receipt["raw_sha256"] == report["raw_sha256"]
                    and receipt["day_sha256"] == day_digest(report), "unbound day result")
            if "private" in report:
                evidence = _screen_evidence(report)
                require(all(receipt[key] == value for key, value in evidence.items()),
                        "unbound replay evidence")
        prior = receipt
    require(b2["raw_sha256"] != b3["raw_sha256"] and b2["plan_sha256"] != b3["plan_sha256"],
            "repeated evaluator day")
    check_day_separation(receipts["B2"]["when"], receipts["B3"]["when"])


class DryRunJournal:
    """Persist only synthetic intents and reconciliations, one exclusive file per transition.

    The directory lock spans read/check/write and fsync. An interrupted write
    leaves a consumed slot or an unreadable journal, both of which halt progress.
    """

    def __init__(self, directory: Path, ledger: dict, order: dict):
        self.directory = Path(directory).absolute()
        require(self.directory.is_dir() and self.directory.resolve() == self.directory
                and self.directory.is_relative_to(PILOT_DIR / "bridge_b255"), "unsafe rehearsal directory")
        require(canonical(ledger) == canonical(build_ledger()), "changed inactive ledger or funding law")
        require(canonical(order) == canonical(order_commitment(ledger, order["seed"])), "changed order")
        self.ledger, self.order = ledger, order
        self._binding = digest([ledger, order])

    @contextmanager
    def _locked(self):
        require(digest([self.ledger, self.order]) == self._binding, "changed journal inputs")
        fd = os.open(self.directory, os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            state = dict(dry_run=True, authorized=False, ledger_sha256=digest(self.ledger), order=self.order,
                         gross_reserved=0, attempts=0, retries=0, purchases=0, frozen=False,
                         wallet=self.ledger["expected_initial_wallet"], records={})
            files = sorted(self.directory.glob("transition-*.json"))
            for index, path in enumerate(files):
                require(path.name == f"transition-{index}.json" and index < 8, "journal gap")
                record = json.loads(_read(path))
                require(record["predecessor"] == digest(state)
                        and record["sha256"] == digest(record["state"]), "stale or corrupted journal")
                state = record["state"]
            yield state, fd, len(files), digest(state)
        finally:
            os.close(fd)

    @staticmethod
    def _append(state, fd, index, predecessor):
        data = canonical(dict(state=state, predecessor=predecessor, sha256=digest(state)))
        entry = os.open(f"transition-{index}.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=fd)
        with os.fdopen(entry, "wb") as file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        os.fsync(fd)

    def snapshot(self):
        with self._locked() as (state, *_):
            return state

    def begin(self, block, *, wallet: int, when: datetime | str, fresh: bool):
        """Return only after the full cap is charged. No dispatch or automatic continuation."""
        with self._locked() as (state, *commit):
            require(fresh is True and type(wallet) is int and wallet == state["wallet"],
                    "stale provider state or wallet")
            previous = state["records"]
            require(not state["frozen"] and block in CAPS and block not in previous
                    and block == tuple(CAPS)[len(previous)], "unreleased, consumed or competing block")
            instant = _utc(when)
            if previous:
                prior = previous[tuple(CAPS)[len(previous)-1]]
                require(prior["passed"] is True and instant > _utc(prior["when"]), "prior screen or chronology")
            if block == "B3":
                check_day_separation(previous["B2"]["when"], instant)
            rule = self.ledger["blocks"][block]
            cap = rule["cap"]
            require(wallet - cap >= rule["wallet_floor"] and state["gross_reserved"] + cap == rule["cumulative_cap"],
                    "insufficient wallet or gross allowance")
            previous[block] = dict(block=block, wallet_before=wallet, when=instant.isoformat(), cap=cap,
                                   reconciled=False, passed=False)
            state["gross_reserved"] += cap
            state["attempts"] += 1
            state["frozen"] = True
            self._append(state, *commit)
            return previous[block]

    def reconcile(self, block, *, wallet_after: int | None = None, charge: int | None = None,
                  refund: int | None = None, passed: bool, rows: list, plan_name: str, timing=None, screen=None,
                  interruption: InterruptionEvent | dict | None = None, opening_uncertain: bool = False):
        """Recompute the submitted screen against the exact received envelopes and timing."""
        with self._locked() as (state, *commit):
            row = state["records"].get(block)
            require(row and not row["reconciled"] and state["frozen"], "missing or consumed intent")
            require(opening_uncertain is False, "unresolved opening")
            require(type(passed) is bool and all(type(v) is int for v in (charge, refund, wallet_after))
                    and charge == row["cap"] and 0 <= refund <= charge
                    and wallet_after == row["wallet_before"] - charge + refund, "unreconciled transactions")
            choices = ([pair_name(self.order["probe_first"], p) for p in (-B, 0, B)]
                       if block == "B4" else [block])
            require(plan_name in choices, "wrong order or shadow branch")
            require(isinstance(timing, dict) and isinstance(screen, dict),
                    "missing screen or timing evidence")
            event = validate_interruption(plan_name, interruption) if interruption is not None else None
            knots = load_knots(_CALIBRATION)
            actual = replay(plan_name, rows, knots, timing=timing, interruption=event)
            evidence = _screen_evidence(actual)
            require(actual["passed"] is passed and evidence["screen_sha256"] == digest(screen),
                    "screen does not match received evidence")
            sealed = json.loads(canonical(actual))["private"]
            if "unpartitioned_payload" in sealed:
                # An ambiguous fixture must fail again with its original boundaries unknown.
                require(not passed, "ambiguous response cannot pass")
                sealed_rows = sealed["unpartitioned_payload"]
            else:
                sealed_rows = [part["rows"] for part in sealed["raw"]]
            replayed = replay(plan_name, sealed_rows, knots, timing=sealed["timing"],
                              interruption=sealed.get("interruption") if event is not None else None)
            require(replayed["passed"] is passed and digest(replayed) == evidence["screen_sha256"],
                    "screen does not reproduce from sealed evidence")
            if event is not None:
                private = actual["private"]
                require(not passed and "interruption" in private, "interruption was not reached")
                row.update(interruption=private["interruption"], transport_diagnostic=private["transport_diagnostic"])
            prior = {"B2": "B1", "B3": "B2", "B4": "B3"}.get(block)
            row.update(reconciled=True, wallet_after=wallet_after, charge=charge, refund=refund,
                       net_debit=charge-refund, passed=passed, plan_name=plan_name,
                       prior_receipt_sha256=state["records"][prior]["receipt_sha256"] if prior else None,
                       plan_sha256=digest(plans()[plan_name]), **evidence)
            if block == "B1":
                row["conditioning_screen_passed"] = actual.get("conditioning_screen_passed", False)
            elif block in ("B2", "B3") and passed:
                row["day_sha256"] = day_digest(actual)
            row["receipt_sha256"] = digest(row)
            state.update(wallet=wallet_after, frozen=not passed)
            self._append(state, *commit)
            return row
