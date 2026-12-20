"""R56. Inject SDK failures into the isolated temporary Turn 15 campaign."""

import hashlib
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import requests
from causalchamber import lab
from causalchamber.lab.exceptions import LabError, UserError

from test_track_b_pilot import TURN15_CLI, cli, events, l4a_campaign, offline, pilot, read


CANARY = "NeverPersistTransportCanary"
WIRE_SHA256 = "131ad786bee60eb13b5fbdc2643bcd61edfc2abd388f27593c4a462a30a28444"


@pytest.fixture(autouse=True)
def no_transport(monkeypatch, offline):
    # l4a_campaign additionally disables socket connections and DNS.
    def blocked(*args, **kwargs):
        pytest.fail("Unexpected network request or queue quote")

    monkeypatch.setattr(requests.sessions.Session, "request", blocked)
    monkeypatch.setattr(lab.Protocol, "cost", blocked)


def test_legacy_dry_run_redacts_dynamic_exception_class(tmp_path, monkeypatch, capsys):
    error_type = type(CANARY, (Exception,), {})

    def fail_first_submission(self, wire):
        raise error_type(CANARY)

    monkeypatch.setattr(pilot._MockSession, "_submit_instructions", fail_first_submission)
    assert cli.main(["--mode", "dry-run", "--out-dir", str(tmp_path), "--blocks", "L0"]) == 1
    captured = capsys.readouterr()
    dispatch, = [e for e in events(tmp_path) if e["event"] == "dispatch"]
    assert dispatch["block"] == "L0" and dispatch["retries"] == 0
    result = read(tmp_path)
    attempt, = result["blocks"]["L0"]["attempts"]
    assert result["interruption"] == attempt["transport_diagnostic"]["error_class"] == "UnexpectedError"
    assert CANARY not in captured.out + captured.err
    assert "Pilot failed (UnexpectedError)" in captured.err
    for name in ("events.jsonl", "pilot_calibration.json", "pilot_report.md"):
        assert CANARY not in (tmp_path / name).read_text()


def sdk_error(code, request_id, scheduler_id):
    response = requests.Response()
    response.status_code = code
    response.url = f"https://{CANARY}.invalid/?token={CANARY}"
    response.headers["Authorization"] = f"Bearer {CANARY}"
    response._content = json.dumps(dict(message=CANARY, secret=CANARY,
                                        request_id=request_id, scheduler_id=scheduler_id)).encode()
    cls = UserError if code in {400, 401, 402, 403, 409, 422} else LabError
    error = cls.from_response(response)
    error.response = response
    return error


def assert_private(case, capsys, expected):
    captured = capsys.readouterr()
    report = (case.out / "pilot_report.md").read_text()
    for output in (captured.out, captured.err, report, (case.out / "events.jsonl").read_text(),
                   (case.out / "pilot_calibration.json").read_text()):
        assert CANARY not in output
    for identifier in expected["private"].values():
        if identifier:
            assert identifier not in captured.out + captured.err + report
    result = read(case.out)
    attempt, = result["blocks"]["L4A"]["attempts"]
    closed, = [e for e in events(case.out) if e["event"] == "closed"]
    assert attempt["transport_diagnostic"] == closed["transport_diagnostic"] == expected
    assert result["interruption"] == expected["error_class"]
    return result


@pytest.mark.parametrize("code,error_class", [
    *((n, "UserError") for n in (400, 401, 402, 403, 409, 422)),
    (503, "LabError"), (None, "ConnectionError"), (None, "TimeoutError"),
    (None, "KeyboardInterrupt"), (None, "UnexpectedError"),
])
def test_request_four_partial_evidence_and_redaction(l4a_campaign, monkeypatch, capsys, code, error_class):
    case = l4a_campaign
    request, scheduler = ("req.1:AB-C_4", "scheduler-22") if code else (None, None)
    if code:
        error = sdk_error(code, request, scheduler)
    else:
        error = {"ConnectionError": requests.ConnectionError, "TimeoutError": TimeoutError,
                 "KeyboardInterrupt": KeyboardInterrupt,
                 "UnexpectedError": type(CANARY, (Exception,), {})}[error_class](CANARY)
    submit = pilot._MockSession._submit_instructions
    calls = []

    def interrupt(self, wire):
        calls.append(self.owner.current_label)
        if len(calls) == 4:
            self.owner.now += .75
            raise error
        return submit(self, wire)

    monkeypatch.setattr(pilot._MockSession, "_submit_instructions", interrupt)
    assert cli.main(TURN15_CLI) == 1
    result = assert_private(case, capsys, dict(
        error_class=error_class, http_status=code, operation_count=147, planned_frames=46,
        local_elapsed_s=pytest.approx(.75), plan_digest=WIRE_SHA256,
        private=dict(request_id=request, scheduler_id=scheduler)))
    dispatches = [e for e in events(case.out) if e["event"] == "dispatch"]
    assert calls == [e["label"] for e in dispatches] == [k for k, _ in pilot._L4A_STREAMS]
    wire = json.dumps(dispatches[-1]["instructions"], separators=(",", ":")).encode()
    assert hashlib.sha256(wire).hexdigest() == WIRE_SHA256
    assert result["automatic_retries"] == 0 and all(e["retries"] == 0 for e in dispatches)
    assert result["status"] == "interrupted" and result["acquisition_status"] == "partial"
    assert result["l4a_status"] == "incomplete" and not result["qualified_for_p1"]
    out = result["L4A"]
    assert out["history_verified"] and out["engineering_data_eligible"]
    assert out["validated_frames"] == 51 and out["received_rows"] == [17] * 3
    assert out["validated_requests"] == 3 and out["operations"] == 339
    assert not out.get("histories") and out["washout_s"] is None
    assert case.adapter.counter == 1 and result["wallet_reconciled"] and out["billing"]["matched"]
    assert [r["kind"] for r in case.adapter.history] == ["charge", "reconciliation"]
    assert "calibration" not in read(case.out, pilot.BUDGET_FILE)
    seal = read(case.out, "pilot_custody_manifest.json")
    assert seal["raw_frames"] == 3 and seal["status"] == "interrupted"
    for name, digest in seal["sha256"].items():
        assert hashlib.sha256((case.out / name).read_bytes()).hexdigest() == digest


def test_session_opening_failure_without_valid_ids(l4a_campaign, monkeypatch, capsys):
    case = l4a_campaign

    def failed_open(*args):
        case.adapter.now += .4
        raise sdk_error(500, "x/" + CANARY, CANARY + "x" * 128)

    monkeypatch.setattr(case.adapter, "session", failed_open)
    assert cli.main(TURN15_CLI) == 1
    result = assert_private(case, capsys, dict(
        error_class="LabError", http_status=500, operation_count=0, planned_frames=0,
        local_elapsed_s=pytest.approx(.4), plan_digest=hashlib.sha256(b"[]").hexdigest(),
        private=dict(request_id=None, scheduler_id=None)))
    assert not result["wallet_reconciled"] and result["reserved_credits"] == 130
    assert not any(e["event"] == "dispatch" for e in events(case.out))


def test_opened_sdk_session_is_released_if_enter_is_interrupted():
    session = MagicMock()
    session.__enter__.side_effect = KeyboardInterrupt(CANARY)

    def fake_call(operation, *args, cleanup=False, **kwargs):
        assert cleanup == (operation is session.__exit__)
        return operation(*args, **kwargs)

    adapter = SimpleNamespace(call=fake_call, rlab=SimpleNamespace(new_session=lambda *a, **k: session))
    with pytest.raises(KeyboardInterrupt), pilot.LiveChamberAdapter.session(adapter, "mock", "standard", 130):
        pytest.fail("Interrupted entry reached dispatch")
    session.__exit__.assert_called_once()


def test_incomplete_release_keeps_first_request_diagnosis(l4a_campaign, monkeypatch, capsys):
    case = l4a_campaign
    released = []

    def fail_submit(self, wire):
        self.owner.now += .2
        raise LabError(None, CANARY)

    def fail_release(self):
        released.append(self.session_id)
        raise sdk_error(503, "discarded", "discarded")

    monkeypatch.setattr(pilot._MockSession, "_submit_instructions", fail_submit)
    monkeypatch.setattr(pilot._MockSession, "stop", fail_release)
    assert cli.main(TURN15_CLI) == 1
    dispatch, = [e for e in events(case.out) if e["event"] == "dispatch"]
    wire = json.dumps(dispatch["instructions"], separators=(",", ":")).encode()
    result = assert_private(case, capsys, dict(
        error_class="LabError", http_status=None, operation_count=len(dispatch["instructions"]),
        planned_frames=17, local_elapsed_s=pytest.approx(.2), plan_digest=hashlib.sha256(wire).hexdigest(),
        private=dict(request_id=None, scheduler_id=None)))
    assert released == [dispatch["session_id"]] and case.adapter.counter == 1
    assert result["automatic_retries"] == 0 and result["reserved_credits"] == 130
    assert not result["wallet_reconciled"] and not result["L4A"]["engineering_data_eligible"]


@pytest.mark.parametrize("code,invalid", [
    (None, None), (1, ""), (True, "X" * 129), (399, "ID\n"), (600, "é"),
    (400.0, "foo/bar"), ("401", 123), (CANARY, "Bearer " + CANARY),
])
def test_transport_fields_are_strict(code, invalid):
    diag = pilot._transport_diagnostic(LabError(code, CANARY, invalid, invalid), .25)
    assert diag["http_status"] is None and diag["private"] == dict(request_id=None, scheduler_id=None)
    assert CANARY not in json.dumps(diag)


def test_transport_response_status_and_id_boundary():
    e = sdk_error(599, "X" * 128, "1")
    del e.code
    diag = pilot._transport_diagnostic(e, .25)
    assert diag["http_status"] == 599
    assert diag["private"] == dict(request_id="X" * 128, scheduler_id="1")
    assert CANARY not in json.dumps(diag)
