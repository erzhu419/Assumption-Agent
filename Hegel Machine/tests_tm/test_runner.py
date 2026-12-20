"""CLI limits, immutable receipts, compatibility and fail-closed reporting."""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest

from hegel_drive_tm import adversarial, panel_a, runner
from hegel_drive_tm.verifier import Status


def test_full_cannot_be_shortened():
    for args in [["--mode","full","--parents","4"],["--mode","panel_b","--positives","4"],
                 ["--mode","full","--workers-per-arm","0"]]:
        with pytest.raises(SystemExit):
            runner.main(args)


def test_lock_covers_source_parameters_and_input():
    lock = runner._lock(SimpleNamespace(mode="canary",workers_per_arm=1,positives=4),
                        [panel_a.fixture(i, 0) for i in range(4)])
    assert lock["code"]["src/hegel_drive_tm/runner.py"]
    assert len(lock["input"]["allowed_parent_trips"]) == 35
    assert lock["fixed_arm_core_s"] == 900
    assert lock["solvers"]["version"] == 2
    assert lock["solvers"]["seed"] == 20261222
    assert lock["panel_a"]["seed"] == 104729
    assert lock["panel_b"]["bootstrap"] == {"seed":20261221,"draws":10000,"unit":"parent"}
    assert len(lock["allocation"]) == 4
    assert json.loads(runner.encode(lock))["models"]["timing"]["fork"] == 2.
    with pytest.raises(ValueError):
        runner.encode({"unknown":float("nan")})


def test_receipts_use_exclusive_creation(monkeypatch):
    def occupied(self, mode):
        assert mode == "xb"
        raise FileExistsError
    monkeypatch.setattr(Path, "open", occupied)
    with pytest.raises(FileExistsError):
        runner._seal(Path("existing"), b"replacement")


@pytest.mark.parametrize("timeouts,go", [(1, True), (25, True), (26, False)])
def test_panel_a_timeout_counts_as_a_miss(monkeypatch, timeouts, go):
    def stratum(kind, n, deadline):
        missed = timeouts if kind == 0 else 0
        return dict(verified=n-missed, attempted=n, invalid_emits=0, false_proved_empty=0,
                    integrity_violations=[], timing=dict(mean_ms=5.),
                    statuses={Status.VERIFIED:n-missed, Status.BUDGET_EXHAUSTED:missed})

    monkeypatch.setattr(panel_a, "_stratum", stratum)
    result = panel_a.run(500, dict(passed=True, integrity_violations=[]))
    assert result["complete"] and result["timeouts"] == timeouts
    assert result["go"] is go


@pytest.fixture
def locked_run(monkeypatch):
    """Small ledgers meeting all bars so only mode, integrity and clocks vary."""
    ad = dict(passed=True, counts={}, integrity_violations=[])
    a = dict(go=True, complete=True, invalid_emits=0, false_proved_empty=0,
             timeouts=0, strata={}, wall_s=1.)
    arms = {name:dict(n=100, W=20, B=count, C=10, blocks=500, errors=0, probe_count=200,
                      feasible_probes=200, actual_cpu_s=10., audit_cpu_s=1., nominal_count=500,
                      simulator_calls=5000, attempts=500, unsupported_prefix=0, by_mechanism={},
                      B_per_cpu_s=count/10, B_parents=8, B_mechanisms=2, C_parents=5)
            for name, count in zip(runner.panel_b.ARMS, (10, 15, 19, 20))}
    b = dict(complete=True, full=True, arms=arms, timeout_s=900., wall_s=5., summary_wall_s=1.,
             lopo={str(i):1 for i in range(25)}, blocks=500)
    monkeypatch.setattr(runner, "build_blocks", lambda *args: [object()] * 500)
    monkeypatch.setattr(runner, "_lock", lambda *args: {"code":{}})
    monkeypatch.setattr(runner, "_code", lambda: {})
    monkeypatch.setattr(runner.solvers, "search", lambda *args: dict(calls={}, cpu_s=0., attempts=[]))
    monkeypatch.setattr(adversarial, "run", lambda: ad)
    monkeypatch.setattr(panel_a, "run", lambda *args: a)
    monkeypatch.setattr(runner.panel_b, "run", lambda *args: b)
    with TemporaryDirectory(dir=runner.TESTS) as directory:
        root = Path(directory)
        monkeypatch.setattr(runner, "RECEIPTS", root)
        yield ad
        for receipt in root.iterdir():
            receipt.chmod(0o755)


@pytest.mark.parametrize("args,expected", [
    (["full"], "GO"),
    (["canary","--parents","25","--positives","500"], "HOLD"),
    (["panel_a","--positives","500"], "HOLD"),
    (["panel_b","--parents","25"], "HOLD"),
])
def test_only_full_can_clear_combined_gate(locked_run, args, expected):
    result = runner.main(["--mode", *args])
    assert result["decision"]["decision"] == expected
    if expected == "HOLD":
        assert result["decision"]["graph"] == "HOLD"


@pytest.mark.parametrize("violations,expected", [([], "HOLD"), (["invalid emit"], "STOP")])
def test_adversarial_timeout_precedence(locked_run, violations, expected):
    locked_run.update(passed=False, integrity_violations=violations,
                      cases=[dict(status=Status.BUDGET_EXHAUSTED, passed=False)])
    report = runner.main(["--mode", "full"])
    assert report["decision"]["decision"] == expected
    assert "panel_a" not in report and "panel_b" not in report
    if not violations:
        assert "adversarial suite incomplete" in report["decision"]["reasons"]


@pytest.mark.parametrize("delayed,elapsed,delay", [
    ("report.json", 0., 1801.), ("receipt.md", 0., 301.), ("SHA256SUMS", 1799., 2.),
])
def test_sealing_delay_rebuilds_entire_receipt(monkeypatch, locked_run, delayed, elapsed, delay):
    now = 0.
    seal = runner._seal
    run_panel_b = runner.panel_b.run

    def finish_panel_b(*args):
        nonlocal now
        now = elapsed
        return run_panel_b(*args)

    def slow_seal(path, data):
        nonlocal now
        digest = seal(path, data)
        if path.name == delayed:
            now += delay
        return digest

    monkeypatch.setattr(runner, "monotonic", lambda: now)
    monkeypatch.setattr(runner.panel_b, "run", finish_panel_b)
    monkeypatch.setattr(runner, "_seal", slow_seal)
    report = runner.main(["--mode", "full"])
    assert report["decision"]["decision"] == report["decision"]["graph"] == "HOLD"
    assert "report deadline missed" in report["decision"]["reasons"]
    receipt, = runner.RECEIPTS.iterdir()
    assert json.loads((receipt/"report.json").read_text()) == report
    assert "## HOLD" in (receipt/"receipt.md").read_text()
    sums = (receipt/"SHA256SUMS").read_text().splitlines()
    assert len(sums) == 3
    for line in sums:
        checksum, name = line.split()
        assert checksum == hashlib.sha256((receipt/name).read_bytes()).hexdigest()


def test_python39_contract():
    for directory in (runner.PACKAGE,runner.TESTS):
        for path in directory.glob("*.py"):
            code = path.read_text(encoding="utf-8")
            tree = ast.parse(code,filename=str(path),feature_version=(3,9))
            assert any(isinstance(n,ast.ImportFrom) and n.module=="__future__"
                       and n.names[0].name=="annotations" for n in tree.body)
            for node in ast.walk(tree):
                if isinstance(node,ast.Call):
                    if getattr(node.func,"id",None) in ("isinstance","issubclass"):
                        assert not any(isinstance(x,ast.BitOr) for x in ast.walk(node.args[1]))
                    assert getattr(node.func,"attr",None) != "trapezoid"
                    assert all(not (kw.arg=="copy" and isinstance(kw.value,ast.Constant)
                                    and kw.value.value is None) for kw in node.keywords)

