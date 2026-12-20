"""Locked phase boundaries, sealed output and version portability."""
from __future__ import annotations

import ast
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import pytest

from hegel_drive_tm import panel_a
from hegel_drive_tm.phase1 import reaudit_gate0, runner


def test_canary_uses_four_parents_all_mechanisms_and_no_label_filter():
    blocks = [replace(panel_a.fixture(kind, i), token=f"{p}/{kind}/{i}", parent=str(p))
              for p in range(25) for kind in range(4) for i in range(5)]
    small, queries = runner._allocation(blocks, "canary")
    assert small == queries and len(small) == 16
    assert len({b.parent for b in small}) == 4
    assert all(b.token.endswith("/0") for b in small)
    assert runner._allocation(blocks, "phase1d") == runner._allocation(blocks, "phase1c")
    assert len(runner._allocation(blocks, "phase1c")[1]) == 400


def test_reaudit_does_not_trust_a_replaced_receipt(tmp_path):
    (tmp_path/"lock.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="digest mismatch"):
        reaudit_gate0.frozen_blocks(tmp_path)


def test_malformed_cli_and_incomplete_inventory_fail():
    with pytest.raises(SystemExit):
        runner.main(["--mode", "phase1d", "--workers", "0"])
    with pytest.raises(SystemExit):
        runner.main(["--mode", "phase1c", "--parents", "1"])
    with pytest.raises(ValueError):
        reaudit_gate0._recheck([], 478)


def test_canary_cli_seals_ordered_records(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "RECEIPTS", tmp_path)
    monkeypatch.setattr(reaudit_gate0, "frozen_blocks", lambda path: [panel_a.fixture(1, 0)])
    report = runner.main(["--mode", "canary", "--workers", "1"])
    directory, = tmp_path.iterdir()
    try:
        assert not directory.stat().st_mode & 0o222
        digests = (directory/"SHA256SUMS").read_text().splitlines()
        assert len(digests) == 3
        for line in digests:
            digest, filename = line.split()
            path = directory/filename
            assert sha256(path.read_bytes()).hexdigest() == digest
            assert not path.stat().st_mode & 0o222
        lock = json.loads((directory/"lock.json").read_bytes())
        assert lock["source"]["src/hegel_drive_tm/phase1/runner.py"]
        assert lock["study"]["bootstrap"]["draws"] == 10000
        query = lock["terminal_requests"][0]["query"]
        stored = json.loads((directory/"report.json").read_bytes())
        d = stored["phase1d"]
        assert d["summary"]["gate"]["decision"] == "HOLD"
        assert d["records"][0]["target"] == query and d["records"][0]["E3"] is not None
        c = stored["phase1c"]
        assert len(c["address_records"]) == 3
        assert all(r["attempts"][0]["query"] == query for r in c["address_records"])
        assert len(c["discovery_records"]) == 21
        assert report["projection_24_core"]["phase1c_s"] > 0
    finally:
        directory.chmod(0o755)


def test_nested_phase1_source_is_python39():
    for path in Path(runner.__file__).parent.glob("*.py"):
        tree = ast.parse(path.read_text(), filename=str(path), feature_version=(3, 9))
        assert any(isinstance(node, ast.ImportFrom) and node.module == "__future__"
                   and node.names[0].name == "annotations" for node in tree.body)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                assert getattr(node.func, "attr", "") != "trapezoid"
                assert all(not (k.arg == "copy" and isinstance(k.value, ast.Constant)
                                and k.value.value is None) for k in node.keywords)

