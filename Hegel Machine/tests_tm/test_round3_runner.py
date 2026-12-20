"""Receipt phase barriers, read-only files and partial-panel safeguards."""
from __future__ import annotations

from hashlib import sha256
import json

import pytest

from hegel_drive_tm import panel_a
from hegel_drive_tm.round3 import runner


def test_read_only_seal_and_no_overwrite(tmp_path):
    path = tmp_path/"record.json.gz"
    h = runner._record(path, {"content": [1, 2]})
    assert runner._read(path, h)["content"] == [1, 2]
    with pytest.raises(FileExistsError):
        runner._record(path, {})
    with pytest.raises(ValueError):
        runner._read(path, "bad digest")
    path.chmod(0o644)
    with pytest.raises(ValueError):
        runner._read(path, h)
    with pytest.raises(FileExistsError):
        runner.run("canary", 1, tmp_path)


def test_small_cohort_barrier_and_manifests(monkeypatch, tmp_path):
    b = panel_a.fixture(2, 6)
    monkeypatch.setattr(runner.reaudit_gate0, "frozen_blocks", lambda: [b])
    monkeypatch.setattr(runner.stats, "gate_b0", lambda overlap: {"decision": "FUTILITY_STOP"})
    monkeypatch.setattr(runner, "_score_batches", lambda *a: pytest.fail("paid for labels"))
    directory = tmp_path/"out"
    report = runner.run("gate_b_idm", 1, directory)
    assert report["decision"] == "FUTILITY_STOP"
    assert not (directory/"labels").exists()
    assert json.loads((directory/"lock.json").read_bytes())["history_slots"] == [b.token]
    for line in (directory/"SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ")
        path = directory/name
        assert sha256(path.read_bytes()).hexdigest() == digest
        assert path.stat().st_mode & 0o777 == 0o444


def test_generation_cannot_read_scores_and_replay_rejects_mutation(tmp_path):
    b = panel_a.fixture(2, 6)
    orders = runner.discovery.schedule([b])[b.token][:1]
    assert runner._canary_blind(b, orders[0]) == 0
    path = tmp_path/"proposals.json.gz"
    generation = runner._generate((b, orders, None, "gate_a_idm", path))
    assert generation["proposals"] == 14 and not generation["invalid"]
    data = runner._read(path, generation["digest"])
    assert all("W_ego" not in r for r in data["proposals"])
    path.chmod(0o644)
    with pytest.raises(ValueError, match="unsealed"):
        runner._score((b, path, generation["digest"], tmp_path/"scores.json.gz", False))
