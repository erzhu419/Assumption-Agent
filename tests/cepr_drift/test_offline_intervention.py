"""An intervention may hold a saved answer fixed, never invent one or edit a receipt."""
from dataclasses import asdict
import json
from types import SimpleNamespace

import pytest

from cepr_drift.proposers import ProposalResponse
from cepr_drift.types import TokenUsage, canonical_sha256
from scripts.cepr_drift.replay_saved_blocks import SavedResponses, read_track


def test_strict_request_identity_and_non_mutating_intervention():
    response = ProposalResponse({"unit": "a"}, TokenUsage(output=2), "{}", "live_llm")
    item = {"request_sha256": canonical_sha256([("unit",), "old"]), "response": asdict(response)}
    before = canonical_sha256(item)
    request = SimpleNamespace(target_components=("unit",), budgeted_context="new")
    with pytest.raises(ValueError, match="mismatch"):
        SavedResponses([item]).propose(request)
    replay = SavedResponses([item], fixed=True)
    assert replay.propose(request) == response
    assert replay.changed == [0] and before == canonical_sha256(item)
    with pytest.raises(ValueError, match="unrecorded"):
        replay.propose(request)


def test_read_only_replay_rejects_a_corrupted_line_without_repair(tmp_path):
    path = tmp_path / "track.jsonl"
    data = json.dumps({"row": {}, "sha256": "bad"})
    path.write_text(data)
    with pytest.raises(ValueError, match="checksum"):
        read_track(path)
    assert path.read_text() == data
