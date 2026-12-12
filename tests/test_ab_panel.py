"""Replay the manifest when local receipts exist. No proof or model calls."""
from collections import Counter
from copy import deepcopy
import json

import pytest

from ha_hegel_b2 import ab_panel as ab, paired
from ha_hegel_b2.checkpoint import digest


def test_locked_orders():
    ids = [str(i) for i in range(10)]
    orders = ab.orders(ids)
    assert orders == ab.orders(ids[::-1])
    for i in range(4):
        entries = [o[i] for o in orders.values()]
        assert sorted(Counter(entries).values()) == [2, 2, 3, 3]
        for axis in ("M1", "R1"):
            assert sum(axis in s for s in entries) == 5
    with pytest.raises(ValueError):
        ab.orders(ids[:-1] + [ids[0]])


def test_caps():
    assert ab.suffix([], True) == ""
    assert ab.suffix(["→"*160, "ok"], True) == ab.HEADER+"\nok"
    with pytest.raises(ValueError):
        ab.suffix(["a\nb"], False)


def test_frozen_delivery():
    s = json.loads(ab.PANEL.read_text())
    assert digest(s) == ab.PANEL_SHA
    assert s["prior"] == paired.PANEL_SHA
    assert len(s["targets"]) * len(ab.ARMS) * ab.TURNS == s["calls"] == 160
    assert sum(t["named"] is not None for t in s["targets"]) == 8
    for t in s["targets"]:
        f = t["first"]
        assert f["M0R0"] == f["M0R1"] != f["M1R0"] == f["M1R1"]
        for first in [False, True]:
            extra = ab.suffix(t["lines"], first)
            assert 0 < len(extra.encode()) <= (480 if first else 270)
            assert "NEVER" not in extra
            assert set(extra.removeprefix(ab.HEADER+"\n").splitlines()) <= set(t["lines"])
            if t["named"]:
                assert t["named"]["name"] in extra


def test_same_local_evidence():
    row = dict(id="T", domain_tags=[], nl_statement="", formal_statement="", header="")
    t = dict(id="T", sha256=digest(row), lines=["Verified tactic sequence: have → intro"])
    prefix = "have h : True := by trivial\n"*50
    errors = [dict(category="type_mismatch", message=str(i)+"X"*80) for i in range(5)]
    a = dict(proof_body="fail", verification=dict(
        proved=False, timed_out=False, errors=errors, raw_output="diagnostics",
        verified_have_count=50, verified_prefix=prefix))
    for tries in range(1,4):
        attempts = [a]*tries
        prompts = {k: ab.prompt(row, t, k, attempts) for k in ab.ARMS}
        assert prompts["M0R0"] == prompts["M0R1"]
        assert prompts["M1R0"] == prompts["M1R1"] == prompts["M0R0"]+ab.suffix(t["lines"], False)
        assert prefix in prompts["M0R0"] and "diagnostics" in prompts["M0R0"]
    with pytest.raises(ValueError):
        ab.prompt(dict(row, header="changed"), t, "M0R0", [])
    done = deepcopy(a)
    done["verification"]["proved"] = True
    with pytest.raises(ValueError):
        ab.prompt(row, t, "M0R0", [done])


@pytest.mark.skipif(not (paired.ROOT/"workflow/03_diagnosis/batch_017_named_transfer/library.json").exists(),
                    reason="Requires local archive")
def test_rebuild():
    rows, frozen = ab.load()
    assert frozen == ab.build_manifest()
    assert len(rows) == 10
