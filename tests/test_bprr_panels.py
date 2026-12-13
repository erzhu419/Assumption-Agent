"""Source custody, deterministic draws and 44 real sandboxed statement checks."""

from collections import Counter
from hashlib import sha256
from itertools import chain, pairwise, permutations
import json
import re

import pytest

from ha_hegel_b2.bprr import panels
from ha_hegel_b2.checkpoint import digest
from ha_hegel_b2.validation_transfer import eligible


@pytest.mark.parametrize(("stage", "loader"), [("a", panels.load_proofnet),
                                               ("b_diag", panels.load_putnam)])
def test_sealed_split_rejected_before_any_read(stage, loader, monkeypatch):
    monkeypatch.setattr(panels.cohort, "CACHE_PATH", None)
    monkeypatch.setattr(panels, "_TRAIN", None)
    monkeypatch.setitem(panels.PANELS, stage, None)
    with pytest.raises(PermissionError):
        loader("test")
    with pytest.raises(PermissionError):
        panels.build_manifest(stage, split="test")
    with pytest.raises(PermissionError):
        panels.load_panel(stage, split="test")


@pytest.mark.parametrize(("stage", "size"), [("a", 32), ("b_diag", 12)])
def test_rebuild_typechecks_every_frozen_statement_and_balances_orders(stage, size, monkeypatch):
    checked = []
    typecheck = panels.lean_verifier.typecheck_statement

    def record(header, statement, **kwargs):
        result = typecheck(header, statement, **kwargs)
        assert result.proved, result.raw_output
        checked.append((header, statement))
        return result

    monkeypatch.setattr(panels.lean_verifier, "typecheck_statement", record)
    spec = panels.build_manifest(stage)
    assert spec == json.loads(panels.PANELS[stage].read_text())
    rows = panels.load_panel(stage)
    assert len(rows) == len({r["id"] for r in rows}) == size
    assert Counter(checked) == Counter((r["header"], r["formal_statement"]) for r in rows)
    orders = [row["order"] for row in rows]
    for column in zip(*orders):
        assert Counter(column) == {arm: size // 4 for arm in panels.ARMS}
    consecutive = Counter(pair for order in orders for pair in pairwise(order))
    assert consecutive == {pair: size // 4 for pair in permutations(panels.ARMS, 2)}
    assert sum(order.index("00") < order.index("01") for order in orders) == size // 2


def test_stage_a_exact_slice_disjoint_from_pilot_collisions_and_all_prior_rounds():
    source = panels.load_proofnet()
    by_id = {r["id"]: r for r in source}
    prior = json.loads(panels.PANELS["a"].read_text())["excluded"]
    assert {k: len(v) for k, v in prior.items()} == dict(
        pilot=20, dedup=5, r13=24, r15=24, r20=20, r38=10)
    assert digest(prior["pilot"]) == "f234be4d2e6783906c0101d207600c7c21a8620bcb1924ac4c46e325109502b3"
    ordered = eligible(source, [by_id[name] for name in prior["pilot"]])
    ids = [r["id"] for r in ordered]
    assert ids[:78] == prior["r13"] + prior["r15"] + prior["r20"] + prior["r38"]
    assert set(prior["dedup"]) == set(by_id) - set(ids) - set(prior["pilot"])
    stage_a = panels.load_panel("a")
    assert [row["id"] for row in stage_a] == ids[78:110]
    excluded = set(chain.from_iterable(prior.values()))
    assert len(excluded) == 103
    for key in ("id", "name"):
        assert {r[key] for r in stage_a}.isdisjoint(by_id[i][key] for i in excluded)
    for selected, original in zip(stage_a, ordered[78:110], strict=True):
        assert all(selected[key] == original[key] for key in original)


@pytest.mark.parametrize(("group", "filename", "expected"), [
    ("r20", "paired_panel.json", "3ea39da313795d275298886fbf8782aabd2553de3549181e64804b8c7a28ee73"),
    ("r38", "ab_panel.json", "0181e159a13a80cae0ad0263cacb54c54b3073afbdb2260c9e3e16df08d41537"),
])
def test_exclusions_match_byte_locked_legacy_panels(group, filename, expected):
    path = panels.PANELS["a"]
    raw = (path.parent.parent / filename).read_bytes()
    assert sha256(raw).hexdigest() == expected
    prior = json.loads(path.read_text())["excluded"]
    assert prior[group] == [r["id"] for r in json.loads(raw)["targets"]]


def test_stage_b_train_only_pure_prop_stratified_and_subject_balanced():
    rows = panels.load_putnam()
    assert len(rows) == 186
    assert "putnam_1993_b5" in {r["name"] for r in rows}
    assert "putnam_1974_a3" not in {r["name"] for r in rows}  # contains an answer definition
    for r in rows:
        assert r["split"] == "train"
        assert re.fullmatch(r"putnam_\d{4}_[ab][1-6]", r["name"])
        assert r["formal_statement"].startswith("theorem " + r["name"])
        text = r["header"] + "\n" + r["formal_statement"]
        assert "_solution" not in text and text.count("sorry") == 1
        assert not re.search(r"(?m)^\s*--", text)
    selected = panels.load_panel("b_diag")
    assert Counter((int(r["name"][-1]) + 1) // 2 for r in selected) == {1: 6, 2: 4, 3: 2}
    subjects = Counter(r["subject"] for r in selected)
    assert set(subjects) == {r["subject"] for r in rows}
    assert max(subjects.values()) - min(subjects.values()) == 1
    assert [r["id"] for r in panels._stage_b_diag(rows[::-1])["targets"]] == [r["id"] for r in selected]


def test_stage_b_v2_excludes_mistranscription_and_prior_proofnet_exercises():
    spec = json.loads(panels.PANELS["b_diag"].read_text())
    assert spec["schema"] == 2
    assert spec["previous_sha256"] == (
        "25c053633a6f26c337d9c515dd7f7f30b4f1a130d8e1f382c67948d01b2faaa3")
    assert spec["pure_prop_pool"] == 186 and spec["eligible_pool"] == 185
    assert set(spec["excluded"]) == {"putnam_2017_b3"}
    reason = spec["excluded"]["putnam_2017_b3"]
    assert "Irrational ((f 1) / 2)" in reason and "exercise_2017_b3" in reason
    assert "putnam_2017_b3" in {r["id"] for r in panels.load_putnam()}
    ids = {r["id"] for r in panels.load_panel("b_diag")}
    assert "putnam_1967_b4" in ids and ids.isdisjoint(spec["excluded"])
    prior = json.loads(panels.PANELS["a"].read_text())["excluded"]
    assert {"exercise_" + name.removeprefix("putnam_") for name in ids}.isdisjoint(
        chain.from_iterable(prior.values()))


def test_filter_preserves_docstring_only_and_rejects_solution_and_extra_placeholder():
    text = ("import Mathlib\n  -- hidden answer\n/--\n-- inside problem\n-/\n--answer\n"
            "theorem putnam_1974_a3 : True :=\n\t-- another answer\n  sorry\n")
    raw = dict(split="train", name="asserts", tags=["number_theory"], full_text=text)
    row = panels._putnam_row(raw)
    assert row["id"] == "putnam_1974_a3"
    assert row["nl_statement"] == "-- inside problem"
    assert row["header"] == "import Mathlib"
    assert row["formal_statement"] == "theorem putnam_1974_a3 : True :=\n  sorry"
    assert panels._putnam_row(dict(raw, full_text=text + "-- _solution")) is None
    assert panels._putnam_row(dict(raw, full_text=text + "sorry")) is None
    with pytest.raises(PermissionError):
        panels._putnam_row(dict(raw, split="test"))


def test_load_rejects_changed_manifest_even_with_recomputed_digest(monkeypatch, tmp_path):
    spec = json.loads(panels.PANELS["a"].read_text())
    spec["targets"][0]["formal_statement"] = "theorem replacement : True := sorry"
    del spec["sha256"]
    spec["sha256"] = digest(spec)
    path = tmp_path / "tampered.json"
    path.write_text(json.dumps(spec))
    monkeypatch.setitem(panels.PANELS, "a", path)
    with pytest.raises(ValueError, match="drift"):
        panels.load_panel("a")
