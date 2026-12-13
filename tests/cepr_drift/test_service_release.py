from dataclasses import asdict, replace
from fractions import Fraction
from io import StringIO
from itertools import product
import json
from pathlib import Path

import pytest

from cepr_drift.service_design import Method
from cepr_drift.service_release import score
from cepr_drift.service_research import CELLS, Return, schedule
from cepr_drift.suites.service_preview import Dispatch, SLOTS
from scripts.cepr_drift.service_lab import PAIR
from scripts.cepr_drift import service_release as replay


PROJECTIONS = tuple(Method("staged", (tuple(c[k] for c in CELLS),)) for k in (0, 1))
CONSTANTS = tuple(Method("staged", ((n,) * len(CELLS),)) for n in (0, 1))


def test_joint_mass_is_over_cells_and_laws_even_when_forecasts_coincide():
    # L in 2..4, R in 0..2. Of 18 worlds, six match and twelve pass slot 2.
    row = Return(((1, 1), (6, 0)), schedule(2), 2, True)
    risk = score(PROJECTIONS, row)
    assert risk.pre == Fraction(2, 3) and risk.post == Fraction(1, 2)
    assert not risk.release_pre and not risk.release_post
    failed = score(PROJECTIONS, replace(row, passed=False))
    assert failed.pre == risk.pre and failed.post is None
    assert not failed.release_pre and not failed.release_post


def test_post_check_can_only_release_the_frozen_assignment():
    row = Return((), schedule(0), 1, True)
    risk = score(CONSTANTS, row)
    assert risk.pre == Fraction(1, 2) and not risk.release_pre
    assert risk.post == 0 and risk.release_post
    uncertain = score(CONSTANTS, replace(row, slot=2))
    assert uncertain.pre == uncertain.post == risk.pre
    assert not uncertain.release_post
    wrong = score(CONSTANTS, replace(row, assignment=schedule(3)))
    assert wrong.pre == wrong.post == 1 and not wrong.release_post
    certain = Return(((0, 0), (4, 0)), schedule(0), 3, True)
    assert score(PROJECTIONS, certain).release_pre
    with pytest.raises(ValueError, match="outside both"):
        score(PROJECTIONS, replace(certain, passed=False))


def test_no_labels_needed_and_bad_commitments_rejected():
    row = Return((), schedule(0), 1, True)
    record = dict(public=asdict(row), digest=Dispatch(PAIR[::-1], row.assignment).digest, reads=1)
    expected = score(CONSTANTS, row)
    assert replay.score_record(CONSTANTS, record) == expected
    assert replay.score_record(CONSTANTS, dict(record, targets=None, scenario=None,
                                              released=True, notes=None)) == expected
    for bad in (dict(digest=Dispatch(PAIR, schedule(1)).digest), dict(reads=2),
                dict(public=dict(record["public"], passed=1)),
                dict(public=dict(record["public"], slot=0)),
                dict(public=dict(record["public"], tape=[(i, 0) for i in range(6)]), reads=7),
                dict(public=dict(record["public"], tape=[(0, 0), (1, 1)]), reads=3)):
        with pytest.raises(ValueError):
            replay.score_record(CONSTANTS, record | bad)
    with pytest.raises(ValueError, match="distinct"):
        score(CONSTANTS[:1] * 2, row)


def _records(branch, regime):
    # A small, hand-constructed panel of constant laws. No desk calls.
    duration = int(regime == "shift")
    choices = schedule(int(branch == "revised"))
    mixed = branch == "uncertain"
    tape = ((1, 0), (0, 0), (5, 0), (4, 1)) if mixed else ()
    targets = [v == w for v, w in zip(choices, schedule(duration), strict=True)]
    for prior, reverse, slot in product(((0, 1), (1, 0)), (False, True), SLOTS):
        draft = Dispatch(PAIR[::-1] if reverse else PAIR, choices)
        row = Return(tape, choices, slot, targets[slot-1])
        yield dict(public=asdict(row), digest=draft.digest, targets=targets,
                   reads=1+len(tape), price=56*(1+len(tape)), released=row.passed and not mixed,
                   notes=dict(feasible=[0, 1] if mixed else [choices[0]], identified=not mixed),
                   scenario=dict(durations=(0, 1), regular=duration, check_slot=slot,
                                 prior=prior, reverse=reverse, sham=None))


def test_curves_include_zero_abstentions_and_all_passes(monkeypatch):
    def open_panel(path, mode):
        branch, regime = path.name.split(".")[0].split("_")
        return StringIO("".join(json.dumps(x) + "\n" for x in _records(branch, regime)))

    monkeypatch.setattr(replay.gzip, "open", open_panel)
    monkeypatch.setattr(replay, "TEST", ((0, 1),))
    report = replay.aggregate(CONSTANTS, Path("."))
    assert report["new_reads"] == 0 and report["selected_threshold"] is None
    for branch, regimes in report["policies"].items():
        all_rows = regimes["pooled"]
        assert all_rows["n"] == 32 and all_rows["passed"] == 28
        assert all_rows["pre_zero"]["conditional_error"] is None
        assert all_rows["pre_zero"]["withheld"] == 32
        assert all_rows["post_zero"]["released"] == 4
        assert all_rows["post_zero"]["conditional_error"] == 0
        assert all_rows["pass_only"]["errors"] == 12
        assert all_rows["pass_only"]["conditional_error"] == 12/28
        assert all_rows["original"]["released"] == (0 if branch == "uncertain" else 28)
        for group in regimes.values():
            for side in ("pre", "post"):
                curve = group[side + "_curve"]
                assert [r["threshold"] for r in curve] == ["0", "1/2"]
                assert curve[0]["released"] == group[side + "_zero"]["released"]
                assert curve[-1]["released"] == group["pass_only"]["released"]
                assert curve[-1]["errors"] == group["pass_only"]["errors"]


@pytest.mark.parametrize("bad", ["signature", "slot", "passed", "targets", "bank", "released"])
def test_archive_audit_rejects_crossed_or_inconsistent_evidence(monkeypatch, bad):
    monkeypatch.setattr(replay, "TEST", ((0, 1),))
    base, shift = (list(_records("retained", k)) for k in ("base", "shift"))
    if bad == "signature":
        shift[0]["public"]["tape"] = ((0, 0),)
    elif bad == "slot":
        shift[0]["public"]["slot"] = 2
    elif bad == "passed":
        shift[0]["public"]["passed"] = True
    elif bad == "targets":
        shift[0]["targets"] = [True] * 4
    elif bad == "bank":
        base[0]["digest"] = shift[0]["digest"] = Dispatch(PAIR[::-1], schedule(0)).digest
    else:
        shift[0]["released"] = True
    with pytest.raises(ValueError):
        replay._audit(CONSTANTS[0], CONSTANTS, base, shift)
