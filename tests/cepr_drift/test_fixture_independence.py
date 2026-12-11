from copy import deepcopy
from dataclasses import replace

import pytest

from cepr_drift.suites.op_plan import build_op_plan_suite
from cepr_drift.suites.rule_repo import build_rule_repo_suite
from cepr_drift.types import canonical_sha256, operational_payload


def _fingerprints(cases):
    # Strip grading fields, case IDs, notes and row order before comparing.
    return {canonical_sha256(operational_payload(c)) for c in cases}


@pytest.mark.parametrize("seed", [42, 43])
def test_no_held_out_operational_input_occurs_in_any_public_split(seed):
    tracks = build_rule_repo_suite(seed) | build_op_plan_suite(seed)
    assert len(tracks) == 5
    for track, stream in tracks.items():
        published = set()
        hidden = set()
        for episode in stream:
            view = episode.public_view
            public = (*view.public_train_cases, *view.public_val_slices, *view.feasible_twin_cases)
            assert episode.private_cases
            published.update(_fingerprints(public))
            hidden.update(_fingerprints(episode.private_cases))
        assert published.isdisjoint(hidden), track


def _operational_invariant(track, case):
    """Quantities preserved by row/job relabeling and grid rotations/reflections."""
    if track.startswith("1A"):
        return tuple(sorted((r["amt"], r["ts"]) for r in case["input"]["records"]))
    if track.startswith("1B"):
        return tuple(sorted(i["price"] * i["qty"] for i in case["input"]["items"]))
    if track.startswith("1C"):
        return tuple(sorted((r["score"], r["tier_bonus"]) for r in case["input"]["rows"]))
    if track.startswith("2A"):
        return tuple(sorted(op["duration"] for job in case["instance"]["jobs"] for op in job["ops"]))
    grid = case["grid_spec"]
    return grid["height"] * grid["width"] - len(grid["walls"]), case["shortest_steps"]


@pytest.mark.parametrize("seed", [42, 43])
def test_confirmations_require_distinct_operational_evidence_after_normalization(seed):
    for track, stream in (build_rule_repo_suite(seed) | build_op_plan_suite(seed)).items():
        clean = next(batch.public_view for batch in stream if batch.event_type == "E6_clean_confirm_1")
        revisit = next(batch.public_view for batch in stream if batch.event_type == "E2_colliding_revisit")
        assert clean.input_digest() != revisit.input_digest()
        assert _fingerprints(clean.public_train_cases).isdisjoint(_fingerprints(revisit.public_train_cases)), track

        left = sorted(_operational_invariant(track, c) for c in clean.public_train_cases)
        right = sorted(_operational_invariant(track, c) for c in revisit.public_train_cases)
        assert left != right, f"{track} has indistinguishable clean checkpoint geometry or quantities"
        mutated = deepcopy(list(clean.public_train_cases)[::-1])
        for case in mutated:
            payload = next(case[key] for key in ("input", "instance", "grid_spec") if key in case)
            payload["distractor_note"] = "A new string is not a new observation"
            for key in ("rows", "items", "records", "events", "walls"):
                if key in payload:
                    payload[key].reverse()
            case["expected"] = "labels cannot establish input independence"
        assert clean.input_digest() == replace(clean, public_train_cases=tuple(mutated)).input_digest()


def test_op_plan_seeds_change_durations_orders_grid_geometry_and_event_positions():
    a, b = build_op_plan_suite(42), build_op_plan_suite(43)
    for track in a:
        ea = {e.event_type: e for e in a[track]}
        eb = {e.event_type: e for e in b[track]}
        for event, left in ea.items():
            right = eb[event]
            assert _fingerprints(left.private_cases) != _fingerprints(right.private_cases)
            if left.public_view.public_train_cases:
                assert _fingerprints(left.public_view.public_train_cases) != _fingerprints(right.public_view.public_train_cases)
        assert ea["E5_ood_support_stress"].public_view.step_idx != eb["E5_ood_support_stress"].public_view.step_idx
    shops = [suite["2A_jobshop_drift"][0].public_view.public_train_cases[0]["instance"] for suite in (a, b)]
    for field in ("duration", "machine"):
        left, right = [[op[field] for job in instance["jobs"] for op in job["ops"]] for instance in shops]
        assert left != right
    stress = [next(e.private_cases[0] for e in suite["2B_interactive_plan_drift"] if e.is_ood) for suite in (a, b)]
    assert stress[0]["hidden_hazards"] != stress[1]["hidden_hazards"]
    assert stress[0]["grid_spec"]["walls"] != stress[1]["grid_spec"]["walls"]
