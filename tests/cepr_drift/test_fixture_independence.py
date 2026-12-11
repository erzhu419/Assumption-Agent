from copy import deepcopy
from dataclasses import replace
from collections import Counter, defaultdict
from itertools import combinations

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
    return grid["height"] * grid["width"] - len(grid["walls"]), grid["height"], grid["width"]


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


def test_op_plan_seeds_change_durations_orders_and_grid_geometry():
    a, b = build_op_plan_suite(42), build_op_plan_suite(43)
    for track in a:
        ea = {e.event_type: e for e in a[track]}
        eb = {e.event_type: e for e in b[track]}
        for event, left in ea.items():
            right = eb[event]
            assert _fingerprints(left.private_cases) != _fingerprints(right.private_cases)
            if left.public_view.public_train_cases:
                assert _fingerprints(left.public_view.public_train_cases) != _fingerprints(right.public_view.public_train_cases)
    shops = [suite["2A_jobshop_drift"][0].public_view.public_train_cases[0]["instance"] for suite in (a, b)]
    for field in ("duration", "machine"):
        left, right = [[op[field] for job in instance["jobs"] for op in job["ops"]] for instance in shops]
        assert left != right
    stress = [next(e.private_cases[0] for e in suite["2B_interactive_plan_drift"] if e.is_ood) for suite in (a, b)]
    assert stress[0]["hidden_hazards"] != stress[1]["hidden_hazards"]
    assert stress[0]["grid_spec"]["walls"] != stress[1]["grid_spec"]["walls"]


def _prefix_features(track, prefix, seed):
    row = prefix.public_train_cases[0]
    # Give the classifier even the seed parity formerly recoverable via price.
    if track.startswith("1A"):
        return seed % 2, row["input"]["records"][0]["amt"]
    if track.startswith("1B"):
        return seed % 2, row["input"]["items"][0]["price"]
    if track.startswith("1C"):
        return seed % 2, row["input"]["rows"][1]["score"]
    if track.startswith("2A"):
        return seed % 2, row["instance"]["num_machines"], row["instance"]["num_jobs"]
    panels = row["grid_spec"]["special_tiles"].values()
    return (seed % 2, seed % 3, any(tile.startswith("?") for tile in panels),
            *(trial["surface"] for trial in row["floor_trials"][:2]))


def _prefix_classifier_scores(rows):
    # The empirical majority is a ceiling for ANY lookup on the joint signature.
    cells = defaultdict(Counter)
    for seed, slot, features, ancillary, label in rows:
        cells[slot, features][label] += 1
    ceiling = sum(max(counts.values()) for counts in cells.values())
    # Also hold out both missions of one seed. Evaluate every feature subset,
    # including position alone. When a joint cell is unseen, use all training
    # examples agreeing on the largest number of factors. Ties get chance credit.
    held_out_rows = [(seed, slot, features + ancillary, label) for seed, slot, features, ancillary, label in rows]
    scores = [len(rows) / 2]  # A constant subtype prediction always gets one of each seed's two slots right.
    indices = range(len(held_out_rows[0][2]))
    for count in range(len(indices) + 1):
        for selected in combinations(indices, count):
            correct = 0.
            for seed, slot, features, label in held_out_rows:
                votes = defaultdict(Counter)
                for other_seed, other_slot, other_features, other_label in held_out_rows:
                    if seed != other_seed and slot == other_slot:
                        distance = sum(features[i] != other_features[i] for i in selected)
                        votes[distance][other_label] += 1
                nearest = votes[min(votes)]
                correct += .5 if nearest[True] == nearest[False] else float(nearest[label] > nearest[not label])
            scores.append(correct)
    return ceiling, max(scores)


def test_field_position_and_public_prefix_cannot_predict_subtype():
    observations = defaultdict(Counter)
    decisions = defaultdict(list)
    for seed in range(20):
        for track, stream in (build_rule_repo_suite(seed) | build_op_plan_suite(seed)).items():
            field = [b for b in stream if not b.public_view.public_train_cases]
            assert len(field) == 2 and {b.is_ood for b in field} == {False, True}
            anchor = stream[0].public_view
            prefix = _prefix_features(track, anchor, seed)
            for batch in field:
                view = batch.public_view
                ancillary = ()
                if track.startswith("1"):
                    ancillary = (any("delivery_tag" in ctx.keys for ctx in view.observable_contexts),)
                elif track.startswith("2A"):
                    instance = anchor.public_train_cases[0]["instance"]
                    inlet_time = instance["jobs"][0]["ops"][0]["duration"] if instance["num_machines"] == 5 else None
                    ancillary = (inlet_time,)
                decisions[track].append((seed, view.step_idx, prefix, ancillary, batch.is_ood))
                assert len(view.observable_contexts) == 2
                # Joint metadata signature, including optionality, descriptor-key
                # missingness, episode position, and presence of every public interface.
                metadata = (track, view.step_idx, len(view.observable_contexts), len(set(view.observable_contexts)),
                            tuple(ctx.keys for ctx in view.observable_contexts), len(view.public_val_slices),
                            len(view.feasible_twin_cases), len(view.twin_contexts), bool(view.seed_components),
                            bool(view.val_slice_verifier), bool(view.twin_verifier), bool(view.probe_interface),
                            bool(view.safe_fallback), view.component_interfaces)
                observations[metadata][batch.is_ood] += 1
    # Best possible in-sample lookup assigns the modal subtype of each exact cell.
    correct = sum(max(counts.values()) for counts in observations.values())
    total = sum(counts.total() for counts in observations.values())
    assert total == 200 and correct == total // 2
    scores = {track: _prefix_classifier_scores(rows) for track, rows in decisions.items()}
    assert len(scores) == 5 and all(len(rows) == 40 for rows in decisions.values())
    assert all(max(pair) / 40 <= .60 for pair in scores.values()), scores
    assert sum(max(pair) for pair in scores.values()) / total <= .58, scores


def test_private_operational_fixtures_are_seed_diverse_on_every_track():
    from collections import defaultdict

    digests = defaultdict(set)
    for seed in range(10):
        for track, stream in (build_rule_repo_suite(seed) | build_op_plan_suite(seed)).items():
            # Strip labels/notes and sort by event so shuffling missions cannot inflate diversity.
            cases = sorted((b.event_type, sorted(_fingerprints(b.private_cases))) for b in stream)
            digests[track].add(canonical_sha256(cases))
    assert len(digests) == 5
    assert all(len(unique) >= 8 for unique in digests.values()), {k: len(v) for k, v in digests.items()}
