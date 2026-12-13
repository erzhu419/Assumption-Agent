"""R127 frozen withdrawal factorization and structural witnesses."""

import json
from itertools import product
from pathlib import Path

import pytest

from cepr_drift import service_withdrawal_factorization as study
from cepr_drift.service_withdrawal_factorization import (
    Record,
    View,
    compatible,
    minimal_empty,
    prefix_test,
    route_test,
)
from scripts.cepr_drift import run_withdrawal_factorization as runner


def observation(answer, *, fold="f", mask="intact", model="intact", item="i",
                local=(-1, 1), external=(1, 1), route="local"):
    identity = f"{fold}/{model}"
    return Record(fold, mask, item, model, View((-1, -1), local, external), route, answer,
                  identity, identity)


def test_old_rules_use_the_executed_route():
    assert compatible(observation(-1)) == {"parent", "vote"}
    assert compatible(observation(-1, route="external")) == {"parent"}
    assert compatible(observation(1)) == {"strict"}
    assert compatible(observation(1, route="external")) == {"strict", "vote"}


@pytest.mark.parametrize(("groups", "size"), [
    ([{"parent", "vote"}, {"parent", "strict"}], 0),
    ([{"parent"}, set()], 1),
    ([{"parent", "strict"}, {"parent", "vote"}, {"strict", "vote"}], 3),
    # A later pair beats the first empty triple, even with duplicate sets.
    ([{"parent", "strict"}, {"parent", "vote"}, {"strict", "vote"},
      {"parent", "strict"}, {"vote"}], 2),
])
def test_shortest_rule_witness(groups, size):
    sets = list(map(frozenset, groups))
    indices = minimal_empty(sets)
    assert len(indices) == size
    if size:
        assert not frozenset.intersection(*(sets[i] for i in indices))


def test_prefix_ambiguity_can_be_resolved_by_one_preselected_rule():
    negative = observation(-1, local=(-1, -1))
    positive = observation(1, mask="c")
    result = prefix_test([negative, positive, positive])
    assert result["minority"] == 1
    assert len(result["A"]) == 2
    assert {r.answer for r in result["A"]} == {-1, 1}
    assert result["B"] == []  # strict works on both replies


def test_distinct_replies_require_different_old_rules():
    strict = observation(1)
    parent = observation(-1, local=(1, 1), item="j")
    neutral = observation(-1, local=(-1, -1), item="k")
    result = prefix_test([strict, neutral, parent])
    assert len(result["B"]) == 2
    assert strict in result["B"] and parent in result["B"]
    assert route_test([strict, neutral, parent], "local")["conflicts"] == 0


def test_fixed_route_counts_every_opposite_pair_by_effective_model_and_view():
    negative = [observation(-1, item=i, route="external") for i in ("i", "j")]
    positive = [
        observation(1, mask="unavailable", route="external"),
        observation(1, mask="c", model="c", route="external"),
        observation(1, fold="g", route="external"),
        observation(1, external=(-1, 1), route="external"),
        observation(1, mask="c", model="c", external=(-1, 1), route="external"),
    ]
    result = route_test(negative + positive, "local")
    assert (result["conflicts"], result["minority"]) == (1, 2)
    assert result["pairs"] == {
        "same_full_view_same_model": 2,  # deliberately inconsistent control
        "same_full_view_training_drift": 4,
        "different_unobserved_route_same_model": 2,
        "different_unobserved_route_training_drift": 2,
    }
    assert set(result["witnesses"]) == set(result["pairs"])
    assert result["pairs_by_deletion_provenance"] == result["pairs_by_full_pr_fit"] == result["pairs"]
    for pair in result["witnesses"].values():
        assert len(pair) == 2
        assert {r.answer for r in pair} == {-1, 1}


def test_level_c_distinguishes_deletion_full_fit_and_executable_identity():
    negative = observation(-1, route="external")
    positive = observation(1, route="external", external=(-1, 1), model="deleted")
    same_policy = positive._replace(executable_sha256=negative.executable_sha256)
    same_fit = same_policy._replace(full_pr_fit_sha256=negative.full_pr_fit_sha256, model="other")
    result = route_test([negative, same_policy, same_fit], "local")
    assert result["pairs"][study.CATEGORIES[2]] == 2
    assert result["pairs_by_full_pr_fit"][study.CATEGORIES[2]] == 1
    assert result["pairs_by_deletion_provenance"][study.CATEGORIES[2]] == 0


def test_executable_tables_match_every_arm_on_all_prefixes_and_replies():
    samples = [((-1, -1), (-1, 1), (1, 1), 1), ((-1, -1), (-1, 1), (0, -1), -1),
               ((0, 1), (-1, -1), (0, 1), -1)]
    models = {tag: study.fit_challenges(samples, response=tag == "R") for tag in "PR"}
    tables = {arm: study.policy_table(models, arm) for arm in study.ARMS}
    for i, prefix in enumerate(study.PAIRS):
        for local, external in product(study.PAIRS, repeat=2):
            view = View(prefix, local, external)
            actions = study.predict(models, view)
            for arm, table in tables.items():
                route, rules = table[i]
                reply = view.reply(route)
                rule = rules[study.PAIRS.index(reply)]
                assert actions[arm] == (route, study._answers(prefix, reply)[rule])
    # Doubling counts changes the full fits but preserves the executable rules.
    doubled = {tag: study.fit_challenges(samples * 2, response=tag == "R") for tag in "PR"}
    original, repeated = map(study.model_identities, (models, doubled))
    assert original.full_pr_fit_sha256 != repeated.full_pr_fit_sha256
    assert original.executable_sha256 == repeated.executable_sha256


def test_tied_vote_and_missing_vote_are_distinct_observations():
    rows = [observation(-1, local=(None, 1)), observation(1, local=(0, 1))]
    assert route_test(rows, "local")["conflicts"] == 0
    assert route_test(rows, "external")["conflicts"] == 1


def test_no_refill_and_no_target_component_in_training(monkeypatch):
    slots = {"prefix": [("a", True), ("b", True)], "local": [("c", True), ("d", False)],
             "external": [("c", True), ("d", True)]}
    votes = {"a": -1, "b": 0, "c": 1, "d": -1}
    components = {"a": "x", "b": "b", "c": "x", "d": "d", "target": "y"}
    inner = dict.fromkeys(votes, slots)
    with pytest.raises(ValueError, match="disjoint"):
        study.replay_fold(inner, {"a": slots}, votes, components)
    calls = []
    original = study.fit_challenges

    def capture(db, *, response):
        calls.append((list(db), response))
        return original(db, response=response)

    monkeypatch.setattr(study, "fit_challenges", capture)
    runs = study.replay_fold(inner, {"target": slots}, votes, components)
    # One intact fit and three eligible refits, each with P and R.
    assert len(calls) == 8
    masked = View((None, 0), (None, None), (None, -1))
    intact = View((-1, 0), (1, None), (1, -1))
    assert calls[-1] == ([(*masked, 0), (*masked, -1)], True)
    for regime, view, model in (("mask_only", masked, "intact"),
                                ("train_only", intact, "x"), ("joint", masked, "x")):
        states = runs[regime]
        assert states["x"].model == model
        assert states["x"].cases["target"].view == view
        assert states["y"] == states["intact"]
    assert "y" not in study.sparse_joint(runs["joint"])


def test_snapshot_and_output_tampering_fail_closed(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("opening verdicts with an invalid lock")

    with monkeypatch.context() as patch:
        patch.setattr(runner, "checked", forbidden)
        for h in (runner.STAGE1_SHA, runner.digest(b"{}")):
            with pytest.raises(ValueError, match="Stage 1 lock mismatch"):
                runner.join_verdicts(runner.Lock(b"{}", h))
    with pytest.raises(ValueError, match="byte mismatch"):
        runner.check_bytes(runner.DEFAULT_MD, b"bad")  # Tracked output on a source-only checkout.


@pytest.mark.parametrize("path", [
    # Corrupting the very first read works even without a local manifest.
    runner.R117 / "frozen.sha256",
    pytest.param(runner.R117 / "locked.json", marks=pytest.mark.archive_dependent),
    pytest.param(runner.ROOT / "cepr_drift/service_conditional_challenge.py",
                 marks=pytest.mark.archive_dependent),
    pytest.param(runner.ROOT / "tests/cepr_drift/test_service_conditional_challenge.py",
                 marks=pytest.mark.archive_dependent),
    pytest.param(runner.R89 / "real_schedule.json", marks=pytest.mark.archive_dependent),
    pytest.param(runner.R119 / "predictions.json", marks=pytest.mark.archive_dependent),
])
def test_bad_stage_one_hash_blocks_replay(path, monkeypatch):
    original = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda p: b"bad" if p == path else original(p))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        runner.verify_inputs()


@pytest.fixture(scope="module")
def locked():
    """Block even hashing R90. Trace actual R84 decodes to each R89 source set."""
    real_open = Path.open
    real_run = runner.runpy.run_path
    plan = json.loads((runner.R89 / "real_schedule.json").read_bytes())
    components = json.loads((runner.R84 / "struct_roster.json").read_bytes())["components"]
    decoded_sources = set()
    for schedule in plan.values():
        held = {components[i] for i in schedule["cases"]}
        assert held.isdisjoint(components[i] for i in schedule["source"])
        decoded_sources.update(schedule["source"])
    # Across the six folds each target also serves as a source elsewhere.
    assert decoded_sources == {i for schedule in plan.values() for i in schedule["cases"]}
    expected = [(frozenset(x["source"]), panel) for x in plan.values() for panel in study.PANELS]
    events = []

    def guard(path, *args, **kwargs):
        if runner.R90 in path.parents or path.name == "real.json":
            pytest.fail("R90 opened before Stage 1 lock")
        return real_open(path, *args, **kwargs)

    def trace(*args, **kwargs):
        module = real_run(*args, **kwargs)
        old_labels = module["labels"]
        old_parse = module["prior"].parse

        def source_only(ids, panel):
            assert (frozenset(ids), panel) == expected[len(events)]
            decoded = []

            def parse(item, arm, records):
                assert item in ids and arm == panel and set(records) == {item}
                decoded.append(item)
                return old_parse(item, arm, records)

            module["prior"].parse = parse
            values = old_labels(ids, panel)
            assert decoded == ids
            events.append(len(ids))
            return values

        module["labels"] = source_only
        return module

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Path, "open", guard)
        patch.setattr(runner.runpy, "run_path", trace)
        lock = runner.lock_decisions()
    assert len(events) == 12 and sum(events) == 2 * 498
    assert runner.digest(lock.data) == lock.sha256 == runner.STAGE1_SHA
    return lock


@pytest.fixture(scope="module")
def report(locked):
    return runner.join_verdicts(locked)


@pytest.mark.archive_dependent
def test_frozen_verdict_hash_before_join(locked, monkeypatch):
    monkeypatch.setattr(runner, "VERDICTS", "0" * 64)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        runner.join_verdicts(locked)


@pytest.mark.archive_dependent
def test_reproduction_and_manifest(report):
    raw = runner.encode(report) + b"\n"
    assert runner.DEFAULT_JSON.read_bytes() == raw
    with pytest.raises(ValueError, match="byte mismatch"):
        runner.check_bytes(runner.DEFAULT_JSON, b"bad")
    assert runner.DEFAULT_MD.read_bytes() == runner.markdown(report, runner.digest(raw))
    paths = []
    for line in runner.DEFAULT_SHA.read_text().splitlines():
        h, rel = line.split("  ", 1)
        paths.append(runner.ROOT / rel)
        assert runner.digest(paths[-1].read_bytes()) == h
    assert paths == [runner.DEFAULT_JSON, runner.DEFAULT_MD]


@pytest.mark.archive_dependent
def test_all_288000_joint_predictions_and_factor_axes(report):
    s = report["stage1"]
    assert s["joint_audit"] == dict(
        arm_keys=288000, case_rows=19200, mismatches=0, eligible_per_panel=474,
        base_sparse_deltas=498, placebo_sparse_deltas=966, sparse_sha256=runner.PREDICTIONS)
    archive = json.loads((runner.R119 / "predictions.json").read_bytes())
    checked = 0
    for panel, regimes in s["decisions"].items():
        assert set(regimes) == set(study.REGIMES)
        assert len(regimes["joint"]) == 6
        for fold, joint in regimes["joint"].items():
            ref = archive[panel][fold]
            train, mask = (regimes[k][fold] for k in ("train_only", "mask_only"))
            intact = joint["intact"]["cases"]
            assert len(joint) == 96
            for c, state in joint.items():
                assert mask[c]["model"] == "intact"
                assert state["model"] == train[c]["model"] == (c if c in ref else "intact")
                expected = ref["intact"] | ref.get(c, {})
                rows = intact | state["cases"]
                assert {i: r[1] for i, r in rows.items()} == expected
                for i, (view, actions) in rows.items():
                    assert view == mask[c]["cases"].get(i, intact[i])[0]
                    assert train[c]["cases"].get(i, intact[i])[0] == intact[i][0]
                    assert set(actions) == set(study.ARMS + study.FIXED)
                    checked += len(actions)
    assert checked == 288000


@pytest.mark.archive_dependent
@pytest.mark.parametrize(("panel", "regime", "per", "pooled", "routes", "pairs"), [
    ("base", "mask_only", (5, 7, 4), (6, 26, 5), (6, 0, 0), (0, 9195, 0)),
    ("base", "train_only", (0, 0, 0), (2, 19, 2), (2, 2, 2), (8926, 0, 0)),
    ("base", "joint", (6, 8, 4), (13, 68, 11), (5, 7, 4), (8338, 10, 9553)),
    ("placebo", "mask_only", (97, 100, 0), (9, 121, 4), (4, 4, 1), (0, 5001, 0)),
    ("placebo", "train_only", (92, 92, 1), (7, 145, 7), (7, 8, 5), (18322, 7, 3905)),
    ("placebo", "joint", (97, 100, 4), (16, 155, 13), (12, 5, 4), (2938, 7, 6801)),
])
def test_live_rr_structure(report, panel, regime, per, pooled, routes, pairs):
    summary = report["stage1"]["structure"][panel][regime]["RR"]["summary"]
    for k, expected in [("per_withdrawal", per), ("pooled", pooled)]:
        assert tuple(summary[k][t] for t in ("A", "minority", "B")) == expected
    assert (*[summary["conflicts"][k] for k in study.ROUTES],
            len(summary["infeasible_folds"])) == routes
    def attribution(field):
        return tuple(summary[field][k] for k in study.CATEGORIES)

    assert attribution("pairs_by_deletion_provenance") == (0, *pairs)
    if regime == "joint":
        assert attribution("pairs") == {"base": (0, 8338, 749, 8814),
                                        "placebo": (0, 2938, 1097, 5711)}[panel]
        assert attribution("pairs_by_full_pr_fit") == {"base": (0, 8338, 42, 9521),
                                                       "placebo": (0, 2938, 9, 6799)}[panel]
    else:
        assert attribution("pairs") == attribution("pairs_by_full_pr_fit") == (0, *pairs)


@pytest.mark.archive_dependent
@pytest.mark.parametrize(("panel", "item", "first", "second", "route"), [
    ("base", "mathematics_0018", "business_0199", "daily_life_0011", "external"),
    ("placebo", "mathematics_0126", "science_0273", "software_engineering_0337", "local"),
])
def test_audited_different_deletions_give_identical_complete_fits(report, panel, item, first, second, route):
    stage = report["stage1"]
    fold = "mathematics"
    states = stage["decisions"][panel]["joint"][fold]
    ids = stage["model_identities"][panel][fold]
    assert ids[first] == ids[second]
    rows = []
    for mask in (first, second):
        assert states[mask]["model"] == mask
        view, actions = (states["intact"]["cases"] | states[mask]["cases"])[item]
        rows.append(Record(fold, mask, item, mask, View(*map(tuple, view)), *actions["RR"],
                           ids[mask]["executable_sha256"]["RR"], ids[mask]["full_pr_fit_sha256"]))
    assert [(r.route, r.answer) for r in rows] == [(route, -1), (route, 1)]
    result = route_test(rows, "external" if route == "local" else "local")
    assert result["pairs"][study.CATEGORIES[2]] == result["pairs_by_full_pr_fit"][study.CATEGORIES[2]] == 1
    assert result["pairs_by_deletion_provenance"][study.CATEGORIES[3]] == 1


@pytest.mark.archive_dependent
def test_live_minimal_certificates_and_cross_fold_conflict(report):
    data = report["stage1"]["structure"]
    for panel, regimes in data.items():
        identities = report["stage1"]["model_identities"][panel]
        for arms in regimes.values():
            assert set(arms) == set(study.ARMS)
            for name, arm in arms.items():
                for fold in arm["folds"].values():
                    for mode in ("per_withdrawal", "pooled"):
                        for x in fold[mode]["failures"]:
                            if x["A"]:
                                assert len(x["A"]) == 2 and {r["answer"] for r in x["A"]} == {-1, 1}
                            if x["B"]:
                                a, b = x["B"]
                                assert a["compatible"] and b["compatible"]
                                assert set(a["compatible"]).isdisjoint(b["compatible"])
                for paths in [f["routes"] for f in arm["folds"].values()] + list(arm["cross_fold"].values()):
                    for j, direction in enumerate(study.ROUTES, 1):
                        path = paths[direction]
                        for field in study.PAIR_FIELDS:
                            assert path[field][study.CATEGORIES[0]] == 0
                        for cell in path["cells"]:
                            for field in study.PAIR_FIELDS:
                                assert sum(cell[field].values()) == cell["negative"] * cell["positive"]
                            for tag, (a, b) in cell["witnesses"].items():
                                assert a["answer"] != b["answer"]
                                assert all([x["view"][0], x["view"][j]] == cell["key"] for x in (a, b))
                                left, right = [identities[x["fold"]][x["model"]] for x in (a, b)]
                                same = left["executable_sha256"][name] == right["executable_sha256"][name]
                                assert tag == study.CATEGORIES[2 * (a["view"] != b["view"]) + int(not same)]
                            for tag, (a, b) in cell["witnesses_by_deletion_provenance"].items():
                                assert a["answer"] != b["answer"]
                                assert all([x["view"][0], x["view"][j]] == cell["key"] for x in (a, b))
                                same = (a["fold"], a["model"]) == (b["fold"], b["model"])
                                assert tag == study.CATEGORIES[2 * (a["view"] != b["view"]) + int(not same)]
    intact = data["base"]["mask_only"]["RR"]["cross_fold"]["intact"]
    assert (intact["local"]["conflicts"], intact["external"]["conflicts"]) == (2, 1)
    pair = intact["external"]["cells"][0]["witnesses"][study.CATEGORIES[3]]
    assert [(r["item"], r["answer"]) for r in pair] == [("engineering_0197", -1), ("mathematics_0018", 1)]
    assert data["placebo"]["mask_only"]["RR"]["summary"]["infeasible_folds"] == ["software_engineering"]


@pytest.mark.archive_dependent
def test_historical_joint_reproduces_r120(report):
    previous = json.loads(runner.checked(
        runner.ARCHIVE / "batch_120_return_dependence_effect/attachments/effects.json",
        "50ab207db0c13397c041e5e6d0855ae664e6d6dca2e56d4f7866967cfcf03e15"))
    for p, panel in previous.items():
        joint = report["stage2"][p]["joint"]
        for mask, row in panel["masks"].items():
            assert {k: v["wins"] for k, v in joint["scores"][mask].items()} == row["wins"]
            for k, series in joint["comparisons"]["RR"].items():
                effect = row["edges"]["RR-" + k]
                z = series["by_mask"][mask]
                assert (z["wins"], z["losses"], z["changed_ties"], z["delta"]) == (
                    effect["g"], effect["l"], effect["t"], effect["net"])
                assert z["same"] + z["changed_ties"] == z["ties"]


@pytest.mark.archive_dependent
def test_historical_totals_and_no_per_mask_policy_selection(report):
    for p, panel in report["stage2"].items():
        for k, s in panel.items():
            assert len(s["scores"]) == 96
            if p == "base":
                assert s["best_fixed"] == ["localStrict"]
            else:
                assert s["best_fixed"] == (["externalStrict", "externalVote"]
                                           if k == "train_only" else ["externalVote"])
            for arm, controls in s["comparisons"].items():
                for control, x in controls.items():
                    deltas = sorted(r[arm]["wins"] - r[control]["wins"]
                                    for m, r in s["scores"].items() if m != "intact")
                    d = x["withdrawals"]
                    assert (d["min"], d["median"], d["mean"], d["max"]) == (
                        deltas[0], deltas[47], sum(deltas) / 95, deltas[-1])
                    assert d["wins"] + d["losses"] + d["ties"] == 95
                    assert sum(x["paired_totals"][t] for t in ("wins", "losses", "ties")) == 9500
    assert [report["stage2"]["base"][k]["comparisons"]["RR"]["sharedR"]["withdrawals"]["sum"]
            for k in study.REGIMES] == [-5, 2, 5]


@pytest.mark.archive_dependent
def test_visible_votes_against_independent_r123_archive(report):
    signals = json.loads(runner.checked(
        runner.ARCHIVE / "batch_123_observable_route_lock/attachments/routes.json",
        "d22e58f7fc2e17f92aaefa2536f4439221bbc9b9eb721b134bf2ec2ede213a21"))
    plan = json.loads(runner.checked(runner.R89 / "real_schedule.json", runner.SCHEDULE))
    comp = json.loads(runner.checked(
        runner.R84 / "struct_roster.json",
        "f631bffeb8430bce529e2cd2a259ec97999a68d9a671dacd4086e110bda1c528"))["components"]
    symbols = {"?": None, "-": -1, "0": 0, "+": 1}
    for p, regimes in report["stage1"]["decisions"].items():
        for fold, states in regimes["mask_only"].items():
            for mask, state in states.items():
                rows = states["intact"]["cases"] | state["cases"]
                for i, votes in signals[p][fold]["signals"].items():
                    slots = plan[fold]["cases"][i]
                    expected = [[None if comp[item] == mask else symbols[s]
                                 for (item, _), s in zip(slots[key], pair)]
                                for key, pair in zip(("prefix", "local", "external"), votes)]
                    assert rows[i][0] == expected


@pytest.mark.archive_dependent
def test_paired_counterfactual_changes(report):
    s = report["stage1"]
    assert s["change_bit_order"] == list(study.REGIMES)
    for p, arms in s["changed_answers"].items():
        for a, bits in arms.items():
            assert sum(bits.values()) == 9500
            for j, regime in enumerate(study.REGIMES):
                n = sum(count for pattern, count in bits.items() if pattern[j] == "1")
                changed = 0
                for states in s["decisions"][p][regime].values():
                    intact = states["intact"]["cases"]
                    changed += sum(x[1][a][1] != intact[i][1][a][1]
                                   for c, state in states.items() if c != "intact"
                                   for i, x in state["cases"].items())
                assert n == changed
                if a == "RR":
                    assert n == {"base": (67, 19, 66), "placebo": (104, 49, 68)}[p][j]
    assert [s["changed_answers"][p]["RR"]["001"] for p in study.PANELS] == [8, 7]
