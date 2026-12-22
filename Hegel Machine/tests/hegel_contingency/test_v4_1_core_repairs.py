"""Regression cases for Turn 5 contact, support, trigger, burden and revision gates."""
import ast
from copy import deepcopy
from dataclasses import FrozenInstanceError, replace
import json
from math import inf, nextafter
from pathlib import Path

import pytest

from hegel_contingency import tree_guard, tree_revision
from hegel_contingency.contact_adjudication import (
    ContactProfile, compare_contact_profiles, extract_contact_profile,
)
from hegel_contingency.continuation_bank import summarize_continuation_execution
from hegel_contingency.ipc_protocol import make_packet_digest
from hegel_contingency.tree_compile import action_masks, compile_tree
from hegel_contingency.tree_promotion import (
    ComparisonLedger, DevEpisodeOutcome, PromotionStatus, compute_primary_search_score,
    evaluate_dev_promotion, evaluate_engineering_screen, evaluate_search_advancement,
)
from hegel_contingency.tree_schema import EMPTY_TREE
from hegel_contingency.tree_telemetry import (
    compute_fixed_horizon_burden, compute_full_horizon_burden, reference_motion,
)


def test_python38_evaluator_syntax_and_worker_import_boundary():
    root = Path(tree_guard.__file__).parent
    for module in ("canonical", "ipc_protocol", "contact_adjudication", "tree_telemetry",
                   "continuation_bank", "tree_schema", "tree_compile", "tree_runtime"):
        tree = ast.parse((root / (module + ".py")).read_text(), feature_version=(3, 8))
        for node in ast.walk(tree):
            assert not isinstance(node, ast.Match)
            if isinstance(node, ast.BinOp):
                assert not isinstance(node.op, ast.BitOr)
            if isinstance(node, ast.keyword):
                assert node.arg != "slots"
            if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
                assert node.value.id not in {"list", "tuple", "dict", "set", "frozenset"}
            if isinstance(node, ast.ImportFrom):
                assert "KW_ONLY" not in {item.name for item in node.names}
        for node in tree.body:
            if isinstance(node, ast.ImportFrom):
                assert node.module not in {"contracts", "receipts", "locus_features"}


class TestTriggerRepairs:
    action = dict(mode="PREP", dv="LIGHT", lat="AWAY", duration="FULL", gate="STANDARD")

    @staticmethod
    def observation(tick):
        from test_v4_p0_phys_exec import step

        return step(tick, van=13.5, van_y=-3., speed=13.)

    def example(self):
        from hegel_contingency import contingency_arms as arms
        from test_v4_p0_phys_exec import CONFIG

        obs = arms.TrackSObservation.from_step(self.observation(0))
        scene = arms.observation_to_scene_geometry(obs, CONFIG, rear_mode="candidate_conditioned")
        mask = action_masks(self.action, library_version="v2")[0]
        bank = arms.build_nested_delay_library(scene, arms.GRID_V2, conditional_recovery=True)
        return scene, mask, bank, arms._features(obs)[0]["b3_score"]

    def test_independent_branch_margins_and_budget(self):
        from hegel_contingency.lattice import GRID_V2, build_nested_delay_library, evaluate_branch_diagnostics

        scene, _, before, _ = self.example()
        diagnostics = evaluate_branch_diagnostics(scene)
        assert diagnostics.keys() == {"stop", "rolling"}
        stop, rolling = (next(r for r in diagnostics[name] if r["contract_id"] == "dv0.5/y0.4/full"
                              and r["delay_s"] == 0.) for name in ("stop", "rolling"))
        assert stop["reason"] == "front" and stop["front_margin"] < 0. and not stop["feasible"]
        assert rolling["reason"] == "verified" and rolling["front_margin"] > 0. and rolling["feasible"]
        assert rolling["rear_margin"] == inf and rolling["binding_rear_model"] is None
        assert before == build_nested_delay_library(scene, GRID_V2, conditional_recovery=True)
        short = evaluate_branch_diagnostics(scene, iter(GRID_V2[:2]), iter((0., .25)), max_candidates=1)
        for branch in short.values():
            assert len(branch) == 3
            assert all(r["reason"] == "candidate_budget" and not r["feasible"] for r in branch[1:])

    def test_verified_light_away_full_versus_unreachable_pure_lateral_wait(self):
        from hegel_contingency.triggers import evaluate_action_consistent_trigger as trigger

        _, mask, bank, prior = self.example()
        full = trigger(bank, prior, mask=mask)
        assert bank.complete and full.wait_mode == "full_wait"
        assert full.status == "DEFER" and full.reason == "delayed_option_superior"
        assert full.best_wait_policy_id == "dv0/y0.4/full@0.25"
        assert full.best_wait_contract_id == "dv0/y0.4/full" and full.best_wait_delay_s == .25
        assert full.best_wait_allowed_by_leaf is False
        assert full.best_immediate_masked_id == full.contract_id == "dv0.5/y0.4/full"
        assert full.j_imm_full > full.w_wait_full > full.u_imm == full.best_immediate_masked_utility
        assert full.best_wait_utility == full.full_wait_utility == full.w_wait_full
        assert full.phantom_wait_gap == 0.
        for mode in ("masked_wait", "policy_wait"):
            trial = trigger(bank, prior, mask=mask, wait_mode=mode)
            assert trial.activate and trial.contract_id == full.contract_id
            assert trial.w_wait_full == full.w_wait_full and trial.j_050_full == full.j_050_full
            assert trial.executable_wait_utility == trial.masked_wait_utility == trial.u_b0
            assert trial.phantom_wait_gap == full.w_wait_full - trial.u_b0 > 0.
            unknown = trigger(replace(bank, complete=False), prior, mask=mask, wait_mode=mode)
            assert not unknown.activate and unknown.reason == "SEARCH_UNRESOLVED"
            assert unknown.executable_wait_utility == full.w_wait_full

    def test_policy_wait_applies_mask_at_execution_delay_and_keeps_base(self):
        from hegel_contingency.lattice import GRID
        from hegel_contingency.triggers import evaluate_action_consistent_trigger as trigger
        from test_v4_p0_phys_exec import table

        bank = table(.8, .9, delayed_id=GRID[1].contract_id, delay=.5)
        # The 0.5 s option also appears in the 0.25 s suffix.
        allowed = trigger(bank, 1., mask=4, wait_mode="policy_wait", policy_wait_masks={.5: 1})
        assert not allowed.activate and allowed.executable_wait_utility == .9
        assert allowed.best_wait_delay_s == .5 and not allowed.best_wait_allowed_by_leaf
        excluded = trigger(bank, 1., mask=4, wait_mode="policy_wait", policy_wait_masks={.25: 1})
        assert excluded.activate and excluded.executable_wait_utility == .5
        assert excluded.masked_wait_utility == .5 and excluded.phantom_wait_gap == .4
        with pytest.raises(ValueError, match="wait_mode"):
            trigger(bank, 1., wait_mode="invalid")
        with pytest.raises(ValueError, match="mask"):
            trigger(bank, 1., wait_mode="policy_wait", policy_wait_masks={.5: -1})
        untested = replace(bank, pools={0.: bank.pools[0.]}, latest_feasible_delay=None)
        with pytest.raises(ValueError, match="half-second"):
            trigger(untested, 1.)
        unknown = trigger(untested, 1., wait_mode="masked_wait")
        assert not unknown.activate and unknown.w_wait_full is None and unknown.phantom_wait_gap is None

    def test_phase_local_support_json_and_wait_mode_worker_receipts(self, tmp_path):
        from hegel_contingency.tree_guard import LeafGuardSample, fit_phase_local_leaf_support
        from test_v4_p0_phys_exec import drive, worker

        doc = dict(schema="hegel-tree/1", library_version="v2", root=dict(leaf=self.action))
        tree, support = tmp_path / "tree.json", tmp_path / "support.json"
        tree.write_text(json.dumps(doc))
        towns = {f"root{i}": f"Town{i % 2}" for i in range(4)}
        rows = [LeafGuardSample(root, ("tree",), "", (2000, 0), root) for root in towns]
        geometry = fit_phase_local_leaf_support(rows, compiled=compile_tree(doc), training_roots=towns,
                                                root_to_town=towns)
        support.write_text(json.dumps(geometry, allow_nan=False))
        settings = set()
        for mode in ("full_wait", "masked_wait", "policy_wait"):
            options = {} if mode == "full_wait" else dict(wait_mode=mode)
            server = worker("HEGEL_TREE", library_version="v2", tree_json_path=str(tree),
                            leaf_support_path=str(support), conditional_recovery=True, **options)
            for tick in range(0, 31, 2):
                row = drive(server, self.observation(tick))
            settings.add(row["settings_digest"])
            assert row["leaf_support_state"] == "ACTIVE" and row["route_status"] == "REQUEST"
            assert row["wait_mode"] == mode and row["library_complete"]
            assert ("wait_mode" in server.executor.telemetry(causal_state=True)) == (mode != "full_wait")
            assert row["best_wait_contract_id"] == "dv0/y0.4/full" and not row["best_wait_allowed_by_leaf"]
            assert row["j_imm_full"] > row["w_wait_full"] == row["full_wait_utility"] > row["j_imm"]
            assert row["phantom_wait_gap"] == row["full_wait_utility"] - row["executable_wait_utility"]
            if mode == "full_wait":
                assert not row["trigger_activate"] and row["phantom_wait_gap"] == 0.
            else:
                assert row["selected_contract_id"] == "dv0.5/y0.4/full" and row["phantom_wait_gap"] > 0.
                assert row["executable_wait_utility"] == row["masked_wait_utility"]
        assert len(settings) == 3
        with pytest.raises(ValueError, match="wait_mode"):
            worker("HEGEL_TREE", wait_mode="invalid")


class TestPhaseLocalSupport:
    compiled = compile_tree(EMPTY_TREE)

    def fit(self, points, *, families=None, towns=None, **kwargs):
        roots = [str(i) for i in range(len(points))]
        families = families or roots
        town_map = dict(zip(roots, towns or [str(i % 2) for i in range(len(points))]))
        rows = [tree_guard.LeafGuardSample(root, ("tree",), "", p, family)
                for root, family, xs in zip(roots, families, points) for p in xs]
        return tree_guard.fit_phase_local_leaf_support(
            rows, compiled=self.compiled, training_roots=roots, root_to_town=town_map, **kwargs)

    def test_balanced_ramp_endpoints_and_json_round_trip(self):
        ramp = [(x, 0) for x in range(0, 10001, 500)]
        support = self.fit([ramp] * 12)
        assert self.fit([[(10000, 0)] * 100 + ramp[::-1]] * 12) == support
        assert support["geometry_version"] == "phase-local-support/1"
        leaf = support["leaves"][""]
        assert leaf["occupied_quorum_cells"] == [[i, 0] for i in range(20)]
        assert leaf["family_points"]["0"][-3:] == [[9500, 0], [9750, 0], [10000, 0]]
        guard = tree_guard.load_leaf_guards(self.compiled, json.loads(json.dumps(support, allow_nan=False)))[""]
        for point in ramp:
            assert guard.assess("", point) == ("ACTIVE", "", 0.)
        assert guard.assess("", (1, 0))[0] == "GRAY"  # Exact zero OOF radius.

    def test_held_out_geometry_and_pointwise_family_cell_mass(self):
        from hegel_contingency.receipts import canonical_digest

        bank = self.fit([[(0, 0), (100, 0), (200, 0), (1000, 0)]] + [[(1000, 0)]] * 3)
        leaf = bank["leaves"][""]
        folds = [(held, sorted(set("0123") - {held})) for held in "0123"]
        assert leaf["fold_manifest_sha256"] == canonical_digest(folds)
        scores = leaf["oof_family_scores"]
        assert all(sum(row["weight"] for row in fold) == pytest.approx(.25) for fold in scores.values())
        assert [row["weight"] for row in scores["0"]] == pytest.approx([1 / 24] * 3 + [1 / 8])
        # The only anchor remaining without family 0 is (1000, 0).
        assert [row["chebyshev"] for row in scores["0"]] == pytest.approx([2, 1.8, 1.6, 0])
        assert [row["mahalanobis"] for row in scores["0"]] == pytest.approx([4, 3.6, 3.2, 0])
        assert (leaf["enter_radius"], leaf["exit_radius"]) == pytest.approx((3.6, 4.))

    def test_independent_family_and_town_quorums(self):
        one = [[(1000, 0)]]
        variants = self.fit(one * 4, families=["same"] * 4, towns=["A"] * 4)
        assert variants["leaves"][""]["n_families"] == 1
        one_town = self.fit(one * 4, towns=["A"] * 4)
        far_town = self.fit(one * 4 + [[(9000, 0)]], towns=["A"] * 4 + ["B"])
        for doc in (variants, one_town, far_town):
            assert doc["leaves"][""]["status"] == "SHADOW_SPARSE"
            guard = tree_guard.PhaseLocalLeafGuard(doc)
            assert guard.assess("", (1000, 0), "")[0] != "ACTIVE"
        with pytest.raises(ValueError):
            self.fit(one * 4, families=["same"] * 4)

    def test_connected_retention_and_disjoint_intervals(self):
        # A distant held-out family widens both radii. The two supported islands
        # still cannot be joined by two pairs of near misses inside the gap.
        doc = self.fit([[(1000, 0), (x, 0), (9000, 0)] for x in (3400, 3400, 4600, 4600)]
                       + [[(0, 10000)]])
        assert doc["leaves"][""]["occupied_quorum_cells"] == [[2, 0], [18, 0]]
        guard = tree_guard.PhaseLocalLeafGuard(doc)
        assert guard.assess("", (1500, 0))[0] == "ACTIVE"
        assert guard.assess("", (1625, 0), "1")[0] == "GRAY"
        assert guard.assess("", (1625, 0), "")[0] == "ACTIVE"
        assert guard.assess("", (1626, 0), "")[0] == "OUT"
        for previous in (None, ""):
            assert guard.assess("", (4000, 0), previous) == ("GRAY", None, 1.2)
            assert guard.assess("", (6500, 0), previous)[0] == "OUT"
            assert guard.assess("", (9000, 0), previous)[0] == "ACTIVE"

    def test_runtime_reads_only_the_two_dimensions_and_rejects_invalid_values(self):
        class Snapshot(dict):
            def get(self, key):
                assert key in ("overlap_bp", "edge_proximity_bp")
                return super().get(key)

        doc = self.fit([[(100, 200)]] * 4)
        guard = tree_guard.PhaseLocalLeafGuard(doc)
        assert guard.assess("", Snapshot(overlap_bp=100, edge_proximity_bp=200))[0] == "ACTIVE"
        for point in (None, {}, (100,), (100, False), (-1, 0), (100, 10001),
                      (float("nan"), 0), (0, inf), ([], 0), (0, 10 ** 500)):
            assert guard.assess("", point, "") == ("OUT", None, inf)
        for key, value in (("compiled_bytecode_digest", "0" * 64), ("tree_sha256", "0" * 64),
                           ("dimensions", ["overlap_bp", "clock"]), ("bandwidth", [500, 0])):
            with pytest.raises(ValueError):
                tree_guard.load_leaf_guards(self.compiled, dict(doc, **{key: value}))
        doc["leaves"][""]["occupied_quorum_cells"].append([19, 19])
        with pytest.raises(ValueError):
            tree_guard.load_leaf_guards(self.compiled, doc)

    def test_support_exit_does_not_release_maneuver_ownership(self):
        from hegel_contingency.tree_runtime import ManeuverOwnershipTracker, RouteDecision

        guards = tree_guard.load_leaf_guards(self.compiled, self.fit([[(500, 250)]] * 4))
        owner = ManeuverOwnershipTracker()
        request = RouteDecision("", 1, 500, 500, "REQUEST", ())
        routed, state, active = tree_guard.assess_leaf_guard(guards, request, (500, 250), None)
        assert state == "ACTIVE" and owner.update("PREPARING", routed) == ""
        fallback, state, _ = tree_guard.assess_leaf_guard(guards, request, (5000, 250), active)
        assert state == "OUT" and fallback.status == "UNSUPPORTED_LEAF_PASS" and fallback.mask == 0
        assert owner.update("COMMITTED", fallback) == ""


def _run(*contacts, start=900, ticks=60):
    return dict(timeline=dict(observation_start_frame=start), actors=dict(ego=10, cross=1, rear=2),
                collisions=[dict(frame=start + t, actor_id=10, other_actor_id=i, normal_impulse=[3., 4., 0.])
                            for t, i in contacts], decisions=[{} for _ in range(ticks)])


def _profile(*contacts, **kwargs):
    return extract_contact_profile(_run(*contacts, **kwargs))


class TestContactAdjudication:
    def test_simultaneous_primary_windows_and_all_raw_callbacks(self):
        run = _run((56, 0), (12, 2), (12, 1), (12, 1), (14, 3), (22, 4), (32, 5), (52, 6))
        run["actors"].update(van=3, pedestrian=4, barrier=5, vehicle=6)
        run["timeline"]["first_collision_frame"] = 912
        original = deepcopy(run)
        profile = extract_contact_profile(run)
        assert original == run
        assert profile.first_tick == 12 and profile.followup_ticks == 47
        assert profile.primary_roles == {"cross", "rear"} and profile.event_count == 8
        assert profile.first_tick_by_role == (("barrier", 32), ("cross", 12), ("external", 56),
                                              ("pedestrian", 22), ("rear", 12), ("van", 14), ("vehicle", 52))
        assert profile.all_roles == set(dict(profile.first_tick_by_role))
        assert profile.window_roles == (
            (100, ("cross", "rear", "van")), (250, ("cross", "rear", "van")),
            (500, ("cross", "pedestrian", "rear", "van")),
            (1000, ("barrier", "cross", "pedestrian", "rear", "van")),
            (2000, ("barrier", "cross", "pedestrian", "rear", "van", "vehicle")))
        run["collisions"].reverse()
        assert extract_contact_profile(run) == profile
        run["collisions"][0]["normal_impulse"][0] = 6.
        assert extract_contact_profile(run).raw_events_digest != profile.raw_events_digest
        with pytest.raises(FrozenInstanceError):
            profile.event_count = 0

    def test_digest_rebased_across_runs_and_json_round_trip(self):
        contacts = ((37, 2), (12, 1), (38, 0), (13, 1))
        wreck = _profile(*contacts)
        assert wreck == _profile(*reversed(contacts), start=12000)
        assert wreck.raw_events_digest == make_packet_digest([
            [12, "cross", 1, 5.], [13, "cross", 1, 5.], [37, "rear", 2, 5.], [38, "external", 0, 5.]])
        empty = _profile()
        assert empty.first_tick is None and empty.followup_ticks == empty.event_count == 0
        assert not empty.all_roles and all(not roles for _, roles in empty.window_roles)
        for profile in (empty, wreck):
            saved = json.loads(json.dumps(profile.to_dict(), allow_nan=False))
            assert ContactProfile.from_dict(saved) == profile
            episode = DevEpisodeOutcome("47/E_R", "47", "E_R", False, contact_profile=saved)
            assert episode.contact_profile == profile
        with pytest.raises(ValueError):
            replace(episode, safe=True)
        no_severity = _run((2, 1), (2, 1), ticks=3)
        del no_severity["collisions"][0]["normal_impulse"]
        assert extract_contact_profile(no_severity).followup_ticks == 0
        assert extract_contact_profile(no_severity).raw_events_digest != _profile((2, 1), (2, 1)).raw_events_digest

    @pytest.mark.parametrize("invalid", [
        dict(extra="field"), dict(first_tick=True), dict(first_tick=0), dict(event_count=True),
        dict(event_count=1), dict(followup_ticks=-1), dict(raw_events_digest="invalid"),
        dict(primary_roles=["rear"]), dict(all_roles=["cross", "rear", "rear"]),
        dict(first_tick_by_role=[["cross", 1], ["rear", False]]), dict(window_roles=[]),
        dict(first_tick_by_role=None), dict(window_roles=[[100, ["rear"]]]),
    ])
    def test_rejects_inconsistent_deserialization(self, invalid):
        saved = _profile((1, 1), (2, 2)).to_dict()
        with pytest.raises(ValueError):
            ContactProfile.from_dict(dict(saved, **invalid))

    @pytest.mark.parametrize("section,key,bad", [
        ("timeline", "observation_start_frame", None), ("timeline", "observation_start_frame", False),
        ("timeline", "first_collision_frame", 910), ("timeline", "first_collision_frame", 912.),
        ("actors", "rear", 1), ("actors", "cross", True), ("event", "frame", True),
        ("event", "frame", 899), ("event", "other_actor_id", False), ("event", "actor_id", 11),
        ("event", "normal_impulse", [0., inf, 1.]),
    ])
    def test_invalid_clocks_identities_or_severity(self, section, key, bad):
        run = _run((12, 1))
        if section == "event":
            run["collisions"][0][key] = bad
        elif bad is None:
            del run[section][key]
        else:
            run[section][key] = bad
        with pytest.raises(ValueError):
            extract_contact_profile(run)

    def test_47_er_secondary_wreckage_earlier_and_primary_actor_change(self):
        cross = _profile((12, 1))
        wreck = _profile((37, 2), (12, 1), (38, 0), (13, 1))
        cmp = compare_contact_profiles(cross, wreck, ref_safe=False, cand_safe=False)
        assert cmp.new_secondary_roles == cmp.new_all_roles == {"rear", "external"}
        assert not cmp.new_primary_roles and not cmp.first_earlier and not cmp.safe_loss
        assert not cmp.primary_regression and cmp.secondary_regression
        assert cmp.full_horizon_regression and cmp.legacy_veto
        earlier = compare_contact_profiles(cross, _profile((11, 1)), ref_safe=False, cand_safe=False)
        assert earlier.first_earlier and earlier.primary_regression and earlier.full_horizon_regression
        assert not earlier.secondary_regression and not earlier.legacy_veto
        change = compare_contact_profiles(wreck, _profile((12, 2), (12, 1)), ref_safe=False, cand_safe=False)
        assert change.primary_regression and change.new_primary_roles == {"rear"} and not change.new_all_roles
        loss = compare_contact_profiles(_profile(), _profile(), ref_safe=True, cand_safe=False)
        assert loss.safe_loss and loss.primary_regression and loss.full_horizon_regression and loss.legacy_veto


def _discover_panel(saved, burden):
    """The 48-episode-per-regime Turn 5 panel with four variants per family."""
    return [DevEpisodeOutcome(f"{i}/{g}", str(i // 4), g, saved or i != 44 or g != "E",
                              burden=burden if g == "N" else 0.,
                              target_residual=float(not saved and i == 44 and g == "E")
                              + (burden if g == "N" else 0.))
            for i in range(48) for g in ("E", "N", "R", "E_R")]


class TestPairedPromotion:
    options = dict(b5_rescue_ids=(), support_ok=True, panel_complete=True)

    @staticmethod
    def panels():
        cross = _profile((12, 1))
        wreck = _profile((12, 1), (37, 2))
        empty = _profile()
        b0 = [DevEpisodeOutcome("44/E", "44", "E", False, contact_profile=cross),
              DevEpisodeOutcome("47/E_R", "47", "E_R", False, contact_profile=cross),
              DevEpisodeOutcome("12/N", "12", "N", True, contact_profile=empty),
              DevEpisodeOutcome("12/R", "12", "R", True, contact_profile=empty)]
        parent = [b0[0], replace(b0[1], protected_harm=True, contact_profile=wreck), *b0[2:]]
        trial = [replace(b0[0], safe=True, contact_profile=empty), *parent[1:]]
        return parent, trial, b0

    def test_absolute_cap_counterexample_and_separate_search_eligibility(self):
        b0, parent, trial = _discover_panel(False, 0.), _discover_panel(False, .07744), _discover_panel(True, .08124)
        formal = evaluate_dev_promotion(parent, trial, b0, **self.options)
        assert formal.status == PromotionStatus.REJECTED and formal.failed_gates == ("absolute_c_n",)
        assert formal.delta_c_n == pytest.approx(.0038) and formal.vs_parent.wins == {"44/E"}
        search = evaluate_search_advancement(iter(parent), iter(trial), iter(b0),
                                             b0_emg_outcomes=iter(parent), **self.options)
        assert search.status == PromotionStatus.SEARCH_CANDIDATE and not search.failed_gates
        assert not search.admitted_eligible and search.formal_failed_gates == formal.failed_gates
        assert compute_primary_search_score(search) == pytest.approx(.5 / 48 - .08124)
        assert evaluate_engineering_screen(search, [], [], [], []).status == PromotionStatus.REJECTED
        both = [replace(e, burden=.06, target_residual=.06) if e.regime in ("R", "N") else e for e in trial]
        rejected = evaluate_dev_promotion(b0, both, b0, **self.options)
        assert set(rejected.failed_gates) == {"absolute_c_n", "delta_c_n", "absolute_c_r", "delta_c_r",
                                              "delta_target_residual"}
        eligible = evaluate_search_advancement(_discover_panel(False, .05), _discover_panel(True, .05),
                                               b0, **self.options)
        assert eligible.status == PromotionStatus.SEARCH_CANDIDATE and eligible.admitted_eligible
        above = evaluate_dev_promotion(_discover_panel(False, .05), _discover_panel(True, nextafter(.05, inf)),
                                       b0, **self.options)
        assert above.failed_gates == ("absolute_c_n",)

    def test_inherited_b0_secondary_harm_remains_visible_and_blocks_formal_score(self):
        parent, trial, b0 = self.panels()
        search = evaluate_search_advancement(parent, trial, b0, b0_emg_outcomes=parent, **self.options)
        assert search.status == PromotionStatus.SEARCH_CANDIDATE and not search.admitted_eligible
        assert search.unresolved_b0_secondary_harms == search.vs_b0.secondary_harms == {"47/E_R"}
        assert search.vs_b0.protected_harms == {"47/E_R"} and not search.vs_b0.primary_harms
        assert search.vs_b0.wins == {"44/E"} and not search.vs_b0_emg.protected_harms
        assert search.formal_failed_gates == ("b0_protected_harm",)
        assert search.safety_score() == search.balanced_safety_score() == -inf
        assert compute_primary_search_score(search) == .5
        against_emergency = evaluate_search_advancement(parent, trial, b0, b0_emg_outcomes=b0, **self.options)
        assert against_emergency.status == PromotionStatus.REJECTED
        assert against_emergency.failed_gates == ("b0_emg_protected_harm",)
        assert compute_primary_search_score(against_emergency) == -inf

    def test_pairwise_contact_identity_overrides_equal_b0_relative_flags(self):
        parent, trial, b0 = self.panels()
        trial[1] = replace(trial[1], contact_profile=_profile((12, 1), (37, 0)))
        assert trial[1].protected_harm and parent[1].protected_harm
        for evaluate in (evaluate_dev_promotion, evaluate_search_advancement):
            result = evaluate(parent, trial, b0, **self.options)
            assert result.status == PromotionStatus.REJECTED and "new_protected_harm" in result.failed_gates
            assert result.vs_parent.secondary_harms == result.vs_parent.protected_harms == {"47/E_R"}
            assert not result.vs_parent.primary_harms
        for primary in (_profile((11, 1)), _profile((12, 1), (12, 2), (13, 0))):
            trial[1] = parent[1] = replace(parent[1], contact_profile=primary)
            rejected = evaluate_search_advancement(parent, trial, b0, **self.options)
            assert rejected.status == PromotionStatus.REJECTED and "b0_primary_harm" in rejected.failed_gates
            assert rejected.vs_b0.primary_harms == {"47/E_R"} and not rejected.vs_b0.secondary_harms

    def test_boolean_only_and_mixed_panels_preserve_full_veto(self):
        parent, trial, b0 = self.panels()
        parent[1] = trial[1] = replace(parent[1], contact_profile=None)
        search = evaluate_search_advancement(parent, trial, b0, **self.options)
        assert search.status == PromotionStatus.REJECTED and "b0_primary_harm" in search.failed_gates
        assert search.vs_b0.protected_harms == {"47/E_R"} and not search.vs_parent.protected_harms
        assert not search.unresolved_b0_secondary_harms
        assert not ComparisonLedger(frozenset(), frozenset(), frozenset(), 0., 0.).secondary_harms

    def test_loss_of_safety_and_protected_rescue_cannot_be_offset(self):
        parent, trial, b0 = self.panels()
        parent.append(replace(trial[0], episode_id="47/E"))
        b0.append(replace(b0[0], episode_id="47/E"))
        trial.append(b0[-1])
        trial[2] = replace(trial[2], safe=False)
        lost = evaluate_search_advancement(parent, trial, b0, **self.options)
        assert lost.status == PromotionStatus.REJECTED
        assert lost.vs_parent.losses == {"47/E", "12/N"} and lost.lost_protected_win_ids == {"47/E"}
        assert {"safe_loss", "lost_protected_wins", "new_protected_harm"} <= set(lost.failed_gates)

    def test_strict_burden_tiebreak_and_panel_requirements(self):
        parent, trial, b0 = self.panels()
        parent[2] = replace(parent[2], burden=.04)
        for delta, status in ((0., "REJECTED"), (-5e-10, "REJECTED"), (-1e-9, "REJECTED"),
                              (-2e-9, "SEARCH_CANDIDATE")):
            cheaper = [*parent[:2], replace(parent[2], burden=.04 + delta), parent[3]]
            assert evaluate_search_advancement(parent, cheaper, b0, **self.options).status == status
        for options in (dict(support_ok=False), dict(panel_complete=False),
                        dict(b0_emg_outcomes=[replace(parent[0], verified=False), *parent[1:]])):
            entry = evaluate_search_advancement(parent, trial, b0, **dict(self.options, **options))
            assert entry.status == PromotionStatus.REJECTED and compute_primary_search_score(entry) == -inf
        assert evaluate_search_advancement(parent, trial[:-1], b0, **self.options).status == "REJECTED"
        with pytest.raises(ValueError, match="Discover"):
            evaluate_search_advancement(parent, trial, b0, partition="selection", **self.options)


class TestFullHorizonTelemetry:
    @staticmethod
    def motion(action_tick=-1, n=157, *, completed=True, lateral=False):
        decisions = []
        for tick in range(n):
            action = tick == action_tick
            ego = dict(speed_mps=10. if action else 13., accel_mps2=-2. if action else 0.)
            if lateral:
                ego["lateral_offset_m"] = -.3 if action else 0.
            control = dict(brake=.5 if action else 0., steer=-.1 if action else 0.)
            decisions.append(dict(observation=dict(ego=ego), receipt=dict(u_applied=control)))
        return reference_motion(dict(prehistory_s=3.5, decisions=decisions, metrics=dict(completed=completed)))

    def test_tick_69_70_and_legacy_fixed_horizon_are_independent(self):
        base, before, after = self.motion(), self.motion(69), self.motion(70)
        assert (after.ticks, after.dt, after.completed) == (157, .05, True)
        assert (after.brake[70], after.steer[70], after.accel_mps2[70]) == (.5, -.1, -2.)
        assert after[70] == (-2., 10.) and before[70] == (0., 13.)
        vector = compute_full_horizon_burden(base, before)
        assert vector == compute_full_horizon_burden(base, after)
        assert vector == pytest.approx(dict(C_progress=3 / (13 * 157), C_brake=.5 / 157, C_steer=.1 / 157,
                                            C_jerk=80 / 156, C_lateral=0., C_completion=0.,
                                            horizon_seconds=7.85, full_horizon_scalar=(3 / 13 + .6) / 157))
        legacy = compute_fixed_horizon_burden(base, before)
        assert legacy == dict(nuisance_events=0, nuisance_censored=False, prehistory_ticks=70,
                              prehistory_speed_deficit_m=3 * .05, prehistory_extra_brake_s=.5 * .05,
                              prehistory_steer_delta_s=.1 * .05, speed_deficit_m=3 * .05,
                              observed_speed_deficit_m=3 * .05, imputed_speed_deficit_m=0.,
                              noncompletion_penalty_m=0., common_seconds=7.85, horizon_ticks=157,
                              horizon_seconds=7.85, missing_base_ticks=0, missing_trial_ticks=0)
        assert compute_fixed_horizon_burden(base, after) == dict(
            legacy, prehistory_speed_deficit_m=0., prehistory_extra_brake_s=0., prehistory_steer_delta_s=0.)

    def test_whole_common_horizon_lateral_completion_and_one_sided_costs(self):
        base, trial = self.motion(n=200, lateral=True), self.motion(159, 160, lateral=True, completed=False)
        assert trial.lateral_offset_m[-1] == -.3
        vector = compute_full_horizon_burden(base, trial, v_ref=10.)
        assert vector["C_progress"] == pytest.approx(3. / 1600)
        assert vector["C_lateral"] == .3 and vector["C_completion"] == 1.
        assert vector["horizon_seconds"] == 8. and vector["C_jerk"] == pytest.approx(40 / 159)
        reverse = compute_full_horizon_burden(trial, base)
        assert reverse["C_jerk"] == reverse["C_progress"] == reverse["C_brake"] == reverse["C_completion"] == 0.
        assert reverse["full_horizon_scalar"] == vector["C_steer"]
        assert compute_full_horizon_burden(self.motion(n=1), trial)["full_horizon_scalar"] == 0.
        with pytest.raises(ValueError):
            compute_full_horizon_burden(self.motion(n=0), trial)
        with pytest.raises(ValueError):
            compute_full_horizon_burden(base, trial, v_ref=0.)
        trial.steer[123] = float("nan")
        with pytest.raises(ValueError):
            compute_full_horizon_burden(base, trial)

    def test_continuation_anchor_late_selection_and_emergency_exclusion(self):
        def receipt(owner=None, *, action=False, emergency=False, reason="deferred", path="1", **kwargs):
            base = dict(throttle=.1, steer=0., brake=0.)
            return dict(owner_leaf=owner, node_path=path, selected_contract_id="dv0/y0.4/full" if owner else None,
                        trigger_reason=reason, emergency_active=emergency, u_base=base,
                        u_applied=dict(base, steer=.2 if action else 0., brake=1. if emergency else 0.), **kwargs)

        trace = [dict(receipt=receipt()) for _ in range(81)]
        trace[36]["receipt"] = receipt("1", action=True)
        trace[37]["receipt"] = receipt(physically_feasible=True)
        trace[38]["receipt"] = receipt("0", action=True, path="0", trigger_activate=True)
        trace[78]["receipt"] = receipt("1", emergency=True, reason="override")
        trace[79]["receipt"] = receipt("1", reason="threshold_met", j_imm=0., trigger_activate=True)
        trace[80]["receipt"] = receipt("1", action=True, reason="maneuver_owned", path="0")
        policy = "FULL_ADMISSIBLE"
        summary = summarize_continuation_execution(trace, 37, "1", policy)
        assert summary == dict(
            selected_at_anchor=False, ever_selected_by_target_leaf=True, immediate_feasible_ticks=2,
            trigger_passed_ticks=1, owned_preparation_ticks=3, applied_preparation_ticks=1,
            first_owned_divergence_tick=80, owner_applied_without_emergency=True,
            trigger_reason_counts=dict(deferred=41, override=1, threshold_met=1, maneuver_owned=1))
        only_override = summarize_continuation_execution(trace[:-1], 78, "1", policy)
        assert only_override["selected_at_anchor"] and only_override["first_owned_divergence_tick"] is None
        assert not only_override["owner_applied_without_emergency"] and only_override["applied_preparation_ticks"] == 0
        with pytest.raises(ValueError):
            summarize_continuation_execution(trace, len(trace), "1", policy)


class TestRevisionRepairs:
    firm = "FIRM_AWAY_EARLY"
    constrained = "safety_constrained_v1"

    @staticmethod
    def world(name, regime, target, losses, **extra):
        from hegel_contingency.tree_revision import CONTINUATION_BANK_V1, ContinuationWorld

        states = {p: "FEASIBLE" if p in losses else "INFEASIBLE" for p in CONTINUATION_BANK_V1}
        return ContinuationWorld(name, name.split("/")[0], "anchor", losses, frozenset(losses), {},
                                 states, regime=regime, target_loss=target, library_version="v1", **extra)

    def test_permitted_signature_alias_and_exact_twins(self):
        a = self.world("a", "E", 1., {"PASS": 0.}, features={"closing_milli": -20, "expansion_milli": 272})
        b = self.world("b", "E", 1., {"LIGHT_ZERO_FULL": 0.},
                       features={"closing_milli": -14, "expansion_milli": 284})
        forbidden = {"expansion_milli"}
        assert list(tree_revision._information_witnesses([a, b], forbidden)) == [("a", "b")]
        for other in (b, replace(b, features=dict(b.features, expansion_milli=500))):
            bundle = tree_revision.diagnose_leaf_bundle("11", [other, a], library_version="v1",
                                                   ancestor_features_by_leaf={"11": forbidden})
            diagnosis = bundle.primary_diagnosis
            assert diagnosis.conflict.joint_conflict and diagnosis.conflict.minimax_regret == inf
            assert diagnosis.residual_class == tree_revision.ResidualClass.CLASS_C_INFO_LIMIT
            assert diagnosis.info_limit_kind == "CLASS_C_DSL_ALIAS"
            assert bundle.information_limited_worlds == diagnosis.witness_world_ids == ("a", "b")
            assert not bundle.repairable_world_ids and bundle.actionable is None
        split = tree_revision.diagnose_leaf_residuals("11", [a, replace(b, features=dict(b.features, expansion_milli=500))])
        assert split.best_split.predicate == "expansion_milli>=500" and split.info_limit_kind is None
        for twins in ([a, replace(b, features=a.features)], [replace(w, twin_id="same") for w in (a, b)]):
            assert tree_revision.diagnose_leaf_residuals("11", twins).info_limit_kind == "CLASS_C_EXACT_HISTORY"

    def test_constrained_rescue_preserves_safety_and_complete_evidence(self):
        e = self.world("44/E", "E", 1., {self.firm: 0.})
        n = self.world("12/N", "N", 0., {self.firm: .0038})
        rear = self.world("12/R", "R", 0., {self.firm: 0.}, incumbent_safe=True)
        rows = [e, n, rear]
        assert tree_revision.diagnose_leaf_residuals("", rows).replacement_policy is None
        result = tree_revision.diagnose_leaf_residuals("", rows, proposal_mode=self.constrained)
        assert result.residual_class == tree_revision.ResidualClass.CLASS_A_REPLACE
        assert result.replacement_policy == self.firm
        for bad in (replace(rear, policy_safe={self.firm: False}),
                    replace(rear, policy_new_harm={self.firm: True}),
                    replace(rear, policy_safe={}),
                    replace(rear, target_loss=None),
                    replace(rear, policy_states=dict(rear.policy_states, FIRM_AWAY_EARLY="UNTESTED"))):
            veto = tree_revision.diagnose_leaf_residuals("", [e, n, bad], proposal_mode=self.constrained)
            assert veto.replacement_policy is None
        with pytest.raises(ValueError):
            tree_revision.diagnose_leaf_bundle("", rows, proposal_mode="invalid")
        with pytest.raises(ValueError):
            replace(rear, policy_new_harm={self.firm: 0})
        with pytest.raises(TypeError):
            replace(rear, policy_safe={self.firm: True}).policy_safe[self.firm] = False

    def test_constrained_bundle_binds_safety_flags_and_keeps_library_limit(self):
        limited = self.world("47/E_R", "E_R", 1., {})
        e = self.world("44/E", "E", 1., {self.firm: 0.})
        n = self.world("12/N", "N", 0., {self.firm: .0038})
        bundle = tree_revision.diagnose_leaf_bundle("", [limited, e, n], proposal_mode=self.constrained)
        assert bundle.library_limited_worlds == ("47/E_R",)
        assert bundle.actionable.replacement_policy == self.firm
        blocked = tree_revision.diagnose_leaf_bundle(
            "", [limited, e, replace(n, policy_new_harm={self.firm: True})], proposal_mode=self.constrained)
        assert blocked.actionable is None and blocked.all_worlds_digest != bundle.all_worlds_digest

    def test_family_balance_tail_and_complexity_tiebreak(self):
        from hegel_contingency.tree_revision import diagnose_leaf_residuals

        def select(rows):
            return diagnose_leaf_residuals("", rows, proposal_mode=self.constrained).replacement_policy

        # Five variants of one physical family can only supply one rescue vote.
        rescues = [self.world(str(i), "E_R", 1., {"PASS": 0., self.firm: 0.},
                              family_id="repeat" if i < 5 else str(i),
                              policy_safe={"PASS": i < 5, self.firm: i >= 5}) for i in range(7)]
        assert select(rescues) == self.firm
        nominal = [self.world(str(i), "N", .5, {"PASS": .1, self.firm: .3},
                              family_id="repeat") for i in range(5)]
        other = self.world("other", "N", .5, {"PASS": .7, self.firm: .3})
        assert select([*nominal, other]) == self.firm
        tail = [self.world("a", "N", .25, {"PASS": .375, self.firm: .1875}),
                self.world("b", "R", .25, {"PASS": 0., self.firm: .1875})]
        assert select(tail) == self.firm
        assert select([self.world("a", "E", 1., {"PASS": 0., self.firm: 0.})]) == "PASS"
        assert select([self.world("a", "R", .25, {"PASS": .25 - 1e-13})]) is None
