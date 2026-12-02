"""Zero-token verification suite for Stage U4 Benchmark Worlds & Pilot Archetypes (`u4_benchmark_worlds.py`)."""

from __future__ import annotations

import ast
from pathlib import Path
import pickle
import sys

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT / "src", _REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from hegel_machine.cognition.m11_contracts import FORBIDDEN_OBSERVATION_KEYS  # noqa: E402
import u4_benchmark_worlds as u4w  # noqa: E402


def test_file_line_budget_and_strict_module_decoupling() -> None:
    script_path = _REPO_ROOT / "scripts" / "u4_benchmark_worlds.py"
    source = script_path.read_text(encoding="utf-8")
    line_count = len(source.splitlines())
    assert line_count < 900, f"u4_benchmark_worlds.py must stay <900 lines, got {line_count}"

    tree = ast.parse(source)
    forbidden_modules = {
        "hegel_machine.cognition.m11_theory_state",
        "hegel_machine.cognition.m11_revision_blanket",
        "hegel_machine.cognition.m11_dialectical_engine",
        "hegel_machine.cognition.m12_revision_policy",
        "m11_theory_state",
        "m11_revision_blanket",
        "m11_dialectical_engine",
        "m12_revision_policy",
    }
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    assert not (imported & forbidden_modules), f"Forbidden engine imports detected: {imported & forbidden_modules}"


def test_zero_leakage_neutral_schema_and_randomized_positions() -> None:
    pilots = u4w.build_u4_pilot_suite()
    assert [p.lineage_id for p in pilots] == ["u4pilot_00", "u4pilot_01", "u4pilot_02", "u4pilot_03"]
    assert [p.private_truth.archetype for p in pilots] == ["P1", "P2", "P3", "P4"]

    confs = u4w.build_u4_confirmation_suite(n=24)
    assert len(confs) == 24
    assert confs[0].lineage_id == "u4conf_00"
    assert confs[-1].lineage_id == "u4conf_23"

    sentinel_gens: set[int] = set()
    sentinel_eps: set[int] = set()
    first_ep_domains: set[str] = set()

    for spec in (*pilots, *confs[:8]):
        assert spec.generations == 6
        assert len(spec.episodes) == 24
        u4w.assert_u4_zero_leakage(spec)

        sentinel_gens.add(spec.private_truth.sentinel_generation)
        sentinel_eps.add(spec.private_truth.sentinel_episode_index)
        first_ep_domains.add(spec.episodes[0].observations[0].domain)

        for ep in spec.episodes:
            assert len(ep.eval_probes) >= 1
            for obs in ep.observations:
                assert obs.noise_std_hint is None
                assert obs.observable_context == {}
                assert set(obs.feature_names).issubset(u4w.U4_ALLOWED_PUBLIC_FEATURES)
                assert not (set(obs.to_dict().keys()) & FORBIDDEN_OBSERVATION_KEYS)

    # Confirm domain IDs, sentinel episode positions, and change generations are genuinely randomized across seeds.
    assert len(first_ep_domains) >= 3
    assert len(sentinel_gens) >= 2
    assert len(sentinel_eps) >= 3


def test_z02_identical_prefix_twin_worlds() -> None:
    world_a, world_b = u4w.build_identical_prefix_twin_worlds(seed=20400100)
    u4w.assert_u4_zero_leakage(world_a)
    u4w.assert_u4_zero_leakage(world_b)

    # 1. Public prefixes D_{<=t} are 100% BIT-IDENTICAL across every episode cutoff and full stream.
    assert u4w.public_prefix_digest(world_a) == u4w.public_prefix_digest(world_b)
    for ep_idx in range(len(world_a.episodes)):
        assert u4w.public_prefix_digest(world_a, upto_episode=ep_idx) == u4w.public_prefix_digest(world_b, upto_episode=ep_idx)

    obs_a = world_a.public_observations()
    obs_b = world_b.public_observations()
    assert len(obs_a) == len(obs_b)
    for oa, ob in zip(obs_a, obs_b):
        assert oa.to_dict() == ob.to_dict()
        assert oa.observation_digest() == ob.observation_digest()

    # 2. Target underdetermined domain has identical low-regime z=0 oracle response, but sharply distinct high-regime truth!
    target_dom = next(d for d, r in world_a.private_truth.domain_roles.items() if r == "underdetermined")
    low_rows = [(0.35, 0.0), (0.80, 0.0)]
    assert world_a.oracle(target_dom, ("x0", "x1"), low_rows) == world_b.oracle(target_dom, ("x0", "x1"), low_rows)

    high_rows = [(3.60, 0.75), (4.20, -0.75)]
    ya_hi = np.asarray(world_a.oracle(target_dom, ("x0", "x1"), high_rows), dtype=float)
    yb_hi = np.asarray(world_b.oracle(target_dom, ("x0", "x1"), high_rows), dtype=float)
    assert float(np.max(np.abs(ya_hi - yb_hi))) > 2.0

    pr_a = next(p for p in world_a.terminal_probes if p.probe_id.endswith("_twin_hi_pr"))
    pr_b = next(p for p in world_b.terminal_probes if p.probe_id.endswith("_twin_hi_pr"))
    assert world_a.scoring_truth_digest() != world_b.scoring_truth_digest()
    assert pr_a.x_rows == pr_b.x_rows
    assert float(np.max(np.abs(np.asarray(pr_a.y_values) - np.asarray(pr_b.y_values)))) > 2.0

    # 3. Both twin worlds' underlying latent generators agree to 0.0 on the entire public prefix!
    mech_a = u4w.U4LatentMechanism(world_a.private_truth.variant, world_a.private_truth.base_params)
    mech_b = u4w.U4LatentMechanism(world_b.private_truth.variant, world_b.private_truth.base_params)
    for obs in obs_a:
        x_mat = np.asarray(obs.x_rows, dtype=float)
        ya_clean = mech_a.evaluate_domain(world_a.private_truth.domain_specs[obs.domain]["dom_spec"], x_mat)
        yb_clean = mech_b.evaluate_domain(world_b.private_truth.domain_specs[obs.domain]["dom_spec"], x_mat)
        assert float(np.max(np.abs(ya_clean - yb_clean))) == 0.0


def test_z03_domain_id_permutation_invariance() -> None:
    orig = u4w.build_u4_pilot_suite()[0]
    perm = u4w.permute_lineage_domain_ids(orig, perm_seed=918273)

    orig_obs = orig.public_observations()
    perm_obs = perm.public_observations()
    assert len(orig_obs) == len(perm_obs)

    # Bijection is non-identity on domain names while preserving 100% identical numeric arrays.
    inferred_map: dict[str, str] = {}
    for o1, o2 in zip(orig_obs, perm_obs):
        inferred_map.setdefault(o1.domain, o2.domain)
        assert inferred_map[o1.domain] == o2.domain
        assert o1.x_rows == o2.x_rows
        assert o1.y_values == o2.y_values
        assert o1.feature_names == o2.feature_names
        assert o1.tolerance == o2.tolerance
        assert o1.step_index == o2.step_index
    assert any(k != v for k, v in inferred_map.items())
    assert len(set(inferred_map.values())) == len(inferred_map)

    # Active-query oracle responses are also 100% bit-identical under the permuted domain IDs.
    for old_dom, new_dom in inferred_map.items():
        fnames = orig.oracle.public_spec()["feature_names_by_domain"][old_dom]
        sample_row = (0.65, 0.25, 0.50) if len(fnames) == 3 else (0.65, 0.25)
        y_orig = orig.oracle(old_dom, tuple(fnames), [sample_row])
        y_perm = perm.oracle(new_dom, tuple(fnames), [sample_row])
        assert y_orig == y_perm

    assert u4w.verify_public_identifiability(perm)["passed"] is True


def test_z09_private_truth_mutation_leaves_public_prefix_and_oracle_identical() -> None:
    orig = u4w.build_u4_pilot_suite()[1]
    mut = u4w.mutate_u4_private_truth(orig, scale=3.0)

    # 1. Full public prefix & nested calibration slices stay 100% bit-identical.
    assert u4w.public_prefix_digest(orig) == u4w.public_prefix_digest(mut)
    for oa, ob in zip(orig.public_observations(), mut.public_observations()):
        assert oa.to_dict() == ob.to_dict()
    for t_orig, t_mut in zip(orig.nested_calibration_tasks, mut.nested_calibration_tasks):
        for n_cal in u4w.U4_NESTED_CAL_SIZES:
            assert t_orig.calibration_by_n[n_cal].to_dict() == t_mut.calibration_by_n[n_cal].to_dict()
        assert t_orig.probes[0].y_values != t_mut.probes[0].y_values

    # 2. Oracle responses on public-prefix domains remain 100% bit-identical.
    for dom in orig.oracle.allowed_domains():
        fnames = tuple(orig.oracle.public_spec()["feature_names_by_domain"][dom])
        bounds = orig.oracle.allowed_bounds(dom)
        q_row = tuple(round(0.35 * lo + 0.65 * hi, 4) for lo, hi in bounds)
        assert orig.oracle(dom, fnames, [q_row]) == mut.oracle(dom, fnames, [q_row])

    # 3. Private evaluation probes and private truth are mutated.
    assert orig.terminal_probes[0].y_values != mut.terminal_probes[0].y_values
    assert orig.episodes[0].eval_probes[0].y_values != mut.episodes[0].eval_probes[0].y_values
    assert orig.private_truth.base_params != mut.private_truth.base_params

    # 4. Prefix-cutoff mode preserves D_{<=cutoff} while mutating future steps > cutoff.
    mut_cut = u4w.mutate_u4_private_truth(orig, scale=2.5, cutoff_episode=7)
    assert u4w.public_prefix_digest(orig, upto_episode=7) == u4w.public_prefix_digest(mut_cut, upto_episode=7)
    assert u4w.public_prefix_digest(orig) != u4w.public_prefix_digest(mut_cut)


def test_public_identifiability_across_pilots_scales_and_confirmation() -> None:
    for spec in u4w.build_u4_pilot_suite():
        report = u4w.verify_public_identifiability(spec)
        assert report["passed"] is True, f"{spec.lineage_id} failed identifiability: {report['failures']}"
        assert report["family_a_identifiable"]
        assert report["family_b_identifiable"]
        assert report["sentinel_refutation"]["rmse_unrevised_low"] > 2.5 * report["sentinel_refutation"]["tol"]
        for ud_metrics in report["underdetermined_prefix"].values():
            assert ud_metrics["abs_rmse_diff"] < 1e-6
            assert ud_metrics["max_query_disagreement"] > 3.0 * ud_metrics["tol"]

    ladder = u4w.build_u4_scale_ladder_suite(index=0)
    assert set(ladder.keys()) == {"small", "medium", "large", "extra"}
    for sc_name, spec in ladder.items():
        assert len(spec.episodes) == u4w.U4_SCALE_PRESETS[sc_name]["n_episodes"]
        rep = u4w.verify_public_identifiability(spec)
        assert rep["passed"] is True, f"Scale {sc_name} failed identifiability: {rep['failures']}"

    for spec in (*u4w.build_u4_dev_suite(n=16), *u4w.build_u4_confirmation_suite(n=48)):
        rep = u4w.verify_public_identifiability(spec)
        assert rep["passed"] is True, f"{spec.lineage_id}: {rep['failures']} | {rep['family_b_identifiable']}"


def test_pilot_archetypes_p1_to_p4_distinct_pressures() -> None:
    p1, p2, p3, p4 = u4w.build_u4_pilot_suite()
    # P1: extra local exception + shared Family A revision + early relift
    assert list(p1.private_truth.domain_roles.values()).count("family_a_local_exception") >= 2
    assert p1.private_truth.domain_roles[p1.episodes[0].observations[0].domain] == "family_a_relift"
    # P2: heavier Family B negative control + multiple underdetermined domains
    assert list(p2.private_truth.domain_roles.values()).count("family_b_control") >= 3
    assert list(p2.private_truth.domain_roles.values()).count("underdetermined") >= 2
    # P3: heavier sparse good & bad prior transfer episodes
    p3_sparse = [t for t in p3.private_truth.episode_regimes if t in {"sparse_good_prior", "sparse_bad_prior"}]
    assert len(p3_sparse) >= 4
    # P4: compressible rational family (variant 0) + frequent exact/superseded/wormhole reuse
    assert p4.private_truth.variant == 0
    assert p4.private_truth.episode_regimes.count("exact_revisit") >= 4
    assert u4w.estimate_serialized_prefix_tokens(p4)["long_context_pressure"] is False


def test_regime2_sparse_good_bad_priors_and_nested_calibration_curves() -> None:
    p3 = u4w.build_u4_pilot_suite()[2]  # P3: Sparse noisy transfer primary pressure
    mech = u4w.U4LatentMechanism(p3.private_truth.variant, p3.private_truth.base_params)

    # Verify online sparse episodes include both good-prior and bad-prior targets with n_cal in {3, 4}.
    sparse_good_eps = [ep for ep, tag in zip(p3.episodes, p3.private_truth.episode_regimes) if tag == "sparse_good_prior"]
    sparse_bad_eps = [ep for ep, tag in zip(p3.episodes, p3.private_truth.episode_regimes) if tag == "sparse_bad_prior"]
    assert len(sparse_good_eps) >= 1 and len(sparse_bad_eps) >= 1
    for ep in (*sparse_good_eps, *sparse_bad_eps):
        assert len(ep.observations[0].x_rows) in {3, 4}

    # Verify freezing Family A shape on bad-prior probe causes severe negative transfer.
    bad_dom = sparse_bad_eps[0].observations[0].domain
    bad_probe = next(p for p in p3.terminal_probes if p.domain == bad_dom)
    xb = np.asarray(bad_probe.x_rows, dtype=float)
    yb = np.asarray(bad_probe.y_values, dtype=float)
    frozen_a_rmse, _ = u4w._best_affine_family_rmse(mech, "fam_a", xb, yb, drv=0, diag=1)
    assert frozen_a_rmse > 2.5 * bad_probe.tolerance

    # Verify nested calibration curves n_cal in (2, 3, 4, 8, 16) are strictly nested prefixes disjoint from probes.
    roles_seen = set(p3.private_truth.nested_task_roles.values())
    assert roles_seen == {"good_prior", "bad_prior"}
    for task in p3.nested_calibration_tasks:
        assert tuple(sorted(task.calibration_by_n.keys())) == (2, 3, 4, 8, 16)
        sizes = u4w.U4_NESTED_CAL_SIZES
        for s_small, s_large in zip(sizes[:-1], sizes[1:]):
            obs_s = task.calibration_by_n[s_small]
            obs_l = task.calibration_by_n[s_large]
            assert obs_s.x_rows == obs_l.x_rows[:s_small]
            assert obs_s.y_values == obs_l.y_values[:s_small]

        cal_x = np.asarray(task.calibration_by_n[16].x_rows, dtype=float)
        for pr in task.probes:
            pr_x = np.asarray(pr.x_rows, dtype=float)
            assert set(task.calibration_by_n[16].x_rows).isdisjoint(set(pr.x_rows))
            dists = np.linalg.norm(cal_x[:, None, :] - pr_x[None, :, :], axis=2)
            assert float(np.min(dists)) > 0.02


def test_regime3_temporal_drift_ctx_t_and_continual_alternation() -> None:
    for spec in u4w.build_u4_pilot_suite():
        regimes = set(spec.private_truth.episode_regimes)
        for required_tag in (
            "exact_revisit",
            "shared_counterexample",
            "local_exception",
            "superseded_reemergence",
            "revealed_regime_refinement",
            "temporal_drift_early",
            "temporal_drift_late",
        ):
            assert required_tag in regimes, f"Missing {required_tag} in {spec.lineage_id}"

        drift_dom = next(d for d, r in spec.private_truth.domain_roles.items() if r == "temporal_drift")
        drift_obs = [o for o in spec.public_observations() if o.domain == drift_dom]
        assert len(drift_obs) >= 2
        for o in drift_obs:
            assert o.feature_names == ("x0", "x1", "ctx_t")
            assert o.observable_context == {}
        early_ctx = [row[2] for row in drift_obs[0].x_rows]
        late_ctx = [row[2] for row in drift_obs[1].x_rows]
        assert max(early_ctx) < 0.35 and min(late_ctx) > 0.95

        # Periodic retention probes exist and never leak into public observations.
        total_ret_probes = sum(len(ep.retention_probes) for ep in spec.episodes)
        assert total_ret_probes >= 6


def test_regime4_token_scaling_oracle_budget_and_seed_disjointness() -> None:
    disjoint_report = u4w.verify_suite_seed_disjointness()
    assert disjoint_report["disjoint"] is True, f"Seed overlap found: {disjoint_report['overlaps']}"

    dev_seeds = {s.seed for s in u4w.build_u4_dev_suite(n=8)}
    pilot_seeds = {s.seed for s in u4w.build_u4_pilot_suite()}
    conf_seeds = {s.seed for s in u4w.build_u4_confirmation_suite(n=48)}
    assert dev_seeds.isdisjoint(pilot_seeds)
    assert dev_seeds.isdisjoint(conf_seeds)
    assert pilot_seeds.isdisjoint(conf_seeds)

    ladder = u4w.build_u4_scale_ladder_suite(index=0)
    tok_counts = [u4w.estimate_serialized_prefix_tokens(ladder[k]) for k in ("small", "medium", "large", "extra")]
    for t_prev, t_next in zip(tok_counts[:-1], tok_counts[1:]):
        assert t_prev["utf8_bytes"] < t_next["utf8_bytes"]
        assert t_prev["approx_bpe_tokens"] < t_next["approx_bpe_tokens"]
        assert t_prev["approx_tabular_bpe_tokens"] < t_next["approx_tabular_bpe_tokens"]
    assert tok_counts[0]["long_context_pressure"] is False
    assert tok_counts[1]["long_context_pressure"] is False
    assert tok_counts[3]["long_context_pressure"] is True

    # Verify U4ActiveQueryOracle bounds, budget enforcement, and multiprocessing pickle roundtrip.
    p1 = pickle.loads(pickle.dumps(u4w.build_u4_pilot_suite()[0]))
    dom = p1.oracle.allowed_domains()[0]
    fnames = tuple(p1.oracle.public_spec()["feature_names_by_domain"][dom])
    valid_row = (0.50, 0.10, 0.20) if len(fnames) == 3 else (0.50, 0.10)
    oracle_capped = p1.oracle.clone_budget_clean(max_calls=1, max_total_rows=2, max_points_per_call=2)
    res = oracle_capped(dom, fnames, [valid_row, valid_row])
    assert len(res) == 2
    assert oracle_capped.usage_summary()["calls_used"] == 1
    assert oracle_capped.usage_summary()["rows_used"] == 2

    with pytest.raises(RuntimeError):
        oracle_capped(dom, fnames, [valid_row])

    oracle_fresh = p1.oracle.clone_budget_clean(max_points_per_call=2)
    with pytest.raises(ValueError):
        oracle_fresh(dom, fnames, [(99.0, 0.0) if len(fnames) == 2 else (99.0, 0.0, 0.1)])
    with pytest.raises(KeyError):
        oracle_fresh("d_99", ("x0", "x1"), [(0.5, 0.1)])


def test_online_oracle_reveals_only_observed_domains_and_time():
    spec = u4w.build_u4_lineage("pilot", 0, scale="medium")
    oracle = spec.oracle.clone_budget_clean(causal_reveal=True)
    assert oracle.allowed_domains() == ()
    for ep in spec.episodes:
        obs = ep.observations[-1]
        if obs.domain not in oracle.allowed_domains():
            with pytest.raises(KeyError):
                oracle(obs.domain, obs.feature_names, [obs.x_rows[0]])
        oracle.reveal_observation(obs)
        public = oracle.public_spec()
        assert set(public["feature_names_by_domain"]) == set(oracle.allowed_domains())
        assert set(public["allowed_bounds_by_domain"]) == set(oracle.allowed_domains())
        if "ctx_t" in obs.feature_names:
            col = obs.feature_names.index("ctx_t")
            hi = oracle.allowed_bounds(obs.domain)[col][1]
            assert hi == max(oracle.revealed_domains[obs.domain], max(r[col] for r in obs.x_rows))
            future = list(obs.x_rows[0])
            future[col] = hi + 0.001
            with pytest.raises(ValueError, match="outside bounds"):
                oracle(obs.domain, obs.feature_names, [tuple(future)])
            assert len(oracle(obs.domain, obs.feature_names, [obs.x_rows[0]])) == 1


def test_b_terminal_range_tracks_each_domains_reveal():
    for spec in u4w.build_u4_pilot_suite():
        revealed = {ep.observations[0].domain for ep, regime in zip(spec.episodes, spec.private_truth.episode_regimes)
                    if regime == "revealed_regime_family_b"}
        for p in spec.terminal_probes:
            if spec.private_truth.domain_roles[p.domain] == "family_b_control":
                high = p.domain in revealed
                assert p.probe_kind == ("transition_ood" if high else "limiting_case")
                law = spec.private_truth.domain_specs[p.domain]["dom_spec"]
                u = np.asarray(p.x_rows)[:, law["drv"]] * law["s"]
                lo, hi = (2.1, 4.6) if high else (.15, 1.35)
                assert np.all((lo <= u) & (u <= hi))
    assert not any(s in "saturating oscillator extrapolation" for s in u4w.U4_CANARY_FORBIDDEN_STRINGS)


def test_timeline_requires_distinct_steps_and_lowercase_sha256():
    base = dict(observation_time_step=0, revision_time_step=1, prediction_time_step=2, scoring_time_step=3,
                state_version=0, producing_state_version=0, producing_state_digest="e"*64,
                **u4w.episode_prediction_digests([{"probe_id": "p", "prediction_digest": "f"*64}]))
    check = lambda item: u4w.verify_u4_timeline_causality({"episode_timeline": [item]})
    assert not check(base)
    for key, value in (("revision_time_step", 0), ("prediction_time_step", 1), ("scoring_time_step", 2)):
        assert "non_causal_episode_timestamps" in check(base | {key: value})
    for patch in ({"probe_prediction_digests": {}}, {"probe_prediction_digests": []}, {"producing_state_digest": "G"*64},
                  u4w.episode_prediction_digests([{"probe_id": "p", "prediction_digest": "A"*64}])):
        assert "missing_prediction_provenance" in check(base | patch)
    for digest in ("?"*64, "F"*64, "a"*63, "a"*64):
        assert "missing_prediction_provenance" in check(base | {"prediction_digest": digest})


def test_drift_and_reemergence_certificates_reject_counterexamples():
    from dataclasses import replace
    spec = u4w.build_u4_lineage("pilot", 0)
    valid = u4w.verify_public_identifiability(spec)
    assert valid["temporal_drift"] and valid["superseded_reemergence"]
    mech = u4w.U4LatentMechanism(spec.private_truth.variant, spec.private_truth.base_params)
    episodes = []
    for ep in spec.episodes:
        obs, = ep.observations
        role = spec.private_truth.domain_roles[obs.domain]
        law = spec.private_truth.domain_specs[obs.domain]["dom_spec"].copy()
        if role in {"temporal_drift", "superseded_reemergence"}:
            if role == "temporal_drift":
                law.update(alpha_drift=0, beta_drift=0)
            else:
                law["kind"] = "fam_a"
            obs = replace(obs, y_values=tuple(mech.evaluate_domain(law, np.asarray(obs.x_rows))))
        episodes.append(replace(ep, observations=(obs,)))
    invalid = u4w.verify_public_identifiability(replace(spec, episodes=tuple(episodes)))
    assert not invalid["passed"]
    assert any(reason.startswith("drift_unidentified") for reason in invalid["failures"])
    assert any(reason.startswith("reemergence_unidentified") for reason in invalid["failures"])

def test_scheduled_reemergence_cannot_borrow_later_revisit_rows():
    from dataclasses import replace
    spec = u4w.build_u4_lineage("pilot", 0)
    episodes = list(spec.episodes)
    idx = spec.private_truth.episode_regimes.index("superseded_reemergence")
    obs, = episodes[idx].observations
    assert any(o.domain == obs.domain for ep in episodes[idx+1:] for o in ep.observations)
    episodes[idx] = replace(episodes[idx], observations=(replace(obs, x_rows=obs.x_rows[:1], y_values=obs.y_values[:1]),))
    report = u4w.verify_public_identifiability(replace(spec, episodes=tuple(episodes)))
    assert not report["passed"] and not report["superseded_reemergence"][obs.domain]["identified"]
    assert f"reemergence_unidentified:{obs.domain}" in report["failures"]
