from dataclasses import replace
from hashlib import sha256
from math import comb, fsum, nan, sqrt
import unittest
from unittest.mock import patch

from hegel_contingency import _ed25519_v3 as ed, certification as cert, overlay_v4, tree_promotion
from hegel_contingency.canonical import canonical_digest
from hegel_contingency.certification import (
    REGIMES, PairedEpisodeOutcome, PolicyRegistry, certify_composed_policy,
    clopper_pearson_lower, clopper_pearson_upper, exposure_factorized_harm_bound,
)
from hegel_contingency.contracts import Command, Observation
from hegel_contingency.receipts import (
    CommandReceipt, EpisodeCouplingOutcome, TickReceipt, analyze_applied_divergence, build_direct_edge_evidence_v4,
)
from hegel_contingency.seal import PARTS, PolicySeal


class BinomialTests(unittest.TestCase):
    def test_edges_and_zero_harm_family_sizes(self):
        for c in (.95, .975):
            self.assertEqual(clopper_pearson_upper(0, 0, c), 1.)
            self.assertEqual(clopper_pearson_lower(0, 0, c), 0.)
            self.assertEqual(clopper_pearson_upper(60, 60, c), 1.)
            self.assertEqual(clopper_pearson_lower(0, 60, c), 0.)
            self.assertAlmostEqual(clopper_pearson_lower(60, 60, c), (1 - c) ** (1 / 60))
            self.assertAlmostEqual(clopper_pearson_upper(0, 60, c), 1 - (1 - c) ** (1 / 60))
        self.assertGreater(clopper_pearson_upper(0, 298), .01)
        self.assertLess(clopper_pearson_upper(0, 299), .01)

    def test_inversion_by_direct_binomial_sums(self):
        for n in (2, 5, 23, 40):
            for k in range(1, n):
                for confidence in (.25, .9, .95, .975, 1 - .05 / 3):
                    u = clopper_pearson_upper(k, n, confidence)
                    l = clopper_pearson_lower(k, n, confidence)
                    left = fsum(comb(n, i) * u**i * (1-u)**(n-i) for i in range(k+1))
                    right = fsum(comb(n, i) * l**i * (1-l)**(n-i) for i in range(k, n+1))
                    self.assertAlmostEqual(left, 1 - confidence, delta=1e-12)
                    self.assertAlmostEqual(right, 1 - confidence, delta=1e-12)

    def test_extreme_tails_and_large_counts(self):
        self.assertAlmostEqual(clopper_pearson_upper(99, 100, 1e-12), (1e-12)**.01, delta=1e-12)
        self.assertAlmostEqual(clopper_pearson_upper(4999, 9999, .5), .5, delta=1e-12)
        self.assertLess(clopper_pearson_upper(12, 50000, .95),
                        clopper_pearson_upper(12, 50000, .975))

    def test_invalid_counts_and_confidence(self):
        for bound in (clopper_pearson_lower, clopper_pearson_upper):
            for args in ((-1, 2), (1, 0), (2, 1), (1., 2), (0, True), (False, 2),
                         (1, 1, 0), (0, 0, 1.), (0, 1, nan)):
                with self.assertRaises(ValueError):
                    bound(*args)


class ExposureTests(unittest.TestCase):
    def test_two_term_bonferroni(self):
        b = exposure_factorized_harm_bound(500, 20, 2, 0, coupling_guaranteed_by_design=True)
        self.assertEqual(b.term_confidence, .975)
        self.assertAlmostEqual(b.ucb_A, clopper_pearson_upper(20, 500, .975))
        self.assertAlmostEqual(b.ucb_H_given_A, clopper_pearson_upper(2, 20, .975))
        self.assertEqual(b.ucb_coupling_failure, 0.)
        self.assertEqual(b.ucb_harm, b.ucb_A * b.ucb_H_given_A)
        self.assertFalse(b.conditional_harm_unknown)

    def test_structural_guarantee_requires_explicit_consistent_evidence(self):
        with self.assertRaisesRegex(
                ValueError, "observed coupling failure contradicts structural coupling guarantee"):
            exposure_factorized_harm_bound(60, 59, 0, 1, coupling_guaranteed_by_design=True)
        with self.assertRaises(ValueError):
            exposure_factorized_harm_bound(60, 60, 0, 0, coupling_guaranteed_by_design="False")

    def test_three_terms_and_failure_denominator(self):
        b = exposure_factorized_harm_bound(500, 20, 2, 7, joint_confidence=.97)
        self.assertEqual(b.term_confidence, .99)
        product = clopper_pearson_upper(20, 500, .99) * clopper_pearson_upper(2, 20, .99)
        self.assertAlmostEqual(b.ucb_coupling_failure, clopper_pearson_upper(7, 500, .99))
        self.assertAlmostEqual(b.ucb_harm, product + b.ucb_coupling_failure)
        self.assertEqual(exposure_factorized_harm_bound(3, 1, 1, 2).ucb_harm, 1.)

    def test_unknown_conditional_risk_and_incoherent_counts(self):
        for n in (0, 500):
            b = exposure_factorized_harm_bound(n, 0, 0, 0)
            self.assertTrue(b.conditional_harm_unknown)
            self.assertEqual(b.ucb_H_given_A, 1.)
            self.assertEqual(b.ucb_coupling_failure, b.ucb_A)
            self.assertEqual(b.ucb_harm, min(1., 2 * b.ucb_A))
            self.assertGreater(b.ucb_harm, 0.)
        for args in ((5, 1, 2, 0), (5, 3, 1, 3), (0, 0, 0, -1), (3, 1., 0, 0), (0, 0, 0, 0, 1.)):
            with self.assertRaises(ValueError):
                exposure_factorized_harm_bound(*args)


def tick(time, applied):
    coast = Command(0, 0, 0)
    receipt = CommandReceipt.create(coast, coast, coast, applied, "physical_fallback", "ACTIVE")
    return TickReceipt(Observation(time, ()), receipt, "0" * 64)


BASE = [tick(0, Command(0, 0, 0))]
EXPOSED = analyze_applied_divergence(BASE, [tick(0, Command(0, 0, 1))])
FAILED = analyze_applied_divergence(BASE, [tick(1, Command(0, 0, 1))])
UNEXPOSED = analyze_applied_divergence(BASE, BASE)
SEAL = PolicySeal("S", "1" * 40, tuple((k, sha256(k.encode()).hexdigest()) for k in PARTS))
LIMITS = dict.fromkeys(REGIMES, .05)


def panel(n=60):
    """One extreme rescue and four unchanged pairs per independent family."""
    return [PairedEpisodeOutcome(f"{r}-{i}", f"root-{i}", r, r != "E", True, r == "E",
                                 EXPOSED if r == "E" else UNEXPOSED)
            for r in REGIMES for i in range(n)]


def confirm(rows, seal=SEAL, limits=LIMITS, **kwargs):
    return certify_composed_policy(seal, rows, delta_by_regime=limits, **kwargs)


class ConfirmationTests(unittest.TestCase):
    def test_zero_observed_failures_still_cost_a_third_bonferroni_term(self):
        rows = panel(60)
        default = confirm(rows, max_exposure_harm=.10)
        guaranteed = confirm(rows, max_exposure_harm=.10, coupling_guaranteed_by_design=True)
        self.assertEqual(default.failed_gates, ("exposure_harm_ucb",))
        self.assertTrue(guaranteed.approved, guaranteed.failed_gates)
        b = default.exposure_bound
        self.assertEqual(b, exposure_factorized_harm_bound(60, 60, 0, 0))
        self.assertAlmostEqual(b.term_confidence, 1 - .05 / 3)
        self.assertAlmostEqual(b.ucb_coupling_failure, 1 - (.05 / 3)**(1 / 60))
        self.assertAlmostEqual(b.ucb_harm, .131925718)
        self.assertEqual(guaranteed.exposure_bound.ucb_coupling_failure, 0.)
        self.assertAlmostEqual(guaranteed.exposure_bound.ucb_harm, .059629492)
        rows[0] = replace(rows[0], coupling=FAILED)
        contradicted = confirm(rows, coupling_guaranteed_by_design=True)
        self.assertFalse(contradicted.approved)
        self.assertIn("uncoupled_pairs", contradicted.failed_gates)
        self.assertEqual(contradicted.exposure_bound, exposure_factorized_harm_bound(60, 59, 0, 1))

    def test_complete_paired_panel(self):
        result = confirm(panel())
        self.assertTrue(result.approved, result.failed_gates)
        self.assertEqual(result.policy_digest, SEAL.digest())
        self.assertEqual(result.b5_retention, 1.)
        self.assertEqual(tuple(result.regime_reports), ("E", "N", "R", "E_R", "T"))
        self.assertEqual(result.exposure_bound, exposure_factorized_harm_bound(60, 60, 0, 0))
        for r, report in result.regime_reports.items():
            self.assertEqual((report.n_episodes, report.n_roots), (60, 60))
            self.assertEqual(report.delta_m, float(r == "E"))
            self.assertEqual(report.cluster_se, 0.)
            self.assertLess(report.delta_lower, report.delta_m)
            self.assertEqual(report.protected_harm_count, 0)
            self.assertAlmostEqual(report.harm_ucb, clopper_pearson_upper(0, 60))
        self.assertGreater(result.regime_reports["E"].delta_lower, 0)
        self.assertIn("T:harm_ucb", confirm(panel(), confidence=.975).failed_gates)

    def test_root_means_and_cluster_se(self):
        win, other = panel(2)[:2]
        loss = replace(win, episode_id="loss", parent_safe=True, candidate_safe=False,
                       b5_rescued=False)
        neutral = replace(win, episode_id="neutral", candidate_safe=False)
        report = confirm([win, loss, neutral, other]).regime_reports["E"]
        self.assertEqual((report.n_episodes, report.n_roots), (4, 2))
        self.assertEqual(report.newly_protected, {"E-0", "E-1"})
        self.assertEqual(report.newly_lost, {"loss"})
        self.assertEqual(report.delta_m, .5)  # family means are zero and one
        self.assertAlmostEqual(report.cluster_se, .5)
        self.assertEqual((report.delta_lower, report.delta_upper), (-1., 1.))
        self.assertAlmostEqual(report.harm_ucb, sqrt(.95))

    def test_dependent_repetitions_cannot_buy_confirmation(self):
        rows = [replace(e, root_id="one-root") if e.regime == "R" else e for e in panel()]
        result = confirm(rows)
        r = result.regime_reports["R"]
        self.assertIn("R:harm_ucb", result.failed_gates)
        self.assertEqual((r.n_roots, r.cluster_se, r.harm_ucb), (1, None, .95))
        self.assertIn("E:superiority", confirm(panel(5)).failed_gates)

    def test_exact_protected_harm_veto_including_dual_failure(self):
        rows = panel()
        loss = replace(rows[-1], candidate_safe=False, coupling=EXPOSED)
        dual = replace(loss, episode_id="dual", parent_safe=False, protected_harm=True)
        result = confirm(rows[:-1] + [loss, dual], limits=dict(LIMITS, T=.2))
        self.assertEqual(result.failed_gates, ("T:observed_harm",))
        report = result.regime_reports["T"]
        self.assertEqual((report.protected_harm_count, report.harmed_roots), (2, 1))
        self.assertEqual(report.newly_lost, {loss.episode_id})
        self.assertAlmostEqual(report.harm_ucb, clopper_pearson_upper(1, 60))
        self.assertEqual(result.exposure_bound.n_exposed_harm, 1)

    def test_whole_root_coupling_failure_and_exposure_budget(self):
        rows = panel()
        rows[-1] = replace(rows[-1], coupling=FAILED, candidate_safe=False)
        result = confirm(rows)
        self.assertEqual(result.exposure_bound, exposure_factorized_harm_bound(60, 59, 0, 1))
        self.assertIn("T:observed_harm", result.failed_gates)
        self.assertEqual(result.regime_reports["T"].delta_m, -1 / 60)
        self.assertEqual(result.regime_reports["T"].newly_lost, {rows[-1].episode_id})
        # Failures on another regime of an exposed family still count once.
        broken = [replace(e, coupling=FAILED) if e.regime == "N" and e.root_id != "root-0"
                  else e for e in panel()]
        result = confirm(broken)
        self.assertEqual(result.exposure_bound.n_coupling_failures, 59)
        self.assertEqual(result.failed_gates, ("exposure_harm_ucb", "uncoupled_pairs"))
        self.assertIn("exposure_harm_ucb", confirm(panel(), max_exposure_harm=.05).failed_gates)

    def test_anti_abstention_boundary_and_missing_reference(self):
        rows = panel()
        for i in range(18):
            rows[i] = replace(rows[i], candidate_safe=False, coupling=UNEXPOSED)
        result = confirm(rows)
        self.assertEqual(result.b5_retention, .70)
        self.assertTrue(result.approved, result.failed_gates)
        self.assertIn("b5_retention", confirm(rows, min_b5_retention=.71).failed_gates)
        rows[18] = replace(rows[18], candidate_safe=False)
        self.assertIn("b5_retention", confirm(rows).failed_gates)
        inert = [replace(e, candidate_safe=e.parent_safe, coupling=UNEXPOSED) for e in rows]
        result = confirm(inert)
        self.assertEqual(result.b5_retention, 0.)
        self.assertIn("no_coupled_exposure", result.failed_gates)
        self.assertIn("b5_retention", result.failed_gates)
        absent = [replace(e, b5_rescued=False) for e in rows]
        self.assertIn("no_b5_rescues", confirm(absent).failed_gates)

    def test_regime_retention_cannot_be_masked_by_extreme_wins(self):
        rows = panel()
        # The candidate's two tail rescues are disjoint from B5's three.
        for i in range(5):
            rows[-1-i] = replace(rows[-1-i], parent_safe=False, candidate_safe=i < 2,
                                 b5_rescued=i >= 2, coupling=EXPOSED)
        result = confirm(rows)
        self.assertEqual(result.b5_retention, 60 / 63)
        tail = result.regime_reports["T"]
        self.assertEqual(tail.candidate_rescues, 2)
        self.assertEqual(tail.b5_rescue_retention, 0.)
        self.assertEqual(result.failed_gates, ("T:b5_retention",))

    def test_thirty_disjoint_rescues_retain_none_and_cannot_lower_floor(self):
        rows = panel(60)
        for i in range(60):
            rows[i] = replace(rows[i], candidate_safe=i >= 30, b5_rescued=i < 30)
        result = confirm(rows)
        extreme = result.regime_reports["E"]
        self.assertEqual((extreme.candidate_rescues, extreme.b5_rescues), (30, 30))
        self.assertEqual(extreme.retained_b5_rescues, 0)
        self.assertEqual(extreme.b5_rescue_retention, 0.)
        self.assertEqual(result.b5_retention, 0.)
        self.assertFalse(result.approved)
        self.assertEqual(result.failed_gates, ("E:b5_retention", "b5_retention"))
        for threshold in (.65, .699999, 1.01):
            with self.assertRaises(ValueError):
                confirm(rows, min_b5_retention=threshold)

    def test_uncoupled_nineteenth_win_cannot_flip_superiority(self):
        rows = panel(60)
        for i in range(19, 60):
            rows[i] = replace(rows[i], candidate_safe=False, b5_rescued=False)
        verified = confirm(rows)
        self.assertTrue(verified.approved, verified.failed_gates)
        self.assertAlmostEqual(verified.regime_reports["E"].delta_lower, .000664, places=6)
        rows[18] = replace(rows[18], coupling=FAILED)
        result = confirm(rows)
        extreme = result.regime_reports["E"]
        self.assertEqual((extreme.n_episodes, extreme.n_roots), (60, 60))
        self.assertEqual(extreme.delta_m, 18 / 60)
        self.assertAlmostEqual(extreme.delta_lower, -.016003, places=6)
        self.assertNotIn(rows[18].episode_id, extreme.newly_protected)
        self.assertFalse(result.approved)
        self.assertEqual(result.failed_gates, ("E:superiority", "uncoupled_pairs"))

    def test_protected_harm_blocks_both_superiority_and_rescue_credit(self):
        rows = panel()
        rows[0] = replace(rows[0], protected_harm=True)
        extreme = confirm(rows).regime_reports["E"]
        self.assertEqual(extreme.protected_harm_count, 1)
        self.assertEqual(extreme.delta_m, 59 / 60)
        self.assertEqual(extreme.b5_rescue_retention, 59 / 60)

    def test_coupling_failures_never_earn_rescue_credit(self):
        rows = panel()
        rows[0] = replace(rows[0], coupling=FAILED)
        result = confirm(rows)
        self.assertEqual(result.regime_reports["E"].candidate_rescues, 59)
        self.assertEqual(result.b5_retention, 59 / 60)
        self.assertAlmostEqual(result.exposure_bound.term_confidence, 1 - .05 / 3)

    def test_incomplete_regimes_leakage_and_invalid_evidence(self):
        rows = panel()
        missing = confirm([e for e in rows if e.regime != "E_R"])
        self.assertIn("E_R:missing", missing.failed_gates)
        self.assertIsNone(missing.regime_reports["E_R"].delta_m)
        self.assertFalse(confirm([]).approved)
        with self.assertRaises(ValueError):
            confirm(rows, discovery_roots={"root-5"})
        with self.assertRaises(ValueError):
            confirm(rows + [rows[0]])
        with self.assertRaises(ValueError):
            confirm(rows, limits={"N": .05})
        for change in (dict(regime="other"), dict(coupling=UNEXPOSED), dict(root_id=""),
                       dict(candidate_safe=None), dict(parent_safe=True)):
            with self.assertRaises(ValueError):
                replace(rows[0], **change)


def revision(component):
    parts = dict(SEAL.components)
    parts[component] = "f" * 64
    return replace(SEAL, components=tuple(parts.items()))


class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.registry = PolicyRegistry()
        self.parent = self.registry.register(SEAL)

    def test_historical_v41_summary_cannot_certify_prospective_seal(self):
        # The permissive historical limits approve ten families without a
        # prospective design, raw matrix, producer inventory or signature.
        rows, edges = [], {name: {} for name in cert._CERT_EDGES_V4}
        for i in range(10):
            for regime in REGIMES:
                episode, failure = f"{i}/{regime}", regime == "E"
                tick = 4 if failure else None
                pairs = {}
                for name, field in cert._CERT_EDGES_V4.items():
                    safe = not failure or name != "native_to_emergency"
                    edge = build_direct_edge_evidence_v4(
                        strict_receipt=EpisodeCouplingOutcome(True, True, 1, None, "applied_divergence", 2),
                        divergence_kind="policy_command_divergence", actuation_source_tick=1,
                        ref_first_contact_tick=tick, scenario_identity_match=True, observations_match=True,
                        earlier_scene_contact_mismatch=False, prefix_end_applied_frame=1,
                        first_mismatch_tick=1, cand_safe=safe)
                    edges[name][episode] = edge
                    pairs[field] = PairedEpisodeOutcome(
                        episode, str(i), regime, not failure, safe, failure and name == "native_to_b5",
                        edge.coupling, rescue_eligible=failure, ref_first_contact_tick=tick)
                rows.append(cert.DualReferenceEpisodeOutcome(
                    **pairs, candidate_native_rescue=failure, incremental_harm_atoms=frozenset(),
                    native_harm_atoms=frozenset(), m_native_harm_atoms=frozenset(),
                    family_uid=str(i), policy_seal_digest=self.parent))
        historical = cert.certify_incremental_overlay_policy_v4(
            SEAL, rows, direct_edges=edges, expected_episode_ids=edges["native_to_candidate"].keys(),
            delta_by_regime=dict.fromkeys(REGIMES, 1.))
        self.assertEqual(len(rows), 50)
        self.assertTrue(historical.approved, historical.failed_gates)
        self.registry.record_verdict(historical)
        self.assertEqual(self.registry.status(self.parent), "CERTIFIED")
        for version in (tree_promotion.OVERLAY_PROTOCOL_V4_2_VERSION, tree_promotion.OVERLAY_PROTOCOL_V4_3_VERSION):
            protocol = overlay_v4._protocol(version)[1]
            pins = dict(protocol_version=version, protocol_digest=protocol, registration_digest="e" * 64)
            prospective = PolicyRegistry()
            digest = prospective.register(SEAL, **pins)
            with self.assertRaises(ValueError):
                self.registry.register(SEAL, **pins)
            with self.assertRaises(ValueError):
                prospective.register(SEAL)
            with self.assertRaises(ValueError):
                prospective.register(SEAL, **dict(pins, registration_digest="a" * 64))
            with self.assertRaises(ValueError):
                prospective.register(SEAL, **dict(pins, protocol_digest=historical.protocol_digest))
            relabeled = replace(historical, protocol_digest=protocol)
            with self.assertRaises(ValueError):
                self.registry.record_verdict(relabeled)
            for approval in (historical, relabeled, confirm(panel()), relabeled.to_dict()):
                with self.assertRaisesRegex(ValueError, "signed final matrix"):
                    prospective.record_verdict(approval)
                self.assertEqual(prospective.status(digest), "REGISTERED")

    def test_matrix_registry_checks_signature_and_replay_before_release(self):
        key = bytes(range(32))
        options = dict(manifest={}, episodes=(), attempt_manifest=(), selection_lock={}, expected_lock_digest="c"*64,
                       replication_report={}, confirmation_report={})
        for version in (tree_promotion.OVERLAY_PROTOCOL_V4_2_VERSION, tree_promotion.OVERLAY_PROTOCOL_V4_3_VERSION):
            spec, protocol = overlay_v4._protocol(version)
            candidate = spec.get("candidate", overlay_v4._V)
            reg = dict(protocol_version=version, protocol_digest=protocol, candidate_policy_seal=self.parent,
                       executable_commit=SEAL.code_commit, selection_public_key=ed.ed25519_public_key_from_seed(key).hex())
            verdict = dict(approved=True, status="APPROVED", failed_gates=[],
                           protocol_digest=protocol, policy_digest=self.parent)
            result = dict(protocol_digest=protocol, status="PASSED_OVERLAY_CERTIFICATION_V4",
                          winner_name=candidate, policy_seals={candidate: self.parent}, failed_gates=[],
                          incremental_certification=verdict)
            if version == tree_promotion.OVERLAY_PROTOCOL_V4_3_VERSION:
                reg["candidate"] = candidate
                result["protocol_version"] = version
            result["registration_digest"] = canonical_digest(reg)

            def signed(**changes):
                report = dict(result, **changes)
                overlay_v4._sign_receipt(reg, report, key)
                report["certificate_digest"] = canonical_digest(report)
                return report

            # Isolate the registry from the expensive trajectory ladder. Use
            # real receipt digest, signature, replay equality and release checks.
            registry = PolicyRegistry()
            with patch.object(overlay_v4, "validate_overlay_registration_v4", return_value=reg), \
                    patch.object(overlay_v4, "_adjudicate", return_value=result) as replay:
                digest = registry.register(SEAL, registration=reg)
                forged = signed()
                forged.pop("certificate_digest")
                forged["signature"] = "0" * 128
                forged["certificate_digest"] = canonical_digest(forged)
                for bad in (forged, signed(registration_digest="a"*64)):
                    with self.assertRaises(ValueError):
                        registry.record_matrix_certificate(bad, registration=reg, **options)
                    self.assertEqual(registry.status(digest), "REGISTERED")
                # Signed stops replay faithfully and still cannot release.
                for change in (dict(status="STOP_INVALID_PANEL"),
                               dict(incremental_certification=dict(verdict, approved=False))):
                    replay.return_value = dict(result, **change)
                    with self.assertRaisesRegex(ValueError, "failed final matrix"):
                        registry.record_matrix_certificate(signed(**change), registration=reg, **options)
                    self.assertEqual(registry.status(digest), "REGISTERED")
                replay.return_value = result
                registry.record_matrix_certificate(signed(), registration=reg, **options)
                self.assertEqual(registry.status(digest), "CERTIFIED")

    def test_each_part_binds_a_distinct_uncertified_revision(self):
        self.registry.record_verdict(confirm(panel()))
        self.assertEqual(self.registry.status(self.parent), "CERTIFIED")
        children = {self.registry.register(revision(name)) for name in PARTS}
        self.assertEqual(len(children), 16)
        self.assertNotIn(self.parent, children)
        self.assertTrue(all(self.registry.status(d) == "REGISTERED" for d in children))
        self.registry.record_verdict(confirm(panel(), seal=revision("guard")))
        self.assertEqual(sum(self.registry.status(d) == "CERTIFIED" for d in children), 1)

    def test_failed_verdict_quarantines_and_invalidates_dependents(self):
        child = self.registry.register(revision("prior"), dependencies=[self.parent])
        descendant = self.registry.register(revision("features"), dependencies=[child])
        second = confirm(panel(), seal=revision("prior"))
        with self.assertRaises(ValueError):
            self.registry.record_verdict(second)
        self.registry.record_verdict(confirm(panel()))
        self.registry.record_verdict(second)
        self.registry.record_verdict(confirm(panel(), seal=revision("features")))
        self.registry.record_verdict(confirm(panel(2)))
        self.assertEqual(self.registry.status(self.registry.register(SEAL)), "QUARANTINED")
        for d in (child, descendant):
            self.assertEqual(self.registry.status(d), "INVALIDATED")
        for verdict in (second, confirm(panel())):
            with self.assertRaises(ValueError):
                self.registry.record_verdict(verdict)
        with self.assertRaises(ValueError):
            self.registry.register(revision("prior"), dependencies=[])

    def test_component_revocation_is_version_specific(self):
        old = self.registry.register(revision("arbitration"))
        fresh = self.registry.register(revision("guard"))
        self.registry.invalidate_component("guard", dict(SEAL.components)["guard"])
        for d in (self.parent, old):
            self.assertEqual(self.registry.status(d), "INVALIDATED")
        self.assertEqual(self.registry.status(fresh), "REGISTERED")
        with self.assertRaises(ValueError):
            self.registry.register(revision("recovery"))
        self.registry.invalidate(fresh)
        self.assertEqual(self.registry.status(fresh), "INVALIDATED")

    def test_unregistered_evidence_and_dependencies(self):
        with self.assertRaises(TypeError):
            self.registry.register(SEAL.digest())
        with self.assertRaises(TypeError):
            confirm(panel(), seal=SEAL.digest())
        with self.assertRaises(KeyError):
            self.registry.record_verdict(confirm(panel(), seal=revision("prior")))
        with self.assertRaises(ValueError):
            self.registry.register(revision("prior"), dependencies=["0" * 64])
        with self.assertRaises(ValueError):
            self.registry.invalidate_component("unknown", "f" * 64)
        with self.assertRaises(ValueError):
            self.registry.invalidate_component("guard", "truncated")


if __name__ == "__main__":
    unittest.main()
