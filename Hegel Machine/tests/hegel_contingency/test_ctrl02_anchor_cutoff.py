"""C10_p2 command jerk at the original preparation's 2.50 s cutoff."""
from dataclasses import replace
import unittest

from hegel_contingency import contingency_arms as arms, lattice, revision_verifier as rv
from hegel_contingency.track_s import DT

from test_ctrl02_witness import BASE, CONFIG, GAP, TICK_NS, _executor, _observation, _scene, _step


def _frame(profile, tick):
    t = (tick - 78) * DT
    return _observation(tick, GAP - profile.x(t), profile.v(t), profile.a_long(t), profile.y(t))


class TestAnchorCutoff(unittest.TestCase):
    def _replay(self, a0, dv, duration, polynomial_jerk, audited_jerk):
        executor = _executor()
        prep = executor.preparation = replace(executor.preparation, a0=a0)
        # For the second probe the speed reduction at t=1 has slope
        # 2 * Q'(2/3) / 1.5. Undoing it reconstructs zero acceleration.
        measured = -.614 if a0 < 0. else -2. * rv._slope(1. / 1.5) / 1.5
        initial = _observation(78, GAP, accel=measured)
        scene = _scene(initial)
        target = f"dv{dv:g}/y-0.15/yield"
        old = rv.RevisionOverlay(78*TICK_NS, duration, dv - 2., -.15, target, "1",
                                 horizon_s=1. + duration, override_s=2.5)
        unsafe = replace(prep, revision=old)
        p = rv.combined_profile(scene, unsafe, 1.)
        self.assertEqual(p.anchor_T == p.T, a0 < 0.)
        self.assertEqual(p.a_anchor, min(0., a0))
        self.assertAlmostEqual(max(abs(p.j_long(t)) for t in p._jerk_points), polynomial_jerk, places=3)
        before, after = (arms._command_accel(unsafe.command(_frame(p, tick), BASE, CONFIG), CONFIG)
                         for tick in (107, 108))
        self.assertAlmostEqual(abs(after - before) / DT, audited_jerk, places=3)
        limits = rv.combined_profile_extrema(p)
        self.assertFalse(limits.ok(scene.ego))
        self.assertGreaterEqual(limits.max_abs_j_long + 1.e-10, abs(after - before) / DT)

        receipt = _step(executor, initial)
        decision = executor._revision_decision
        row = next(r for r in decision.evaluations if not r.delay_s and r.target.contract_id == target)
        self.assertEqual(row.reason, "dynamics")
        self.assertIsNone(row.overlay)
        # The same cutoff applies to standard revisions without a horizon extension.
        standard = next(r for r in decision.evaluations if not r.delay_s and r.target.delta_v == 3.)
        self.assertEqual(standard.reason, "dynamics")
        self.assertTrue(decision.complete)
        self.assertFalse(decision.activate)
        self.assertIsNone(executor.preparation.revision)
        # Track the retained owner's verified STOP through the audited cutoff.
        owned = rv.combined_profile(scene, executor.preparation, 1.)
        stop = rv._Motion(owned, prep.override_s - 1., CONFIG.ego_brake_mps2)
        trace = [(receipt, decision, executor.telemetry(causal_state=True))]
        previous = arms._command_accel(receipt.u_applied, CONFIG)
        for tick in range(79, 109):
            t = (tick - 78) * DT
            accel = owned.a_long(t) if t <= stop.switch else -stop.brake
            obs = _observation(tick, GAP - stop.x(t), float(stop.v(t)), accel, owned.y(min(t, stop.switch)))
            receipt = _step(executor, obs)
            self.assertFalse(executor.revision_applied)
            current = arms._command_accel(receipt.u_applied, CONFIG)
            self.assertLessEqual(abs(current - previous) / DT, scene.ego.j_max, tick)
            previous = current
            trace.append((receipt, executor._revision_decision, executor.telemetry(causal_state=True)))
        return repr(trace).encode()

    def test_terminal_cutoff_and_mismatched_command_anchor_rejected(self):
        for case in ((-.8, 5.5, 1.5, 8.981, 16.493), (1., 6.5, 1.7, 8.990, 11.665)):
            with self.subTest(a0=case[0]):
                traces = []
                for backend in ("c99_lattice_v1", "python_reference"):
                    with lattice.use_lattice_backend(backend):
                        traces.append(self._replay(*case))
                self.assertEqual(*traces)

    def test_terminal_tick_average_combines_with_a_sub_limit_anchor(self):
        # Both polynomial jerk and the isolated 9.6 m/s³ step fit. Only
        # including the final quintic tick pushes the total above 10.
        prep = replace(_executor().preparation, a0=-.48)
        scene = _scene(_observation(78, GAP))
        overlay = rv.RevisionOverlay(78*TICK_NS, 1.5, 3.5, -.15, "dv5.5/y-0.15/yield", "1", horizon_s=2.5)
        p = rv.combined_profile(scene, prep, 1., overlay)
        self.assertAlmostEqual(rv.combined_profile_extrema(p).max_abs_j_long, 10.09293827)

    def _valid_anchor(self, side):
        executor = _executor()
        initial = _observation(78, GAP)
        if side < 0.:
            # Reflect the complete history so the same AWAY leaf owns the opposite side.
            for _, frame in executor._front_history:
                frame["visible_front_tracks"][0]["lateral_m"] *= -1.
            van = dict(initial.visible_front_tracks[0], lateral_m=-3.2)
            initial = replace(initial, visible_front_tracks=(van,))
        receipt = _step(executor, initial)
        prep = executor.preparation
        self.assertEqual(prep.revision.target_contract_id, f"dv6.5/y{-.15*side:g}/yield")
        self.assertAlmostEqual(prep.a0 / DT, 5.02)
        scene = _scene(initial)
        p = rv.combined_profile(scene, prep, 1.)
        self.assertTrue(rv.combined_profile_extrema(p).ok(scene.ego))
        commands = [prep.command(_frame(p, tick), BASE, CONFIG) for tick in range(78, 109)]
        accels = [arms._command_accel(command, CONFIG) for command in commands]
        self.assertLessEqual(max(abs(b - a) / DT for a, b in zip(accels, accels[1:])), scene.ego.j_max)
        return repr((receipt, executor._revision_decision, commands)).encode()

    def test_valid_anchor_on_both_sides_of_the_lane(self):
        traces = []
        for backend in ("c99_lattice_v1", "python_reference"):
            with lattice.use_lattice_backend(backend):
                traces.append((self._valid_anchor(1.), self._valid_anchor(-1.)))
        self.assertEqual(*traces)
