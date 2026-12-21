from dataclasses import FrozenInstanceError, replace
from hashlib import sha256
import unittest

from hegel_contingency.contracts import Command, Observation, Packet, first_applied_divergence
from hegel_contingency.receipts import (
    CommandReceipt, ContingencyExecutor, EpisodeCouplingOutcome, EvaluationRecorder,
    PlannerAdapter, TickReceipt, analyze_applied_divergence, canonical_digest,
    verify_disabled_noop,
)


COAST = Command(0., 0., 0.)
BRAKE = Command(0., 0., .5)
TURN = Command(0., .4, 0.)
MEMORY = canonical_digest({"last": [0., 0., 0.]})


def tick(i, applied=COAST, *, proposed=COAST, selected=COAST, reason="base_pass_through",
         guard="ACTIVE"):
    receipt = CommandReceipt.create(COAST, proposed, selected, applied, reason, guard)
    return TickReceipt(Observation(i, ()), receipt, MEMORY)


class ReceiptTests(unittest.TestCase):
    def test_digest_encoding_and_replay(self):
        self.assertEqual(canonical_digest({"z": -0., "a": True}),
                         sha256(b'{"a":true,"z":["float64","-0x0.0p+0"]}').hexdigest())
        self.assertNotEqual(canonical_digest(-0.), canonical_digest(0.))
        self.assertNotEqual(canonical_digest(-0.), canonical_digest(["float64", "-0x0.0p+0"]))
        state = {"masks": [True, False], "posterior": {"p": .125}, "memory": MEMORY}
        receipt = CommandReceipt.create(COAST, TURN, BRAKE, COAST, "physical_fallback",
                                        "GRAY", causal_state=state)
        receipt.verify_trace(causal_state=dict(reversed(state.items())))
        state["posterior"]["p"] = .5
        with self.assertRaises(AssertionError):
            receipt.verify_trace(causal_state=state)
        for bad in (float("nan"), float("inf"), -float("inf")):
            with self.assertRaises(ValueError):
                canonical_digest({"feature": bad})
        with self.assertRaises(TypeError):
            canonical_digest({1: False})

    def test_digest_binds_all_four_commands_and_arbitration(self):
        receipt = tick(0).receipt
        for key in ("u_base", "u_proposed", "u_selected", "u_applied"):
            for change in (TURN, replace(COAST, steer=-0.), replace(COAST, reverse=True)):
                with self.subTest(key=key, change=change), self.assertRaises(AssertionError):
                    replace(receipt, **{key: change}).verify_trace()
        for change in (dict(guard_state="OUT"), dict(arbitration_reason="recovery_handoff")):
            with self.assertRaises(AssertionError):
                replace(receipt, **change).verify_trace()

    def test_invalid_records(self):
        row = tick(0)
        with self.assertRaises(FrozenInstanceError):
            row.receipt.guard_state = "OUT"
        for invalid in ("", "g" * 64, "0" * 63, "0" * 65):
            with self.assertRaises(ValueError):
                replace(row.receipt, trace_digest=invalid)
            with self.assertRaises(ValueError):
                replace(row, controller_memory_digest=invalid)
        with self.assertRaises(ValueError):
            replace(row.receipt, guard_state="UNKNOWN")
        with self.assertRaises(ValueError):
            replace(row.receipt, arbitration_reason=" ")
        with self.assertRaises(TypeError):
            replace(row.receipt, u_applied=None)
        with self.assertRaises(TypeError):
            replace(row, observation=None)
        with self.assertRaises(ValueError):
            EpisodeCouplingOutcome(False, True, 1, 1, "ambiguous")
        with self.assertRaises(ValueError):
            EpisodeCouplingOutcome(False, False, None, 0, "")

    def test_only_first_applied_command_counts(self):
        base = [tick(i) for i in range(3)]
        ignored = tick(0, proposed=TURN, selected=BRAKE, reason="contingency_override")
        result = analyze_applied_divergence(base[:1], [ignored])
        self.assertTrue(result.coupled_through_divergence)
        self.assertFalse(result.diverged)
        self.assertIsNone(result.first_divergence_tick)
        for reason in ("base_pass_through", "physical_fallback", "recovery_handoff"):
            candidate = [ignored, tick(1, BRAKE, reason=reason), tick(99)]
            result = analyze_applied_divergence(base, candidate)
            self.assertTrue(result.coupled_through_divergence)
            self.assertTrue(result.diverged)
            self.assertEqual(result.first_divergence_tick, 1)
            self.assertIsNone(result.coupling_failure_tick)
            self.assertEqual(first_applied_divergence([r.as_tick() for r in base],
                                                      [r.as_tick() for r in candidate]), 1)
            self.assertEqual(analyze_applied_divergence(base, candidate[:2]), result)

    def test_coupling_failures_are_observable_even_at_command_change(self):
        a, b = tick(0), tick(1)
        other = Observation(1, (Packet("rear", 0, 1, "a" * 64),))
        for candidate in ([a, replace(tick(1, BRAKE), observation=other)], [a, tick(2)], [a]):
            result = analyze_applied_divergence([a, b], candidate)
            self.assertFalse(result.coupled_through_divergence)
            self.assertFalse(result.diverged)
            self.assertEqual(result.coupling_failure_tick, 1)
            self.assertIsNone(result.first_divergence_tick)
        self.assertEqual(analyze_applied_divergence([], [a]).coupling_failure_tick, 0)
        with self.assertRaises(ValueError):
            analyze_applied_divergence([], [])

    def test_disabled_replay_checks_each_tick_including_next_memory(self):
        base = [tick(0), tick(1)]
        bypass = tick(0, reason="disabled_bypass", guard="BYPASSED")
        verify_disabled_noop(base, [bypass, base[1]])
        for change in (tick(2), tick(0, BRAKE), tick(0, replace(COAST, steer=-0.)),
                       replace(bypass, controller_memory_digest="f" * 64)):
            with self.assertRaises(AssertionError):
                verify_disabled_noop(base, [change, base[1]])
        with self.assertRaises(AssertionError):
            verify_disabled_noop(base, [bypass])

    def test_protocols_separate_world_truth_and_applied_feedback(self):
        class Planner:
            def reset(self, episode_id):
                self.last = COAST

            def propose(self, observation):
                return self.last

            def apply_feedback(self, applied_control):
                self.last = applied_control

        class Executor:
            def evaluate(self, observation, base_plan):
                return CommandReceipt.create(base_plan, TURN, TURN, BRAKE,
                                             "physical_fallback", "ACTIVE")

            def advance(self, applied_control):
                self.last = applied_control

        planner, executor = Planner(), Executor()
        self.assertIsInstance(planner, PlannerAdapter)
        self.assertIsInstance(executor, ContingencyExecutor)
        self.assertNotIsInstance(planner, EvaluationRecorder)
        self.assertNotIsInstance(executor, EvaluationRecorder)
        planner.reset("episode")
        obs = Observation(0, ())
        receipt = executor.evaluate(obs, planner.propose(obs))
        planner.apply_feedback(receipt.u_applied)
        executor.advance(receipt.u_applied)
        self.assertEqual(planner.propose(Observation(1, ())), BRAKE)
        self.assertEqual(executor.last, BRAKE)


if __name__ == "__main__":
    unittest.main()
