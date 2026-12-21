from dataclasses import replace
from hashlib import sha256
import unittest

from hegel_contingency.contracts import (
    Command, Decision, KnowledgeGuard, Observation, Packet, Support,
    first_applied_divergence, replay, verify_noop, verify_prefix,
)


COAST = Command(0, 0, 0)
BRAKE = Command(0, 0, .5)
F = Packet("front", 10, 20, "a" * 64)
R = Packet("rear", 5, 30, "b" * 64)
TIMES = (10, 20, 30)


def policy():
    # Fresh policy with cumulative memory of actual arrivals.
    h = sha256()

    def step(obs):
        for packet in obs.packets:
            h.update(packet.digest.encode())
        return Decision(COAST, COAST, h.hexdigest())

    return step


class ContractTests(unittest.TestCase):
    def test_arrival_clock(self):
        result = replay(policy, (R, F), TIMES)
        self.assertEqual([t.observation.packets for t in result], [(), (F,), (R,)])
        with self.assertRaises(ValueError):
            Observation(10, (F,))
        with self.assertRaises(ValueError):
            replace(F, arrival_ns=9)
        with self.assertRaises(ValueError):
            replay(policy, (F, F), TIMES)
        with self.assertRaises(ValueError):
            replay(policy, (F,), (20, 20))
        with self.assertRaises(ValueError):
            replace(F, sensor="collision")
        with self.assertRaises(ValueError):
            replace(F, digest="bad")

    def test_suffix_and_metadata(self):
        case = dict(packets=(F, R), outcome=0)
        mutation = dict(packets=(F, replace(R, digest="c" * 64)), outcome=1)

        def run(raw):
            return replay(policy, raw["packets"], TIMES)

        verify_prefix(run, case, mutation, 1)
        with self.assertRaises(ValueError):
            verify_prefix(run, case, mutation, 2)

        def leaked(raw):
            ticks = list(run(raw))
            if raw["outcome"]:
                step = replace(ticks[0].decision, trace_digest="f" * 64)
                ticks[0] = replace(ticks[0], decision=step)
            return ticks

        with self.assertRaises(AssertionError):
            verify_prefix(leaked, case, mutation, 1)

    def test_applied_divergence(self):
        base = replay(policy, (F, R), TIMES)
        verify_noop(base, replay(policy, (F, R), TIMES))
        variant = list(base)
        variant[0] = replace(base[0], decision=replace(base[0].decision, requested=BRAKE))
        self.assertIsNone(first_applied_divergence(base, variant))
        with self.assertRaises(AssertionError):
            verify_noop(base, variant)
        variant[1] = replace(base[1], decision=replace(base[1].decision, applied=BRAKE))
        variant[2] = replace(base[2], observation=Observation(30, ()))
        self.assertEqual(first_applied_divergence(base, variant), 1)
        variant[1] = base[1]
        with self.assertRaises(ValueError):
            first_applied_divergence(base, variant)
        with self.assertRaises(ValueError):
            first_applied_divergence(base, base[:2])
        with self.assertRaises(ValueError):
            Command(float("nan"), 0, 0)

    def test_local_guard(self):
        k = ("front+rear", "dart")
        support = Support(k, (0., 0.), ((1., 1.), (0., 1.)))
        g = KnowledgeGuard(("x", "y"), (support, replace(support, center=(4., 0.))))
        self.assertEqual(g.assess(k, dict(x=0., y=.6)), ("GRAY", None))
        self.assertEqual(g.assess(k, dict(x=0., y=.6), 0), ("ACTIVE", 0))
        self.assertEqual(g.assess(k, dict(x=2., y=0.), 0), ("OUT", None))
        self.assertEqual(g.assess(k, dict(x=4.8, y=0.), 0), ("GRAY", None))
        self.assertEqual(g.assess(k, dict(x=4., y=0.)), ("ACTIVE", 1))
        self.assertEqual(g.assess(("front", "dart"), dict(x=0., y=0.), 0), ("OUT", None))
        for invalid in ({}, dict(x=None), dict(x=float("nan")), dict(x=float("inf"))):
            self.assertEqual(g.assess(k, dict(invalid, y=0.), 0), ("OUT", None))
        with self.assertRaises(ValueError):
            replace(support, whitener=((1., 1.), (1., 1.)))


if __name__ == "__main__":
    unittest.main()
