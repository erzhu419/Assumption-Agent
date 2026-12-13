import unittest
from cepr_drift.service_conditional_challenge import PAIRS, fit_challenges


class ChallengeTests(unittest.TestCase):
    def test_empty_and_ties(self):
        for response in (False, True):
            for p in PAIRS:
                bank = fit_challenges([(p, (0, 1), (-1, -1), 0)], response=response)
                for reply in PAIRS:
                    d = bank['active'].execute(p, lambda route: reply)
                    self.assertEqual((d.route, d.rule, d.parent), ('local', 'parent', d.answer))

    def test_reply_must_affect_fit_and_only_one_branch_is_purchased(self):
        # Same prefix and same four-slot vote. The returned pair distinguishes outcomes.
        p = (1, -1)
        samples = [(p, (1, 1), (-1, -1), -1), (p, (1, 1), (-1, 0), 1)]
        after = fit_challenges(samples, response=True)
        before = fit_challenges(samples, response=False)
        self.assertEqual((after['active'].wins, before['active'].wins), (2, 1))
        for _, _, reply, y in samples:
            log = []
            def ask(route):
                log.append(route)
                return reply
            self.assertEqual(after['active'].execute(p, ask).answer, y)
            self.assertEqual(after['active'].execute(p, ask, block=True).answer, 1)
            self.assertEqual(log, ['external', 'external'])
        self.assertEqual(after['active'].execute(p, lambda r: (0, -1)).rule, 'parent')
        self.assertEqual(after['active'].execute((0, 0), lambda r: (0, -1)).route, 'external')

    def test_adaptive_and_static_same_evidence(self):
        rows = [((0,0), (-1,-1), (1,1), -1), ((1,0), (1,1), (-1,-1), -1)]
        for response in [False, True]:
            x = fit_challenges(rows, response=response)
            self.assertEqual([x[r].wins for r in ('local', 'external', 'shared', 'active')], [1,1,1,2])
            self.assertEqual(x, fit_challenges(reversed(rows), response=response))

    def test_invalid_never_turns_into_a_vote(self):
        x = fit_challenges([], response=True)['active']
        for bad in [(0,), (True,0), (1.,0), (0,-2), (0,0,0)]:
            with self.assertRaises(ValueError):
                x.execute(bad, lambda r: self.fail())
            with self.assertRaises(ValueError):
                x.execute((0,0), lambda r: bad)
        for bad in [False, None, 2]:
            with self.assertRaises(ValueError):
                fit_challenges([((0,0), (0,0), (0,0), bad)], response=True)
