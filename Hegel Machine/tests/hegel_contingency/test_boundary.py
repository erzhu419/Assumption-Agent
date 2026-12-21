"""Deterministic offline regression tests. No runtime benchmarks."""
import numpy as np
import unittest
from hegel_contingency.boundary import (
    delay_frontier, displacement, interval_union, inverse_speed, minimum_rear_gap,
)


class BoundaryTests(unittest.TestCase):
    def test_inverse_273600(self):
        # 6 * 5 * 60 * 152, including exactly at braking completion.
        b, r, h = np.meshgrid([2., 3., 5., 6., 7., 9.], [0., .15, .3, .6, 1.3],
                              np.arange(1, 61) * .1, indexing="ij")
        b, r, h = (z[..., None] for z in (b, r, h))
        v = np.concatenate([np.broadcast_to(np.arange(151) * .2, b.shape[:-1] + (151,)),
                            b * np.maximum(h - r, 0)], axis=-1)
        # Independent piecewise position oracle.
        t = np.maximum(h - r, 0)
        d = np.where(v <= b * t, v * r + v**2 / (2 * b), v * h - .5 * b * t**2)
        assert d.size == 273600
        np.testing.assert_allclose(displacement(v, h, b, r), d, rtol=0, atol=1e-12)
        np.testing.assert_allclose(inverse_speed(d, h, b, r), v, rtol=0, atol=1e-12)


    def test_delayed_rear_impact(self):
        ego, rear = (13., 6., .3), (14., 5., 1.3)
        self.assertAlmostEqual(18 + displacement(13, 2, 6, .3) - displacement(14, 2, 5, 1.3), 8.555)
        gap, when = minimum_rear_gap(18, ego, rear)
        self.assertAlmostEqual(gap, -1.816666666666667)
        self.assertAlmostEqual(when, 4.1)
        assert minimum_rear_gap(24, ego, rear)[0] > 2


    def test_interior_extremum(self):
        # Faster follower brakes harder, reaches equal velocity at t=0.5.
        np.testing.assert_allclose(minimum_rear_gap(2.4, (10, 2, 0), (12, 6, 0)), (1.9, .5))
        assert minimum_rear_gap(5, (0, 1, 0), (0, 1, 0)) == (5., 0.)


    def test_disconnected(self):
        assert interval_union([(8, 10), (1, 3), (3, 5), (2, 4)]) == ((1., 5.), (8., 10.))
        assert interval_union([]) == ()
        with self.assertRaises(ValueError):
            interval_union([(2, 1)])


    def test_last_option(self):
        all_now = {"x": ("a", .9), "y": ("a", .3), "z": ("b", .5)}
        # Losing x changes best utility even though both contracts remain available.
        loss, a, b = delay_frontier(["a", "b"], all_now, {"y": ("a", .3), "z": ("b", .5)},
                                    [0., .5, .9, 1.])
        self.assertAlmostEqual(loss, .4)
        np.testing.assert_array_equal(a, [1., 1., .5, 0.])
        np.testing.assert_array_equal(b, [1., .5, 0., 0.])
        assert delay_frontier(["a", "b"], all_now, {"x": ("a", .9)})[0] == 0
        for bad in ({"w": ("a", .9)}, {"x": ("a", .8)}):
            with self.assertRaises(ValueError):
                delay_frontier(["a", "b"], all_now, bad)


    def test_bad_inverse(self):
        for args in [(1, 0, 3, 0), (-1, 1, 3, 0), (1, 1, 0, 0),
                     (1, 1, 3, -.1), (np.nan, 1, 3, 0)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                inverse_speed(*args)
