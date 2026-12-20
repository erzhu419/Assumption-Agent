"""Locked braking lookups, matched computations and interpolated band checks."""
from __future__ import annotations

import math

import numpy as np
import pytest

from hegel_drive_tm import geometry, panel_a, scenarios, verifier
from hegel_drive_tm.phase1 import chart_forward
from hegel_drive_tm.round3 import scores


@pytest.mark.parametrize("kind", range(4))
def test_all_components_share_one_batched_geometry_call(monkeypatch, kind):
    block = panel_a.fixture(kind, 1)
    eta = chart_forward.template(block, 0)
    distances = geometry.distances
    seen = []

    def observed(ego, body, peer, other):
        seen.append(ego.copy())
        return distances(ego, body, peer, other)

    monkeypatch.setattr(geometry, "distances", observed)
    calls = verifier.counts()
    score = scores.score_components(block, eta, calls)
    assert len(seen) == 1 and seen[0].shape == (3, 56, 4)
    plan = scenarios.reference(block, eta)
    ego, peer = verifier.integrate(plan, 5.5, .01, verifier.counts())[:2]
    t = np.arange(56) * .1
    u = np.clip(t - (2.1 + .8), 0., block.speed/4.)
    late = np.minimum(t, 2.1 + .8) + u - 2.*u*u/block.speed
    np.testing.assert_array_equal(seen[0][2], ego[np.rint(late*100.).astype(int)])
    expected = distances(seen[0], scenarios.EGO, peer[None, ::10], plan.bodies[1])
    # NumPy 1.23 can dispatch different SIMD kernels on separately allocated
    # arrays. Compare distances at floating-point precision, indices exactly.
    np.testing.assert_allclose([score["c"], score["g0"], score["g08"]],
                               [expected[0, 23:].min(), expected[1].min(), expected[2].min()],
                               atol=5e-15, rtol=2e-15)
    assert score["D"] == score["L"] + 2.*max(0., score["g08"] + .05)
    assert score["L"] == pytest.approx(chart_forward.stopping_loss(block, eta, verifier.counts()),
                                        rel=2e-15, abs=1e-14)
    before = len(seen)
    assert scores.legacy_score_notime(block, eta, verifier.counts()) == pytest.approx(
        chart_forward.stopping_loss(block, eta, verifier.counts()), rel=2e-15, abs=1e-14)
    assert seen[before].shape == (2, 56, 4)


@pytest.mark.parametrize("c,g0,g08,shallow,delay", [
    (-.4, .25, -.05, True, True), (-.05, .25, -.05, True, True),
    (-.05, .24999, -.05, True, False), (-.05, .25, -.04999, True, False),
    (-.40001, .25, -.05, False, False), (.1, .25, -.05, False, False)])
def test_exact_hard_bands_and_early_time_hinge(monkeypatch, c, g0, g08, shallow, delay):
    block = panel_a.fixture(1, 1)

    def synthetic_distances(*args):
        gap = np.full((3, 56), 1.)
        gap[0, 23] = c
        if c < 0:
            gap[0, 20] = -.9
        gap[1, 0] = g0
        gap[2, 0] = g08
        return gap

    monkeypatch.setattr(geometry, "distances", synthetic_distances)
    score = scores.score_components(block, scenarios.nominal(block), verifier.counts())
    assert score["in_S_band"] is shallow and score["in_D_band"] is delay
    assert score["ttc"] == (0. if c < 0 else math.inf)
    assert score["S"] == abs(c+.2) + (3. if c < 0 else 0.)


def test_fine_check_interpolates_unwrapped_heading_and_rechecks_bands(monkeypatch):
    block = panel_a.fixture(3, 1)
    plan = scenarios.reference(block, chart_forward.template(block, 2))
    integrate = verifier.integrate
    seen = []

    def wrapped(plan, duration, dt, calls):
        output = integrate(plan, duration, dt, calls)
        output[0, :, 2] = (output[0, :, 2] + .5) % (2*math.pi) - .5
        return output

    def record(paths, *args):
        seen.append(paths)
        return np.tile([[-.35], [.25], [-.1]], (1, paths.shape[1]))

    monkeypatch.setattr(verifier, "integrate", wrapped)
    monkeypatch.setattr(geometry, "distances", record)
    check = scores.fine_grid_check(block, plan, verifier.counts(),
                                   coarse=dict(in_S_band=True, in_D_band=False))
    assert seen[0].shape == (3, 551, 4)
    assert check["band_changed"] and check["in_D_band_fine"] is True
    x = integrate(plan, 5.5, .005, verifier.counts())[0]
    at = 2.34 - 2.*.24**2/block.speed
    y = [np.interp(at, np.arange(len(x))*.005, col) for col in x.T]
    np.testing.assert_allclose(seen[0][1, 234], y, rtol=0., atol=2.e-14)
    assert abs(np.diff(seen[0][1, :, 2])).max() < .1
