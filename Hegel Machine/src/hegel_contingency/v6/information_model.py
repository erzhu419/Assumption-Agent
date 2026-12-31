"""Observation clocks for candidate ego paths in the current sensor frame.

Only DEV time-to-confirmation residuals after geometric exposure are fit.
A right-censored track contributes exposure, but never an invented detection.
"""
from math import cos, isfinite, log, sin
from typing import Tuple

import numpy as np

from .curved_path import sample_path_pose_and_curvature
from .actuator_envelope import BrakingPlantEnvelope


def information_features(obs, locus, actuator_envelope=None) -> Tuple[float, ...]:
    """Dimensionless aperture, edge motion, bend, closing, range and reserve."""
    v = obs.ego.speed_mps
    d = locus.path_arc_s_m
    path = obs.native_trajectory_xy or obs.route_waypoints_local
    curvature = sample_path_pose_and_curvature(path, d)[3] if path else 0.
    plant = actuator_envelope if actuator_envelope is not None else BrakingPlantEnvelope()
    reserve = d - obs.ego.length_m/2 - locus.conflict_radius_m - .3*v - .5*v*v/plant.b_lower(v, 1.)
    return (locus.angular_width_rad, abs(locus.edge_angular_rate_radps),
            abs(curvature)*obs.ego.wheelbase_m, (locus.edge_velocity_xy[0]-v)/10.,
            d/30., reserve/15.)


def _first_crossing(t, clearance):
    """First zero from below, interpolated within each sampled interval."""
    clear = clearance >= 0.
    k = clear.argmax(axis=-1)
    before = np.maximum(k-1, 0)
    lo = np.take_along_axis(clearance, before[..., None], axis=-1)[..., 0]
    hi = np.take_along_axis(clearance, k[..., None], axis=-1)[..., 0]
    part = np.divide(-lo, hi-lo, out=np.zeros_like(lo), where=hi > lo)
    return np.where(clear.any(axis=-1), t[before] + part*(t[k]-t[before]), np.inf)


class InformationTimingModel:
    """Geometric, residual survival, fixed and seeded within-scene shuffle clocks.

    The survival model is exponential proportional hazards. The default has
    no fitted feature effects and a 100 ms residual median. Its median is
    added *after* exposure and capture/confirmation latency. Geometry that
    never resolves stays censored. Delays and the shuffle never use outcomes.
    """

    MODES = ("geometric", "survival", "fixed_delay", "shuffled")

    def __init__(self, mode="geometric", *, reveal_clearance_m=.5, confirmation_latency_s=.10,
                 fixed_delay_s=.60, seed=0):
        if mode not in self.MODES:
            raise ValueError("unknown information clock")
        if not all(isfinite(x) and x >= 0 for x in
                   (reveal_clearance_m, confirmation_latency_s, fixed_delay_s)):
            raise ValueError("invalid information timing")
        self.mode = mode
        self.reveal_clearance_m = reveal_clearance_m
        self.confirmation_latency_s = confirmation_latency_s
        self.fixed_delay_s = fixed_delay_s
        if type(seed) is not int or seed < 0:
            raise ValueError("expected a nonnegative integer shuffle seed")
        self.seed = seed
        self.coefficients = np.zeros(7)
        self.coefficients[0] = log(log(2.)/.10)

    def fit_dev(self, features, durations_s, event_observed, *, ridge=1.):
        """Fit from DEV rows (N x 6), residual exposure seconds and 0/1 events.

        Maximize sum_i event_i log(rate_i) - exposure_i rate_i, with a
        Gaussian prior on feature effects. No test data or future actor
        labels are needed. The intercept is profiled out at each Newton step.
        """
        x, t, events = (np.asarray(a, float) for a in (features, durations_s, event_observed))
        if (t.ndim != 1 or x.shape != (t.size, 6) or events.shape != t.shape
                or not all(np.isfinite(a).all() for a in (x, t, events))
                or not np.isin(events, (0., 1.)).all() or np.any(t < 0.)
                or not np.any(events) or not np.any(t) or not isfinite(ridge) or ridge <= 0.):
            raise ValueError("expected finite DEV features, exposure and observed events")
        beta = np.zeros(6)
        n = events.sum()

        def profile(b):
            logits = x @ b
            peak = logits.max()
            mass = t*np.exp(logits-peak)
            intercept = log(n/mass.sum()) - peak
            value = events @ logits + n*intercept - .5*ridge*(b @ b)
            return value, intercept, mass/mass.sum()

        for _ in range(32):
            value, _, weights = profile(beta)
            residual = x - weights @ x
            curvature = n * (residual.T * weights) @ residual + ridge*np.eye(6)
            step = np.linalg.solve(curvature, events @ residual - ridge*beta)
            if np.linalg.norm(step) < 1e-8:
                break
            scale = 1.
            while scale > 1e-7 and profile(beta + scale*step)[0] < value:
                scale *= .5
            beta += scale*step
        self.coefficients = np.r_[profile(beta)[1], beta]
        return self

    def _rate(self, features):
        z = np.asarray(features, float)
        if z.shape[-1:] != (6,) or not np.isfinite(z).all():
            raise ValueError("expected six finite features")
        return np.exp(np.clip(self.coefficients[0] + z @ self.coefficients[1:], -30., 30.))

    def survival(self, tau_s, features):
        tau = np.asarray(tau_s, float)
        if np.any(tau < 0.) or np.isnan(tau).any():
            raise ValueError("invalid exposure")
        return np.exp(-tau*self._rate(features))

    def geometric_times(self, locus, t, x, y, track=None):
        """Signed opening of the LOS segment past the moving silhouette.

        The target stays fixed in the capture frame. Reproject all four
        corners via the OBB support function as the tangent can switch.
        Cut-in intent is already visible and needs only confirmation.
        """
        if locus.hazard_class == "cut_in_vehicle":
            return np.zeros(x.shape[:-1])
        if track is None and locus.edge_xy is None:
            return np.full(x.shape[:-1], np.inf)
        ex, ey = track.center_xy if track is not None else locus.edge_xy
        vx, vy = locus.edge_velocity_xy
        dx, dy = locus.emergence_xy[0]-x, locus.emergence_xy[1]-y
        length = np.maximum(np.hypot(dx, dy), 1e-9)
        rx, ry = ex+vx*t-x, ey+vy*t-y
        along = (rx*dx + ry*dy)/length
        across = (dx*ry - dy*rx)/length
        if track is None:
            aperture, extent = locus.lateral_side*across, 0.
        else:
            c, s = cos(track.yaw_rad), sin(track.yaw_rad)
            u, v = np.abs(dx*c+dy*s)/length, np.abs(dy*c-dx*s)/length
            extent = .5*(track.length_m*u + track.width_m*v)
            aperture = np.abs(across) - .5*(track.length_m*v + track.width_m*u)
        clearance = np.maximum(aperture, np.maximum(-along, along-length)-extent)
        return _first_crossing(t, clearance-self.reveal_clearance_m)

    def estimate_bank(self, obs, locus, t, x, y, actuator_envelope=None):
        """Times in seconds, one per row of ego x,y arrays sharing time grid t."""
        lag = obs.measurement_age_s + self.confirmation_latency_s
        if self.mode == "fixed_delay":
            return np.full(x.shape[:-1], self.fixed_delay_s + lag)
        i = locus.track_index
        track = obs.tracks[i] if 0 <= i < len(obs.tracks) else None
        times = self.geometric_times(locus, t, x, y, track) + lag
        if self.mode != "geometric":
            times = times + log(2.)/self._rate(information_features(obs, locus, actuator_envelope))
        if self.mode == "shuffled":
            # Permute distinct finite clocks, preserving tied histories
            # (including repeated native continuations and duplicate rows).
            # A censored path must stay censored.
            times = np.array(times, copy=True)
            seen = np.isfinite(times)
            rng = np.random.default_rng([self.seed, obs.decision_frame])
            clocks, inverse = np.unique(times[seen], return_inverse=True)
            times[seen] = rng.permutation(clocks)[inverse]
        return times

    def estimate(self, obs, locus, ego_poses, actuator_envelope=None) -> float:
        """Scalar interface for a sequence of (t, x, y, yaw) poses."""
        poses = np.asarray(ego_poses, float)
        if (poses.ndim != 2 or not len(poses) or poses.shape[1] < 3 or not np.isfinite(poses).all()
                or poses[0, 0] < 0. or np.any(np.diff(poses[:, 0]) <= 0.)):
            raise ValueError("expected chronological ego poses")
        return float(self.estimate_bank(obs, locus, poses[:, 0], poses[:, 1], poses[:, 2],
                                        actuator_envelope))
