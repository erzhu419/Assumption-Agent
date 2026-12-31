"""Piecewise-linear arc-length retiming in CARLA or VAD ego coordinates."""

from dataclasses import dataclass
from math import isfinite

import numpy as np


@dataclass(frozen=True)
class PreventiveContract:
    """Quintic speed reduction (m/s) and rightward offset (m)."""

    delta_v: float
    lateral: float = 0.0
    duration_fraction: float = 1.0
    contract_id: str = "a_preventive"

    def __post_init__(self):
        if (not all(isfinite(x) for x in (self.delta_v, self.lateral, self.duration_fraction))
                or self.delta_v < 0 or not 0 < self.duration_fraction <= 1
                or not isinstance(self.contract_id, str) or not self.contract_id.strip()):
            raise ValueError("invalid preventive contract")


def _real_array(value):
    a = np.asarray(value)
    if a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError("expected finite real data")
    return a


def _path(waypoints_xy, frame):
    wp = _real_array(waypoints_xy)
    if wp.ndim != 2 or wp.shape[1] != 2 or not len(wp):
        raise ValueError("expected nonempty (K, 2) path")
    if frame not in ("carla", "vad"):
        raise ValueError("unknown coordinate frame")
    return wp if frame == "carla" else wp[:, ::-1]


def _profile(value, count):
    p = _real_array(value).astype(float, copy=False)
    if p.ndim and p.shape != (count,):
        raise ValueError("expected scalar or one value per future waypoint")
    return p


def _segments(points):
    path = np.empty((len(points) + 1, 2))
    path[0] = 0.
    path[1:] = points
    steps = np.diff(path, axis=0)
    lengths = np.hypot(steps[:, 0], steps[:, 1])
    return path, steps, lengths


def _sample(path, steps, lengths, s):
    # Repeated vertices still consume time when retiming. Collapse them only
    # for spatial interpolation, so a pause never produces a zero denominator.
    moving = lengths > 0
    if not moving.any():
        zero = np.zeros_like(s, dtype=float)
        return zero, zero, zero, None
    tangents = steps[moving]
    knots = np.cumsum(lengths[moving])
    vertices = path[np.r_[True, moving]]
    arc = np.r_[0., knots]
    x = np.interp(s, arc, vertices[:, 0])
    y = np.interp(s, arc, vertices[:, 1])
    headings = np.arctan2(tangents[:, 1], tangents[:, 0])
    index = np.minimum(np.searchsorted(knots, s, side="right"), len(knots) - 1)
    return x, y, headings[index], (headings, arc)


def retime_polyline_arclength(waypoints_xy, delta_v_profile_or_scalar=0.0,
                              lateral_offset_profile_or_scalar=0.0, dt_wp=0.5, *,
                              v_cap=None, frame="carla", include_origin=None):
    """Return waypoints in the input shape and axes, preserving the original path.

    CARLA pairs are (forward, right), VAD pairs are (right, forward). Supply
    frame="vad" for right-positive VAD offsets. By default a leading (0, 0)
    is the fixed origin. Use include_origin=False for a first *future* point
    at rest. Profiles always have one value per future segment.

    A scalar or vector specifies uniform m/s loss within each interval. A
    PreventiveContract (also accepts the legacy contract by attributes)
    integrates a smooth ramp exactly. An optional v_cap limits segment speed
    in m/s after reduction. Unused loss never carries across a stopped segment.
    """
    wp = _path(waypoints_xy, frame)
    if not isfinite(dt_wp) or dt_wp <= 0:
        raise ValueError("invalid waypoint time step")
    if v_cap is not None and (not isfinite(v_cap) or v_cap < 0):
        raise ValueError("invalid speed cap")
    if include_origin is None:
        include_origin = bool(np.all(wp[0] == 0.))
    if include_origin and np.any(wp[0] != 0.):
        raise ValueError("explicit origin must be (0, 0)")
    start = int(include_origin)
    count = len(wp) - start
    dv = delta_v_profile_or_scalar
    offset = _profile(lateral_offset_profile_or_scalar, count)
    if hasattr(dv, "delta_v"):
        contract = PreventiveContract(dv.delta_v, dv.lateral, dv.duration_fraction)
        if np.any(offset):
            raise ValueError("contract already defines a lateral offset")
        t = dt_wp * np.arange(count + 1)
        duration = count * dt_wp * contract.duration_fraction
        z = np.minimum(t / duration, 1.) if count else t
        integral = duration * z**4 * (2.5 + z * (-3. + z)) + np.maximum(t - duration, 0.)
        loss = contract.delta_v * np.diff(integral)
        u = z[1:]
        offset = contract.lateral * u**3 * (10. + u * (-15. + 6. * u))
    else:
        reductions = _profile(dv, count)
        if np.any(reductions < 0.):
            raise ValueError("negative speed reduction")
        loss = dt_wp * reductions

    if not count or (v_cap is None and not np.any(loss) and not np.any(offset)):
        return np.asarray(waypoints_xy).copy()
    path, steps, lengths = _segments(wp[start:])
    progress = np.maximum(lengths - loss, 0.)
    if v_cap is not None:
        progress = np.minimum(progress, v_cap * dt_wp)
    x, y, heading, _ = _sample(path, steps, lengths, np.cumsum(progress))
    result = np.zeros_like(wp, dtype=float)
    result[start:, 0] = x - offset * np.sin(heading)
    result[start:, 1] = y + offset * np.cos(heading)
    if not np.isfinite(result).all():
        raise ValueError("nonfinite retimed trajectory")
    return result if frame == "carla" else result[:, ::-1].copy()


def sample_path_pose_and_curvature(waypoints_xy, s, *, frame="carla"):
    """Sample (x, y, yaw, curvature) at a scalar or array of clamped arc lengths.

    Coordinates retain their input order. Yaw and curvature are right-positive
    from ego forward in both frames. At a vertex use the outgoing tangent.
    Curvature estimates turn per metre between adjacent segment midpoints.
    """
    wp = _path(waypoints_xy, frame)
    query = _real_array(s)
    x, y, yaw, info = _sample(*_segments(wp), query)
    kappa = np.zeros_like(query, dtype=float)
    if info is not None:
        headings, arc = info
        if len(headings) > 1:
            midpoints = .5 * (arc[:-1] + arc[1:])
            curvature = np.diff(np.unwrap(headings)) / np.diff(midpoints)
            kappa = np.interp(query, arc[1:-1], curvature)
    result = (x, y, yaw, kappa) if frame == "carla" else (y, x, yaw, kappa)
    return tuple(map(float, result)) if query.ndim == 0 else result
