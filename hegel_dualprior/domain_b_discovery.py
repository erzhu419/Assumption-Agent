"""Budgeted discovery on the two-body equations of DiscoverPhysics 33b7fa9.

The query generator, learner and external evaluator have separate interfaces.
All arms integrate the same grammar with the same batched CPU implementation.
"""

from collections import Counter
import ctypes
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy.integrate import simpson
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

from .core import DualPriorEngine, ReverseFeasibility

DT, SOFTENING, NOISE_FRAC = 0.005, 0.05, 0.05
TIMES = np.arange(1, 11) / 2
_WORLD_VARS = dict(gravity=4.283, fractional=5.721, extra_dimensions=4.248,
                   yukawa=5.677, oscillator=6.332)
WORLDS = tuple(_WORLD_VARS)
CHECKPOINTS = (8, 12, 16, 20)
B_TOTAL = 12_000
SUBSETS = ("full120", "plausible78", "dogma_stress160")
# Prior mode, reverse screening, unlimited budget.
_ARM_OPTIONS = {
    "DualPrior-Full": ("contradiction_group_best", True, False),
    "DualPrior-NoReverseCut": ("contradiction_group_best", False, False),
    "DualPrior-NoPrior": ("no_prior", True, False),
    "DualPrior-MDLOnly": ("mdl_only", True, False),
    "DualPrior-FixedPrior": ("fixed", True, False),
    "Flat-BMD-Budgeted": ("no_prior", False, False),
    "Flat-BMD-UnlimitedOracle": ("no_prior", False, True),
}
ARMS = tuple(_ARM_OPTIONS)
CELLS = tuple((lo, hi, q) for lo, hi in ((0.55, 0.85), (1.2, 2.0), (3.5, 5.0))
              for q in (0.5, 2.0))


class BudgetExceeded(RuntimeError):
    """A batch would exceed the remaining allowance."""


@dataclass
class RolloutMeter:
    """Integer accounting units avoid rounding at the shared cap."""

    limit: int | None = B_TOTAL
    fit_rollouts: int = 0
    score_rollouts: int = 0
    analytic_points: int = 0
    eval_rollouts: int = 0

    @property
    def ticks(self):
        return 1000 * (self.fit_rollouts + self.score_rollouts) + self.analytic_points

    @property
    def total(self):
        return self.ticks / 1000

    @property
    def cut_cost(self):
        return self.analytic_points / 1000

    def charge(self, kind, n):
        if not isinstance(n, (int, np.integer)) or n < 0:
            raise ValueError("Expected a nonnegative integer count")
        n = int(n)
        if kind == "eval":
            self.eval_rollouts += n
            return
        if kind not in ("fit", "score", "analytic"):
            raise ValueError(kind)
        extra = n if kind == "analytic" else n * 1000
        if self.limit is not None and self.ticks + extra > 1000 * self.limit:
            raise BudgetExceeded("Insufficient rollout equivalents for this batch")
        if kind == "analytic":
            self.analytic_points += n
        elif kind == "fit":
            self.fit_rollouts += n
        else:
            self.score_rollouts += n


# The expression and its optional shape interval define a primitive. Every
# expression has a separate, adjustable positive amplitude. b is the shape.
_SCALE = (0.15, 7.0)
_FREQ = (0.2, 3.8)
_AMPLITUDE = (0.015, 1.8)
_FORMS = {
    "inv_r": ("1/s", None),
    "inv_r2": ("1/(s*s)", None),
    "power_law": ("pow(s,-b)", (0.2, 3.0)),
    "two_scale_radial": ("1/(s*s+b*s)", _SCALE),
    "rational": ("1/(s*s+b)", _SCALE),
    "log_radial": ("log1p(s/b)/s", _SCALE),
    "soft_core": ("s/pow(s*s+b*b,1.5)", _SCALE),
    "saturating": ("1/sqrt(s*s+b*b)", _SCALE),
    "yukawa_k1": ("bessel(s/b)", _SCALE),
    "kk_image_sum": ("images(s,b)", (0.5, 9.0)),
    "cos_mod_inv_r": ("cos(b*t)/s", _FREQ),
    "cos_mod_inv_r2": ("cos(b*t)/(s*s)", _FREQ),
    "exp_screened_inv_r": ("exp(-s/b)/s", _SCALE),
    "exp_screened_inv_r2": ("exp(-s/b)/(s*s)", _SCALE),
    "sin_mod_inv_r": ("sin(b*t)/s", _FREQ),
    "damped_osc_inv_r": ("exp(-t/3)*cos(b*t)/s", _FREQ),
    "stretched_exp_inv_r": ("exp(-sqrt(s/b))/s", _SCALE),
    "broken_power_law": ("1/(s*sqrt(1+s*s/(b*b)))", _SCALE),
    "dipole_plus_monopole": ("(1+b/s)/s", _SCALE),
    "shifted_soft_inv_r": ("1/(s+b)", _SCALE),
    "q_dependent_screen": ("exp(-q*s/b)/s", _SCALE),
    "gaussian_core": ("exp(-s*s/(b*b))", _SCALE),
    "oscillating_radial": ("cos(b*s)/s", _FREQ),
    "log_screen": ("1/(s*log(2+s/b))", _SCALE),
    "tanh_core": ("tanh(s/b)/(s*s)", _SCALE),
    "inverse_cubic": ("1/(s*s*s)", None),
    "time_fade": ("exp(-t/b)/(s*s)", _SCALE),
    "time_rise": ("(1-exp(-t/b))/s", _SCALE),
    "hollow_core": ("s*exp(-s/b)", _SCALE),
    "lorentz_screen": ("1/(s*(1+s*s/(b*b)))", _SCALE),
    "linear": ("s", None),
    "quadratic": ("s*s", None),
    "cubic": ("s*s*s", None),
    "outward_exp": ("exp(s/b)", (0.06, 0.2)),
    "pole": ("1/(s-0.7)", None),
    "log_pole": ("1/log(s+0.35)", None),
    "inner_log": ("log(s-0.9)", None),
    "outer_root": ("sqrt(3-s)", None),
    "time_exp": ("exp(2*t)/s", None),
    "time_exp2": ("exp(5*t)/(s*s)", None),
}
_ORIGINAL_FORMS = tuple(_FORMS)
_EXTREME_FORMS = frozenset(("outward_exp", "pole", "log_pole", "inner_log",
                            "outer_root", "time_exp", "time_exp2"))

# Each additional primitive pairs a C++ expression and shape interval with
# a vectorized NumPy reference. All denominators are positive throughout
# the shape interval for softened radius s > 0.
_CLASSICAL = {
    "constant_radial": ("1.0", None, lambda s, t, b: np.ones_like(s)),
    "root_radial": ("sqrt(s)", None, lambda s, t, b: np.sqrt(s)),
    "inverse_root": ("1/sqrt(s)", None, lambda s, t, b: s**-0.5),
    "inverse_three_halves": ("1/(s*sqrt(s))", None, lambda s, t, b: s**-1.5),
    "affine_radial": ("s+b", _SCALE, lambda s, t, b: s+b),
    "linear_quadratic": ("s*(1+b*s)", _SCALE, lambda s, t, b: s+b*s**2),
    "cubic_spring": ("s*(1+b*s*s)", _SCALE, lambda s, t, b: s+b*s**3),
    "soft_spring": ("s/sqrt(1+b*s*s)", _SCALE, lambda s, t, b: s/np.sqrt(1+b*s**2)),
    "lorentz_spring": ("s/(s*s+b*b)", _SCALE, lambda s, t, b: s/(s**2+b**2)),
    "shifted_square": ("1/((s+b)*(s+b))", _SCALE, lambda s, t, b: (s+b)**-2),
    "shifted_cube": ("1/((s+b)*(s+b)*(s+b))", _SCALE, lambda s, t, b: (s+b)**-3),
    "shifted_inverse_root": ("1/sqrt(s+b)", _SCALE, lambda s, t, b: (s+b)**-0.5),
    "shifted_three_halves": ("1/pow(s+b,1.5)", _SCALE, lambda s, t, b: (s+b)**-1.5),
    "shifted_core": ("s/((s+b)*(s+b)*(s+b))", _SCALE, lambda s, t, b: s/(s+b)**3),
    "newton_plus_uniform": ("1/(s*s)+b", _SCALE, lambda s, t, b: s**-2+b),
    "monopole_plus_uniform": ("1/s+b", _SCALE, lambda s, t, b: 1/s+b),
    "newton_plus_linear": ("1/(s*s)+b*s", _SCALE, lambda s, t, b: s**-2+b*s),
    "monopole_plus_linear": ("1/s+b*s", _SCALE, lambda s, t, b: 1/s+b*s),
    "soft_dipole": ("1/pow(s*s+b*b,1.5)", _SCALE, lambda s, t, b: (s**2+b**2)**-1.5),
    "soft_quadrupole": ("s*s/((s*s+b*b)*(s*s+b*b))", _SCALE,
                        lambda s, t, b: s**2/(s**2+b**2)**2),
    "soft_inverse_fourth": ("1/((s*s+b*b)*(s*s+b*b))", _SCALE,
                            lambda s, t, b: (s**2+b**2)**-2),
    "soft_dipole_gradient": ("s/pow(s*s+b*b,2.5)", _SCALE,
                             lambda s, t, b: s/(s**2+b**2)**2.5),
    "spherical_core": ("s/(s*s*s+b*b*b)", _SCALE, lambda s, t, b: s/(s**3+b**3)),
    "mixed_rational": ("1/(s*s+b*s+1)", _SCALE, lambda s, t, b: 1/(s**2+b*s+1)),
    "quartic_core": ("1/(1+b*s*s*s*s)", _SCALE, lambda s, t, b: 1/(1+b*s**4)),
    "radial_plateau": ("s/(s+b)", _SCALE, lambda s, t, b: s/(s+b)),
    "quadratic_plateau": ("s*s/(s*s+b*b)", _SCALE, lambda s, t, b: s**2/(s**2+b**2)),
    "broken_inverse_root": ("1/(s*sqrt(s+b))", _SCALE, lambda s, t, b: 1/(s*np.sqrt(s+b))),
}
# Three screened, three modulated and three two-scale forces. Each gets
# all six sign and charge variants from the original grammar.
_COMPOSITIONS = {
    "gaussian_inv_r": ("exp(-s*s/(b*b))/s", _SCALE, lambda s, t, b: np.exp(-(s/b)**2)/s),
    "gaussian_inv_r2": ("exp(-s*s/(b*b))/(s*s)", _SCALE,
                        lambda s, t, b: np.exp(-(s/b)**2)/s**2),
    "screened_shift": ("exp(-s/b)/(s+b)", _SCALE, lambda s, t, b: np.exp(-s/b)/(s+b)),
    "sin_mod_inv_r2": ("sin(b*t)/(s*s)", _FREQ, lambda s, t, b: np.sin(b*t)/s**2),
    "damped_sin_inv_r": ("exp(-t/3)*sin(b*t)/s", _FREQ,
                         lambda s, t, b: np.exp(-t/3)*np.sin(b*t)/s),
    "traveling_wave": ("cos(b*(s-t))/s", _FREQ, lambda s, t, b: np.cos(b*(s-t))/s),
    "dual_exponential": ("(exp(-s/b)+exp(-s/(2*b)))/s", _SCALE,
                         lambda s, t, b: (np.exp(-s/b)+np.exp(-s/(2*b)))/s),
    "dual_soft_core": ("1/(s*s+b*b)+1/(s*s+4*b*b)", _SCALE,
                       lambda s, t, b: 1/(s**2+b**2)+1/(s**2+4*b**2)),
    "dual_shift": ("1/((s+b)*(s+2*b))", _SCALE, lambda s, t, b: 1/((s+b)*(s+2*b))),
}
_STRESS_FORMS = {**_CLASSICAL, **_COMPOSITIONS}
_FORMS.update({name: (expr, shape) for name, (expr, shape, _) in _STRESS_FORMS.items()})
_OPS = tuple(_FORMS)


@dataclass(frozen=True)
class Law:
    name: str
    form: str
    sign: int = 1
    q_power: int = 1
    h_base: float = 1.0
    h_dogma: float = 1.0

    @property
    def shape(self):
        return _FORMS[self.form][1]

    @property
    def textbook(self):
        return self.h_dogma == 5.0


@lru_cache(maxsize=32)
def build_library(subset="full120", permutation=0):
    """Keep the original paired ranks and shuffle the stress grammar as a whole."""
    if subset not in SUBSETS or not isinstance(permutation, int) or permutation < 0:
        raise ValueError("Expected a library subset and a nonnegative permutation ID")

    def proposal(name, form, sign=1, power=1, textbook=False):
        expr, shape = _FORMS[form]
        complexity = (expr.count("(") + (shape is not None) + (sign < 0)
                      + (power != 1))
        return Law(name, form, sign, power, float(np.exp(-0.12 * complexity)),
                   5.0 if textbook else 1.0)

    laws = [proposal(form, form, textbook=i < 8) for i, form in enumerate(_ORIGINAL_FORMS[:30])]
    operators = ((-1, 1), (1, 0), (1, 2), (1, -1), (1, 3))
    for form in ("inv_r", "inv_r2", "exp_screened_inv_r", "exp_screened_inv_r2",
                 "rational", "shifted_soft_inv_r"):
        for sign, power in operators:
            laws.append(proposal(f"{form}_s{sign}_q{power}", form, sign, power))
    for form in _ORIGINAL_FORMS[30:]:
        for sign, power in ((1, 1), *operators):
            laws.append(proposal(f"{form}_s{sign}_q{power}", form, sign, power))
    if subset == "dogma_stress160":
        laws = [law for law in laws if law.form not in _EXTREME_FORMS]
        laws.extend(proposal(form, form, textbook=True) for form in _CLASSICAL)
        for form in _COMPOSITIONS:
            for sign, power in ((1, 1), *operators):
                laws.append(proposal(f"{form}_s{sign}_q{power}", form, sign, power))
    np.random.default_rng(4831 + permutation).shuffle(laws)
    if subset == "plausible78":
        laws = [law for law in laws if law.form not in _EXTREME_FORMS]
    return tuple(laws)


# Compile one small batch kernel from the same expression table used by the
# weak tests. No fast-math flags: nonfinite values must remain detectable.
_KERNEL = r"""
#include <cmath>
using namespace std;

static double images(double s, double b) {
    double z = 1/(s*s*s);
    for (int j=1; j<=20; ++j) {
        const double d = s*s + (j*b)*(j*b);
        z += 2/(d*sqrt(d));
    }
    return s*z;
}
static double bessel(double u) {
    if (!(u > 0)) return NAN;
    return u > 700 ? 0.0 : cyl_bessel_k(1.0,u);
}
static double primitive(int op, double s, double t, double q, double b) {
    switch (op) {
        // EXPRESSIONS
        default: return NAN;
    }
}
static double charge(double q, int p) {
    return p == 1 ? q : p == 0 ? 1 : p == -1 ? 1/q : p == 2 ? q*q : q*q*q;
}
extern "C" void points(int op, int sign, int power, int n, double b,
                       const double *data, double *out) {
    for (int i=0; i<n; i++, data+=3)
        out[i] = sign*charge(data[2],power)*primitive(op,data[0],data[1],data[2],b);
}
extern "C" void integrate(int op, int sign, int power, int n, int batch,
                          double dt, double soft, const double *design,
                          const double *params, double *out) {
    const double w = 1/(2-cbrt(2.0));
    const double drift[] = {w/2,(1-w)/2,(1-w)/2,w/2};
    const double kick[] = {w,1-2*w,w};
    for (int k=0; k<batch; k++, params+=2) {
        for (int i=0; i<n; i++, out+=20) {
            const double *row = design + 5*i;
            double x=row[0], y=row[1], vx=row[2], vy=row[3], q=row[4], t=0;
            const double a = sign*params[0]*charge(q,power);
            for (int step=1; step<=1000; step++) {
                for (int j=0; j<3; j++) {
                    x+=drift[j]*dt*vx; y+=drift[j]*dt*vy; t+=drift[j]*dt;
                    const double r2 = x*x+y*y;
                    const double s = sqrt(r2+soft*soft);
                    const double f = a*primitive(op,s,t,q,params[1]);
                    const double dv = -kick[j]*dt*f/fmax(sqrt(r2),1e-12);
                    vx+=dv*x; vy+=dv*y;
                }
                x+=drift[3]*dt*vx; y+=drift[3]*dt*vy; t+=drift[3]*dt;
                if (!isfinite(x+y) || fabs(x)+fabs(y)>1e50) {
                    out[0]=NAN;
                    break;
                }
                if (step%100 == 0) {
                    out[step/50-2]=x; out[step/50-1]=y;
                }
            }
        }
    }
}
"""


@lru_cache(maxsize=1)
def _kernel():
    """Load a transient shared object, unlinking compiler scratch on return."""
    cases = "\n".join(f"case {i}: return {expr};"
                      for i, (expr, _) in enumerate(_FORMS.values()))
    with tempfile.TemporaryDirectory(prefix="dualprior-") as scratch:
        path = str(Path(scratch) / "batch.so")
        subprocess.run(["g++", "-std=c++17", "-O3", "-ffp-contract=off", "-pipe",
                        "-shared", "-fPIC", "-x", "c++", "-", "-o", path],
                       input=_KERNEL.replace("// EXPRESSIONS", cases), text=True, check=True)
        lib = ctypes.CDLL(path)
    vector = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    lib.points.argtypes = [ctypes.c_int]*4 + [ctypes.c_double, vector, vector]
    lib.integrate.argtypes = [ctypes.c_int]*5 + [ctypes.c_double]*2 + [vector]*3
    lib.integrate.restype = lib.points.restype = None
    return lib


def _points(law, points, b):
    points = np.ascontiguousarray(points, dtype=float).reshape(-1, 3)
    out = np.empty(len(points))
    _kernel().points(_OPS.index(law.form), law.sign, law.q_power, len(points), b, points, out)
    return out


def yoshida4(law, params, design):
    """Return [parameter batch, trajectory, time, xy] at the ten observation times.

    Singular and exponentially growing forces can amplify roundoff even
    when both implementations remain finite. A divergent integration
    leaves a NaN sentinel so the caller can reject that parameter point.
    """
    design = np.ascontiguousarray(design, dtype=float)
    if design.ndim != 2 or design.shape[1] != 5:
        raise ValueError("Design rows must contain x, y, vx, vy and q")
    params = np.ascontiguousarray(params, dtype=float).reshape(-1, 2)
    out = np.full((len(params), len(design), 10, 2), np.nan)
    _kernel().integrate(_OPS.index(law.form), law.sign, law.q_power, len(design),
                        len(params), DT, SOFTENING, design, params, out)
    return out


# Private simulator constants never enter the learner or its initialization.
_TRUTH = {
    "gravity": ("inv_r", 1/(2*np.pi), 1.0),
    "fractional": ("inv_r2", 1/(2*np.pi), 1.0),
    "extra_dimensions": ("kk_image_sum", 0.25, np.pi),
    "yukawa": ("yukawa_k1", 1/(4*np.pi), 2.0),
    "oscillator": ("cos_mod_inv_r", 5/(2*np.pi), np.pi/2),
}


def acceleration_magnitude(world, r, t=0., q=1.):
    form, a, b = _TRUTH[world]
    data = np.stack(np.broadcast_arrays(np.hypot(r, SOFTENING), t, q), axis=-1)
    return a * _points(Law(form, form), data, b).reshape(data.shape[:-1])


def _truth_positions(world, design):
    form, a, b = _TRUTH[world]
    return yoshida4(Law(form, form), (a, b), design)[0]


def _design(rng, cells):
    """Tangential launches with small radial perturbations, common to all worlds."""
    lo, hi, q = np.asarray(CELLS)[cells].T
    n = len(q)
    return np.column_stack((rng.uniform(lo, hi), np.zeros(n), rng.uniform(-0.08, 0.08, n),
                            rng.uniform(0.38, 0.72, n), q))


@dataclass(frozen=True)
class Observations:
    design: np.ndarray
    observed_positions: np.ndarray
    sigma_obs: float


def queries(world, seed):
    rng = np.random.default_rng([seed, 311])
    cells = np.concatenate([rng.permutation(6) for _ in range(3)] +
                           [[rng.integers(3)*2, rng.integers(3)*2+1]])
    design = _design(rng, cells)
    sigma = NOISE_FRAC * np.sqrt(_WORLD_VARS[world])
    # The first body is the fixed source. Only the probe is scored.
    noise = rng.normal(0, sigma, (20, 2, len(TIMES), 2))[:, 1]
    return Observations(design, _truth_positions(world, design) + noise, float(sigma))


def held_out_panel(world, seed):
    design = _design(np.random.default_rng([seed, 916]), np.repeat(np.arange(6), 8))
    return design, _truth_positions(world, design)


@lru_cache(maxsize=4)
def _quadrature(times):
    """Integrate two compact Hann tests against linear and cubic interpolants."""
    t = np.array(times)
    grid = np.linspace(t[0], t[-1], 361)
    omega = np.pi / (t[-1] - t[0])
    z = omega * (grid - t[0])
    # sin²(z) and sin²(z) cos(z), each with zero boundary value and slope.
    phi = np.array([np.sin(z)**2, np.sin(z)**2 * np.cos(z)])
    second = omega**2 * np.array([2*np.cos(2*z), (9*np.cos(3*z)-np.cos(z))/4])
    basis = np.eye(len(t))
    cubic = CubicSpline(t, basis)(grid)
    linear = np.array([np.interp(grid, t, e) for e in basis]).T

    def weights(test, interpolant):
        return simpson(test[:, :, None] * interpolant, x=grid, axis=1)

    lhs, rhs = weights(second, cubic), weights(phi, cubic)
    # Exact covariance of the linear position functional per coordinate
    # is sigma_obs² * lhs @ lhs.T. Whiten both sides in this same basis.
    white = np.linalg.inv(np.linalg.cholesky(lhs @ lhs.T))
    return tuple(white @ w for w in (lhs, rhs, lhs - weights(second, linear),
                                     rhs - weights(phi, linear)))


class WeakForm:
    """Rank statistical mismatches behind the other numerically valid laws.

    Whitening propagates the linear position covariance exactly. Interpolant
    disagreement and first-order force uncertainty are conservative proxies.
    They cannot certify infeasibility over noisy paths or untested shapes.
    """

    def __init__(self, times, observed_positions, design, sigma_obs):
        x = np.asarray(observed_positions)
        r = np.linalg.norm(x, axis=-1)
        s = np.hypot(r, SOFTENING)
        t, q = np.broadcast_arrays(times, design[:, 4, None])
        self.points = np.column_stack((s.ravel(), t.ravel(), q.ravel()))
        self.direction = -x / np.maximum(r[:, :, None], 1e-12)
        lhs, self.rhs, dl, self.dr = _quadrature(tuple(times))
        self.y = lhs @ x
        # The interpolation discrepancy is larger on highly curved tracks.
        # Add it in norm to a Gaussian norm bound (five deviations).
        self.slack = sigma_obs * (np.sqrt(self.y.size) + 5) + np.linalg.norm(dl @ x)
        self.relative_noise = sigma_obs / np.maximum(r, sigma_obs)

    def _violation(self, force, low, high):
        a = force[..., None] * self.direction
        u = self.rhs @ a
        # Allow for curvature on the force side too, plus a first-order
        # radial and directional noise allowance at the observed radii.
        spread = self.rhs[None, :, :] * (force * self.relative_noise)[:, None, :]
        margin = np.linalg.norm(self.dr @ a) + 2 * np.linalg.norm(spread)
        # ||y - A u|| <= slack + A margin, with A positive. Check both
        # endpoints and the stationary point when the quadratic is convex.
        c2 = np.sum(u*u) - margin**2
        dot = np.sum(self.y*u)
        c1 = dot + self.slack * margin
        c0 = np.sum(self.y**2) - self.slack**2
        candidates = [low, high]
        if c2 > 0:
            candidates.append(min(high, max(low, c1/c2)))
        gap = min(c2*v*v - 2*c1*v + c0 for v in candidates)
        return gap > 0

    def check(self, law, meter):
        """Test all shapes until one fits. No model IDs or prior weights enter."""
        start = meter.analytic_points
        if law.shape is None:
            shapes = [1.]
        else:
            grid = np.linspace if law.shape == _FREQ else np.geomspace
            shapes = grid(*law.shape, 5)
        low, high = _AMPLITUDE
        invalid = []
        for b in shapes:
            meter.charge("analytic", len(self.points))
            f = _points(law, self.points, b).reshape(self.y.shape[0], -1)
            if not np.isfinite(f).all():
                invalid.append("nonfinite")
                continue
            peak = np.max(np.abs(f))
            if peak * low > 1e6:
                invalid.append("force_limit_exceeded")
                continue
            upper = min(high, 1e6 / max(1., peak))
            if not self._violation(f, low, upper):
                return ReverseFeasibility(True, "", (meter.analytic_points-start)/1000)
        cost = (meter.analytic_points-start)/1000
        # A single valid shape precludes a hard exclusion, even when other
        # probes overflow or most probes fall outside the force limit.
        if len(invalid) < len(shapes):
            return ReverseFeasibility(True, "weakform_residual", cost)
        return ReverseFeasibility(False, Counter(invalid).most_common(1)[0][0], cost)


def prefilter(data, library, available, engine, meter):
    """Rebuild the deferred queue from this prefix. Only hard cuts persist."""
    test = WeakForm(TIMES, data.observed_positions, data.design, data.sigma_obs)
    survivors = available.copy()
    reasons, deferred = {}, {}
    for i in np.flatnonzero(available):
        decision = engine.reverse(test.check(library[i], meter))
        if not decision.hard_feasible:
            survivors[i] = False
            reasons[library[i].name] = decision.cut_reason
        elif decision.cut_reason:
            deferred[library[i].name] = decision.cut_reason
    return survivors, reasons, deferred


@dataclass(frozen=True)
class Fit:
    parameters: np.ndarray
    squared_errors: np.ndarray  # One sum per trajectory, in arrival order.


def _initial_grid(law):
    amplitudes = np.geomspace(0.035, 1.35, 4 if law.shape else 7)
    if law.shape is None:
        shapes = [1.]
    else:
        grid = np.linspace if law.shape == _FREQ else np.geomspace
        shapes = grid(*law.shape, 6)[1:-1]
    return np.array([(a, b) for a in amplitudes for b in shapes])


_MAX_NFEV = 7


def _fit(law, data, meter):
    """Return None only for persistent failures of the fixed initial grid.

    A nonfinite trajectory remains in every larger prefix. Each finite
    grid point's sum of squares can only increase as observations arrive.
    Thus a grid with no finite point below the overflow guard cannot recover.
    """
    n = len(data.design)
    initial = _initial_grid(law)
    dim = 2 if law.shape else 1
    bounds = np.array([_AMPLITUDE, law.shape or (0., 2.)]).T[:, :dim]
    meter.charge("fit", len(initial)*n)
    paths = yoshida4(law, initial, data.design)
    valid = np.isfinite(paths).all(axis=(1, 2, 3))
    if not valid.any():
        return None
    delta = paths[valid] - data.observed_positions
    sse = np.sum(delta**2, axis=(1, 2, 3))
    best = initial[valid][sse.argmin()]
    if sse.min() > 1e24:
        return None

    def residual(theta):
        # scipy's nfev omits finite-difference probes. Charge here instead.
        params = theta if dim == 2 else (theta[0], 1.)
        meter.charge("fit", n)
        path = yoshida4(law, params, data.design)[0]
        if not np.isfinite(path).all() or np.max(np.abs(path)) > 1e12:
            return np.full(data.observed_positions.size, 1e12)
        return (path - data.observed_positions).ravel()

    result = least_squares(residual, best[:dim], bounds=bounds, max_nfev=_MAX_NFEV)
    params = best.copy()
    params[:dim] = result.x
    return Fit(params, np.sum(result.fun.reshape(n, -1)**2, axis=1))


@dataclass(frozen=True)
class Prediction:
    """Frozen posterior for a single checkpoint. Does not contain panel data."""

    indices: np.ndarray
    weights: np.ndarray
    parameters: np.ndarray


def _arm(arm):
    if arm not in _ARM_OPTIONS:
        raise ValueError(arm)
    return _ARM_OPTIONS[arm]


class _Trace:
    """One library's inference, predictions and independent cost ledger."""

    def __init__(self, library, mode, unlimited):
        self.library = library
        self.h_dogma = np.array([law.h_dogma for law in library])
        base = None if mode == "no_prior" else [law.h_base for law in library]
        self.engine = DualPriorEngine(self.h_dogma, base_prior=base, prior_mode=mode, h_thresh=1.0,
                                      delta_0=0.5, kappa_c=1.5)
        self.meter = RolloutMeter(limit=None if unlimited else B_TOTAL)
        self.history = []
        self.predictions = []
        self.retired = []
        self.failures = []
        self.cuts = {}

    def record(self, data, previous, n, fits, attempts, deferred):
        library, meter = self.library, self.meter
        active = np.array([law in fits for law in library])
        if not active.any():
            raise RuntimeError("No finite fits available at this checkpoint")
        loss = np.zeros(len(library))
        scores = np.zeros(len(library))
        for i in np.flatnonzero(active):
            law = library[i]
            errors = fits[law].squared_errors
            # Fresh normalized MSE only. The common unit noise floor cancels
            # in the gap. New fits reuse the optimizer's final residual vector.
            loss[i] = errors[previous:n].mean() / (20 * data.sigma_obs**2)
            chi2 = errors.sum() / data.sigma_obs**2
            complexity = 1 + int(law.shape is not None)
            scores[i] = -0.5 * (chi2 + complexity*np.log(20*n))

        # The posterior uses prefix evidence once via its increment. Only
        # the fresh losses above enter the contradiction comparison.
        monitor = self.engine.monitor
        posterior = self.engine.update(loss, active=active,
                                       log_evidence=scores - monitor.cum_score)
        indices = np.flatnonzero(posterior > 0)
        params = np.stack([fits[library[i]].parameters for i in indices])
        self.predictions.append(Prediction(indices, posterior[indices], params))
        anchors = active & (self.h_dogma > monitor.h_thresh)
        failed = [law.name for law in attempts if law not in fits]
        self.retired.extend(failed)
        self.failures.extend(failed)
        self.history.append(dict(
            t=n, total=meter.total, fit_rollouts=meter.fit_rollouts,
            score_rollouts=meter.score_rollouts, cut_cost=meter.cut_cost,
            fitted=int(active.sum()), cuts=self.engine.cuts, alpha=monitor.alpha_t,
            top=library[posterior.argmax()].name, batch_size=n-previous,
            anchor_loss=float(loss[anchors].min()) if anchors.any() else None,
            best_loss=float(loss[active].min()), contradiction=monitor.contradiction_t,
            deferred=list(deferred), new_fits=[law.name for law in attempts if law in fits],
            grid_failed=failed,
        ))

    def result(self):
        if not np.isclose(self.engine.cut_cost, self.meter.cut_cost, rtol=0., atol=1e-9):
            raise ArithmeticError("Unreconciled reverse cost")
        audit = dict(checkpoints=self.history, cuts=self.engine.cuts, cut_reasons=self.cuts,
                     fit_failed=self.failures, retired_grids=self.retired,
                     alpha=self.engine.monitor.alpha_t)
        return self.predictions, self.meter, audit


def _fit_prefix(law, prefix, meter, cache):
    """Reuse a deterministic prefix fit and charge its full cost on every admission."""
    key = (law, len(prefix.design))
    if key in cache:
        fit, cost = cache[key]
        meter.charge("fit", cost)
    else:
        before = meter.fit_rollouts
        fit = _fit(law, prefix, meter)
        cost = meter.fit_rollouts - before
        cache[key] = (fit, cost)
    return fit, cost


def _search(data, arm, libraries, *, fit_cache=None):
    """Fit one arm. Only the exhaustive search may project a union of libraries."""
    mode, reverse, unlimited = _arm(arm)
    if len(libraries) > 1 and not unlimited:
        raise ValueError("Only the exhaustive arm can project onto multiple libraries")
    if fit_cache is None:
        fit_cache = {}
    runs = [_Trace(lib, mode, unlimited) for lib in libraries]
    if len(runs) == 1:
        main = runs[0]
    else:
        union = tuple(dict.fromkeys(law for lib in libraries for law in lib))
        main = _Trace(union, mode, unlimited)
    library = main.library
    m = len(library)
    available = np.ones(m, dtype=bool)
    retired = set()
    fits = {}
    previous = 0
    for step, n in enumerate(CHECKPOINTS, 1):
        prefix = Observations(data.design[:n], data.observed_positions[:n], data.sigma_obs)
        deferred = {}
        if reverse:
            available, removed, deferred = prefilter(
                prefix, library, available, main.engine, main.meter)
            main.cuts.update(removed)
        # A statistical deferral only affects admission order. It never
        # invalidates a paid fit or removes it from the active posterior.
        if unlimited:
            fits.clear()
        for law, old in list(fits.items()):
            if law.name in main.cuts:
                del fits[law]
                continue
            main.meter.charge("score", n-previous)
            path = yoshida4(law, old.parameters, data.design[previous:n])[0]
            if not np.isfinite(path).all():
                # Failure at a fitted parameter says nothing about the grid.
                main.failures.append(law.name)
                del fits[law]
                continue
            delta = path - data.observed_positions[previous:n]
            fresh = np.sum(delta**2, axis=(1, 2))
            fits[law] = Fit(old.parameters, np.concatenate((old.squared_errors, fresh)))

        monitor = main.engine.monitor
        priority = monitor.log_base_prior + monitor.alpha_t * monitor.log_prior - np.arange(m)/m
        delayed = [law.name in deferred for law in library]
        attempts = {}
        for i in np.lexsort((-priority, delayed)):
            law = library[i]
            if not available[i] or law in fits or law in retired:
                continue
            bound = n * (len(_initial_grid(law)) + _MAX_NFEV*(3 if law.shape else 2))
            if not unlimited and main.meter.ticks + 1000*bound > step*B_TOTAL*1000//len(CHECKPOINTS):
                break
            fit, attempts[law] = _fit_prefix(law, prefix, main.meter, fit_cache)
            if fit is None:
                retired.add(law)
            else:
                fits[law] = fit

        # Project costs and evidence before normalization so even weights
        # that would underflow in the union can survive in a smaller library.
        for run in runs:
            if run is main:
                run.record(data, previous, n, fits, attempts, deferred)
            else:
                restricted = {law: attempts[law] for law in run.library if law in attempts}
                run.meter.charge("fit", sum(restricted.values()))
                run.record(data, previous, n, fits, restricted, {})
        previous = n
    return [run.result() for run in runs]


def discover(data, arm, *, library=None):
    """Fit only observed prefixes, with no world label or evaluation panel."""
    return _search(data, arm, [build_library() if library is None else library])[0]


def evaluate(predictions, panel, meter, *, library=None):
    """Score frozen mixtures on the independent panel. No feedback to fitting."""
    design, truth = panel
    if library is None:
        library = build_library()
    errors = []
    for prediction in predictions:
        average = np.zeros_like(truth)
        for i, w, theta in zip(prediction.indices, prediction.weights, prediction.parameters):
            meter.charge("eval", len(design))
            path = yoshida4(library[i], theta, design)[0]
            if not np.isfinite(path).all():
                raise ArithmeticError("Nonfinite external prediction")
            average += w * path
        distances = np.sum((average - truth)**2, axis=-1)
        errors.append(distances.reshape(6, 8, len(TIMES)).mean(axis=(1, 2)).tolist())
    return float(np.log(1e-4 + np.array(errors)).mean()), errors


def run_world(task):
    """Pair every arm and shuffle on the same observations and frozen panel."""
    world, seed, subsets, permutations = task
    data = queries(world, seed)
    panel = held_out_panel(world, seed)
    rows = []
    # Scope reuse strictly to this observation stream. Each arm still makes
    # its own admission decisions and pays for every fit, including failures.
    fit_cache = {}

    def record(subset, permutation, library, arm, result):
        predictions, meter, audit = result
        loss, errors = evaluate(predictions, panel, meter, library=library)
        rows.append(dict(seed=seed, world=world, arm=arm, subset=subset,
                         permutation=permutation, L=loss, errors=errors,
                         total=meter.total, fit_rollouts=meter.fit_rollouts,
                         score_rollouts=meter.score_rollouts, analytic_points=meter.analytic_points,
                         cut_cost=meter.cut_cost, eval_rollouts=meter.eval_rollouts, **audit))

    for subset in subsets:
        for permutation in range(permutations):
            library = build_library(subset, permutation)
            for arm in ARMS[:-1]:
                result = _search(data, arm, [library], fit_cache=fit_cache)[0]
                record(subset, permutation, library, arm, result)

    libraries = [build_library(subset) for subset in subsets]
    oracle = _search(data, ARMS[-1], libraries, fit_cache=fit_cache)
    for subset, library, result in zip(subsets, libraries, oracle):
        record(subset, None, library, ARMS[-1], result)
    return rows
