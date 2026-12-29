"""Eight online policies. Only the scheduler, design constants and wire data are public.

A3 uses the flat joint IMM. The factored filter keeps discrete joint paths,
but shares an affine instrument within each sensor hypothesis. Discrete path
weights are replayed on audit arrival. Replacement writes to working memory
are separate from reversible inference in the shadow filter.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import deque
from dataclasses import dataclass, replace
from functools import lru_cache
from math import ceil, inf, isfinite, log
from time import perf_counter, process_time

import numpy as np

from . import imm_a3 as imm
from .contracts import (ALPHA, DEV_BUNDLES, HOLD_COST, SIGMA_OBS, TAU_Z,
                        DecisionReport, certified_actions)
from .env import Environment, LogicalRecord, response
from .ledger import (FeasibleHistoryLedger, OneSidedGroupLedger, PrequentialBandProposer,
                     WHOLE_SPACE)
from .consolidation import Dispatch, ScopeRecut, signed_fifo_kernel_step

ARMS = tuple(f"A{i}" for i in range(1, 9))
REAL = ("NOAA", "Airfoil", "Yacht", "FD003")


class _SignedCache:
    def __init__(self):
        self.point = None
        self.queue = deque(maxlen=64)

    def actions(self, point, band, thresholds, bank=None, logical=0, anchor=None):
        if bank is not None:
            # Dispatch already renewed the signed margins. Use the same
            # anchor for the band offsets and avoid a second FIFO update.
            # Certify both crossings against the original cuts for ties.
            left, right = anchor - band[0], anchor - band[1]
            n = len(thresholds)
            ascending = bank.margin_for(logical)[::-1]
            a = n - bisect_right(ascending, left)
            b = n - bisect_right(ascending, right)
            if ((a and thresholds[a-1] >= band[0]) or (a < n and thresholds[a] < band[0])
                    or (b and thresholds[b-1] >= band[1]) or (b < n and thresholds[b] < band[1])):
                return certified_actions(*band, thresholds)
            return (1,)*a + (None,)*(b-a) + (0,)*(n-b)
        # The oldest cache generation expires after 64 updates. Recompute
        # near ties where accumulated FP cancellation can change the sign.
        if self.point is None or len(self.queue) == self.queue.maxlen:
            self.margins = point - np.asarray(thresholds)
            self.queue.clear()
        else:
            signed_fifo_kernel_step(self.margins, self.point, point)
        self.point = point
        self.queue.append(point)
        left, right = point - band[0], point - band[1]
        tol = 256 * np.finfo(float).eps * max(1., abs(point), abs(min(self.queue)), abs(max(self.queue)))
        return tuple(1 if m > left+tol else 0 if m < right-tol else
                     None if right+tol < m < left-tol else
                     1 if band[0] > c else 0 if band[1] <= c else None
                     for m, c in zip(self.margins.tolist(), thresholds, strict=True))


def retro_adj(design, labels, query, *, alpha=.1, ridge=1.e-4):
    """Jun & Ohn (arXiv:2511.04275), Eq. 2, linear-kernel primal form.

    Return full fit, raw interval, signed PRESS errors and all LOO forecasts
    at *query*. Quantiles are order statistics, not interpolated percentiles.
    """
    x, y, v = np.asarray(design, float), np.asarray(labels, float), np.asarray(query, float)
    n = len(y)
    if ridge <= 0 or not 0 <= alpha <= 1 or x.shape != (n, len(v)):
        raise ValueError("invalid ridge, miscoverage or prefix dimensions")
    inverse = np.linalg.inv(x.T @ x + ridge*np.eye(len(v)))
    cross = x @ inverse
    coef = cross.T @ y
    fit = float(v @ coef)
    h = (cross*x).sum(axis=1)
    if np.any(h >= 1):
        raise ArithmeticError("ill-conditioned LOO leverage")
    press = (y - x @ coef)/(1-h)
    predictions = fit - (cross @ v)*press
    k = ceil((1-alpha)*(n+1))-1
    if k >= n:
        return fit, WHOLE_SPACE, press, predictions
    if k < 0:
        raise ValueError("empty interval not representable by the wire contract")
    lower = -np.partition(abs(press)-predictions, k)[k]
    upper = np.partition(abs(press)+predictions, k)[k]
    return fit, (float(lower), float(upper)), press, predictions


def _blend(local, consensus, fraction):
    return (1-fraction)*local + fraction*consensus


def _static_transcript():
    """Freeze public G inputs and masks, then open controlled dev targets.

    Use a static low-support fit per world with the same geometry, leverage
    and disagreement checks as the one-dimensional historical G guard.
    The independent archived ancestor here is the nominal quadratic.
    """
    issued = []
    for bundle in DEV_BUNDLES:
        env = Environment(bundle, "R5")
        policy = A1(probe_phase=env.probe_phase, dev_pool=(), scheduled=False)
        read = env.reader()
        for _ in range(80):
            env.commit(policy(env.start_tick(), read))
        pairs = [(env.log[a.tick-1].view.x_t,a.z_clean) for event in env.log
                 for a in event.audits if a.demand_bin == 0]
        x,y = np.asarray(pairs).T
        basis = np.column_stack((np.ones(len(x)),x,x*x))
        inverse = np.linalg.inv(basis.T @ basis + 1.e-6*np.eye(3))
        coef = inverse @ (basis.T @ y)
        offset = float(np.mean(y - (.4*x+.2*x*x)))
        policy.window = deque(pairs, maxlen=64)
        rows = []
        for tick in range(81,101):
            u = env.x_at(tick)
            phi = np.array([1.,u,u*u])
            flat = float(phi @ coef)
            local = policy._anchored(u)[0]
            consensus = response(u)+offset
            raw = _blend(flat,consensus,.25)
            veto = bool(np.min((x-u)**2)/(x.var()+1.e-6) > 2 or
                        phi @ inverse @ phi > 1 or np.ptp([raw,flat,consensus]) > 3*TAU_Z)
            rows.append((flat,local,consensus,True,veto))
        issued.append((env,rows))
    return [[(*row,env.truth(t).z_clean,TAU_Z) for t,row in enumerate(rows,81)]
            for env,rows in issued]


def score_frozen_v1_fixture(transcript=None):
    """Replay m13_real_science_guard HistoricalPredictor's frozen G masks.

    A row carries (flat, local, supported consensus, has_parents, G1 veto,
    clean target, tolerance). The default is a small fixed *controlled*
    regression transcript, never a refit on the old mixed train/test data.
    Each block is a probe. Predictions are committed before opening labels.
    """
    if transcript is None:
        transcript = _static_transcript()
    blocks = [list(b) for b in transcript]
    forecasts = []
    for rows in blocks:
        issued = []
        for flat, local, consensus, parents, veto, *_ in rows:
            raw = _blend(flat, consensus, .25) if parents else flat
            estimates = {}
            for frac in (.25, .75):
                backup = _blend(local, consensus, frac)
                key = str(int(100*frac))
                estimates["always_fallback_"+key] = backup
                estimates["selective_"+key] = backup if veto else raw
            issued.append(estimates)
        forecasts.append(issued)
    scores = {}
    for name in forecasts[0][0]:
        ratios, failures = [], 0
        for rows, issued in zip(blocks, forecasts, strict=True):
            y = np.array([row[-2] for row in rows])
            residual = np.array([p[name] for p in issued]) - y
            if not np.isfinite(residual).all() or rows[0][-1] <= 0:
                raise ValueError("incomplete frozen forecast")
            ratio = float(np.sqrt(np.mean(residual**2)) / rows[0][-1])
            ratios.append(round(ratio, 6))
            total = float(np.sum((y-y.mean())**2))
            failures += int(ratio > 5 or (total > 1e-12 and
                            round(1 - float(residual @ residual)/total, 6) < 0))
        scores[name] = dict(mean_nrmse=float(np.mean(ratios)), composite_failures=failures,
                            cvar90=float(np.mean(sorted(ratios, reverse=True)[:ceil(len(ratios)/10)])))
    return dict(probes=len(blocks), scores=scores, predictions=forecasts)


class IndependentSupportLedger(FeasibleHistoryLedger):
    """A7 sees the same support but reserves every unresolved proper miss.

    The reserve records whole space for a *proved* support inclusion. Its
    actual finite interval remains in the unmodified audit history. The
    latter is authoritative upon model escape.
    """
    def __init__(self, jitter=False):
        tracker = FeasibleHistoryLedger.delay_alt10(jitter=jitter)
        super().__init__(tracker.debts, tracker._edges)
        self.reserve = OneSidedGroupLedger(global_only=True)

    def required(self, tick, demand_bin=0, source_role="direct"):
        critical = self.reserve.preview(tick, (0., 0.), demand_bin, source_role) == WHOLE_SPACE
        return self.support(tick) if critical else frozenset()

    def issue(self, tick, base, demand_bin=0, source_role="direct"):
        band = self.preview(tick, base, demand_bin, source_role)
        # A tight identified singleton is a guaranteed hit even though it
        # is no longer counted as a full-cover abstention in the report.
        support = self.support(tick)
        covered = support and band[0] <= min(support) and max(support) <= band[1]
        result = super().issue(tick, base, demand_bin, source_role)
        if not self.model_escape:
            reserve = WHOLE_SPACE if covered else result
            if self.reserve.issue(tick, reserve, demand_bin, source_role) != reserve:
                raise AssertionError("unreserved pending miss")
        return result

    def audit(self, tick, z_clean):
        if not self.model_escape:
            self.reserve.audit(tick, z_clean)
        super().audit(tick, z_clean)


class Controller:
    """Only public tasks are distinguished at reset. No onset or fault input."""
    arm = ""

    def __init__(self, *, scenario="main", probe_phase=1, **settings):
        self.reset(scenario=scenario, probe_phase=probe_phase, **settings)

    def reset(self, *, scenario="main", probe_phase=1, reference_noise=SIGMA_OBS,
              alarm_threshold=imm.R0_ODDS_THRESHOLD, records=(), scale=None, scheduled=True,
              safety=True, split_grid=False, dev_pool=None, object_mode=False,
              fixed_trace=None, fitted_grid=None, train_quantile=None, retro_prefix=()):
        if probe_phase not in range(1, 9):
            raise ValueError("invalid public probe phase")
        self.real = scenario in REAL
        if retro_prefix and not (self.real and self.arm == "A2"):
            raise ValueError("training prefix is only for real RetroAdj replays")
        self.retro_prefix = tuple((tuple(features), residual) for features, residual in retro_prefix)
        self.scale = scale if scale is not None else TAU_Z
        self.phase, self.scheduled = probe_phase, scheduled
        self.fixed_trace = fixed_trace
        self.fitted_grid = fitted_grid
        self.silent = scenario == "R4_silent"
        self.delay = scenario.startswith("delay_alt10")
        jitter = scenario == "delay_alt10_placebo"
        self.threshold, self.reference_noise = alarm_threshold, reference_noise
        self.split_grid, self.safety = split_grid, safety
        self.records = tuple(records)
        self.object_mode = object_mode
        if self.delay and self.arm not in ("A1", "A2"):
            self.ledger = (IndependentSupportLedger(jitter) if self.arm == "A7"
                           else FeasibleHistoryLedger.delay_alt10(jitter=jitter))
        else:
            self.ledger = OneSidedGroupLedger(global_only=self.delay)
        self.pool = tuple((() if self.real else imm.clean_dev_pool())
                          if dev_pool is None else dev_pool)
        self.train_quantile = train_quantile
        self.proposer = PrequentialBandProposer(self.pool, cold_quantile=train_quantile)
        self.odds = self.xi_A = 0.
        self.subtype = None
        self.calls = 0
        self._reset()
        return self

    def step(self, view, probe_fn):
        if view.tick != self.calls+1:
            raise ValueError("nonconsecutive public clock")
        self.calls += 1
        cpu, wall = process_time(), perf_counter()
        sim_cpu = sim_wall = 0.
        free = list(view.legal_probes)
        reads = min(2-view.probes_used_tick, view.remaining_probe_cap)

        def read(name):
            nonlocal sim_cpu, sim_wall, reads
            if name not in free or reads <= 0:
                raise RuntimeError("unavailable or over-budget read")
            start, clock = process_time(), perf_counter()
            result = probe_fn(name)
            sim_cpu += process_time()-start
            sim_wall += perf_counter()-clock
            if result.probe_id != name or result.cost != view.probe_cost:
                raise ValueError("probe identity or tariff changed")
            reads -= 1
            return result

        if self.fixed_trace is not None:
            forced = tuple(read(name) for name in self.fixed_trace.get(view.tick, ()))
            view = replace(view, legal_probes=(), probes_used_tick=view.probes_used_tick+len(forced),
                           remaining_probe_cap=view.remaining_probe_cap-len(forced))
        else:
            forced = ()
        self.forced = forced
        report = self._step(view, read)
        return replace(report, cpu_time_s=process_time()-cpu-sim_cpu,
                       wall_time_s=perf_counter()-wall-sim_wall)

    __call__ = step

    def _issue(self, view, point, base, role, alarm="NONE", mask=frozenset(), cache=None):
        args = view.tick, base, view.demand_bin, role
        if self.safety:
            full = self.ledger.is_full_cover(view.tick, self.ledger.preview(*args))
            band = self.ledger.issue(*args)
        else:
            if self.arm not in ("A1", "A2"):
                raise ValueError("only standalone baselines support raw issues")
            full, band = base == WHOLE_SPACE, base
        actions = (certified_actions(*band, view.thresholds) if cache is None else
                   cache.actions(point, band, view.thresholds))
        return DecisionReport(view.tick, float(point), *band, *base, role, actions, full,
                              band != base, alarm, mask, view.tick, self.ledger.model_escape, 0., 0.)

    def _update_bias(self, view, buy):
        """Only the real baselines use standards. step handles fixed traces."""
        probes = self.forced
        if self.scheduled and view.legal_probes:
            probes = (buy(view.legal_probes[0]),)
        for probe in probes:
            if probe.value is not None and probe.probe_id != "boundary_1":
                self.bias = probe.value


class A1(Controller):
    arm = "A1"

    def _reset(self):
        self.pending = {}
        self.window = deque(maxlen=64)
        self.transcript = []
        self.cache = _SignedCache()
        self.bias = 0.
        self._xx = self._xr = 0.
        self.slopes = np.array([r.xi for r in self.records])

    @property
    def sensitivity(self):
        """Compute the alternative blend only when requested for reporting."""
        return [_blend(local, vote, .75) for local, vote, _ in self.transcript]

    def _anchored(self, x):
        nominal = response(x)
        if not self.window:
            return nominal, nominal, False
        # Fit clean residuals, continue the local line from its support edge.
        # A short-horizon hinge expert votes only when compatible on overlap.
        a, z = np.asarray(self.window).T
        residual = z - (.4*a+.2*a*a)
        left, right = float(a.min()), float(a.max())
        edge = min(right, max(left, x))
        dx = a-edge
        weights = 1 / (.01+dx**2)
        weighted_dx = weights*dx
        s, d = weights.sum(), weights @ dx
        e = weighted_dx @ dx + 1.e-4
        r, t = weights @ residual, weighted_dx @ residual
        det = s*e-d*d
        linear = ((r*e-d*t) + (x-edge)*(s*t-d*r))/det
        local = float(nominal+linear)
        if len(a) < 4 or not left <= x <= right:
            return local, local, False
        hinge = np.maximum(0., a-.5)
        slope = (hinge @ residual)/(hinge @ hinge+1.e-4)
        peers = slope*hinge
        delta = residual-peers
        delta_sd, z_sd = delta.std(), z.std()
        compatible = delta_sd < z_sd and delta_sd <= max(self.scale, .5*z_sd)
        vote = float(nominal+slope*max(0., x-.5)+delta.mean()) if compatible else local
        return local, vote, bool(compatible)

    def _step(self, view, buy):
        for audit in view.new_audits:
            if self.safety:
                self.ledger.audit(audit.tick, audit.z_clean)
            self.proposer.audit(audit.tick, audit.z_clean)
            x = self.pending.pop(audit.tick)
            self.window.append((x, audit.z_clean))
            if not self.real and audit.tick <= 128:
                self._xx += x*x
                self._xr += x*(audit.z_clean-response(x))
                self.xi_A = self._xr/self._xx if self._xx else 0.
        x = view.x_t
        self.pending[view.tick] = x
        if self.real:
            self._update_bias(view, buy)
            local = x-self.bias
            compatible = len(self.window) > 1
            vote = (x+float(np.median([z-u for u,z in self.window]))) if compatible else local
        else:
            local, vote, compatible = self._anchored(x)
            if self.records and self._xx and compatible:
                slope = self.slopes[np.argmin(abs(self.slopes-self.xi_A))]
                vote = float(response(x)+x*slope)
        point = _blend(local, vote, .25)
        self.transcript.append((local, vote, compatible))
        s = self.scale if self.real else .05
        base = self.proposer.propose(point, s, "fallback", view.demand_bin)
        self.proposer.register(view.tick, point, s, "fallback", view.demand_bin)
        return self._issue(view, point, base, "fallback", cache=self.cache)


class A2(Controller):
    arm = "A2"
    adaptations = ("real replay train-only warm start", "revealed-prefix delayed audits",
                   "projected ACI", "optional one-sided ledger")

    def _reset(self):
        # Copy the frozen design and native residuals into this episode's
        # adaptive prefix. Only newly revealed labels drive ACI updates.
        self.pending, self.prefix = {}, list(self.retro_prefix)
        self.alpha = ALPHA
        self.raw_intervals, self.wrapped_intervals = [], []
        self._xx = self._xr = 0.
        self.bias = 0.

    def _step(self, view, buy):
        for audit in view.new_audits:
            x, features, anchor, raw = self.pending.pop(audit.tick)
            if self.safety:
                self.ledger.audit(audit.tick, audit.z_clean)
            self.prefix.append((features, audit.z_clean-anchor))
            miss = not raw[0] <= audit.z_clean <= raw[1]
            self.alpha = min(.49, max(.001, self.alpha + .01*(ALPHA-miss)))
            if not self.real and audit.tick <= 128:
                self._xx += x*x
                self._xr += x*(audit.z_clean-response(x))
                self.xi_A = self._xr/self._xx if self._xx else 0.
        if self.real:
            self._update_bias(view, buy)
        x = view.x_t
        anchor = x-self.bias if self.real else response(x)
        features = (1., self.bias/self.scale) if self.real else (
            1., x, x*x, *(max(x-k, 0.) for k in (.35, .5, .65)))
        raw = WHOLE_SPACE
        point = anchor
        if self.prefix:
            design, labels = zip(*self.prefix)
            delta, band, self.press, self.loo_predictions = retro_adj(
                design, labels, features, alpha=self.alpha)
            point += delta
            raw = (band[0]+anchor, band[1]+anchor)
        self.pending[view.tick] = x, features, anchor, raw
        report = self._issue(view, point, raw, "direct")
        self.raw_intervals.append(raw)
        self.wrapped_intervals.append((report.band_low, report.band_high))
        return report


class _Flat(imm.A3):
    """The Wave 1 reference, including its own rollback and hard support."""
    forced = ()
    silent = False

    def _acquire(self, view, buy, atoms, q):
        if self.forced:
            for probe in self.forced:
                self.state = self._assimilate(self.state, probe)
            return self.forced
        if self.silent and self.scheduled and view.tick == 1 and view.remaining_probe_cap:
            # Proactive lattice even when innovations vanish, with the same
            # phase, cap and opportunities on the matched silent null.
            stride = view.remaining_ticks / view.remaining_probe_cap
            start = (self.phase-1) % int(stride)
            self._schedule = {1+start+int(i*stride): f"std_{i%2}"
                              for i in range(view.remaining_probe_cap)}
            self.scheduled = False
        return super()._acquire(view, buy, atoms, q)


class A3(Controller):
    arm = "A3"

    def _reset(self):
        self.engine = _Flat(probe_phase=self.phase, reference_noise=self.reference_noise, real=self.real,
                            split_grid=self.split_grid, ledger=self.ledger, dev_pool=self.pool,
                            scheduled=self.scheduled, alarm_threshold=self.threshold)
        self._init_native()

    def _init_native(self):
        self.engine.silent = self.silent
        if self.fitted_grid is not None:
            self.engine.model = _fitted_model(tuple(map(tuple,self.fitted_grid)))
            self.engine.state = self.engine.model.initial(factored=self.arm != "A3")
        if self.real:
            # The response model is in local residual coordinates. Keep the
            # public ledger in native units, including unrounded audits.
            self.origins = {}
            self.correction = 0.
            self.engine.scheduled = False
            self.engine.ledger = OneSidedGroupLedger()
            self.engine.proposer = PrequentialBandProposer(self.pool, cold_quantile=self.train_quantile)

    def _native(self, view, buy):
        """Use the prefix estimate as a moving origin, 0.3 latent units per
        tolerance. Paid discrepancies shift this origin and measure V. A
        synthetic hinge or polarity is not a physical label on real data.
        """
        s = self.scale/.30
        t = view.tick
        probes = ()
        if view.legal_probes and ((t-1) % 6 == 0 or (
                t == 2 and not self.origins[1][1])):
            p = buy(view.legal_probes[0])
            if p.value is not None:
                self.correction = p.value
                probes = (replace(p, value=p.value/s, probe_id="std_0", level_or_mode=0.),)
        origin = view.x_t - self.correction
        self.origins[t] = origin, bool(probes)

        def latent(old, value):
            return .6+(value-self.origins[old][0])/s

        audits = []
        for a in view.new_audits:
            self.ledger.audit(a.tick, a.z_clean)
            self.proposer.audit(a.tick, a.z_clean)
            audits.append(replace(a, z_clean=latent(a.tick, a.z_clean)))
        # A prediction (corrected or otherwise) is not an independent sensor.
        y = None if view.prev_y_obs is None else latent(t-1, view.prev_y_obs)
        inner = replace(view, new_audits=tuple(audits), x_t=1., legal_probes=(),
                        prev_y_obs=y, thresholds=tuple(latent(t,c) for c in view.thresholds))
        self.engine.forced = probes
        r = self.engine(inner, buy)
        # Train scores are standardized by native task scale. Hull the
        # resulting proposal with the posterior clean mixture.
        point = origin+s*(r.z_hat-.6)
        lo, hi = self.proposer.propose(point, self.scale, r.source_role, view.demand_bin)
        self.proposer.register(t, point, self.scale, r.source_role, view.demand_bin)
        base = (min(lo, origin+s*(r.base_low-.6)), max(hi, origin+s*(r.base_high-.6)))
        return self._issue(view, point, base, r.source_role, r.alarm_class, r.write_mask)

    def _step(self, view, buy):
        e = self.engine
        e.forced = self.forced
        r = self._native(view, buy) if self.real else e(view, buy)
        self.odds, self.xi_A = e.odds, e.xi_A
        if self.arm == "A3":
            probabilities = e.sensor_probabilities
            drift = max(probabilities, key=probabilities.get) in ("ramp+", "ramp-")
        else:
            drift = e.jump_log_lr < 0
        self.subtype = "drift" if drift else "jump"
        return r


@dataclass(slots=True)
class _Evidence:
    tick: int
    x: float
    prior: imm._State
    likelihood: np.ndarray
    probes: tuple
    sensor: tuple
    atoms: np.ndarray
    version: int
    boundary: np.ndarray | None = None
    y: float | None = None
    audit: float | None = None


@lru_cache(maxsize=2)
def _joint(split):
    return imm.JointIMM(imm.LAWS + imm.SPLITS if split else imm.LAWS)


@lru_cache(maxsize=1)
def _fitted_model(grid):
    """Plug dev-only tied component estimates into both joint competitors."""
    model = imm.JointIMM(tuple((theta,.5) for theta in grid[0]))
    for name, prior in zip(("bias_pos", "gain_low", "polarity"), grid[1:], strict=True):
        model.reset_mean[model.sensors.index(name)::model.nv] = prior
    return model


class _Factored(_Flat):
    """Discrete sticky pair scheduler with one Gaussian per V, shared over H.

    Recompute the shared sensor posterior and discrete path from the
    pre-audit checkpoint. Historical issues, prices and selective writes
    remain immutable, separate from this reversible shadow inference.
    """
    def __init__(self, owner):
        self.arm = owner.arm
        self.phase = owner.phase
        self.ledger, self.proposer = owner.ledger, owner.proposer
        self.reference_noise, self.alarm_threshold = owner.reference_noise, owner.threshold
        self.scheduled, self.silent = owner.scheduled, owner.silent
        self.real, self.delay = owner.real, owner.delay
        self.model = m = _joint(owner.split_grid)
        self.state = m.initial(factored=True)
        self.alarm_masses = np.array([1., 0., 0., 0.])
        self.probe_values = {}
        self.cache = _SignedCache() if owner.records else None
        self.candidates = {} if self.real or self.delay else {
            role: PrequentialBandProposer() for role in ("sibling", "fallback")}
        self._pairs = deque(maxlen=64)
        self._schedule = {}
        self._reportable = np.array([k == .5 for _, k in m.laws])
        self.frames = deque(maxlen=32)
        self._xx = self._xr = self.xi_A = 0.
        self.scope = ScopeRecut()
        self.dispatch = Dispatch(owner.records or (LogicalRecord(1., 0.),),
                                 consolidate=self.arm != "A6", object_mode=owner.object_mode)
        self.role = "direct"
        self.sensor = (0., 1., .005**2, 0., .002**2)
        self.law = 0
        self.repairs, self.forks = [], {}
        self.confirmed = {}
        self.odds = self.jump_log_lr = 0.
        self._last = {}
        jump = (*imm.FAULTS, "offset", "discrepancy")
        self._odds_map = np.array([[k in subset for k in m.names*7]
                                   for subset in (jump, ("ramp+", "ramp-"))], float)
        self.frozen = False
        self._last_audit = 0
        self._predicted = None
        self._common_guard = self._direct_guard = False
        self._nv = m.nv
        self._ratios = deque(maxlen=20)
        self._branch = None
        if self.delay:
            # Soft phase probabilities are distinct from the ledger's
            # worst-case reserves. A Gaussian reading excludes no phase.
            self._phase_checkpoint = 0
            self.phase_prior = dict.fromkeys(self.ledger.debts, 1./20)

    def _targets(self, x):
        atoms = self.model.targets(x, self.xi_A)
        if self._branch is not None:
            atoms[self._branch] = self.scope.predict(x)
        return atoms

    def _probe_design(self, name):
        if name == "boundary_1":
            return self._targets(1.).repeat(self._nv), imm.R
        return super()._probe_design(name)

    def _mandatory(self, view):
        if self.delay:
            return super()._mandatory(view)
        return WHOLE_SPACE if self._direct_guard else (inf,-inf)

    def _record_pair(self, frame, residual):
        self._pairs.append((frame.tick, frame.x, frame.audit))

    def _ingest(self, view):
        if not self.frames:
            if view.tick != 1 or view.new_audits or view.prev_y_obs is not None:
                raise ValueError("invalid public prefix")
            return None
        last = self.frames[-1]
        if last.tick != view.tick-1 or (view.prev_y_obs is None and not self.real):
            raise ValueError("missing previous observation")
        last.y = view.prev_y_obs
        earliest, pair = last.tick, None
        for a in view.new_audits:
            if not self._last_audit < a.tick < view.tick or view.tick-a.tick > len(self.frames):
                raise ValueError("audit out of order or outside rollback window")
            self._last_audit = a.tick
            frame = self.frames[a.tick-view.tick]
            self.ledger.audit(a.tick, a.z_clean)
            self.proposer.audit(a.tick, a.z_clean)
            for candidate in self.candidates.values():
                candidate.audit(a.tick, a.z_clean)
            self.frozen = self.ledger.model_escape
            if self.frozen:
                continue
            frame.audit = a.z_clean
            earliest = min(earliest, a.tick)
            pair = frame.x, a.z_clean
            if not self.delay:
                self._learn_a(frame)

        # Replace the provisional ordinary reading. Each paid read is
        # re-applied once with its original design before that tick's Y.
        frames = [self.frames[i] for i in range(earliest-view.tick, 0)]
        if earliest <= 128 and self._xx:
            for frame in frames:
                frame.atoms[0] = response(frame.x, xi=self.xi_A)
        m = self.model
        self.state, before, self._predicted = m.replay_factored(
            frames[0].prior, frames, sd=self.clean_sd,
            reference_noise=self.reference_noise, forecast_next=True, engine=self)

        # Bayes factor for the newly released ordinary innovation, conditional
        # on standards. Old factors record what was known when Y arrived.
        if getattr(self,"_prepared_prediction",None) is self._predicted:
            innovation = float(self._replay_work[-self._nv-1])
        else:
            def log_odds(state):
                jump, ramp = self._odds_map @ state.weights
                return log(max(1.e-300,jump)) - log(max(1.e-300,ramp))
            innovation = log_odds(self.state)-log_odds(before)
        self._ratios.append(innovation)
        self.jump_log_lr = sum(self._ratios)
        return pair

    def _diagnose(self):
        masses = self.alarm_masses = self._finish_alarm()
        if self.arm == "A4":
            # Each marginal detector may write regardless of the other.
            odds = [(masses[i]+masses[3])/max(1.e-300, masses[0]+masses[3-i]) for i in (1,2)]
            self.odds = float(max(odds))
            mask = frozenset(axis for axis,o in zip("HV",odds) if o > self.alarm_threshold)
            return ("BOTH" if len(mask)==2 else next(iter(mask), "NONE")), mask
        if self.odds <= self.alarm_threshold:
            return "NONE", frozenset()
        alarm, self.odds = imm.classify_alarm(masses, self.alarm_threshold)
        return alarm, frozenset("HV" if alarm == "BOTH" else alarm if alarm in ("H","V") else "")

    @staticmethod
    def _read_sensor(sensor, z, y, variance):
        b,g,p,c,d = sensor
        a, h = p + c*z, c + d*z
        s = variance + a + h*z
        e = (y-b-g*z)/s
        return b+a*e, g+h*e, p-a*a/s, c-a*h/s, d-h*h/s

    def _sensor_update(self, sensor, frame, audit=True):
        b,g,p,c,d = sensor
        sensor = b,g,p+.005**2,c,d+.002**2
        for probe in frame.probes:
            if probe.probe_id != "boundary_1" and probe.value is not None:
                sensor = self._read_sensor(sensor, float(probe.probe_id=="std_1"),
                                           probe.value, self.reference_noise**2)
        if audit and frame.audit is not None and frame.y is not None:
            sensor = self._read_sensor(sensor, frame.audit, frame.y, imm.R)
        return sensor

    def _repair(self, view, alarm, mask):
        t = view.tick
        if self.frozen:
            return frozenset()
        if not mask and alarm != "UNKNOWN":
            self.sensor = self._sensor_update(self.sensor, self.frames[-1], False)
            self.forks.clear()
            return mask
        m = self.model
        p = self._alarm_weights.reshape(-1,self._nv)
        h, v = int(p.sum(1).argmax()), int(p.sum(0).argmax())
        if alarm == "UNKNOWN":
            # H fork carries the old sensor. V fork keeps the old law.
            # Continue the speculative filter on independently witnessed
            # standards until one of the hypotheses is confirmed.
            if not self.forks:
                self.forks = {"tick": t, "H": (h,self.sensor),
                              "V": (self.law,v,(*self.state.mean[v],.01**2,0.,.01**2))}
            else:
                _, old = self.forks["H"]
                law, mode, jump = self.forks["V"]
                self.forks["H"] = h, self._sensor_update(old,self.frames[-1],False)
                self.forks["V"] = law,mode,self._sensor_update(jump,self.frames[-1],False)
            return frozenset()
        proposed = {"H": h, "V": v}
        changed = frozenset(axis for axis in mask if axis not in self._last
                            or self._last[axis][0] != proposed[axis]
                            or t-self._last[axis][1] > 20)
        if not changed:
            return changed
        for axis in changed:
            self._last[axis] = proposed[axis], t
        mask = frozenset("HV") if self.arm == "A5" else changed
        # Include a t-20 audit and the earliest unresolved fork, up to
        # the capacity of the public rollback buffer.
        first = min(t-20,self.forks.get("tick",t))
        block = [f for f in self.frames if f.tick >= first]
        checkpoint = block[0].sensor
        if self.arm == "A5":
            self.xi_A = self._xx = self._xr = 0.
            self.law = 0
            self.sensor = (0., 1., .005**2, 0., .002**2)
        if "H" in mask:
            # Replay the law choice against the clean suffix. Compare a
            # deferred branch only when another posterior path has not
            # ruled it out. No H write can roll back a V checkpoint.
            if self.forks:
                alternative = self.forks["H"][0]
                if p.sum(1)[alternative] > .1:
                    audited = [f for f in block if f.audit is not None and
                               f.tick >= self.forks["tick"]]
                    if audited:
                        h = min((h,alternative),key=lambda j:sum(
                            (f.atoms[j]-f.audit)**2 for f in audited))
            self.law = h
            self.confirmed["H"] = (t, m.laws[h], self.xi_A)
        if "V" in mask:
            name = m.sensors[v]
            b,g = m.reset_mean[v]
            if self.forks and self.forks["V"][1] == v and self.arm != "A5":
                b,g = self.forks["V"][2][:2]
            elif name in ("ramp+", "ramp-", "discrepancy"):
                b,g = map(float, self.state.mean[v])
            # Estimate the jump boundary using clean anchors. Do not update
            # from earlier observations through the new sensor.
            delta = []
            for f in block:
                reads = [(float(a.probe_id=="std_1"), a.value) for a in f.probes
                         if a.probe_id!="boundary_1" and a.value is not None]
                if f.audit is not None and f.y is not None:
                    reads.append((f.audit, f.y))
                delta.append(sum((y-checkpoint[0]-checkpoint[1]*z)**2 -
                                 (y-b-g*z)**2 for z,y in reads))
            k = int(np.argmax(np.cumsum(delta[::-1])))
            start = len(block)-k-1
            # The shadow estimates locate the boundary only. Replay each
            # reading once from the unconditioned reset prior.
            b,g = m.reset_mean[v]
            P = m.reset_cov[v]
            sensor = (b,g,P[0,0],0.,P[1,1])
            for f in block[start:]:
                if m.drift[v] and abs(sensor[0]) < .4:
                    sensor = (sensor[0]+m.drift[v],*sensor[1:])
                sensor = self._sensor_update(sensor, f)
            self.sensor = sensor
            self.confirmed["V"] = (t, name, sensor)
            # The committed instrument lives in self.sensor. Installing this
            # second fit in the shadow posterior would count its reads twice.
        self.repairs.append(dict(tick=t, checkpoint=block[0].tick-1, writes=sorted(mask),
                                 shadow=bool(self.forks), replay=len(block), law=h,
                                 sensor=m.sensors[v], jump_log_lr=self.jump_log_lr))
        self.forks.clear()
        return mask

    def _phase_map(self, support):
        """Marginalize the known duration graph using public read likelihoods.

        The two physical laws are the first two atoms at x=1. Integrate out
        the sensor, then replace the generic sticky law prior by the uniform
        phase prior and the specified duration transitions. A delayed audit
        advances the checkpoint, and the remaining suffix is refiltered.
        """
        m = self.model
        weights = self.phase_prior
        for f in self.frames:
            if f.tick <= self._phase_checkpoint:
                continue
            if len(support)==1 and f.audit is None:
                return next(iter(support))
            prior = (m.transition @ f.prior.weights).reshape(-1,self._nv).sum(0)
            density = f.likelihood.reshape(-1,self._nv)[:2] @ prior
            like = {.6:float(density[0]), 1.2:float(density[1])}
            successor = {}
            mass = dict.fromkeys((.6,1.2),0.)
            for state, p in weights.items():
                edges = tuple(self.ledger._edges(state, f.tick))
                for z, dest in edges:
                    if f.audit is not None and z != f.audit:
                        continue
                    w = p*max(like[z],1.e-100)/len(edges)
                    mass[z] += w
                    successor[dest] = successor.get(dest,0.) + w
            total = sum(successor.values())
            weights = {key:max(1.e-100,w/total) for key,w in successor.items()}
            if f.audit is not None:
                self.phase_prior = weights
                self._phase_checkpoint = f.tick
        return max(sorted(support),key=mass.get)

    def _route(self, view, atoms, fallback, q=None):
        t, d = view.tick, view.demand_bin
        if self.delay and not self.frozen:
            support = self.ledger.support(t)
            if support:
                # Project the posterior onto the finite clean support. No
                # posterior truncation changes the hard ledger.
                z = self._phase_map(support)
                return "direct", z, (z, z), 0.

        if (self.state is getattr(self,"_prepared_prediction",None) and
                len(atoms)==len(imm.LAWS) and not self.delay):
            p = self._replay_law
        else:
            p = self._mode_weights(view, atoms).reshape(-1,self._nv).sum(1)
        # Single-row inverse CDF, with the same outward rounding as _bands.
        if q is None:
            q = self.proposer.quantile("direct", d)
        mean, sd, lo, hi = imm._single_band(p, atoms, q)
        base = lo, hi
        best = ("direct", mean, base, sd)
        if self._common_guard or not self.candidates or not 0 <= view.x_t <= 1:
            return best
        # Direct certified actions already minimize marginal risk. Other
        # roles can only improve a hold on the sorted threshold grid.
        direct = WHOLE_SPACE if self._direct_guard else base
        cuts = view.thresholds
        if bisect_left(cuts, direct[0]) == bisect_left(cuts, direct[1]):
            return best
        # Integrate each atom's wrong decisions by binary search. Holds and
        # errors are counted in threshold units, with a common denominator.
        law, weights = atoms.tolist(), p.tolist()
        ranks = [bisect_left(cuts,z) for z in law]
        def risk(band):
            left, right = bisect_left(cuts,band[0]), bisect_left(cuts,band[1])
            return HOLD_COST*(right-left) + sum(w*max(left-i, i-right, 0)
                                               for i,w in zip(ranks,weights))
        lowest = risk(direct)
        for role, proposal in self.candidates.items():
            if proposal.count(role, d) < 9 or (role == "sibling" and not self._reportable[self.law]):
                continue
            point = law[self.law] if role == "sibling" else fallback
            band = proposal.propose(point, sd, role, d)
            cost = risk(self.ledger.preview(t, band, d, role))
            if cost < lowest:
                best, lowest = (role, point, band, sd), cost
        return best

    def __call__(self, view, buy):
        self._sim_cpu = self._sim_wall = 0.
        t = view.tick
        pair = self._ingest(view)
        debt = None
        if not self.delay:
            debt, self._common_guard, self._direct_guard = self.ledger.routing_status(
                view.demand_bin, self.role)
        requested = self.dispatch.nearest(self.xi_A)
        self.operation = (t, view.x_t, pair, debt, requested)
        cached = self.dispatch.step(t, view.x_t, pair, debt=debt, requested=requested)
        if (t % 128 == 0 and not self.frozen and self._pairs and
                any(abs(z-response(x,xi=self.xi_A)) > 1.e-9 for _,x,z in self._pairs)
                and self.scope.consider(t, self._pairs)):
            self._reportable |= np.array([k==self.scope.knot for _,k in self.model.laws])
        prior = self.state
        m = self.model
        predicted = self.state = (self._predicted if self._predicted is not None
                                  else m.predict_factored(prior))
        self._prepare_alarm(prior)
        # A committed slope participates in the actual posterior mixture,
        # only on its provisional branch and only after the sleep tick.
        self._branch = None
        if self.scope.version and t > self.scope.commits[-1]["tick"]:
            self._branch = next((i for i,(a,k) in enumerate(m.laws)
                           if k == self.scope.knot and a*self.scope.slope > 0),
                          1 if self.scope.slope > 0 else 2)
        branch = self._branch
        atoms = self._targets(view.x_t)
        q = self.proposer.quantile("direct", view.demand_bin)
        probes = self._acquire(view, buy, atoms, q)
        boundary = self._targets(1.) if any(p.probe_id=="boundary_1" for p in probes) else None
        self.frames.append(_Evidence(t, view.x_t, prior, self._emission(predicted),
                                     probes, self.sensor, atoms, self.scope.version, boundary))
        alarm, mask = self._diagnose()
        writes = self._repair(view, alarm, mask)
        # Dispatch returns a nonempty float64 vector in logical order.
        # Retain alias multiplicity and the same reduction order.
        fallback = float(cached[0]) if len(cached)==1 else float(cached.sum())/len(cached)
        role, point, base, scale = self._route(view, atoms, fallback, q)
        if branch is not None and (role == "direct" or (role == "sibling" and self.law == branch)):
            previous = atoms.copy()
            previous[branch] = self.scope.parent(view.x_t)
            old_role, old_point, old_base, _ = self._route(view, previous, fallback, q)
            if (old_role,old_point,old_base) != (role,point,base):
                self.scope.predict(view.x_t, tick=t)
                self.scope.dependencies[-1].update(old_point=old_point,new_point=point,
                                                   old_band=old_base,new_band=base)
        self.role = role
        args = t, base, view.demand_bin, role
        if self.delay:
            full = self.ledger.is_full_cover(t, self.ledger.preview(*args))
        band = self.ledger.issue(*args)
        if not self.delay:
            full = band == WHOLE_SPACE
        self.proposer.register(t, point, scale, role, view.demand_bin)
        # Register shadow forecasts before the audit so unused sources can
        # acquire calibration scores without exploratory issues.
        for name, candidate in self.candidates.items():
            z = float(atoms[self.law]) if name == "sibling" else fallback
            candidate.register(t, z, scale, name, view.demand_bin)
        actions = (certified_actions(*band, view.thresholds) if self.cache is None else
                   self.cache.actions(point, band, view.thresholds, self.dispatch,
                                      requested or 0, cached[0]))
        return DecisionReport(t, point, *band, *base, role, actions,
                              full, band != base, alarm, writes, t, self.ledger.model_escape, 0., 0.)


class A8(A3):
    arm = "A8"

    def _reset(self):
        self.engine = _Factored(self)
        self.dispatch = self.engine.dispatch
        self.scope = self.engine.scope
        self._init_native()


class A4(A8):
    arm = "A4"


class A5(A8):
    arm = "A5"


class A6(A8):
    arm = "A6"


class A7(A8):
    arm = "A7"


CONTROLLERS = {c.arm: c for c in (A1,A2,A3,A4,A5,A6,A7,A8)}


def make_controller(arm, *, scenario="main", probe_phase=1, **kwargs):
    return CONTROLLERS[arm](scenario=scenario, probe_phase=probe_phase, **kwargs)
