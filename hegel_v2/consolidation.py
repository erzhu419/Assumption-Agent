"""Protected compilation of the R6 slope bank and audited hinge re-cuts.

The only arithmetic program admitted to the bank is response(x, xi). Its
quadratic term is shared, so differences of margins are affine. The bank
can receive a common audited training pair. An individual query *reads*
one or more logical records, it never trains just a representative.
The public group ledger stays outside this quotient.
"""
from __future__ import annotations

import sys
from bisect import bisect_left
from copy import copy
from dataclasses import dataclass, fields, is_dataclass
from math import isfinite

import numpy as np

from .contracts import PROBE_COST, PROBE_IDS, R6_SLEEP_PERIOD, R6_THRESHOLDS, SIGMA_OBS
from .env import SPLIT_GRID, response
from .theorems import preserves_probe_menu


def signed_fifo_kernel_step(margins, previous, current, linear=1., quadratic=0.):
    """Renew signed margins in place for a scalar or a column of forecasts."""
    delta = current - previous
    if not (type(quadratic) is float and quadratic == 0. and
            type(linear) is float and linear == 1.):
        delta = delta * (linear + quadratic * (current + previous))
    margins += delta
    return margins


def affine_extrema(rule, box=(0., 1.)):
    """Exact box extrema of intercept + slope @ x (scalar or vector)."""
    intercept, slope = rule
    a = np.atleast_1d(np.asarray(slope, float))
    lo, hi = np.broadcast_arrays(*box, a)[:2]
    if (a.ndim != 1 or a.shape != lo.shape or not isfinite(intercept)
            or not np.isfinite([a, lo, hi]).all() or np.any(lo > hi)):
        raise ValueError("invalid affine certificate domain")
    return (float(intercept + np.minimum(a*lo, a*hi).sum()),
            float(intercept + np.maximum(a*lo, a*hi).sum()))


def affine_margin(old, new, box=(0., 1.), *, rho=0.):
    """Sufficient sign certificate, preserving exact ties for identical rules."""
    if not 0 <= rho < float("inf"):
        raise ValueError("invalid numerical allowance")
    lo, hi = affine_extrema(old, box)
    delta = new[0] - old[0], np.subtract(new[1], old[1])
    error = max(map(abs, affine_extrema(delta, box)))
    return error == 0. or max(lo, -hi) > error + rho


def smooth_margin(old, new, net, epsilon, lipschitz, *, box=(0., 1.), rho=0.):
    """One-dimensional epsilon-net proof with supplied analytic bounds.

    lipschitz bounds both the old gap and the difference, or is the pair
    (L_old, L_difference). No empirical slope is promoted to a bound.
    """
    points = np.sort(np.asarray(net, float))
    l_old, l_diff = np.broadcast_to(lipschitz, (2,))
    a, b = box
    if (points.ndim != 1 or not len(points) or not np.isfinite(points).all()
            or not np.isfinite([a, b, l_old, l_diff, epsilon, rho]).all()
            or min(l_old, l_diff, epsilon, rho) < 0 or a > b
            or points[0] < a or points[-1] > b):
        raise ValueError("invalid smooth certificate domain")
    radius = max(points[0]-a, b-points[-1], np.diff(points).max(initial=0.)/2)
    if radius > epsilon + 2*np.spacing(max(1., abs(a), abs(b))):
        return False
    epsilon = max(epsilon, radius)
    gaps = np.asarray([old(x) for x in points])
    delta = np.asarray([new(x) for x in points]) - gaps
    if not np.isfinite([gaps, delta]).all():
        return False
    error = abs(delta).max() + l_diff*epsilon
    return bool(error == 0. or max(gaps.min(), -gaps.max()) - l_old*epsilon > error + rho)


def preserves_diagnostics(old, new):
    """Strong binary Gaussian check. Retaining total information alone fails."""
    def information(menu):
        return {name: ((p.mean1-p.mean0)/p.sigma)**2 for name, p in menu.items()}

    return (all(p.sigma > 0 and isfinite(p.sigma) for p in (*old.values(), *new.values()))
            and information(old) == information(new) and preserves_probe_menu(old, new))


def _labels(keys):
    classes = {}
    return tuple(classes.setdefault(key, len(classes)) for key in keys)


def refine_partition(outputs, successors):
    """Greatest stable equivalence with a fixed order of transition labels."""
    p = _labels(outputs)
    if len(successors) != len(p) or any(not 0 <= j < len(p) for row in successors for j in row):
        raise ValueError("successor outside state graph")
    while True:
        refined = _labels((k, tuple(p[j] for j in row)) for k, row in zip(p, successors))
        if p == refined:
            return p
        p = refined


@dataclass(frozen=True, slots=True)
class Rule:
    """Logical tags, pending audit identities and ordered successor addresses.

    Empty successors denote self-loops. Otherwise use one successor per
    named probe, then clean audit and timeout. Sensor maps describe the
    diagnostic experiments, not extra independent observations.
    """
    guard: tuple = (0., 1.)
    protected: tuple = ((0., 1.),)
    dependencies: tuple = ("xi", "sensor", "margin")
    probes: tuple = PROBE_IDS
    sensor: tuple = (0., 1.)
    groups: tuple = (("all",),)
    pending: tuple = ()
    successors: tuple = ()

    @property
    def kernel(self):
        return ("base+xi*x", self.guard, self.dependencies, self.probes)

    def edges(self, i):
        return self.successors or (i,)*(len(self.probes)+2)


@dataclass(frozen=True, slots=True)
class _Kernel:
    expression: str
    guard: tuple
    dependencies: tuple
    probes: tuple

    def applies(self, x):
        return self.guard[0] <= x <= self.guard[1]

    def probe(self, name, sensor, xi):
        if name not in self.probes:
            raise ValueError("unavailable reference")
        z = .6 + xi if name == "boundary_1" else float(name == "std_1")
        return sensor[0] + sensor[1]*z, SIGMA_OBS, PROBE_COST


@dataclass(slots=True)
class _Row:
    # During bulk replay these four fields can be parallel columns.
    xx: float | np.ndarray
    xr: float | np.ndarray
    variance: float | np.ndarray
    xi: float | np.ndarray
    version: int
    debt: tuple | None

    def update(self, audit, debt):
        self.variance += .005**2
        if audit is not None:
            x, residual = audit
            xx = self.xx + x*x
            ratio = self.xx/xx
            self.variance *= ratio*ratio
            self.xx = xx
            self.xr += x*residual
            self.xi = self.xr / xx
        if debt is not None:
            self.debt = debt
        self.version += 1

    def signature(self):
        return self.xx, self.xr, self.variance, self.xi, self.version, self.debt


class _Bank:
    """A complete candidate dispatch path. No array resizing after install."""

    def __init__(self, rules, rows, classes, live, object_mode, thresholds, tick=0):
        self.rules = rules
        self.kernel_ids = np.array(_labels(rule.kernel for rule in rules), dtype=np.intp)
        self.kernels = tuple(_Kernel(*k) for k in dict.fromkeys(r.kernel for r in rules))
        self.classes = np.array(classes, dtype=np.intp)
        # Every representative is a logical address, not a hot array offset.
        reps = {}
        for i, cls in enumerate(classes):
            reps.setdefault(cls, i)
        self.active_idx = np.array([i for cls, i in reps.items() if cls in live], dtype=np.intp)
        self.slots = np.full(len(reps), -1, dtype=np.intp)
        self.slots[self.classes[self.active_idx]] = np.arange(len(self.active_idx))
        self.live = frozenset(live)
        self._clean_epoch = False
        self.cold = {cls: rows[i] for cls, i in reps.items() if cls not in live}
        self.awake = {}
        self.wake_points = {}
        self.wake_margins = {}
        self.tape = []
        self.tape_start = tick
        self.thresholds = thresholds
        self.margins = np.empty((len(self.active_idx), len(thresholds)))
        self.margins[:] = -thresholds
        self.previous = np.zeros((len(self.active_idx), 1))
        hot = [rows[i] for i in self.active_idx]
        self.objects = hot if object_mode else None
        if not object_mode:
            self.u = np.array([(r.xx, r.xr) for r in hot], float)
            self.columns = tuple(self.u.T)
            self.P = np.array([r.variance for r in hot], float)
            self.q = np.array([r.xi for r in hot], float)
            self.debt = np.array([r.debt for r in hot], float)
            self.versions = np.array([r.version for r in hot], np.int64)
            # A common audit preserves identical design weights and
            # variances, even when the fitted residuals remain distinct.
            self.common_scale = len(hot) > 1 and all(
                r.xx == hot[0].xx and r.variance == hot[0].variance for r in hot)
        self.seen = np.zeros(len(rows), bool)
        self.identity = len(hot) == len(rows)
        self.full_slots = self.slots[self.classes]

    def rotate(self, tick):
        """Reinstall exactly the certified partition when the hot set is stable."""
        other = copy(self)
        for field, value in vars(self).items():
            if isinstance(value, np.ndarray) and field != "thresholds":
                setattr(other, field, value.copy())
        if other.objects is None:
            other.columns = tuple(other.u.T)
        other.seen.fill(False)
        if not other.cold:
            other.tape_start, other.tape = tick, []
        return other

    def renew(self, x, rebase):
        """Maintain all threshold margins on the hot rows, before gathering IDs."""
        if self.objects is None and len(self.q) == 1 and not self.awake:
            # Avoid allocating multiple length-one vectors in a sparse epoch.
            point = response(x, xi=float(self.q[0]))
            if rebase:
                np.subtract(point, self.thresholds, out=self.margins[0])
            else:
                signed_fifo_kernel_step(self.margins, float(self.previous[0, 0]), point)
            self.previous[0, 0] = point
            return np.array([point])
        if self.objects is None:
            points = response(x) + self.q*x
        else:
            points = np.array([response(x, xi=r.xi) for r in self.objects])
        column = points[:, None]
        if rebase:
            # Bound numerical drift to one FIFO lifetime. This is also the
            # canonical reconstruction on a cold hit or a changed hot set.
            np.subtract(column, self.thresholds, out=self.margins)
        else:
            signed_fifo_kernel_step(self.margins, self.previous, column)
        self.previous[:] = column
        for cls, row in self.awake.items():
            point = response(x, xi=row.xi)
            if rebase:
                np.subtract(point, self.thresholds, out=self.wake_margins[cls])
            else:
                signed_fifo_kernel_step(self.wake_margins[cls], self.wake_points[cls], point)
            self.wake_points[cls] = point
        return points

    def row(self, cls):
        slot = self.slots[cls]
        if slot < 0:
            if cls in self.awake:
                return _Row(*self.awake[cls].signature())
            # Make an independent copy. A failed sleep proof must never
            # advance the archived state or alter its replay cursor.
            r = _Row(*self.cold[cls].signature())
            for i in range(r.version-self.tape_start, len(self.tape)):
                pair, debt = self.tape[i]
                r.update(pair, debt)
            return r
        if self.objects is not None:
            return _Row(*self.objects[slot].signature())
        return _Row(*self.u[slot].tolist(), float(self.P[slot]), float(self.q[slot]),
                    int(self.versions[slot]), tuple(self.debt[slot].tolist()))

    def expand(self):
        """Reconstruct a dirty epoch without mutating any archived cursor."""
        if (self.objects is not None or len(self.cold) < 2 or
                any(r.version != self.tape_start for r in self.cold.values())):
            return [self.row(cls) for cls in range(len(self.slots))]
        # All still-cold rows owe the same suffix. Vectorize across rows,
        # never across ticks, so every rounding step matches scalar wakeup.
        values = np.array([(r.xx, r.xr, r.variance, r.xi) for r in self.cold.values()])
        batch = _Row(*values.T, self.tape_start, None)
        for audit, debt in self.tape:
            batch.update(audit, debt)
        restored = {}
        for cls, xx, xr, variance, xi in zip(self.cold, batch.xx, batch.xr,
                                             batch.variance, batch.xi, strict=True):
            debt = self.cold[cls].debt if batch.debt is None else batch.debt
            restored[cls] = _Row(float(xx), float(xr), float(variance), float(xi),
                                 batch.version, debt)
        return [restored[cls] if cls in restored else self.row(cls)
                for cls in range(len(self.slots))]

    def update(self, audit, debt):
        if self.objects is None and len(self.q) == 1:
            variance = float(self.P[0]) + .005**2
            if audit is not None:
                x, residual = audit
                old = float(self.u[0, 0])
                xx = old + x*x
                ratio = old/xx
                variance *= ratio*ratio
                xr = float(self.u[0, 1]) + x*residual
                self.u[0, 0], self.u[0, 1] = xx, xr
                self.q[0] = xr/xx
            self.P[0] = variance
            if debt is not None:
                self.debt[0] = debt
            self.versions[0] += 1
        elif self.objects is None:
            if audit is None:
                self.P += .005**2
            else:
                x, residual = audit
                weights, residuals = self.columns
                if self._clean_epoch and self.common_scale:
                    # Broadcast the certified common recurrence once.
                    old = float(weights[0])
                    xx = old + x*x
                    ratio = old/xx
                    self.P.fill((float(self.P[0]) + .005**2)*(ratio*ratio))
                    weights.fill(xx)
                else:
                    self.P += .005**2
                    xx = weights + x*x
                    self.P *= np.square(weights/xx)
                    weights[:] = xx
                residuals += x*residual
                np.divide(residuals, xx, out=self.q)
            if debt is not None:
                self.debt[:] = debt
            self.versions += 1
        else:
            for r in self.objects:
                r.update(audit, debt)
        if self.cold:
            self.tape.append((audit, debt))
        if self.awake:
            for r in self.awake.values():
                r.update(audit, debt)


def _experiments(bank, rows):
    """Kernels and squared whitened separations for every pair sharing a read."""
    result = {}
    for name in PROBE_IDS:
        ids = [i for i, rule in enumerate(bank.rules) if name in rule.probes]
        means = [bank.kernels[bank.kernel_ids[i]].probe(name, bank.rules[i].sensor, rows[i].xi)[0]
                 for i in ids]
        d2 = np.square(np.subtract.outer(means, means)/SIGMA_OBS)
        result[name] = (ids, means, SIGMA_OBS, PROBE_COST, d2)
    return result


def _certified(old, new, rows):
    """Inductive certificate for this closed family of update programs."""
    if len(old.rules) != len(new.rules):
        return False
    compiled = [new.row(cls) for cls in new.classes]
    before, after = _experiments(old, rows), _experiments(new, compiled)
    for name, experiment in before.items():
        if experiment[:-1] != after[name][:-1] or not np.array_equal(experiment[-1], after[name][-1]):
            return False
    for i, (a, b) in enumerate(zip(old.rules, new.rules)):
        if (a.kernel != b.kernel or a.pending != b.pending or a.groups != b.groups
                or a.sensor != b.sensor or a.protected != b.protected
                or rows[i].signature() != compiled[i].signature()):
            return False
        # P, scale, debt and tags match. Both band endpoints and every
        # threshold margin therefore have the same affine difference.
        slope = compiled[i].xi - rows[i].xi
        if any(slope*lo != 0. or slope*hi != 0. for lo, hi in a.protected):
            return False
        if tuple(new.classes[j] for j in a.edges(i)) != tuple(new.classes[j] for j in b.edges(i)):
            return False
    return True


def _size(value, seen):
    """Resident Python and owned NumPy storage, counting shared objects once."""
    if id(value) in seen:
        return 0
    seen.add(id(value))
    size = sys.getsizeof(value)
    if isinstance(value, dict):
        return size + sum(_size(k, seen)+_size(v, seen) for k, v in value.items())
    if isinstance(value, (list, tuple, set, frozenset)):
        return size + sum(_size(v, seen) for v in value)
    if is_dataclass(value):
        return size + sum(_size(getattr(value, f.name), seen) for f in fields(value))
    return size + (_size(vars(value), seen) if hasattr(value, "__dict__") else 0)


def _readonly(array):
    """Expose live bank statistics without granting a public write path."""
    view = array.view()
    view.setflags(write=False)
    return view


class Dispatch:
    """Compiled bank with optional quotient, archive and object trace replay.

    Cold hits use a side cache until the next sleep. Each archived row's
    version is its cursor on one shared tape. A structural proposal forces
    full reconstruction and re-certification. Ordinary epochs can retain
    that tape, because the certified update program has not changed.
    """

    def __init__(self, records, *, consolidate=True, object_mode=False, rules=None,
                 thresholds=R6_THRESHOLDS):
        records = tuple(records)
        n = len(records)
        rules = (Rule(),)*n if rules is None else tuple(rules)
        if not n or len(rules) != n or any(
                not 0 < r.xx < float("inf") or not isfinite(r.xi) for r in records):
            raise ValueError("invalid bank")
        for i, rule in enumerate(rules):
            if (set(rule.probes) - set(PROBE_IDS) or len(rule.edges(i)) != len(rule.probes)+2
                    or any(not 0 <= j < n for j in rule.edges(i))
                    or not np.isfinite(rule.sensor).all()):
                raise ValueError("invalid probe or transition")
            for lo, hi in (rule.guard, *rule.protected):
                if not isfinite(lo) or not isfinite(hi) or lo > hi:
                    raise ValueError("invalid affine certificate domain")
        rows = [_Row(float(r.xx), float(r.x_residual), SIGMA_OBS**2/r.xx,
                     float(r.xi), 0, (0.,)*3) for r in records]
        self.consolidate, self.object_mode = consolidate, object_mode
        self.thresholds = np.array(thresholds, float, order="C")
        if self.thresholds.ndim != 1 or not np.isfinite(self.thresholds).all():
            raise ValueError("invalid threshold grid")
        self.thresholds.flags.writeable = False
        self._bank = _Bank(rules, rows, range(n), set(range(n)), object_mode, self.thresholds)
        # A fitted anchor requires more information than a single x in
        # [0,1] can provide. For unit-weight grids read every continuation.
        self._anchors = ()
        if n > 1 and all(r.xx > 1. for r in rows):
            self._anchors, self._addresses = zip(*sorted((r.xi, i) for i, r in enumerate(rows)))
        self.tick = self.evaluations = self.sleep_commits = self.failed_proofs = 0
        self.cold_hits = self.cold_reactivations = self.cold_replay_ticks = 0
        self.margin_updates = 0
        self._x = 0.

    def nearest(self, xi):
        """Select a training anchor from a public clean-prefix estimate.

        The search index is frozen at reset. Neither a lookup nor a search
        through this index requires reading the other *dynamic* records.
        """
        if not self._anchors:
            return None
        a = self._anchors
        i = bisect_left(a, xi)
        if i and (i == len(a) or xi-a[i-1] <= a[i]-xi):
            i -= 1
        return self._addresses[i]

    @property
    def margins(self):
        """Signed hot margins in active_idx order, with wake cache appended."""
        b = self._bank
        if not b.awake:
            return b.margins
        return np.vstack((b.margins, *b.wake_margins.values()))

    def margin_for(self, logical):
        """Borrow a margin vector for a record already read on this step."""
        b = self._bank
        slot = b.full_slots[logical]
        return b.margins[slot] if slot >= 0 else b.wake_margins[b.classes[logical]]

    @property
    def u(self):
        return _readonly(np.array([(r.xx, r.xr) for r in self._bank.objects])
                         if self.object_mode else self._bank.u)

    @property
    def P(self):
        return _readonly(np.array([r.variance for r in self._bank.objects])
                         if self.object_mode else self._bank.P)

    @property
    def q(self):
        return _readonly(np.array([r.xi for r in self._bank.objects])
                         if self.object_mode else self._bank.q)

    @property
    def debt(self):
        return _readonly(np.array([r.debt for r in self._bank.objects])
                         if self.object_mode else self._bank.debt)

    @property
    def versions(self):
        return _readonly(np.array([r.version for r in self._bank.objects])
                         if self.object_mode else self._bank.versions)

    @property
    def active_idx(self):
        return _readonly(self._bank.active_idx)

    @property
    def kernel_ids(self):
        return _readonly(self._bank.kernel_ids)

    def _wake(self, cls):
        b = self._bank
        if cls not in b.awake:
            b._clean_epoch = False
            self.cold_hits += 1
            self.cold_reactivations += 1
            self.cold_replay_ticks += self.tick-b.cold[cls].version
            b.awake[cls] = b.row(cls)
            del b.cold[cls]
            point = response(self._x, xi=b.awake[cls].xi)
            b.wake_points[cls] = point
            b.wake_margins[cls] = point - self.thresholds
            self.margin_updates += 1
        return b.awake[cls]

    def applicable(self, logical, x):
        b = self._bank
        return b.kernels[b.kernel_ids[logical]].applies(x)

    def probe_kernel(self, logical, name):
        """Recover a logical experiment before action, including cold probes."""
        b = self._bank
        rule = b.rules[logical]
        k = b.kernels[b.kernel_ids[logical]]
        if name not in k.probes:
            raise ValueError("unavailable reference")
        cls = b.classes[logical]
        b.seen[logical] = True
        row = self._wake(cls) if b.slots[cls] < 0 else b.row(cls)
        self.evaluations += 1
        return (*k.probe(name, rule.sensor, row.xi), rule.edges(logical)[k.probes.index(name)])

    def _sleep(self, proposal):
        old = self._bank
        # Compare classes at the epoch boundary. Reading a different alias
        # of a live class does not change the working set.
        if proposal is not None or set(old.classes[old.seen]) != old.live:
            old._clean_epoch = False
        if old._clean_epoch:
            # Common audit/debt updates preserve the last certificate by
            # induction. Retain the tape while archived rows still need it.
            self._bank = old.rotate(self.tick)
            self.sleep_commits += 1
            return
        rules = old.rules if proposal is None else tuple(proposal)
        if len(rules) != len(old.rules) or any(
                j < 0 or j >= len(rules) for i, r in enumerate(rules) for j in r.edges(i)):
            self.failed_proofs += 1
            return
        expanded = old.expand()
        rows = [expanded[cls] for cls in old.classes]
        self.cold_replay_ticks += sum(self.tick-r.version for r in old.cold.values())
        # Compile code first. An equal kernel ID is never proof that two
        # records have interchangeable filters or audit continuations.
        kernels = _labels(r.kernel for r in rules)
        outputs = [(k, r.groups, r.pending, r.protected, r.sensor, row.signature())
                   for k, r, row in zip(kernels, rules, rows)]
        classes = refine_partition(outputs, [r.edges(i) for i, r in enumerate(rules)])
        # A debt difference that can affect a future decision keeps the
        # states apart. Within every certified class use the upper envelope.
        maxima = np.zeros((max(classes)+1, len(rows[0].debt)))
        np.maximum.at(maxima, list(classes), [row.debt for row in rows])
        for row, cls in zip(rows, classes):
            row.debt = tuple(maxima[cls].tolist())
        live = {classes[i] for i in np.flatnonzero(old.seen)}
        candidate = _Bank(rules, rows, classes, live, self.object_mode, self.thresholds, self.tick)
        if not _certified(old, candidate, rows):
            self.failed_proofs += 1
            return
        candidate.renew(self._x, True)
        candidate._clean_epoch = True
        self._bank = candidate
        self.sleep_commits += 1

    def step(self, tick, x, audit=None, *, requested=None, proposal=None, debt=None):
        """Update all records, then read requested logical IDs in caller order.

        debt, if supplied, mirrors the external ledger's current all, bin and
        source reserves. Only that ledger can retire debt on audit arrival.
        """
        b = self._bank
        if tick != self.tick+1 or not isfinite(x):
            raise ValueError("expected a fresh tick and finite query")
        sleep = tick % R6_SLEEP_PERIOD == 0
        if proposal is not None and (not sleep or not self.consolidate):
            raise ValueError("structural changes only at enabled sleep commits")
        single = isinstance(requested, (int, np.integer))
        if single and not 0 <= requested < len(b.rules):
            raise IndexError("invalid logical request")
        ids = None if single or requested is None else np.asarray(requested, dtype=np.intp)
        if ids is not None and (ids.ndim != 1 or not ids.size or ids.min() < 0
                                or ids.max() >= len(b.rules)):
            raise IndexError("invalid logical request")
        if audit is not None:
            s, z = map(float, audit)
            if not isfinite(s) or not isfinite(z):
                raise ValueError("invalid audited pair")
            audit = s, z-response(s)
        if debt is not None:
            debt = tuple(map(float, debt))
            if len(debt) != 3 or not all(map(isfinite, debt)) or min(debt) < 0:
                raise ValueError("invalid group reserves")
        self.tick = tick
        self._x = x
        b.update(audit, debt)
        hot = b.renew(x, tick % 64 == 0)
        self.margin_updates += len(hot) + len(b.awake)
        if single:
            b.seen[requested] = True
            self.evaluations += 1
            slot = b.full_slots[requested]
            if slot < 0:
                cls = b.classes[requested]
                self._wake(cls)
                result = np.array([b.wake_points[cls]])
            else:
                result = hot if len(hot) == 1 else hot[slot:slot+1]
        elif ids is None:
            b.seen.fill(True)
            self.evaluations += len(b.kernels)
        else:
            b.seen[ids] = True
            self.evaluations += len(set(b.kernel_ids[ids]))
        if not single and ids is None and len(hot) == len(b.slots):
            result = hot if b.identity else hot[b.full_slots]
        elif not single:
            classes = b.classes if ids is None else b.classes[ids]
            slots = b.slots[classes]
            result = hot[slots]
            for j in np.flatnonzero(slots < 0):
                self._wake(classes[j])
                result[j] = b.wake_points[classes[j]]
        if sleep and self.consolidate:
            self._sleep(proposal)
        return result

    def stats(self):
        b = self._bank
        return dict(logical_laws=len(b.rules), hot_dynamic_states=len(b.active_idx)+len(b.awake),
                    distinct_compiled_kernels=len(b.kernels), archived_states=len(b.cold),
                    expected_kernels_per_tick=self.evaluations / max(1, self.tick),
                    memory_bytes_incl_archive=_size(self, set()),
                    cold_hits=self.cold_hits, cold_reactivations=self.cold_reactivations,
                    cold_replay_ticks=int(self.cold_replay_ticks),
                    replay_tape_ticks=len(b.tape), margin_updates=self.margin_updates,
                    n_thresholds=len(self.thresholds),
                    sleep_commits=self.sleep_commits, failed_proofs=self.failed_proofs)


@dataclass(frozen=True, slots=True)
class _Hinge:
    knot: float
    slope: float
    version: int
    parent: _Hinge | None = None
    protected: tuple = ()

    def __call__(self, x):
        if self.parent is not None and any(a <= x <= b for a, b in self.protected):
            return self.parent(x)
        return response(x, self.slope, self.knot)


class ScopeRecut:
    """Version a provisional disturbance branch outside the protected parent."""

    def __init__(self, parent_slope=0., *, protected=((0., .35),)):
        self.protected = tuple(protected)
        self._active = _Hinge(.5, parent_slope, 0)
        self.commits = []
        self.dependencies = []
        self._last_sleep = 0

    @property
    def parent(self):
        return self._active.parent or self._active

    @property
    def knot(self):
        return self._active.knot

    @property
    def slope(self):
        return self._active.slope

    @property
    def version(self):
        return self._active.version

    def consider(self, tick, pairs):
        if tick <= self._last_sleep or tick % R6_SLEEP_PERIOD:
            return False
        self._last_sleep = tick
        pairs = tuple(pairs)[-64:]
        if len(pairs) < 64:
            return False
        data = np.asarray(pairs, float)
        if data.shape not in ((64, 2), (64, 3)) or not np.isfinite(data).all():
            raise ValueError("expected chronological clean audited pairs")
        if data.shape[1] == 3 and (data[0, 0] < 1 or data[-1, 0] >= tick
                                   or np.any(np.diff(data[:, 0]) <= 0)):
            raise ValueError("audits must predate the sleep commit and be in issue order")
        x, z = data[:, -2:].T
        residual = z - [response(s) for s in x]
        hinge = np.maximum(0., x[:, None] - SPLIT_GRID)
        fit = hinge[:48]
        slopes = (fit.T @ residual[:48]) / ((fit**2).sum(axis=0) + 1e-4)
        errors = (hinge * slopes - residual[:, None])**2
        j = int(errors[:48].sum(axis=0).argmin())
        knot = SPLIT_GRID[j]
        high = int(np.count_nonzero(hinge[48:, j]))
        if knot == self.knot or high < 4:
            return False
        parent = self._active
        candidate = _Hinge(knot, float(slopes[j]), parent.version+1, parent, self.protected)
        # Score the actual routed candidate, including protected overlap.
        def loss(branch):
            return float(sum((branch(s)-y)**2 for s, y in zip(x[48:], z[48:])))

        previous = min(loss(parent), float(errors[48:, SPLIT_GRID.index(parent.knot)].sum()))
        proposed = loss(candidate)
        if previous <= 0. or proposed > .9*previous:
            return False
        self._active = candidate
        self.commits.append(dict(tick=tick, parent_version=parent.version, version=self.version,
                                 old_knot=parent.knot, knot=knot, slope=self.slope, high=high,
                                 parent_sse=previous, forward_sse=proposed,
                                 protected=self.protected, status="provisional"))
        return True

    def predict(self, x, *, tick=None):
        z = self._active(x)
        if tick is not None and self.version and tick > self.commits[-1]["tick"]:
            old = self.parent(x)
            if old != z:
                self.dependencies.append(dict(tick=tick, x=x, old_z=old, new_z=z,
                                              parent_version=self.parent.version, version=self.version,
                                              commit_tick=self.commits[-1]["tick"],
                                              path=("disturbance", "sensor", "clean_band", "action")))
        return z
