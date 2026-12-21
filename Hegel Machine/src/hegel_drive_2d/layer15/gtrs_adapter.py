"""GTRS-Dense A1. Only the camera prefix and the frozen vocabulary enter a decision.

Bank indices are local slots. Vocabulary IDs are used only for exporting trajectories,
matching labels and identifying native predictions. No fitting routine sees lockbox
outcomes until the frozen policy and the three matched controls have made their picks.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import atan2, hypot
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from . import bridge_e8 as v1, cache_io, features, shards
from ..adapters.scene import Scene
from ..bridges import DrivingBridgeVerifier, WorldHypothesis
from ..predicate_dsl import ConflictGraphDiscoverer, DrivingPredicate, Probe
from ..runtime_policy import KnowledgeGuard, LocalSupport


GTRS_CKPT_SHA256 = "8bab5fb86fe9071365e53a18328d5fa1c91000515f9446bcb05eadc34ae5b95d"
GTRS_VOCAB8192_SHA256 = "cc44a31e75a53406db59f026f0358de97931e726f10254542f98d2a87a38ad35"
GTRS_VOCAB_SIZE = 8192
GTRS_SAMP8 = (4, 9, 14, 19, 24, 29, 34, 39)
GTRS_SCORE_SCALE = 6.0
GTRS_HEAD_KEYS = ("nc", "dac", "ttc", "ep", "ddc", "lk", "tlc")
GTRS_CAND_HEAD_COLS = ("sc_nat", "imi_logsm", *GTRS_HEAD_KEYS, "pdm_hat")
GTRS_SCENE_KEYS = (
    "top_nc", "top_dac", "top_ttc", "top_ep", "top_pdm", "pdm_headroom", "dac_headroom",
    "nc_headroom", "ep_headroom", "safe_fraction", "score_gap", "command_0", "command_1",
    "command_2", "command_3", "brake_spread", "yaw_rate", "speed", "accel", "yaw",
    "safe_frac_even", "safe_frac_odd",
)
GTRS_POLICY_EXPERTS = v1._POLICY_EXPERTS
_CHANNELS = GTRS_SCENE_KEYS[:11] + ("command_1", "command_2", "brake_spread", "yaw_rate")
_DEV_SPLITS = {"train_discovery", "train_bridge", "train_lockbox"}
_RIDGES = ("CalibratedReward", "StrongFlat")
_K = 15


def compute_native_gtrs_score(imi_logsm, nc, dac, ttc, ep, ddc, lk, tlc):
    eps = 1e-12
    return (
        0.03 * imi_logsm
        + 0.1 * np.log(np.clip(tlc, eps, 1.0))
        + 0.1 * np.log(np.clip(nc, eps, 1.0))
        + 0.9 * np.log(np.clip(dac, eps, 1.0))
        + 0.2 * np.log(np.clip(ddc, eps, 1.0))
        + 6.0 * np.log(np.clip(7.0 * ttc + 7.0 * ep + 3.0 * lk, eps, None))
    )


def compute_gtrs_pdm_hat(nc, dac, ttc, ep, ddc, lk, tlc):
    return tlc * nc * dac * ddc * (5.0 * ttc + 5.0 * ep + 2.0 * lk) / 12.0


def _full_heads(sc_nat, probs, vocab, lengths):
    n = GTRS_VOCAB_SIZE
    scores, poses = np.asarray(sc_nat), np.asarray(vocab)
    heads = tuple(np.asarray(probs[key]) for key in GTRS_HEAD_KEYS)
    if (poses.shape not in [(n, t, 3) for t in lengths] or not np.isfinite(poses).all()
            or any(a.shape != (n,) or not np.isfinite(a).all() for a in (scores, *heads))
            or any(a.min() < 0 or a.max() > 1 for a in heads)):
        raise ValueError("Expected aligned finite full-vocabulary GTRS scores, probabilities and poses")
    return scores, heads, poses


def deployable_gtrs_shortlist(sc_nat, probs, vocab_8, k=15):
    """Stable interleaved ranks with endpoint suppression at 1 m, 0.5 m and 0 m."""
    scores, heads, vocab = _full_heads(sc_nat, probs, vocab_8, (8, 40))
    if not isinstance(k, (int, np.integer)) or not 1 <= k <= len(scores):
        raise ValueError("Invalid GTRS shortlist size")
    nc, dac, _, ep = heads[:4]
    streams = (scores, compute_gtrs_pdm_hat(*heads), np.where(dac >= .5, nc, -1.),
               np.where((nc >= .9) & (dac >= .9), ep, -1.))
    order = np.column_stack([np.argsort(-s, kind="stable") for s in streams])
    native = int(order[0, 0])
    chosen = [native]
    xy = vocab[:, -1, :2].astype(float)
    for threshold in (1., .5, 0.):
        seen = set(chosen)
        limit = min(len(scores), 1024) if threshold else len(scores)
        for idx in order[:limit].flat:
            if len(chosen) == k:
                break
            if idx in seen:
                continue
            seen.add(idx)
            if threshold and np.any(np.linalg.norm(xy[chosen] - xy[idx], axis=1) < threshold):
                continue
            chosen.append(int(idx))
    if (len(chosen) != k or chosen[0] != native or len(set(chosen)) != k
            or not 0 <= min(chosen) <= max(chosen) < len(scores)):
        raise AssertionError("Invalid GTRS shortlist")
    return np.asarray(chosen, dtype=np.int64)


def extract_gtrs_scene_features(sc_nat, probs, ego_status, vocab_8):
    scores, heads, poses = _full_heads(sc_nat, probs, vocab_8, (8,))
    status = np.asarray(ego_status, dtype=float)
    if status.shape != (8,) or not np.isfinite(status).all():
        raise ValueError("Expected four command indicators and vx, vy, ax, ay")
    vx, vy, ax, ay = status[4:]
    speed = hypot(vx, vy)
    order = np.argsort(-scores, kind="stable")
    top = order[0]
    nc, dac, ttc, ep = heads[:4]
    pdm = compute_gtrs_pdm_hat(*heads)
    safe_ep = np.where((nc >= .9) & (dac >= .9), ep, -1.)
    safety = np.minimum.reduce((nc, dac, ttc))
    speed_end = np.hypot(*(poses[:, -1, :2] - poses[:, -2, :2]).T) / features.DT
    brake = safety[speed_end < speed - 1.]
    coast = safety[np.abs(speed_end - speed) <= 1.]
    scene = dict(
        speed=speed, accel=float(ax), yaw=atan2(vy, vx),
        yaw_rate=float((vx * ay - vy * ax) / speed**2) if speed > .1 else 0.,
        top_pdm=float(pdm[top]), pdm_headroom=float(pdm.max() - pdm[top]),
        dac_headroom=float(dac.max() - dac[top]), nc_headroom=float(nc.max() - nc[top]),
        ep_headroom=max(0., float(safe_ep.max()) - float(ep[top])),
        safe_fraction=float(np.mean(safety >= .9)),
        safe_frac_even=float(np.mean(safety[0::2] >= .9)), safe_frac_odd=float(np.mean(safety[1::2] >= .9)),
        score_gap=float((scores[top] - scores[order[1]]) / GTRS_SCORE_SCALE),
        brake_spread=float(brake.mean() - coast.mean()) if brake.size and coast.size else 0.,
    )
    scene.update({f"command_{j}": float(status[j]) for j in range(4)})
    scene.update({"top_" + name: float(values[top]) for name, values in zip(GTRS_HEAD_KEYS[:4], heads)})
    return {key: scene[key] for key in GTRS_SCENE_KEYS}


def _check_ids(ids):
    if (ids.ndim != 2 or ids.shape[1] != _K or ids.dtype != np.int64 or (ids < 0).any()
            or (ids >= GTRS_VOCAB_SIZE).any() or (np.diff(np.sort(ids, axis=1)) == 0).any()):
        raise ValueError("Invalid or duplicate GTRS shortlist IDs")


@dataclass
class GTRSBank:
    poses_8: np.ndarray
    scene: dict
    candidate: dict
    shortlist_indices: np.ndarray
    safe_frac_even: float
    safe_frac_odd: float

    base = 0
    incumbent = "SharedShield"

    @property
    def poses(self):
        return self.poses_8

    @property
    def shortlist(self):
        return np.arange(len(self.poses_8), dtype=np.int64)

    @property
    def command(self):
        return int(np.argmax([self.scene[f"command_{j}"] for j in range(4)]))

    def q(self):
        return self.scene["speed"], self.scene["safe_fraction"]


def build_gtrs_bank(poses_8, scene, cand_heads, shortlist_indices):
    poses, heads = np.asarray(poses_8, dtype=float), np.asarray(cand_heads, dtype=float)
    ids = np.asarray(shortlist_indices)
    _check_ids(ids[None])
    if (poses.shape != (_K, 8, 3) or heads.shape != (_K, len(GTRS_CAND_HEAD_COLS))
            or not np.isfinite(poses).all() or not np.isfinite(heads).all()
            or np.argmax(heads[:, 0]) != 0 or np.any((heads[:, 2:] < 0) | (heads[:, 2:] > 1))):
        raise ValueError("Invalid GTRS bank or missing native A in slot zero")
    scene = {name: float(scene[name]) for name in GTRS_SCENE_KEYS}
    if not np.isfinite(list(scene.values())).all():
        raise ValueError("Invalid GTRS scene")
    c = dict(zip(GTRS_CAND_HEAD_COLS, heads.T))
    raw = c.pop("sc_nat")
    c.update(features._profile(poses, scene["speed"]), sc_nat_raw=raw,
             final_reward=(raw - raw[0]) / GTRS_SCORE_SCALE,
             safety=np.minimum.reduce((c["nc"], c["dac"], c["ttc"])),
             dist_base=np.linalg.norm(poses[:, :, :2] - poses[0:1, :, :2], axis=-1).mean(axis=-1),
             x_end_rel=poses[:, -1, 0] - poses[0, -1, 0], expanded=np.zeros(len(poses)))
    return GTRSBank(poses, scene, c, ids, scene["safe_frac_even"], scene["safe_frac_odd"])


def admissible_gtrs(bank, index):
    """The V1 shortlist branch checks the three 0.5 s segments and safety dominance."""
    return v1._admissible(bank, index)


def _design_gtrs(bank, nonlinear):
    c = bank.candidate
    fr, pdm = c["final_reward"], c["pdm_hat"]
    heads = np.column_stack([c[k] for k in GTRS_HEAD_KEYS])
    linear = np.column_stack((fr, c["imi_logsm"], v1._log(heads), heads, pdm, v1._log(pdm)))
    if not nonlinear:
        return linear
    nc, dac, ttc, ep = heads.T[:4]
    speed, safe = bank.q()
    interactions = np.column_stack((ep, dac, nc, pdm))
    return np.column_stack((
        linear, c["speed_end"]/15., c["peak_decel"]/8., c["max_lat_offset"]/5.,
        c["dist_base"]/5., c["expanded"], np.minimum(c["curvature"], 1.),
        nc*dac, dac*ep, nc*ttc, fr*pdm, speed/15.*interactions, safe*interactions))


def _ridge_gtrs(train, parents, weights, nonlinear):
    """V1 within-root centering, trip holdout, HT loss and all-discovery refit."""
    trips = np.random.default_rng(0).permutation(sorted(set(parents)))
    held = set(trips[:max(1, len(trips)//5)]) if len(trips) > 1 else set()
    gram = target = val_gram = val_target = 0.
    for (bank, y), trip, weight in zip(train, parents, weights):
        x = _design_gtrs(bank, nonlinear)
        x -= x.mean(axis=0)
        scale = weight / len(x)
        xx, xy = scale * (x.T @ x), scale * (x.T @ (y - y.mean()))
        if trip in held:
            val_gram += xx
            val_target += xy
        else:
            gram += xx
            target += xy
    identity = np.eye(len(target))

    def error(alpha):
        beta = np.linalg.solve(gram + alpha*identity, target)
        return beta @ val_gram @ beta - 2. * (beta @ val_target)

    alpha = min((1., 10., 100., 1000., 10000.), key=error) if held else 100.
    return np.linalg.solve(gram + val_gram + alpha*identity, target + val_target)


def gtrs_choices(bank, coefficients=None):
    """Use the frozen rank formulas and one shared admissibility cache per root."""
    coefficients = coefficients or {}
    checked, picks = {}, {"A": bank.base}
    for expert in (*GTRS_POLICY_EXPERTS[1:], *coefficients):
        if expert in coefficients:
            scores = np.einsum("ij,j->i", _design_gtrs(bank, expert == "StrongFlat"), coefficients[expert])
        else:
            scores = v1._rank(bank, expert, {})
        pick = v1._repair(bank, scores, checked)
        picks[expert] = bank.base if pick is None else pick
    return picks


def validate_dev_roots(roots):
    if not roots or {r.get("split") for r in roots} != _DEV_SPLITS:
        raise ValueError("DEV only: expected exactly train_discovery, train_bridge and train_lockbox")
    cache_io.validate_splits(roots)
    if (len(set(shards._tokens(roots))) != len(roots)
            or any(not r["parent_trip"] or not r["token"] or not 0. < r["weight"] < np.inf for r in roots)):
        raise ValueError("Expected unique tokens, parent trips and positive finite weights")


def load_dev_roots(path):
    roots = cache_io.load_roots(path)
    validate_dev_roots(roots)
    return roots


def _chart_gtrs(scene):
    return Scene(float(scene["speed"]), cross_visible=1., **{
        slot: max(0., float(scene[name]) + (50. if name in v1._SIGNED else 0.))
        for slot, name in zip(v1._SLOTS, _CHANNELS)})


class _Example(v1.Example):
    def scene(self, sensor):
        return v1._chart("GT", self.gt) if sensor == "GT" else _chart_gtrs(self.bank.scene)


def _paired(rows):
    return [r for r in rows if r.idm is not None]


def _winner(rows):
    valid = _paired(rows)
    if len(valid) == len(rows):
        return v1._winner(rows)
    incumbent = rows[0].bank.incumbent
    if not valid:
        return incumbent
    floor = v1._DISCOVERY_FLOOR - v1._ROUNDING
    candidates = [k for k in GTRS_POLICY_EXPERTS[1:]
                  if v1._gain(rows, k, "A", "replay") >= floor and v1._gain(valid, k, "A", "idm") >= floor]
    return max(candidates, key=lambda k: sum(r.weight*r.values[k] for r in valid), default=incumbent)


def _oof_gain(pool, folds, columns, predicates):
    """Use separate denominators only when discovery contains unpaired replay evidence."""
    if all(r.idm is not None for r in pool):
        return v1._oof_gain(pool, folds, columns, predicates)
    signatures = list(zip(*(columns[p] for p in predicates))) if predicates else [()] * len(pool)
    min_cell = 1 if len(pool) < v1._MIN_DISCOVERY else v1._MIN_CELL
    replay = reactive = balanced = 0.
    for held in folds:
        validation = set(held)
        train = [r for i, r in enumerate(pool) if i not in validation]
        if not held or not train:
            continue
        fallback = _winner(train)
        cells = defaultdict(list)
        if predicates:
            for i, r in enumerate(pool):
                if i not in validation:
                    cells[signatures[i]].append(r)
        winners = {b: _winner(rows) for b, rows in cells.items() if len(rows) >= min_cell}
        for i in held:
            r = pool[i]
            k = winners.get(signatures[i], fallback)
            replay += r.weight * (r.replay[k] - r.replay["A"])
            if r.idm is not None:
                reactive += r.weight * (r.idm[k] - r.idm["A"])
                balanced += r.weight * (r.values[k] - r.values["A"])
    mass = sum(r.weight for r in _paired(pool))
    if min(replay / sum(r.weight for r in pool), reactive / mass) < v1._DISCOVERY_FLOOR - v1._ROUNDING:
        return -np.inf
    return balanced / mass


def _select_predicates(graph, probes, pool, scenes):
    if all(r.idm is not None for r in pool):
        return v1._validated_predicates(graph, probes, pool, scenes, max_preds=2)
    if not graph.edges:
        return ()
    columns = {p.predicate: tuple(p.predicate.evaluate(s) for s in scenes) for p in probes}
    folds = v1._oof_folds(pool)
    selected, current = (), _oof_gain(pool, folds, columns, ())
    for _ in range(2):
        best, threshold = None, current + .0004
        for p in columns:
            if any(q.name == p.name for q in selected):
                continue
            gain = _oof_gain(pool, folds, columns, (*selected, p))
            if gain > threshold and graph.separated(p):
                best, threshold = p, gain
        if best is None:
            break
        selected, current = (*selected, best), threshold
    return selected


def _discover_gtrs(pool, sensor):
    # Only paired rows define balanced conflicts. Every prefix contributes to
    # probe mass, guard support and the replay floor on held-out trips.
    worlds = [r.world(sensor) for r in _paired(pool)]
    graph = ConflictGraphDiscoverer(worlds, worlds, epsilon=.005)
    channels = v1._CHANNELS["GT"] if sensor == "GT" else _CHANNELS
    slots = dict(zip(v1._SLOTS, channels), speed="speed")
    scenes = [r.scene(sensor) for r in pool]
    probes = []
    for slot, channel in slots.items():
        values = np.asarray([getattr(s, slot) for s in scenes])
        unique = np.unique(values)
        if len(unique) == 1:
            continue
        thresholds = ([unique.mean()] if len(unique) == 2 else
                      np.unique(np.percentile(values, (15, 25, 40, 50, 65, 75, 85))))
        for threshold in thresholds:
            if .08 <= np.mean(values < threshold) <= .92:
                expr = f"public.{slot} < {float(threshold)!r}"
                probes.append(Probe(DrivingPredicate(channel, expr, sensor=sensor+"@1"), 1., .1))
    selected = _select_predicates(graph, probes, pool, scenes)
    return selected, dict(E_I=len(graph.edges), coverage=graph.coverage(selected), slots=slots,
                          selected={p.name: p.expression for p in selected})


def _observation_gtrs(verifier, row):
    """Cross-sectional check on the disjoint halves of the full vocabulary."""
    decoder = DrivingPredicate("fraction", "public.lateral_clearance", sensor="GTRS@1")

    def reading(offset, value):
        return v1.MeasurementReceipt(f"{row.token}/{offset}", "anchor_split", "GTRS@1", 1, 1,
                                     row.token, row.token, row.token, 0., None, (),
                                     {"lateral_clearance": float(value)}, {}, None, 0., False)

    even = reading(0, row.bank.safe_frac_even)
    odd = reading(1, row.bank.safe_frac_odd)
    world = WorldHypothesis(row.token, "fraction", "even", even.public_view["lateral_clearance"], 0.)
    return verifier.verify_obs(decoder.compile_scalar_contract(), [world], fit=[even], held=[odd],
                               required_charts={"fraction"}, cutoff=0.)


def _bridge_effects(held, expert, baseline):
    valid = [r for r in held if r.idm is not None]
    if len(valid) == len(held):
        return v1._multi_regime_effects(held, expert, baseline, tiny=False)
    # Reuse V1 on paired evidence. Restore all replay and continuation evidence,
    # including trips for which nuPlan could not simulate traffic.
    if valid:
        effects, lower, _, detail = v1._multi_regime_effects(valid, expert, baseline, tiny=False)
    else:
        effects = [v1.PairedEffect("balanced", 0., (), (), root_id="population", valid=False)]
        lower, detail = 0., dict(n_clusters=0)
    detail["invalid_idm_count"] = len(held) - len(valid)
    for name, anchor in (("parent", baseline), ("A", "A")):
        stats = v1._clustered([r.replay[expert] - r.replay[anchor] for r in held],
                              [r.parent_trip for r in held], [r.weight for r in held])
        for metric in ("mean", "se", "lcb"):
            detail[f"{metric}_R_vs_{name}"] = stats[metric]
            if name == "parent":
                detail[metric + "_R"] = stats[metric]
    for mode in ("b0", "b1"):
        flags = [getattr(r, mode + "_collision") for r in held]
        detail["v_severe_" + mode] = sum(int(f[expert] == 1 and f["A"] == 0) for f in flags)
    floor = v1._BRIDGE_FLOOR - v1._ROUNDING
    passed = (detail["n_clusters"] >= 4 and detail["v_severe_b0"] == detail["v_severe_b1"] == 0
              and all(detail[f"lcb_{m}"] >= floor and detail[f"mean_{m}_vs_A"] >= floor for m in ("R", "I"))
              and lower > 0. and detail["mean_bal_vs_A"] > 0.
              and detail["mean_bal_vs_shield"] >= -v1._ROUNDING)
    return effects, lower, passed, detail


def _certify_gtrs(graph, tracker, key, expert, baseline, predicate, rows, held, diagnostics):
    verifier = DrivingBridgeVerifier(tolerance=.15)
    effects, lower, dual, detail = _bridge_effects(held, expert, baseline)
    observations, timings = [], []
    for r in held:
        observations.append(_observation_gtrs(verifier, r))
        pick = r.picks[expert]
        windows = [(0., 1.5)] if pick == r.bank.base or admissible_gtrs(r.bank, pick) else []
        timings.append(verifier.verify_exec(windows, 0., 1.5))
    verdict = verifier.verify_all(
        min(observations, key=lambda v: v.passed), effects, min(timings, key=lambda v: v.passed),
        mandatory=(effects[0].cell,), mandatory_roots=frozenset(e.root_id for e in effects),
        lcb_pop=lower, dual_anchor_pass=dual)
    tracker.record_proposal(key, float(len(held)), None if verdict.passed else
                            verdict.intervention.release_decision.value)
    chain = v1.DrivingAssumption(predicate.sensor, "decode_" + key, predicate.name + "@1",
                                  "scope_" + key, key)
    gains = np.array([r.values[expert] - r.values[baseline] for r in rows])
    evidence = sha256(repr((baseline, [(r.token, r.parent_trip, r.weight) for r in held])).encode()).hexdigest()
    cert = v1.DecisionMarginCertificate(
        key, expert, max(0., v1._gain(rows, expert, baseline)), chain.premises,
        float(gains.std()/np.sqrt(len(gains))), dict.fromkeys(chain.premises, 1.), 0.,
        float(np.maximum(0., -gains).mean()), float(len(held)), dict.fromkeys(chain.premises, evidence))

    def stage(staged):
        staged.hybrid.register_contract(predicate.compile_scalar_contract())
        staged.hybrid.register_contract(predicate.compile_policy({expert: f"z.{predicate.name}"}))
        staged.register_assumption(chain, cert)

    passed = graph.revise_assumption(stage, lambda staged: staged.authorize(key, verdict))
    diagnostics[key] = dict(detail, expert=expert, baseline_expert=baseline, n_roots=len(held),
                            observation_passed=verdict.obs.passed, execution_passed=verdict.execution.passed,
                            passed=passed)
    return passed


def _state(guard, bank):
    return guard.assess(dict(zip(guard.dimensions, bank.q())))


@dataclass
class GTRSPolicy:
    sensor: str
    predicates: tuple
    parent_cell: tuple | None
    parent_expert: str
    scopes: dict
    vertical: dict
    submitted_children: dict

    def route(self, bank, gt=None):
        """Return selectors and the submitted cell's state without reading outcomes."""
        scene = v1._chart("GT", gt) if self.sensor == "GT" else _chart_gtrs(bank.scene)
        bits = v1._bits(self.predicates, scene)
        incumbent = bank.incumbent
        parent = incumbent
        if self.parent_cell and _state(self.parent_cell[0], bank) == "ACTIVE":
            parent = self.parent_expert
        vertical = self.vertical.get(bits, incumbent)
        d = g = parent
        state, rejected = "OUT", None
        if bits in self.submitted_children:
            guard, key, expert, passed = self.submitted_children[bits]
            state = _state(guard, bank)
            if state == "GRAY":
                g = incumbent
                if passed:
                    d = incumbent
            elif state == "ACTIVE":
                g = expert
                if passed:
                    d = expert
                else:
                    rejected = key
        return dict(P=parent, D=d, G=g, M_10=vertical), state, rejected


def fit_gtrs_policy(train, validation, bridge, sensor="GTRS", horizontal_only=False):
    """Discovery, parent certification and child submissions, with no tiny-cohort waiver."""
    if horizontal_only:
        predicates, audit = (), {}
    else:
        predicates, audit = _discover_gtrs(train, sensor)
    v1._verify_prefix(validation, sensor, predicates)
    graph = v1.DrivingTheoryGraph(v1.Hegel2DHybridEngine(vertical_enabled=not horizontal_only))
    tracker = v1.DrivingAmortizationTracker(graph.hybrid.credit)
    best = _winner(train)
    by_cell = {} if horizontal_only else v1._cells(train, predicates, sensor)
    vertical = {bits: _winner(rows) for bits, rows in by_cell.items()}
    parent_cell, parent_expert = None, train[0].bank.incumbent
    diagnostics, scopes, submitted = {}, {}, {}
    if best != parent_expert and _oof_gain(train, v1._oof_folds(train), {}, ()) > 0.:
        predicate = DrivingPredicate("global_scope", "True", sensor=sensor+"@1")
        guard = v1._guard(train)
        held = [r for r in bridge if _state(guard, r.bank) == "ACTIVE"]
        if held and _certify_gtrs(graph, tracker, "root@1", best, parent_expert, predicate,
                                  _paired(train), held, diagnostics):
            parent_cell, parent_expert = (guard, "root@1"), best
    if predicates:
        bridge_cells = v1._cells(bridge, predicates, sensor)
        for i, (bits, rows) in enumerate(sorted(by_cell.items())):
            expert = vertical[bits]
            paired = _paired(rows)
            if (expert == parent_expert or len(rows) < v1._MIN_CELL or not paired
                    or v1._gain(paired, expert, parent_expert) <= 0. or v1._gain(paired, expert, "A") < 0.):
                continue
            guard = v1._guard(rows)
            held = [r for r in bridge_cells[bits] if _state(guard, r.bank) == "ACTIVE"]
            if not held:
                continue
            expr = " and ".join(f"({p.expression})" if bit else f"not ({p.expression})"
                                for p, bit in zip(predicates, bits))
            predicate = DrivingPredicate(f"cell_{i}", expr, sensor=sensor+"@1")
            key = f"select_{i}@1"
            passed = _certify_gtrs(graph, tracker, key, expert, parent_expert, predicate, paired, held, diagnostics)
            submitted[bits] = guard, key, expert, passed
            if passed:
                scopes[bits] = guard, key
    decisions = {str(bits): graph.recertification.certificates[key].action_id
                 for bits, (_, key) in scopes.items()}
    if parent_cell:
        decisions["root@1"] = parent_expert
    rejections = Counter(p.rejection for p in tracker.proposals if p.shot_id != "root@1" and p.rejection)
    audit.update(prefix_checks=len(validation), discovery_n=len(train), proposals=len(tracker.proposals),
                 rule_diagnostics=diagnostics, released_children=len(scopes), submitted_children=len(submitted),
                 released=len(decisions), bridge_queries=tracker.proposal_cost, rejected=dict(rejections),
                 parent_rejection=next((p.rejection for p in tracker.proposals if p.shot_id == "root@1"), None),
                 total_rejected=dict(tracker.rejections), decisions=decisions)
    return GTRSPolicy(sensor, predicates, parent_cell, parent_expert, scopes, vertical, submitted), audit


# The export receipts commit to the adapter before any label job. Each score
# shard then binds the ordered set of export receipts, independent of its stride.
def _provenance():
    return dict(ckpt_sha256=GTRS_CKPT_SHA256, vocab_sha256=GTRS_VOCAB8192_SHA256,
                adapter_sha256=shards._file_digest(Path(__file__)),
                bridge_sha256=shards._file_digest(Path(v1.__file__)),
                features_sha256=shards._file_digest(Path(features.__file__)),
                regime="A1", vocab_size=GTRS_VOCAB_SIZE, score_scale=GTRS_SCORE_SCALE,
                samp8=list(GTRS_SAMP8), candidate_columns=list(GTRS_CAND_HEAD_COLS))


def _shard_meta(kind, k, m, roots, bindings):
    scripts = Path(__file__).resolve().parents[3] / "scripts"
    rows = shards._partition(roots, k, m)
    meta = dict(**shards._metadata(roots, rows), **_provenance(), kind=kind, shard_idx=k, num_shards=m,
                n=len(rows), exporter_sha256=shards._file_digest(scripts / "gtrs_dev_export_shard.py"))
    if kind == "score":
        meta["scorer_sha256"] = shards._file_digest(scripts / "gtrs_dev_score_shard.py")
    elif kind != "export":
        raise ValueError("Unknown GTRS shard")
    return dict(**meta, **bindings)


def _shard_path(directory, kind, k, m):
    return Path(directory) / f"{kind}_shards" / f"gtrs_{kind}_{k:03d}_of_{m:03d}.npz"


def _validate_arrays(kind, data, rows):
    n = len(rows)
    if data["tokens"].tolist() != shards._tokens(rows) or len(data["shortlists"]) != n:
        raise ValueError(f"Invalid {kind} token order or row count")
    _check_ids(data["shortlists"])

    def check(key, shape, dtype=np.float32):
        a = data[key]
        if (a.shape != (n, *shape) or a.dtype != dtype
                or (key != "metrics_i" and not np.isfinite(a).all())):
            raise ValueError(f"Invalid GTRS {key} shape, dtype or values")
        return a

    if kind == "export":
        if data["scene_keys"].tolist() != list(GTRS_SCENE_KEYS):
            raise ValueError("GTRS scene schema mismatch")
        check("scene_values", (len(GTRS_SCENE_KEYS),))
        check("ego_status", (8,))
        check("poses_8", (_K, 8, 3))
        heads = check("cand_heads", (_K, len(GTRS_CAND_HEAD_COLS)))
        if np.any(heads[:, :, 0].argmax(axis=1)) or np.any((heads[:, :, 2:] < 0) | (heads[:, :, 2:] > 1)):
            raise ValueError("Invalid probabilities or native A")
    else:
        valid = check("idm_valid", (), np.bool_)
        check("metrics_r", (_K, 6))
        reactive = check("metrics_i", (_K, 6))
        if not np.isfinite(reactive[valid]).all() or not np.isnan(reactive[~valid]).all():
            raise ValueError("Invalid IDM validity mask or nonfinite labels")
        for mode in ("b0", "b1"):
            check(mode + "_q", (_K,))
            if not np.isin(check(mode + "_collision", (_K,), np.int8), (0, 1)).all():
                raise ValueError("Invalid continuation collision flags")


_EXPORT_STATS = ("parity_ok", "prefix_checks_ok", "mean_infer_ms")


def _validate_shard(meta, arrays, roots):
    k, m, kind = meta["shard_idx"], meta["num_shards"], meta["kind"]
    rows = shards._partition(roots, k, m)
    _validate_arrays(kind, arrays, rows)
    if kind == "export":
        n = len(rows)
        if (any(meta[key] != np.asarray(arrays[key]).item() for key in _EXPORT_STATS)
                or meta["parity_ok"] != n or not 0 <= meta["mean_infer_ms"] < np.inf
                or not (min(16, n) if k == 0 else 0) <= meta["prefix_checks_ok"] <= n):
            raise ValueError("Invalid native or prefix parity")
    elif k == 0 and (meta.get("score_parity_ok") is not True or meta.get("parity_source") != "repeat_single"
                     or meta.get("parity_n") != min(len(roots), 5)
                     or not 0. <= meta.get("max_replay_parity_diff", -1.) <= 1e-6):
        raise ValueError("Invalid replay canary")


def save_gtrs_shard(directory, kind, k, m, roots, arrays, bindings, **parity):
    path = _shard_path(directory, kind, k, m)
    meta = dict(**_shard_meta(kind, k, m, roots, bindings), **parity)
    if kind == "export":
        meta.update({key: np.asarray(arrays[key]).item() for key in _EXPORT_STATS})
    _validate_shard(meta, arrays, roots)
    shards._npz(path, arrays)
    meta["sha256"] = shards._file_digest(path)
    meta["receipt_sha256"] = shards._digest(meta)
    shards._write(path.with_suffix(".json"), meta)
    return meta


def read_gtrs_shard(directory, kind, k, m, roots, bindings):
    path = _shard_path(directory, kind, k, m)
    expected = _shard_meta(kind, k, m, roots, bindings)
    try:
        meta = json.loads(path.with_suffix(".json").read_text())
        expected["sha256"] = shards._file_digest(path)
        if (not isinstance(meta, dict) or any(meta.get(key) != value for key, value in expected.items())
                or meta.get("receipt_sha256") != shards._digest({a: b for a, b in meta.items()
                                                                 if a != "receipt_sha256"})):
            raise ValueError("Stale receipt or checksum")
        arrays = shards._load(path)
        _validate_shard(meta, arrays, roots)
    except (OSError, BadZipFile, EOFError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {kind} shard {path}: {exc}") from exc
    return arrays, meta


def load_gtrs_exports(directory, roots, num_shards=None):
    if num_shards is None:
        first = list((Path(directory) / "export_shards").glob("gtrs_export_000_of_*.json"))
        if len(first) != 1:
            raise ValueError("Expected one unambiguous GTRS export shard layout")
        num_shards = int(first[0].stem.rsplit("_", 1)[1])
    parts, receipts = [], []
    for k in range(num_shards):
        data, meta = read_gtrs_shard(directory, "export", k, num_shards, roots, {})
        parts.append({key: a for key, a in data.items() if key not in _EXPORT_STATS})
        receipts.append(meta)
    return shards._combine(parts, roots), dict(
        num_export_shards=num_shards, export_manifest_sha256=shards._digest(receipts),
        export_shas=[r["sha256"] for r in receipts], export_parity_ok=sum(r["parity_ok"] for r in receipts),
        prefix_checks_ok=sum(r["prefix_checks_ok"] for r in receipts),
        mean_infer_ms=sum(r["mean_infer_ms"] * r["n"] for r in receipts) / len(roots))


def load_gtrs_scores(directory, roots, num_shards, export, bindings):
    parts, receipts = [], []
    sources = {}
    for k in range(num_shards):
        data, meta = read_gtrs_shard(directory, "score", k, num_shards, roots, dict(bindings, **sources))
        if k == 0:
            sources = {key: meta[key] for key in ("maps_root", "metric_cache_dir")}
        if not np.array_equal(data["shortlists"], export["shortlists"][k::num_shards]):
            raise ValueError("Scored vocabulary IDs differ from the frozen export")
        parts.append(data)
        receipts.append(meta)
    first = receipts[0]
    evidence = dict(bindings, **sources, **_provenance(), adapter_frozen_pre_bridge=True,
                    score_manifest_sha256=shards._digest(receipts), score_shas=[r["sha256"] for r in receipts],
                    **{key: first[key] for key in ("exporter_sha256", "scorer_sha256", "roots_sha256",
                                                  "score_parity_ok", "max_replay_parity_diff",
                                                  "parity_source", "parity_n")})
    return shards._combine(parts, roots), evidence


def _policy_dict(policy):
    parent = policy.parent_cell
    return dict(
        sensor=policy.sensor,
        predicates=[dict(name=p.name, expression=p.expression, sensor=p.sensor, version=p.version)
                    for p in policy.predicates],
        parent_cell=dict(guard=asdict(parent[0]), key=parent[1]) if parent else None,
        parent_expert=policy.parent_expert,
        vertical=[dict(bits=bits, expert=expert) for bits, expert in sorted(policy.vertical.items())],
        scopes=[dict(bits=bits, guard=asdict(guard), key=key)
                for bits, (guard, key) in sorted(policy.scopes.items())],
        submitted_children=[dict(bits=bits, guard=asdict(guard), key=key, expert=expert, passed=passed)
                            for bits, (guard, key, expert, passed) in sorted(policy.submitted_children.items())])


def _policy_from_dict(data):
    def cell(row):
        g = row["guard"]
        supports = tuple(LocalSupport(tuple(s["center"]), tuple(s["radii"])) for s in g["supports"])
        return KnowledgeGuard(tuple(g["dimensions"]), supports, g["enter"], g["exit"]), row["key"]

    predicates = tuple(DrivingPredicate(**p) for p in data["predicates"])
    vertical = {tuple(r["bits"]): r["expert"] for r in data["vertical"]}
    scopes = {tuple(r["bits"]): cell(r) for r in data["scopes"]}
    submitted = {tuple(r["bits"]): (*cell(r), r["expert"], r["passed"]) for r in data["submitted_children"]}
    if (scopes != {b: c[:2] for b, c in submitted.items() if c[3]}
            or any(vertical.get(b) != c[2] for b, c in submitted.items())):
        raise ValueError("Frozen GTRS scopes and submitted children disagree")
    parent = data["parent_cell"]
    return GTRSPolicy(data["sensor"], predicates, cell(parent) if parent else None,
                      data["parent_expert"], scopes, vertical, submitted)


@dataclass
class FrozenGTRS:
    policy: GTRSPolicy
    fixed: str
    coefficients: dict
    oracle: GTRSPolicy | None = None

    def decide(self, bank, gt=None):
        choices = gtrs_choices(bank, self.coefficients)
        routes, state, rejected = self.policy.route(bank)
        picks = {arm: choices[arm] for arm in ("A", "SharedShield", *_RIDGES)}
        picks.update({arm: choices[expert] for arm, expert in routes.items()})
        picks["ShortlistFixed"] = choices[self.fixed]
        if self.oracle is not None and gt is not None:
            picks["B"] = choices[self.oracle.route(bank, gt)[0]["D"]]
        d, g, p, m = (picks[k] for k in ("D", "G", "P", "M_10"))
        if ((d != p and g != d) or (g != d and (d != p or (state != "GRAY" and g != m)))
                or (rejected and g != m)):
            raise AssertionError("Failed per-root D, P, G, M_10 nesting")
        return picks, state, rejected

    def serialize(self, provenance):
        payload = dict(version=1, provenance=provenance, **_policy_dict(self.policy),
                       ShortlistFixed=self.fixed, coefficients={k: v.tolist() for k, v in self.coefficients.items()},
                       B=_policy_dict(self.oracle) if self.oracle else None)
        return dict(payload, canonical_sha256=shards._digest(payload))


def load_gtrs_frozen_policy(source):
    """Verify the canonical payload (excluding its own digest) and rebuild label-free selectors."""
    data = dict(source) if isinstance(source, dict) else json.loads(Path(source).read_text())
    digest = data.pop("canonical_sha256")
    if (digest != shards._digest(data) or data["version"] != 1
            or any(data["provenance"].get(k) != v for k, v in _provenance().items())):
        raise ValueError("GTRS policy checksum or adapter provenance mismatch")
    return FrozenGTRS(_policy_from_dict(data), data["ShortlistFixed"],
                      {k: np.asarray(data["coefficients"][k], dtype=float) for k in _RIDGES},
                      _policy_from_dict(data["B"]) if data["B"] else None)


def _matched_controls(roots, banks, decisions):
    """Freeze controls before indexing lockbox outcomes. Random is a mixture of P and G."""
    picks = {arm: np.array([row[0][arm] for row in decisions]) for arm in decisions[0][0]}
    parent, d, g = picks["P"], picks["D"], picks["G"]
    random = np.zeros(len(roots))
    trips = defaultdict(list)
    for i, root in enumerate(roots):
        trips[root["parent_trip"]].append(i)
    for arm in ("head_pdm", "head_nat"):
        picks[arm] = parent.copy()
    counts = {}
    for trip, indices in trips.items():
        edits = [i for i in indices if g[i] != parent[i]]
        k = int(np.count_nonzero(d[indices] != parent[indices]))
        counts[trip] = dict(k_s=k, E_s=len(edits))
        if not edits:
            if k:
                raise AssertionError("Unmatched D edits")
            continue
        random[edits] = k / len(edits)
        for arm, column in (("head_pdm", "pdm_hat"), ("head_nat", "final_reward")):
            def rank(i):
                values = banks[i].candidate[column]
                return (-(values[g[i]] - values[parent[i]]), sha256(roots[i]["token"].encode()).digest())

            chosen = sorted(edits, key=rank)[:k]
            picks[arm][chosen] = g[chosen]
            if np.count_nonzero(picks[arm][indices] != parent[indices]) != k:
                raise AssertionError("Mismatched per-trip edit budget")
    edits = {arm: int(np.count_nonzero(values != parent)) for arm, values in picks.items()}
    edits["random"] = float(random.sum())
    if abs(edits["random"] - edits["D"]) >= 1e-7:
        raise AssertionError("Mismatched random edit budget")
    informative = Counter(key for i, (_, _, key) in enumerate(decisions) if key and g[i] != parent[i])
    design = dict(edits=edits, per_trip=counts, nesting_checked=len(roots),
                  informative_rejected_children=len(informative), rejected_edits_by_key=dict(informative),
                  n_lockbox_edits_D_vs_M01=edits["D"], n_lockbox_edits_G_vs_M01=edits["G"],
                  n_lockbox_edits_M10_vs_M01=edits["M_10"],
                  n_lockbox_edit_trips_D_vs_M01=sum(c["k_s"] > 0 for c in counts.values()))
    return picks, random, design


def _paired_stats(roots, columns, mask):
    """Joint trip bootstrap of HT ratios and raw means for all columns in one traffic mode."""
    if not mask.any():
        return {key: dict(raw=None, ht=None, raw_ci95=None, ht_ci95=None, count=0) for key in columns}
    values = np.column_stack(list(columns.values()))[mask]
    weights = np.array([r["weight"] for r in roots], dtype=float)[mask]
    trips, group = np.unique(np.array([r["parent_trip"] for r in roots])[mask], return_inverse=True)
    n = len(trips)
    result = {key: dict(count=float(v.sum())) for key, v in zip(columns, values.T)}
    rng = np.random.default_rng(20261222)
    ids = rng.integers(n, size=(10000, n))
    draws = np.zeros((len(ids), n))
    np.add.at(draws, (np.arange(len(ids))[:, None], ids), 1.)
    for scheme, w in (("raw", np.ones_like(weights)), ("ht", weights)):
        sums = np.zeros((n, values.shape[1]))
        np.add.at(sums, group, values * w[:, None])
        mass = np.bincount(group, weights=w)
        estimates = sums.sum(axis=0) / mass.sum()
        boot = (draws @ sums) / (draws @ mass)[:, None]
        bounds = np.percentile(boot, [2.5, 97.5], axis=0)
        for key, mean, ci in zip(columns, estimates, bounds.T):
            result[key][scheme] = float(mean)
            result[key][scheme + "_ci95"] = ci.tolist() if n > 1 else None
    return result


def _paired_audit(roots, scores, picks, random):
    """D minus each comparator. Integrate nonlinear safety indicators before averaging."""
    row = np.arange(len(roots))
    all_rows = np.ones(len(roots), dtype=bool)
    valid = scores["idm_valid"]
    arms = [k for k in picks if k != "D"] + ["random"]
    results = {key: {} for key in arms}
    records = [dict(token=r["token"], parent_trip=r["parent_trip"], weight=r["weight"],
                    idm_valid=bool(valid[i]), random_prob_G=float(random[i]),
                    **{k: int(v[i]) for k, v in picks.items()}) for i, r in enumerate(roots)]
    for mode in ("R", "I", "Bal", "continuation"):
        mask = all_rows if mode in ("R", "continuation") else valid
        if mode == "continuation":
            values = np.stack([scores[k + "_collision"] for k in ("b0", "b1")], axis=-1)
        else:
            r, i = scores["metrics_r"], scores["metrics_i"]
            values = r if mode == "R" else i if mode == "I" else .5 * (r.astype(float) + i)
        chosen = {arm: values[row, indices].astype(float) for arm, indices in picks.items()}
        d = chosen["D"]

        def contrast(c):
            if mode == "continuation":
                return {key + "_severe_harms": ((c[:, j] == 0) & (d[:, j] == 1)).astype(float)
                        for j, key in enumerate(("b0", "b1"))}
            # NAVSIM METRICS starts with score and no_at_fault_collisions.
            before, after = c[:, 1], d[:, 1]
            return dict(delta=d[:, 0] - c[:, 0], new_1_to_0=((before == 1) & (after == 0)).astype(float),
                        new_1_to_below_1=((before == 1) & (after < 1)).astype(float),
                        rescues_0_to_1=((before == 0) & (after == 1)).astype(float))

        columns = {}
        for arm in arms:
            if arm == "random":
                for key in contrast(chosen["P"]):
                    columns[arm, key] = ((1. - random)*columns["P", key] + random*columns["G", key])
            else:
                columns.update({(arm, key): val for key, val in contrast(chosen[arm]).items()})
        stats = _paired_stats(roots, columns, mask)
        for (arm, key), stat in stats.items():
            if key == "delta":
                stat.pop("count")
                for j, value in enumerate(columns[arm, key]):
                    records[j][f"D_minus_{arm}_{mode}"] = float(value) if mask[j] else None
            results[arm].setdefault(mode, {})[key] = stat
    return results, records


def evaluate_qualification_gate(summary):
    """Apply the seven binding criteria. Missing evidence cannot qualify a run."""
    n = summary["total_roots"]
    edits = summary["n_lockbox_edits_D_vs_M01"]
    m10 = summary["n_lockbox_edits_M10_vs_M01"]
    g = summary["n_lockbox_edits_G_vs_M01"]
    criteria = dict(
        native_parity_100pct=(n > 0 and summary.get("export_parity_ok") == n
                              and summary.get("score_parity_ok") is True
                              and 0. <= summary.get("max_replay_parity_diff", np.inf) <= 1e-6),
        adapter_frozen_pre_bridge=summary.get("adapter_frozen_pre_bridge") is True,
        released_children_ge_1=summary["audit"]["D"]["released_children"] >= 1,
        lockbox_child_edits_and_trips=(edits >= 25 and summary["n_lockbox_edit_trips_D_vs_M01"] >= 8),
        uncertified_edit_ratio_ge_3x=edits > 0 and m10 >= 3 * edits,
        informative_rejected_children_ge_1=summary["informative_rejected_children"] >= 1,
        positive_dev_vs_equal_edit=all((summary.get(f"D_minus_{arm}_Bal_ht") or 0.) > 0.
                                       for arm in ("random", "head_pdm")))
    return dict(criteria=criteria, M10_edit_ratio=m10 / edits if edits else None,
                G_edit_ratio=g / edits if edits else None,
                verdict="PASS_QUALIFICATION" if all(criteria.values()) else "STOP_QUALIFICATION")


def _oracle_features(roots, gt):
    if gt is None:
        return [None] * len(roots)
    names = gt["gt_keys"].tolist()
    if (gt["tokens"].tolist() != shards._tokens(roots) or gt["gt"].shape != (len(roots), len(names))
            or len(set(names)) != len(names) or not np.isfinite(gt["gt"]).all()
            or not set((*v1._CHANNELS["GT"], "speed")).issubset(names)):
        raise ValueError("Invalid GT feature columns or token alignment")
    return [dict(zip(names, values.tolist())) for values in gt["gt"]]


def _fit(roots, indices, banks, scores, gt):
    valid = scores["idm_valid"]
    # Ridge and conflict discovery need a balanced target. Never substitute R for
    # missing I. Keep every bridge row for the R floor, observation and vetoes.
    discovery = [i for i in indices["discovery"] if valid[i]]
    if not discovery:
        raise ValueError("No paired discovery labels")
    replay, idm = scores["metrics_r"], scores["metrics_i"]

    def balanced(i):
        return .5 * (replay[i, :, 0].astype(float) + idm[i, :, 0].astype(float))

    train = [(banks[i], balanced(i)) for i in discovery]
    parents = [roots[i]["parent_trip"] for i in discovery]
    weights = [roots[i]["weight"] for i in discovery]
    coefficients = {key: _ridge_gtrs(train, parents, weights, key == "StrongFlat") for key in _RIDGES}

    def example(i):
        root, bank = roots[i], banks[i]
        picks = gtrs_choices(bank, coefficients)

        def picked(values):
            return {arm: float(values[slot]) for arm, slot in picks.items()}

        return _Example(root["token"], bank, gt[i], picks, picked(balanced(i)) if valid[i] else {},
                        root["weight"], root["parent_trip"], replay=picked(replay[i, :, 0]),
                        idm=picked(idm[i, :, 0]) if valid[i] else None,
                        b0_collision=picked(scores["b0_collision"][i]),
                        b1_collision=picked(scores["b1_collision"][i]))

    examples = {i: example(i) for i in indices["discovery"] + indices["bridge"]}
    pool = [examples[i] for i in indices["discovery"]]
    validation = [examples[i] for i in indices["validation"]]
    bridge = [examples[i] for i in indices["bridge"]]
    paired = _paired(pool)
    fixed = max(GTRS_POLICY_EXPERTS[1:], key=lambda key: sum(r.weight*r.values[key] for r in paired))
    audit = {"ShortlistFixed": dict(expert=fixed)}
    parent, audit["M_01"] = fit_gtrs_policy(pool, validation, bridge, horizontal_only=True)
    policy, audit["D"] = fit_gtrs_policy(pool, validation, bridge)
    if (parent.parent_expert, parent.parent_cell) != (policy.parent_expert, policy.parent_cell):
        raise AssertionError("D and M_01 certified different parents")
    oracle = None
    if gt[0] is not None:
        oracle, audit["B"] = fit_gtrs_policy(pool, validation, bridge, sensor="GT")
    return FrozenGTRS(policy, fixed, coefficients, oracle), audit


def fit_and_qualify_gtrs_dev(roots, export, scores, *, seed=20261220, provenance=None, gt_features=None):
    """Return the receipt, canonical policy document and one audit record per lockbox root."""
    validate_dev_roots(roots)
    folds, indices = v1._folds(roots, seed)
    for kind, data in (("export", export), ("score", scores)):
        _validate_arrays(kind, data, roots)
    if not np.array_equal(scores["shortlists"], export["shortlists"]):
        raise ValueError("GTRS label and export shortlists disagree")
    gt = _oracle_features(roots, gt_features)
    banks = [build_gtrs_bank(poses, dict(zip(GTRS_SCENE_KEYS, values)), heads, ids)
             for poses, values, heads, ids in zip(export["poses_8"], export["scene_values"],
                                                   export["cand_heads"], export["shortlists"])]
    frozen, audit = _fit(roots, indices, banks, scores, gt)
    evidence = dict(provenance or {})
    # A canonical policy identifies the pre-label adapter, independently of lockbox scores.
    bindings = {k: evidence[k] for k in ("roots_sha256", "exporter_sha256", "export_manifest_sha256",
                                        "export_shas", "scorer_sha256") if k in evidence}
    policy = frozen.serialize(dict(_provenance(), **bindings, seed=seed))
    frozen = load_gtrs_frozen_policy(policy)
    held = indices["calibration"]
    lockbox = [roots[i] for i in held]
    decisions = [frozen.decide(banks[i], gt[i]) for i in held]
    picks, random, design = _matched_controls(lockbox, [banks[i] for i in held], decisions)

    # Open the lockbox outcomes only after the ranking, repairs and budgets are fixed.
    labels = {key: scores[key][held] for key in ("metrics_r", "metrics_i", "idm_valid",
                                                 "b0_collision", "b1_collision")}
    paired, records = _paired_audit(lockbox, labels, picks, random)
    for j, record in enumerate(records):
        record.update(guard=decisions[j][1], active_rejection=decisions[j][2],
                      shortlist=shards._json(banks[held[j]].shortlist_indices.tolist()))
    invalid = [r["token"] for r, ok in zip(roots, scores["idm_valid"]) if not ok]
    bad_lockbox = [r["token"] for r, ok in zip(lockbox, labels["idm_valid"]) if not ok]
    summary = dict(**design, **evidence, total_roots=len(roots), n_lockbox=len(held),
                   n_lockbox_trips=len(design["per_trip"]), seed=seed, folds=folds, audit=audit,
                   eval_split="train_lockbox", paired=paired, bootstrap_draws=10000, bootstrap_seed=20261222,
                   invalid_idm_count=len(invalid), invalid_idm_tokens=invalid,
                   lockbox_invalid_idm_count=len(bad_lockbox), lockbox_invalid_idm_tokens=bad_lockbox,
                   policy_canonical_sha256=policy["canonical_sha256"])
    for arm in ("random", "head_pdm", "head_nat"):
        for scheme in ("raw", "ht"):
            summary[f"D_minus_{arm}_Bal_{scheme}"] = paired[arm]["Bal"]["delta"][scheme]
    if frozen.oracle:
        summary["eta_transfer"] = {}
        for mode in ("Bal", "R", "I"):
            summary["eta_transfer"][mode] = {}
            for scheme in ("raw", "ht"):
                deploy = paired["A"][mode]["delta"][scheme]
                oracle = deploy - paired["B"][mode]["delta"][scheme] if deploy is not None else None
                summary["eta_transfer"][mode][scheme] = deploy / oracle if oracle and oracle > 0. else None
    summary.update(evaluate_qualification_gate(summary))
    return summary, policy, records
