"""Discovery-only E8 fitting and frozen, label-free decisions on WoTE banks."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter_ns

import numpy as np

from ._compat import load_cognition
from .cache_io import eval_split_name, validate_splits
from .features import (
    DT, HEADS, NOISE, WOTE, build_candidate_bank, deployable_shortlist, perturb_gt_features,
)

load_cognition()
from hegel_machine.cognition.m13_calibration_graph import DecisionMarginCertificate
from hegel_machine.cognition.m13_contracts import MeasurementReceipt
from hegel_machine.cognition.m13_credit import Payoff
from hegel_machine.cognition.m13_hybrid_engine import Hegel2DHybridEngine

from ..adapters.execution import Action
from ..adapters.scene import Scene
from ..amortization import DrivingAmortizationTracker
from ..bridges import DrivingBridgeVerifier, PairedEffect, WorldHypothesis
from ..predicate_dsl import (
    ConflictGraphDiscoverer, DecisionInterface, DecisionWorld, DrivingPredicate,
    PrefixInvarianceVerifier, Probe,
)
from ..runtime_policy import ActionSafetyShield, KnowledgeGuard, LocalSupport
from ..theory_graph import DrivingAssumption, DrivingTheoryGraph


ARMS = ("A", "SharedShield", "CalibratedReward", "StrongFlat", "ShortlistFixed", "M_00", "M_01", "M_10",
        "B", "C_low", "C_med", "C_high", "D")
SHIELD = ActionSafetyShield()
TIMES = ("T_features", "T_predicate", "T_guard", "T_rank", "T_repair", "T_fallback", "T_total")


def kill3a(g_oracle, g_deploy):
    if g_oracle <= 0.:
        return "NO_POSITIVE_ORACLE_GAIN"
    eta = g_deploy / g_oracle
    if eta >= .70:
        return "PROCEED_TERMINAL_EVAL"
    return "ITERATE_PERCEPTION_INTERFACE" if eta >= .40 else "INFO_ADAPTATION_REQUIRED"


def _summarize(scores, weights, arms=ARMS):
    means = dict(zip(arms, np.average(scores, axis=0, weights=weights).tolist()))
    oracle, deploy = means["B"] - means["A"], means["D"] - means["A"]
    # The M13 attribution API takes horizontal first. Driving names index
    # vertical first. Pre-shortlist archives used A as the incumbent.
    attribution = DrivingAmortizationTracker.attribution(
        *(Payoff(means[k], 0.) for k in ("M_00" if "M_00" in means else "A", "M_01", "M_10", "D")))
    return dict(J=means, G_oracle=oracle, G_deploy=deploy,
                eta_transfer=deploy / oracle if oracle > 0. else None,
                kill3a=kill3a(oracle, deploy), attribution=vars(attribution["U"]),
                I_VH=attribution["U"].interaction)


def _folds(roots, seed):
    validate_splits(roots)
    parents = sorted({r["parent_trip"] for r in roots if r["split"] == "train_discovery"})
    rng = np.random.default_rng(seed)
    if eval_split_name(roots) == "train_lockbox":
        # Validation is a prefix-check sample, never an additional discovery copy.
        validation = rng.permutation(parents)[:max(1, round(.15 * len(parents)))].tolist()
        bridge = sorted({r["parent_trip"] for r in roots if r["split"] == "train_bridge"})
        folds = dict(discovery=parents, validation=validation, bridge=bridge)
        indices = {key: [i for i, r in enumerate(roots) if r["split"] == split]
                   for key, split in (("discovery", "train_discovery"), ("bridge", "train_bridge"),
                                      ("calibration", "train_lockbox"))}
        sample = set(validation)
        indices["validation"] = [i for i in indices["discovery"] if roots[i]["parent_trip"] in sample]
        return folds, indices
    if len(parents) < 3:
        raise ValueError("Discovery, validation and bridge require three distinct parent trips")
    if len(parents) < 15:
        shuffled = rng.permutation(parents).tolist()
        k = max(1, len(shuffled) // 5)
        folds = dict(discovery=shuffled[2*k:], validation=shuffled[:k], bridge=shuffled[k:2*k])
    else:
        # Weight-balanced 5-trip blocks: 40% bridge (~22 trips) and 60% discovery+validation (~33 trips).
        trip_weight = defaultdict(float)
        for r in roots:
            if r["split"] == "train_discovery":
                trip_weight[r["parent_trip"]] += float(r["weight"])
        ordered = sorted(parents, key=lambda p: (-trip_weight[p], p))
        disc, val, brg = [], [], []
        for start in range(0, len(ordered), 5):
            block = list(ordered[start:start+5])
            rng.shuffle(block)
            n_b = max(1, (len(block) * 2) // 5) if len(block) >= 2 else 0
            brg.extend(block[:n_b])
            rem = block[n_b:]
            if len(rem) >= 3:
                val.append(rem[0])
                disc.extend(rem[1:])
            else:
                disc.extend(rem)
        folds = dict(discovery=disc, validation=val, bridge=brg)
    indices = {key: [i for i, r in enumerate(roots) if r["parent_trip"] in group
                     and r["split"] == "train_discovery"] for key, group in folds.items()}
    indices["calibration"] = [i for i, r in enumerate(roots) if r["split"] == "train_calibration"]
    if not indices["calibration"] or any(roots[i]["parent_trip"] in parents for i in indices["calibration"]):
        raise ValueError("Expected a separate, nonempty calibration cohort")
    return folds, indices


@dataclass
class Bank:
    """All online selectors see only this deployable bank. Labels live outside it."""

    poses: np.ndarray
    scene: dict
    candidate: dict
    shortlist: np.ndarray | None = None

    @property
    def base(self):
        return int(self.candidate["final_reward"][:256].argmax())

    @property
    def incumbent(self):
        return "A" if self.shortlist is None else "SharedShield"

    @property
    def command(self):
        return int(np.argmax([self.scene[f"command_{i}"] for i in range(4)]))

    def q(self):
        return self.scene["speed"], self.scene["safe_fraction"]


def _bank(raw, regime, shortlist_k=0):
    poses, _, features = build_candidate_bank(**raw, regime=regime)
    shortlist = None
    if shortlist_k:
        c = features["candidate"]
        shortlist = deployable_shortlist(c["final_reward"], np.column_stack([c[k] for k in HEADS]),
                                         k=shortlist_k)
    return Bank(poses, **features, shortlist=shortlist)


def _log(values):
    return np.log(np.maximum(values, 1e-9))


def _design(bank, nonlinear):
    c = bank.candidate
    fr, pdm = c["final_reward"], c["pdm_hat"]
    heads = np.column_stack([c[k] for k in HEADS])
    reward = np.column_stack((fr, _log(c["im_reward"]), _log(heads), heads, pdm, _log(pdm)))
    if not nonlinear:
        return reward
    nc, dac, ep, ttc, _ = heads.T
    speed, safe = bank.q()
    interactions = np.column_stack((ep, dac, nc, pdm))
    return np.column_stack((
        reward, c["speed_end"]/15., c["peak_decel"]/8., c["max_lat_offset"]/5.,
        c["dist_base"]/5., c["expanded"], np.minimum(c["curvature"], 1.),
        nc*dac, dac*ep, nc*ttc, fr*pdm, speed/15.*interactions, safe*interactions))


def _ridge(train, parents, weights, nonlinear):
    """Choose shrinkage on held discovery trips using within-root ranking error."""
    trips = np.random.default_rng(0).permutation(sorted(set(parents)))
    held = set(trips[:max(1, len(trips)//5)]) if len(trips) > 1 else set()
    # Center both sides on the same slate. Each root contributes its HT weight
    # regardless of how many additional feasible proposals it generated.
    gram = target = val_gram = val_target = 0.
    for (bank, labels), parent, weight in zip(train, parents, weights):
        ids = bank.shortlist
        if ids is None:
            top = np.argsort(-bank.candidate["final_reward"][:256], kind="stable")[:32]
            ids = np.r_[top, np.arange(256, len(labels))]
        x, y = _design(bank, nonlinear)[ids], labels[ids]
        x -= x.mean(axis=0)
        scale = weight / len(ids)
        xx, xy = scale * (x.T @ x), scale * (x.T @ (y - y.mean()))
        if parent in held:
            val_gram += xx
            val_target += xy
        else:
            gram += xx
            target += xy

    identity = np.eye(len(target))
    alpha = 100.
    if held:
        def error(a):
            beta = np.linalg.solve(gram + a*identity, target)
            # Weighted squared error, omitting the constant y'y term.
            return beta @ val_gram @ beta - 2. * (beta @ val_target)

        alpha = min((1., 10., 100., 1000., 10000.), key=error)
    return np.linalg.solve(gram + val_gram + alpha*identity, target + val_target)


def _rank(bank, expert, coefficients):
    c = bank.candidate
    if expert in coefficients:
        return np.einsum("ij,j->i", _design(bank, expert == "StrongFlat"), coefficients[expert])
    fr = c["final_reward"]
    if expert == "SharedShield":
        return fr
    if expert == "PureSim":
        return c["pdm_hat"] + .05*fr
    if expert == "DAC_local":
        return fr + 1.5*c["pdm_hat"] - .12*c["dist_base"]
    log_nc, log_dac = _log(c["nc"]), _log(c["dac"])
    if expert == "EP_boost":
        return fr + 1.4*c["ep"] + .6*log_dac + .6*log_nc
    if expert == "EP_strong":
        return fr + 2.2*c["ep"] + 1.2*log_dac + 1.2*log_nc
    if expert == "DAC_guard":
        return fr + 2.*log_dac + .8*log_nc
    if expert == "NC_guard":
        return fr + 2.5*log_nc + _log(c["ttc"])
    if expert == "Brake_safe":
        return fr + 1.2*(log_nc + log_dac) - .05*c["speed_end"]
    if expert == "Brake_dx":
        return fr + .8*log_nc + .8*log_dac - .08*c["x_end_rel"]
    if expert == "Brake_ttc":
        return fr + 1.5*_log(c["ttc"]) + 1.5*log_nc - .08*c["speed_end"]
    raise ValueError(f"Unknown selector {expert}")


def _admissible(bank, index, rear_observed=True):
    """Check three half-second arc segments. NAVSIM v2 has surround coverage.

    In Top-15 shortlist mode, retains the frozen incumbent A unless catastrophic
    predicted collision (NC < 0.50), severe off-road risk (DAC < 0.20), or
    physical overspeed occurs; any deviation away from A must satisfy all safety
    and kinematic bounds plus non-regressive safety dominance over A.
    """
    c = bank.candidate
    speed = bank.scene["speed"]
    deltas = np.diff(bank.poses[index, :3], axis=0, prepend=np.zeros((1, 3)))
    step_dist = np.hypot(deltas[:, 0], deltas[:, 1])
    step_vel = step_dist / DT
    lim = SHIELD.limits
    if bank.shortlist is not None and int(index) == int(bank.base):
        return bool(c["nc"][index] >= .5 and c["dac"][index] >= .2 and step_vel.max() <= lim.max_speed)
    if not (c["nc"][index] >= .9 and c["dac"][index] >= .5 and c["ttc"][index] >= .5):
        return False
    if bank.shortlist is not None and int(index) != int(bank.base):
        b = int(bank.base)
        if not (c["nc"][index] >= c["nc"][b] - .01
                and c["dac"][index] >= c["dac"][b] - .01
                and c["ttc"][index] >= c["ttc"][b] - .05):
            return False
    step_acc = np.diff(step_vel, prepend=speed) / DT
    d_yaw = np.abs(np.arctan2(np.sin(deltas[:, 2]), np.cos(deltas[:, 2])))
    lat_acc = d_yaw / DT * step_vel
    if not (step_vel.max() <= lim.max_speed and step_acc.min() >= -lim.max_braking
            and step_acc.max() <= lim.max_acceleration and lat_acc.max() <= lim.max_lateral_acceleration):
        return False
    if rear_observed:
        return True
    # T21 applies the unknown-rear restrictions to the deepest braking step
    # and lateral motion relative to the frozen path.
    deviation = float(np.max(np.abs(bank.poses[index, :3, 1]-bank.poses[bank.base, :3, 1])))
    change = Action(str(index), min(0., float(step_acc.min())), deviation if deviation > .25 else 0., 1.5)
    return SHIELD.allows(change, Scene(speed))


def _repair(bank, scores, checked=None):
    if checked is None:
        checked = {}
    ids = bank.shortlist
    order = (np.argsort(-scores, kind="stable") if ids is None
             else ids[np.argsort(-scores[ids], kind="stable")])
    for i in order:
        if i not in checked:
            checked[i] = _admissible(bank, i)
        if checked[i]:
            return int(i)
    return None


def _choices(bank, coefficients):
    picks = {"A": bank.base}
    checked = {}
    for expert in (*_POLICY_EXPERTS[1:], *coefficients):
        pick = _repair(bank, _rank(bank, expert, coefficients), checked)
        picks[expert] = bank.base if pick is None else pick
    return picks


# Predicate DSL scalar slots have a sensor-specific interpretation. These
# charts are never passed to the physical shield. Publish the bindings so
# a WoTE probability cannot be mistaken for a measured distance in metres.
_SLOTS = ("front_gap", "rear_gap", "front_speed", "rear_speed", "lateral_clearance",
          "occluder_gap", "occluder_lateral", "occluder_width", "conflict_zone_gap",
          "cross_gap", "cross_lateral", "cross_speed", "merge_gap", "merge_lateral", "merge_speed")
_POLICY_EXPERTS = ("A", "SharedShield", "EP_boost", "EP_strong", "DAC_local",
                   "DAC_guard", "NC_guard", "Brake_safe", "PureSim", "Brake_dx", "Brake_ttc")
_CHANNELS = {
    "GT": ("front_gap", "rear_gap", "front_speed", "rear_speed", "lateral_clearance",
           "static_occluder_gap", "dynamic_occluder_gap", "centerline_offset", "longitudinal_ttc",
           "crossing_ttc", "vru_front_gap", "vru_lateral_gap", "drivable_clearance",
           "rear_closing", "lateral_closing"),
    "WoTE": ("top_nc", "top_dac", "top_ttc", "top_ep", "top_pdm", "pdm_headroom",
             "dac_headroom", "nc_headroom", "ep_headroom", "safe_fraction", "score_gap",
             "command_1", "command_2", "brake_spread", "yaw_rate"),
}
_SIGNED = {"front_speed", "rear_speed", "drivable_clearance", "rear_closing", "lateral_closing",
           "centerline_offset", "brake_spread", "yaw_rate"}
_MIN_DISCOVERY = 25
_MIN_CELL = 15
_DISCOVERY_FLOOR = -.002
_BRIDGE_FLOOR = -.001
_ROUNDING = 1e-12  # Inclusive thresholds after subtracting two floating point scores.


def _chart(sensor, features):
    # Scene accepts nonnegative scalars. Translate signed channels by a
    # fixed origin, with a saturation floor outside the physical range.
    return Scene(float(features["speed"]), cross_visible=1., **{
        slot: max(0., float(features[k]) + (50. if k in _SIGNED else 0.))
        for slot, k in zip(_SLOTS, _CHANNELS[sensor])})


@dataclass
class Example:
    token: str
    bank: Bank
    gt: dict
    picks: dict
    values: dict
    weight: float
    parent_trip: str
    replay: dict | None = None
    idm: dict | None = None
    b0_collision: dict | None = None
    b1_collision: dict | None = None

    def scene(self, sensor):
        return _chart(sensor, self.gt if sensor == "GT" else self.bank.scene)

    def world(self, sensor):
        # Actions are fixed selection algorithms, independent of anchor order.
        interface = DecisionInterface((self.bank.command, int(self.bank.scene["speed"]//8.)),
                                      tuple(Action(k, 0.) for k in self.picks), (), ())
        # A selector returning the incumbent makes no edit. Count that action
        # once so aliases cannot conceal a conflict between keeping and
        # changing the trajectory. Training still scores every selector.
        incumbent = self.bank.incumbent
        losses = {k: -v for k, v in self.values.items()
                  if k == incumbent or (k != "A" and self.picks[k] != self.picks[incumbent])}
        return DecisionWorld(interface, self.scene(sensor), losses, weight=self.weight)


def _oof_folds(pool, n_folds=5):
    trip_weight = defaultdict(float)
    for r in pool:
        trip_weight[r.parent_trip] += float(r.weight)
    ordered = sorted(trip_weight, key=lambda p: (-trip_weight[p], p))
    fold_of = {p: idx % n_folds for idx, p in enumerate(ordered)}
    return [[idx for idx, r in enumerate(pool) if fold_of[r.parent_trip] == f] for f in range(n_folds)]


def _oof_gain(pool, folds, columns, predicates):
    total = sum(r.weight for r in pool)
    min_cell = 1 if len(pool) < _MIN_DISCOVERY else _MIN_CELL
    signatures = list(zip(*(columns[p] for p in predicates))) if predicates else [()] * len(pool)
    gain_sum = 0.
    by_mode = [0., 0.]
    for val_ids in folds:
        if not val_ids:
            continue
        val_set = set(val_ids)
        train_ids = [idx for idx in range(len(pool)) if idx not in val_set]
        if not train_ids:
            continue
        fallback = _winner([pool[idx] for idx in train_ids])
        cells = defaultdict(list)
        if predicates:
            for idx in train_ids:
                cells[signatures[idx]].append(pool[idx])
        winners = {bits: _winner(rows) for bits, rows in cells.items() if len(rows) >= min_cell}
        for idx in val_ids:
            expert = winners.get(signatures[idx], fallback)
            row = pool[idx]
            gain_sum += row.weight * (row.values[expert] - row.values["A"])
            if row.idm is not None:
                for j, scores in enumerate((row.replay, row.idm)):
                    by_mode[j] += row.weight * (scores[expert] - scores["A"])
    if min(by_mode) < (_DISCOVERY_FLOOR - _ROUNDING) * total:
        return -np.inf
    return gain_sum / total


def _validated_predicates(graph, probes, pool, scenes, max_preds=2):
    """Select predicates strictly inside the discovery pool via 5-fold parent-trip OOF CV."""
    if not graph.edges:
        return ()
    columns = {probe.predicate: tuple(probe.predicate.evaluate(s) for s in scenes) for probe in probes}
    folds = _oof_folds(pool, n_folds=5)
    selected, current = (), _oof_gain(pool, folds, columns, ())
    for _ in range(max_preds):
        best, best_gain = None, current + .0004
        for p in columns:
            if any(q.name == p.name for q in selected):
                continue
            score = _oof_gain(pool, folds, columns, (*selected, p))
            if score > best_gain and graph.separated(p):
                best, best_gain = p, score
        if best is None:
            break
        selected += (best,)
        current = best_gain
    return selected


def _discover(sensor, pool, validation, tiny):
    worlds = [r.world(sensor) for r in pool]
    val_worlds = worlds if validation is pool else [r.world(sensor) for r in validation]
    graph = ConflictGraphDiscoverer(worlds, val_worlds, epsilon=.005)
    slots = dict(zip(_SLOTS, _CHANNELS[sensor]), speed="speed")
    quantiles = (50,) if tiny else (15, 25, 40, 50, 65, 75, 85)
    probes = []
    for slot, channel in slots.items():
        values = np.array([getattr(w.scene, slot) for w in worlds])
        if values.min() == values.max():
            continue
        unique = np.unique(values)
        thresholds = [float(.5 * (unique[0] + unique[1]))] if len(unique) == 2 else np.unique(np.percentile(values, quantiles))
        for threshold in thresholds:
            if not tiny and not .08 <= np.mean(values < threshold) <= .92:
                continue
            expr = f"public.{slot} < {float(threshold)!r}"
            probes.append(Probe(DrivingPredicate(channel, expr, sensor=sensor + "@1"), 1., .1))
    if tiny:
        selected = graph.discover(probes, budget=2.21)
    else:
        scenes = [w.scene for w in worlds]
        selected = _validated_predicates(graph, probes, pool, scenes)
    return selected, dict(E_I=len(graph.edges), coverage=graph.coverage(selected),
                          slots=slots,
                          selected={p.name: p.expression for p in selected})


def _bits(predicates, scene):
    return tuple(p.evaluate(scene) for p in predicates)


def _verify_prefix(rows, sensor, predicates):
    # Exercise the actual decoder on records carrying hostile terminal metadata.
    def run(frames, t):
        return _bits(predicates, Scene.from_raw(frames[t]))

    for r in rows:
        frame = vars(r.scene(sensor))
        PrefixInvarianceVerifier.verify(run, [dict(frame, terminal=0.), {"speed": 10.}],
                                        [dict(frame, terminal=1.), {"speed": 0.}], 0)


def _observation(verifier, row):
    """Test consistency of safe-anchor prevalence on disjoint even/odd heads.

    This is a cross-sectional observation check on the shared WoTE interface.
    It makes no claim of independent sensor frames or measured peer motion.
    """
    values = row.bank.candidate["safety"][:256] >= .9
    decoder = DrivingPredicate("fraction", "public.lateral_clearance", sensor="WoTE@1")
    def reading(offset):
        return MeasurementReceipt(f"{row.token}/{offset}", "anchor_split", "WoTE@1", 1, 1,
                                  row.token, row.token, row.token, 0., None, (),
                                  {"lateral_clearance": float(values[offset::2].mean())},
                                  {}, None, 0., False)
    fit = reading(0)
    world = WorldHypothesis(row.token, "fraction", "even", fit.public_view["lateral_clearance"], 0.)
    return verifier.verify_obs(decoder.compile_scalar_contract(), [world], fit=[fit], held=[reading(1)],
                               required_charts={"fraction"}, cutoff=0.)


def _winner(rows):
    incumbent = rows[0].bank.incumbent
    candidates = [k for k in _POLICY_EXPERTS if k in rows[0].values and (k != "A" or k == incumbent)]
    if rows[0].idm is not None:
        candidates = [k for k in candidates
                      if all(_gain(rows, k, "A", field) >= _DISCOVERY_FLOOR - _ROUNDING
                             for field in ("replay", "idm"))]
    if not candidates:
        return incumbent
    return max(candidates, key=lambda k: sum(r.weight*r.values[k] for r in rows))


def _gain(rows, expert, baseline, field="values"):
    return (sum(r.weight * (getattr(r, field)[expert] - getattr(r, field)[baseline]) for r in rows)
            / sum(r.weight for r in rows))


def _clustered(gains, parents, weights):
    """HT ratio estimator with a single weighted residual per parent trip."""
    _, groups = np.unique(parents, return_inverse=True)
    mass = np.bincount(groups, weights=weights)
    sums = np.bincount(groups, weights=np.multiply(weights, gains))
    total, n = mass.sum(), len(mass)
    mean = sums.sum() / total
    residual = sums - mean * mass
    se = np.sqrt(n / (n - 1) * np.sum(residual**2)) / total if n > 1 else 0.
    return dict(mean=float(mean), se=float(se), lcb=float(mean - .5*se), n_clusters=n,
                n_eff_trip=float(total**2 / (mass @ mass)))


def _multi_regime_effects(held, expert, baseline, tiny):
    parents = [r.parent_trip for r in held]
    weights = [r.weight for r in held]
    stats = {}
    for name, anchor in (("parent", baseline), ("A", "A"), ("shield", "SharedShield")):
        fields = (("R", "replay"), ("I", "idm"), ("bal", "values"))
        for mode, field in fields:
            if name == "shield" and mode != "bal":
                continue
            gains = [getattr(r, field)[expert] - getattr(r, field)[anchor] for r in held]
            stats[f"{mode}_vs_{name}"] = _clustered(gains, parents, weights)
    bal = stats["bal_vs_parent"]
    diagnostic = dict(n_clusters=bal["n_clusters"], n_eff_trip=bal["n_eff_trip"],
                      synthetic_fallback=tiny and bal["n_clusters"] < 4)
    for comparison, result in stats.items():
        for metric in ("mean", "se", "lcb"):
            diagnostic[f"{metric}_{comparison}"] = result[metric]
            if comparison.endswith("_vs_parent"):
                diagnostic[f"{metric}_{comparison.split('_')[0]}"] = result[metric]
    for mode in ("b0", "b1"):
        flags = [getattr(r, mode + "_collision") for r in held]
        diagnostic["v_severe_" + mode] = sum(int(f[expert] == 1 and f["A"] == 0) for f in flags)

    passed = ((bal["n_clusters"] >= 4 or tiny)
              and diagnostic["v_severe_b0"] == diagnostic["v_severe_b1"] == 0
              and all(stats[mode + "_vs_parent"]["lcb"] >= _BRIDGE_FLOOR - _ROUNDING
                      and stats[mode + "_vs_A"]["mean"] >= _BRIDGE_FLOOR - _ROUNDING
                      for mode in ("R", "I"))
              and bal["lcb"] > 0. and stats["bal_vs_A"]["mean"] > 0.
              and stats["bal_vs_shield"]["mean"] >= -_ROUNDING)
    effects = [PairedEffect("balanced", bal["mean"], (), (), root_id="population")]
    return effects, bal["lcb"], passed, diagnostic


def _bridge_effects(held, expert, baseline):
    """Use the paired population as the intervention unit for clustered evidence."""
    gains = [r.values[expert] - r.values[baseline] for r in held]
    stats = _clustered(gains, [r.parent_trip for r in held], [r.weight for r in held])
    if stats["n_clusters"] < 4:
        effects = [PairedEffect("R", g, (), (), root_id=r.token) for r, g in zip(held, gains)]
        lower = .5 * (float(np.mean(gains)) + min(gains))
        dual = all(r.values[expert] >= r.values["SharedShield"] and
                   r.values[expert] >= r.values["A"] for r in held)
    else:
        # Observation and execution still cover every root.
        effects = [PairedEffect("R", stats["mean"], (), (), root_id="population")]
        lower = stats["lcb"]
        dual = (_gain(held, expert, "A") >= 0. and _gain(held, expert, "SharedShield") >= 0.
                and lower > 0.)
    detail = dict(n_clusters=stats["n_clusters"], n_eff_trip=stats["n_eff_trip"],
                  mean_R=stats["mean"], se_R=stats["se"], lcb_R=lower)
    return effects, lower, dual, detail


def _certify(graph, tracker, key, expert, baseline_expert, predicate, rows, held,
             diagnostics=None, tiny=False):
    verifier = DrivingBridgeVerifier(tolerance=.15)
    if held[0].idm is not None:
        effects, lower, dual, detail = _multi_regime_effects(held, expert, baseline_expert, tiny)
    else:
        effects, lower, dual, detail = _bridge_effects(held, expert, baseline_expert)
    observations, timings = [], []
    for r in held:
        observations.append(_observation(verifier, r))
        windows = [(0., 1.5)] if (r.picks[expert] == r.bank.base or _admissible(r.bank, r.picks[expert])) else []
        timings.append(verifier.verify_exec(windows, 0., 1.5))
    verdict = verifier.verify_all(
        min(observations, key=lambda v: v.passed), effects, min(timings, key=lambda v: v.passed),
        mandatory=(effects[0].cell,), mandatory_roots=frozenset(e.root_id for e in effects),
        lcb_pop=lower, dual_anchor_pass=dual)
    tracker.record_proposal(key, float(len(held)), None if verdict.passed else
                            verdict.intervention.release_decision.value)
    chain = DrivingAssumption(predicate.sensor, "decode_" + key, predicate.name + "@1",
                              "scope_" + key, key)
    gains = np.array([r.values[expert] - r.values[baseline_expert] for r in rows])
    evidence = sha256(repr((baseline_expert, [(r.token, r.parent_trip, r.weight)
                                             for r in held])).encode()).hexdigest()
    cert = DecisionMarginCertificate(
        key, expert, max(0., _gain(rows, expert, baseline_expert)), chain.premises,
        float(gains.std()/np.sqrt(len(gains))), dict.fromkeys(chain.premises, 1.), 0.,
        float(np.maximum(0., -gains).mean()), float(len(held)), dict.fromkeys(chain.premises, evidence))

    def stage(staged):
        staged.hybrid.register_contract(predicate.compile_scalar_contract())
        staged.hybrid.register_contract(predicate.compile_policy({expert: f"z.{predicate.name}"}))
        staged.register_assumption(chain, cert)

    passed = graph.revise_assumption(stage, lambda staged: staged.authorize(key, verdict))
    if diagnostics is not None:
        diagnostics[key] = dict(detail, expert=expert, baseline_expert=baseline_expert,
                                n_roots=len(held), observation_passed=verdict.obs.passed,
                                execution_passed=verdict.execution.passed, passed=passed)
    return passed


@dataclass
class Policy:
    sensor: str
    predicates: tuple
    graph: DrivingTheoryGraph
    scopes: dict
    vertical: dict
    parent_cell: tuple[KnowledgeGuard, str] | None = None

    def route(self, bank, bits):
        """Keep child activation distinct from the final action after repair."""
        for child, cell in ((True, self.scopes.get(bits)), (False, self.parent_cell)):
            if cell is None:
                continue
            guard, key = cell
            state = guard.assess(dict(zip(guard.dimensions, bank.q())))
            if state == "GRAY":
                return "GRAY", bank.incumbent, False
            if state == "ACTIVE" and self.graph.is_eligible(key):
                return "ACTIVE", self.graph.recertification.certificates[key].action_id, child
        return "OUT", bank.incumbent, False

    def assess(self, bank, bits):
        return self.route(bank, bits)[:2]

    def choose(self, bank, features):
        bits = _bits(self.predicates, _chart(self.sensor, features))
        return self.assess(bank, bits)[1], bits


def _guard(rows):
    return KnowledgeGuard(("speed", "safe_fraction"),
                          tuple(LocalSupport(r.bank.q(), (4., .25)) for r in rows))


def _cells(rows, predicates, sensor):
    cells = defaultdict(list)
    for r in rows:
        cells[_bits(predicates, r.scene(sensor))].append(r)
    return cells


def _fit_policy(sensor, train, validation, bridge, horizontal_only=False, prefix_only=False):
    tiny = len(train) < _MIN_DISCOVERY
    pool = train if tiny or prefix_only else (train + validation)
    # The explicit design uses all five folds whenever five trips exist,
    # including small fixtures. Retain the legacy small-sample discovery rule.
    greedy = tiny and (not prefix_only or len({r.parent_trip for r in pool}) < 5)
    diagnostics = {}
    if horizontal_only:
        predicates, audit = (), {}
    else:
        predicates, audit = _discover(sensor, pool, pool if prefix_only else validation, greedy)
    _verify_prefix(validation, sensor, predicates)
    graph = DrivingTheoryGraph(Hegel2DHybridEngine(vertical_enabled=not horizontal_only))
    tracker = DrivingAmortizationTracker(graph.hybrid.credit)
    # Freeze the global and local winners before testing any bridge outcomes.
    best_global = _winner(pool)
    by_cell = {} if horizontal_only else _cells(pool, predicates, sensor)
    vertical = {bits: _winner(rows) for bits, rows in by_cell.items()}
    parent_cell = None
    parent_expert = pool[0].bank.incumbent
    synthetic = tiny and len({r.parent_trip for r in bridge}) < 4
    parent_key = "root@1"
    parent_oof_ok = greedy or _oof_gain(pool, _oof_folds(pool, n_folds=5), {}, ()) > 0.
    if best_global != parent_expert and parent_oof_ok:
        predicate = DrivingPredicate("global_scope", "True", sensor=sensor+"@1")
        guard = _guard(pool)
        held = bridge
        if pool[0].idm is not None:
            held = [r for r in bridge if guard.assess(dict(zip(guard.dimensions, r.bank.q()))) == "ACTIVE"]
        if held and _certify(graph, tracker, parent_key, best_global, parent_expert, predicate, pool, held,
                             diagnostics, synthetic):
            parent_cell, parent_expert = (guard, parent_key), best_global

    scopes = {}
    # Without a split the empty cell would simply repeat the global test.
    if predicates:
        bridge_cells = _cells(bridge, predicates, sensor)
        for i, (bits, rows) in enumerate(sorted(by_cell.items())):
            expert = vertical[bits]
            if expert == parent_expert or (not tiny and len(rows) < _MIN_CELL):
                continue
            if not tiny and (_gain(rows, expert, parent_expert) <= 0.
                             or _gain(rows, expert, "A") < 0.):
                continue
            guard = _guard(rows)
            held = [r for r in bridge_cells[bits]
                    if guard.assess(dict(zip(guard.dimensions, r.bank.q()))) == "ACTIVE"]
            if len(held) < (1 if tiny or pool[0].idm is not None else 6):
                continue
            expr = " and ".join(f"({p.expression})" if bit else f"not ({p.expression})"
                                for p, bit in zip(predicates, bits))
            predicate = DrivingPredicate(f"cell_{i}", expr, sensor=sensor+"@1")
            key = f"select_{i}@1"
            if _certify(graph, tracker, key, expert, parent_expert, predicate, rows, held,
                        diagnostics, synthetic):
                scopes[bits] = guard, key
    decisions = {str(bits): graph.recertification.certificates[key].action_id
                 for bits, (_, key) in scopes.items()}
    if parent_cell:
        decisions[parent_key] = parent_expert
    # Keep the cell rejection ledger separate from the new global proposal.
    cell_rejections = Counter(p.rejection for p in tracker.proposals
                              if p.shot_id != parent_key and p.rejection)
    parent_rejection = next((p.rejection for p in tracker.proposals if p.shot_id == parent_key), None)
    audit.update(prefix_checks=len(validation), discovery_n=len(pool), proposals=len(tracker.proposals),
                 rule_diagnostics=diagnostics, released_children=len(scopes),
                 released=len(decisions), bridge_queries=tracker.proposal_cost,
                 rejected=dict(cell_rejections), parent_rejection=parent_rejection,
                 total_rejected=dict(tracker.rejections), decisions=decisions)
    return Policy(sensor, predicates, graph, scopes, vertical, parent_cell), audit


def _deploy(raw, regime, policy, coefficients, shortlist_k=0, activations=None):
    """Timed D path. No root metadata, GT features, replay labels or scores enter."""
    start = perf_counter_ns()
    bank = _bank(raw, regime, shortlist_k)
    t1 = perf_counter_ns()
    bits = _bits(policy.predicates, _chart("WoTE", bank.scene))
    t2 = perf_counter_ns()
    state, expert, child = policy.route(bank, bits)
    t3 = perf_counter_ns()
    scores = _rank(bank, expert, coefficients) if expert != "A" else None
    t4 = perf_counter_ns()
    pick = _repair(bank, scores) if scores is not None else None
    t5 = perf_counter_ns()
    if pick is None:
        pick = bank.base
        if scores is not None:
            state = "NO_FEASIBLE_ACTION"
    stop = perf_counter_ns()
    if activations is not None:
        activations["D"] = child
    times = np.diff([start, t1, t2, t3, t4, t5, stop]).tolist() + [stop - start]
    return bank, pick, bits, state, np.asarray(times)/1e6


def _latency(samples):
    return {name: dict(zip(("P50", "P95", "P99", "Max"), np.percentile(x, [50, 95, 99, 100]).tolist()),
                       pct_over_5ms=float(100.*np.mean(x > 5.)))
            for name, x in zip(TIMES, np.asarray(samples).T)}


def _verify_deployment(raw, regime, policy, coefficients, shortlist_k=0):
    """Run the frozen D path on raw WoTE records under a changed evaluation suffix."""
    def trace(frames, t):
        bank, pick, bits, state, _ = _deploy(frames[t]["wote"], regime, policy, coefficients, shortlist_k)
        return bank.scene, bits, state, pick, bank.poses[pick].tobytes()

    frame = dict(wote=raw, speed=float(np.hypot(*raw["ego_status"][4:6])))
    return PrefixInvarianceVerifier.verify(
        trace, [dict(frame, terminal=True), {"speed": 10.}],
        [dict(frame, terminal=False), {"speed": 0.}], 0)


def _decide(raw, gt, token, regime, seed, policies, coefficients, shortlist_k=0, activations=None):
    bank, pick, bits, state, times = _deploy(raw, regime, policies["D"], coefficients,
                                             shortlist_k, activations)
    choices = _choices(bank, coefficients)
    out = {k: choices[k] for k in ("A", "SharedShield", "CalibratedReward", "StrongFlat")
           if k in choices}
    out["M_00"] = choices[bank.incumbent]
    out["ShortlistFixed"] = choices[policies.get("ShortlistFixed", "SharedShield")]
    out["M_01"] = choices[policies["M_01"].choose(bank, bank.scene)[0]]
    out["M_10"] = choices[policies["D"].vertical.get(bits, bank.incumbent)]
    out["D"] = pick
    for arm in ("B", "C_low", "C_med", "C_high"):
        features = gt
        if arm != "B":
            digest = sha256(f"{seed}/{token}".encode()).digest()
            rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
            features = perturb_gt_features(gt, arm[2:], rng)
        policy = policies["B"]
        _, expert, child = policy.route(bank, _bits(policy.predicates, _chart(policy.sensor, features)))
        out[arm] = choices[expert]
        if activations is not None:
            activations[arm] = child
    for arm in ("CalibratedReward", "StrongFlat"):
        out.setdefault(arm, out["M_00"])
    return bank, [out[k] for k in ARMS], state, times


def _transfer_design(roots, selected, activations, seed):
    """Freeze input interventions and dropout masks without observing any outcomes."""
    weights = [r["weight"] for r in roots]
    picks = dict(zip(ARMS, selected.T))
    child = {arm: np.array([a[arm] for a in activations]) for arm in activations[0]}
    child["M_01"] = np.zeros(len(roots), dtype=bool)
    rows = []

    def add(tree, inputs, arm, dropped=(), matched=None):
        active = child[arm].copy()
        choices = picks[arm].copy()
        if len(dropped):
            active[dropped] = False
            choices[dropped] = picks["M_01"][dropped]
        reference = child[tree]
        indicators = dict(action_change_rate_vs_M01=choices != picks["M_01"],
                          child_activation_rate=active, parent_to_child_rate=~reference & active,
                          child_to_parent_rate=reference & ~active)
        row = dict(tree=tree, input=inputs, arm=arm, raw=None, ht=None, paired_linear_contrast=None,
                   **{k: float(v.mean()) for k, v in indicators.items()},
                   rates_ht={k: float(np.average(v, weights=weights)) for k, v in indicators.items()})
        if matched is not None:
            row.update(matched_input=matched, dropped_tokens=[roots[j]["token"] for j in dropped])
        rows.append(row)

    # The DSL slots have different physical meanings in the two sensors.
    # Only the predicate-free parent accepts every input without translation.
    add("B", "GT", "B")
    add("D", "Deployable", "D")
    noise = (("Low noise", "C_low"), ("Med noise", "C_med"), ("High noise", "C_high"))
    # A seeded ordering gives nested controls with exactly the observed number
    # of lost GT children. The fallback is the same frozen parent as M_01.
    order = sorted(np.flatnonzero(child["B"]), key=lambda j: sha256(
        f"dropout/{seed}/{roots[j]['token']}".encode()).digest())
    for name, arm in noise:
        add("B", name, arm)
        lost = int(np.count_nonzero(child["B"] & ~child[arm]))
        add("B", "random_child_dropout", "B", order[:lost], name)
    for name in ("GT", "Low noise", "Med noise", "High noise", "Deployable"):
        add("M_01", name, "M_01")
    return dict(rows=rows, paired_linear_contrast=None,
                unavailable_inputs={"B": ["Deployable"], "D": ["GT", "Low noise", "Med noise", "High noise"]},
                vertical_transfer_status="IDENTIFIED" if child["D"].any() else "UNIDENTIFIED")


def _score_transfer_matrix(design, roots, scores, arms=ARMS):
    """Score the saved interventions using root-paired outcomes from one traffic mode."""
    weights = [r["weight"] for r in roots]
    parents = [r["parent_trip"] for r in roots]
    positions = {r["token"]: j for j, r in enumerate(roots)}
    columns = dict(zip(arms, np.asarray(scores, dtype=float).T))
    oracle = columns["B"] - columns["A"]
    rows = []
    for row in design["rows"]:
        current = columns[row["arm"]].copy()
        dropped = [positions[token] for token in row.get("dropped_tokens", ()) if token in positions]
        current[dropped] = columns["M_01"][dropped]
        paired = _clustered((current - columns["A"]) - .7 * oracle, parents, weights)
        # Lower endpoint of a two-sided 95% normal interval. A single trip
        # cannot identify sampling uncertainty.
        se = paired["se"] if paired["n_clusters"] > 1 else None
        lower = paired["mean"] - 1.96 * se if se is not None else None
        contrast = dict(mean=paired["mean"], se=se, lcb_95=lower, passed=lower is not None and lower > 0.,
                        n_clusters=paired["n_clusters"], n_eff_trip=paired["n_eff_trip"])
        rows.append(dict(row, raw=float(current.mean()), ht=float(np.average(current, weights=weights)),
                         paired_linear_contrast=contrast))
    deploy = next(r for r in rows if r["tree"] == "D")
    return dict(design, rows=rows, paired_linear_contrast=deploy["paired_linear_contrast"])


def _evaluate_frozen(roots, indices, raw_fn, gt_fn, labels_fn, regime, seed, policies,
                     coefficients, shortlist_k):
    held = [roots[i] for i in indices]
    selected, scores, poses, timings, activations, guards = [], [], [], [], [], Counter()
    for i in indices:
        trace = {}
        bank, picks, state, times = _decide(raw_fn(i), gt_fn(i), roots[i]["token"], regime, seed,
                                           policies, coefficients, shortlist_k, trace)
        selected.append(picks)
        poses.append(bank.poses[picks])
        timings.append(times)
        activations.append(trace)
        guards[state] += 1
        if labels_fn is not None:
            scores.append(np.asarray(labels_fn(i, bank))[picks])
    selected = np.asarray(selected)
    design = _transfer_design(held, selected, activations, seed)
    if labels_fn is not None:
        scores = np.asarray(scores)
        design = _score_transfer_matrix(design, held, scores)
    else:
        scores = np.full(selected.shape, np.nan)
    return design, dict(guards), dict(indices=selected, trajectories=np.asarray(poses),
                                      replay_scores=scores, latency_ms=np.asarray(timings))


def evaluate_frozen_transfer_matrix(roots, indices, raw_fn, gt_fn, labels_fn, regime, seed,
                                    policies, coefficients, shortlist_k):
    """Apply frozen rules on evaluation indices. Optional labels_fn(i, bank) scores picks only."""
    if isinstance(indices, dict):
        indices = indices["calibration"]
    return _evaluate_frozen(roots, indices, raw_fn, gt_fn, labels_fn, regime, seed, policies,
                            coefficients, shortlist_k)[0]


def _shortlist_targets(labels, position, bank, regime):
    """Expand only the matched development slate. Off-slate targets remain undefined."""
    ids = bank.shortlist
    expected = labels["shortlist_indices"][position]
    if (np.count_nonzero((expected >= 0) & (expected < 256)) != np.count_nonzero(ids < 256)
            or not np.array_equal(expected[:len(ids)], ids)):
        raise ValueError("Official shortlist indices differ from predicted heads")
    if regime == "A2":
        if (np.count_nonzero(expected >= 0) != len(ids)
                or ("poses_sha256" in labels and labels["poses_sha256"][position] !=
                    sha256(bank.poses[256:].tobytes()).hexdigest())):
            raise ValueError("Missing or mismatched official A2 shortlist labels")
    targets = {}
    for key in ("replay_scores", "idm_scores", "b0_collision", "b1_collision"):
        values = np.asarray(labels[key][position][:len(ids)], dtype=float)
        if (values.shape != ids.shape or not np.isfinite(values).all()
                or (key.endswith("collision") and not np.isin(values, (0, 1)).all())):
            raise ValueError(f"Invalid development labels for {key}")
        targets[key] = np.full(len(bank.poses), np.nan)
        targets[key][ids] = values
    return targets


def _score_summary(scores, weights, arms=ARMS):
    return {key: _summarize(scores, w, arms) for key, w in (("raw", None), ("ht", weights))}


def fit_and_evaluate(roots, data, replay=None, regime="A1", seed=20261220, additions=None,
                     shortlist_k: int = 0, shortlist_labels=None):
    """Freeze development choices before opening any evaluation replay scores."""
    folds, indices = _folds(roots, seed)
    split = eval_split_name(roots)
    multi = shortlist_labels is not None
    if shortlist_k < 0 or (not multi and replay is None):
        raise ValueError("Expected a nonnegative shortlist size and official development scores")
    dev = [i for i, r in enumerate(roots) if r["split"] != split]
    if multi:
        ids = shortlist_labels["shortlist_indices"]
        if "tokens" in shortlist_labels:
            tokens = np.asarray(shortlist_labels["tokens"]).astype(str).tolist()
        else:
            tokens = [r["token"] for r in roots] if len(ids) == len(roots) else [roots[i]["token"] for i in dev]
        by_token = {t: j for j, t in enumerate(tokens)}
        if (len(tokens) != len(ids) or len(by_token) != len(tokens)
                or any(roots[i]["token"] not in by_token for i in dev)):
            raise ValueError("Incomplete or duplicate development shortlist coverage")
        if not shortlist_k:
            first = ids[by_token[roots[dev[0]]["token"]]]
            shortlist_k = int(np.count_nonzero((first >= 0) & (first < 256)))
            if not shortlist_k:
                raise ValueError("No base anchors in development shortlist")

    def raw(i):
        return {key: data[key][i] for key in WOTE}

    def gt(i):
        return dict(zip(data["gt_keys"].tolist(), data["gt"][i].tolist()))

    def labels(i, bank):
        if regime == "A1":
            return replay[i].astype(float)
        extra = bank.poses[256:]
        if (additions is None or len(extra) != additions["counts"][i]
                or sha256(extra.tobytes()).hexdigest() != additions["poses_sha256"][i]):
            raise ValueError("Missing or mismatched official A2 replay labels")
        return np.r_[replay[i], additions["scores"][i, :len(extra)]]

    # Rebuild from the five frozen tensors, including for old feature archives.
    # Only development rows are ever indexed in the shortlist label archive.
    training, targets = {}, {}
    for i in dev:
        bank = _bank(raw(i), regime, shortlist_k)
        if multi:
            j = by_token[roots[i]["token"]]
            outcome = targets[i] = _shortlist_targets(shortlist_labels, j, bank, regime)
            scores = .5 * (outcome["replay_scores"] + outcome["idm_scores"])
        else:
            scores = labels(i, bank)
        training[i] = bank, scores
    train = [training[i] for i in indices["discovery"]]
    parents = [roots[i]["parent_trip"] for i in indices["discovery"]]
    weights = [roots[i]["weight"] for i in indices["discovery"]]
    coefficients = {key: _ridge(train, parents, weights, key == "StrongFlat")
                    for key in ("CalibratedReward", "StrongFlat")}

    def example(i):
        bank, scores = training[i]
        picks = _choices(bank, coefficients)

        def picked(vector):
            return {k: float(vector[j]) for k, j in picks.items()}

        evidence = {}
        if multi:
            for field, key in (("replay", "replay_scores"), ("idm", "idm_scores"),
                               ("b0_collision", "b0_collision"), ("b1_collision", "b1_collision")):
                evidence[field] = picked(targets[i][key])
        return Example(roots[i]["token"], bank, gt(i), picks, picked(scores), roots[i]["weight"],
                       roots[i]["parent_trip"], **evidence)

    examples = {i: example(i) for i in dev}
    parts = [[examples[i] for i in indices[k]] for k in ("discovery", "validation", "bridge")]
    # The fixed comparator gets the best discovery mean, without a bridge veto.
    fixed = max(_POLICY_EXPERTS[1:], key=lambda k: sum(r.weight*r.values[k] for r in parts[0]))
    policies, audit = {"ShortlistFixed": fixed}, {"ShortlistFixed": {"expert": fixed}}
    for key in ("M_01", "B", "D"):
        policies[key], audit[key] = _fit_policy("GT" if key == "B" else "WoTE", *parts,
                                                horizontal_only=key == "M_01",
                                                prefix_only=split == "train_lockbox")
    audit["D"]["online_prefix_checks"] = sum(
        _verify_deployment(raw(i), regime, policies["D"], coefficients, shortlist_k)
        for i in indices["validation"])
    audit["D"]["vertical_transfer_status"] = "IDENTIFIED" if policies["D"].scopes else "UNIDENTIFIED"
    audit["vertical_transfer_status"] = audit["D"]["vertical_transfer_status"]

    held = indices["calibration"]
    matrix, guards, result = _evaluate_frozen(roots, held, raw, gt, labels if replay is not None else None,
                                              regime, seed, policies, coefficients, shortlist_k)
    weights = [roots[i]["weight"] for i in held]
    summary = dict(replay=_score_summary(result["replay_scores"], weights) if replay is not None else None,
                   folds=folds, audit=audit, guard_D=guards, latency_ms=_latency(result["latency_ms"]),
                   expanded_picks=dict(zip(ARMS, (result["indices"] >= 256).sum(axis=0).tolist())),
                   shortlist_k=shortlist_k, multi_regime=multi, eval_split=split,
                   frozen_transfer_matrix=matrix, vertical_transfer_status=matrix["vertical_transfer_status"],
                   noise_sigma_m_sigma_mps_dropout=NOISE)
    return summary, result
