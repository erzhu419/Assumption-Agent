"""Discovery-only E8 fitting and frozen, label-free decisions on WoTE banks."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter_ns

import numpy as np

from ._compat import load_cognition
from .features import DT, HEADS, NOISE, WOTE, build_candidate_bank, perturb_gt_features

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


ARMS = ("A", "SharedShield", "CalibratedReward", "StrongFlat", "M_01", "M_10",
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


def _summarize(scores, weights):
    means = dict(zip(ARMS, np.average(scores, axis=0, weights=weights).tolist()))
    oracle, deploy = means["B"] - means["A"], means["D"] - means["A"]
    # The M13 attribution API takes horizontal first. Driving names index
    # vertical first, with the unedited incumbent as M_00.
    attribution = DrivingAmortizationTracker.attribution(
        *(Payoff(means[k], 0.) for k in ("A", "M_01", "M_10", "D")))
    return dict(J=means, G_oracle=oracle, G_deploy=deploy,
                eta_transfer=deploy / oracle if oracle > 0. else None,
                kill3a=kill3a(oracle, deploy), attribution=vars(attribution["U"]))


def _folds(roots, seed):
    parents = sorted({r["parent_trip"] for r in roots if r["split"] == "train_discovery"})
    if len(parents) < 3:
        raise ValueError("Discovery, validation and bridge require three distinct parent trips")
    rng = np.random.default_rng(seed)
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

    @property
    def base(self):
        return int(self.candidate["final_reward"][:256].argmax())

    @property
    def command(self):
        return int(np.argmax([self.scene[f"command_{i}"] for i in range(4)]))

    def q(self):
        return self.scene["speed"], self.scene["safe_fraction"]


def _bank(raw, regime):
    poses, _, features = build_candidate_bank(**raw, regime=regime)
    return Bank(poses, **features)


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
    raise ValueError(f"Unknown selector {expert}")


def _admissible(bank, index, rear_observed=True):
    """Check three half-second arc segments. NAVSIM v2 has surround coverage."""
    c = bank.candidate
    if not (c["nc"][index] >= .9 and c["dac"][index] >= .5 and c["ttc"][index] >= .5):
        return False
    speed = bank.scene["speed"]
    deltas = np.diff(bank.poses[index, :3], axis=0, prepend=np.zeros((1, 3)))
    step_dist = np.hypot(deltas[:, 0], deltas[:, 1])
    step_vel = step_dist / DT
    step_acc = np.diff(step_vel, prepend=speed) / DT
    d_yaw = np.abs(np.arctan2(np.sin(deltas[:, 2]), np.cos(deltas[:, 2])))
    lat_acc = d_yaw / DT * step_vel
    lim = SHIELD.limits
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
    for i in np.argsort(-scores, kind="stable"):
        if i not in checked:
            checked[i] = _admissible(bank, i)
        if checked[i]:
            return int(i)
    return None


def _choices(bank, coefficients):
    picks = {"A": bank.base}
    checked = {}
    for expert in ("SharedShield", "CalibratedReward", "StrongFlat", "EP_boost", "EP_strong",
                   "DAC_local", "DAC_guard", "NC_guard", "Brake_safe", "PureSim"):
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
                   "DAC_guard", "NC_guard", "Brake_safe", "PureSim")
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

    def scene(self, sensor):
        return _chart(sensor, self.gt if sensor == "GT" else self.bank.scene)

    def world(self, sensor):
        # Actions are fixed selection algorithms, independent of anchor order.
        interface = DecisionInterface((self.bank.command, int(self.bank.scene["speed"]//8.)),
                                      tuple(Action(k, 0.) for k in self.picks), (), ())
        # A selector returning the incumbent makes no edit. Count that action
        # once as A so aliases cannot conceal a conflict between keeping and
        # changing the trajectory. Training still scores every selector.
        losses = {k: -v for k, v in self.values.items()
                  if k == "A" or self.picks[k] != self.picks["A"]}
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
    signatures = list(zip(*(columns[p] for p in predicates))) if predicates else [()] * len(pool)
    gain_sum = 0.
    for val_ids in folds:
        if not val_ids:
            continue
        val_set = set(val_ids)
        train_ids = [idx for idx in range(len(pool)) if idx not in val_set]
        if not train_ids:
            continue
        fallback = _winner([pool[idx] for idx in train_ids])
        if not predicates:
            gain_sum += sum(pool[idx].weight * (pool[idx].values[fallback] - pool[idx].values["A"])
                            for idx in val_ids)
            continue
        cells = defaultdict(list)
        for idx in train_ids:
            cells[signatures[idx]].append(pool[idx])
        winners = {bits: _winner(rows) for bits, rows in cells.items() if len(rows) >= _MIN_CELL}
        for idx in val_ids:
            expert = winners.get(signatures[idx], fallback)
            gain_sum += pool[idx].weight * (pool[idx].values[expert] - pool[idx].values["A"])
    return gain_sum / total


def _validated_predicates(graph, probes, pool, scenes, max_preds=2):
    """Select predicates strictly inside the discovery pool via 5-fold parent-trip OOF CV."""
    if len(pool) < _MIN_DISCOVERY or not graph.edges:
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


def _discover(sensor, train, validation):
    tiny = len(train) < _MIN_DISCOVERY
    pool = train if tiny else (train + validation)
    worlds = [r.world(sensor) for r in pool]
    val_worlds = [r.world(sensor) for r in validation]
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
    candidates = [k for k in _POLICY_EXPERTS if k in rows[0].values]
    return max(candidates, key=lambda k: sum(r.weight*r.values[k] for r in rows))


def _gain(rows, expert, baseline):
    return (sum(r.weight * (r.values[expert] - r.values[baseline]) for r in rows)
            / sum(r.weight for r in rows))


def _bridge_effects(held, expert, baseline):
    """Use the paired population as the intervention unit for clustered evidence."""
    groups = defaultdict(list)
    for r in held:
        groups[r.parent_trip].append((r, r.values[expert] - r.values[baseline]))
    n = len(groups)
    if n < 4:
        effects = [PairedEffect("R", g, (), (), root_id=r.token)
                   for group in groups.values() for r, g in group]
        gains = [e.gain for e in effects]
        lower = .5 * (float(np.mean(gains)) + min(gains))
        dual = all(r.values[expert] >= r.values["SharedShield"] and
                   r.values[expert] >= r.values["A"] for r in held)
        return effects, lower, dual

    # Clustered standard error of the HT ratio estimate. Roots from the same
    # trip share a single residual, including their unequal inclusion weights.
    c_wg = np.array([sum(r.weight*g for r, g in group) for group in groups.values()])
    c_w = np.array([sum(r.weight for r, _ in group) for group in groups.values()], dtype=float)
    w_tot = c_w.sum()
    mean = c_wg.sum() / w_tot
    se = np.sqrt(n/(n-1) * np.sum((c_wg - mean*c_w)**2) / w_tot**2)
    lower = float(mean - .5*se)
    dual = (_gain(held, expert, "A") >= 0. and _gain(held, expert, "SharedShield") >= 0.
            and lower > 0.)
    # The verifier vetoes any negative mandatory effect. Here the claim is a
    # population gain, while observation and execution still cover every root.
    return [PairedEffect("R", float(mean), (), (), root_id="population")], lower, dual


def _certify(graph, tracker, key, expert, baseline_expert, predicate, rows, held):
    verifier = DrivingBridgeVerifier(tolerance=.15)
    effects, lower, dual = _bridge_effects(held, expert, baseline_expert)
    observations, timings = [], []
    for r in held:
        observations.append(_observation(verifier, r))
        windows = [(0., 1.5)] if _admissible(r.bank, r.picks[expert]) else []
        timings.append(verifier.verify_exec(windows, 0., 1.5))
    verdict = verifier.verify_all(
        min(observations, key=lambda v: v.passed), effects, min(timings, key=lambda v: v.passed),
        mandatory=("R",), mandatory_roots=frozenset(e.root_id for e in effects),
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

    return graph.revise_assumption(stage, lambda staged: staged.authorize(key, verdict))


@dataclass
class Policy:
    sensor: str
    predicates: tuple
    graph: DrivingTheoryGraph
    scopes: dict
    vertical: dict
    parent_cell: tuple[KnowledgeGuard, str] | None = None

    def assess(self, bank, bits):
        for cell in (self.scopes.get(bits), self.parent_cell):
            if cell is None:
                continue
            guard, key = cell
            state = guard.assess(dict(zip(guard.dimensions, bank.q())))
            if state == "GRAY":
                return "GRAY", "A"
            if state == "ACTIVE" and self.graph.is_eligible(key):
                return "ACTIVE", self.graph.recertification.certificates[key].action_id
        return "OUT", "A"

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


def _fit_policy(sensor, train, validation, bridge, horizontal_only=False):
    if horizontal_only:
        predicates, audit = (), {}
    else:
        predicates, audit = _discover(sensor, train, validation)
    _verify_prefix(validation, sensor, predicates)
    graph = DrivingTheoryGraph(Hegel2DHybridEngine(vertical_enabled=not horizontal_only))
    tracker = DrivingAmortizationTracker(graph.hybrid.credit)
    tiny = len(train) < _MIN_DISCOVERY
    pool = train if tiny else (train + validation)
    # Freeze the global and local winners before testing any bridge outcomes.
    best_global = _winner(pool)
    by_cell = {} if horizontal_only else _cells(pool, predicates, sensor)
    vertical = {bits: _winner(rows) for bits, rows in by_cell.items()}
    parent_cell, parent_expert = None, "A"
    parent_key = "root@1"
    parent_oof_ok = True if tiny else (_oof_gain(pool, _oof_folds(pool, n_folds=5), {}, ()) > 0.)
    if best_global != "A" and parent_oof_ok:
        predicate = DrivingPredicate("global_scope", "True", sensor=sensor+"@1")
        if _certify(graph, tracker, parent_key, best_global, "A", predicate, pool, bridge):
            parent_cell, parent_expert = (_guard(pool), parent_key), best_global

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
            if len(held) < (1 if tiny else 6):
                continue
            expr = " and ".join(f"({p.expression})" if bit else f"not ({p.expression})"
                                for p, bit in zip(predicates, bits))
            predicate = DrivingPredicate(f"cell_{i}", expr, sensor=sensor+"@1")
            key = f"select_{i}@1"
            if _certify(graph, tracker, key, expert, parent_expert, predicate, rows, held):
                scopes[bits] = guard, key
    decisions = {str(bits): graph.recertification.certificates[key].action_id
                 for bits, (_, key) in scopes.items()}
    if parent_cell:
        decisions[parent_key] = parent_expert
    # Keep the cell rejection ledger separate from the new global proposal.
    cell_rejections = Counter(p.rejection for p in tracker.proposals
                              if p.shot_id != parent_key and p.rejection)
    parent_rejection = next((p.rejection for p in tracker.proposals if p.shot_id == parent_key), None)
    audit.update(prefix_checks=len(validation), proposals=len(tracker.proposals),
                 released=len(decisions), bridge_queries=tracker.proposal_cost,
                 rejected=dict(cell_rejections), parent_rejection=parent_rejection,
                 total_rejected=dict(tracker.rejections), decisions=decisions)
    return Policy(sensor, predicates, graph, scopes, vertical, parent_cell), audit


def _deploy(raw, regime, policy, coefficients):
    """Timed D path. No root metadata, GT features, replay labels or scores enter."""
    start = perf_counter_ns()
    bank = _bank(raw, regime)
    t1 = perf_counter_ns()
    bits = _bits(policy.predicates, _chart("WoTE", bank.scene))
    t2 = perf_counter_ns()
    state, expert = policy.assess(bank, bits)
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
    times = np.diff([start, t1, t2, t3, t4, t5, stop]).tolist() + [stop - start]
    return bank, pick, bits, state, np.asarray(times)/1e6


def _latency(samples):
    return {name: dict(zip(("P50", "P95", "P99", "Max"), np.percentile(x, [50, 95, 99, 100]).tolist()),
                       pct_over_5ms=float(100.*np.mean(x > 5.)))
            for name, x in zip(TIMES, np.asarray(samples).T)}


def _verify_deployment(raw, regime, policy, coefficients):
    """Run the frozen D path on raw WoTE records under a changed evaluation suffix."""
    def trace(frames, t):
        bank, pick, bits, state, _ = _deploy(frames[t]["wote"], regime, policy, coefficients)
        return bank.scene, bits, state, pick, bank.poses[pick].tobytes()

    frame = dict(wote=raw, speed=float(np.hypot(*raw["ego_status"][4:6])))
    return PrefixInvarianceVerifier.verify(
        trace, [dict(frame, terminal=True), {"speed": 10.}],
        [dict(frame, terminal=False), {"speed": 0.}], 0)


def _decide(raw, gt, token, regime, seed, policies, coefficients):
    bank, pick, bits, state, times = _deploy(raw, regime, policies["D"], coefficients)
    choices = _choices(bank, coefficients)
    out = {k: choices[k] for k in ARMS[:4]}
    out["M_01"] = choices[policies["M_01"].choose(bank, bank.scene)[0]]
    out["M_10"] = choices[policies["D"].vertical.get(bits, "A")]
    out["D"] = pick
    for arm in ("B", "C_low", "C_med", "C_high"):
        features = gt
        if arm != "B":
            digest = sha256(f"{seed}/{token}".encode()).digest()
            rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
            features = perturb_gt_features(gt, arm[2:], rng)
        out[arm] = choices[policies["B"].choose(bank, features)[0]]
    return bank, [out[k] for k in ARMS], state, times


def fit_and_evaluate(roots, data, replay, regime, seed, additions=None):
    """Seal the rankers, vertical discovery and horizontal releases before calibration."""
    folds, indices = _folds(roots, seed)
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

    training = {}
    for fold in ("discovery", "validation", "bridge"):
        for i in indices[fold]:
            # Rebuild from the five frozen WoTE tensors even for pre-upgrade A1 archives.
            bank = _bank(raw(i), regime)
            training[i] = bank, labels(i, bank)
    train = [training[i] for i in indices["discovery"]]
    parents = [roots[i]["parent_trip"] for i in indices["discovery"]]
    weights = [roots[i]["weight"] for i in indices["discovery"]]
    coefficients = {key: _ridge(train, parents, weights, key == "StrongFlat")
                    for key in ("CalibratedReward", "StrongFlat")}

    def example(i):
        bank, scores = training[i]
        picks = _choices(bank, coefficients)
        values = {k: float(scores[j]) for k, j in picks.items()}
        return Example(roots[i]["token"], bank, gt(i), picks, values, roots[i]["weight"],
                       roots[i]["parent_trip"])

    parts = [[example(i) for i in indices[k]] for k in ("discovery", "validation", "bridge")]
    policies, audit = {}, {}
    for key in ("M_01", "B", "D"):
        policies[key], audit[key] = _fit_policy("GT" if key == "B" else "WoTE", *parts,
                                                horizontal_only=key == "M_01")
    audit["D"]["online_prefix_checks"] = sum(
        _verify_deployment(raw(i), regime, policies["D"], coefficients) for i in indices["validation"])

    selected, scores, poses, timings, guards = [], [], [], [], Counter()
    for i in indices["calibration"]:
        bank, picks, state, times = _decide(raw(i), gt(i), roots[i]["token"], regime, seed,
                                           policies, coefficients)
        selected.append(picks)
        poses.append(bank.poses[picks])
        scores.append(labels(i, bank)[picks])
        timings.append(times)
        guards[state] += 1
    weights = [roots[i]["weight"] for i in indices["calibration"]]
    summary = dict(replay={"raw": _summarize(scores, None), "ht": _summarize(scores, weights)},
                   folds=folds, audit=audit, guard_D=dict(guards), latency_ms=_latency(timings),
                   expanded_picks=dict(zip(ARMS, (np.array(selected) >= 256).sum(axis=0).tolist())),
                   noise_sigma_m_sigma_mps_dropout=NOISE)
    return summary, dict(indices=np.asarray(selected), trajectories=np.asarray(poses),
                         replay_scores=np.asarray(scores), latency_ms=np.asarray(timings))
