"""Discovery-only E8 fitting and frozen, label-free decisions on WoTE banks."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter_ns

import numpy as np

from ._compat import load_cognition
from .features import HEADS, NOISE, WOTE, build_candidate_bank, perturb_gt_features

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
    shuffled = np.random.default_rng(seed).permutation(parents).tolist()
    k = max(1, len(shuffled) // 5)
    folds = dict(discovery=shuffled[2*k:], validation=shuffled[:k], bridge=shuffled[k:2*k])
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


def _design(bank, nonlinear):
    c = bank.candidate
    heads = np.column_stack([c[k] for k in ("im_reward", *HEADS)])
    reward = np.column_stack((np.log(np.maximum(heads, 1e-9)), heads[:, 1:]))
    if not nonlinear:
        return reward
    # Strong Flat uses a quadratic basis over the shared bottleneck Q and
    # candidate attributes, without the discovered predicates or local scopes.
    x = np.column_stack((heads, c["speed_end"]/20., c["peak_decel"]/8.,
                         c["max_lat_offset"]/5., c["expanded"], np.minimum(c["curvature"], 1.)))
    speed, safe = bank.q()
    i, j = np.triu_indices(x.shape[1])
    return np.column_stack((reward, x[:, 6:], x[:, i]*x[:, j], speed/20.*x, safe*x,
                            bank.poses[:, -1, 1]/5., bank.poses[:, -1, 2]))


def _ridge(train, nonlinear):
    # Center within each root to fit ranking differences. Give each root equal
    # total weight even when it has a different number of feasible additions.
    gram = target = 0.
    for bank, labels in train:
        x = _design(bank, nonlinear)
        x -= x.mean(axis=0)
        gram += (x.T @ x) / len(labels)
        target += np.einsum("ij,i->j", x, labels-labels.mean()) / len(labels)
    return np.linalg.solve(gram + .01*np.eye(len(target)), target)


def _rank(bank, expert, coefficients):
    c = bank.candidate
    if expert in coefficients:
        return np.einsum("ij,j->i", _design(bank, expert == "StrongFlat"), coefficients[expert])
    if expert == "SharedShield":
        return c["final_reward"]
    if expert in ("brake", "strong_brake"):
        # Last half-second average speed under 1 or 2 m/s² deceleration.
        drop = 3.75 if expert == "brake" else 7.5
        return c["safety"] - .1*np.abs(c["speed_end"] - max(0., bank.scene["speed"]-drop))
    if expert == "progress":
        return c["safety"] + c["ep"] + .01*bank.poses[:, -1, 0]
    if expert == "clearance":
        return c["safety"] + .05*c["comfort"] - .01*c["max_lat_offset"]
    raise ValueError(f"Unknown selector {expert}")


def _admissible(bank, index):
    """Check the 1.5 s primitive without inferring peer gaps from safety scores.

    Keep both corridors unknown. Motion within a 25 cm tracking band about
    the frozen path counts as lane following. Larger changes are lateral
    maneuvers and require rear visibility, which the cached heads cannot give.
    """
    c = bank.candidate
    if c["nc"][index] < .75 or c["dac"][index] < .75 or c["ttc"][index] < .5:
        return False
    speed = bank.scene["speed"]
    x, y = bank.poses[index, 2, :2]
    acceleration = 2.*(float(x)-1.5*speed)/1.5**2
    primitive = Action(str(index), acceleration, float(y), duration=1.5)
    if not SHIELD.limits.feasible(speed, primitive):
        return False
    deviation = float(np.max(np.abs(bank.poses[index, :3, 1]-bank.poses[bank.base, :3, 1])))
    change = Action(str(index), acceleration, deviation if deviation > .25 else 0., 1.5)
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
    for expert in ("SharedShield", "CalibratedReward", "StrongFlat", "brake", "strong_brake",
                   "progress", "clearance"):
        pick = _repair(bank, _rank(bank, expert, coefficients), checked)
        picks[expert] = bank.base if pick is None else pick
    return picks


# Predicate DSL scalar slots have a sensor-specific interpretation. These
# charts are never passed to the physical shield. Publish the bindings so
# a WoTE probability cannot be mistaken for a measured distance in metres.
_SLOTS = ("front_gap", "rear_gap", "lateral_clearance", "occluder_gap", "conflict_zone_gap",
          "merge_gap", "merge_lateral", "merge_speed", "front_speed", "rear_speed")
_CHANNELS = {
    "GT": ("front_gap", "rear_gap", "lateral_clearance", "static_occluder_gap",
           "longitudinal_ttc", "crossing_ttc", "vru_front_gap", "lead_decel",
           "lateral_closing", "drivable_clearance"),
    "WoTE": ("top_nc", "top_dac", "top_ttc", "top_ep", "top_comfort", "safe_fraction",
             "score_gap", "entropy", "disagreement", "brake_spread"),
}


def _chart(sensor, features):
    # Scene accepts nonnegative scalars. Translate signed channels by a
    # fixed origin, with a saturation floor outside the physical range.
    return Scene(float(features["speed"]), **{
        slot: max(0., float(features[k]) + (10. if k in ("drivable_clearance", "brake_spread") else 0.))
        for slot, k in zip(_SLOTS, _CHANNELS[sensor])})


@dataclass
class Example:
    token: str
    bank: Bank
    gt: dict
    picks: dict
    values: dict
    weight: float

    def scene(self, sensor):
        return _chart(sensor, self.gt if sensor == "GT" else self.bank.scene)

    def world(self, sensor):
        # Actions are fixed selection algorithms, independent of anchor order.
        interface = DecisionInterface((self.bank.command, int(self.bank.scene["speed"]//8.)),
                                      tuple(Action(k, 0.) for k in self.picks), (), ())
        return DecisionWorld(interface, self.scene(sensor), {k: -v for k, v in self.values.items()},
                             weight=self.weight)


def _discover(sensor, train, validation):
    worlds = [r.world(sensor) for r in train]
    graph = ConflictGraphDiscoverer(worlds, [r.world(sensor) for r in validation], epsilon=.005)
    probes = []
    for slot, channel in zip(_SLOTS, _CHANNELS[sensor]):
        levels = np.unique([getattr(w.scene, slot) for w in worlds])
        if len(levels) < 2:
            continue
        threshold = float(levels[len(levels)//2])
        p = DrivingPredicate(channel, f"public.{slot} < {threshold!r}", sensor=sensor + "@1")
        probes.append(Probe(p, 1., .1))
    selected = graph.discover(probes, budget=3.31)
    return selected, dict(E_I=len(graph.edges), coverage=graph.coverage(selected),
                          slots=dict(zip(_SLOTS, _CHANNELS[sensor])),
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
    return max(rows[0].values, key=lambda k: sum(r.weight*r.values[k] for r in rows))


def _certify(graph, tracker, key, expert, predicate, rows, held):
    verifier = DrivingBridgeVerifier(tolerance=.15)
    effects, observations, timings = [], [], []
    for r in held:
        gain = r.values[expert] - r.values["A"]
        effects.append(PairedEffect("R", gain, (), (), root_id=r.token))
        observations.append(_observation(verifier, r))
        windows = [(0., 1.5)] if _admissible(r.bank, r.picks[expert]) else []
        timings.append(verifier.verify_exec(windows, 0., 1.5))
    # At least half of the finite bridge mass is uniform. The remainder
    # may concentrate on its weakest root, as in the Layer 1 verifier.
    lower = .5*(np.mean([e.gain for e in effects]) + min(e.gain for e in effects))
    verdict = verifier.verify_all(
        min(observations, key=lambda v: v.passed), effects, min(timings, key=lambda v: v.passed),
        mandatory=("R",), mandatory_roots=frozenset(r.token for r in held), lcb_pop=float(lower),
        dual_anchor_pass=all(r.values[expert] >= r.values["SharedShield"] for r in held))
    tracker.record_proposal(key, float(len(held)), None if verdict.passed else
                            verdict.intervention.release_decision.value)
    chain = DrivingAssumption(predicate.sensor, "decode_" + key, predicate.name + "@1",
                              "scope_" + key, key)
    gains = np.array([r.values[expert] - r.values["A"] for r in rows])
    evidence = sha256(repr([r.token for r in held]).encode()).hexdigest()
    cert = DecisionMarginCertificate(
        key, expert, max(0., float(gains.mean())), chain.premises,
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

    def assess(self, bank, bits):
        cell = self.scopes.get((bank.command, *bits))
        if cell is None:
            return "OUT", "A"
        guard, key = cell
        state = guard.assess(dict(zip(guard.dimensions, bank.q())))
        if state != "ACTIVE":
            return state, "A"
        if not self.graph.is_eligible(key):
            return "ABSTAIN", "A"
        return state, self.graph.recertification.certificates[key].action_id

    def choose(self, bank, features):
        bits = _bits(self.predicates, _chart(self.sensor, features))
        return self.assess(bank, bits)[1], bits


def _fit_policy(sensor, train, validation, bridge, horizontal_only=False):
    if horizontal_only:
        predicates, audit = (), {}
    else:
        predicates, audit = _discover(sensor, train, validation)
    _verify_prefix(validation, sensor, predicates)
    graph = DrivingTheoryGraph(Hegel2DHybridEngine(vertical_enabled=not horizontal_only))
    tracker = DrivingAmortizationTracker(graph.hybrid.credit)
    by_cell, vertical = defaultdict(list), defaultdict(list)
    for r in train:
        bits = _bits(predicates, r.scene(sensor))
        by_cell[(r.bank.command, *bits)].append(r)
        vertical[bits].append(r)
    scopes = {}
    # Bind the entire predicate cell, including negative literals, to its certificate.
    for i, (signature, rows) in enumerate(sorted(by_cell.items())):
        expert = _winner(rows)
        if expert == "A":
            continue
        guard = KnowledgeGuard(("speed", "safe_fraction"),
                               tuple(LocalSupport(r.bank.q(), (4., .25)) for r in rows))
        expr = " and ".join(f"({p.expression})" if bit else f"not ({p.expression})"
                            for p, bit in zip(predicates, signature[1:])) or "True"
        predicate = DrivingPredicate(f"cell_{i}", expr, sensor=sensor+"@1")
        held = [r for r in bridge if r.bank.command == signature[0] and predicate.evaluate(r.scene(sensor))
                and guard.assess(dict(zip(guard.dimensions, r.bank.q()))) == "ACTIVE"]
        if held:
            key = f"select_{i}@1"
            if _certify(graph, tracker, key, expert, predicate, rows, held):
                scopes[signature] = guard, key
    audit.update(prefix_checks=len(validation), proposals=len(tracker.proposals),
                 released=len(scopes), bridge_queries=tracker.proposal_cost,
                 rejected=dict(tracker.rejections),
                 decisions={str(cell): graph.recertification.certificates[key].action_id
                            for cell, (_, key) in scopes.items()})
    return Policy(sensor, predicates, graph, scopes,
                  {bits: _winner(rows) for bits, rows in vertical.items()} if predicates else {}), audit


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
        if state == "ACTIVE":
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
            if regime == "A1":
                bank = Bank(data["all_trajectory"][i],
                            dict(zip(data["scene_keys"].tolist(), data["scene"][i].tolist())),
                            dict(zip(data["candidate_keys"].tolist(), data["candidate"][i])))
            else:
                bank = _bank(raw(i), regime)
            training[i] = bank, labels(i, bank)
    train = [training[i] for i in indices["discovery"]]
    coefficients = {key: _ridge(train, key == "StrongFlat") for key in ("CalibratedReward", "StrongFlat")}

    def example(i):
        bank, scores = training[i]
        picks = _choices(bank, coefficients)
        values = {k: float(scores[j]) for k, j in picks.items()}
        return Example(roots[i]["token"], bank, gt(i), picks, values, roots[i]["weight"])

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
