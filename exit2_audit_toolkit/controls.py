"""Five finite claims with directly executable policies and scoped decisions.

Every block is the full balanced four-case law. A paid selector reveals which
one of two exclusive sensors can reveal a hidden bit. The unused sensor cannot
be bought later. An erasure leaves a fair bit, so even arbitrary decoding or
randomization cannot outperform guessing zero on that branch. No decision
function takes a client ID or the hidden answer as input.
"""
from itertools import product

from .gate1_identifiability import decomposition
from .gate2_verifier_floor import weighted_support_bound
from .gate3_economic_frontier import dp_joint_frontier, price_test, verify_frontier
from .schema import CertificateVerdict as V, ClaimSpec, EvidenceLayer as L, certificate, require

RULES = {"fixed_0": (0, 0), "fixed_1": (1, 1), "match": (0, 1), "opposite": (1, 0)}
FIXED = ("fixed_0", "fixed_1")
CAP = 10
REWARD = 20
BLOCKS = 6


def _execute(rule, selector, hidden):
    # Environment delivers the paid selector, then the answer to precisely
    # one request. The terminal refitter can replay both events in order.
    request = rule[selector]
    reply = hidden if request == selector else None
    prediction = 0 if reply is None else reply
    log = [("selector", selector), ("sensor", request, reply)]
    state = {}
    for event in log:
        state[event[0]] = event[1:]
    refit = state["sensor"][1]
    refit = refit if refit is not None else 0
    require(prediction == refit, "same paid pool prediction")
    # The two checks independently rule out a too-low or a too-high answer.
    excluded = [mode for mode, holds in (("low", prediction >= hidden),
                                         ("high", prediction <= hidden)) if holds]
    require((len(excluded) == 2) == (prediction == hidden), "incorrect equality proof")
    return dict(transcript=log, prediction=prediction, chronological_refit=refit,
                excluded_error_modes=excluded, verified=len(excluded) == 2,
                target_for_verification=hidden)


def _proof(unit, unresolved):
    # Two typed error modes. An accepted equality check must rule out both
    # modes by separate citations. The same two inspections bill on rejection.
    return weighted_support_bound(
        ("low", "high"), {"check_low": ["low"], "check_high": ["high"]},
        {"check_low": unit, "check_high": unit}, 1, dict(low=unit, high=unit),
        cited=None if unresolved else ["check_low", "check_high"])


def _economics(proof_work, route_charge, extra_work=0):
    """Charge every attempt, including failed guesses, and execute all rules."""
    cases = list(product(range(2), repeat=2))
    traces = {name: [_execute(rule, s, h) for s, h in cases] for name, rule in RULES.items()}
    records = {}
    for name, runs in traces.items():
        solves = sum(r["verified"] for r in runs)
        work = dict(selector=4, sensor=4, fit=4, verification=4*proof_work,
                    other_verifier_work=4*extra_work if name not in FIXED else 0)
        records[name] = dict(solves=solves, work=work, reward=REWARD*solves-sum(work.values()))
    require([records[n]["solves"] for n in RULES] == [3, 3, 4, 2], "probe law")
    base = records["fixed_0"]
    price = 4*route_charge
    # All adaptive-menu choices pay the routing charge even when they select
    # a constant rule. Fixed comparators precommit and pay no routing charge.
    options = [dict(rule=n, extra_solves=x["solves"]-base["solves"],
                    net_reward=x["reward"]-base["reward"]-price) for n, x in records.items()]
    dp = dp_joint_frontier([options for _ in range(BLOCKS)], BLOCKS, BLOCKS)
    verify_frontier(dp, exhaustive=True)
    threshold = max(x["reward"] for x in records.values()) - base["reward"]
    prices = price_test([threshold]*BLOCKS, price, BLOCKS)
    require(dp["feasible"] == prices["passed"], "joint and price disagreement")
    # Execute the deployable matching policy again on every block. No
    # hindsight choices are needed. Identifiers are kept outside the policy.
    execution = []
    for b in range(BLOCKS):
        for s, h in cases:
            row = _execute(RULES["match"], s, h)
            bill = 1 + 1 + 1 + proof_work + extra_work + route_charge
            execution.append(dict(block=b, **row, bill=bill, paid_reward=REWARD*row["verified"]-bill))
    solved = sum(r["verified"] for r in execution)
    gain = sum(r["paid_reward"] for r in execution)-BLOCKS*base["reward"]
    positives = sum(sum(r["paid_reward"] for r in execution if r["block"] == b)
                    > base["reward"] for b in range(BLOCKS))
    totals = dict(solved=solved, fixed_solves=BLOCKS*base["solves"],
                  extra_solves=solved-BLOCKS*base["solves"], total_paid_gain=gain,
                  positive_blocks=positives, all_work=sum(r["bill"] for r in execution),
                  fixed_work=BLOCKS*sum(base["work"].values()))
    if dp["feasible"]:
        require(all(dp["witness"][k] == totals[k] for k in
                    ("extra_solves", "total_paid_gain", "positive_blocks")) and
                all(options[i]["rule"] == "match" for i in dp["witness"]["plan_indices"]),
                "unattained passing policy")
    return dict(rules=RULES, observations_by_rule=traces, block_records=records,
                prefix_per_block=price, frontier=dp, price_test=prices, execution=execution,
                policy="match", totals=totals)


def _information(economics):
    """Compare updates on each actual pool, then compare acquisition rights."""
    traces = economics["observations_by_rule"]
    scores = {name: BLOCKS*sum(row["verified"] for row in rows) for name, rows in traces.items()}
    refits = {name: BLOCKS*sum(row["chronological_refit"] == row["target_for_verification"]
                               for row in rows) for name, rows in traces.items()}
    fixed = max(scores[n] for n in FIXED)
    refit_fixed = max(refits[n] for n in FIXED)
    adaptive = scores["match"]
    same = refits["match"]
    require(scores == refits and adaptive == max(scores.values()) > refit_fixed,
            "acquisition and update attribution")
    return dict(adaptive_solves=adaptive, best_precommitted_batch_and_refit_solves=refit_fixed,
                same_adaptive_pool_refit_solves=same, acquisition_gain=adaptive-refit_fixed,
                final_update_gain=adaptive-same, fit_units_each_per_case=1,
                refit_total_work=economics["totals"]["all_work"],
                contrasts=decomposition(refit_fixed, fixed, same, adaptive))


def _control(name):
    refit_claim = name == "fail_gate1_only"
    unresolved = name == "inconclusive_control"
    proof = _proof(6 if name == "fail_gate2_only" else 1, unresolved)
    proof["cap_slack_at_floor"] = CAP-proof["floor"]
    price = 5 if name == "fail_gate3_only" else 1
    economics = _economics(proof["floor"], price)
    assumption_sets = (
        "Six blocks each enumerate four equiprobable cases. Reset state for every case. "
        "No observation of order, previous trials or target before commitment.",
        "One selector and one exclusive probe per case. An unmatched probe returns an erasure. "
        "Conditional on an erasure the hidden bit is fair, so either guess is optimal.",
        "Batch commits to a sensor before seeing the selector. Both sides may replay their own logs.",
        "Selector, probe and fit each cost one per case, including erasures. Prices include routing.",
        "Verification checks both typed error modes against the hidden answer, even on a miss.",
        "The proof cap is per attempt. Gate III prices the full path conditional on admissibility.",
    )
    claim = ClaimSpec(name, FIXED, tuple(RULES),
                      ("Ordered public replies, no pre-decision target or case identity",
                       "Same adaptive pool for update attribution" if refit_claim else
                       "Chronological refit of each fixed batch transcript for acquisition attribution"),
                      "synthetic work", "Finite acquisition and verification control",
                      dict(proof_cap=CAP, reward_per_solve=REWARD, min_extra_solves=BLOCKS,
                           min_positive_blocks=BLOCKS, strict_paid_gain_above=0,
                           prefix_per_block=4*price),
                      ("Distinct information value", "In-cap proof", "One joint policy"),
                      assumption_sets)
    info = _information(economics)
    contrast = "final_update_gain" if refit_claim else "acquisition_gain"
    verdicts = {
        "I": V.PASSING_WITNESS if info[contrast] > 0 else V.AFFORDABLE_DIRECT_SUBSTITUTE,
        "II": V.IMPOSSIBLE if proof["floor"] > CAP else V.PASSING_WITNESS,
        "III": V.PASSING_WITNESS if economics["frontier"]["feasible"] else V.AFFORDABLE_DIRECT_SUBSTITUTE,
    }
    reasons = []
    if refit_claim:
        reasons.append("Same-Pool Refit matches every adaptive-pool prediction. No update advantage.")
    if proof["floor"] > CAP:
        reasons.append("Billed support alone exceeds the proof cap. Economic returns are conditional.")
    if not economics["frontier"]["feasible"]:
        reasons.append("The price equals the strict ceiling. The best paid policy ties fixed utility.")
    uncertainty = None
    if unresolved:
        # The floor is known. Extra verification work on routed cases lies
        # anywhere in [0,6]. Both endpoint realizations still fit the cap.
        high = _economics(proof["floor"], price, 6)
        lo_gain = high["totals"]["total_paid_gain"]
        hi_gain = economics["totals"]["total_paid_gain"]
        require(proof["floor"]+6 <= CAP and lo_gain < 0 < hi_gain
                and not high["frontier"]["feasible"], "inconclusive endpoints")
        uncertainty = dict(routed_work_beyond_floor=[0, 6], paid_gain_range=[lo_gain, hi_gain],
                           adverse_endpoint=high["totals"], favorable_endpoint=economics["totals"],
                           routed_match_reward_per_case=[REWARD-3-proof["floor"]-price-6,
                                                         REWARD-3-proof["floor"]-price])
        verdicts["II"] = verdicts["III"] = V.INSUFFICIENT_EVIDENCE
        reasons.append("Only a verifier floor is known. The admissible paid gain interval crosses zero.")
    failed = [g for g, v in verdicts.items() if v != V.PASSING_WITNESS]
    overall = verdicts[failed[0]] if failed else V.PASSING_WITNESS
    witness = dict(gates=verdicts, information=info, proof=proof,
                   economics=economics, interval=uncertainty)
    cert = certificate(name, "I+II+III", overall, L.LOGICAL_REPLAY, assumption_sets, witness,
                       reasons, {"extra_work_zero": V.PASSING_WITNESS,
                                 "extra_work_six": V.AFFORDABLE_DIRECT_SUBSTITUTE} if unresolved else None)
    return dict(claim=claim, **witness, verdict=overall, certificate=cert)


def run_controls():
    names = ("fail_gate1_only", "fail_gate2_only", "fail_gate3_only",
             "positive_passing_witness", "inconclusive_control")
    return {name: _control(name) for name in names}

