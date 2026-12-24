"""Gate I. Check which differences can be attributed to acquisition or updating.

The synthetic decisions below verify narrowly stated propositions. In particular,
the probe and majority calculations have different targets and observation laws.
"""
from fractions import Fraction as F
from itertools import product
from math import comb

from .schema import CertificateVerdict as V, EvidenceLayer as L, certificate, rational, require


# Each paid observation records (arrival, request, binary reply or failure, debit).
_H = ((1, 0, 1, 2), (2, 1, None, 1), (3, 0, 1, 2), (4, 0, 0, 1))
_CLIENTS = ((0, 1), (1, 0), (0, 0), (1, 1))


def _update(state, event, coin):
    """One clipped counter per request, with public randomized observation weight."""
    _, x, y, _ = event
    if y is None:
        return state
    updated = list(state)
    updated[x] = max(-2, min(2, state[x] + (2*y - 1)*(1 + coin)))
    return tuple(updated)


def _deploy(state, coins):
    theta = tuple((v > 0) - (v < 0) for v in state)
    predictions = [int(theta[x] > 0) if theta[x] else coin
                   for (x, _), coin in zip(_CLIENTS, coins)]
    verified = [guess == target for guess, (_, target) in zip(predictions, _CLIENTS)]
    return {"theta": theta, "predictions": predictions, "verified": verified}


def _cost_term(fit_full, fit_refit, denominator):
    f, r, c = map(rational, (fit_full, fit_refit, denominator))
    require(min(f, r) >= 0 and c > 0, "invalid fit invoice or normalization")
    return (r - f) / c


def same_pool_refit(transcript=_H, *, initial=(0, 0), tape=(1, 0, 0, 0),
                    cold_tape=(0, 0, 1, 1), refit_transcript=None, refit_initial=None,
                    refit_tape=None, refit_cold_tape=None, residual_budget=5,
                    fit_full=5, fit_refit=4, denominator=100):
    """Check a chronological fold with shared coins and a residual fit allowance.

    The fit invoices are scenario inputs. Acquisition and deployment cost the
    same on both paths. A failed premise invalidates this equivalence check.
    """
    h = tuple(map(tuple, transcript))
    r = h if refit_transcript is None else tuple(map(tuple, refit_transcript))
    state = tuple(initial)
    replay = state if refit_initial is None else tuple(refit_initial)
    coins = tuple(tape)
    replay_coins = coins if refit_tape is None else tuple(refit_tape)
    cold = tuple(cold_tape)
    replay_cold = cold if refit_cold_tape is None else tuple(refit_cold_tape)

    require(len(state) == 2 and all(type(x) is int and abs(x) <= 2 for x in state + replay)
            and state == replay, "invalid or unequal initial state")
    require(all(len(e) == 4 and type(e[0]) is int and type(e[1]) is int and e[1] in (0, 1)
                and (e[2] is None or (type(e[2]) is int and e[2] in (0, 1)))
                and rational(e[3]) >= 0 for e in h + r), "invalid paid observation")
    require(h == r and all(a[0] < b[0] for a, b in zip(h, h[1:])),
            "unequal pool, invoice or chronology")
    require(coins == replay_coins and cold == replay_cold and len(coins) == len(h)
            and len(cold) == len(_CLIENTS)
            and all(type(c) is int and c in (0, 1) for c in coins + cold + replay_coins + replay_cold),
            "missing or unequal public randomness")
    cost_term = _cost_term(fit_full, fit_refit, denominator)
    require(max(rational(fit_full), rational(fit_refit)) <= rational(residual_budget),
            "residual fit budget exceeded")

    # Save online prefixes, then replay after the final arrival. Equality of
    # predecessor states and transition inputs gives equality at the next step.
    prefixes = [state]
    for event, coin in zip(h, coins):
        prefixes.append(_update(prefixes[-1], event, coin))
    for i, (event, coin) in enumerate(zip(r, replay_coins), start=1):
        replay = _update(replay, event, coin)
        require(replay == prefixes[i], "replay state diverged")
    online = _deploy(prefixes[-1], cold)
    refit = _deploy(replay, replay_cold)
    require(online == refit, "projection, prediction or verified outcome diverged")
    delta = sum(online["verified"]) - sum(refit["verified"])
    witness = {
        "transcript_t_x_y_debit": h, "public_tape": coins, "cold_tape": cold,
        "shared_prefix_states": prefixes, "clients_x_target": _CLIENTS,
        "online": online, "refit": refit, "delta_solve": delta,
        "shared_acquisition_work": sum(rational(e[3]) for e in h),
        "residual_budget": residual_budget, "fit_full": fit_full, "fit_refit": fit_refit,
        "denominator": denominator, "cost_term": cost_term, "delta_utility": delta + cost_term,
    }
    return {**witness, "certificate": certificate(
        "strict_solve_gain_over_same_pool_refit", "I", V.AFFORDABLE_DIRECT_SUBSTITUTE,
        L.LOGICAL_REPLAY,
        ("Both folds can store two counters and access the ordered paid log and public tapes.",
         "The identical transition and projection can run before deployment within budget.",
         "Equal acquisition and cold bills cancel in full minus refit utility."),
        witness, ("Chronological Same-Pool Refit reproduces every verified outcome.",),
        {"missing_tape_right_or_insufficient_budget": V.INSUFFICIENT_EVIDENCE})}


def total_variation_bound(full, refit, solved, epsilon, *, fit_full=0, fit_refit=0,
                          denominator=1):
    """Bound a common verification event conditional on one paid history."""
    support = sorted(set(full) | set(refit))
    solved = sorted(set(solved))
    require(set(solved) <= set(support), "unknown verified outcome")
    p, q = ({x: rational(law.get(x, 0)) for x in support} for law in (full, refit))
    for law in (p, q):
        require(sum(law.values()) == 1 and min(law.values()) >= 0, "invalid conditional law")
    epsilon = rational(epsilon)
    tv = sum(abs(p[x] - q[x]) for x in support) / 2
    delta = sum((p[x] - q[x] for x in solved), F(0))
    require(abs(delta) <= tv <= epsilon <= 1, "TV guarantee violated")
    cost = _cost_term(fit_full, fit_refit, denominator)
    witness = {"full": p, "refit": q, "verified_event": solved, "epsilon": epsilon,
               "tv": tv, "delta_solve": delta, "fit_full": fit_full, "fit_refit": fit_refit,
               "denominator": denominator, "cost_term": cost, "delta_utility": delta + cost}
    return {**witness, "certificate": certificate(
        "solve_probability_gap_above_epsilon", "I", V.IMPOSSIBLE, L.THEOREM_CHECKS,
        ("Finite conditional output laws share a verifier event and the same history.",
         "One unit of solve value. Other than fit work the bills agree."),
        witness, ("The mass difference of any event is at most total variation.",))}


def deadline_escape():
    """Compare an incremental fold with an actual delayed batch interface.

    Two independent fair bits arrive at ticks 0 and 1. At tick 1 the action
    must predict their parity before the next arrival at tick 2. Both sides
    retain the first bit. The batch interface releases its update at tick 2,
    so every possible predeadline fallback is a function of the first bit.
    Randomizing among the four functions cannot improve their maximum.
    """
    fallbacks = list(product(range(2), repeat=2))
    paths = []
    for prior, reply in product(range(2), repeat=2):
        online_state = delayed_state = prior
        online_state ^= reply
        committed = [rule[delayed_state] for rule in fallbacks]
        delayed_state ^= reply  # Next arrival releases the batch. The action is immutable.
        require(online_state == delayed_state, "late state differs")
        paths.append({"prior": prior, "reply": reply, "target": (prior + reply) % 2,
                      "online_action": online_state, "delayed_actions": committed,
                      "late_refit_state": delayed_state})
    online = F(sum(row["online_action"] == row["target"] for row in paths), len(paths))
    scores = [F(sum(row["delayed_actions"][i] == row["target"] for row in paths), len(paths))
              for i in range(len(fallbacks))]
    require(online == 1 and max(scores) == F(1, 2), "deadline control failed")
    witness = {"commit_tick": 1, "batch_release_tick": 2, "paths": paths,
               "both_stateful": True, "fallbacks": fallbacks, "fallback_accuracies": scores,
               "online_accuracy": online, "delayed_accuracy": max(scores)}
    return {**witness, "certificate": certificate(
        "irreversible_decision_before_batch_release", "I", V.PASSING_WITNESS,
        L.LOGICAL_REPLAY,
        ("Independent fair arrivals and an irreversible parity decision at tick 1.",
         "Both retain state. Only the delayed batch update is unavailable at commitment.",
         "A refitter that also processes the current reply online could match the decision."),
        witness, conditional={"incremental_replay_before_commit": V.AFFORDABLE_DIRECT_SUBSTITUTE})}


def decomposition(v00, v01, v10, v11):
    """Compare controlled final updates on the two frozen acquisition histories."""
    a, b, c, d = map(rational, (v00, v01, v10, v11))
    first = {"update_at_a1": d - c, "acquisition_at_u0": c - a}
    second = {"acquisition_at_u1": d - b, "update_at_a0": b - a}
    interaction = d - c - b + a
    require(d - a == sum(first.values()) == sum(second.values()), "telescoping failed")
    require(interaction == (d - c) - (b - a) == (d - b) - (c - a), "interaction failed")
    return {"values": {"V00": a, "V01": b, "V10": c, "V11": d},
            "total": d - a, "via_V10": first, "via_V01": second, "interaction": interaction,
            "intervention_scope": "Freeze each lawful paid pool for the controlled final-refit "
            "contrast. Changing an updater that selected queries requires its own closed-loop "
            "trajectory. Include each routing, failed measurement and fit debit once."}


def majority(n, p=F(11, 20)):
    """Probability of identifying the latent regime with fair majority ties."""
    p = rational(p)
    require(type(n) is int and n >= 1 and F(1, 2) <= p <= 1, "invalid majority model")
    return sum(comb(n, k) * p**k * (1-p)**(n-k) * (F(1, 2) if 2*k == n else 1)
               for k in range((n+1)//2, n+1))


def _series(y):
    return sum(comb(2*k, k) * y**k for k in range(10, 15))


def weak_label_theorem():
    """Enclose the unique maximum of D_10,15 in percentage points, exactly."""
    # Both sides have degree at most 31 in p. More than 31 distinct exact
    # evaluations establish the polynomial identity, including both endpoints.
    grid = [F(i, 100) for i in range(50, 101)]
    for p in grid:
        y = p*(1-p)
        acc = [majority(2*k, p) for k in range(10, 16)]
        for k, left, right in zip(range(10, 15), acc, acc[1:]):
            require(right - left == (p - F(1, 2))*comb(2*k, k)*y**k, "pair recurrence")
        require((2*p-1)*(acc[-1]-acc[0]) == (1-4*y)*_series(y)/2, "fresh-label identity")

    # Expand 2D'(y)/y^9 in ascending powers. The strict negative signs of
    # all nonconstant coefficients make this continuous extension decreasing.
    coeff = [10*comb(20, 10)]
    for k in range(11, 15):
        require(comb(2*k, k) < 4*comb(2*k-2, k-1), "central binomial inequality")
        coeff.append(k*(comb(2*k, k) - 4*comb(2*k-2, k-1)))
    coeff.append(-60*comb(28, 14))

    def slope(y):
        return sum(c * y**i for i, c in enumerate(coeff))

    lo, hi = F(0), F(1, 4)
    require(slope(lo) > 0 > slope(hi), "interior maximum missing")
    steps = 80
    for _ in range(steps):
        mid = (lo+hi)/2
        if slope(mid) > 0:
            lo = mid
        else:
            hi = mid
    require(slope(lo) > 0 >= slope(hi), "lost derivative bracket")
    # A feasible point supplies the lower bound. The two nonnegative
    # factors of D attain their respective upper bounds at opposite ends.
    lower = 50*(1-4*lo)*_series(lo)
    upper = 50*(1-4*lo)*_series(hi)
    require(F("1.20803526") < lower <= upper < F("1.20803527"), "bad enclosure")
    conservative = sum(F(50*comb(2*k, k)*k**k, 4**k*(k+1)**(k+1)) for k in range(10, 15))
    require(upper < conservative < F("1.216"), "termwise comparison")

    acc55 = {str(n): majority(n) for n in (2, 3, 20, 22, 30, 32)}
    require([round(100000*a) for a in acc55.values()] ==
            [55000, 57475, 67104, 67900, 70697, 71318], "p=11/20 check")
    p = F(3, 5)
    latent = 100*(majority(30, p)-majority(20, p))
    fresh = (2*p-1)*latent
    require(round(latent*10**15) == 4987907275162267 and latent > 4*upper >= 4*fresh,
            "estimand shift")
    witness = {"identity_grid": grid, "degree_bound": 31, "scaled_derivative": coeff,
               "bisections": steps, "maximizer_bracket_y": [lo, hi], "lower_pp": lower,
               "upper_pp": upper, "outer_enclosure_pp": ["1.20803526", "1.20803527"],
               "termwise_upper_pp": conservative, "majority_at_p55": acc55,
               "fresh_gain_pp_at_p55": 10*(acc55["30"] - acc55["20"]),
               "latent_gain_pp_at_p60": latent, "fresh_gain_pp_at_p60": fresh}
    return {**witness, "certificate": certificate(
        "fresh_label_gain_20_to_30_at_least_1.20803527_pp", "I", V.IMPOSSIBLE,
        L.THEOREM_CHECKS, ("Equiprobable binary regimes, fair majority ties and no other signal.",
                           "Conditionally iid labels with common accuracy p in [1/2,1].",
                           "The target is an equally noisy fresh label."),
        witness, ("The unique maximum lies strictly below the claimed margin.",),
        {"exchangeability_alone": V.INSUFFICIENT_EVIDENCE,
         "latent_regime_target_at_p60": V.PASSING_WITNESS})}


def enumerate_probes():
    """Enumerate the full observation law for each of two exclusive interventions."""
    prior, correct, match, mismatch = F(1, 2), F(7, 10), F(4, 5), F(1, 100)
    table, joint = [], {}
    for r, a, b, target, c in product(range(2), repeat=5):
        preserve = match if r == target else mismatch
        mass = (prior * (correct if r == a else 1-correct) *
                (correct if r == b else 1-correct) * (preserve if c else 1-preserve))
        joint[r, a, b, target, c] = mass
        table.append({"regime": r, "a": a, "b": b, "target": target, "c": c, "mass": mass})

    def score(choices):
        # A MAP decision on each terminal history maximizes accuracy for
        # the chosen acquisition policy, including any chronological refit.
        guesses, accuracy, total = [], F(0), F(0)
        for a, b, c in product(range(2), repeat=3):
            target = choices[2*a+b]
            masses = [joint[r, a, b, target, c] for r in range(2)]
            guess = int(masses[1] > masses[0])
            guesses.append(guess)
            accuracy += masses[guess]
            total += sum(masses)
        require(total == 1, "incomplete observation law")
        return {"choices": choices, "guesses": tuple(guesses), "accuracy": accuracy}

    batch = [score((t,)*4) for t in range(2)]
    adaptive = [score(rule) for rule in product(range(2), repeat=4)]
    fixed, best = (max(rows, key=lambda row: row["accuracy"]) for rows in (batch, adaptive))
    gain = best["accuracy"] - fixed["accuracy"]
    require((fixed["accuracy"], best["accuracy"], gain) ==
            (F(17989, 20000), F(933, 1000), F(671, 20000)), "probe maxima")
    assumptions = (
        "The first two replies a,b are independent given the binary regime.",
        "Exactly one third probe is allowed. Given regime and target, preservation c "
        "is independent of a,b. Each target's joint table sums to one.",
        "Batch commits before a,b. Adaptive commits after a,b. Both guess by posterior "
        "mode after c, breaking ties toward regime zero. The target is the regime.",
    )
    return {
        "prior": prior, "first_two_accuracy": correct, "preserve_match": match,
        "preserve_mismatch": mismatch, "targets": ["routine", "derived"],
        "indexing": "choices[2*a+b], guesses[4*a+2*b+c]", "joint_table": table,
        "batch": batch, "adaptive": adaptive, "batch_max": fixed["accuracy"],
        "adaptive_max": best["accuracy"], "gain": gain, "gain_pp": 100*gain,
        "certificate": certificate(
            "exclusive_probe_regime_identification", "I", V.PASSING_WITNESS, L.THEOREM_CHECKS,
            assumptions, {"best_batch": fixed, "best_adaptive": best, "gain": gain},
            conditional={"fresh_client_solve_gain": V.INSUFFICIENT_EVIDENCE}),
    }


def run_gate1():
    """Run deterministic equivalence, counterexample and probability checks."""
    contrast = decomposition("1/5", "1/4", "2/5", "3/5")
    contrast_certificate = certificate(
        "closed_loop_effect_from_final_refits", "I", V.INSUFFICIENT_EVIDENCE,
        L.SCENARIO_ALGEBRA,
        ("Each acquisition history stays fixed while the final updater changes.",
         "An updater also influenced which observations were purchased."),
        contrast, ("The alternative closed-loop acquisition trajectory is missing.",))
    return {
        "same_pool_refit": same_pool_refit(),
        "total_variation": total_variation_bound(
            {"first": "1/2", "fallback": "1/4", "miss": "1/4"},
            {"first": "2/5", "fallback": "1/4", "miss": "7/20"},
            ["first", "fallback"], "1/10", fit_full=4, fit_refit=5, denominator=100),
        "deadline_escape": deadline_escape(),
        "decomposition": {**contrast, "certificate": contrast_certificate},
        "weak_label_theorem": weak_label_theorem(),
        "mutually_exclusive_probes": enumerate_probes(),
    }
