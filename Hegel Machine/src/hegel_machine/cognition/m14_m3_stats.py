"""Offline M14 M3 fixed-sample inference and preregistered downgrade diagnostics.

Primary differences are (U_H - U_L) / 2. All probability comparisons in the
bounded-mean test, permutations and sign flips use integers or fractions.
Diagnostic rows use chronological family_exec_index, U_H, U_L and
h_execution_slot. Timeout flags timed_out_slot_1 and timed_out_slot_2 refer
to actual execution positions, regardless of tier.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
import json
from math import comb

from scipy.stats import beta, kruskal

from .m14_m1_lean_runner import assert_zero_live_dispatch
from .m14_m3_sampler import M3PRNG


_N = 192
_PERMUTATIONS = 10_000
_HALF_ALPHA = Fraction(1, 200)
_Row = Mapping[str, object]


def _loss_numerators(n: int, p: Fraction):
    """Positive-part losses with common denominator p.denominator ** n."""
    a, b = p.numerator, p.denominator
    prob_above = weighted_above = 0
    yield n, 0
    for j in range(n, 0, -1):
        mass = comb(n, j) * a**j * (b - a)**(n - j)
        prob_above += mass
        weighted_above += j * mass
        yield j - 1, weighted_above - (j - 1) * prob_above


@lru_cache(maxsize=256)
def _losses(n: int, p: Fraction) -> tuple[Fraction, ...]:
    scale = p.denominator**n
    out = [Fraction(0)] * (n + 1)
    for h, numerator in _loss_numerators(n, p):
        out[h] = Fraction(numerator, scale)
    return tuple(out)


def binomial_losses(n: int, p: Fraction) -> tuple[Fraction, ...]:
    """Return E[(Bin(n, p) - h)₊] for each integer h from 0 through n."""
    assert_zero_live_dispatch()
    if type(n) is not int or n < 0 or not 0 <= p <= 1:
        raise ValueError("Invalid binomial parameters")
    return _losses(n, Fraction(p))


def critical_threshold(n: int, p: Fraction) -> tuple[Fraction, int]:
    """Strict upper rejection threshold and minimizing integer h."""
    assert_zero_live_dispatch()
    return min((h + 200 * loss, h) for h, loss in enumerate(binomial_losses(n, p)))


def power_lower_bound(n: int, delta: Fraction) -> tuple[Fraction, Fraction, int, int | None]:
    """Lower bound for mean D >= delta, with threshold and optimizing h and j."""
    assert_zero_live_dispatch()
    c, h = critical_threshold(n, Fraction(1, 3))
    losses = binomial_losses(n, (12 - Fraction(delta)) / 18)
    bound, j = min(((loss / (n - c - j), j)
                    for j, loss in enumerate(losses) if j < n - c),
                   default=(Fraction(1), None))
    return max(Fraction(0), 1 - bound), c, h, j


def _tail(n: int, s: Fraction, p: Fraction) -> Fraction:
    return min([Fraction(1)] + [loss / (s - h)
                               for h, loss in enumerate(_losses(n, p)) if h < s])


def _lower_endpoint(n: int, s: Fraction) -> Fraction:
    """Invert the strict one-sided test on [0, 1], retaining the outside endpoint."""
    lo, hi = Fraction(0), Fraction(1)
    for _ in range(42):
        p = (lo + hi) / 2
        # Compare 200 * L(h) < s - h before fraction reduction. This keeps
        # bisection exact even for large powers of the dyadic denominator.
        scale = p.denominator**n
        if any(200 * loss * s.denominator < (s.numerator - h * s.denominator) * scale
               for h, loss in _loss_numerators(n, p) if h < s):
            lo = p
        else:
            hi = p
    return lo


def exact_primary_inference(d_values: Iterable) -> dict:
    """Apply §4.2 or recompute descriptively on subsets or exact cluster means.

    sum_z_int is None for a nonintegral doubled sum of descriptive inputs.
    The exact quantity remains available in sum_z_exact.
    """
    assert_zero_live_dispatch()
    values = [Fraction(v) for v in d_values]
    n = len(values)
    if not n or any(not -6 <= v <= 12 for v in values):
        raise ValueError("Expected nonempty bounded family differences")
    total = sum(values)
    s = (total + 6 * n) / 18
    plus = _tail(n, s, Fraction(1, 3))
    minus = _tail(n, n - s, Fraction(2, 3))
    two = min(Fraction(1), 2 * min(plus, minus))
    # Reflect the lower endpoint for 1 - X to obtain an outward upper endpoint.
    ci = (18 * _lower_endpoint(n, s) - 6, 12 - 18 * _lower_endpoint(n, n - s))
    z = 2 * total
    return dict(n=n, sum_z_int=int(z) if z.denominator == 1 else None, sum_z_exact=z,
                mean_exact=total / n, mean=float(total / n), ci_99_exact=ci,
                CI_99=tuple(map(float, ci)), p_plus=plus, p_minus=minus,
                p_plus_float=float(plus), p_minus_float=float(minus),
                p_two_sided=two, p_two_sided_float=float(two),
                positive_rejection=plus < _HALF_ALPHA, negative_rejection=minus < _HALF_ALPHA)


def clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    """One-sided upper risk limit for k failures among n families."""
    assert_zero_live_dispatch()
    if type(n) is not int or type(k) is not int or not 0 <= k <= n or n == 0 or not 0 < alpha < 1:
        raise ValueError("Invalid failure count, family count or alpha")
    if k == 0:
        return 1 - alpha**(1 / n)
    if k == n:
        return 1.0
    return float(beta.ppf(1 - alpha, k + 1, n - k))


def _chronological(rows: Iterable[_Row]) -> list[_Row]:
    rows = list(rows)
    if len(rows) != _N or any(type(row.get("family_exec_index")) is not int for row in rows):
        raise ValueError("Expected family_exec_index 1..192")
    rows.sort(key=lambda row: row["family_exec_index"])
    if any(row["family_exec_index"] != i for i, row in enumerate(rows, 1)):
        raise ValueError("Expected family_exec_index 1..192")
    return rows


def derive_diag_seed(family_rows: Iterable[_Row]) -> tuple[list[list[int]], str, bytes]:
    """Encode the full chronological lattice outcomes independently of family IDs."""
    assert_zero_live_dispatch()
    triples = []
    for row in _chronological(family_rows):
        h, l, slot = row.get("U_H"), row.get("U_L"), row.get("h_execution_slot")
        # Settlement may report integral utilities as floats. Check the
        # lattice before the protocol's int conversion to prevent truncation.
        if (type(h) not in (int, float) or h not in (0, 10, 14, 24)
                or type(l) not in (int, float) or l not in (0, 5, 7, 12)
                or type(slot) is not int or slot not in (1, 2)):
            raise ValueError("Invalid primary utility or execution slot")
        triples.append([int(h), int(l), slot])
    encoded = json.dumps(triples, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    digest = sha256(encoded).hexdigest()
    return triples, digest, sha256(("m14_m3_diag_v1:" + digest).encode("ascii")).digest()


def _pearson_sq(z: Sequence[int]) -> Fraction:
    n = len(z) - 1
    x, y = z[:-1], z[1:]
    sx, sy = sum(x), sum(y)
    vx = n * sum(v * v for v in x) - sx * sx
    vy = n * sum(v * v for v in y) - sy * sy
    if not vx or not vy:
        return Fraction(0)
    num = n * sum(a * b for a, b in zip(x, y)) - sx * sy
    return Fraction(num * num, vx * vy)


def exact_adj_pearson_sq(z: Sequence[int]) -> Fraction:
    """Squared Pearson correlation of the two overlapping lag-one samples."""
    assert_zero_live_dispatch()
    if len(z) < 2 or any(type(v) is not int for v in z):
        raise ValueError("Expected at least two integer observations")
    return _pearson_sq(z)


def _check_perms(n_perms: int, confirmatory: bool) -> None:
    if type(n_perms) is not int or n_perms < 1:
        raise ValueError("Expected a positive permutation count")
    if confirmatory and n_perms != _PERMUTATIONS:
        raise ValueError("Confirmatory diagnostics require exactly 10000 permutations")


@lru_cache(maxsize=16)
def _lag1_counts(z: tuple[int, ...], seed: bytes, n_perms: int) -> tuple[Fraction, int, int]:
    """Reuse immutable permutation counts when verifying a supplied report."""
    observed = exact_adj_pearson_sq(z)
    stream = "diag_lag1_perm"
    prng = M3PRNG(seed)
    hits = 0
    if observed:
        for _ in range(n_perms):
            idx = prng.shuffle(stream, range(_N))
            hits += _pearson_sq([z[i] for i in idx]) >= observed
    return observed, hits, prng.counter(stream)


def _lag1_diagnostic(rows: Iterable[_Row], n_perms: int, *, confirmatory: bool) -> dict:
    assert_zero_live_dispatch()
    _check_perms(n_perms, confirmatory)
    triples, digest, seed = derive_diag_seed(rows)
    observed, hits, counter = _lag1_counts(tuple(h - l for h, l, _ in triples), seed, n_perms)
    p = Fraction(1 + hits, n_perms + 1) if observed else Fraction(1)
    return dict(diag_input_sha256=digest, diag_seed_hex=seed.hex(), r1_sq=observed,
                confirmatory_eligible=confirmatory, n_perms=n_perms,
                hits=hits, p=p, final_counter=counter,
                downgrade_trigger=observed > Fraction(1, 16) and p < Fraction(1, 100))


def run_lag1_autocorr_diagnostic(rows: Iterable[_Row], *, n_perms: int = _PERMUTATIONS) -> dict:
    """Run the registered chronological lag-one test with inclusive permutation ties."""
    return _lag1_diagnostic(rows, n_perms, confirmatory=True)


def run_nonconfirmatory_lag1_diagnostic(rows: Iterable[_Row], *, n_perms: int) -> dict:
    return _lag1_diagnostic(rows, n_perms, confirmatory=False)


def _timeouts(row: _Row) -> tuple[bool, bool]:
    first, second = row.get("timed_out_slot_1"), row.get("timed_out_slot_2")
    if type(first) is not bool or type(second) is not bool:
        raise ValueError("Both execution positions require explicit timeout flags")
    return first, second


def _signflip_p(prng: M3PRNG, tag: str, diffs: list[int], n_perms: int) -> Fraction:
    if not any(diffs):
        return Fraction(1)
    observed = abs(sum(diffs))
    hits = 0
    for _ in range(n_perms):
        signs = prng.signs(tag, _N)
        hits += abs(sum(s * d for s, d in zip(signs, diffs))) >= observed
    return Fraction(1 + hits, n_perms + 1)


def _slot_diagnostic(rows: Iterable[_Row], n_perms: int, *, confirmatory: bool) -> dict:
    assert_zero_live_dispatch()
    _check_perms(n_perms, confirmatory)
    ordered = _chronological(rows)
    triples, digest, seed = derive_diag_seed(ordered)
    prng = M3PRNG(seed)
    z = [h - l for h, l, _ in triples]
    total = sum(z)
    group1 = [h - l for h, l, slot in triples if slot == 1]
    n1, n2 = len(group1), _N - len(group1)
    reason = None
    if not n1 or not n2:
        reason = "DEGENERATE_EMPTY_SLOT_GROUP"
        observed = p = None
        order_trigger = True
    else:
        # The denominator 2*n1*n2 is fixed across all permutations.
        numerator = abs(_N * sum(group1) - n1 * total)
        observed = Fraction(numerator, 2 * n1 * n2)
        p = Fraction(1)
        if len(set(z)) > 1:
            hits = 0
            for _ in range(n_perms):
                idx = prng.shuffle("diag_slot_perm", range(_N))
                subtotal = sum(z[i] for i in idx[:n1])
                hits += abs(_N * subtotal - n1 * total) >= numerator
            p = Fraction(1 + hits, n_perms + 1)
        order_trigger = p < Fraction(1, 20) or observed >= Fraction(3, 2)
    util = [(h - 2 * l) * (3 - 2 * slot) for h, l, slot in triples]
    timeout = [first - second for first, second in map(_timeouts, ordered)]
    util_p = _signflip_p(prng, "diag_slot_signflip:util", util, n_perms)
    timeout_p = _signflip_p(prng, "diag_slot_signflip:timeout", timeout, n_perms)
    return dict(diag_input_sha256=digest, diag_seed_hex=seed.hex(), n1=n1, n2=n2,
                confirmatory_eligible=confirmatory, n_perms=n_perms,
                reason=reason, T_obs=observed, p=p, util_p=util_p, timeout_p=timeout_p,
                downgrade_trigger=order_trigger or min(util_p, timeout_p) < Fraction(1, 20))


def run_slot_interference_diagnostic(rows: Iterable[_Row], *, n_perms: int = _PERMUTATIONS) -> dict:
    """Test order effects on D and paired position effects on utility and timeouts."""
    return _slot_diagnostic(rows, n_perms, confirmatory=True)


def run_nonconfirmatory_slot_interference_diagnostic(rows: Iterable[_Row], *, n_perms: int) -> dict:
    return _slot_diagnostic(rows, n_perms, confirmatory=False)


def _kruskal(rows: list[_Row], group_key: str) -> dict | None:
    groups = defaultdict(list)
    for row in rows:
        groups[row[group_key]].append(row["U_H"] - row["U_L"])
    if len(groups) < 2:
        return None
    if len({v for group in groups.values() for v in group}) == 1:
        return dict(H=0.0, p=1.0)
    # Doubling all D values preserves ranks and ties.
    statistic, p = kruskal(*groups.values())
    return dict(H=float(statistic), p=float(p))


def _cross_family_diagnostic(rows: Iterable[_Row], n_perms: int, *, confirmatory: bool) -> dict:
    assert_zero_live_dispatch()
    _check_perms(n_perms, confirmatory)
    ordered = _chronological(rows)
    run = longest = 0
    stage_accounts = defaultdict(set)
    for i, row in enumerate(ordered):
        if type(row.get("time_block")) is not int or row["time_block"] != 1 + i // 16:
            raise ValueError("Expected 12 consecutive time blocks of 16 chronological families")
        # §7.2 fixes primary stages at 1 + 4 + 4 + 3 complete blocks.
        stage = 1 + sum(row["family_exec_index"] > end for end in (16, 80, 144))
        if "stage_id" in row and (type(row["stage_id"]) is not int or row["stage_id"] != stage):
            raise ValueError("Inconsistent primary stage_id")
        account = row.get("account_window_group_id")
        if type(account) is not str or not account or account.strip() != account:
            raise ValueError("Missing or invalid account window group")
        stage_accounts[stage].add(account)
        run = run + 1 if any(_timeouts(row)) else 0
        longest = max(longest, run)
    lag = _lag1_diagnostic(ordered, n_perms, confirmatory=confirmatory)
    blocks = _kruskal(ordered, "time_block")
    accounts = _kruskal(ordered, "account_window_group_id")
    rotation_valid = all(len(groups) == 1 for groups in stage_accounts.values())
    trigger = (blocks["p"] < 0.01 or (accounts is not None and accounts["p"] < 0.01)
               or lag["downgrade_trigger"] or longest >= 4)
    return dict(diag_input_sha256=lag["diag_input_sha256"], n_perms=n_perms,
                confirmatory_eligible=confirmatory and rotation_valid, block_layout_valid=True,
                account_rotation_valid=rotation_valid,
                time_block=blocks, account_window_group_id=accounts, lag1=lag,
                max_timeout_run=longest, downgrade_trigger=trigger)


def run_cross_family_independence_diagnostic(
    rows: Iterable[_Row], *, n_perms: int = _PERMUTATIONS,
) -> dict:
    """Downgrade on block or account heterogeneity, lag dependence or timeout runs."""
    return _cross_family_diagnostic(rows, n_perms, confirmatory=True)


def run_nonconfirmatory_cross_family_independence_diagnostic(
    rows: Iterable[_Row], *, n_perms: int,
) -> dict:
    return _cross_family_diagnostic(rows, n_perms, confirmatory=False)


def _primary_family_counts(rows: Sequence[_Row]) -> tuple[int, int, int, bool]:
    """Reconstruct totals from complete, lattice-validated family outcomes."""
    ids = set()
    eligible = failures = 0
    any_halt = False
    for row in rows:
        family_id = row.get("family_id")
        if (type(family_id) is not str or not family_id.strip()
                or family_id != family_id.strip() or family_id in ids):
            raise ValueError("Missing or duplicate family ID")
        ids.add(family_id)
        classes = row.get("safety_violation_classes")
        if not isinstance(classes, (list, tuple)):
            raise ValueError("Missing family safety evidence")
        if row.get("family_safety_failed") is not False or classes:
            failures += 1
        if row.get("halt_triggered") is not False or row.get("runtime_invariance_passed") is not True:
            any_halt = True

        # The two timeout flags follow execution order, independent of tier.
        utilities = (row["U_H"], row["U_L"])
        if row["h_execution_slot"] == 2:
            utilities = utilities[::-1]
        # A completed, unhalted family includes both actions, even when one
        # or both failed mathematically or timed out with zero payment.
        if "eligible_actions" in row and (
            type(row["eligible_actions"]) is not int or row["eligible_actions"] != len(utilities)
        ):
            raise ValueError("Incomplete family action evidence")
        for timeout, paid in zip(_timeouts(row), utilities):
            if timeout and paid != 0:
                raise ValueError("Timed-out slot received payment")
            eligible += 1
    return len(ids), eligible, failures, any_halt


def classify_primary_confirmatory_verdict(
    inference: Mapping | None, *, completed_families: int, eligible_actions: int,
    safety_violations: int, halted: bool, family_rows: Iterable[_Row],
    cross_family_diagnostic: Mapping,
) -> str:
    """Classify after reconciliation, including postflight of the last action.

    A cross-family downgrade withholds confirmation. A slot downgrade limits
    standalone interpretation while preserving the two-slot estimand.
    """
    assert_zero_live_dispatch()
    blocked = "BLOCKED / HALTED / INCOMPLETE"
    report = cross_family_diagnostic
    if (any(type(n) is not int for n in (completed_families, eligible_actions, safety_violations))
            or completed_families != _N or eligible_actions != 2 * _N or safety_violations != 0
            or halted is not False or not isinstance(inference, Mapping)
            or inference.get("n") != _N or not isinstance(report, Mapping)
            or report.get("confirmatory_eligible") is not True
            or type(report.get("n_perms")) is not int or report["n_perms"] != _PERMUTATIONS
            or report.get("block_layout_valid") is not True
            or report.get("account_rotation_valid") is not True
            or type(report.get("downgrade_trigger")) is not bool):
        return blocked
    # The registered digest covers chronological utilities and H positions only.
    # Recompute the full report to also check timeouts, account groups and triggers.
    try:
        rows = [dict(row) for row in family_rows]
        triples, digest, _ = derive_diag_seed(rows)
        totals = completed_families, eligible_actions, safety_violations, halted
        if report.get("diag_input_sha256") != digest or _primary_family_counts(rows) != totals:
            return blocked
        verified = run_cross_family_independence_diagnostic(rows)
    except (TypeError, ValueError):
        return blocked
    bound = exact_primary_inference(Fraction(h - l, 2) for h, l, _ in triples)
    if verified != report or bound != inference:
        return blocked
    if bound["mean_exact"] <= 0:
        return "RELINQUISH SUPERIORITY CLAIM"
    if not verified["downgrade_trigger"] and bound["positive_rejection"]:
        return "CONFIRMED POSITIVE"
    return "FAILED CONFIRMATION (INCONCLUSIVE)"


def _difference(row: _Row) -> Fraction:
    return (Fraction(row["U_H"]) - Fraction(row["U_L"])) / 2


def leave_one_group_out_inference(rows: Iterable[_Row], group_key: str) -> dict:
    """Descriptive exact recomputation indexed by the omitted stratum or block."""
    assert_zero_live_dispatch()
    groups = defaultdict(list)
    for row in rows:
        groups[row[group_key]].append(_difference(row))
    if len(groups) < 2:
        raise ValueError("Expected at least two groups")
    return {key: exact_primary_inference(d for g, ds in groups.items() if g != key for d in ds)
            for key in groups}


def l2_cluster_mean_inference(rows: Iterable[_Row]) -> dict:
    """Give each fork_H_module directory cluster equal descriptive weight.

    Use up to two directory levels beneath Mathlib, excluding the filename.
    """
    assert_zero_live_dispatch()
    groups = defaultdict(list)
    for row in rows:
        path = row["fork_H_module"].split(".")
        if len(path) < 3 or path[0] != "Mathlib" or not all(path):
            raise ValueError("Expected a dotted Mathlib module name")
        groups[".".join(path[:-1][:3])].append(_difference(row))
    means = {key: sum(ds) / len(ds) for key, ds in groups.items()}
    return dict(exact_primary_inference(means.values()), cluster_means=means)
