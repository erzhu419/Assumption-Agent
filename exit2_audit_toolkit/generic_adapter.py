"""Gate III adapter for fully observed, rectangular client-by-action tables.

JSON object fields are claim_id, cap, reward_per_solve, prefix_price_per_block
(a scalar or a map keyed by block ID), min_extra_solves, min_positive_blocks,
direct_actions, oracle_actions, tie_order and rows. Each row has client_id,
block_id, action, solved (boolean or 0/1), work, and optionally both work_lo
and work_hi. Use unique string IDs and one row per client and menu action.
Numeric quantities may be decimal literals, integers or strings like "7/3".
Work includes verification and is in [0, cap]. A miss always bills the cap.
Integer client and block IDs are also accepted and converted to strings.
For CSV use the same row columns, repeating all top-level settings on every
row. Encode menus, tie_order and any price map as JSON in their columns.

The per-client oracle is a hindsight ceiling. Its witness is a legal mapping
on this finite panel only. Interval optimization assumes simultaneous,
independent cell bounds. Enumeration may be exponential for ambiguous blocks
or interval tables. See data/examples/generic_reward_table_example.json.
"""
import csv
from fractions import Fraction
import json
from itertools import product
from pathlib import Path

from .gate3_economic_frontier import (
    cell_flip_distance, dp_joint_frontier, fixed_champions, price_test, rectangular_bound,
    verify_frontier,
)
from .schema import (
    CertificateVerdict as V, ClaimSpec, EvidenceLayer as L, certificate, rational, require,
)


def _unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate JSON key")
    return result


def _parse(text):
    def invalid(value):
        raise ValueError(f"nonfinite JSON number {value}")
    return json.loads(text, parse_float=Fraction, parse_constant=invalid, object_pairs_hook=_unique)


def load_table(path):
    path = Path(path)
    if path.suffix.lower() != ".csv":
        return _parse(path.read_text(encoding="utf-8"))
    keys = ("claim_id", "cap", "reward_per_solve", "prefix_price_per_block",
            "min_extra_solves", "min_positive_blocks", "direct_actions", "oracle_actions", "tie_order")
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames
        require(columns and len(columns) == len(set(columns)), "missing or duplicate CSV header")
        rows = list(reader)
    require(rows and all(None not in row and None not in row.values() for row in rows), "invalid CSV")
    settings = {key: rows[0][key] for key in keys}
    for row in rows:
        require(all(row.pop(k) == v for k, v in settings.items()), "inconsistent CSV settings")
        row["solved"] = _parse(row["solved"].lower())
        for key in ("work_lo", "work_hi"):
            if row.get(key) == "":
                del row[key]
    for key in ("min_extra_solves", "min_positive_blocks", "direct_actions", "oracle_actions", "tie_order"):
        settings[key] = _parse(settings[key])
    if settings["prefix_price_per_block"].lstrip().startswith("{"):
        settings["prefix_price_per_block"] = _parse(settings["prefix_price_per_block"])
    return dict(settings, rows=rows)


def _identifier(x):
    return isinstance(x, str) and bool(x.strip())


def _normalize(table):
    require(isinstance(table, dict) and _identifier(table["claim_id"]), "missing claim ID")
    direct, oracle, order = (table[k] for k in ("direct_actions", "oracle_actions", "tie_order"))
    for menu in (direct, oracle, order):
        require(isinstance(menu, list) and menu and all(map(_identifier, menu))
                and len(set(menu)) == len(menu), "invalid action list")
    require(set(order) == set(direct) | set(oracle), "tie order must cover the union of menus")
    cap, rho = map(rational, (table["cap"], table["reward_per_solve"]))
    require(cap > 0 and rho > 0, "invalid cap or solve reward")
    rows = table["rows"]
    require(isinstance(rows, list) and rows, "empty table")
    matrix, intervals, membership = {}, {}, {}
    known_ids = {"client_id": {}, "block_id": {}}

    def identifier(row, field):
        x = row[field]
        require(type(x) is int or _identifier(x), f"invalid {field}")
        require(known_ids[field].setdefault(str(x), x) == x, f"ambiguous {field}")
        return str(x)

    for row in rows:
        i, b, a = identifier(row, "client_id"), identifier(row, "block_id"), row["action"]
        require(a in order, "unknown action")
        require(membership.setdefault(i, b) == b, "client assigned to multiple blocks")
        require(a not in matrix.setdefault(i, {}), "duplicate client/action cell")
        y = row["solved"]
        require(type(y) in (int, bool) and y in (0, 1), "invalid solve indicator")
        require(("work_lo" in row) == ("work_hi" in row), "incomplete work bounds")
        w = rational(row["work"])
        lo, hi = rational(row.get("work_lo", w)), rational(row.get("work_hi", w))
        require(0 <= lo <= w <= hi <= cap, "work outside bounds or cap")
        matrix[i][a] = (int(y), rho-w if y else -cap)
        intervals.setdefault(i, {})[a] = (rho-hi, rho-lo) if y else (-cap, -cap)
    require(all(set(row) == set(order) for row in matrix.values()), "incomplete reward matrix")
    groups = {}
    for i in sorted(membership):
        groups.setdefault(membership[i], []).append(i)
    blocks = {b: groups[b] for b in sorted(groups)}
    price = table["prefix_price_per_block"]
    if isinstance(price, dict):
        require(price.keys() == blocks.keys(), "incomplete block prices")
    prices = [rational(price[b] if isinstance(price, dict) else price) for b in blocks]
    require(min(prices) >= 0, "negative prefix")
    return (matrix, intervals, blocks, prices, [a for a in order if a in direct],
            [a for a in order if a in oracle], cap, rho)


def _client_options(matrix, clients, oracle, base_s, base_r):
    """Compress only within identical (solves, final positivity) cells.

    Once every possible suffix has the same sign for a partial sum, smaller
    rewards with the same solve count are dominated within that sign. Keep
    every distinct ambiguous sum until the sign is resolved.
    """
    worst = sum(min(matrix[i][a][1] for a in oracle) for i in clients)
    best = sum(max(matrix[i][a][1] for a in oracle) for i in clients)
    states = {(0, None): (0, ())}
    for i in clients:
        row = matrix[i]
        worst -= min(row[a][1] for a in oracle)
        best -= max(row[a][1] for a in oracle)
        next_states = {}
        for (count, _), (val, path) in states.items():
            for a in oracle:
                y, r = row[a]
                total = val+r
                sign = "positive" if total+worst > base_r else (
                    "nonpositive" if total+best <= base_r else total)
                key = (count+y, sign)
                if key not in next_states or total > next_states[key][0]:
                    next_states[key] = total, path+(a,)
        states = next_states
    return [dict(extra_solves=s-base_s, net_reward=r-base_r, actions=dict(zip(clients, path)))
            for (s, _), (r, path) in states.items()]


def _routing(matrix, blocks, prices, oracle, champions, smin, k, constant):
    solves, utility = (champions[f"best_fixed_{m}_champion"] for m in ("solve", "utility"))
    options, ts, selected = [], [], {}
    for (b, clients), price in zip(blocks.items(), prices):
        base_s = sum(matrix[i][solves][0] for i in clients)
        base_r = sum(matrix[i][utility][1] for i in clients)
        if constant:
            plans = [dict(extra_solves=sum(matrix[i][a][0] for i in clients)-base_s,
                          net_reward=sum(matrix[i][a][1] for i in clients)-base_r-price,
                          actions=dict.fromkeys(clients, a)) for a in oracle]
            best = max(plans, key=lambda p: p["net_reward"])
            chosen = best["actions"]
        else:
            plans = _client_options(matrix, clients, oracle, base_s, base_r+price)
            chosen = {i: max(oracle, key=lambda a: matrix[i][a][1]) for i in clients}
        selected.update(chosen)
        ts.append(sum(matrix[i][chosen[i]][1] for i in clients)-base_r)
        require(ts[-1]-price == max(p["net_reward"] for p in plans), "block ceiling")
        options.append([dict(p, block_id=b) for p in plans])
    dp = dp_joint_frontier(options, smin, k)
    verify_frontier(dp)
    sensitivity = price_test(ts, prices, k)
    max_extra = max(x["extra_solves"] for x in dp["layers"][-1])
    solved = sum(matrix[i][a][0] for i, a in selected.items())
    return dict(utility_plan=selected, utility_plan_solves=solved,
                max_solves=max_extra+champions["fixed_scores"][solves]["solves"],
                max_extra_solves=max_extra, price_test=sensitivity, frontier=dp)


def _interval_audit(bounds, blocks, prices, direct, oracle, dp):
    ids = sorted(bounds)
    choices = []
    for i in ids:
        # A pointwise dominated action cannot improve any comparison at
        # any corner. This also collapses unambiguous rows to one choice.
        row = bounds[i]
        best = max(oracle, key=lambda a: row[a][0])
        choices.append([a for a in oracle if a == best or row[a][1] > row[best][0]])
    plans = (dict(zip(ids, p)) for p in product(*choices))
    result = rectangular_bound(bounds, direct, plans)
    result["optimistic_paid_gain"] = result["bound"] - sum(prices)
    result["point_witness_guaranteed"] = False
    if dp["feasible"]:
        # A sufficient robustness test even if the utility champion changes.
        # Against each comparator, lower the selected cells and raise its
        # distinct cells. Shared cells cancel, including within each block.
        policy = {}
        for opts, j in zip(dp["block_plans"], dp["witness"]["plan_indices"]):
            policy.update(opts[j]["actions"])
        worst = {}
        for a in direct:
            thresholds = [sum(bounds[i][policy[i]][0] - bounds[i][a][1]
                              for i in clients if policy[i] != a) for clients in blocks.values()]
            worst[a] = price_test(thresholds, prices, dp["min_positive_blocks"])
        result.update(worst_by_comparator=worst,
                      point_witness_guaranteed=all(r["passed"] for r in worst.values()))
    return result


def audit_table(table):
    """Return the claim, both oracle classes and a scoped Gate III certificate."""
    matrix, bounds, blocks, prices, direct, oracle, cap, rho = _normalize(table)
    smin, k = table["min_extra_solves"], table["min_positive_blocks"]
    require(type(smin) is int and smin >= 0 and type(k) is int and 0 <= k <= len(blocks),
            "invalid solve margin or breadth")
    champions = fixed_champions(matrix, direct)
    pc, bc = (_routing(matrix, blocks, prices, oracle, champions, smin, k, flag)
              for flag in (False, True))
    flips = cell_flip_distance({i: {a: y for a, (y, _) in row.items()} for i, row in matrix.items()},
                               direct, oracle, smin)
    interval = None
    if any("work_lo" in row for row in table["rows"]):
        interval = _interval_audit(bounds, blocks, prices, direct, oracle, pc["frontier"])
    facts = ("One action per client with independent block decisions.",
             "Each verified solve earns the stated reward. Misses debit the cap.",
             "One prefix debit per block. Ties use the supplied priority.",
             "Any supplied cell intervals hold simultaneously with rectangular uncertainty.")
    claim = ClaimSpec(table["claim_id"], tuple(direct), tuple(oracle),
                      ("Full recorded table for hindsight routing only",), "input work units",
                      "Per-client finite-panel ceiling. Deployment and generalization untested.",
                      dict(min_extra_solves=smin, min_positive_blocks=k, strict_paid_gain_above=0,
                           cap=cap, reward_per_solve=rho, prices=dict(zip(blocks, prices))),
                      ("Complete verified cells", "Attaining plan or exhaustive frontier"), facts)
    dp = pc["frontier"]
    nominal = V.PASSING_WITNESS if dp["feasible"] else V.AFFORDABLE_DIRECT_SUBSTITUTE
    verdict, reasons = nominal, []
    if interval is not None and pc["max_extra_solves"] >= smin:
        if interval["optimistic_paid_gain"] <= 0:
            verdict = V.AFFORDABLE_DIRECT_SUBSTITUTE
            reasons.append("Even optimistic rectangular paid gain is nonpositive.")
        elif not interval["point_witness_guaranteed"]:
            verdict = V.INSUFFICIENT_EVIDENCE
            reasons.append("Optimistic headroom remains but no robust joint witness is certified.")
    elif not dp["feasible"]:
        reasons.append("No recorded per-client plan clears all margins against the fixed benchmarks.")
    obstruction = dict(champions=champions, frontier=dp, interval=interval)
    cert = certificate(claim.claim_id, "III", verdict, L.LOGICAL_REPLAY, facts, obstruction,
                       reasons, {"point_table": nominal, "population": V.INSUFFICIENT_EVIDENCE})
    return dict(claim=claim, **champions, matched_menus=set(direct) == set(oracle),
                tie_order=table["tie_order"], per_client=pc, block_constant=bc,
                cell_flips=flips, rectangular_interval=interval, certificate=cert)

