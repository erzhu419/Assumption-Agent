"""Stdlib-only regression suite. Also discoverable by pytest."""
import ast
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
import venv
from copy import deepcopy
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from unittest.mock import patch

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE.parent))

from exit2_audit_toolkit import cli, controls, generic_adapter as adapter, jssp_replay as jssp
from exit2_audit_toolkit import gate1_identifiability as g1, gate2_verifier_floor as g2
from exit2_audit_toolkit import gate3_economic_frontier as g3, planning_appendix as planning
from exit2_audit_toolkit.schema import (
    AuditCertificate, CertificateVerdict as V, ClaimSpec, EvidenceLayer as L,
    canonical_json_bytes, certificate, frac_record, rational, sha256_bytes,
)

EXAMPLE = PACKAGE / "data/examples/generic_reward_table_example.json"
FLAGS = ["-I", "-B", "-W", "error"]


class SchemaChecks(unittest.TestCase):
    def test_canonical_serialization(self):
        self.assertEqual(frac_record(F(-2, 4)), {"exact": "-1/2", "rounded": -0.5})
        self.assertEqual(frac_record(F(3))["exact"], "3/1")
        self.assertEqual(canonical_json_bytes(dict(z=True, a="1")), b'{"a":"1","z":true}')
        self.assertEqual(sha256_bytes(b""), hashlib.sha256(b"").hexdigest())
        self.assertEqual(rational("0.333"), F(333, 1000))
        for bad in (True, None, "nan", "2/0"):
            with self.assertRaises(ValueError):
                rational(bad)
        with self.assertRaises(ValueError):
            canonical_json_bytes(float("nan"))

    def test_enum_contract(self):
        self.assertEqual(len(V), 4)
        self.assertEqual(len(L), 4)
        claim = ClaimSpec("id", ("a",), ("b",), ("public",), "s", "panel", {}, ("check",), ())
        c = certificate("id", "III", V.PASSING_WITNESS, L.LOGICAL_REPLAY, ["x"], {"u": F(1, 4)})
        self.assertIsInstance(c, AuditCertificate)
        decoded = json.loads(canonical_json_bytes([claim, c]))
        self.assertEqual(decoded[1]["conditional_verdicts_by_assumption_set"]["declared"], c.verdict)
        self.assertEqual(decoded[1]["witness_or_obstruction"]["u"]["exact"], "1/4")

    def test_stdlib_imports_only(self):
        for path in PACKAGE.rglob("*.py"):
            if "tests" in path.relative_to(PACKAGE).parts:
                continue
            for node in ast.walk(ast.parse(path.read_bytes(), filename=path.name)):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0:
                    names = [node.module]
                else:
                    continue
                for name in names:
                    self.assertIn(name.split(".")[0], sys.stdlib_module_names | {PACKAGE.name},
                                  f"{path.name} imports {name}")


class IdentifiabilityChecks(unittest.TestCase):
    def test_ordered_refit(self):
        r = g1.same_pool_refit()
        self.assertEqual(r["shared_prefix_states"], [(0, 0), (2, 0), (2, 0), (2, 0), (1, 0)])
        self.assertEqual(r["online"], r["refit"])
        self.assertEqual((r["delta_solve"], r["cost_term"]), (0, -F(1, 100)))
        self.assertEqual(r["certificate"].verdict, V.AFFORDABLE_DIRECT_SUBSTITUTE)
        for wrong in (dict(refit_transcript=list(reversed(r["transcript_t_x_y_debit"]))),
                      dict(residual_budget=3), dict(refit_initial=(0, 1)),
                      dict(refit_tape=(0,)*4), dict(refit_cold_tape=(1,)*4)):
            with self.assertRaises(ValueError):
                g1.same_pool_refit(**wrong)

    def test_total_variation_and_cost(self):
        p, q = {"a": "2/5", "b": "3/5"}, {"a": "1/2", "b": "1/2"}
        for event in ([], ["a"], ["b"], ["a", "b"]):
            r = g1.total_variation_bound(p, q, event, "1/10", fit_refit=2, denominator=10)
            self.assertLessEqual(abs(r["delta_solve"]), r["tv"])
            self.assertEqual(r["delta_utility"]-r["delta_solve"], F(1, 5))
        for law, epsilon in ((p, "1/11"), (dict(a=2, b=-1), 1), (dict(a=1, b=1), 1)):
            with self.assertRaises(ValueError):
                g1.total_variation_bound(law, q, ["a"], epsilon)

    def test_interleaved_escape(self):
        r = g1.deadline_escape()
        self.assertTrue(r["both_stateful"])
        self.assertLess(r["commit_tick"], r["batch_release_tick"])
        self.assertEqual(r["fallback_accuracies"], [F(1, 2)]*4)
        self.assertEqual(r["online_accuracy"], 1)
        self.assertEqual(r["certificate"].verdict, V.PASSING_WITNESS)

    def test_factorial_decomposition(self):
        r = g1.decomposition("1/5", "1/4", "2/5", "3/5")
        self.assertEqual(r["total"], F(2, 5))
        self.assertEqual(r["interaction"], F(3, 20))
        self.assertEqual(sum(r["via_V10"].values()), sum(r["via_V01"].values()))
        self.assertIn("closed-loop", r["intervention_scope"])

    def test_weak_label_exact_enclosure(self):
        r = g1.weak_label_theorem()
        self.assertGreaterEqual(r["bisections"], 70)
        self.assertTrue(F("1.20803526") < r["lower_pp"] < r["upper_pp"] <
                        F("1.20803527") < r["termwise_upper_pp"] < F("1.216"))
        self.assertTrue(all(v < 0 for v in r["scaled_derivative"][1:]))
        lo, hi = r["maximizer_bracket_y"]
        self.assertEqual(hi-lo, F(1, 4*2**r["bisections"]))
        self.assertGreater(len(r["identity_grid"]), r["degree_bound"])
        self.assertEqual(r["latent_gain_pp_at_p60"], 5*r["fresh_gain_pp_at_p60"])
        self.assertEqual(round(r["latent_gain_pp_at_p60"]*10**15), 4987907275162267)
        self.assertEqual([round(10**5*r["majority_at_p55"][str(n)]) for n in (2, 3, 20, 22, 30, 32)],
                         [55000, 57475, 67104, 67900, 70697, 71318])

    def test_probe_joint_law(self):
        r = g1.enumerate_probes()
        self.assertEqual((len(r["joint_table"]), len(r["batch"]), len(r["adaptive"])), (32, 2, 16))
        self.assertEqual({p["choices"] for p in r["adaptive"]}, set(product(range(2), repeat=4)))
        for p in r["batch"] + r["adaptive"]:
            selected = [x for x in r["joint_table"] if p["choices"][2*x["a"]+x["b"]] == x["target"]]
            self.assertEqual(sum(x["mass"] for x in selected), 1)
            wins = [x for x in selected if p["guesses"][4*x["a"]+2*x["b"]+x["c"]] == x["regime"]]
            self.assertEqual(sum(x["mass"] for x in wins), p["accuracy"])
        self.assertEqual((r["batch_max"], r["adaptive_max"], r["gain_pp"]),
                         (F(17989, 20000), F(933, 1000), F(671, 200)))


class VerifierChecks(unittest.TestCase):
    def test_dual_controls(self):
        r = g2.support_controls()
        tight, overlap, counter = (r[k] for k in
                                   ("tight_partition", "overlapping_cover", "unbilled_counterexample"))
        self.assertEqual(tight["floor"], tight["proof_cost"])
        self.assertEqual(overlap["floor"], F(11, 2))
        self.assertEqual(overlap["floor"], overlap["fractional_cost"])
        self.assertGreater(overlap["floor"], overlap["uniform_floor"])
        self.assertTrue(counter["dual_rejected"])
        self.assertLess(counter["actual_cost"], counter["claimed_floor"])

    def test_invalid_dual_or_proof(self):
        args = dict(domain="ab", exclusions={"A": "a", "B": "b"}, costs={"A": 1, "B": 1},
                    entry=1, weights=dict(a=1, b=1))
        for patch_ in (dict(weights=dict(a=-1, b=1)), dict(weights=dict(a=1, b=2)),
                       dict(cited=["A"]), dict(cited=["B", "B"]), dict(entry=-1),
                       dict(costs={"A": 1}), dict(exclusions={"A": "c", "B": "b"})):
            with self.assertRaises(ValueError):
                g2.weighted_support_bound(**{**args, **patch_})

    def test_mcfg_floors(self):
        self.assertEqual(g2.uniform_support_bound(4**8, 4**4, 8)["support"], 2048)
        rows = g2.run_gate2()["mcfg"]
        self.assertEqual([(r["entry"], r["support_floor"]) for r in rows],
                         [(33519, 35567), (37175, 39223), (48143, 50191), (51799, 53847)])
        self.assertTrue(all(r["excluded_at_34000"] for r in rows))
        self.assertEqual([r["excluded_at_50000"] for r in rows], [False, False, True, True])
        self.assertEqual([r["entry_exceeds_50000"] for r in rows], [False]*3+[True])

    def test_mcfg_table_cap_and_explicit_extension(self):
        self.assertEqual(g2.mcfg_tariff(24)["tables"], 24)
        for count in (0, 25, 70):
            with self.assertRaises(ValueError):
                g2.mcfg_tariff(count)
        with self.assertRaises(ValueError):
            g2.mcfg_tariff(71, allow_algebraic_extension=True)
        row = g2.mcfg_tariff(25, allow_algebraic_extension=True)
        self.assertEqual((row["entry"], row["support_floor"]), (92015, 94063))
        self.assertIs(row["algebraic_extension_beyond_24_table_cap"], True)

    def test_ring_debits_and_proofs(self):
        for bits, sat in product(range(4, 9), (False, True)):
            root = g2.ring_automaton(bits, sat)
            row = g2.metered_bfs(root)
            self.assertEqual(row["units"], (12 if sat else 18)*(2**bits)+bits+3)
            self.assertEqual(row["proof_symbols"], 2**bits)
            self.assertEqual(row["formula_units"], row["bound"])
            for key in row["charges"]:
                wrong = deepcopy(row)
                wrong["charges"][key] -= 1
                wrong["units"] -= 1
                with self.assertRaises(ValueError):
                    g2.verify_bfs_invoice(root, wrong)
            with self.assertRaises(ValueError):
                g2.verify_bfs_invoice(root, dict(row, proof=[]))

    def test_g0_invoice(self):
        row = g2.g0_valid_invoice()
        self.assertEqual((row["revision"], row["direct_total"], row["paid_total"]),
                         ("d0c3b34c1", 3403, 50026))
        self.assertEqual(row["signed_net"], -F(46623, 800000))


class EconomicChecks(unittest.TestCase):
    def test_price_equality_and_unequal_prices(self):
        for ts, k in (([9, 4, 1], 2), ([7, 7, 1], 2), ([3, 3, 3], 1)):
            limit = min(F(sum(ts), len(ts)), sorted(ts, reverse=True)[k-1])
            for change in (-F(1, 1000), 0, F(1, 1000)):
                r = g3.price_test(ts, limit+change, k)
                self.assertEqual(r["uniform_price_ceiling"], limit)
                self.assertEqual(r["passed"], change < 0)
                self.assertFalse(r["equality_passes"])
        self.assertTrue(g3.price_test([7, 4, 1], [3, 2, 3], 2)["passed"])
        self.assertFalse(g3.price_test([7, 4, 1], [3, 4, 3], 2)["passed"])
        self.assertTrue(g3.price_test([1, 0], "0.49", 0)["passed"])

    def test_distinct_champions_and_trap(self):
        r = g3.run_gate3()
        c = r["champions"]
        self.assertEqual((c["best_fixed_solve_champion"], c["best_fixed_utility_champion"]),
                         ("A", "B"))
        self.assertTrue(g3.verify_frontier(r["split_champion_frontier"], exhaustive=True))
        trap = r["joint_infeasibility_trap"]
        self.assertTrue(g3.verify_frontier(trap, exhaustive=True))
        self.assertIsNone(trap["witness"])
        for goal, policy in trap["single_margin_witnesses"].items():
            chosen = [b[i] for b, i in zip(trap["block_plans"], policy)]
            conditions = dict(solves=sum(p["extra_solves"] for p in chosen) >= 2,
                              utility=sum(p["net_reward"] for p in chosen) > 0,
                              breadth=sum(p["net_reward"] > 0 for p in chosen) >= 2)
            self.assertEqual([k for k, v in conditions.items() if v], [goal])

    def test_every_frontier_cell_and_parents(self):
        opts = [dict(extra_solves=s, net_reward=F(r, 3)) for s, r in
                ((-1, 5), (1, -4), (0, 1), (2, 2), (1, 0))]
        dp = g3.dp_joint_frontier([opts]*4, 4, 2)
        self.assertTrue(g3.verify_frontier(dp, exhaustive=True))
        self.assertTrue(dp["feasible"])
        broken = deepcopy(dp)
        broken["layers"][2].pop()
        with self.assertRaises(ValueError):
            g3.verify_frontier(broken)
        broken = deepcopy(dp)
        broken["layers"][-1][0]["parent"]["pair"] = [101, 102]
        with self.assertRaises(ValueError):
            g3.verify_frontier(broken)
        broken = deepcopy(dp)
        broken["witness"]["total_paid_gain"] = F(1000)
        with self.assertRaises(ValueError):
            g3.verify_frontier(broken)

    def test_menu_extension(self):
        menus = g3.run_gate3()["menus"]
        for row in menus.values():
            self.assertEqual(row["delta_headroom"], row["delta_oracle"]-row["delta_direct"])
        self.assertGreater(menus["both_increase"]["delta_headroom"], 0)
        self.assertLess(menus["both_decrease"]["delta_headroom"], 0)
        direct = menus["direct_only"]
        self.assertTrue(direct["asymmetric_paid"] > 0 > direct["matched_paid"])

    def test_exact_flip_distance_against_entire_binary_cube(self):
        matrices = [{i: dict(zip("abc", bits[3*i:])) for i in range(2)}
                    for bits in product((0, 1), repeat=6)]
        for direct, oracle in (("ab", "ab"), ("abc", "ab"), ("ab", "bc"), ("a", "bc")):
            def gap(m):
                return (sum(any(row[a] for a in oracle) for row in m.values())
                        - max(sum(row[a] for row in m.values()) for a in direct))
            for k in (0, 1, 2):
                targets = [i for i, m in enumerate(matrices) if gap(m) >= k]
                for i, m in enumerate(matrices):
                    result = g3.cell_flip_distance(m, direct, oracle, k)
                    distance = min(((i ^ j).bit_count() for j in targets), default=None)
                    self.assertEqual(result["distance"], distance)
                    if distance is not None:
                        reconstructed = deepcopy(m)
                        for edit in result["witness"]:
                            reconstructed[edit["client_id"]][edit["action"]] = edit["solved"]
                        self.assertGreaterEqual(gap(reconstructed), k)

    def test_rectangular_uncertainty(self):
        r = g3.run_gate3()["uncertainty"]
        self.assertEqual(len(r["corners"]), 16)
        self.assertEqual(max(r["corners"]), r["rectangular"]["bound"])
        self.assertLess(r["coupled_max"], r["rectangular"]["bound"])
        one = {"i": {"x": ("-3/2", 4)}}
        self.assertEqual(g3.rectangular_bound(one, ["x"], [{"i": "x"}])["bound"], 0)
        with self.assertRaises(ValueError):
            g3.rectangular_bound({"i": {"x": (3, 0)}}, ["x"], [{"i": "x"}])

    def test_dag_savings(self):
        r = g3.run_gate3()
        a, b = r["last_route_success"], r["mandatory_failed_check"]
        self.assertEqual(a["invoice"], a["special_bound"])
        self.assertEqual(a["invoice"], 22)
        self.assertIsNone(b["special_bound"])
        self.assertEqual(b["general_bound"], b["invoice"])
        self.assertGreater(b["invoice"], b["proposed_value"])


class ControlChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = controls.run_controls()

    def test_each_gate_fails_alone(self):
        for index, expected in enumerate((V.AFFORDABLE_DIRECT_SUBSTITUTE, V.IMPOSSIBLE,
                                          V.AFFORDABLE_DIRECT_SUBSTITUTE), 1):
            row = self.cases[f"fail_gate{index}_only"]
            self.assertEqual(row["certificate"].verdict, expected)
            self.assertEqual([g for g, v in row["gates"].items() if v != V.PASSING_WITNESS],
                             ["I"*index])
        self.assertGreater(self.cases["fail_gate2_only"]["proof"]["floor"], controls.CAP)
        self.assertEqual(self.cases["fail_gate3_only"]["economics"]["totals"]["total_paid_gain"], 0)

    def test_positive_policy_execution(self):
        c = self.cases["positive_passing_witness"]
        self.assertEqual(set(c["gates"].values()), {V.PASSING_WITNESS})
        self.assertEqual(c["proof"]["proof_cost"], c["proof"]["floor"])
        self.assertGreater(c["proof"]["cap_slack_at_floor"], 0)
        e = c["economics"]
        self.assertTrue(g3.verify_frontier(e["frontier"], exhaustive=True))
        self.assertEqual(len(e["execution"]), 24)
        for row in e["execution"]:
            selector, probe = row["transcript"]
            self.assertEqual(selector[1], probe[1])
            self.assertEqual(row["prediction"], probe[2])
            self.assertEqual(row["chronological_refit"], row["target_for_verification"])
            self.assertEqual(row["bill"], 7)
        self.assertEqual(sum(r["paid_reward"] for r in e["execution"])-6*(3*20-4*6), 96)
        self.assertEqual(e["totals"]["positive_blocks"], 6)
        self.assertEqual(e["totals"]["extra_solves"], 6)
        self.assertEqual(c["information"]["final_update_gain"], 0)

    def test_insufficient_evidence(self):
        c = self.cases["inconclusive_control"]
        self.assertEqual(c["verdict"], V.INSUFFICIENT_EVIDENCE)
        self.assertIsNone(c["proof"]["proof_cost"])
        self.assertLess(c["proof"]["floor"], controls.CAP)
        lo, hi = c["interval"]["paid_gain_range"]
        self.assertTrue(lo < 0 < hi)


class AdapterChecks(unittest.TestCase):
    def setUp(self):
        self.table = adapter.load_table(EXAMPLE)

    def test_ceiling_and_action_asymmetry(self):
        r = adapter.audit_table(self.table)
        self.assertTrue(r["matched_menus"])
        self.assertEqual(r["best_fixed_solve_champion"], "steady")
        self.assertEqual(r["best_fixed_utility_champion"], "quick")
        self.assertEqual(r["per_client"]["frontier"]["witness"]["total_paid_gain"], F(33, 2))
        self.assertEqual(r["certificate"].verdict, V.PASSING_WITNESS)
        self.table["direct_actions"].remove("quick")
        self.assertFalse(adapter.audit_table(self.table)["matched_menus"])
        self.table["prefix_price_per_block"] = "1000"
        self.assertEqual(adapter.audit_table(self.table)["certificate"].verdict,
                         V.AFFORDABLE_DIRECT_SUBSTITUTE)

    def test_impossible_margins_and_direct_substitution(self):
        for settings, expected, gain in (
            (dict(min_extra_solves=2), V.IMPOSSIBLE, F(33, 2)),
            (dict(min_positive_blocks=2), V.IMPOSSIBLE, F(33, 2)),
            (dict(prefix_price_per_block="69/8"), V.AFFORDABLE_DIRECT_SUBSTITUTE, 0),
            (dict(prefix_price_per_block=1000), V.AFFORDABLE_DIRECT_SUBSTITUTE, -F(7931, 4)),
        ):
            with self.subTest(settings=settings):
                table = dict(deepcopy(self.table), **settings)
                report = adapter.audit_table(table)
                cert = report["certificate"]
                self.assertEqual(cert.verdict, expected)
                self.assertEqual(report["per_client"]["max_extra_solves"], 1)
                self.assertEqual(report["per_client"]["price_test"]["total_paid_gain"], gain)
                if expected == V.AFFORDABLE_DIRECT_SUBSTITUTE:
                    witness = cert.witness_or_obstruction["direct_substitute"]
                    self.assertEqual((witness["action"], witness["solves"], witness["utility"],
                                      witness["max_router_paid_gain"]),
                                     ("quick", 3, F(117, 10), gain))
                for row in table["rows"]:
                    row.update(work_lo=row["work"], work_hi=row["work"])
                self.assertEqual(adapter.audit_table(table)["certificate"].verdict, expected)

    def test_unique_champion_breadth_with_intervals(self):
        self.table["min_positive_blocks"] = 2
        for row in self.table["rows"]:
            if row["action"] == "steady":
                row["work"] = 2
        point = adapter.audit_table(self.table)
        self.assertEqual(point["best_fixed_utility_champion"], "steady")
        self.assertEqual(point["per_client"]["price_test"]["block_net"], [F(26, 5), 10])
        self.assertEqual(point["certificate"].verdict, V.PASSING_WITNESS)
        for row in self.table["rows"]:
            row.update(work_lo=row["work"], work_hi=row["work"])
        for high in (2, 3):
            # Even at the high endpoint, steady remains the unique champion.
            self.table["rows"][0]["work_hi"] = high
            report = adapter.audit_table(self.table)
            interval = report["rectangular_interval"]
            self.assertEqual(interval["is_degenerate"], high == 2)
            self.assertFalse(interval["conservative_all_comparator_breadth_guaranteed"])
            self.assertEqual(report["certificate"].verdict, V.PASSING_WITNESS)

    def test_interval_endpoints_and_breadth(self):
        self.table["min_positive_blocks"] = 2
        row = self.table["rows"][0]
        # quick always wins over [1, 3], leaving no paid gain in the east.
        row.update(work_lo=1, work_hi=3)
        result = adapter.audit_table(self.table)
        self.assertGreater(result["rectangular_interval"]["optimistic_paid_gain"], 0)
        self.assertEqual(result["certificate"].verdict, V.IMPOSSIBLE)
        # At zero work steady takes the lead, making both blocks positive.
        row["work_lo"] = 0
        self.assertEqual(adapter.audit_table(self.table)["certificate"].verdict,
                         V.INSUFFICIENT_EVIDENCE)
        row["work"] = 0
        row.pop("work_lo")
        row.pop("work_hi")
        self.assertEqual(adapter.audit_table(self.table)["certificate"].verdict, V.PASSING_WITNESS)

    def test_small_block_compression_preserves_all_cells(self):
        matrix = {"1": {"a": (0, -2), "b": (1, 2), "c": (1, 1)},
                  "2": {"a": (1, 3), "b": (1, 2), "c": (0, -2)},
                  "3": {"a": (1, 1), "b": (0, -2), "c": (1, 4)}}
        for price in range(-3, 8):
            choices = adapter._client_options(matrix, list(matrix), "abc", 0, price)
            brute = {}
            for policy in product("abc", repeat=3):
                solves, rewards = zip(*(row[a] for row, a in zip(matrix.values(), policy)))
                net = sum(rewards)-price
                key = (sum(solves), net > 0)
                brute[key] = max(net, brute.get(key, net))
            self.assertEqual(brute, {(p["extra_solves"], p["net_reward"] > 0): p["net_reward"]
                                     for p in choices})

    def test_verify_exported_frontier(self):
        for price in (0, 1000):
            self.table["prefix_price_per_block"] = price
            r = json.loads(canonical_json_bytes(adapter.audit_table(self.table)))
            dp = r["certificate"]["witness_or_obstruction"]["frontier"]
            self.assertEqual(dp["feasible"], price == 0)
            self.assertTrue(g3.verify_frontier(dp, exhaustive=True))
            dp["layers"][1][0]["reward"]["exact"] = "10000/1"
            with self.assertRaises(ValueError):
                g3.verify_frontier(dp)

    def test_intervals_and_ties(self):
        self.table["rows"][0].update(work_lo="1/3", work_hi=3)
        r = adapter.audit_table(self.table)
        self.assertGreater(r["rectangular_interval"]["optimistic_paid_gain"], 0)
        self.assertTrue(r["rectangular_interval"]["point_witness_guaranteed"])
        self.assertEqual(r["certificate"].verdict, V.PASSING_WITNESS)
        for row in self.table["rows"]:
            if row["action"] == "steady" and row["solved"]:
                row.update(work_lo=0, work_hi=3)
        self.table["prefix_price_per_block"] = 5
        r = adapter.audit_table(self.table)
        self.assertTrue(r["per_client"]["frontier"]["feasible"])
        self.assertEqual(r["certificate"].verdict, V.INSUFFICIENT_EVIDENCE)
        self.table["prefix_price_per_block"] = 1000
        self.assertEqual(adapter.audit_table(self.table)["certificate"].verdict,
                         V.AFFORDABLE_DIRECT_SUBSTITUTE)
        self.table["tie_order"].reverse()
        for row in self.table["rows"]:
            row.update(solved=True, work=1, work_lo=1, work_hi=1)
        self.assertEqual(adapter.audit_table(self.table)["best_fixed_utility_champion"], "specialist")

    def test_numeric_ids_and_json_validation(self):
        for row in self.table["rows"]:
            row["client_id"] = ["e1", "e2", "e3", "w1", "w2"].index(row["client_id"])
        self.assertTrue(adapter.audit_table(self.table)["per_client"]["frontier"]["feasible"])
        self.table["rows"][0]["client_id"] = "0"
        with self.assertRaises(ValueError):
            adapter.audit_table(self.table)
        for malformed in ('{"a":0,"a":1}', '{"a":NaN}', '{"a":Infinity}'):
            with self.assertRaises(ValueError):
                adapter._parse(malformed)

    def test_invalid_tables(self):
        for field, value in (("work", -1), ("solved", "False"), ("work", True),
                             ("work_lo", 2), ("block_id", "other"), ("work", "3.0001")):
            t = deepcopy(self.table)
            t["rows"][0][field] = value
            with self.assertRaises(ValueError):
                adapter.audit_table(t)
        for t in (dict(self.table, tie_order=["steady"]*3),
                  dict(self.table, rows=self.table["rows"][:-1]),
                  dict(self.table, rows=self.table["rows"]*2),
                  dict(self.table, prefix_price_per_block={"east": 2})):
            with self.assertRaises(ValueError):
                adapter.audit_table(t)

    def test_csv_matches_json(self):
        settings = {k: json.dumps(v) if isinstance(v, (list, dict)) else v
                    for k, v in self.table.items() if k != "rows"}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"table.csv"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=[*settings, *self.table["rows"][0]])
                writer.writeheader()
                writer.writerows(dict(row, **settings) for row in self.table["rows"])
            self.assertEqual(adapter.audit_table(self.table), adapter.audit_table(adapter.load_table(path)))


class ReplayChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.replay = jssp.run_jssp_replay()

    def test_pinned_reconstruction(self):
        base = PACKAGE/"data/jssp_pilot_v1"
        for name, pin in jssp.PINS.items():
            self.assertEqual(hashlib.sha256((base/name).read_bytes()).hexdigest(), pin)
        summary = json.loads((base/"summary.json").read_bytes())
        r = self.replay
        self.assertEqual(r["budgets"], summary["budgets"])
        self.assertEqual(r["mode"], "TRACE_REPLAY_ONLY")
        self.assertEqual(r["jssp_rerun_retune_resize_or_learner"], "DENIED")
        self.assertEqual([r[k] for k in ("roots", "attempts", "solved", "misses", "errors",
                                         "operations", "job_precedences", "machine_constraints",
                                         "distinct_root_schedule_pairs", "fixed_block_records",
                                         "oracle_block_records", "block_records")],
                         [96, 960, 586, 374, 0, 175800, 164080, 167010, 227, 120, 48, 168])
        self.assertEqual(len(r["failed_gates"]), 12)
        for cap, counts in (("2.0", (55, 47, 56, 65, 69)), ("2.5", (55, 49, 56, 65, 69))):
            result = r["budgets"][cap]
            self.assertEqual(tuple(result["policies"][a]["solved"] for a in jssp.POLICIES), counts)
            self.assertEqual(result[jssp.BC]["solved_gain"], 0)
            self.assertEqual(result[jssp.BC]["positive_blocks"], 0)

    def test_corrected_menu_table(self):
        expected = {
            "4/4": [(68, 65, 3, "-0.013238", 3), (68, 65, 3, "-0.013705", 3)],
            "5/4": [(70, 65, 5, "0.019276", 5), (71, 65, 6, "0.031353", 5)],
            "5/5": [(70, 69, 1, "-0.041245", 2), (71, 69, 2, "-0.028286", 2)],
        }
        for menu, cases in expected.items():
            for cap, case in zip(("2.0", "2.5"), cases):
                r = self.replay["menu_table"][menu][cap]
                self.assertEqual((r["oracle_solves"], r["fixed_solves"], r["solved_gain"],
                                  format(r["gain_U"]["rounded"], ".6f"), r["positive_blocks"]), case)
                self.assertEqual(r["asymmetric"], menu == "5/4")
        self.assertEqual(self.replay["menu_table"]["5/5"]["2.0"]["gain_U"]["exact"], "-263969/6400000")
        self.assertEqual(self.replay["menu_table"]["5/5"]["2.5"]["gain_U"]["exact"], "-4525739/160000000")

    def test_price_and_flip_witnesses(self):
        for cap, mean, sixth, bc, edits in (("2.0", "0.680155", "0.024579", "0.037898", 4),
                                            ("2.5", "1.36856525", "0.020431", "0.041590", 3)):
            r = self.replay["price_ceilings"][cap]
            self.assertEqual([F(r[k]["exact"]) for k in ("mean_s", "sixth_largest_s", "block_constant_max_s")],
                             list(map(F, (mean, sixth, bc))))
            flips = self.replay["cell_flips"][cap]
            self.assertEqual(flips["distance"], edits)
            self.assertEqual(len({w["root_index"] for w in flips["witness"]}), edits)
            self.assertTrue(all(w["action"] == "cpsat_mwkr_hint" for w in flips["witness"]))
            self.assertLess(flips["hint_count_after"], flips["champion_solves"])
            self.assertEqual(self.replay["menu_table"]["5/5"][cap]["solved_gain"]+edits, 5)

    def test_generic_algorithms_on_frozen_cells(self):
        # Convert historical clock measurements once to the pilot's integer
        # nanosecond convention. The generic adapter has no pilot-specific logic.
        attempts = [json.loads(line, parse_float=F) for line in
                    (PACKAGE/"data/jssp_pilot_v1/attempts.jsonl").read_bytes().splitlines()]
        menu = list(jssp.POLICIES)
        for cap in ("2.0", "2.5"):
            c = int(F(cap)*10**9)
            rows = [dict(client_id=r["root_index"], block_id=r["block_id"], action=r["policy_name"],
                         solved=r["solved"], work=round(r["effective_cpu_s"]*10**9))
                    for r in attempts if r["cpu_cap_s"] == F(cap)]
            result = adapter.audit_table(dict(
                claim_id="trace-cross-check", cap=c, reward_per_solve=2*c, prefix_price_per_block=c,
                min_extra_solves=5, min_positive_blocks=6, direct_actions=menu, oracle_actions=menu,
                tie_order=menu, rows=rows))
            official_pc = next(cert for cert in self.replay["certificates"]
                               if cert.claim_id == f"jssp_v1_{jssp.PC}_{cap}")
            self.assertEqual(result["certificate"].verdict, V.IMPOSSIBLE)
            self.assertEqual(result["certificate"].verdict, official_pc.verdict)
            self.assertEqual(result["per_client"]["max_extra_solves"], {"2.0": 1, "2.5": 2}[cap])
            self.assertTrue(all(w["solved"] and w["action"] == menu[1]
                                for w in result["cell_flips"]["witness"]))
            self.assertEqual(result["cell_flips"]["distance"], self.replay["cell_flips"][cap]["distance"])
            for key, official in (("per_client", jssp.PC), ("block_constant", jssp.BC)):
                dp = result[key]["frontier"]
                self.assertFalse(dp["feasible"])
                expected = self.replay["budgets"][cap][official]
                self.assertEqual(result[key]["max_solves"], expected["solved"])
                self.assertEqual(result[key]["price_test"]["total_paid_gain"]/(2*c*96),
                                 F(expected["gain_U_exact"]))

    def test_corruptions_and_tie(self):
        r = jssp.run_jssp_corruption_controls()
        self.assertEqual(set(r), {"instance_identity", "rotation_order", "machine_overlap",
                                  "effective_cpu", "over_cap_solve", "missing_attempt", "prefix_price",
                                  "duplicate_cell", "rss_envelope", "horizon", "forged_solve", "utility_tie"})
        self.assertEqual(sum(x["status"] == "REJECTED" for x in r.values()), 11)
        self.assertEqual(r["utility_tie"]["status"], "ACCEPTED")
        self.assertEqual(r["utility_tie"]["selected"], "cpsat_default")


class PlanningChecks(unittest.TestCase):
    def test_planning_algebra(self):
        r = planning.run_planning_appendix()
        self.assertEqual(r["evidence_layer"], L.SCENARIO_ALGEBRA)
        self.assertEqual(r["q1_live_screens"], "HOLD_EXCLUDED_FROM_PAPER")
        self.assertIs(r["empirical_supply_or_power_implied"], False)
        self.assertEqual((r["minimum_per_arena"], r["minimum_total"]), (29, 58))
        self.assertTrue(r["sign_tail_10"] <= F(1, 20) < r["sign_tail_9"])
        self.assertEqual(r["count_only_10dp"], "0.8578362673")
        self.assertEqual(r["combined_10dp"], "0.7025786510")
        self.assertEqual(round(r["combined"]*10**8), 70257865)
        self.assertEqual(r["combined"], planning.tail(32, 29, "0.95")**2 *
                         planning.tail(13, 10, "0.95")**28 * F(19, 20)**2 * F(99, 100))

    def test_synthetic_chronology(self):
        r = planning.run_planning_appendix()["synthetic_allocation"]
        clean = r["clean"]
        self.assertTrue(clean["accepted"])
        self.assertEqual((clean["classes"], clean["positions"]), (29, 850))
        self.assertEqual([x["stage"] for x in clean["stage_trace"]], list(range(10)))
        self.assertEqual(r["chronological_conflict"]["violations"], ["U2 has an unavailable predecessor"])
        self.assertEqual(r["dormant_eval_prior_exposure"]["violations"], ["Eval/1 has prior class exposure"])
        self.assertEqual(sum(x["accepted"] for x in r.values()), 1)
        with self.assertRaises(ValueError):
            planning.replay_synthetic_allocation("real_roster")


class CommandChecks(unittest.TestCase):
    def test_sibling_discovery_and_failure(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(cli, "DATA", Path(tmp)):
            with self.assertRaisesRegex(cli.ArchiveAuditError, "MISSING_ARCHIVE"):
                cli.mcfg_diagnostics_replay()
            self.assertEqual(cli.mcfg_diagnostics_replay(allow_missing=True),
                             dict(status="DEV_UNBUNDLED", verified=False, reason="MISSING_ARCHIVE"))
        with patch("exit2_audit_toolkit.mcfg_archive_audit.import_module") as load:
            load.side_effect = ModuleNotFoundError(name="exit2_audit_toolkit.mcfg_diagnostics")
            with self.assertRaisesRegex(cli.ArchiveAuditError, "MISSING_VERIFIER"):
                cli.mcfg_diagnostics_replay()
            self.assertFalse(cli.mcfg_diagnostics_replay(allow_missing=True)["verified"])
            load.side_effect = ModuleNotFoundError(name="other_dependency")
            with self.assertRaisesRegex(cli.ArchiveAuditError, "VERIFIER_IMPORT_FAILED"):
                cli.mcfg_diagnostics_replay(allow_missing=True)

    def test_direct_directory_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)/"result.json"
            subprocess.run([sys.executable, *FLAGS, str(PACKAGE), "audit-table", "--input",
                            str(EXAMPLE), "--out", str(dest)], cwd=tmp, check=True, timeout=10)
            self.assertEqual(dest.read_bytes(), canonical_json_bytes(adapter.audit_table(adapter.load_table(EXAMPLE))))

    def test_exact_cap_beyond_float_range(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, dest = Path(tmp)/"table.json", Path(tmp)/"result.json"
            table = json.loads(EXAMPLE.read_bytes())
            table["cap"] = "1e309"
            source.write_text(json.dumps(table), encoding="utf-8")
            expected = canonical_json_bytes(adapter.audit_table(adapter.load_table(source)))
            self.assertEqual(json.loads(expected)["claim"]["thresholds"]["cap"],
                             {"exact": f"{10**309}/1", "rounded": None, "rounded_overflow": True})
            subprocess.run([sys.executable, *FLAGS, str(PACKAGE), "audit-table", "--input",
                            str(source), "--out", str(dest)], cwd=tmp, check=True, timeout=10)
            self.assertEqual(dest.read_bytes(), expected)

    def test_table_overflow_reports_cli_input_error(self):
        with tempfile.TemporaryDirectory() as tmp, patch("sys.stderr") as stderr:
            dest = Path(tmp)/"result.json"
            with patch.object(cli, "audit_table", side_effect=OverflowError("quantity too large")):
                with self.assertRaises(SystemExit) as error:
                    cli.main(["audit-table", "--input", str(EXAMPLE), "--out", str(dest)])
            self.assertEqual(error.exception.code, 2)
            self.assertIn("invalid reward table", stderr.write.call_args.args[0])
            self.assertFalse(dest.exists())

    def test_two_clean_isolated_exports(self):
        # -I ignores cwd and PYTHONPATH. Copy the package straight into a
        # fresh no-pip interpreter's purelib in each independent export.
        with tempfile.TemporaryDirectory() as left, tempfile.TemporaryDirectory() as right:
            first = clean_export_run(Path(left))
            second = clean_export_run(Path(right))
            for name in first:
                self.assertEqual(first[name], second[name], name)


def clean_export_run(root):
    venv.EnvBuilder(with_pip=False).create(root)
    python = root / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python3")
    library = Path(subprocess.check_output(
        [str(python), *FLAGS, "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
        cwd=root, text=True).strip())
    assert library.is_relative_to(root)
    export = library / PACKAGE.name
    shutil.copytree(PACKAGE, export, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"))
    assert not any(p.name in {".git", "workflow", "hegel_dual"} for p in root.rglob("*"))
    command = [str(python), *FLAGS, "-m", PACKAGE.name]
    out = root/"results"
    start = time.perf_counter()
    receipt = subprocess.check_output([*command, "run", "--out", str(out)], cwd=root, timeout=60)
    elapsed = time.perf_counter()-start
    assert elapsed < 60
    host = json.loads((out/"host_metadata.json").read_bytes())
    assert set(host) == {"python_version", "platform", "timestamp_utc", "wall_seconds"}
    assert 0 < host["wall_seconds"] <= elapsed
    ledger = json.loads(receipt)
    assert ledger == json.loads((out/"deterministic_sha256.json").read_bytes())
    combined = ledger.pop("combined_sha256")
    assert combined == hashlib.sha256(canonical_json_bytes(ledger)).hexdigest()
    assert set(ledger) == {"audit_report.json", "certificates.json"}
    files = {name: (out/name).read_bytes() for name in [*ledger, "deterministic_sha256.json"]}
    for name, digest in ledger.items():
        assert hashlib.sha256(files[name]).hexdigest() == digest
        assert files[name] == canonical_json_bytes(json.loads(files[name]))
        assert str(root).encode() not in files[name]
    report = json.loads(files["audit_report.json"])
    assert {"gate1", "gate2", "gate3", "controls", "generic_adapter_example", "jssp_trace_replay",
            "jssp_corruption_controls", "planning_appendix", "mcfg_diagnostics_replay"} <= report.keys()
    assert "host_metadata" not in report
    diagnostics = report["mcfg_diagnostics_replay"]
    assert diagnostics["stored_report_matches"] and diagnostics["verified"]
    assert diagnostics["cases_checked"] == diagnostics["mandatory_records_checked"] == 207
    assert len(diagnostics["pinned_receipts"]) == 5
    assert len(diagnostics["dispatcher_replay_ids"]) == 16
    assert {"mod2-A", "mod2-B", "hard_c40-G1"} <= set(diagnostics["dispatcher_replay_ids"])
    assert diagnostics["audit_mutation_controls"] == dict.fromkeys((
        "repriced_inspection_hard_c40_G1", "repriced_inspection_mod2_A", "repriced_search_mod2_A",
        "repriced_construction_mod2_A", "forged_invalid_certificate_mod2_B",
        "missing_or_conflicting_bundle"), True)
    boundary = diagnostics["metering_epistemic_boundary"]
    assert "BlindMCFGTarget" in boundary["blind_input_boundary"]
    assert boundary["counterfactual_validation_bill"] == {
        "mod2-A": {"extra_units": 12927, "total_units": 62845}, "credited_primaries_above_50000": 12}
    certs = json.loads(files["certificates.json"])
    assert len(certs) == len({c["claim_id"] for c in certs}) >= 23
    assert {c["verdict"] for c in certs} == set(V)
    assert all(c["conditional_verdicts_by_assumption_set"]["declared"] == c["verdict"] for c in certs)
    dest = root/"example.json"
    subprocess.run([*command, "audit-table", "--input", str(export/"data/examples"/EXAMPLE.name),
                    "--out", str(dest)], cwd=root, check=True, timeout=10)
    assert json.loads(dest.read_bytes()) == report["generic_adapter_example"]
    assert not list(export.rglob("*.pyc"))
    print("Clean isolated run", round(elapsed, 3), "seconds", receipt.decode().strip(),
          "ledger file", hashlib.sha256(files["deterministic_sha256.json"]).hexdigest())
    return files


if __name__ == "__main__":
    unittest.main()

