"""Checks spanning the bank, conflict projection and online proposal boundary."""
from dataclasses import asdict, replace
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import Mock, patch

from hegel_contingency import continuation_bank as bank
from hegel_contingency.conflict import detect_joint_conflict
from hegel_contingency.tree_proposer import SchemeAProposer
from hegel_contingency.tree_revision import ResidualClass, diagnose_leaf_residuals
from hegel_contingency.tree_schema import EMPTY_TREE, tree_digest


class ContinuationBindingTests(unittest.TestCase):
    def test_provenance_and_incumbent_stay_out_of_observable_predicates(self):
        record = bank.ContinuationRecord("w", "r", 0, "a" * 64, "PASS", bank.INFEASIBLE)
        fields = dict(group_key="leaf", regime="N", target_loss=.5, heavy=1)
        predicate = Mock(return_value={})
        for change in (dict(regimes=["T"]), dict(regime="T"), dict(partition="confirmation"),
                       dict(current_loss=1.)):
            with self.assertRaises(ValueError):
                bank.build_conflict_worlds_from_continuations([record], {"w": dict(fields, **change)}, predicate)
        predicate.assert_not_called()
        world, = bank.build_conflict_worlds_from_continuations([record], {"w": fields}, predicate)
        predicate.assert_called_once_with({"heavy": 1})
        self.assertEqual((world.current_loss, world.to_revision_world().target_loss), (.5, .5))

    def test_explicit_unknown_survives_projection_and_a_narrower_universe(self):
        unknown = "PURE_LAT_AWAY_EARLY"
        records = {p: bank.ContinuationRecord("w", "r", 0, "a" * 64, p,
                                              bank.UNTESTED if p == unknown else bank.INFEASIBLE)
                   for p in bank.CONTINUATION_BANK_V2}
        world = bank.ContinuationWorld("w", "r", 0, "a" * 64, "leaf", {}, records, regime="R")
        for row in (world, world.to_conflict_world(), world.to_revision_world()):
            for universe in (None, frozenset(bank.CONTINUATION_BANK_V1)):
                conflict = detect_joint_conflict([row], policy_universe=universe)
                self.assertEqual(conflict.conflict_status, "INCOMPLETE_EVIDENCE")
                self.assertEqual(conflict.untested_policies, {unknown})
                diagnosis = diagnose_leaf_residuals("", [row], policy_universe=universe)
                self.assertEqual(diagnosis.conflict, conflict)
                self.assertEqual(diagnosis.regimes, ("R",))
                self.assertIsNone(diagnosis.residual_class)
        mislabeled = replace(diagnosis, residual_class=ResidualClass.CLASS_A_REPLACE,
                             witness_world_ids=("w",), evidence_digest="")
        with self.assertRaisesRegex(ValueError, "incomplete continuation evidence"):
            SchemeAProposer().propose(EMPTY_TREE, witnesses=[mislabeled],
                                      allowed_evidence={mislabeled.evidence_digest})

    def test_stale_or_sealed_bank_cannot_supply_a_measured_action(self):
        script = Path(__file__).resolve().parents[2] / "scripts/hegel_contingency/run_v4_online_hegel_loop.py"
        with patch.object(sys, "path", sys.path.copy()):
            loop = runpy.run_path(str(script))
        tree = dict(EMPTY_TREE, library_version="v2")

        def evidence(arms):
            rows = []
            for i, arm in enumerate(arms):
                records = [bank.ContinuationRecord(str(i), str(i), 0, "a" * 64, p, bank.FEASIBLE, 0., True)
                           if p == arm else bank.ContinuationRecord(str(i), str(i), 0, "a" * 64, p, bank.INFEASIBLE)
                           for p in bank.CONTINUATION_BANK_V2]
                rows.append(dict(group_key=(tree_digest(tree), ""), world_id=str(i),
                                 partition="discover", regime="E", library_version="v2",
                                 snapshot={"heavy": i}, current_loss=1., records=list(map(asdict, records))))
            return rows

        arms = ("PASS", "PURE_LAT_AWAY_EARLY")
        rows = evidence(arms)
        witness = loop["_diagnose_group"]("", rows, "v2")
        self.assertEqual(witness.residual_class, "CLASS_B_SPLIT")
        # Swapping actions preserves the world IDs, split and aggregate conflict.
        swapped = evidence(reversed(arms))
        self.assertEqual(loop["_diagnose_group"]("", swapped, "v2").conflict, witness.conflict)
        backend = Mock()
        proposer = SchemeAProposer(backend)
        for changed in (swapped, [dict(rows[0], partition="confirmation"), rows[1]],
                        [rows[0], dict(rows[1], regimes=["T"])],
                        [rows[0], dict(rows[1], regime="T")],
                        [rows[0], dict(rows[1], records=rows[1]["records"][:-1])]):
            with self.assertRaisesRegex(ValueError, "unbound"):
                loop["_propose"](proposer, tree, [witness], changed, "v2")
        backend.assert_not_called()
        self.assertEqual(proposer.total_patches, 0)
