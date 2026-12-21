from dataclasses import replace
import unittest
from hegel_contingency.risk_sets import Window, pools


case = Window("c", "r0", "dev", "bilibili", "frontwide", "era2", "validated",
              ("early","late","middle"), ("queue","left","low_ttc"), 3, 4., "target", True)
control = replace(case, window_id="u",root="r1",outcome="quiet")


class RiskSetsTests(unittest.TestCase):
    def test_comparison(self):
        alt = replace(control, window_id="v", context=("queue","right","low_ttc"))
        a = pools([case,control,alt])["c"]
        self.assertEqual(a["n1"], ("u","v"))
        self.assertEqual(a["n2"], ("u",))

    def test_drop(self):
        for changes in ({"split":"held"}, {"position":("late","late","middle")},
                        {"source":"nexar"}, {"followup":3.49}, {"outcome":"near_miss"},
                        {"root":"r0"}, {"history_ok":False}):
            self.assertEqual(pools([case,replace(control,**changes)])["c"]["n1"], ())

    def test_components(self):
        with self.assertRaises(ValueError):
            pools([case,replace(control, root="r0",split="test")])
        with self.assertRaises(ValueError):
            pools([case,case])
        self.assertFalse(pools([replace(case,followup=3.), control])["c"]["eligible"])
