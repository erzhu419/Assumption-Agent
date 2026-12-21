from hegel_contingency.prefix_audit import assess, audit
import json
import tempfile
import unittest


def shot(**kw):
    return dict({"label": "target", "start": 0, "event": [5.5, 5.5],
                 "clock": [[0, 6, 1, 1]], "clean_to_event": True,
                 "pts": [i / 10 for i in range(61)]}, **kw)


class PrefixAuditTests(unittest.TestCase):
    def test_exact_stamps_and_suffix(self):
        a = assess(shot())["4"]
        self.assertEqual(a["indices"], list(range(16)))
        self.assertEqual(a, assess(shot(pts=shot()["pts"][:16]))["4"])

    def test_duration_threshold(self):
        x = assess(shot(event=[3.5, 3.5]))
        self.assertEqual(x["2"]["status"], "grid_ok")
        self.assertEqual(x["3"]["status"], "too_short")

    def test_clock_and_edit(self):
        self.assertEqual(assess(shot(clock=None))["2"]["status"], "ordinal_only")
        self.assertEqual(assess(shot(clean_to_event=False))["2"]["status"], "unverified_shot")
        self.assertEqual(assess(shot(event=[5.49, 5.51]))["4"]["status"], "duration_uncertain")
        self.assertEqual(assess(shot(clock=[[0,6,.8,1.2]]))["2"]["status"], "grid_unverified")

    def test_missing_frame(self):
        pts = shot()["pts"]
        del pts[4]
        self.assertEqual(assess(shot(pts=pts))["4"]["status"], "grid_unverified")

    def test_physical_seconds_per_media_second(self):
        x = assess(shot(event=[4.4,4.4], clock=[[0,6,1.25,1.25]], pts=[i*.08 for i in range(56)]))
        self.assertEqual(x["4"]["status"], "grid_ok")
        y = assess(shot(clock=[[0,2,.5,.5],[2,6,1,1]]))
        self.assertAlmostEqual(y["3"]["seconds_min"], 4.5)
        self.assertEqual(y["4"]["status"], "too_short")

    def test_invalid(self):
        for row in (shot(clock=[[0,2,1,1],[2.1,6,1,1]]), shot(pts=[2,2]), shot(start=-1)):
            with self.assertRaises(ValueError):
                assess(row)

    def test_denominator(self):
        with tempfile.NamedTemporaryFile() as f:
            rows = [shot(record_id="a", priority=True), dict(record_id="b", label="unknown", priority=False)]
            for r in rows:
                f.write((json.dumps(r)+"\n").encode())
            f.flush()
            self.assertEqual(audit(f.name, expected=2, priority=1)["horizon_counts"]["all"]["2"]["unknown"],1)
            with self.assertRaises(ValueError):
                audit(f.name, expected=3)
            f.write((json.dumps(rows[0])+"\n").encode())
            f.flush()
            with self.assertRaises(ValueError):
                audit(f.name)
