from dataclasses import replace
from hashlib import sha256
import unittest
from hegel_contingency.seal import PARTS, PolicySeal


class SealTests(unittest.TestCase):
    def test_frozen_handoff(self):
        parts = {k: sha256(k.encode()).hexdigest() for k in PARTS}
        a = PolicySeal("S", "a"*40, tuple(parts.items()))
        self.assertEqual(a.digest(), replace(a, components=tuple(reversed(a.components))).digest())
        self.assertNotEqual(a.digest(), replace(a, track="P").digest())
        parts["recovery"] = "b"*64
        self.assertNotEqual(a.digest(), replace(a,components=tuple(parts.items())).digest())
        with self.assertRaises(ValueError):
            replace(a,components=a.components[:-1])
        with self.assertRaises(ValueError):
            replace(a,components=a.components+a.components[:1])
