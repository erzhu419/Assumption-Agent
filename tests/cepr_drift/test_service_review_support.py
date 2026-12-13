import unittest
from itertools import product,permutations
from cepr_drift.service_review_support import witness,capacity


def satisfies(rows, symbols):
    def apply(row):
        return tuple(tuple(symbols.get(j) for j in pair) for pair in row)
    a,b,c,d=map(apply,rows)
    return (a[0]==b[0] and c[0]==d[0] and a[0]!=c[0] and a[1]!=b[1]
            and a[2]==b[2] and c[1]==d[1] and c[2]!=d[2])


class SupportTests(unittest.TestCase):
    def test_three_symbols_and_reused_receipts(self):
        def pair(x):return (x,None)
        # The three required inequalities form a triangle.
        rows=[tuple(map(pair,r)) for r in ('abx','acx','bxa','bxc')]
        rows=[tuple(tuple(None if j=='x' else j for j in p) for p in r) for r in rows]
        self.assertEqual(set(witness(*rows).values()),{-1,0,1})
        for r in permutations(rows):
            ok=any(satisfies(r,dict(zip('abc',v))) for v in product([-1,0,1],repeat=3))
            proof=witness(*r)
            self.assertEqual(proof is not None,ok)
            if ok:self.assertTrue(satisfies(r,proof))

    def test_duplicates_and_holes(self):
        z=(None,None)
        x=('x',None)
        rows=[(z,z,z),(z,x,z),(x,z,x),(x,z,z)]
        self.assertEqual(capacity(dict(enumerate(rows)))['combinations'],1)
        self.assertEqual(capacity(dict(enumerate(rows+rows)))['combinations'],16)
        self.assertIsNone(witness(rows[0],rows[2],rows[1],rows[3]))
        self.assertEqual(capacity({})['combinations'],0)
        with self.assertRaises(ValueError):
            capacity({0:(z,(True,None),x)})
