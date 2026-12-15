"""Check the strict halfspaces of the two-coordinate feasibility diagnostic."""
from fractions import Fraction as F
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from utility import interval,search


def p(x,y):
    return F(x),F(y)


class UtilityTests(unittest.TestCase):
    def test_strict_ties(self):
        self.assertIsNone(interval([p(1,0),p(0,1)],[p('0.5','0.5')]))
        self.assertIsNone(interval([p(1,1)],[p(1,1)]))

    def test_disjoint_individual_axes(self):
        z=search([p(0,0),p(1,-2),p(-2,1)],[True,False,False],[False,True,True])
        self.assertEqual(z["monotone_missed"],0)
        self.assertEqual(z["linear_missed"],1)
        self.assertIsNone(z["both"])
        self.assertTrue(z["single"][0]["high_valid"])
        self.assertTrue(z["single"][1]["low_valid"])

    def test_midpoint(self):
        z=interval([p(0,0)],[p(2,-1),p(-1,2)])
        self.assertEqual(z["lo"],"1/3")
        self.assertEqual(z["hi"],"2/3")
        self.assertEqual(z["mid"],"1/2")

    def test_dominance(self):
        z=search([p(4,4),p(4,2),p(5,6)],[True,False,False],[False,True,True])
        self.assertEqual(z["monotone_missed"],1)
        self.assertEqual(z["linear_missed"],1)
        self.assertEqual(z["dominated"],[1,0])
