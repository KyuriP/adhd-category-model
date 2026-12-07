"""Checks for learning after agreement."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import agreement_learning as al
import theory_sims as ts


class AgreementLearning(unittest.TestCase):
    def test_no_agreement_learning_matches_peer_model(self):
        a = al.run(0.7, R=2, T=30, seed=8)
        b = ts.simulate("peer", q=0.7, R=2, T=30, seed=8)
        self.assertAlmostEqual(a["change"], b["change"], places=12)
        self.assertAlmostEqual(a["cutoff_change"], b["cutoff_change"], places=12)

    def test_direction_holds_with_learning_after_agreement(self):
        for kw in (dict(eta_agree=0.01), dict(kappa=0.05)):
            lo = al.run(0.05, R=3, T=80, seed=5, **kw)["cutoff_change"]
            hi = al.run(0.9, R=3, T=80, seed=5, **kw)["cutoff_change"]
            self.assertGreater(lo, 0)
            self.assertLess(hi, 0)


if __name__ == "__main__":
    unittest.main()
