"""Checks for the simulations of the theory paper."""
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import network_model as nm
import theory_sims as ts


def bisection(win, c, w=0.5, iters=80):
    lo, hi = win.min(1), win.max(1)
    a, b = np.full(len(c), -10.0), np.full(len(c), 10.0)
    for _ in range(iters):
        m = (a + b) / 2
        J = w * (m - lo) / (hi - lo) + (1 - w) * (win < m[:, None]).mean(1)
        a, b = np.where(J < c, m, a), np.where(J < c, b, m)
    return (a + b) / 2


class TheorySims(unittest.TestCase):
    def test_range_frequency_threshold_matches_bisection(self):
        rng = np.random.default_rng(1)
        win = rng.standard_normal((1000, 200))
        c = rng.uniform(0.02, 0.98, 1000)
        self.assertLess(np.abs(ts.rf_threshold(win, c) - bisection(win, c)).max(), 1e-9)

    def test_range_frequency_recovers_starting_cutoff(self):
        rng = np.random.default_rng(2)
        win = rng.standard_normal((500, 200))
        b = 0.85 + 0.31 * rng.standard_normal(500)
        self.assertLess(np.abs(ts.rf_threshold(win, ts.rf_judgement(win, b)) - b).max(), 1e-12)

    def test_pairs_are_distinct_and_within_populations(self):
        p = ts.distinct_pairs(np.random.default_rng(3), 200, 10, 500)
        self.assertTrue((p[:, 0] != p[:, 1]).all())
        self.assertTrue((p[:, 0] // 200 == p[:, 1] // 200).all())

    def test_pairwise_switch_approaches_breadth_for_close_cutoffs(self):
        pi = 1 - norm.cdf(0.85)
        self.assertAlmostEqual(ts.pairwise_switch(0.85, 0.002), pi, places=3)
        self.assertGreater(ts.pairwise_switch(0.85, 0.31), pi)

    def test_no_spread_means_no_change(self):
        rec = ts.simulate("peer", q=0.9, R=2, T=40, s_b=0.0, s_phi=0.0, seed=4)
        self.assertAlmostEqual(rec["change"], 0.0, places=12)

    def test_direction_follows_q(self):
        lo = ts.simulate("peer", q=0.05, R=3, T=80, seed=5)["change"]
        hi = ts.simulate("peer", q=0.9, R=3, T=80, seed=5)["change"]
        self.assertLess(lo, 0)
        self.assertGreater(hi, 0)

    def test_teacher_mode_never_reads_peers(self):
        a = ts.simulate("teacher", q=0.5, R=2, T=30, seed=6)
        b = ts.simulate("teacher", q=0.5, R=2, T=30, seed=6, kind="ring")
        self.assertEqual(a["breadth"], b["breadth"])

    def test_fixed_view_placement_keeps_learners_paired(self):
        kw = dict(kind="scalefree", N=60, R=2, T=3, lam=0.1, seed=7, return_state=True, place_seed=99)
        none = nm.run(f=0.0, **kw)
        rand = nm.run(f=0.1, placement="random", **kw)
        hubs = nm.run(f=0.1, placement="hubs", **kw)
        # The learners start from the same views whatever the placement.
        r0 = nm.run(f=0.0, **dict(kw, T=0))["prev"]
        r1 = nm.run(f=0.1, placement="random", **dict(kw, T=0))["prev"]
        lay = ~np.isnan(r1)
        self.assertTrue(np.allclose(r0[lay], r1[lay]))
        self.assertEqual(int(rand["expert"].sum()), int(hubs["expert"].sum()))
        self.assertEqual(int(none["expert"].sum()), 0)


if __name__ == "__main__":
    unittest.main()
