"""Exact tests for ecovideo-lab (standard library only)."""

import unittest
from fractions import Fraction as F

from ecovideo.core import (
    STRATEGIES, alloc_dp, alloc_dp_seam, alloc_greedy_density,
    alloc_step_uniform, cells, census, concentration, cost, evaluate,
    fusion_mse, gain, large_cost, marginal_shares, min_budget_for_share,
    optimal_alpha, overhead_adjusted_gain, regret_under_estimation,
    seam_count, shift_regret, shrunk_estimates, small_cost,
    speedup_at_share, total_gain, variance_decomposition,
)


class TestModel(unittest.TestCase):
    def test_grid_size(self):
        self.assertEqual(len(cells()), 48)

    def test_costs(self):
        self.assertEqual(small_cost(), F(48))
        self.assertEqual(large_cost(), F(384))
        self.assertEqual(sum(cost(c) for c in cells()), F(336))

    def test_total_gain(self):
        self.assertEqual(total_gain(), F(953, 64))

    def test_hotspot_interaction(self):
        # region == segment doubles; hardest step + busiest region x3/2
        self.assertEqual(gain((1, 0, 0)), F(3, 2))       # 1*1/2*1*2*3/2
        self.assertEqual(gain((1, 0, 0), hotspot=False), F(1, 2))

    def test_marginal_shares_sum_to_one(self):
        for shares in marginal_shares().values():
            self.assertEqual(sum(shares), F(1))

    def test_region_dominates_marginals(self):
        shares = marginal_shares()
        self.assertGreater(shares["region"][0], F(1, 2))
        self.assertGreater(shares["step"][1], shares["segment"][1])

    def test_variance_decomposition(self):
        vd = variance_decomposition()
        parts = sum(v for k, v in vd.items() if k != "total_variance")
        self.assertEqual(parts, F(1))
        self.assertGreater(vd["region"], vd["interaction"])
        self.assertGreater(vd["interaction"], vd["step"])
        self.assertGreater(vd["step"], vd["segment"])

    def test_concentration(self):
        conc = concentration()
        self.assertEqual(conc[-1], F(1))
        self.assertGreater(conc[7], F(1, 2))    # top 8 of 48 > half
        self.assertGreater(conc[3], F(1, 3))    # top 4 > a third


class TestStrategies(unittest.TestCase):
    def test_budget_respected(self):
        for budget in (F(35), F(70), F(140), F(280)):
            for fn in STRATEGIES.values():
                self.assertLessEqual(evaluate(fn(budget))[1], budget)

    def test_step_uniform_starves_at_small_budget(self):
        # one whole step layer costs 84 > 35, so nothing is refined
        self.assertEqual(alloc_step_uniform(F(35)), set())
        self.assertEqual(evaluate(alloc_dp(F(35)))[0], F(4))

    def test_dp_dominates_at_budget_140(self):
        dp = evaluate(alloc_dp(F(140)))[0]
        self.assertEqual(dp, F(21, 2))
        for name, fn in STRATEGIES.items():
            self.assertGreaterEqual(dp, evaluate(fn(F(140)))[0], name)

    def test_greedy_density_gap_at_105(self):
        self.assertLess(evaluate(alloc_greedy_density(F(105)))[0],
                        evaluate(alloc_dp(F(105)))[0])

    def test_hierarchical_below_dp(self):
        hier = evaluate(STRATEGIES["hierarchical"](F(140)))[0]
        self.assertLess(hier, evaluate(alloc_dp(F(140)))[0])

    def test_full_budget_refines_everything(self):
        sel = alloc_dp(F(336))
        self.assertEqual(evaluate(sel)[0], total_gain())


class TestSeams(unittest.TestCase):
    def test_step_uniform_has_no_seams(self):
        self.assertEqual(seam_count(alloc_step_uniform(F(140))), 0)

    def test_seam_aware_beats_blind(self):
        for seam in (F(1, 16), F(1, 8), F(1, 4), F(1, 2)):
            blind = evaluate(alloc_dp(F(140)), seam=seam)[0]
            aware = evaluate(alloc_dp_seam(F(140), seam), seam=seam)[0]
            self.assertGreater(aware, blind)

    def test_seam_aware_reduces_seam_count(self):
        self.assertEqual(seam_count(alloc_dp(F(140))), 17)
        self.assertLessEqual(seam_count(alloc_dp_seam(F(140), F(1, 8))), 4)

    def test_blind_collapses_under_large_seam(self):
        blind = evaluate(alloc_dp(F(140)), seam=F(1, 2))[0]
        uniform = evaluate(alloc_step_uniform(F(140)), seam=F(1, 2))[0]
        self.assertLess(blind, uniform)


class TestSpeedupEstimationFusion(unittest.TestCase):
    def test_speedup_curve(self):
        self.assertGreater(speedup_at_share(F(1, 2)), F(3))
        self.assertLess(speedup_at_share(F(99, 100)), F(11, 10))
        self.assertLess(min_budget_for_share(F(1, 2)),
                        min_budget_for_share(F(9, 10)))

    def test_regret_grows_with_delta(self):
        regrets = [regret_under_estimation(F(140), d)
                   for d in (F(0), F(1, 8), F(1, 4), F(1, 2), F(3, 4))]
        self.assertEqual(regrets[0], F(0))
        self.assertEqual(regrets, sorted(regrets))
        self.assertEqual(regrets[-1], F(2))

    def test_region_shrink_helps_step_shrink_hurts(self):
        base = evaluate(alloc_dp(
            F(140), gains=shrunk_estimates(F(1, 2), F(0))))[0]
        region = evaluate(alloc_dp(
            F(140), gains=shrunk_estimates(F(1, 2), F(1, 4), dim=2)))[0]
        step = evaluate(alloc_dp(
            F(140), gains=shrunk_estimates(F(1, 2), F(1, 4), dim=0)))[0]
        self.assertGreater(region, base)
        self.assertLess(step, base)

    def test_optimal_alpha(self):
        self.assertEqual(optimal_alpha(F(1), F(1, 16)), F(16, 17))
        # correlation at least the large model's error variance: the
        # small prediction adds nothing, alpha saturates at 1
        self.assertEqual(optimal_alpha(F(1), F(1, 16), F(1, 16)), F(1))
        a = optimal_alpha(F(1), F(1, 16))
        self.assertLess(fusion_mse(a, F(1), F(1, 16)),
                        fusion_mse(F(1), F(1), F(1, 16)))

    def test_overhead_flips_ranking(self):
        gain_first = overhead_adjusted_gain(
            STRATEGIES["greedy_gain"](F(140)), F(1, 4))
        density = overhead_adjusted_gain(
            STRATEGIES["greedy_density"](F(140)), F(1, 4))
        self.assertGreater(gain_first, density)

    def test_shift_regret_positive(self):
        regret, old, new = shift_regret(F(140))
        self.assertGreater(regret, F(0))
        self.assertLess(old, new)


class TestCensus(unittest.TestCase):
    def test_census_wins(self):
        wins, total = census([F(35 * i) for i in range(1, 9)],
                             [F(0), F(1, 16), F(1, 8), F(1, 4), F(1, 2)])
        self.assertEqual(total, 40)
        self.assertEqual(sum(wins.values()), 40)
        self.assertEqual(wins["hierarchical"], 0)
        self.assertEqual(max(wins, key=wins.get), "dp_seam")


if __name__ == "__main__":
    unittest.main()
