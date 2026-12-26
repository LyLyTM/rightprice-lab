import unittest
from fractions import Fraction as F

from rightprice.core import (
    best_linear,
    capped_strategy,
    committed_lambda,
    decoy_strategy,
    deviation_payoff,
    equilibria,
    estimate_R_mc,
    extend_price,
    flow_stats,
    gaussian_kyle,
    linear_strategy,
    moving_fundamental_floor,
    quantizer_residual,
    repeated_rounds,
    risk_averse_scan,
    rounded_price_residual,
    signal_residual,
    uniform_noise_binary,
    variance,
)

BINARY = {F(-1): F(1, 2), F(1): F(1, 2)}
TERNARY = {F(-1): F(1, 3), F(0): F(1, 3), F(1): F(1, 3)}
U3 = {F(-1): F(1, 3), F(0): F(1, 3), F(1): F(1, 3)}
U2 = {F(-1): F(1, 2), F(1): F(1, 2)}
BINOM = {F(-2): F(1, 4), F(0): F(1, 2), F(2): F(1, 4)}


class DiscreteModel(unittest.TestCase):
    def test_unique_equilibrium_binary_is_one_third(self):
        eqs = equilibria(BINARY, U3, [F(i, 2) for i in range(-4, 5)])
        self.assertEqual(eqs, [((F(-1), F(1)), F(1, 3), F(1, 3))])

    def test_unique_equilibrium_ternary_is_one_half(self):
        eqs = equilibria(TERNARY, U3, [F(i, 2) for i in range(-2, 3)])
        self.assertEqual(eqs, [((F(-1), F(0), F(1)), F(1, 2), F(1, 3))])

    def test_no_pure_equilibrium_on_grid_for_some_noise(self):
        grid = [F(i, 2) for i in range(-6, 7)]
        self.assertEqual(equilibria(BINARY, U2, grid), [])
        self.assertEqual(equilibria(BINARY, BINOM, grid), [])

    def test_wider_noise_equilibrium(self):
        u5 = {F(i): F(1, 5) for i in range(-2, 3)}
        eqs = equilibria(BINARY, u5, [F(i, 2) for i in range(-6, 7)])
        self.assertEqual(eqs, [((F(-3, 2), F(3, 2)), F(2, 5), F(3, 5))])

    def test_zero_sum_and_maker_breaks_even(self):
        for c in [F(1, 2), F(1), F(3, 2)]:
            _, _, insider, noise = flow_stats(BINARY, U3, linear_strategy(c, BINARY))
            self.assertEqual(insider + noise, 0)

    def test_lattice_resonance(self):
        # Off-lattice orders reveal the value and earn nothing; only
        # lattice-aligned orders pool with noise and earn.
        for c, r, p in [(F(1, 4), F(0), F(0)), (F(1, 2), F(2, 3), F(1, 3)),
                        (F(3, 4), F(0), F(0)), (F(1), F(1, 3), F(1, 3)),
                        (F(3, 2), F(0), F(0))]:
            _, ratio, profit, _ = flow_stats(BINARY, U3, linear_strategy(c, BINARY))
            self.assertEqual((ratio, profit), (r, p))

    def test_profit_plateau_risk_aversion_selects_less_revealing(self):
        rows = risk_averse_scan(BINARY, U3, [F(0), F(2)],
                                [F(i, 20) for i in range(0, 41)])
        for _, c, ratio, _, profit in rows:
            self.assertEqual((c, ratio, profit), (F(1, 2), F(2, 3), F(1, 3)))

    def test_best_linear_by_distribution(self):
        cs = [F(i, 20) for i in range(0, 41)]
        least, most = best_linear(BINARY, U3, cs)
        self.assertEqual((least[1], most[1]), (F(2, 3), F(1, 3)))
        uniform5 = {F(i): F(1, 5) for i in range(-2, 3)}
        least, most = best_linear(uniform5, U3, cs)
        self.assertEqual(least[1], F(8, 15))
        bimodal = {F(-2): F(2, 5), F(-1): F(1, 10), F(1): F(1, 10), F(2): F(2, 5)}
        least, _ = best_linear(bimodal, U3, cs)
        self.assertEqual(least[1], F(6, 17))

    def test_decoy_orders(self):
        for q, r, p in [(F(0), F(1, 3), F(1, 3)), (F(1, 4), F(5, 6), F(1, 6)),
                        (F(1, 2), F(1), F(0))]:
            _, ratio, profit, _ = flow_stats(BINARY, U3, decoy_strategy(F(1), q, BINARY))
            self.assertEqual((ratio, profit), (r, p))

    def test_capacity_cap_nonmonotone(self):
        got = []
        for cap in [F(1, 4), F(1, 2), F(3, 4), F(1)]:
            _, ratio, profit, _ = flow_stats(BINARY, U3, capped_strategy(F(1), cap, BINARY))
            got.append((ratio, profit))
        self.assertEqual(got, [(F(0), F(0)), (F(2, 3), F(1, 3)),
                               (F(0), F(0)), (F(1, 3), F(1, 3))])

    def test_exogenous_signal_has_no_floor(self):
        self.assertEqual(signal_residual(BINARY, {F(0): F(1)}), 0)
        self.assertEqual(signal_residual(BINARY, U3), F(1, 3))
        self.assertEqual(signal_residual(BINARY, {F(-2): F(1, 2), F(2): F(1, 2)}), 0)

    def test_quantizer(self):
        self.assertEqual(quantizer_residual(4, 2), F(1, 5))
        self.assertEqual(quantizer_residual(8, 4), F(1, 21))
        self.assertEqual(quantizer_residual(16, 16), 0)
        self.assertLess(quantizer_residual(64, 8), quantizer_residual(64, 4))

    def test_tick_rounding_transfers(self):
        strat = linear_strategy(F(1), BINARY)
        self.assertEqual(rounded_price_residual(BINARY, U3, strat, F(1, 2)),
                         (F(1, 3), F(1, 3)))
        self.assertEqual(rounded_price_residual(BINARY, U3, strat, F(3, 2)),
                         (F(1, 2), F(0)))
        # Tick so coarse the price is always 0: insider takes everything.
        self.assertEqual(rounded_price_residual(BINARY, U3, strat, F(5, 2)),
                         (F(1), F(1)))

    def test_extend_price(self):
        price, _, _, _ = flow_stats(BINARY, U3, linear_strategy(F(1), BINARY))
        self.assertEqual(extend_price(price, BINARY, F(10)), F(1))
        self.assertEqual(extend_price(price, BINARY, F(-10)), F(-1))
        self.assertEqual(extend_price(price, BINARY, F(1, 2)), F(1, 2))

    def test_deviation_against_equilibrium_price(self):
        price, _, _, _ = flow_stats(BINARY, U3, linear_strategy(F(1), BINARY))
        best = max(deviation_payoff(F(1), F(i, 2), price, BINARY, U3)
                   for i in range(-6, 7))
        self.assertEqual(best, F(1, 3))

    def test_variance(self):
        self.assertEqual(variance(BINARY), 1)
        self.assertEqual(variance(TERNARY), F(2, 3))

    def test_bad_distribution_rejected(self):
        with self.assertRaises(ValueError):
            flow_stats({F(1): F(1, 2)}, U3, {F(1): {F(0): F(1)}})


class GaussianModel(unittest.TestCase):
    def test_kyle_one_insider_half(self):
        eq = gaussian_kyle(2.0, 3.0, 1)
        self.assertAlmostEqual(eq["R"], 0.5)
        self.assertAlmostEqual(eq["profit_each"], 3.0)

    def test_kyle_competition_one_over_n_plus_one(self):
        for n in [1, 2, 3, 9]:
            self.assertAlmostEqual(gaussian_kyle(1.0, 1.0, n)["R"], 1.0 / (n + 1))
        # Two competing insiders reach exactly the 1/3 mark.
        self.assertAlmostEqual(gaussian_kyle(1.0, 1.0, 2)["R"], 1.0 / 3.0)

    def test_committed_lambda_break_even_and_subsidy(self):
        self.assertAlmostEqual(committed_lambda(0.5, 1.0, 1.0)["maker"], 0.0)
        d = committed_lambda(0.25, 1.0, 1.0)
        self.assertAlmostEqual(d["R"], 0.2)
        self.assertAlmostEqual(d["maker"], -0.75)
        self.assertAlmostEqual(d["insider"] + d["maker"] + d["noise"], 0.0)

    def test_uniform_noise_continuous(self):
        self.assertEqual(uniform_noise_binary(0.5), (0.5, 0.25))
        r, p = uniform_noise_binary(0.25)
        self.assertAlmostEqual(r, 0.75)
        self.assertAlmostEqual(p, 0.1875)

    def test_repeated_rounds(self):
        self.assertAlmostEqual(repeated_rounds(1), 0.5)
        self.assertAlmostEqual(repeated_rounds(2), 1.0 / 3.0)
        self.assertLess(repeated_rounds(15), repeated_rounds(3))

    def test_moving_fundamental_floor_positive(self):
        self.assertAlmostEqual(moving_fundamental_floor(1.0, 1.0), 0.6180339887, places=9)
        self.assertGreater(moving_fundamental_floor(0.01, 1.0), 0.0)
        self.assertLess(moving_fundamental_floor(0.01, 1.0),
                        moving_fundamental_floor(0.1, 1.0))

    def test_mc_estimate_near_half(self):
        est, se = estimate_R_mc(1.0, 1.0, 10000)
        self.assertLess(abs(est - 0.5), 4 * se + 0.01)


if __name__ == "__main__":
    unittest.main()
