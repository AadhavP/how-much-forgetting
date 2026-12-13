import unittest

import numpy as np

from forgetting import RepairError, minimum_repair, projected_repair, score_calls


class RepairTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[1.0, 0.2], [1.0, 0.0]])
        self.h = np.array([[0.0, 1.0], [0.0, 3.0]])
        self.w = np.eye(2)
        self.y = np.array([0, 1])

    def fit(self, mode="choices", **kwargs):
        return minimum_repair(
            self.x, self.h, self.w, self.y, n_old=1, preserve=mode, margin=0.1, **kwargs
        )

    def test_analytic_minimum_and_dual(self):
        for mode, length in (("states", 0.2), ("choices", np.sqrt(1.04))):
            fit = self.fit(mode)
            optimum = 1.1 / (np.sqrt(2) * length)
            self.assertAlmostEqual(fit.upper, optimum, places=5)
            self.assertAlmostEqual(fit.lower, optimum, places=5)
            self.assertTrue((fit.multipliers >= 0).all())
            np.testing.assert_array_equal(
                ((self.h + self.x @ fit.change) @ self.w.T).argmax(1), self.y
            )
            if mode == "states":
                np.testing.assert_allclose(self.x[1:] @ fit.change, 0, atol=1e-9)

    def test_zero_cost(self):
        self.y[0] = 1
        result = self.fit()
        self.assertEqual(result.upper, 0)
        self.assertEqual(result.pairs.shape, (0, 2))

    def test_no_state_freedom(self):
        self.x[0, 1] = 0
        with self.assertRaises(RepairError):
            self.fit("states")
        self.assertGreater(self.fit().upper, 0)

    def test_protected_token_is_active(self):
        self.h[1, 1] = 0.3
        fit = self.fit()
        h = self.h + self.x @ fit.change
        self.assertGreaterEqual(h[1, 1] - h[1, 0], 0.099999)
        self.assertIn(1, fit.pairs[:, 0])

    def test_chunked_vocabulary(self):
        self.w = np.zeros((8194, 2))
        self.w[0, 0] = 1
        self.w[-1, 1] = 1
        self.y[1] = 8193
        fit = self.fit(gain=np.ones(2), rms_eps=1e-6)
        np.testing.assert_array_equal(((self.h + self.x @ fit.change) @ self.w.T).argmax(1), self.y)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            self.fit("typo")
        with self.assertRaises(ValueError):
            self.fit(gain=np.array([np.nan, 1.0]))
        with self.assertRaises(RepairError):
            self.fit(max_iter=1)
        self.y[1] = 0
        with self.assertRaises(ValueError):
            self.fit()

    def test_drift_repair_sign_and_rank(self):
        out = projected_repair(self.x[:1], self.h[:1], self.x[1:])
        np.testing.assert_allclose(self.x[1:] @ out, 0, atol=1e-10)
        self.assertLess(np.linalg.norm(self.h[:1] + self.x[:1] @ out), 0.02)
        np.testing.assert_array_equal(projected_repair(self.x, self.h, np.eye(2)), np.zeros((2, 2)))

    def test_calls(self):
        np.testing.assert_array_equal(
            score_calls([1, 3, 2, 4], [1, 3, 2, 1], [2, 2]), [True, False]
        )
        with self.assertRaises(ValueError):
            score_calls([1], [1], [0, 1])


if __name__ == "__main__":
    unittest.main()
