import unittest
from losses import mse, mae, bce
import math

class TestMSE(unittest.TestCase):
    def test_perfect_prediction(self):
        self.assertEqual(mse([5], [5]), 0)

    def test_single_prediction(self):
        self.assertEqual(mse([8], [10]), 4)

    def test_multiple_predictions(self):
        self.assertEqual(mse([12, 7, 11], [10, 10, 10]), (14/3))

    def test_uniform_errors(self):
        self.assertEqual(mse([2, 4, 6], [1, 3, 5]), 1)

    def test_negative_predictions(self):
        self.assertEqual(mse([-2, -4], 	[2, 4]), 40)

    def test_zero_predictions(self):
        self.assertEqual(mse([0, 0, 0],  [1, 2, 3]), (14/3))

    def test_unequal_lengths(self):
        self.assertRaises(ValueError, mse, [1, 2], [1])

    def test_empty_inputs(self):
        self.assertRaises(ValueError, mse, [], [])

class TestMAE(unittest.TestCase):

    def test_perfect_prediction(self):
        self.assertAlmostEqual(mae([5], [5]), 0, places=6)

    def test_single_prediction(self):
        self.assertAlmostEqual(mae([8], [10]), 2, places=6)

    def test_multiple_predictions(self):
        self.assertAlmostEqual(mae([12, 7, 11], [10, 10, 10]), 2, places=6)

    def test_uniform_errors(self):
        self.assertAlmostEqual(mae([2, 4, 6], [1, 3, 5]), 1, places=6)

    def test_negative_predictions(self):
        self.assertAlmostEqual(mae([-2, -4], [2, 4]), 6, places=6)

    def test_zero_predictions(self):
        self.assertAlmostEqual(mae([0, 0, 0], [1, 2, 3]), 2, places=6)

    def test_unequal_lengths(self):
        with self.assertRaises(ValueError):
            mae([1, 2], [1])

    def test_empty_inputs(self):
        with self.assertRaises(ValueError):
            mae([], [])

class TestBCE(unittest.TestCase):

    def test_correct_positive(self):
        self.assertAlmostEqual(bce([0.9], [1]), 0.105360516, places=6)

    def test_correct_negative(self):
        self.assertAlmostEqual(bce([0.1], [0]), 0.105360516, places=6)

    def test_uncertain_prediction(self):
        self.assertAlmostEqual(bce([0.5], [1]), 0.693147181, places=6)

    def test_incorrect_positive(self):
        self.assertAlmostEqual(bce([0.9], [0]), 2.302585093, places=6)

    def test_incorrect_negative(self):
        self.assertAlmostEqual(bce([0.1], [1]), 2.302585093, places=6)

    def test_multiple_predictions(self):
        preds = [0.9, 0.2, 0.7, 0.1]
        targets = [1, 0, 1, 0]
        self.assertAlmostEqual(bce(preds, targets), 0.197634881, places=6)

    def test_perfect_boundary_predictions(self):
        loss = bce([0, 1], [0, 1])
        self.assertTrue(math.isfinite(loss))
        self.assertAlmostEqual(loss, 0.0, places=6)

    def test_incorrect_boundary_predictions(self):
        loss = bce([0, 1], [1, 0])
        self.assertTrue(math.isfinite(loss))
        self.assertAlmostEqual(loss, 34.5392, places=3)

    def test_lower_bound_clipping(self):
        loss = bce([1e-20], [1])
        self.assertTrue(math.isfinite(loss))
        self.assertAlmostEqual(loss, 34.5388, places=3)

    def test_upper_bound_clipping(self):
        loss = bce([1 - 1e-16], [0])
        self.assertTrue(math.isfinite(loss))
        self.assertAlmostEqual(loss, 34.5396, places=3)

    def test_unequal_lengths(self):
        with self.assertRaises(ValueError):
            bce([0.5, 0.7], [1])

    def test_empty_inputs(self):
        with self.assertRaises(ValueError):
            bce([], [])

    def test_negative_probability(self):
        with self.assertRaises(ValueError):
            bce([-0.1], [1])

    def test_probability_above_one(self):
        with self.assertRaises(ValueError):
            bce([1.1], [1])

    def test_invalid_target(self):
        with self.assertRaises(ValueError):
            bce([0.5], [2])

    def test_nonbinary_target(self):
        with self.assertRaises(ValueError):
            bce([0.5], [0.5])

    def test_nan_probability(self):
        with self.assertRaises(ValueError):
            bce([float("nan")], [1])

    def test_infinite_probability(self):
        with self.assertRaises(ValueError):
            bce([float("inf")], [1])

    def test_prediction_preservation(self):
        preds = [0, 1, 0.5]
        targets = [1, 0, 1]
        preds_copy = list(preds)
        bce(preds, targets)
        self.assertEqual(preds, preds_copy)

    def test_target_preservation(self):
        preds = [0, 1, 0.5]
        targets = [1, 0, 1]
        targets_copy = list(targets)
        bce(preds, targets)
        self.assertEqual(targets, targets_copy)

