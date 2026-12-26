
import unittest
import math

from activations import relu, sigmoid, tanh, identity


class TestReLU(unittest.TestCase):

    def test_positive(self):
        self.assertEqual(relu(5), 5)

    def test_negative(self):
        self.assertEqual(relu(-5), 0)

    def test_zero(self):
        self.assertEqual(relu(0), 0)


class TestSigmoid(unittest.TestCase):

    def test_positive(self):
        self.assertAlmostEqual(sigmoid(2), 0.880797078)

    def test_negative(self):
        self.assertAlmostEqual(sigmoid(-2), 0.119202922)

    def test_zero(self):
        self.assertAlmostEqual(sigmoid(0), 0.5)


class TestTanh(unittest.TestCase):

    def test_positive(self):
        self.assertAlmostEqual(tanh(2), 0.964027580)

    def test_negative(self):
        self.assertAlmostEqual(tanh(-2), -0.964027580)

    def test_zero(self):
        self.assertAlmostEqual(tanh(0), 0)


class TestIdentity(unittest.TestCase):

    def test_positive(self):
        self.assertEqual(identity(5), 5)

    def test_negative(self):
        self.assertEqual(identity(-5), -5)

    def test_zero(self):
        self.assertEqual(identity(0), 0)


if __name__ == "__main__":
    unittest.main()
