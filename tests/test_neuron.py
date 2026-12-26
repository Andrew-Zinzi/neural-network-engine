
import unittest

from neuron import Neuron
from activations import relu, sigmoid, tanh, identity


class TestNeuron(unittest.TestCase):

    def test_constructor(self):
        neuron = Neuron([1, 2, 3], bias=0.5)

        self.assertEqual(neuron.weights, [1, 2, 3])
        self.assertEqual(neuron.bias, 0.5)

    def test_default_bias(self):
        neuron = Neuron([1, 2])

        self.assertEqual(neuron.bias, 0)

    def test_default_activation(self):
        neuron = Neuron([1, 2])

        self.assertIs(neuron.activation, identity)

    def test_weighted_sum(self):
        neuron = Neuron([0.5, 1.5])

        self.assertAlmostEqual(neuron.forward([2, 4]), 7)

    def test_positive_bias(self):
        neuron = Neuron([1, 2], bias=3)

        self.assertAlmostEqual(neuron.forward([2, 3]), 11)

    def test_negative_bias(self):
        neuron = Neuron([1, 2], bias=-3)

        self.assertAlmostEqual(neuron.forward([2, 3]), 5)

    def test_zero_inputs(self):
        neuron = Neuron([1, 2], bias=0.5)

        self.assertAlmostEqual(neuron.forward([0, 0]), 0.5)

    def test_negative_inputs(self):
        neuron = Neuron([2, 3], bias=1)

        self.assertAlmostEqual(neuron.forward([-1, -2]), -7)

    def test_relu_activation(self):
        neuron = Neuron([1, 2], activation=relu)

        self.assertEqual(neuron.forward([1, 2]), 5)
        self.assertEqual(neuron.forward([-1, -2]), 0)

    def test_sigmoid_activation(self):
        neuron = Neuron([1, 1], activation=sigmoid)

        self.assertAlmostEqual(neuron.forward([1, -1]), 0.5)
        self.assertAlmostEqual(neuron.forward([1, 1]), 0.880797078)

    def test_tanh_activation(self):
        neuron = Neuron([1, 1], activation=tanh)

        self.assertAlmostEqual(neuron.forward([1, -1]), 0)
        self.assertAlmostEqual(neuron.forward([1, 1]), 0.964027580)

    def test_too_few_inputs(self):
        neuron = Neuron([1, 2])

        self.assertRaises(ValueError, neuron.forward, [1])

    def test_too_many_inputs(self):
        neuron = Neuron([1, 2])

        self.assertRaises(ValueError, neuron.forward, [1, 2, 3])

    def test_empty_inputs(self):
        neuron = Neuron([1, 2])

        self.assertRaises(ValueError, neuron.forward, [])

    def test_repeatability(self):
        neuron = Neuron([1, 2], bias=0.5)

        prediction1 = neuron.forward([2, 3])
        prediction2 = neuron.forward([2, 3])

        self.assertEqual(prediction1, prediction2)

    def test_preservation(self):
        neuron = Neuron([1, 2], bias=0.5)
        inputs = [2, 3]

        original_inputs = inputs.copy()
        original_weights = neuron.weights.copy()
        original_bias = neuron.bias

        neuron.forward(inputs)

        self.assertEqual(inputs, original_inputs)
        self.assertEqual(neuron.weights, original_weights)
        self.assertEqual(neuron.bias, original_bias)


if __name__ == "__main__":
    unittest.main()
