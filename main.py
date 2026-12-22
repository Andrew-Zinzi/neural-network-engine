import unittest

from activations import relu, identity
from layer import Layer  # Adjust import if Layer is in another module


class TestLayerConstructor(unittest.TestCase):
    def test_01_dimensions(self):
        # 3 inputs, 4 neurons -> 4 neurons with 3 weights each
        layer = Layer(3, 4)
        self.assertEqual(len(layer.neurons), 4)
        for neuron in layer.neurons:
            self.assertEqual(len(neuron.weights), 3)

    def test_02_minimum_dimensions(self):
        # 1 input, 1 neuron -> 1 neuron with 1 weight
        layer = Layer(1, 1)
        self.assertEqual(len(layer.neurons), 1)
        self.assertEqual(len(layer.neurons[0].weights), 1)

    def test_03_large_layer(self):
        # 784 inputs, 128 neurons -> 100,480 total parameters
        # (784 weights + 1 bias) * 128 neurons = 785 * 128 = 100,480
        num_inputs = 784
        num_neurons = 128
        layer = Layer(num_inputs, num_neurons)
        self.assertEqual(len(layer.neurons), num_neurons)

        total_params = sum(
            len(neuron.weights) + (1 if hasattr(neuron, "bias") else 0)
            for neuron in layer.neurons
        )
        self.assertEqual(total_params, 100_480)

    def test_04_zero_inputs_rejected(self):
        with self.assertRaises(ValueError):
            Layer(0, 4)

    def test_05_negative_neurons_rejected(self):
        with self.assertRaises(ValueError):
            Layer(3, -2)

    def test_06_noninteger_inputs_rejected(self):
        with self.assertRaises(ValueError):
            Layer(2.5, 4)

    def test_07_activation_assignment(self):
        # Every neuron in a ReLU layer uses the relu function
        layer = Layer(3, 4, activation_function=relu)
        for neuron in layer.neurons:
            self.assertIs(neuron.activation, relu)

    def test_08_default_activation(self):
        # Every neuron uses the identity function when no activation is supplied
        layer = Layer(3, 4)
        for neuron in layer.neurons:
            self.assertIs(neuron.activation, identity)

    def test_09_weight_range(self):
        # All weights are between -1 and 1
        layer = Layer(10, 20)
        for neuron in layer.neurons:
            for weight in neuron.weights:
                self.assertGreaterEqual(weight, -1.0)
                self.assertLessEqual(weight, 1.0)

    def test_10_bias_initialization(self):
        # All biases are zero
        layer = Layer(3, 5)
        for neuron in layer.neurons:
            self.assertEqual(neuron.bias, 0.0)

    def test_11_independent_references(self):
        # Modifying one neuron's weights does not affect another
        layer = Layer(3, 3)
        other_neuron_weights_before = list(layer.neurons[1].weights)

        layer.neurons[0].weights[0] = 999.0

        self.assertEqual(layer.neurons[1].weights, other_neuron_weights_before)


if __name__ == "__main__":
    unittest.main()