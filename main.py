import unittest
from activations import identity, relu, sigmoid
from layer import Layer
from network import NeuralNetwork  # Adjust if NeuralNetwork is in another file (e.g., main)


class TestNeuralNetworkConstructor(unittest.TestCase):
    def test_01_basic_architecture(self):
        # [2, 4, 3, 1] creates exactly 3 Layer objects
        net = NeuralNetwork([2, 4, 3, 1], [relu, relu, sigmoid])
        self.assertEqual(len(net.layers), 3)
        for layer in net.layers:
            self.assertIsInstance(layer, Layer)

    def test_02_layer_dimensions(self):
        # Layers have dimensions 2->4, 4->3, and 3->1
        net = NeuralNetwork([2, 4, 3, 1], [relu, relu, sigmoid])
        expected_dims = [(2, 4), (4, 3), (3, 1)]
        actual_dims = [(layer.num_inputs, len(layer.neurons)) for layer in net.layers]
        self.assertEqual(actual_dims, expected_dims)

    def test_03_single_computational_layer(self):
        # [3, 1] creates exactly one Layer
        net = NeuralNetwork([3, 1], [identity])
        self.assertEqual(len(net.layers), 1)
        self.assertEqual(net.layers[0].num_inputs, 3)
        self.assertEqual(len(net.layers[0].neurons), 1)

    def test_04_activation_assignment(self):
        # [relu, relu, sigmoid] is correctly assigned to the respective layers
        expected_activations = [relu, relu, sigmoid]
        net = NeuralNetwork([2, 4, 3, 1], expected_activations)
        for layer, expected_fn in zip(net.layers, expected_activations):
            for neuron in layer.neurons:
                self.assertIs(neuron.activation, expected_fn)

    def test_05_parameter_count(self):
        # [2, 4, 3, 1] -> (2*4 + 4) + (4*3 + 3) + (3*1 + 1) = 12 + 15 + 4 = 31
        net = NeuralNetwork([2, 4, 3, 1], [relu, relu, sigmoid])
        total_params = sum(
            len(neuron.weights) + 1  # weights + bias
            for layer in net.layers
            for neuron in layer.neurons
        )
        self.assertEqual(total_params, 31)

    def test_06_empty_architecture(self):
        with self.assertRaises(ValueError):
            NeuralNetwork([])

    def test_07_missing_output_dimension(self):
        with self.assertRaises(ValueError):
            NeuralNetwork([3])

    def test_08_zero_dimension(self):
        with self.assertRaises(ValueError):
            NeuralNetwork([2, 0, 1], [relu, sigmoid])

    def test_09_negative_dimension(self):
        with self.assertRaises(ValueError):
            NeuralNetwork([2, -3, 1], [relu, sigmoid])

    def test_10_noninteger_dimension(self):
        with self.assertRaises(ValueError):
            NeuralNetwork([2, 3.5, 1], [relu, sigmoid])

    def test_11_boolean_dimension(self):
        with self.assertRaises(ValueError):
            NeuralNetwork([2, True, 1], [relu, sigmoid])

    def test_12_too_few_activations(self):
        with self.assertRaises(ValueError):
            NeuralNetwork([2, 4, 1], [relu])

    def test_13_too_many_activations(self):
        with self.assertRaises(ValueError):
            NeuralNetwork([2, 4, 1], [relu, relu, sigmoid])

    def test_14_invalid_activation(self):
        with self.assertRaises(ValueError):
            NeuralNetwork([2, 4, 1], ["relu", sigmoid])

    def test_15_stored_dimensions(self):
        net = NeuralNetwork([2, 4, 3, 1], [relu, relu, sigmoid])
        self.assertEqual(net.input_dimensions, 2)
        self.assertEqual(net.output_dimensions, 1)


if __name__ == "__main__":
    unittest.main()