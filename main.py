import unittest

from activations import relu, identity, sigmoid
from network import NeuralNetwork

class TestNeuralNetworkForward(unittest.TestCase):
    def setUp(self):
        self.nn = NeuralNetwork([2, 2, 2, 1], [relu, relu, identity])

        # First layer manual weights and bias override
        self.nn.layers[0].neurons[0].weights = [0.5, 1]
        self.nn.layers[0].neurons[0].bias = 0
        self.nn.layers[0].neurons[1].weights = [-1, 0.5]
        self.nn.layers[0].neurons[1].bias = 1

        # Second layer manual weights and bias override
        self.nn.layers[1].neurons[0].weights = [1, 0.5]
        self.nn.layers[1].neurons[0].bias = 0.5
        self.nn.layers[1].neurons[1].weights = [-0.5, 1]
        self.nn.layers[1].neurons[1].bias = 1

        # Final layer (output layer) manual weights and bias override
        self.nn.layers[2].neurons[0].weights = [2, -1]
        self.nn.layers[2].neurons[0].bias = 0.5

    def test_standard_forward(self):
        self.assertEqual(self.nn.forward([2, 3]), [10.0])

    def test_zero_inputs(self):
        self.assertEqual(self.nn.forward([0, 0]), [0.5])

    def test_negative_inputs(self):
        self.assertEqual(self.nn.forward([-2, -3]), [0.5])

    def test_single_layer(self):
        nn = NeuralNetwork([2, 1], [identity])
        nn.layers[0].neurons[0].weights = [2, -1]
        nn.layers[0].neurons[0].bias = 0.5
        self.assertEqual(nn.forward([2, 3]), [1.5])

    def test_multiple_outputs(self):
        nn = NeuralNetwork([2, 4, 3], [relu, identity])
        prediction = nn.forward([2, 3])
        self.assertIsInstance(prediction, list)
        self.assertEqual(len(prediction), 3)

    def test_different_activations(self):
        nn = NeuralNetwork([1, 1, 1], [relu, sigmoid])
        nn.layers[0].neurons[0].weights = [1]
        nn.layers[0].neurons[0].bias = 0
        nn.layers[1].neurons[0].weights = [2]
        nn.layers[1].neurons[0].bias = 0
        prediction = nn.forward([-2])
        self.assertEqual(len(prediction), 1)
        self.assertAlmostEqual(prediction[0], 0.5)

    def test_too_few_inputs(self):
        self.assertRaises(ValueError, self.nn.forward, [2])

    def test_too_many_inputs(self):
        self.assertRaises(ValueError, self.nn.forward, [2, 3, 4])

    def test_empty_inputs(self):
        self.assertRaises(ValueError, self.nn.forward, [])

    def test_repeatability(self):
        prediction1 = self.nn.forward([2, 3])
        prediction2 = self.nn.forward([2, 3])
        prediction3 = self.nn.forward([2, 3])

        self.assertEqual(prediction1, prediction2)
        self.assertEqual(prediction2, prediction3)

    def test_input_preservation(self):
        inputs = [2, 3]
        original_inputs = inputs.copy()
        self.nn.forward(inputs)

        self.assertEqual(original_inputs, inputs)

    def _collect_parameters(self):
        parameters = []
        for layer in self.nn.layers:
            for neuron in layer.neurons:
                parameters.append((neuron.weights.copy(), neuron.bias))

        return parameters

    def test_parameter_preservation(self):

        original_parameters = self._collect_parameters()

        self.nn.forward([2, 3])

        current_parameters = self._collect_parameters()

        self.assertEqual(original_parameters, current_parameters)

    def test_default_activations(self):
        nn = NeuralNetwork([1, 1, 1])
        nn.layers[0].neurons[0].weights = [2]
        nn.layers[0].neurons[0].bias = 0
        nn.layers[1].neurons[0].weights = [3]
        nn.layers[1].neurons[0].bias = 0

        self.assertEqual(nn.forward([-2]), [-12.0])

    def test_architecture_independence(self):
        original_architecture = [2, 4, 1]
        nn = NeuralNetwork(original_architecture)
        original_architecture[2] = 99

        self.assertEqual(nn.architecture, [2, 4, 1])

    def test_activation_independence(self):
        activations = [relu, identity]
        nn = NeuralNetwork([2, 4, 1], activations)
        activations[0] = sigmoid

        self.assertEqual(nn.activation_functions, [relu, identity])