
import unittest

from layer import Layer
from neuron import Neuron
from activations import relu, sigmoid, identity


class TestLayerConstructor(unittest.TestCase):

    def test_input_dimensions(self):
        layer = Layer(3, 4)

        self.assertEqual(layer.num_inputs, 3)

    def test_neuron_count(self):
        layer = Layer(3, 4)

        self.assertEqual(len(layer.neurons), 4)

    def test_neuron_types(self):
        layer = Layer(3, 4)

        for neuron in layer.neurons:
            self.assertIsInstance(neuron, Neuron)

    def test_weight_dimensions(self):
        layer = Layer(3, 4)

        for neuron in layer.neurons:
            self.assertEqual(len(neuron.weights), 3)

    def test_weight_range(self):
        layer = Layer(3, 4)

        for neuron in layer.neurons:
            for weight in neuron.weights:
                self.assertGreaterEqual(weight, -1.0)
                self.assertLessEqual(weight, 1.0)

    def test_default_biases(self):
        layer = Layer(3, 4)

        for neuron in layer.neurons:
            self.assertEqual(neuron.bias, 0)

    def test_activation_assignment(self):
        layer = Layer(3, 4, relu)

        for neuron in layer.neurons:
            self.assertIs(neuron.activation, relu)

    def test_default_activation(self):
        layer = Layer(3, 4)

        for neuron in layer.neurons:
            self.assertIs(neuron.activation, identity)

    def test_independent_weights(self):
        layer = Layer(3, 4)

        for i in range(len(layer.neurons)):
            for j in range(i + 1, len(layer.neurons)):
                self.assertIsNot(
                    layer.neurons[i].weights,
                    layer.neurons[j].weights
                )

        original_weights = layer.neurons[1].weights.copy()

        layer.neurons[0].weights[0] = 100

        self.assertEqual(
            layer.neurons[1].weights,
            original_weights
        )

    def test_minimum_dimensions(self):
        layer = Layer(1, 1)

        self.assertEqual(layer.num_inputs, 1)
        self.assertEqual(len(layer.neurons), 1)
        self.assertEqual(len(layer.neurons[0].weights), 1)

    def test_invalid_dimensions(self):
        invalid_dimensions = [
            (0, 3),
            (3, 0),
            (-1, 3),
            (3, -1),
            (2.5, 3),
            (3, 2.5),
            ("3", 4),
            (3, "4"),
            (True, 3),
            (3, False)
        ]

        for num_inputs, num_neurons in invalid_dimensions:
            with self.subTest(
                num_inputs=num_inputs,
                num_neurons=num_neurons
            ):
                self.assertRaises(
                    ValueError,
                    Layer,
                    num_inputs,
                    num_neurons
                )


class TestLayerForward(unittest.TestCase):

    def setUp(self):
        self.layer = Layer(2, 3, relu)

        # Neuron 1
        self.layer.neurons[0].weights = [0.5, 0.2]
        self.layer.neurons[0].bias = 0.1

        # Neuron 2
        self.layer.neurons[1].weights = [-0.4, 0.8]
        self.layer.neurons[1].bias = -0.2

        # Neuron 3
        self.layer.neurons[2].weights = [0.3, -0.5]
        self.layer.neurons[2].bias = 0

    def test_output_dimensions(self):
        outputs = self.layer.forward([2, 3])

        self.assertIsInstance(outputs, list)
        self.assertEqual(len(outputs), 3)

    def test_numerical_accuracy(self):
        outputs = self.layer.forward([2, 3])
        expected = [1.7, 1.4, 0]

        self.assertEqual(len(outputs), len(expected))

        for actual, target in zip(outputs, expected):
            self.assertAlmostEqual(actual, target)

    def test_zero_inputs(self):
        outputs = self.layer.forward([0, 0])
        expected = [0.1, 0, 0]

        for actual, target in zip(outputs, expected):
            self.assertAlmostEqual(actual, target)

    def test_negative_inputs(self):
        outputs = self.layer.forward([-2, -3])
        expected = [0, 0, 0.9]

        for actual, target in zip(outputs, expected):
            self.assertAlmostEqual(actual, target)

    def test_single_neuron(self):
        layer = Layer(2, 1, identity)

        layer.neurons[0].weights = [2, -1]
        layer.neurons[0].bias = 0.5

        self.assertEqual(layer.forward([2, 3]), [1.5])

    def test_sigmoid_activation(self):
        layer = Layer(2, 2, sigmoid)

        layer.neurons[0].weights = [1, -1]
        layer.neurons[0].bias = 0

        layer.neurons[1].weights = [0.5, 0.5]
        layer.neurons[1].bias = 0

        outputs = layer.forward([2, 2])

        self.assertEqual(len(outputs), 2)
        self.assertAlmostEqual(outputs[0], 0.5)
        self.assertAlmostEqual(outputs[1], 0.880797078)

    def test_invalid_inputs(self):
        invalid_inputs = [
            [],
            [2],
            [2, 3, 4]
        ]

        for inputs in invalid_inputs:
            with self.subTest(inputs=inputs):
                self.assertRaises(
                    ValueError,
                    self.layer.forward,
                    inputs
                )

    def test_repeatability(self):
        prediction1 = self.layer.forward([2, 3])
        prediction2 = self.layer.forward([2, 3])

        self.assertEqual(prediction1, prediction2)

    def test_input_preservation(self):
        inputs = [2, 3]
        original_inputs = inputs.copy()

        self.layer.forward(inputs)

        self.assertEqual(inputs, original_inputs)

    def _collect_parameters(self):
        parameters = []

        for neuron in self.layer.neurons:
            parameters.append(
                (neuron.weights.copy(), neuron.bias)
            )

        return parameters

    def test_parameter_preservation(self):
        original_parameters = self._collect_parameters()

        self.layer.forward([2, 3])

        current_parameters = self._collect_parameters()

        self.assertEqual(
            original_parameters,
            current_parameters
        )


if __name__ == "__main__":
    unittest.main()
