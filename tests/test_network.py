import unittest
import copy
from network import NeuralNetwork
from layer import Layer
from activations import relu, sigmoid, tanh, identity
from losses import mse, mae, bce


class TestNeuralNetworkConstructor(unittest.TestCase):

    def test_01_basic_architecture(self):
        nn = NeuralNetwork([2, 3, 1], [relu, identity])

        self.assertEqual(len(nn.layers), 2)
        self.assertEqual(nn.input_dimensions, 2)
        self.assertEqual(nn.output_dimensions, 1)

    def test_02_layer_types(self):
        nn = NeuralNetwork([2, 3, 1])

        for layer in nn.layers:
            self.assertIsInstance(layer, Layer)

    def test_03_neuron_counts(self):
        nn = NeuralNetwork([2, 4, 3, 1])

        self.assertEqual(len(nn.layers[0].neurons), 4)
        self.assertEqual(len(nn.layers[1].neurons), 3)
        self.assertEqual(len(nn.layers[2].neurons), 1)

    def test_04_weight_dimensions(self):
        architecture = [2, 4, 3, 1]
        nn = NeuralNetwork(architecture)

        for i, layer in enumerate(nn.layers):
            for neuron in layer.neurons:
                self.assertEqual(
                    len(neuron.weights), architecture[i]
                )

    def test_05_activation_functions(self):
        activations = [relu, tanh, sigmoid]
        nn = NeuralNetwork([2, 4, 3, 1], activations)

        for i, layer in enumerate(nn.layers):
            for neuron in layer.neurons:
                self.assertIs(neuron.activation, activations[i])

    def test_06_single_layer(self):
        nn = NeuralNetwork([2, 1], [identity])

        self.assertEqual(len(nn.layers), 1)
        self.assertEqual(len(nn.layers[0].neurons), 1)
        self.assertEqual(len(nn.layers[0].neurons[0].weights), 2)

    def test_07_empty_architecture(self):
        self.assertRaises(ValueError, NeuralNetwork, [])

    def test_08_insufficient_dimensions(self):
        self.assertRaises(ValueError, NeuralNetwork, [2])

    def test_09_non_integer_dimensions(self):
        for architecture in ([2, 3.5, 1], [2, "3", 1], [True, 1]):
            with self.subTest(architecture=architecture):
                self.assertRaises(
                    ValueError, NeuralNetwork, architecture
                )

    def test_10_zero_dimensions(self):
        self.assertRaises(ValueError, NeuralNetwork, [2, 0, 1])

    def test_11_negative_dimensions(self):
        self.assertRaises(ValueError, NeuralNetwork, [2, -3, 1])

    def test_12_too_few_activations(self):
        self.assertRaises(
            ValueError,
            NeuralNetwork,
            [2, 3, 1],
            [relu]
        )

    def test_13_too_many_activations(self):
        self.assertRaises(
            ValueError,
            NeuralNetwork,
            [2, 3, 1],
            [relu, relu, sigmoid]
        )

    def test_14_invalid_activation(self):
        self.assertRaises(
            ValueError,
            NeuralNetwork,
            [2, 3, 1],
            [relu, "sigmoid"]
        )

    def test_15_stored_dimensions(self):
        nn = NeuralNetwork([5, 8, 4, 2])

        self.assertEqual(nn.input_dimensions, 5)
        self.assertEqual(nn.output_dimensions, 2)


class TestNeuralNetworkForward(unittest.TestCase):

    def setUp(self):
        self.nn = NeuralNetwork(
            [2, 2, 2, 1],
            [relu, relu, identity]
        )

        # Layer 1
        self.nn.layers[0].neurons[0].weights = [0.5, 1]
        self.nn.layers[0].neurons[0].bias = 0

        self.nn.layers[0].neurons[1].weights = [-1, 0.5]
        self.nn.layers[0].neurons[1].bias = 1

        # Layer 2
        self.nn.layers[1].neurons[0].weights = [1, 0.5]
        self.nn.layers[1].neurons[0].bias = 0.5

        self.nn.layers[1].neurons[1].weights = [-0.5, 1]
        self.nn.layers[1].neurons[1].bias = 1

        # Layer 3
        self.nn.layers[2].neurons[0].weights = [2, -1]
        self.nn.layers[2].neurons[0].bias = 0.5

    def test_positive_inputs(self):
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
                parameters.append(
                    (neuron.weights.copy(), neuron.bias)
                )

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

class TestNeuralNetworkEvaluate(unittest.TestCase):
    def setUp(self):
        # Default deterministic network:
        # Architecture [2, 1], identity activation, weights [2, -1], bias 0.5
        # y_hat = 2 * x1 - x2 + 0.5
        self.nn = NeuralNetwork([2, 1], [identity])
        self.nn.layers[0].neurons[0].weights = [2, -1]
        self.nn.layers[0].neurons[0].bias = 0.5

        # Shared dataset from Test 2 (also used in Tests 5 and 7)
        self.test2_inputs = [[2, 3], [1, 4], [5, 2]]
        self.test2_targets = [[2], [0], [10]]

        # Shared dataset and loss from Steps 5 & 6 (Tests 10-20)
        self.eval_inputs = [[2, 3], [1, 4], [5, 2]]
        self.eval_targets = [[2], [0], [10]]

    def _collect_parameters(self, network):
        return [
            {
                "weights": list(neuron.weights),
                "bias": neuron.bias,
            }
            for layer in network.layers
            for neuron in layer.neurons
        ]

    def test_single_sample(self):
        loss = self.nn.evaluate([[2, 3]], [[2]], mse)
        self.assertAlmostEqual(loss, 0.25, places=6)

    def test_multiple_samples(self):
        loss = self.nn.evaluate(self.test2_inputs, self.test2_targets, mse)
        self.assertAlmostEqual(loss, 4.75 / 3, places=6)

    def test_perfect_predictions(self):
        inputs = [[2, 3], [1, 4], [5, 2]]
        targets = [[1.5], [-1.5], [8.5]]
        loss = self.nn.evaluate(inputs, targets, mse)
        self.assertAlmostEqual(loss, 0.0, places=6)

    def test_negative_and_zero_inputs(self):
        inputs = [[-2, -3], [0, 0], [-1, 4]]
        targets = [[0], [0], [-5]]
        loss = self.nn.evaluate(inputs, targets, mse)
        self.assertAlmostEqual(loss, 0.25, places=6)

    def test_mae_evaluation(self):
        loss = self.nn.evaluate(self.test2_inputs, self.test2_targets, mae)
        self.assertAlmostEqual(loss, 3.5 / 3, places=6)

    def test_bce_evaluation(self):
        sig_net = NeuralNetwork([2, 1], [sigmoid])
        sig_net.layers[0].neurons[0].weights = [1, -1]
        sig_net.layers[0].neurons[0].bias = 0

        inputs = [[2, 1], [1, 2], [3, 1]]
        targets = [[1], [0], [1]]
        loss = sig_net.evaluate(inputs, targets, bce)
        self.assertAlmostEqual(loss, 0.251150462, places=6)

    def test_custom_loss_function(self):
        def max_absolute_error(predictions, targets):
            preds = predictions if isinstance(predictions, (list, tuple)) else [predictions]
            targs = targets if isinstance(targets, (list, tuple)) else [targets]
            return max(abs(p - t) for p, t in zip(preds, targs))

        loss = self.nn.evaluate(self.test2_inputs, self.test2_targets, max_absolute_error)
        self.assertAlmostEqual(loss, 3.5 / 3, places=6)

    def test_deep_network_evaluation(self):
        deep_net = NeuralNetwork([2, 2, 2, 1], [relu, relu, identity])

        # Layer 1
        deep_net.layers[0].neurons[0].weights = [0.5, 1]
        deep_net.layers[0].neurons[0].bias = 0
        deep_net.layers[0].neurons[1].weights = [-1, 0.5]
        deep_net.layers[0].neurons[1].bias = 1

        # Layer 2
        deep_net.layers[1].neurons[0].weights = [1, 0.5]
        deep_net.layers[1].neurons[0].bias = 0.5
        deep_net.layers[1].neurons[1].weights = [-0.5, 1]
        deep_net.layers[1].neurons[1].bias = 1

        # Layer 3
        deep_net.layers[2].neurons[0].weights = [2, -1]
        deep_net.layers[2].neurons[0].bias = 0.5

        inputs = [[2, 3], [0, 0], [-2, -3]]
        targets = [[8], [1], [0]]
        loss = deep_net.evaluate(inputs, targets, mse)
        self.assertAlmostEqual(loss, 1.5, places=6)

    def test_multiple_output_evaluation(self):
        multi_net = NeuralNetwork([3, 2], [identity])
        multi_net.layers[0].neurons[0].weights = [1, 2, -1]
        multi_net.layers[0].neurons[0].bias = 0
        multi_net.layers[0].neurons[1].weights = [-1, 1, 2]
        multi_net.layers[0].neurons[1].bias = 1

        inputs = [[2, 3, 1], [1, 0, 2], [0, 0, 0]]
        targets = [[5, 3], [0, 2], [1, 1]]
        loss = multi_net.evaluate(inputs, targets, mse)
        self.assertAlmostEqual(loss, 5.5 / 3, places=6)

    def test_unequal_sample_counts(self):
        with self.assertRaises(ValueError):
            self.nn.evaluate([[2, 3], [1, 4]], [[2]], mse)

    def test_empty_dataset(self):
        with self.assertRaises(ValueError):
            self.nn.evaluate([], [], mse)

    def test_invalid_loss_function(self):
        with self.assertRaises(ValueError):
            self.nn.evaluate([[2, 3]], [[2]], "mse")

    def test_too_few_input_features(self):
        with self.assertRaises(ValueError):
            self.nn.evaluate([[2]], [[2]], mse)

    def test_too_many_input_features(self):
        with self.assertRaises(ValueError):
            self.nn.evaluate([[2, 3, 4]], [[2]], mse)

    def test_invalid_target_dimensions(self):
        with self.assertRaises(ValueError):
            self.nn.evaluate([[2, 3]], [[2, 4]], mse)

    def test_invalid_bce_target(self):
        sig_net = NeuralNetwork([2, 1], [sigmoid])
        sig_net.layers[0].neurons[0].weights = [1, -1]
        sig_net.layers[0].neurons[0].bias = 0

        with self.assertRaises(ValueError):
            sig_net.evaluate([[2, 1]], [[3]], bce)

    def test_repeatability(self):
        loss_1 = self.nn.evaluate(self.eval_inputs, self.eval_targets, mse)
        loss_2 = self.nn.evaluate(self.eval_inputs, self.eval_targets, mse)
        loss_3 = self.nn.evaluate(self.eval_inputs, self.eval_targets, mse)

        self.assertAlmostEqual(loss_1, loss_2, places=6)
        self.assertAlmostEqual(loss_2, loss_3, places=6)

    def test_input_preservation(self):
        inputs_snapshot = copy.deepcopy(self.eval_inputs)
        self.nn.evaluate(self.eval_inputs, self.eval_targets, mse)
        self.assertEqual(self.eval_inputs, inputs_snapshot)

    def test_target_preservation(self):
        targets_snapshot = copy.deepcopy(self.eval_targets)
        self.nn.evaluate(self.eval_inputs, self.eval_targets, mse)
        self.assertEqual(self.eval_targets, targets_snapshot)

    def test_parameter_preservation(self):
        before_params = self._collect_parameters(self.nn)
        self.nn.evaluate(self.eval_inputs, self.eval_targets, mse)
        after_params = self._collect_parameters(self.nn)
        self.assertEqual(after_params, before_params)