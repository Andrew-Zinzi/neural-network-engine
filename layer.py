from activations import identity
from neuron import Neuron
import random

class Layer:
    def __init__(self, num_inputs, num_neurons, activation_function=identity):
        if type(num_inputs) is not int or type(num_neurons) is not int:
            raise ValueError("num_inputs and num_neurons must be integers")
        if num_neurons <= 0 or num_inputs <= 0:
            raise ValueError("num_neurons and num_inputs must be positive")
        self.num_inputs = num_inputs
        self.neurons = [
            Neuron(
                [random.uniform(-1.0, 1.0) for _ in range(num_inputs)],
                activation=activation_function) for _ in range(num_neurons)
        ]

    def forward(self, inputs):
        if len(inputs) != self.num_inputs:
            raise ValueError("inputs must have equal length of num_inputs")

        return [neuron.forward(inputs) for neuron in self.neurons]