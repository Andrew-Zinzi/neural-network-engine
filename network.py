from layer import Layer
from activations import identity

class NeuralNetwork:
    def __init__(self, architecture, activation_functions=None):
        if len(architecture) < 2:
            raise ValueError("Neural Network must have at least 2 layers")
        for item in architecture:
            if type(item) is not int:
                raise ValueError("Architecture list must have integer values")
            if item <= 0:
                raise ValueError("Architecture dimensions must be positive")

        if activation_functions is None:
            activation_functions = [identity] * (len(architecture) - 1)
        if len(activation_functions) != len(architecture) - 1:
            raise ValueError("Number of activation functions must be one less than the number of layers")
        for func in activation_functions:
            if not callable(func):
                raise ValueError("Activation function must be a valid callable function")

        #store input and output dimensions
        self.input_dimensions = architecture[0]
        self.output_dimensions = architecture[-1]
        self.architecture = architecture[:]
        self.activation_functions = activation_functions[:]

        self.layers = [
            Layer(architecture[i-1], architecture[i], activation_functions[i-1])
            for i in range(1, len(architecture))
        ]

    def forward(self, network_input):
        if len(network_input) != self.input_dimensions:
            raise ValueError("Input dimensions must match the number of inputs")

        for layer in self.layers:
            network_input = layer.forward(network_input)

        return network_input