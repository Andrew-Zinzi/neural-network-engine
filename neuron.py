from activations import identity

class Neuron:
    def __init__(self, weights, bias=0, activation=identity):
        self.weights =  weights
        self.bias = bias
        self.activation = activation

    def forward(self, inputs):
        if len(inputs) != len(self.weights):
            raise ValueError('inputs must have the same length as weights')

        output = 0
        for i in range(len(inputs)):
            output += self.weights[i] * inputs[i]

        return self.activation(output + self.bias)

    def __str__(self):
        return f"Weights: {self.weights}\nBias: {self.bias}"