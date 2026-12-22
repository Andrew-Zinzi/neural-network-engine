class Neuron:
    def __init__(self, weights, bias=0):
        self.weights =  weights
        self.bias = bias

    def forward(self, inputs):
        if len(inputs) != len(self.weights):
            raise ValueError('inputs must have the same length as weights')

        output = 0
        for i in range(len(inputs)):
            output += self.weights[i] * inputs[i]

        return output + self.bias