from typing import Any
from random import uniform

from neural_network.activation_functions import ActivationPair, ActivationPairConverter

class Neuron:
    def __init__(self, activation: type[ActivationPair]) -> None:
        self.activation = activation
        self.weights: list[float] = []
        self.weight_gradients: list[float] = []
        self.bias: float = 0.0
        self.bias_gradient: float = 0.0
        self.biased_output: float = 0.0
        self.activation_output: float = 0.0
        
    def to_dict(self) -> dict[str, Any]:
        return {
            "activation": ActivationPairConverter.to_string(self.activation),
            "weights": self.weights,
            "bias": self.bias,
        }
    
    @staticmethod
    def from_dict(neuron_dict: dict) -> "Neuron":
        neuron = Neuron(ActivationPairConverter.to_type(neuron_dict["activation"]))
        neuron.weights = neuron_dict["weights"]
        neuron.bias = neuron_dict["bias"]
        
        return neuron
    
    def forward(self, inputs: list[float]) -> float:
        if not self.weights:
            for _ in inputs:
                self.weights.append(uniform(-0.5, 0.5))
                
        if self.weights and len(self.weights) != len(inputs):
            raise ValueError("Input dimensions do not match neuron weights.")
        
        output = []
        
        for input_, weight in zip(inputs, self.weights):
            output.append(input_ * weight)
        
        self.biased_output = sum(output) + self.bias
        self.activation_output = self.activation.compute(self.biased_output)

        return self.activation_output
        
    def backward(self, inputs: list[float], incoming_gradient: float) -> list[float]:
        activation_gradient = self.activation.compute_derivative(self.biased_output)
        gradient = incoming_gradient * activation_gradient
        self.weight_gradients = []
        
        for input_ in inputs:
            self.weight_gradients.append(gradient * input_)

        self.bias_gradient = gradient
        input_gradients = []
        
        for weight in self.weights:
            input_gradients.append(gradient * weight)

        return input_gradients
