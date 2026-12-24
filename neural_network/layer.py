from typing import Any

from neural_network.neuron import Neuron
from neural_network.activation_functions import ActivationPair, ActivationPairConverter

class Layer:
    def __init__(
        self,
        activation: type[ActivationPair],
        neurons: int,
        output_activation=None,
    ) -> None:
        self.activation = activation
        self.output_activation = output_activation
        self.neuron_count = neurons
        self.neurons: list[Neuron] = []

    def to_dict(self) -> dict[str, dict[str, Any]]:
        return {
            "activation": ActivationPairConverter.to_string(self.activation),
            "output_activation": (
                ActivationPairConverter.to_string(self.output_activation)
                if self.output_activation is not None
                else None
            ),
            "neurons": [
                neuron.to_dict()
                for neuron in self.neurons
            ],
        }

    @staticmethod
    def from_dict(layer_dict: dict) -> "Layer":
        output_activation_name = layer_dict.get("output_activation")

        layer = Layer(
            ActivationPairConverter.to_type(layer_dict["activation"]),
            len(layer_dict["neurons"]),
            (
                ActivationPairConverter.to_type(output_activation_name)
                if output_activation_name
                else None
            ),
        )

        layer.neurons = [
            Neuron.from_dict(neuron_dict)
            for neuron_dict in layer_dict["neurons"]
        ]

        return layer

    def forward(self, inputs: list[float]) -> list[float]:
        if not self.neurons:
            for _ in range(self.neuron_count):
                self.neurons.append(Neuron(self.activation))

        output = [
            neuron.forward(inputs)
            for neuron in self.neurons
        ]

        if self.output_activation is not None:
            output = self.output_activation.compute(output)

        return output

    def backward(
        self,
        inputs: list[float],
        gradients: list[float],
    ) -> list[float]:
        if len(gradients) != len(self.neurons):
            raise ValueError("Gradient dimensions do not match neurons.")

        result = [
            neuron.backward(inputs, gradient)
            for neuron, gradient in zip(self.neurons, gradients)
        ]

        return [
            sum(gradients_)
            for gradients_ in zip(*result)
        ]
