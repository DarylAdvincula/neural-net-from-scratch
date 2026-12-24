from typing import Any
from pathlib import Path
from json import dump, load
from datetime import datetime

from neural_network.layer import Layer
from neural_network.optimizers import SGD


class NeuralNetwork:
    def __init__(self) -> None:
        self.layers: list[Layer] = []
        self.layer_inputs: list[list[float]] = []
        
    def to_dict(self) -> dict[str, list[dict[str, Any]]]:
        return {"layers": [layer.to_dict() for layer in self.layers]}

    def save(
        self,
        save_dir: Path | str | None = None,
        mkdir_if_missing: bool = True,
    ) -> Path:
        if isinstance(save_dir, str):
            save_dir = Path(save_dir)

        if save_dir is not None:
            if save_dir.exists():
                if not save_dir.is_dir():
                    raise ValueError("Invalid save directory")
            else:
                if not mkdir_if_missing:
                    raise ValueError("Save directory does not exist")

                save_dir.mkdir(parents=True, exist_ok=True)
        else:
            save_dir = Path(__file__).parent

        network_dict = {
            "layers": [
                layer.to_dict()
                for layer in self.layers
            ]
        }

        network_save_file = (
            save_dir /
            (datetime.now().strftime("%d%m%Y%H%M%S") + ".json")
        )

        with open(network_save_file, "w", encoding="utf-8") as network:
            dump(network_dict, network, indent=4)

        return network_save_file

    @staticmethod
    def load(network_path: Path | str) -> "NeuralNetwork":
        if isinstance(network_path, str):
            network_path = Path(network_path).resolve()

        if not network_path.exists() or network_path.is_dir():
            raise ValueError("Invalid neural network load path")

        neural_network = NeuralNetwork()

        with open(network_path, encoding="utf-8") as network:
            network_dict = load(network)

        neural_network.layers = [
            Layer.from_dict(layer)
            for layer in network_dict["layers"]
        ]

        return neural_network

    def add_layer(self, layer: Layer) -> None:
        self.layers.append(layer)

    def forward(self, inputs: list[float]) -> list[float]:
        if not self.layers:
            raise RuntimeError("Layers aren't configured.")

        self.layer_inputs.clear()

        for layer in self.layers:
            self.layer_inputs.append(inputs)
            inputs = layer.forward(inputs)

        return inputs

    def backward(self, gradients: list[float]) -> list[float]:
        if len(gradients) != len(self.layers[-1].neurons):
            raise ValueError("Gradient dimensions do not match output layer.")

        for layer, inputs in zip(
            reversed(self.layers),
            reversed(self.layer_inputs),
        ):
            gradients = layer.backward(inputs, gradients)

        return gradients

    def update(self, optimizer: SGD) -> None:
        for layer in self.layers:
            for neuron in layer.neurons:
                neuron.weights = optimizer.update(
                    neuron.weights,
                    neuron.weight_gradients,
                )

                neuron.bias = optimizer.update(
                    [neuron.bias],
                    [neuron.bias_gradient],
                )[0]
