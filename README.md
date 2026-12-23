# Neural Net From Scratch

A zero-dependency neural network implementation built entirely in Python using only the standard library.

This project is an exploration of how neural networks work internally, implementing their fundamental components without relying on external machine learning frameworks or numerical computing libraries.

The goal is to understand the mechanics behind neural networks by building them from the ground up.

## Features

- **Neurons** — Weighted inputs, biases, activation outputs, and gradient calculations.
- **Layers** — Groups of neurons with configurable activation functions.
- **Neural Networks** — Layer composition, forward propagation, and backpropagation.
- **Activation Functions** — Linear, Binary Step, Sigmoid, Tanh, ReLU, Leaky ReLU, ELU, Softplus, Swish, GELU, and Softmax.
- **Loss Functions** — Mean Squared Error (MSE) and Categorical Cross-Entropy.
- **Optimizers** — Stochastic Gradient Descent (SGD).
- **Normalizers** — Utilities for preparing input data.
- **Model Persistence** — Save and restore network configurations and learned parameters using JSON.

## Project Structure

```text
neural-net-from-scratch/
│
├── datasets/
│   ├── cleaned/
│   └── raw/
│
├── snapshots/
│   └── penguin-classification/
│
├── activation_functions.py
├── layer.py
├── loss_functions.py
├── neural_network.py
├── neuron.py
├── normalizers.py
└── optimizers.py
```

## Getting Started

### Requirements

- Python 3.10 or newer
- No third-party dependencies

### Basic Usage

Create a simple neural network:

```python
from activation_functions import ReLU, Linear
from layer import Layer
from neural_network import NeuralNetwork

network = NeuralNetwork()

network.add_layer(Layer(ReLU, 4))
network.add_layer(Layer(Linear, 2))

inputs = [1.0, 2.0, 3.0]

predictions = network.forward(inputs)

print(predictions)
```

The network initializes its neuron weights when it first processes an input.

### Training

The core exposes the operations needed to implement a training loop:

1. Forward propagation to generate predictions.
2. Loss calculation to evaluate predictions.
3. Backpropagation to calculate gradients.
4. Optimizer updates to adjust weights and biases.

The training process can be assembled manually using the provided components.

## Implemented Components

| Component | Responsibility |
|---|---|
| `Neuron` | Processes weighted inputs and calculates gradients. |
| `Layer` | Manages neurons and propagates information. |
| `NeuralNetwork` | Connects layers and coordinates forward and backward propagation. |
| `Activation Functions` | Introduces non-linearity and controls neuron outputs. |
| `Loss Functions` | Measures prediction errors and calculates loss derivatives. |
| `Optimizers` | Updates network parameters using calculated gradients. |
| `Normalizers` | Prepares input features for processing. |

## Model Persistence

Networks can be saved to and restored from JSON files.

```python
# Save a network
network.save("snapshots/my-experiment")

# Restore a network
restored_network = NeuralNetwork.load("snapshots/my-experiment/model.json")
```

The actual filename returned by `save()` is timestamp-based, so use the returned path when loading the saved model.

## Project Status

This project is actively evolving as I explore machine learning and neural network fundamentals.

New components, improvements, experiments, and datasets may be introduced as development progresses.

**This is an educational project, not a production-ready machine learning framework.**

## Philosophy

Build it to understand it.

Rather than treating machine learning as a black box, this project aims to explore the mechanisms responsible for learning, prediction, and optimization through hands-on implementation.

---

*Built with Python, curiosity, and a lot of experimentation.*