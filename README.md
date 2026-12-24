# Neural Network From Scratch

A zero-dependency neural network implementation built entirely with Python's standard library.

This project explores the fundamentals of neural networks by implementing their core mechanisms from the ground up — without relying on external machine learning frameworks or numerical computing libraries.

The goal is simple: understand how neural networks actually work by building one.

## Overview

What started as an experiment with individual artificial neurons gradually evolved into a modular neural network implementation capable of training and performing classification tasks.

Rather than hiding the underlying mechanics behind high-level abstractions, this project implements the essential building blocks explicitly:

- Neurons and fully connected layers
- Forward propagation
- Backpropagation
- Gradient calculation
- Activation and loss functions
- Optimization
- Model persistence

The project also includes experiments using real-world datasets to evaluate the implementation beyond simple demonstrations.

## Features

### Neural Network Architecture

- Artificial neuron implementation
- Fully connected layers
- Configurable network composition
- Forward propagation
- Backpropagation
- Weight and bias gradient calculations

### Activation Functions

Implemented activation functions include:

- Linear
- Binary Step
- Sigmoid
- Tanh
- ReLU
- Leaky ReLU
- ELU
- Softplus
- Swish
- GELU
- Softmax

### Loss Functions

- Mean Squared Error (MSE)
- Categorical Cross-Entropy

### Optimization

- Stochastic Gradient Descent (SGD)

### Additional Capabilities

- Input data normalization
- JSON-based model persistence
- Model saving and restoration
- Configurable neural network experiments

## Project Structure

The codebase is organized into two primary directories:

```text
neural-net-from-scratch/
│
├── models/
│
├── neural_network/
│
├── .gitignore
└── README.md
```

| Directory | Responsibility |
|---|---|
| `models/` | Model-related implementations and artifacts |
| `neural_network/` | Core neural network implementation |

The separation keeps the neural network's underlying implementation distinct from the models built using it.

## Getting Started

### Requirements

- Python 3.10 or newer
- No third-party dependencies

### Clone the Repository

```bash
git clone https://github.com/DarylAdvincula/neural-net-from-scratch.git

cd neural-net-from-scratch
```

### Running Experiments

Explore the model implementations and experiment code inside the repository.

The project is designed to make the underlying neural network components accessible for experimentation and further development.

## Experiments

The implementation has been tested against classification problems using real-world datasets.

### Banknote Authentication

A binary classification experiment using the Banknote Authentication dataset.

The objective is to distinguish authentic and forged banknotes using numerical features extracted from banknote images.

### Palmer Penguins

A multiclass classification experiment using the Palmer Penguins dataset.

The objective is to identify penguin species based on physical measurements.

These experiments demonstrate the implementation's ability to learn from numerical data and perform classification beyond manually constructed examples.

## How Neural Network Training Works

The implementation follows the fundamental neural network training process:

1. **Forward Propagation** — Pass input data through the network to generate predictions.
2. **Loss Calculation** — Measure the difference between predictions and expected outputs.
3. **Backpropagation** — Calculate gradients by propagating error information backward through the network.
4. **Optimization** — Update weights and biases using the calculated gradients.
5. **Iteration** — Repeat the process to improve the network's predictions.

Each stage is implemented explicitly to make the learning process easier to inspect and understand.

## Model Persistence

The project supports saving and restoring trained neural networks through JSON-based serialization.

This allows model configurations and learned parameters to be preserved and reused without training the network again.

## Design Philosophy

**Build it to understand it.**

This project prioritizes understanding the internal mechanics of neural networks over providing a production-ready machine learning framework.

Every component exists as an opportunity to explore how neural networks process information, calculate errors, propagate gradients, and learn from data.

The implementation intentionally avoids external machine learning frameworks and numerical computing libraries.

## Project Status

This project is an ongoing exploration of machine learning and neural network fundamentals.

Future development may include:

- Additional optimization algorithms
- More loss functions
- Improved initialization strategies
- Additional neural network architectures
- Performance improvements
- A Rust implementation

## License

See the repository for licensing information.

---

Built with Python, curiosity, and a lot of experimentation.