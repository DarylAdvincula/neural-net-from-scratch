# Neural Network From Scratch

A neural network implementation built from scratch using Python's standard library.

This project explores the fundamental mechanics of neural networks, including neurons, layers, forward propagation, backpropagation, activation functions, loss functions, optimization, and model persistence.

Rather than relying on machine learning frameworks, the goal is to understand how these components work by implementing them directly.

## Project Structure

```text
neural-net-from-scratch/
├── models/
│   └── penguin_classification/
│       ├── datasets/
│       │   ├── cleaned/
│       │   │   └── penguins.csv
│       │   └── raw/
│       │       └── penguins.csv
│       ├── saves/
│       │   ├── <timestamp>-scaler.json
│       │   └── <timestamp>.json
│       ├── __init__.py
│       ├── __main__.py
│       ├── clean.py
│       ├── test.py
│       └── train.py
│
├── neural_network/
│   ├── __init__.py
│   ├── activation_functions.py
│   ├── layer.py
│   ├── loss_functions.py
│   ├── neural_network.py
│   ├── neuron.py
│   ├── normalizers.py
│   └── optimizers.py
│
└── .gitignore
```

### `neural_network/`

Contains the core implementation of the neural network.

| Module | Responsibility |
|---|---|
| `neuron.py` | Individual neuron implementation |
| `layer.py` | Groups neurons into layers |
| `neural_network.py` | Network construction, forward propagation, and training |
| `activation_functions.py` | Activation functions |
| `loss_functions.py` | Loss calculation |
| `optimizers.py` | Parameter optimization |
| `normalizers.py` | Input data normalization |

### `models/`

Contains practical experiments built using the neural network implementation.

Currently, the repository includes:

**Penguin Classification**

A multiclass classification experiment using the Palmer Penguins dataset to classify penguins into their respective species.

The experiment includes:
- Raw and cleaned datasets.
- Dataset cleaning.
- Feature normalization.
- Model training.
- Model evaluation.
- Saved model and scaler artifacts.

## Implemented Features

### Neural Network Fundamentals
- Individual neuron implementation.
- Layer-based network architecture.
- Forward propagation.
- Backpropagation.
- Gradient calculation and parameter updates.

### Activation Functions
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

### Data Processing
- Feature normalization.
- Dataset cleaning.

### Model Persistence
- JSON-based model serialization.
- Saving and loading trained model parameters.
- Persisting normalization parameters separately.

## Requirements

- Python 3.10 or newer.
- No third-party dependencies for the core implementation.

## Running the Penguin Classification Experiment

Run the experiment from the repository root:

```bash
python -m models.penguin_classification
```

The experiment package provides an entry point through `__main__.py`.

Individual scripts are also available for dataset cleaning, training, and evaluation.

## Model Persistence

Trained model parameters and scaler configurations are stored as JSON files inside the experiment's `saves/` directory.

This allows trained models to be loaded without repeating the training process, provided the corresponding model and preprocessing artifacts are available.

## Project Philosophy

**Build it to understand it.**

This project is an exploration of how neural networks work internally. Every component is implemented to make the underlying mechanics easier to inspect, understand, and experiment with.

It is an educational project, not a production-ready machine learning framework.

## Future Direction

- Expand the collection of classification experiments.
- Explore additional neural network architectures.
- Improve training performance.
- Port the implementation to Rust.

---

Built from curiosity, experimentation, and a desire to understand machine learning from the ground up.