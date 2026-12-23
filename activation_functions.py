
from abc import ABC, abstractmethod
from math import exp, tanh, log1p, erf, pi, sqrt

class ActivationPair(ABC):
    @staticmethod
    @abstractmethod
    def compute(x: float) -> float:
        raise NotImplementedError

    @staticmethod
    @abstractmethod
    def compute_derivative(x: float) -> float:
        raise NotImplementedError

class Linear(ActivationPair):
    @staticmethod
    def compute(x: float) -> float:
        return x

    @staticmethod
    def compute_derivative(_x: float) -> float:
        return 1.0

class BinaryStep(ActivationPair):
    @staticmethod
    def compute(x: float) -> float:
        return 1.0 if x >= 0 else 0.0

    @staticmethod
    def compute_derivative(_x: float) -> float:
        return 0.0

class Sigmoid(ActivationPair):
    @staticmethod
    def compute(x: float) -> float:
        if x >= 0:
            return 1.0 / (1.0 + exp(-x))

        ex = exp(x)
        return ex / (1.0 + ex)

    @staticmethod
    def compute_derivative(x: float) -> float:
        output = Sigmoid.compute(x)
        return output * (1.0 - output)

class Tanh(ActivationPair):
    @staticmethod
    def compute(x: float) -> float:
        return tanh(x)

    @staticmethod
    def compute_derivative(x: float) -> float:
        output = Tanh.compute(x)
        return 1.0 - output ** 2

class ReLU(ActivationPair):
    @staticmethod
    def compute(x: float) -> float:
        return max(0.0, x)

    @staticmethod
    def compute_derivative(x: float) -> float:
        return 1.0 if x > 0 else 0.0

class LeakyReLU(ActivationPair):
    alpha = 0.01

    @staticmethod
    def compute(x: float) -> float:
        return x if x >= 0 else LeakyReLU.alpha * x

    @staticmethod
    def compute_derivative(x: float) -> float:
        return 1.0 if x >= 0 else LeakyReLU.alpha

class ELU(ActivationPair):
    alpha = 1.0

    @staticmethod
    def compute(x: float) -> float:
        return x if x > 0 else ELU.alpha * (exp(x) - 1.0)

    @staticmethod
    def compute_derivative(x: float) -> float:
        return 1.0 if x > 0 else ELU.alpha * exp(x)

class Softplus(ActivationPair):
    @staticmethod
    def compute(x: float) -> float:
        return max(x, 0.0) + log1p(exp(-abs(x)))

    @staticmethod
    def compute_derivative(x: float) -> float:
        return Sigmoid.compute(x)

class Swish(ActivationPair):
    @staticmethod
    def compute(x: float) -> float:
        return x * Sigmoid.compute(x)

    @staticmethod
    def compute_derivative(x: float) -> float:
        s = Sigmoid.compute(x)
        return s + x * s * (1.0 - s)

class GELU(ActivationPair):
    @staticmethod
    def compute(x: float) -> float:
        cdf = 0.5 * (1.0 + erf(x / sqrt(2.0)))
        return x * cdf

    @staticmethod
    def compute_derivative(x: float) -> float:
        cdf = 0.5 * (1.0 + erf(x / sqrt(2.0)))
        pdf = exp(-(x ** 2) / 2.0) / sqrt(2.0 * pi)
        return cdf + x * pdf

class Softmax:
    @staticmethod
    def compute(values: list[float]) -> list[float]:
        maximum = max(values)

        exponentials = [
            exp(value - maximum)
            for value in values
        ]

        total = sum(exponentials)

        return [
            value / total
            for value in exponentials
        ]

class ActivationPairConverter:
    @staticmethod
    def to_string(activation: type[ActivationPair]) -> str:
        mapping = {
            Linear: "linear",
            BinaryStep: "binary_step",
            Sigmoid: "sigmoid",
            Tanh: "tanh",
            ReLU: "relu",
            LeakyReLU: "leaky_relu",
            ELU: "elu",
            Softplus: "softplus",
            Swish: "swish",
            GELU: "gelu",
            Softmax: "softmax",
        }

        if activation not in mapping:
            raise ValueError("Invalid activation function")

        return mapping[activation]

    @staticmethod
    def to_type(activation: str) -> type[ActivationPair]:
        mapping = {
            "linear": Linear,
            "binary_step": BinaryStep,
            "sigmoid": Sigmoid,
            "tanh": Tanh,
            "relu": ReLU,
            "leaky_relu": LeakyReLU,
            "elu": ELU,
            "softplus": Softplus,
            "swish": Swish,
            "gelu": GELU,
            "softmax": Softmax,
        }

        if activation not in mapping:
            raise ValueError("Invalid activation function")

        return mapping[activation]
