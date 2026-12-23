
from math import log
from abc import ABC, abstractmethod


class LossFunction(ABC):
    @staticmethod
    @abstractmethod
    def compute(predictions: list[float], targets: list[float]) -> float:
        raise NotImplementedError

    @staticmethod
    @abstractmethod
    def compute_derivative(
        predictions: list[float],
        targets: list[float],
    ) -> list[float]:
        raise NotImplementedError


class MSE(LossFunction):
    @staticmethod
    def compute(predictions: list[float], targets: list[float]) -> float:
        if len(predictions) != len(targets):
            raise ValueError("Prediction dimensions do not match targets.")

        if not predictions:
            raise ValueError("Predictions cannot be empty.")

        total = 0.0

        for prediction, target in zip(predictions, targets):
            total += (prediction - target) ** 2

        return total / len(predictions)

    @staticmethod
    def compute_derivative(
        predictions: list[float],
        targets: list[float],
    ) -> list[float]:
        if len(predictions) != len(targets):
            raise ValueError("Prediction dimensions do not match targets.")

        if not predictions:
            raise ValueError("Predictions cannot be empty.")

        count = len(predictions)

        return [
            2 * (prediction - target) / count
            for prediction, target in zip(predictions, targets)
        ]


class CategoricalCrossEntropy(LossFunction):
    EPSILON = 1e-12

    @staticmethod
    def compute(predictions: list[float], targets: list[float]) -> float:
        if len(predictions) != len(targets):
            raise ValueError("Prediction dimensions do not match targets.")

        if not predictions:
            raise ValueError("Predictions cannot be empty.")

        total = 0.0

        for prediction, target in zip(predictions, targets):
            prediction = max(
                CategoricalCrossEntropy.EPSILON,
                min(1.0, prediction),
            )

            total -= target * log(prediction)

        return total

    @staticmethod
    def compute_derivative(
        predictions: list[float],
        targets: list[float],
    ) -> list[float]:
        if len(predictions) != len(targets):
            raise ValueError("Prediction dimensions do not match targets.")

        if not predictions:
            raise ValueError("Predictions cannot be empty.")

        return [
            -target / max(
                CategoricalCrossEntropy.EPSILON,
                min(1.0, prediction),
            )
            for prediction, target in zip(predictions, targets)
        ]
