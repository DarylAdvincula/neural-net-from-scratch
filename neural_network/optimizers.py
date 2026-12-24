class SGD:
    def __init__(self, learning_rate: float = 0.01) -> None:
        self.learning_rate = learning_rate

    def update(
        self,
        parameters: list[float],
        gradients: list[float]
    ) -> list[float]:
        if len(parameters) != len(gradients):
            raise ValueError("Parameter and gradient dimensions do not match.")

        updated = []

        for parameter, gradient in zip(parameters, gradients):
            updated.append(parameter - self.learning_rate * gradient)

        return updated

