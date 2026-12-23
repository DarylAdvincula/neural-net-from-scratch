from math import sqrt

class StandardScaler:
    def __init__(self) -> None:
        self.means: list[float] = []
        self.standard_deviations: list[float] = []

    def fit(self, dataset: list[list[float]]) -> None:
        feature_count = len(dataset[0])
        sample_count = len(dataset)

        self.means = []
        self.standard_deviations = []

        for feature_index in range(feature_count):
            values = [
                sample[feature_index]
                for sample in dataset
            ]

            mean = sum(values) / sample_count

            variance = sum(
                (value - mean) ** 2
                for value in values
            ) / sample_count

            standard_deviation = sqrt(variance)

            if standard_deviation == 0:
                standard_deviation = 1.0

            self.means.append(mean)
            self.standard_deviations.append(standard_deviation)

    def transform(self, inputs: list[float]) -> list[float]:
        return [
            (value - mean) / standard_deviation
            for value, mean, standard_deviation in zip(
                inputs,
                self.means,
                self.standard_deviations
            )
        ]
