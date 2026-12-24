import csv
import json
from pathlib import Path
from random import Random

from neural_network.loss_functions import CategoricalCrossEntropy
from neural_network.neural_network import NeuralNetwork
from neural_network.normalizers import StandardScaler


# Configuration
BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "datasets" / "cleaned" / "penguins.csv"
MODEL_PATH = BASE_DIR / "saves" / "20261223153559.json"
SCALER_PATH = BASE_DIR / "saves" / "20261223153559-scaler.json"

RANDOM_SEED = 42
TRAINING_RATIO = 0.8

FEATURE_COUNT = 4
CLASS_COUNT = 3

SPECIES = {
    0: "Adelie",
    1: "Chinstrap",
    2: "Gentoo",
}


# Dataset loading

def load_dataset() -> list[tuple[list[float], list[float]]]:
    dataset = []

    with DATASET_PATH.open("r", newline="") as file:
        reader = csv.reader(file)

        for row in reader:
            inputs = [
                float(value)
                for value in row[:FEATURE_COUNT]
            ]

            label = int(row[FEATURE_COUNT])

            targets = [0.0] * CLASS_COUNT
            targets[label] = 1.0

            dataset.append((inputs, targets))

    return dataset


# Recreate training split
def split_dataset(dataset: list[tuple[list[float], list[float]]]) -> tuple[list[tuple[list[float], list[float]]], list[tuple[list[float], list[float]]],]:
    rng = Random(RANDOM_SEED)

    classes = {
        label: []
        for label in SPECIES
    }

    for sample in dataset:
        label = sample[1].index(1.0)
        classes[label].append(sample)

    training_data = []
    testing_data = []

    for samples in classes.values():
        rng.shuffle(samples)

        split_index = int(len(samples) * TRAINING_RATIO)

        training_data.extend(samples[:split_index])
        testing_data.extend(samples[split_index:])

    rng.shuffle(training_data)
    rng.shuffle(testing_data)

    return training_data, testing_data


# Load scaler
def load_scaler() -> StandardScaler:
    with SCALER_PATH.open("r") as file:
        scaler_dict = json.load(file)

    scaler = StandardScaler()
    scaler.means = scaler_dict["means"]
    scaler.standard_deviations = scaler_dict["standard_deviations"]

    return scaler


# Evaluation
def main():
    dataset = load_dataset()

    _, testing_data = split_dataset(dataset)

    network = NeuralNetwork.load(MODEL_PATH)
    scaler = load_scaler()

    loss_function = CategoricalCrossEntropy()

    correct = 0
    incorrect = 0
    total_loss = 0.0

    confusion_matrix = [
        [0 for _ in range(CLASS_COUNT)]
        for _ in range(CLASS_COUNT)
    ]

    class_correct = [0] * CLASS_COUNT
    class_total = [0] * CLASS_COUNT

    print("Penguin Classification Evaluation")
    print("---------------------------------")
    print(f"Testing samples: {len(testing_data)}")

    for inputs, targets in testing_data:
        inputs = scaler.transform(inputs)

        predictions = network.forward(inputs)

        actual = targets.index(1.0)
        predicted = predictions.index(max(predictions))

        loss = loss_function.compute(predictions, targets)
        total_loss += loss

        confusion_matrix[actual][predicted] += 1
        class_total[actual] += 1

        if predicted == actual:
            correct += 1
            class_correct[actual] += 1
        else:
            incorrect += 1

    average_loss = total_loss / len(testing_data)
    accuracy = correct / len(testing_data) * 100

    print("\nEvaluation Results")
    print("------------------")
    print(f"Testing samples: {len(testing_data)}")
    print(f"Correct: {correct}")
    print(f"Incorrect: {incorrect}")
    print(f"Testing loss: {average_loss:.6f}")
    print(f"Accuracy: {accuracy:.2f}%")

    print("\nPer-Class Accuracy")
    print("------------------")

    for label, species in SPECIES.items():
        class_accuracy = (
            class_correct[label] / class_total[label] * 100
            if class_total[label] > 0
            else 0.0
        )

        print(
            f"{species}: "
            f"{class_correct[label]}/{class_total[label]} "
            f"({class_accuracy:.2f}%)"
        )

    print("\nConfusion Matrix")
    print("----------------")

    header = "Actual / Predicted".ljust(20)

    for species in SPECIES.values():
        header += species.rjust(12)

    print(header)

    for actual, species in SPECIES.items():
        row = species.ljust(20)

        for predicted in range(CLASS_COUNT):
            row += str(confusion_matrix[actual][predicted]).rjust(12)

        print(row)
