import csv
import json
from datetime import datetime
from pathlib import Path
from random import Random

from neural_network.activation_functions import LeakyReLU, Softmax, Linear
from neural_network.layer import Layer
from neural_network.loss_functions import CategoricalCrossEntropy
from neural_network.normalizers import StandardScaler
from neural_network.neural_network import NeuralNetwork
from neural_network.optimizers import SGD


# Configuration
BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "datasets" / "cleaned" / "penguins.csv"
MODEL_DIRECTORY = BASE_DIR / "saves"

RANDOM_SEED = 42
TRAINING_RATIO = 0.8

EPOCHS = 2500
LEARNING_RATE = 0.001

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
            inputs = [float(value) for value in row[:FEATURE_COUNT]]
            label = int(row[FEATURE_COUNT])

            target = [0.0] * CLASS_COUNT
            target[label] = 1.0

            dataset.append((inputs, target))

    return dataset


# Stratified splitting

def split_dataset(
    dataset: list[tuple[list[float], list[float]]],
) -> tuple[
    list[tuple[list[float], list[float]]],
    list[tuple[list[float], list[float]]],
]:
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


# Training
def main():
    dataset = load_dataset()

    training_data, testing_data = split_dataset(dataset)

    training_inputs = [sample[0] for sample in training_data]

    scaler = StandardScaler()
    scaler.fit(training_inputs)

    for inputs, _ in training_data:
        inputs[:] = scaler.transform(inputs)

    for inputs, _ in testing_data:
        inputs[:] = scaler.transform(inputs)

    network = NeuralNetwork()

    network.add_layer(Layer(LeakyReLU, 8))
    network.add_layer(Layer(Linear, 3, output_activation=Softmax))

    optimizer = SGD(learning_rate=LEARNING_RATE)
    loss_function = CategoricalCrossEntropy()

    print("Penguin Classification")
    print("----------------------")
    print(f"Total samples: {len(dataset)}")
    print(f"Training samples: {len(training_data)}")
    print(f"Testing samples: {len(testing_data)}")

    print("\nTraining distribution:")

    for label, species in SPECIES.items():
        count = sum(
            target[label] == 1.0
            for _, target in training_data
        )
        print(f"{species}: {count}")
    print("\nTraining...")

    for epoch in range(EPOCHS):
        rng = Random(RANDOM_SEED + epoch)
        rng.shuffle(training_data)

        total_loss = 0.0

        for inputs, targets in training_data:
            predictions = network.forward(inputs)

            loss = loss_function.compute(predictions, targets)
            gradients = [prediction - target for prediction, target in zip(predictions, targets)]

            network.backward(gradients)
            network.update(optimizer)

            total_loss += loss

        average_loss = total_loss / len(training_data)

        if epoch % 250 == 0 or epoch == EPOCHS - 1:
            print(
                f"Epoch {epoch:4d} | "
                f"Loss: {average_loss:.6f}"
            )

    # Save model and scaler

    MODEL_DIRECTORY.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")

    model_path = MODEL_DIRECTORY / f"{timestamp}.json"
    scaler_path = MODEL_DIRECTORY / f"{timestamp}-scaler.json"

    with model_path.open("w") as file:
        json.dump(network.to_dict(), file, indent=4)

    with scaler_path.open("w") as file:
        json.dump(
            {
                "means": scaler.means,
                "standard_deviations": scaler.standard_deviations,
            },
            file,
            indent=4,
        )

    print("\nTraining complete.")
    print(f"Model: {model_path}")
    print(f"Scaler: {scaler_path}")
