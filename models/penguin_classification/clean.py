
import csv
from pathlib import Path

def main():
    BASE_DIR = Path(__file__).resolve().parent
    INPUT_PATH = BASE_DIR / "datasets" / "raw" / "penguins.csv"
    OUTPUT_PATH = BASE_DIR / "datasets" / "cleaned" / "penguins.csv"

    FEATURES = [
        "bill_length_mm",
        "bill_depth_mm",
        "flipper_length_mm",
        "body_mass_g",
    ]

    SPECIES = {
        "Adelie": 0,
        "Chinstrap": 1,
        "Gentoo": 2,
    }

    cleaned_rows = []
    invalid_rows = 0

    with INPUT_PATH.open("r", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            try:
                inputs = [float(row[name]) for name in FEATURES]
                target = SPECIES[row["species"]]

                if not all(map(lambda x: x == x and abs(x) != float("inf"), inputs)):
                    invalid_rows += 1
                    continue

                cleaned_rows.append([*inputs, target])

            except (ValueError, KeyError, TypeError):
                invalid_rows += 1

    with OUTPUT_PATH.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerows(cleaned_rows)

    print(f"Original rows: {invalid_rows + len(cleaned_rows)}")
    print(f"Cleaned rows: {len(cleaned_rows)}")
    print(f"Invalid rows removed: {invalid_rows}")

    for species, label in SPECIES.items():
        count = sum(row[-1] == label for row in cleaned_rows)
        print(f"{species}: {count}")

    print(f"Output: {OUTPUT_PATH}")
