"""Score predictions on the fixed 200 training rows excluded from the two fits."""
import argparse
import csv
from pathlib import Path
from curriculum import product
from reserve import split_train


def read_csv(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def evaluate(predictions, training_data):
    _, review = split_train(read_csv(training_data))
    rows = read_csv(predictions)
    answers = {r["id"]: int(r["answer"]) for r in rows}
    if len(rows) != len(answers) or not {r["id"] for r in review} <= answers.keys():
        raise ValueError("Need unique predictions for every reserve question")
    for name, group in [("all", review),
                        ("products", [r for r in review if product(r)]),
                        ("others", [r for r in review if not product(r)])]:
        correct = sum(answers[r["id"]] == int(r["answer"]) for r in group)
        print(f"{name:10} {correct}/{len(group)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions")
    parser.add_argument("--data", default="data/train.csv")
    args = parser.parse_args()
    evaluate(args.predictions, args.data)
