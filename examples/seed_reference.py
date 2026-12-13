"""Build the run-to-run reference example from scikit-learn's bundled digits data.

The baseline is a 64-unit multilayer perceptron trained with random seed 0. The
reference retrains the same configuration with seed 1, so its flips against the
baseline come from training randomness alone. The candidate compresses the hidden
layer to 16 units, trained with seed 0. Requires scikit-learn; no download is needed.

    python examples/seed_reference.py examples/seed_reference
"""

import argparse
import csv
import json
from pathlib import Path


def build(output: Path) -> None:
    import numpy as np
    import sklearn
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    data = load_digits()
    train, test = train_test_split(
        np.arange(len(data.target)), test_size=0.5, stratify=data.target, random_state=42
    )

    def predict(seed: int, hidden: int) -> list[str]:
        model = make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(hidden,), max_iter=2000, random_state=seed),
        )
        model.fit(data.data[train], data.target[train])
        return [str(label) for label in model.predict(data.data[test])]

    releases = {
        "baseline": predict(seed=0, hidden=64),
        "candidate": predict(seed=0, hidden=16),
        "baseline_seed_1": predict(seed=1, hidden=64),
    }
    ids = [f"digits-{index}" for index in test]
    expected = [str(label) for label in data.target[test]]
    policy = {
        "cases": [{"case_id": k, "expected": y} for k, y in zip(ids, expected, strict=True)],
        "slices": [
            {"name": "all", "case_ids": ids, "maximum_accuracy_drop": 0.01},
            *[
                {
                    "name": f"digit {digit}",
                    "case_ids": [k for k, y in zip(ids, expected, strict=True) if y == digit],
                    "maximum_accuracy_drop": 0.05,
                }
                for digit in map(str, range(10))
            ],
        ],
        "declared_changes": {
            "baseline": "MLP, 64 hidden units, random seed 0",
            "candidate": "MLP compressed to 16 hidden units, random seed 0",
            "baseline_seed_1": "Baseline configuration retrained with random seed 1",
        },
        "reference_release": "baseline_seed_1",
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "policy.json").write_text(json.dumps(policy, indent=1) + "\n")
    with (output / "predictions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["release_id", "case_id", "observed"])
        for name, labels in releases.items():
            writer.writerows((name, key, label) for key, label in zip(ids, labels, strict=True))
    provenance = {
        "dataset": "scikit-learn load_digits (UCI optical digits test set, 1,797 images)",
        "split": "train_test_split(test_size=0.5, stratify=target, random_state=42)",
        "scikit_learn": sklearn.__version__,
        "numpy": np.__version__,
        "note": "MLP training can differ across library versions and hardware.",
    }
    (output / "provenance.json").write_text(json.dumps(provenance, indent=1) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)


if __name__ == "__main__":
    main()
