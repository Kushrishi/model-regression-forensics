"""Build the slice-finder example from scikit-learn's bundled digits data.

The story: a data-cleaning step added before retraining drops "near-blank" training
images whose total ink is below a threshold. The threshold was set too high, so two
thirds of the training images, the fainter ones, disappear. Overall accuracy falls
about 4 points, which says that something broke but not where. The metadata a team
would log per test image (true digit, total ink, drawn width) is enough for
``prediction-diff slices`` to point at the digit 1 and at faint images.

Requires scikit-learn; no download is needed.

    python examples/slice_finder.py examples/slice_finder
    prediction-diff slices examples/slice_finder/policy.json \\
        examples/slice_finder/predictions.csv examples/slice_finder/metadata.csv
"""

import argparse
import csv
import json
from pathlib import Path

INK_FILTER = 330  # training images with less total ink are dropped by the candidate


def build(output: Path) -> None:
    import numpy as np
    import sklearn
    from sklearn.datasets import load_digits
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    data = load_digits()
    train, test = train_test_split(
        np.arange(len(data.target)), test_size=0.5, stratify=data.target, random_state=42
    )
    ink = data.images.sum(axis=(1, 2))

    def predict(rows) -> list[str]:
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
        model.fit(data.data[rows], data.target[rows])
        return [str(label) for label in model.predict(data.data[test])]

    kept = train[ink[train] >= INK_FILTER]
    releases = {"baseline": predict(train), "candidate": predict(kept)}
    ids = [f"digits-{index}" for index in test]
    expected = [str(label) for label in data.target[test]]
    policy = {
        "cases": [{"case_id": k, "expected": y} for k, y in zip(ids, expected, strict=True)],
        "slices": [{"name": "all", "case_ids": ids, "maximum_accuracy_drop": 0.02}],
        "declared_changes": {
            "baseline": "Logistic regression on all 898 training images",
            "candidate": f"Same model; training images with total ink < {INK_FILTER} dropped "
            f"({len(train) - len(kept)} of {len(train)})",
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "policy.json").write_text(json.dumps(policy, indent=1) + "\n")
    with (output / "predictions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["release_id", "case_id", "observed"])
        for name, labels in releases.items():
            writer.writerows((name, key, label) for key, label in zip(ids, labels, strict=True))
    with (output / "metadata.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["case_id", "digit", "ink", "width"])
        for key, index in zip(ids, test, strict=True):
            columns = np.flatnonzero(data.images[index].sum(axis=0) > 0)
            width = int(columns.max() - columns.min() + 1)
            writer.writerow([key, int(data.target[index]), int(ink[index]), width])
    provenance = {
        "dataset": "scikit-learn load_digits (UCI optical digits, 1,797 images)",
        "split": "train_test_split(test_size=0.5, stratify=target, random_state=42)",
        "ink_filter": INK_FILTER,
        "scikit_learn": sklearn.__version__,
        "numpy": np.__version__,
        "note": "Model fits can differ slightly across library versions and hardware.",
    }
    (output / "provenance.json").write_text(json.dumps(provenance, indent=1) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
