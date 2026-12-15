"""Write the raw pixels of the digits test images as an embeddings CSV for prediction-diff discover.

    python examples/discover_digits.py examples/slice_finder digits-embeddings.csv

Requires scikit-learn (for its bundled digits data); no download is needed.
"""

import csv
import sys
from pathlib import Path


def main(example: Path, out: Path) -> None:
    from sklearn.datasets import load_digits

    data = load_digits()
    with (example / "metadata.csv").open(newline="") as stream:
        ids = [row["case_id"] for row in csv.DictReader(stream)]
    with out.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case_id"] + [f"pixel_{i}" for i in range(64)])
        for case in ids:
            index = int(case.split("-")[1])
            writer.writerow([case] + [int(v) for v in data.data[index]])


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
