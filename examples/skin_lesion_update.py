"""Check a skin-lesion classifier update group by group (HAM10000).

    python examples/skin_lesion_update.py IMAGES METADATA MODEL OUT --stage develop
    python examples/skin_lesion_update.py IMAGES METADATA MODEL OUT --stage test

Carries out examples/skin_lesion_update/PROTOCOL.md, which was fixed before any
test-set prediction was made.

* IMAGES: a folder holding the HAM10000 ``ISIC_*.jpg`` files (searched
  recursively; the Zenodo copy, record 7895907, has two image folders).
* METADATA: ``HAM10000_metadata.csv`` (checked against its SHA-256).
* MODEL: the ONNX Model Zoo ``mobilenetv2-12.onnx`` (checked against its SHA-256).

``--stage develop`` computes features, splits lesions, fits the three
classifiers and writes them as ONNX files. It reads no test image.
``--stage test`` then runs each ONNX file on the test images and writes, into OUT:

* ``policy.json`` and ``predictions.csv`` for ``mrf-import`` and ``mrf-slices``
  (releases ``baseline``, ``candidate`` and the rerun ``reference``)
* ``metadata.csv``: sex, age band, body site, confirmation and true diagnosis
* ``referral.csv``: pass/fail cancer referral per malignant test lesion, for
  ``mrf-outcomes``
* ``embeddings.csv``: the 1,280 MobileNetV2 features per test lesion, for
  ``mrf-discover --embeddings``
* ``provenance.json``: hashes, split sizes, chosen C and tuning accuracies

Then, as in docs/medical-device-update.md::

    mrf-import OUT/policy.json OUT/predictions.csv OUT/report
    mrf-slices OUT/policy.json OUT/predictions.csv OUT/metadata.csv
    mrf-outcomes OUT/referral.csv OUT/referral --max-drop 0.02 --reference reference
    mrf-discover OUT/policy.json OUT/predictions.csv --embeddings OUT/embeddings.csv

HAM10000 is CC BY-NC 4.0; images, features and per-lesion outputs are not
committed. Requires NumPy, scikit-learn, onnx, onnxruntime and Pillow 12.3.0.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper
from PIL import Image
from sklearn.linear_model import LogisticRegression

METADATA_SHA256 = "06aee5e603d313ba69de38263053c792a1dff030eb9c44a96ceb477ceefb99a5"
MODEL_SHA256 = "c0c3f76d93fa3fd6580652a45618618a220fced18babf65774ed169de0432ad5"
SPLIT_SEED = 20261215
HALF_SEED = 20261216
C_GRID = (0.01, 0.03, 0.1, 0.3, 1.0)
CLASSES = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")
MALIGNANT = {"mel", "bcc", "akiec"}
FEATURE_TENSOR = "464"  # pooled 1,280 outputs, before the reshape and classifier
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
DIAGNOSIS_NAMES = {
    "akiec": "actinic keratosis or intraepithelial carcinoma",
    "bcc": "basal cell carcinoma",
    "bkl": "benign keratosis",
    "df": "dermatofibroma",
    "mel": "melanoma",
    "nv": "melanocytic nevus",
    "vasc": "vascular lesion",
}
SITES = {
    "head and neck": {"face", "scalp", "ear", "neck"},
    "trunk": {"back", "trunk", "chest", "abdomen"},
    "arms and hands": {"upper extremity", "hand"},
    "legs and feet": {"lower extremity", "foot", "acral"},
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def center_tensor(path: Path) -> np.ndarray:
    """asl-imagenet-center-v1, as in navigation-replay native/tools/quantize_int8.py."""
    image = Image.open(path).convert("RGB")
    w, h = image.size
    ratio = 256 / min(w, h)
    rw, rh = round(w * ratio), round(h * ratio)
    resized = image.resize((rw, rh), Image.Resampling.BILINEAR)
    left, top = rw // 2 - 112, rh // 2 - 112
    crop = np.asarray(resized.crop((left, top, left + 224, top + 224)), dtype=np.float32)
    return ((crop / 255.0 - MEAN) / STD).astype(np.float32).transpose(2, 0, 1)


def age_band(age: str) -> str:
    if not age:
        return "unknown"
    value = float(age)
    if value < 30:
        return "under 30"
    if value < 50:
        return "30 to 49"
    if value < 70:
        return "50 to 69"
    return "70 and over"


def body_site(site: str) -> str:
    for name, members in SITES.items():
        if site in members:
            return name
    return "other or unknown"


def confirmation(kind: str) -> str:
    return "histopathology" if kind == "histo" else "follow-up, consensus or confocal"


def read_metadata(path: Path) -> list[dict[str, str]]:
    if sha256(path) != METADATA_SHA256:
        raise SystemExit(f"{path}: SHA-256 does not match the protocol")
    return list(csv.DictReader(path.open(newline="")))


def find_images(root: Path) -> dict[str, Path]:
    images: dict[str, Path] = {}
    for path in sorted(root.rglob("ISIC_*.jpg")):
        images.setdefault(path.stem, path)
    return images


def stratified_parts(
    lesions: dict[str, str], seed: int, fractions: tuple[float, ...]
) -> list[list[str]]:
    """Split lesion IDs into parts by diagnosis, in sorted order shuffled by seed."""
    rng = random.Random(seed)
    by_dx: dict[str, list[str]] = defaultdict(list)
    for lesion, dx in sorted(lesions.items()):
        by_dx[dx].append(lesion)
    parts: list[list[str]] = [[] for _ in fractions]
    for dx in sorted(by_dx):
        members = by_dx[dx]
        rng.shuffle(members)
        start = 0
        for index, fraction in enumerate(fractions):
            end = (
                len(members)
                if index == len(fractions) - 1
                else start + round(fraction * len(members))
            )
            parts[index].extend(members[start:end])
            start = end
    return [sorted(part) for part in parts]


def split(rows: list[dict[str, str]]) -> dict[str, object]:
    lesions = {row["lesion_id"]: row["dx"] for row in rows}
    develop, tune, test = stratified_parts(lesions, SPLIT_SEED, (0.6, 0.2, 0.2))
    half_a, half_b = stratified_parts({k: lesions[k] for k in develop}, HALF_SEED, (0.5, 0.5))
    first_image: dict[str, str] = {}
    for row in sorted(rows, key=lambda r: r["image_id"]):
        first_image.setdefault(row["lesion_id"], row["image_id"])
    return {
        "develop": develop,
        "half_a": half_a,
        "half_b": half_b,
        "tune": tune,
        "test": test,
        "first_image": first_image,
    }


def feature_session(model: Path) -> ort.InferenceSession:
    graph = onnx.load(model)
    graph.graph.output.append(helper.make_tensor_value_info(FEATURE_TENSOR, 1, None))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    return ort.InferenceSession(graph.SerializeToString(), options)


def compute_features(
    image_ids: list[str], images: dict[str, Path], model: Path, cache: Path
) -> dict[str, np.ndarray]:
    stored: dict[str, np.ndarray] = {}
    if cache.exists():
        with np.load(cache) as data:
            stored = {key: data[key] for key in data.files}
    missing = [image_id for image_id in image_ids if image_id not in stored]
    if missing:
        session = feature_session(model)
        for start in range(0, len(missing), 32):
            batch = missing[start : start + 32]
            tensor = np.stack([center_tensor(images[i]) for i in batch])
            pooled = session.run([FEATURE_TENSOR], {"input": tensor})[0]
            for image_id, row in zip(batch, pooled.reshape(len(batch), -1), strict=True):
                stored[image_id] = row.astype(np.float32)
            if start // 32 % 20 == 0:
                print(f"features {start + len(batch)}/{len(missing)}", flush=True)
        np.savez(cache, **stored)
    return {image_id: stored[image_id] for image_id in image_ids}


def fit_head(x: np.ndarray, y: np.ndarray, x_tune: np.ndarray, y_tune: np.ndarray) -> dict:
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale == 0] = 1.0
    best = None
    for c in C_GRID:
        model = LogisticRegression(C=c, max_iter=3000)
        model.fit((x - mean) / scale, y)
        accuracy = float((model.predict((x_tune - mean) / scale) == y_tune).mean())
        if best is None or accuracy > best["tune_accuracy"]:
            best = {"C": c, "tune_accuracy": accuracy, "model": model}
    assert best is not None
    model = best.pop("model")
    if list(model.classes_) != list(CLASSES):
        raise SystemExit(f"unexpected classes {model.classes_}")
    weight = model.coef_ / scale  # fold standardization into the classifier
    bias = model.intercept_ - weight @ mean
    best["weight"] = weight.astype(np.float32)
    best["bias"] = bias.astype(np.float32)
    return best


def write_onnx(model: Path, weight: np.ndarray, bias: np.ndarray, output: Path) -> None:
    graph = onnx.load(model)
    for initializer in graph.graph.initializer:
        if initializer.name == "classifier.1.weight":
            initializer.CopyFrom(numpy_helper.from_array(weight, initializer.name))
        elif initializer.name == "classifier.1.bias":
            initializer.CopyFrom(numpy_helper.from_array(bias, initializer.name))
    dims = graph.graph.output[0].type.tensor_type.shape.dim
    dims[1].dim_value = len(CLASSES)
    onnx.checker.check_model(graph)
    onnx.save(graph, output)


def develop(args: argparse.Namespace) -> None:
    rows = read_metadata(args.metadata)
    if sha256(args.model) != MODEL_SHA256:
        raise SystemExit(f"{args.model}: SHA-256 does not match the protocol")
    parts = split(rows)
    images = find_images(args.images)
    by_lesion: dict[str, list[str]] = defaultdict(list)
    dx = {row["image_id"]: row["dx"] for row in rows}
    for row in rows:
        by_lesion[row["lesion_id"]].append(row["image_id"])
    tune_ids = [parts["first_image"][lesion] for lesion in parts["tune"]]
    train_ids = sorted(i for lesion in parts["develop"] for i in by_lesion[lesion])
    absent = [i for i in train_ids + tune_ids if i not in images]
    if absent:
        raise SystemExit(f"{len(absent)} development images missing, e.g. {absent[:3]}")
    args.out.mkdir(parents=True, exist_ok=True)
    features = compute_features(train_ids + tune_ids, images, args.model, args.out / "dev.npz")
    x_tune = np.stack([features[i] for i in tune_ids])
    y_tune = np.array([dx[i] for i in tune_ids])
    releases = {
        "baseline": parts["half_a"],
        "candidate": parts["develop"],
        "reference": parts["half_b"],
    }
    provenance = {
        "protocol": "examples/skin_lesion_update/PROTOCOL.md",
        "metadata_sha256": METADATA_SHA256,
        "model_sha256": MODEL_SHA256,
        "lesions": {
            key: len(parts[key]) for key in ("develop", "half_a", "half_b", "tune", "test")
        },
        "releases": {},
    }
    for name, lesions in releases.items():
        ids = sorted(i for lesion in lesions for i in by_lesion[lesion])
        x = np.stack([features[i] for i in ids])
        y = np.array([dx[i] for i in ids])
        head = fit_head(x, y, x_tune, y_tune)
        path = args.out / f"{name}.onnx"
        write_onnx(args.model, head["weight"], head["bias"], path)
        provenance["releases"][name] = {
            "training_images": len(ids),
            "training_lesions": len(lesions),
            "C": head["C"],
            "tune_accuracy": round(head["tune_accuracy"], 4),
            "onnx_sha256": sha256(path),
        }
        print(name, provenance["releases"][name], flush=True)
    (args.out / "provenance.json").write_text(json.dumps(provenance, indent=1) + "\n")


def test(args: argparse.Namespace) -> None:
    rows = read_metadata(args.metadata)
    provenance = json.loads((args.out / "provenance.json").read_text())
    parts = split(rows)
    images = find_images(args.images)
    meta = {row["image_id"]: row for row in rows}
    test_ids = [parts["first_image"][lesion] for lesion in parts["test"]]
    tensors = np.stack([center_tensor(images[i]) for i in test_ids])
    predictions: dict[str, list[str]] = {}
    for name, record in provenance["releases"].items():
        path = args.out / f"{name}.onnx"
        if sha256(path) != record["onnx_sha256"]:
            raise SystemExit(f"{path} changed since the develop stage")
        session = ort.InferenceSession(str(path))
        scores = np.concatenate(
            [
                session.run(["output"], {"input": tensors[s : s + 64]})[0]
                for s in range(0, len(tensors), 64)
            ]
        )
        predictions[name] = [CLASSES[k] for k in scores.argmax(axis=1)]
    features = feature_session(args.model)
    pooled = np.concatenate(
        [
            features.run([FEATURE_TENSOR], {"input": tensors[s : s + 64]})[0].reshape(-1, 1280)
            for s in range(0, len(tensors), 64)
        ]
    )

    groups: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    metadata_rows = []
    for image_id in test_ids:
        row = meta[image_id]
        values = {
            "sex": row["sex"] if row["sex"] in ("female", "male") else "unknown",
            "age_band": age_band(row["age"]),
            "body_site": body_site(row["localization"]),
            "confirmation": confirmation(row["dx_type"]),
            "diagnosis": DIAGNOSIS_NAMES[row["dx"]],
        }
        metadata_rows.append({"case_id": image_id, **values})
        for column, value in values.items():
            if value != "unknown":
                groups[column][value].append(image_id)

    slices = [{"name": "all test lesions", "case_ids": test_ids, "maximum_accuracy_drop": 0.01}]
    order = {
        "sex": ("female", "male"),
        "age_band": ("under 30", "30 to 49", "50 to 69", "70 and over"),
        "body_site": (*SITES, "other or unknown"),
        "confirmation": ("histopathology", "follow-up, consensus or confocal"),
        "diagnosis": tuple(DIAGNOSIS_NAMES[c] for c in CLASSES),
    }
    for column, values in order.items():
        for value in values:
            slices.append(
                {
                    "name": f"{column.replace('_', ' ')}: {value}",
                    "case_ids": groups[column][value],
                    "maximum_accuracy_drop": 0.05,
                }
            )
    policy = {
        "cases": [{"case_id": i, "expected": meta[i]["dx"]} for i in test_ids],
        "slices": slices,
        "declared_changes": {
            "candidate": "Retrained on all development lesions (version 1 used half)",
        },
        "reference_release": "reference",
    }
    (args.out / "policy.json").write_text(json.dumps(policy, indent=1) + "\n")
    with (args.out / "predictions.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["release_id", "case_id", "observed"])
        for name, labels in predictions.items():
            writer.writerows((name, i, label) for i, label in zip(test_ids, labels, strict=True))
    with (args.out / "metadata.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metadata_rows[0]))
        writer.writeheader()
        writer.writerows(metadata_rows)
    with (args.out / "referral.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case_id", "baseline", "candidate", "reference"])
        for index, image_id in enumerate(test_ids):
            if meta[image_id]["dx"] in MALIGNANT:
                writer.writerow(
                    [image_id]
                    + [
                        "pass" if predictions[n][index] in MALIGNANT else "fail"
                        for n in ("baseline", "candidate", "reference")
                    ]
                )
    with (args.out / "embeddings.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case_id"] + [f"f{k}" for k in range(pooled.shape[1])])
        for image_id, row in zip(test_ids, pooled, strict=True):
            writer.writerow([image_id] + [f"{v:.6g}" for v in row])
    provenance["test_lesions"] = len(test_ids)
    truth = [meta[i]["dx"] for i in test_ids]
    provenance["test_accuracy"] = {
        name: round(sum(p == t for p, t in zip(labels, truth, strict=True)) / len(truth), 4)
        for name, labels in predictions.items()
    }
    (args.out / "provenance.json").write_text(json.dumps(provenance, indent=1) + "\n")
    print(json.dumps(provenance["test_accuracy"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("images", type=Path)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--stage", choices=("develop", "test"), required=True)
    args = parser.parse_args()
    develop(args) if args.stage == "develop" else test(args)


if __name__ == "__main__":
    main()
