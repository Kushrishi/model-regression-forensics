"""Version 3 of the skin-lesion classifier, checked on a hospital source no version has seen.

Carries out examples/skin_lesion_v3/PROTOCOL.md. Five stages:

    python examples/skin_lesion_v3.py select CSV_DIR OUT
    python examples/skin_lesion_v3.py extract OUT ZIP IMAGES
    python examples/skin_lesion_v3.py develop OUT IMAGES --ham HAM --ham-metadata CSV \\
        --model MOBILENET --isic2020 ISIC2020_IMAGES
    python examples/skin_lesion_v3.py test OUT IMAGES --ham HAM --isic2020 ISIC2020_IMAGES \\
        --releases RELEASE_DIR
    prediction-diff import OUT/policy.json OUT/predictions.csv OUT/report
    python examples/skin_lesion_v3.py summary OUT examples/skin_lesion_v3/result.json

CSV_DIR holds the three ISIC files named in examples/skin_lesion_external/PROTOCOL.md.
ZIP is ISIC_2019_Training_Input.zip from the ISIC Archive's challenge files.
RELEASE_DIR is the folder written by examples/skin_lesion_update.py (versions 1
and 2). ISIC and HAM10000 images are CC BY-NC: nothing in OUT is committed except
what ``summary`` writes, which has no image or lesion ID.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageEnhance

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import skin_lesion_external as external  # noqa: E402
from skin_lesion_update import (  # noqa: E402
    CLASSES,
    MEAN,
    MODEL_SHA256,
    STD,
    feature_session,
    find_images,
    read_metadata,
    sha256,
    split,
    stratified_parts,
    write_onnx,
)
from sklearn.linear_model import LogisticRegression  # noqa: E402

from prediction_diff.flip_metrics import clopper_pearson, paired_difference_interval  # noqa: E402

LABELS_2019 = ("MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC", "UNK")
TO_HAM = {
    "MEL": "mel",
    "NV": "nv",
    "BCC": "bcc",
    "AK": "akiec",
    "SCC": "akiec",
    "BKL": "bkl",
    "DF": "df",
    "VASC": "vasc",
}
FROM_2020 = {
    "melanoma": "mel",
    "nevus": "nv",
    "seborrheic keratosis": "bkl",
    "lentigo NOS": "bkl",
    "solar lentigo": "bkl",
    "lichenoid keratosis": "bkl",
}
BENIGN_2019 = ("NV", "BKL", "DF", "VASC")
BCN_SPLIT_SEED = 20261218
JITTER_SEED = 20261219
JITTER_COPIES = 2
C_GRID = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3)
GREY_NORM = 6
MELANOMA_FLOOR = 0.40
MAXIMUM_DROP = 0.05
NOT_MELANOMA = "not melanoma"


# ---------------------------------------------------------------- selection


def label_2019(row: dict[str, str]) -> str:
    return next(x for x in LABELS_2019 if float(row[x]) == 1.0)


def select(args: argparse.Namespace) -> None:
    truth = {
        r["image"]: label_2019(r)
        for r in external.checked_rows(args.csv_dir, "ISIC_2019_Training_GroundTruth.csv")
    }
    meta = external.checked_rows(args.csv_dir, "ISIC_2019_Training_Metadata.csv")
    by_image = {row["image"]: row for row in meta}
    lesions: dict[str, list[str]] = defaultdict(list)
    bcn: dict[str, list[str]] = defaultdict(list)
    for row in meta:
        lesion = row["lesion_id"]
        if lesion.startswith("BCN_"):
            bcn[lesion].append(row["image"])
        elif lesion.startswith("MSK"):
            lesions[lesion].append(row["image"])
        elif not lesion:
            lesions["image " + row["image"]].append(row["image"])
    test = []
    for lesion, images in sorted(lesions.items()):
        labels = {truth[i] for i in images}
        if len(labels) != 1:
            continue
        (label,) = labels
        group = "melanoma" if label == "MEL" else "benign" if label in BENIGN_2019 else None
        if group is None:
            continue
        image = min(images)
        row = by_image[image]
        test.append(
            {
                "image": image,
                "source": "msk" if lesion.startswith("MSK") else "untagged",
                "group": group,
                "sex": row["sex"],
                "age": row["age_approx"],
                "site": row["anatom_site_general"],
            }
        )
    bcn_label = {}
    for lesion, images in bcn.items():
        labels = {truth[i] for i in images}
        if len(labels) == 1 and next(iter(labels)) in TO_HAM:
            bcn_label[lesion] = TO_HAM[next(iter(labels))]
    train_lesions, tune_lesions = stratified_parts(bcn_label, BCN_SPLIT_SEED, (0.8, 0.2))
    bcn_train = sorted((i, bcn_label[lesion]) for lesion in train_lesions for i in bcn[lesion])
    bcn_tune = sorted((min(bcn[lesion]), bcn_label[lesion]) for lesion in tune_lesions)
    external.select(argparse.Namespace(csv_dir=args.csv_dir, out=args.out / "isic2020"))
    picked = json.loads((args.out / "isic2020" / "selection.json").read_text())
    diagnosis = {
        r["image_name"]: r["diagnosis"]
        for r in external.checked_rows(args.csv_dir, "ISIC_2020_Training_GroundTruth_v2.csv")
    }
    isic2020 = sorted(
        (c["image"], FROM_2020[diagnosis[c["image"]]])
        for c in picked
        if c["source"] == "isic2020" and diagnosis[c["image"]] in FROM_2020
    )
    selection = {"test": test, "bcn_train": bcn_train, "bcn_tune": bcn_tune, "isic2020": isic2020}
    (args.out / "selection.json").write_text(json.dumps(selection, indent=1) + "\n")
    counts: dict[str, int] = defaultdict(int)
    for case in test:
        counts[f"test {case['source']} {case['group']}"] += 1
    counts.update(
        {
            "bcn train images": len(bcn_train),
            "bcn tune lesions": len(bcn_tune),
            "isic2020 images": len(isic2020),
        }
    )
    print(json.dumps(counts, sort_keys=True))


def extract(args: argparse.Namespace) -> None:
    selection = json.loads((args.out / "selection.json").read_text())
    wanted = {c["image"] for c in selection["test"]}
    wanted |= {i for i, _ in selection["bcn_train"] + selection["bcn_tune"]}
    args.images.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.zip) as archive:
        for name in archive.namelist():
            stem = Path(name).stem
            if name.endswith(".jpg") and stem in wanted:
                target = args.images / f"{stem}.jpg"
                if not target.exists():
                    target.write_bytes(archive.read(name))
                wanted.discard(stem)
    if wanted:
        raise SystemExit(f"{len(wanted)} images missing from the archive")


# ---------------------------------------------------------------- images


def shades_of_grey(image: Image.Image) -> Image.Image:
    """Shades-of-grey colour constancy (Minkowski norm p = 6), as in Barata et al. 2015."""
    pixels = np.asarray(image, dtype=np.float32) / 255.0
    illuminant = np.power(np.power(pixels, GREY_NORM).mean(axis=(0, 1)), 1.0 / GREY_NORM)
    illuminant = illuminant / np.sqrt((illuminant**2).sum())
    corrected = np.clip(pixels / (illuminant * np.sqrt(3.0)), 0.0, 1.0)
    return Image.fromarray((corrected * 255.0 + 0.5).astype(np.uint8))


def jitter(image: Image.Image, rng: random.Random) -> Image.Image:
    for enhance in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
        image = enhance(image).enhance(rng.uniform(0.8, 1.2))
    hsv = np.asarray(image.convert("HSV")).copy()
    hsv[..., 0] = (hsv[..., 0].astype(np.int16) + round(rng.uniform(-0.05, 0.05) * 255)) % 256
    return Image.fromarray(hsv, "HSV").convert("RGB")


def tensor(image: Image.Image) -> np.ndarray:
    """asl-imagenet-center-v1 (as center_tensor in skin_lesion_update.py), from an image."""
    w, h = image.size
    ratio = 256 / min(w, h)
    rw, rh = round(w * ratio), round(h * ratio)
    resized = image.resize((rw, rh), Image.Resampling.BILINEAR)
    left, top = rw // 2 - 112, rh // 2 - 112
    crop = np.asarray(resized.crop((left, top, left + 224, top + 224)), dtype=np.float32)
    return ((crop / 255.0 - MEAN) / STD).astype(np.float32).transpose(2, 0, 1)


def version3_views(path: Path, copies: int, seed_key: str) -> list[np.ndarray]:
    base = shades_of_grey(Image.open(path).convert("RGB"))
    views = [tensor(base)]
    rng = random.Random(f"{JITTER_SEED}:{seed_key}")
    views += [tensor(jitter(base, rng)) for _ in range(copies)]
    return views


def features(
    session: ort.InferenceSession, paths: list[Path], copies: int, cache: Path
) -> np.ndarray:
    """Pooled backbone features of every view, saved in chunks so a stopped run resumes."""
    cache.mkdir(parents=True, exist_ok=True)
    chunks = []
    for start in range(0, len(paths), 1000):
        part = cache / f"{start:06d}.npy"
        if not part.exists():
            views = [
                v for p in paths[start : start + 1000] for v in version3_views(p, copies, p.stem)
            ]
            pooled = [
                session.run(["464"], {"input": np.stack(views[k : k + 48])})[0]
                for k in range(0, len(views), 48)
            ]
            np.save(part, np.concatenate(pooled).reshape(len(views), -1).astype(np.float32))
            print(f"features {min(start + 1000, len(paths))}/{len(paths)}", flush=True)
        chunks.append(np.load(part))
    return np.concatenate(chunks)


# ---------------------------------------------------------------- version 3


def balanced_accuracy(truth: np.ndarray, guess: np.ndarray) -> float:
    return float(np.mean([(guess[truth == c] == c).mean() for c in np.unique(truth)]))


def develop(args: argparse.Namespace) -> None:
    if sha256(args.model) != MODEL_SHA256:
        raise SystemExit(f"{args.model}: SHA-256 does not match the protocol")
    selection = json.loads((args.out / "selection.json").read_text())
    rows = read_metadata(args.ham_metadata)
    parts = split(rows)
    ham = find_images(args.ham)
    dx = {row["image_id"]: row["dx"] for row in rows}
    by_lesion: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        by_lesion[row["lesion_id"]].append(row["image_id"])
    train = [(ham[i], dx[i]) for lesion in parts["develop"] for i in sorted(by_lesion[lesion])]
    train += [(args.images / f"{i}.jpg", y) for i, y in selection["bcn_train"]]
    train += [(args.isic2020 / f"{i}.jpg", y) for i, y in selection["isic2020"]]
    tune = [
        (ham[parts["first_image"][lesion]], dx[parts["first_image"][lesion]])
        for lesion in parts["tune"]
    ]
    tune += [(args.images / f"{i}.jpg", y) for i, y in selection["bcn_tune"]]
    session = feature_session(args.model)
    x = features(session, [p for p, _ in train], JITTER_COPIES, args.out / "cache" / "train")
    y = np.repeat(np.array([label for _, label in train]), 1 + JITTER_COPIES)
    x_tune = features(session, [p for p, _ in tune], 0, args.out / "cache" / "tune")
    y_tune = np.array([label for _, label in tune])
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale == 0] = 1.0
    best = None
    for c in C_GRID:
        saved = args.out / "cache" / f"head_C{c}.npz"
        if not saved.exists():  # each fit is saved, so a stopped run resumes
            model = LogisticRegression(C=c, max_iter=3000)
            model.fit((x - mean) / scale, y)
            score = balanced_accuracy(y_tune, model.predict((x_tune - mean) / scale))
            np.savez(
                saved,
                coef=model.coef_,
                intercept=model.intercept_,
                classes=np.array(model.classes_),
                score=score,
            )
        with np.load(saved) as head:
            coef, intercept = head["coef"], head["intercept"]
            classes, score = list(head["classes"]), float(head["score"])
        print(f"C={c} tune balanced accuracy {score:.4f}", flush=True)
        if best is None or score > best[0]:
            best = (score, c, coef, intercept, classes)
    assert best is not None
    score, c, coef, intercept, classes = best
    if classes != list(CLASSES):
        raise SystemExit(f"unexpected classes {classes}")
    weight = (coef / scale).astype(np.float32)
    bias = (intercept - weight @ mean).astype(np.float32)
    path = args.out / "version3.onnx"
    write_onnx(args.model, weight, bias, path)
    provenance = {
        "protocol": "examples/skin_lesion_v3/PROTOCOL.md",
        "training_images": len(train),
        "training_rows": len(y),
        "training_by_class": {k: int((y == k).sum() // (1 + JITTER_COPIES)) for k in CLASSES},
        "tune_images": len(tune),
        "C": c,
        "tune_balanced_accuracy": round(score, 4),
        "onnx_sha256": sha256(path),
    }
    (args.out / "version3.json").write_text(json.dumps(provenance, indent=1) + "\n")
    print(json.dumps(provenance), flush=True)


# ---------------------------------------------------------------- test


def screen(cases: list[dict], images: Path, ham: Path, used: list[Path]) -> tuple[list[dict], dict]:
    ham_hashes = [external.dhash(p) for p in sorted(ham.rglob("ISIC_*.jpg"))]
    used_hashes = [external.dhash(p) for p in used]
    seen = np.array(ham_hashes + used_hashes, dtype=np.uint64)
    kept: list[dict] = []
    kept_hashes: list[int] = []
    dropped = {"matches a training or development image": 0, "matches a kept test image": 0}
    for case in sorted(cases, key=lambda c: c["image"]):
        value = external.dhash(images / f"{case['image']}.jpg")
        if external.near(value, seen):
            dropped["matches a training or development image"] += 1
        elif external.near(value, np.array(kept_hashes, dtype=np.uint64)):
            dropped["matches a kept test image"] += 1
        else:
            kept.append(case)
            kept_hashes.append(value)
    dropped["images compared"] = len(seen)
    return kept, dropped


def age_band(age: str) -> str:
    if not age:
        return "age unknown"
    value = float(age)
    return "under 50" if value < 50 else "50 to 69" if value < 70 else "70 and over"


def site_group(site: str) -> str:
    if site in ("head/neck", "oral/genital"):
        return "head, neck, oral or genital"
    if site in ("upper extremity", "lower extremity", "palms/soles"):
        return "arms or legs"
    if site in ("anterior torso", "posterior torso", "lateral torso"):
        return "torso"
    return "site unknown"


def test(args: argparse.Namespace) -> None:
    selection = json.loads((args.out / "selection.json").read_text())
    used = [args.images / f"{i}.jpg" for i, _ in selection["bcn_train"] + selection["bcn_tune"]]
    used += [args.isic2020 / f"{i}.jpg" for i, _ in selection["isic2020"]]
    cases, dropped = screen(selection["test"], args.images, args.ham, used)
    v3 = json.loads((args.out / "version3.json").read_text())
    provenance = json.loads((args.releases / "provenance.json").read_text())
    releases = {
        "version 1": (args.releases / "baseline.onnx", provenance["releases"]["baseline"]),
        "version 2": (args.releases / "candidate.onnx", provenance["releases"]["candidate"]),
        "version 3": (args.out / "version3.onnx", v3),
    }
    paths = [args.images / f"{c['image']}.jpg" for c in cases]
    plain = np.stack([external.center_tensor(p) for p in paths])
    grey = np.stack([tensor(shades_of_grey(Image.open(p).convert("RGB"))) for p in paths])
    predicted: dict[str, list[str]] = {}
    for name, (path, record) in releases.items():
        if sha256(path) != record["onnx_sha256"]:
            raise SystemExit(f"{path} is not the release fixed in the protocol")
        inputs = grey if name == "version 3" else plain
        session = ort.InferenceSession(str(path))
        scores = np.concatenate(
            [
                session.run(["output"], {"input": inputs[s : s + 64]})[0]
                for s in range(0, len(inputs), 64)
            ]
        )
        predicted[name] = [CLASSES[k] for k in scores.argmax(axis=1)]

    def observed(name: str, index: int) -> str:
        label = predicted[name][index]
        if cases[index]["group"] == "benign":
            return "mel" if label == "mel" else NOT_MELANOMA
        return label

    ids = [f"case {k:04d}" for k in range(len(cases))]
    expected = ["mel" if c["group"] == "melanoma" else NOT_MELANOMA for c in cases]
    melanoma = [k for k, c in enumerate(cases) if c["group"] == "melanoma"]
    benign = [k for k, c in enumerate(cases) if c["group"] == "benign"]
    policy = {
        "cases": [{"case_id": i, "expected": e} for i, e in zip(ids, expected, strict=True)],
        "slices": [
            {
                "name": "melanoma lesions: called melanoma",
                "case_ids": [ids[k] for k in melanoma],
                "maximum_accuracy_drop": MAXIMUM_DROP,
                "minimum_accuracy": MELANOMA_FLOOR,
            },
            {
                "name": "benign lesions: not called melanoma",
                "case_ids": [ids[k] for k in benign],
                "maximum_accuracy_drop": MAXIMUM_DROP,
            },
        ],
        "declared_changes": {
            "candidate": "Version 3: trained on HAM10000, BCN20000 and ISIC 2020 with colour "
            "constancy and colour jitter",
        },
    }
    (args.out / "policy.json").write_text(json.dumps(policy, indent=1) + "\n")
    with (args.out / "predictions.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["release_id", "case_id", "observed"])
        for name, role in (("version 1", "baseline"), ("version 3", "candidate")):
            writer.writerows((role, i, observed(name, k)) for k, i in enumerate(ids))

    def right(name: str, pick: list[int]) -> list[bool]:
        return [observed(name, k) == expected[k] for k in pick]

    def compare(before: str, after: str, pick: list[int]) -> dict:
        row = external.change(right(before, pick), right(after, pick))
        return row

    def rate(name: str, pick: list[int]) -> dict:
        hits = sum(right(name, pick))
        low, high = clopper_pearson(hits, len(pick), 0.95)
        return {
            "right": hits,
            "count": len(pick),
            "rate": round(hits / len(pick), 4),
            "interval_95": [round(low, 4), round(high, 4)],
        }

    v1_hits, v3_hits = right("version 1", melanoma), right("version 3", melanoma)
    negative = sum(a and not b for a, b in zip(v1_hits, v3_hits, strict=True))
    positive = sum(b and not a for a, b in zip(v1_hits, v3_hits, strict=True))
    low, high = paired_difference_interval(negative, positive, len(melanoma))
    groups: dict[str, dict] = {}
    for label, key in (
        ("sex", lambda c: c["sex"] or "sex unknown"),
        ("age", lambda c: age_band(c["age"])),
        ("site", lambda c: site_group(c["site"])),
        ("source", lambda c: c["source"]),
    ):
        for value in sorted({key(cases[k]) for k in melanoma}):
            pick = [k for k in melanoma if key(cases[k]) == value]
            groups[f"melanoma, {label}: {value}"] = compare("version 1", "version 3", pick)
    summary = {
        "screen": dropped,
        "melanoma_lesions": len(melanoma),
        "benign_lesions": len(benign),
        "superiority": {
            "became_right": positive,
            "became_wrong": negative,
            "change": round((positive - negative) / len(melanoma), 4),
            "change_interval_95": [round(low, 4), round(high, 4)],
            "shown": low > 0,
        },
        "melanoma_found": {name: rate(name, melanoma) for name in predicted},
        "benign_not_called_melanoma": {name: rate(name, benign) for name in predicted},
        "version_2_vs_1": {
            "melanoma": compare("version 1", "version 2", melanoma),
            "benign": compare("version 1", "version 2", benign),
        },
        "melanoma_groups": groups,
        "melanoma_calls": {
            name: {c: sum(predicted[name][k] == c for k in melanoma) for c in CLASSES}
            for name in predicted
        },
        "version3": v3,
    }
    (args.out / "aggregate.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary["superiority"]), json.dumps(summary["melanoma_found"]))


def summary(args: argparse.Namespace) -> None:
    aggregate = json.loads((args.out / "aggregate.json").read_text())
    report = json.loads((args.out / "report" / "report.json").read_text())
    limits = report["candidate"]["slices"]
    aggregate["planned_limits"] = [
        {
            k: row.get(k)
            for k in (
                "name",
                "count",
                "baseline_accuracy",
                "candidate_accuracy",
                "accuracy_change_interval",
                "evidence",
                "cases_to_decide",
                "maximum_accuracy_drop_evidence",
                "minimum_accuracy_evidence",
                "minimum_accuracy_interval",
            )
        }
        for row in limits
    ]
    shown = aggregate["superiority"]["shown"]
    met = all(row["evidence"] == "met" for row in limits)
    aggregate["plan"] = "passed" if shown and met else "not passed"
    aggregate["protocol"] = "examples/skin_lesion_v3/PROTOCOL.md"
    args.result.write_text(json.dumps(aggregate, indent=1) + "\n")
    print(aggregate["plan"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    stages = parser.add_subparsers(dest="stage", required=True)
    one = stages.add_parser("select")
    one.add_argument("csv_dir", type=Path)
    one.add_argument("out", type=Path)
    two = stages.add_parser("extract")
    two.add_argument("out", type=Path)
    two.add_argument("zip", type=Path)
    two.add_argument("images", type=Path)
    three = stages.add_parser("develop")
    three.add_argument("out", type=Path)
    three.add_argument("images", type=Path)
    three.add_argument("--ham", type=Path, required=True)
    three.add_argument("--ham-metadata", type=Path, required=True)
    three.add_argument("--model", type=Path, required=True)
    three.add_argument("--isic2020", type=Path, required=True)
    four = stages.add_parser("test")
    four.add_argument("out", type=Path)
    four.add_argument("images", type=Path)
    four.add_argument("--ham", type=Path, required=True)
    four.add_argument("--isic2020", type=Path, required=True)
    four.add_argument("--releases", type=Path, required=True)
    five = stages.add_parser("summary")
    five.add_argument("out", type=Path)
    five.add_argument("result", type=Path)
    args = parser.parse_args()
    stage = {
        "select": select,
        "extract": extract,
        "develop": develop,
        "test": test,
        "summary": summary,
    }
    stage[args.stage](args)


if __name__ == "__main__":
    main()
