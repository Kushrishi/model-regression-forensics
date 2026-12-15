"""Confirmatory check of the skin-lesion update on melanomas from other hospitals.

Carries out examples/skin_lesion_external/PROTOCOL.md. Three stages:

    python examples/skin_lesion_external.py select CSV_DIR OUT
    python examples/skin_lesion_external.py fetch OUT IMAGES
    python examples/skin_lesion_external.py test OUT IMAGES --ham HAM_IMAGES \\
        --releases RELEASE_DIR

``fetch`` needs ``pip install remotezip``. CSV_DIR holds the three ISIC
ground-truth and metadata files named in the protocol. RELEASE_DIR is the
folder written by examples/skin_lesion_update.py
(``provenance.json`` and the three ONNX files). ``test`` writes ``policy.json``
and ``predictions.csv`` for ``prediction-diff import`` and an aggregate
``external.json``. ISIC images are CC BY-NC; nothing in OUT is committed except
what examples/skin_lesion_external_summary.py copies out, which has no image ID.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skin_lesion_update import CLASSES, center_tensor, sha256  # noqa: E402

from prediction_diff.flip_metrics import paired_difference_interval  # noqa: E402

FILES = {
    "ISIC_2019_Training_GroundTruth.csv": (
        "aa88e9638fe4df9ef330dc4ba22fa4bd475c44af692fffb870c73091ab25cdcd"
    ),
    "ISIC_2019_Training_Metadata.csv": (
        "d93994a8ed201d474de9a7af7e17ec30929cbc4a5220659ecbde17cbe83e9316"
    ),
    "ISIC_2020_Training_GroundTruth_v2.csv": (
        "a1c7c97c59e5f49232dfe3b6f6817efaaee5dbf9bcb4ce584c1889e641be5c4e"
    ),
}
ARCHIVES = {
    "bcn": "https://isic-archive.s3.amazonaws.com/challenges/2019/ISIC_2019_Training_Input.zip",
    "isic2020": "https://isic-archive.s3.amazonaws.com/challenges/2020/ISIC_2020_Training_JPEG.zip",
}
BENIGN_2019 = ("NV", "BKL", "DF", "VASC")
SAMPLE_SEED = 20261217
BENIGN_2020_SAMPLE = 1000
DHASH_LIMIT = 4
BOOTSTRAP_SEED = 0
BOOTSTRAP_DRAWS = 10_000
NOT_MELANOMA = "not melanoma"


def checked_rows(folder: Path, name: str) -> list[dict[str, str]]:
    path = folder / name
    if sha256(path) != FILES[name]:
        raise SystemExit(f"{path}: SHA-256 does not match the protocol")
    return list(csv.DictReader(path.open(newline="")))


def first_image(images: dict[str, list[str]]) -> dict[str, str]:
    return {lesion: min(names) for lesion, names in sorted(images.items())}


def select(args: argparse.Namespace) -> None:
    truth = {
        r["image"]: r for r in checked_rows(args.csv_dir, "ISIC_2019_Training_GroundTruth.csv")
    }
    meta = checked_rows(args.csv_dir, "ISIC_2019_Training_Metadata.csv")
    labels = ("MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC", "UNK")
    meta_by_image = {row["image"]: row for row in meta}
    bcn: dict[str, list[str]] = defaultdict(list)
    bcn_label: dict[str, set[str]] = defaultdict(set)
    for row in meta:
        if row["lesion_id"].startswith("BCN_"):
            label = next(x for x in labels if float(truth[row["image"]][x]) == 1.0)
            bcn[row["lesion_id"]].append(row["image"])
            bcn_label[row["lesion_id"]].add(label)
    cases = []
    for lesion, image in first_image(bcn).items():
        (label,) = bcn_label[lesion] if len(bcn_label[lesion]) == 1 else (None,)
        group = "melanoma" if label == "MEL" else "benign" if label in BENIGN_2019 else None
        if group:
            row = meta_by_image[image]
            cases.append(
                {
                    "image": image,
                    "lesion": lesion,
                    "patient": lesion,
                    "source": "bcn",
                    "group": group,
                    "sex": row["sex"],
                    "age": row["age_approx"],
                    "site": row["anatom_site_general"],
                }
            )
    rows = checked_rows(args.csv_dir, "ISIC_2020_Training_GroundTruth_v2.csv")
    by_lesion: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_lesion[row["lesion_id"]].append(row)
    melanoma = sorted(k for k, v in by_lesion.items() if any(r["target"] == "1" for r in v))
    benign = sorted(k for k, v in by_lesion.items() if all(r["target"] == "0" for r in v))
    benign = sorted(random.Random(SAMPLE_SEED).sample(benign, BENIGN_2020_SAMPLE))
    for group, lesions in (("melanoma", melanoma), ("benign", benign)):
        for lesion in lesions:
            row = min(
                (r for r in by_lesion[lesion] if group == "benign" or r["target"] == "1"),
                key=lambda r: r["image_name"],
            )
            cases.append(
                {
                    "image": row["image_name"],
                    "lesion": lesion,
                    "patient": row["patient_id"],
                    "source": "isic2020",
                    "group": group,
                    "sex": row["sex"],
                    "age": row["age_approx"],
                    "site": row["anatom_site_general_challenge"],
                }
            )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "selection.json").write_text(json.dumps(cases, indent=1) + "\n")
    counts: dict[str, int] = defaultdict(int)
    for case in cases:
        counts[f"{case['source']} {case['group']}"] += 1
    print(json.dumps(counts, sort_keys=True))


_LOCAL = threading.local()


def fetch_one(url: str, member: str, target: Path) -> None:
    """Read one member of a remote zip (CRC-checked by zipfile), retrying broken reads."""
    from remotezip import RemoteZip

    for attempt in range(5):
        try:
            if getattr(_LOCAL, "url", None) != url:
                _LOCAL.archive, _LOCAL.url = RemoteZip(url), url
            partial = target.with_suffix(".part")
            partial.write_bytes(_LOCAL.archive.read(member))
            partial.rename(target)
            return
        except Exception:  # noqa: BLE001 - network reads; reopen and retry
            _LOCAL.url = None
            if attempt == 4:
                raise


def fetch(args: argparse.Namespace) -> None:
    from remotezip import RemoteZip

    cases = json.loads((args.out / "selection.json").read_text())
    args.images.mkdir(parents=True, exist_ok=True)
    for source, url in ARCHIVES.items():
        wanted = {c["image"] for c in cases if c["source"] == source}
        wanted = sorted(wanted - {p.stem for p in args.images.glob("*.jpg")})
        with RemoteZip(url) as archive:
            names = {Path(n).stem: n for n in archive.namelist() if n.endswith(".jpg")}
        jobs = [(url, names[i], args.images / f"{i}.jpg") for i in wanted]
        with ThreadPoolExecutor(8) as pool:
            for count, _ in enumerate(pool.map(lambda job: fetch_one(*job), jobs), 1):
                if count % 100 == 0:
                    print(f"{source} {count}/{len(jobs)}", flush=True)


def dhash(path: Path) -> int:
    """64-bit difference hash of the prepared 224-pixel crop."""
    image = Image.open(path).convert("RGB")
    w, h = image.size
    ratio = 256 / min(w, h)
    rw, rh = round(w * ratio), round(h * ratio)
    resized = image.resize((rw, rh), Image.Resampling.BILINEAR)
    left, top = rw // 2 - 112, rh // 2 - 112
    crop = resized.crop((left, top, left + 224, top + 224)).convert("L")
    pixels = np.asarray(crop.resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    bits = (pixels[:, 1:] > pixels[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def near(value: int, pool: np.ndarray) -> bool:
    if not len(pool):
        return False
    diff = np.bitwise_xor(pool, np.uint64(value))
    counts = np.unpackbits(diff.view(np.uint8).reshape(-1, 8), axis=1).sum(axis=1)
    return bool((counts <= DHASH_LIMIT).any())


def screen(cases: list[dict], images: Path, ham: Path) -> tuple[list[dict], dict]:
    ham_hashes = np.array([dhash(p) for p in sorted(ham.rglob("ISIC_*.jpg"))], dtype=np.uint64)
    kept, dropped = [], {"matches HAM10000": 0, "matches a kept BCN20000 lesion": 0}
    bcn_hashes: list[int] = []
    for case in sorted(cases, key=lambda c: (c["source"] != "bcn", c["image"])):
        value = dhash(images / f"{case['image']}.jpg")
        if near(value, ham_hashes):
            dropped["matches HAM10000"] += 1
        elif case["source"] == "isic2020" and near(value, np.array(bcn_hashes, dtype=np.uint64)):
            dropped["matches a kept BCN20000 lesion"] += 1
        else:
            kept.append(case)
            if case["source"] == "bcn":
                bcn_hashes.append(value)
    dropped["HAM10000 images compared"] = len(ham_hashes)
    return kept, dropped


def change(before: list[bool], after: list[bool]) -> dict:
    negative = sum(b and not a for b, a in zip(before, after, strict=True))
    positive = sum(a and not b for b, a in zip(before, after, strict=True))
    count = len(before)
    low, high = paired_difference_interval(negative, positive, count)
    return {
        "count": count,
        "baseline_rate": round(sum(before) / count, 4),
        "candidate_rate": round(sum(after) / count, 4),
        "became_wrong": negative,
        "became_right": positive,
        "change": round((positive - negative) / count, 4),
        "change_interval_95": [round(low, 4), round(high, 4)],
    }


def cluster_bootstrap(cases: list[dict], before: list[bool], after: list[bool]) -> list[float]:
    clusters: dict[str, list[int]] = defaultdict(list)
    for index, case in enumerate(cases):
        clusters[case["patient"]].append(index)
    keys = sorted(clusters)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    diff = np.array(after, dtype=float) - np.array(before, dtype=float)
    sums = np.array([diff[clusters[k]].sum() for k in keys])
    sizes = np.array([len(clusters[k]) for k in keys])
    draws = rng.integers(0, len(keys), size=(BOOTSTRAP_DRAWS, len(keys)))
    values = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    return [round(float(np.quantile(values, q)), 4) for q in (0.025, 0.975)]


def test(args: argparse.Namespace) -> None:
    cases = json.loads((args.out / "selection.json").read_text())
    cases, dropped = screen(cases, args.images, args.ham)
    provenance = json.loads((args.releases / "provenance.json").read_text())
    tensors = np.stack([center_tensor(args.images / f"{c['image']}.jpg") for c in cases])
    predicted: dict[str, list[str]] = {}
    for name, record in provenance["releases"].items():
        path = args.releases / f"{name}.onnx"
        if sha256(path) != record["onnx_sha256"]:
            raise SystemExit(f"{path} is not the release fixed in the protocol")
        session = ort.InferenceSession(str(path))
        scores = np.concatenate(
            [
                session.run(["output"], {"input": tensors[s : s + 64]})[0]
                for s in range(0, len(tensors), 64)
            ]
        )
        predicted[name] = [CLASSES[k] for k in scores.argmax(axis=1)]

    def observed(name: str, index: int) -> str:
        label = predicted[name][index]
        if cases[index]["group"] == "benign":
            return "mel" if label == "mel" else NOT_MELANOMA
        return label

    ids = [c["image"] for c in cases]
    expected = ["mel" if c["group"] == "melanoma" else NOT_MELANOMA for c in cases]
    policy = {
        "cases": [{"case_id": i, "expected": e} for i, e in zip(ids, expected, strict=True)],
        "slices": [
            {
                "name": "melanoma lesions: called melanoma",
                "case_ids": [
                    i for i, c in zip(ids, cases, strict=True) if c["group"] == "melanoma"
                ],
                "maximum_accuracy_drop": 0.05,
            },
            {
                "name": "benign lesions: not called melanoma",
                "case_ids": [i for i, c in zip(ids, cases, strict=True) if c["group"] == "benign"],
                "maximum_accuracy_drop": 0.05,
            },
        ],
        "declared_changes": {
            "candidate": "Retrained on all development lesions (version 1 used half)",
        },
        "reference_release": "reference",
    }
    (args.out / "policy.json").write_text(json.dumps(policy, indent=1) + "\n")
    with (args.out / "predictions.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["release_id", "case_id", "observed"])
        for name in predicted:
            writer.writerows((name, i, observed(name, k)) for k, i in enumerate(ids))

    def right(name: str, pick: list[int]) -> list[bool]:
        return [observed(name, k) == expected[k] for k in pick]

    summary: dict[str, object] = {"screen": dropped, "groups": {}}
    for group in ("melanoma", "benign"):
        for source in ("both", "bcn", "isic2020"):
            pick = [
                k
                for k, c in enumerate(cases)
                if c["group"] == group and source in ("both", c["source"])
            ]
            row = change(right("baseline", pick), right("candidate", pick))
            row["reference"] = change(right("baseline", pick), right("reference", pick))
            if source == "both":
                row["patient_bootstrap_95"] = cluster_bootstrap(
                    [cases[k] for k in pick], right("baseline", pick), right("candidate", pick)
                )
            summary["groups"][f"{group}, {source}"] = row
    melanoma = [k for k, c in enumerate(cases) if c["group"] == "melanoma"]
    summary["melanoma_answers_changed"] = sum(
        predicted["baseline"][k] != predicted["candidate"][k] for k in melanoma
    )
    summary["melanoma_calls_by_version"] = {
        name: {c: sum(predicted[name][k] == c for k in melanoma) for c in CLASSES}
        for name in predicted
    }
    (args.out / "external.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary["groups"]["melanoma, both"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    stages = parser.add_subparsers(dest="stage", required=True)
    one = stages.add_parser("select")
    one.add_argument("csv_dir", type=Path)
    one.add_argument("out", type=Path)
    two = stages.add_parser("fetch")
    two.add_argument("out", type=Path)
    two.add_argument("images", type=Path)
    three = stages.add_parser("test")
    three.add_argument("out", type=Path)
    three.add_argument("images", type=Path)
    three.add_argument("--ham", type=Path, required=True)
    three.add_argument("--releases", type=Path, required=True)
    args = parser.parse_args()
    {"select": select, "fetch": fetch, "test": test}[args.stage](args)


if __name__ == "__main__":
    main()
