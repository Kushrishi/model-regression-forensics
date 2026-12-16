"""Version 4 of the skin-lesion classifier: a stronger image model, checked on a 2025 source.

Carries out examples/skin_lesion_v4/PROTOCOL.md. Stages:

    python examples/skin_lesion_v4.py develop OUT --v3 V3_OUT --images ISIC2019_IMAGES \\
        --ham HAM --ham-metadata CSV --isic2020 ISIC2020_IMAGES --model CONVNEXT \\
        --releases RELEASE_DIR
    python examples/skin_lesion_v4.py test OUT milk10k CSV_DIR ZIP IMAGES --v3 V3_OUT \\
        --ham HAM --isic2019 ISIC2019_IMAGES --isic2020 ISIC2020_IMAGES --releases RELEASE_DIR
    prediction-diff import OUT/milk10k/policy.json OUT/milk10k/predictions.csv OUT/milk10k/report
    python examples/skin_lesion_v4.py summary OUT examples/skin_lesion_v4/result.json

The same ``test`` stage with ``isic2019-test`` in place of ``milk10k`` runs the
secondary test. V3_OUT is the folder written by examples/skin_lesion_v3.py
(its selection.json and version3.onnx); RELEASE_DIR is the folder written by
examples/skin_lesion_update.py (versions 1 and 2). ISIC and HAM10000 images are
CC BY-NC: nothing in OUT is committed except what ``summary`` writes, which has
no image or lesion ID.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import skin_lesion_external as external  # noqa: E402
import skin_lesion_v3 as v3  # noqa: E402
from skin_lesion_update import (  # noqa: E402
    CLASSES,
    find_images,
    read_metadata,
    sha256,
    split,
)
from sklearn.linear_model import LogisticRegression  # noqa: E402

from prediction_diff.flip_metrics import clopper_pearson, paired_difference_interval  # noqa: E402

CONVNEXT_SHA256 = "52226d1565130bd2f3a0189f8c481387af5538e0e74cd814b1de1b5c12f32c4f"
FEATURE = "/head/flatten/Flatten_output_0"
C_GRID = v3.C_GRID
MEL = CLASSES.index("mel")
BENIGN_HAM = ("nv", "bkl", "df", "vasc")
MELANOMA_FLOOR = 0.40
MAXIMUM_DROP = 0.05
BOOTSTRAP_SEED = 20261220
BOOTSTRAP_DRAWS = 2000
NOT_MELANOMA = "not melanoma"
MILK_BENIGN = ("NV", "BKL", "DF", "VASC")
TEST_2019_BENIGN = ("NV", "BKL", "DF", "VASC")


# ---------------------------------------------------------------- shared


def softmax_mel(logits: np.ndarray) -> np.ndarray:
    logits = logits - logits.max(axis=1, keepdims=True)
    return (np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True))[:, MEL]


def grey_tensor(path: Path) -> np.ndarray:
    return v3.tensor(v3.shades_of_grey(Image.open(path).convert("RGB")))


def convnext_session(model: Path, outputs: list[str] | None = None) -> ort.InferenceSession:
    graph = onnx.load(model)
    for name in outputs or []:
        graph.graph.output.append(helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    return ort.InferenceSession(graph.SerializeToString(), options)


def convnext_features(session: ort.InferenceSession, paths: list[Path], cache: Path) -> np.ndarray:
    """768 pooled, normalized features per image, saved in chunks so a stopped run resumes."""
    cache.mkdir(parents=True, exist_ok=True)
    chunks = []
    for start in range(0, len(paths), 500):
        part = cache / f"{start:06d}.npy"
        if not part.exists():
            rows = [
                session.run([FEATURE], {"x": grey_tensor(p)[None]})[0][0]
                for p in paths[start : start + 500]
            ]
            np.save(part, np.stack(rows).astype(np.float32))
            print(f"features {min(start + 500, len(paths))}/{len(paths)}", flush=True)
        chunks.append(np.load(part))
    return np.concatenate(chunks)


def write_version4(model: Path, weight: np.ndarray, bias: np.ndarray, output: Path) -> None:
    graph = onnx.load(model)
    for initializer in graph.graph.initializer:
        if initializer.name == "head.fc.weight":
            initializer.CopyFrom(numpy_helper.from_array(weight, initializer.name))
        elif initializer.name == "head.fc.bias":
            initializer.CopyFrom(numpy_helper.from_array(bias, initializer.name))
    graph.graph.output[0].type.tensor_type.shape.dim[1].dim_value = len(CLASSES)
    onnx.checker.check_model(graph)
    onnx.save(graph, output)


def version4_logits(path: Path, images: list[Path]) -> np.ndarray:
    session = convnext_session(path)
    name = session.get_outputs()[0].name
    return np.stack([session.run([name], {"x": grey_tensor(p)[None]})[0][0] for p in images])


def mobilenet_logits(path: Path, inputs: np.ndarray) -> np.ndarray:
    session = ort.InferenceSession(str(path))
    return np.concatenate(
        [
            session.run(["output"], {"input": inputs[s : s + 64]})[0]
            for s in range(0, len(inputs), 64)
        ]
    )


def development_sets(args: argparse.Namespace) -> tuple[list, list]:
    """The training and tuning images of version 3, in the same order."""
    selection = json.loads((args.v3 / "selection.json").read_text())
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
    return train, tune


# ---------------------------------------------------------------- version 4


def develop(args: argparse.Namespace) -> None:
    if sha256(args.model) != CONVNEXT_SHA256:
        raise SystemExit(f"{args.model}: SHA-256 does not match the protocol")
    train, tune = development_sets(args)
    session = convnext_session(args.model, [FEATURE])
    x = convnext_features(session, [p for p, _ in train], args.out / "cache" / "train")
    y = np.array([label for _, label in train])
    x_tune = convnext_features(session, [p for p, _ in tune], args.out / "cache" / "tune")
    y_tune = np.array([label for _, label in tune])
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale == 0] = 1.0
    best = None
    for c in C_GRID:
        saved = args.out / "cache" / f"head_C{c}.npz"
        if not saved.exists():
            model = LogisticRegression(C=c, max_iter=3000)
            model.fit((x - mean) / scale, y)
            score = v3.balanced_accuracy(y_tune, model.predict((x_tune - mean) / scale))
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
    path = args.out / "version4.onnx"
    write_version4(args.model, weight, bias, path)

    # Operating point, from the tuning set only: the melanoma cut-off at which
    # version 4 clears the same share of benign tuning lesions as version 1.
    benign = np.array([label in BENIGN_HAM for label in y_tune])
    v4_mel = softmax_mel(x_tune @ weight.T + bias)
    plain = np.stack([external.center_tensor(p) for p, _ in tune])
    v1_logits = mobilenet_logits(args.releases / "baseline.onnx", plain)
    v1_clear = float((v1_logits[benign].argmax(axis=1) != MEL).mean())
    cut = float(np.quantile(v4_mel[benign], v1_clear))
    tune_mel = y_tune == "mel"
    provenance = {
        "protocol": "examples/skin_lesion_v4/PROTOCOL.md",
        "backbone_sha256": CONVNEXT_SHA256,
        "training_images": len(train),
        "training_by_class": {k: int((y == k).sum()) for k in CLASSES},
        "tune_images": len(tune),
        "C": c,
        "tune_balanced_accuracy": round(score, 4),
        "tune_benign_lesions": int(benign.sum()),
        "tune_melanoma_lesions": int(tune_mel.sum()),
        "version1_tune_benign_cleared": round(v1_clear, 4),
        "melanoma_cut": round(cut, 6),
        "version4_tune_benign_cleared": round(float((v4_mel[benign] < cut).mean()), 4),
        "version4_tune_melanoma_found": round(float((v4_mel[tune_mel] >= cut).mean()), 4),
        "version1_tune_melanoma_found": round(
            float((v1_logits[tune_mel].argmax(axis=1) == MEL).mean()), 4
        ),
        "onnx_sha256": sha256(path),
    }
    (args.out / "version4.json").write_text(json.dumps(provenance, indent=1) + "\n")
    print(json.dumps(provenance), flush=True)


# ---------------------------------------------------------------- test sources


def rows(folder: Path, name: str) -> list[dict[str, str]]:
    with (folder / name).open(newline="") as handle:
        return list(csv.DictReader(handle))


def milk10k_cases(folder: Path) -> list[dict]:
    truth = {r["lesion_id"]: r for r in rows(folder, "MILK10k_Training_GroundTruth.csv")}
    cases = []
    for row in rows(folder, "MILK10k_Training_Metadata.csv"):
        if row["image_type"] != "dermoscopic":
            continue
        labels = [k for k, v in truth[row["lesion_id"]].items() if k != "lesion_id" and v == "1.0"]
        if len(labels) != 1:
            continue
        (label,) = labels
        group = "melanoma" if label == "MEL" else "benign" if label in MILK_BENIGN else None
        if group is None:
            continue
        cases.append(
            {
                "image": row["isic_id"],
                "group": group,
                "sex": row["sex"],
                "age": row["age_approx"],
                "site": row["site"],
                "skin_tone": row["skin_tone_class"],
            }
        )
    return cases


def isic2019_test_cases(folder: Path) -> list[dict]:
    meta = {r["image"]: r for r in rows(folder, "ISIC_2019_Test_Metadata.csv")}
    cases = []
    for row in rows(folder, "ISIC_2019_Test_GroundTruth.csv"):
        labels = [k for k in v3.LABELS_2019 if row[k] == "1.0"]
        if len(labels) != 1:
            continue
        (label,) = labels
        group = "melanoma" if label == "MEL" else "benign" if label in TEST_2019_BENIGN else None
        if group is None:
            continue
        info = meta[row["image"]]
        cases.append(
            {
                "image": row["image"],
                "group": group,
                "sex": info["sex"],
                "age": info["age_approx"],
                "site": info["anatom_site_general"],
                "skin_tone": "",
            }
        )
    return cases


SOURCES = {"milk10k": milk10k_cases, "isic2019-test": isic2019_test_cases}


def extract(cases: list[dict], archive: Path, images: Path) -> None:
    wanted = {c["image"] for c in cases} - {p.stem for p in images.glob("*.jpg")}
    images.mkdir(parents=True, exist_ok=True)
    if not wanted:
        return
    with zipfile.ZipFile(archive) as handle:
        for name in handle.namelist():
            stem = Path(name).stem
            if name.endswith(".jpg") and stem in wanted:
                (images / f"{stem}.jpg").write_bytes(handle.read(name))
                wanted.discard(stem)
    if wanted:
        raise SystemExit(f"{len(wanted)} images missing from the archive")


def screen(cases: list[dict], images: Path, seen_paths: list[Path]) -> tuple[list[dict], dict]:
    seen = np.array([external.dhash(p) for p in seen_paths], dtype=np.uint64)
    kept: list[dict] = []
    kept_hashes: list[int] = []
    dropped = {"matches an image used before": 0, "matches a kept test image": 0}
    for case in sorted(cases, key=lambda c: c["image"]):
        value = external.dhash(images / f"{case['image']}.jpg")
        if external.near(value, seen):
            dropped["matches an image used before"] += 1
        elif external.near(value, np.array(kept_hashes, dtype=np.uint64)):
            dropped["matches a kept test image"] += 1
        else:
            kept.append(case)
            kept_hashes.append(value)
    dropped["images compared"] = len(seen)
    return kept, dropped


def auc(positive: np.ndarray, negative: np.ndarray) -> float:
    scores = np.concatenate([positive, negative])
    order = scores.argsort()
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    for value in np.unique(scores):  # average ranks for ties
        tied = scores == value
        if tied.sum() > 1:
            ranks[tied] = ranks[tied].mean()
    n = len(positive)
    return float((ranks[:n].sum() - n * (n + 1) / 2) / (n * len(negative)))


def site_group(site: str) -> str:
    site = site.replace("/", "_").replace(" ", "_")
    if site in ("head_neck_face", "head_neck", "oral_genital", "genital"):
        return "head, neck, oral or genital"
    if site in ("upper_extremity", "lower_extremity", "hand", "foot", "palms_soles"):
        return "arms, legs, hands or feet"
    if site in ("trunk", "anterior_torso", "posterior_torso", "lateral_torso"):
        return "torso"
    return "site unknown"


def test(args: argparse.Namespace) -> None:
    out = args.out / args.source
    out.mkdir(parents=True, exist_ok=True)
    cases = SOURCES[args.source](args.csv_dir)
    extract(cases, args.zip, args.images)
    selection = json.loads((args.v3 / "selection.json").read_text())
    seen = sorted(args.ham.rglob("ISIC_*.jpg"))
    seen += [args.isic2019 / f"{i}.jpg" for i, _ in selection["bcn_train"] + selection["bcn_tune"]]
    seen += [args.isic2020 / f"{i}.jpg" for i, _ in selection["isic2020"]]
    seen += [args.isic2019 / f"{c['image']}.jpg" for c in selection["test"]]
    cases, dropped = screen(cases, args.images, seen)
    v4 = json.loads((args.out / "version4.json").read_text())
    v3_record = json.loads((args.v3 / "version3.json").read_text())
    provenance = json.loads((args.releases / "provenance.json").read_text())
    checks = {
        args.releases / "baseline.onnx": provenance["releases"]["baseline"]["onnx_sha256"],
        args.releases / "candidate.onnx": provenance["releases"]["candidate"]["onnx_sha256"],
        args.v3 / "version3.onnx": v3_record["onnx_sha256"],
        args.out / "version4.onnx": v4["onnx_sha256"],
    }
    for path, digest in checks.items():
        if sha256(path) != digest:
            raise SystemExit(f"{path} is not the release fixed in the protocol")
    paths = [args.images / f"{c['image']}.jpg" for c in cases]
    plain = np.stack([external.center_tensor(p) for p in paths])
    grey = np.stack([grey_tensor(p) for p in paths])
    logits = {
        "version 1": mobilenet_logits(args.releases / "baseline.onnx", plain),
        "version 2": mobilenet_logits(args.releases / "candidate.onnx", plain),
        "version 3": mobilenet_logits(args.v3 / "version3.onnx", grey),
        "version 4": version4_logits(args.out / "version4.onnx", paths),
    }
    mel_score = {name: softmax_mel(value) for name, value in logits.items()}
    cut = v4["melanoma_cut"]

    def call(name: str, index: int) -> str:
        if name == "version 4":
            if mel_score[name][index] >= cut:
                return "mel"
            other = logits[name][index].copy()
            other[MEL] = -np.inf
            return CLASSES[int(other.argmax())]
        return CLASSES[int(logits[name][index].argmax())]

    names = list(logits)
    called = {name: [call(name, k) for k in range(len(cases))] for name in names}

    def observed(name: str, index: int) -> str:
        label = called[name][index]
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
            "candidate": "Version 4: ConvNeXt-Small image model, trained on HAM10000, BCN20000 "
            "and ISIC 2020 with colour constancy, melanoma cut-off set on the tuning set",
        },
    }
    (out / "policy.json").write_text(json.dumps(policy, indent=1) + "\n")
    with (out / "predictions.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["release_id", "case_id", "observed"])
        for name, role in (("version 1", "baseline"), ("version 4", "candidate")):
            writer.writerows((role, i, observed(name, k)) for k, i in enumerate(ids))

    def right(name: str, pick: list[int]) -> list[bool]:
        return [observed(name, k) == expected[k] for k in pick]

    def rate(name: str, pick: list[int]) -> dict:
        hits = sum(right(name, pick))
        low, high = clopper_pearson(hits, len(pick), 0.95)
        return {
            "right": hits,
            "count": len(pick),
            "rate": round(hits / len(pick), 4),
            "interval_95": [round(low, 4), round(high, 4)],
        }

    pos, neg = np.array(melanoma), np.array(benign)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws: dict[str, list[float]] = defaultdict(list)
    for _ in range(BOOTSTRAP_DRAWS):
        p = rng.choice(pos, len(pos))
        n = rng.choice(neg, len(neg))
        values = {name: auc(mel_score[name][p], mel_score[name][n]) for name in names}
        for name in names:
            draws[name].append(values[name])
        draws["4 minus 1"].append(values["version 4"] - values["version 1"])
        draws["4 minus 3"].append(values["version 4"] - values["version 3"])

    def interval(values: list[float]) -> list[float]:
        return [round(float(np.quantile(values, q)), 4) for q in (0.025, 0.975)]

    separation = {
        name: {
            "auc": round(auc(mel_score[name][pos], mel_score[name][neg]), 4),
            "bootstrap_95": interval(draws[name]),
        }
        for name in names
    }
    difference = auc(mel_score["version 4"][pos], mel_score["version 4"][neg]) - auc(
        mel_score["version 1"][pos], mel_score["version 1"][neg]
    )
    low_auc = interval(draws["4 minus 1"])
    v1_hits, v4_hits = right("version 1", melanoma), right("version 4", melanoma)
    negative = sum(a and not b for a, b in zip(v1_hits, v4_hits, strict=True))
    positive = sum(b and not a for a, b in zip(v1_hits, v4_hits, strict=True))
    low, high = paired_difference_interval(negative, positive, len(melanoma))
    groups: dict[str, dict] = {}
    for label, key in (
        ("sex", lambda c: c["sex"] or "sex unknown"),
        ("age", lambda c: v3.age_band(c["age"])),
        ("site", lambda c: site_group(c["site"])),
        ("skin tone class", lambda c: c["skin_tone"] or "not recorded"),
    ):
        for value in sorted({key(cases[k]) for k in melanoma}):
            pick = [k for k in melanoma if key(cases[k]) == value]
            groups[f"melanoma, {label}: {value}"] = external.change(
                right("version 1", pick), right("version 4", pick)
            )
    summary = {
        "source": args.source,
        "screen": dropped,
        "melanoma_lesions": len(melanoma),
        "benign_lesions": len(benign),
        "separation": separation,
        "separation_4_minus_1": {
            "difference": round(difference, 4),
            "bootstrap_95": low_auc,
            "shown": low_auc[0] > 0,
        },
        "separation_4_minus_3_bootstrap_95": interval(draws["4 minus 3"]),
        "superiority": {
            "became_right": positive,
            "became_wrong": negative,
            "change": round((positive - negative) / len(melanoma), 4),
            "change_interval_95": [round(low, 4), round(high, 4)],
            "shown": low > 0,
        },
        "melanoma_found": {name: rate(name, melanoma) for name in names},
        "benign_not_called_melanoma": {name: rate(name, benign) for name in names},
        "melanoma_groups": groups,
        "melanoma_calls": {
            name: {c: sum(called[name][k] == c for k in melanoma) for c in CLASSES}
            for name in names
        },
        "version4": v4,
        "images_sha256": hashlib.sha256(
            "".join(sorted(sha256(p) for p in paths)).encode()
        ).hexdigest(),
    }
    (out / "aggregate.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: summary[k] for k in ("separation", "separation_4_minus_1")}))
    print(json.dumps(summary["superiority"]), json.dumps(summary["melanoma_found"]))


def summary(args: argparse.Namespace) -> None:
    result: dict = {"protocol": "examples/skin_lesion_v4/PROTOCOL.md"}
    for source in ("milk10k", "isic2019-test"):
        folder = args.out / source
        if not (folder / "aggregate.json").exists():
            continue
        aggregate = json.loads((folder / "aggregate.json").read_text())
        report_file = folder / "report" / "report.json"
        if report_file.exists():
            limits = json.loads(report_file.read_text())["candidate"]["slices"]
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
            met = all(row["evidence"] == "met" for row in limits)
            passed = (
                aggregate["separation_4_minus_1"]["shown"]
                and aggregate["superiority"]["shown"]
                and met
            )
            aggregate["plan"] = "passed" if passed else "not passed"
        result[source] = aggregate
    if "milk10k" in result and "plan" in result["milk10k"]:
        result["plan"] = result["milk10k"]["plan"]
    args.result.write_text(json.dumps(result, indent=1) + "\n")
    print(result.get("plan"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    stages = parser.add_subparsers(dest="stage", required=True)
    one = stages.add_parser("develop")
    one.add_argument("out", type=Path)
    for flag in ("--v3", "--images", "--ham", "--ham-metadata", "--isic2020", "--model"):
        one.add_argument(flag, type=Path, required=True)
    one.add_argument("--releases", type=Path, required=True)
    two = stages.add_parser("test")
    two.add_argument("out", type=Path)
    two.add_argument("source", choices=sorted(SOURCES))
    two.add_argument("csv_dir", type=Path)
    two.add_argument("zip", type=Path)
    two.add_argument("images", type=Path)
    for flag in ("--v3", "--ham", "--isic2019", "--isic2020", "--releases"):
        two.add_argument(flag, type=Path, required=True)
    three = stages.add_parser("summary")
    three.add_argument("out", type=Path)
    three.add_argument("result", type=Path)
    args = parser.parse_args()
    {"develop": develop, "test": test, "summary": summary}[args.stage](args)


if __name__ == "__main__":
    main()
