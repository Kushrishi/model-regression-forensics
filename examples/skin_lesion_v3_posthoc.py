"""Post hoc check for examples/skin_lesion_v3 (not part of its plan).

Does version 3 separate melanoma from benign lesions better than version 1, or
does it only call melanoma more often? Reports the area under the ROC curve of
each version's melanoma probability on the test lesions, with a lesion bootstrap,
and version 3's melanoma recall at a cut-off set on the tuning set (not the test
set) so that 95% of benign tuning lesions are not called melanoma.

    python examples/skin_lesion_v3_posthoc.py OUT IMAGES --ham HAM --ham-metadata CSV \\
        --isic2020 ISIC2020_IMAGES --releases RELEASE_DIR RESULT
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import skin_lesion_external as external  # noqa: E402
import skin_lesion_v3 as v3  # noqa: E402
from skin_lesion_update import CLASSES, find_images, read_metadata, split  # noqa: E402

from prediction_diff.flip_metrics import clopper_pearson  # noqa: E402

MEL = CLASSES.index("mel")
BENIGN = ("nv", "bkl", "df", "vasc")


def melanoma_probability(path: Path, inputs: np.ndarray) -> np.ndarray:
    session = ort.InferenceSession(str(path))
    logits = np.concatenate(
        [
            session.run(["output"], {"input": inputs[s : s + 64]})[0]
            for s in range(0, len(inputs), 64)
        ]
    )
    logits = logits - logits.max(axis=1, keepdims=True)
    probability = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    return probability[:, MEL]


def auc(positive: np.ndarray, negative: np.ndarray) -> float:
    scores = np.concatenate([positive, negative])
    ranks = scores.argsort().argsort() + 1.0
    return float(
        (ranks[: len(positive)].sum() - len(positive) * (len(positive) + 1) / 2)
        / (len(positive) * len(negative))
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("images", type=Path)
    parser.add_argument("--ham", type=Path, required=True)
    parser.add_argument("--ham-metadata", type=Path, required=True)
    parser.add_argument("--isic2020", type=Path, required=True)
    parser.add_argument("--releases", type=Path, required=True)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    selection = json.loads((args.out / "selection.json").read_text())
    used = [args.images / f"{i}.jpg" for i, _ in selection["bcn_train"] + selection["bcn_tune"]]
    used += [args.isic2020 / f"{i}.jpg" for i, _ in selection["isic2020"]]
    cases, _ = v3.screen(selection["test"], args.images, args.ham, used)
    paths = [args.images / f"{c['image']}.jpg" for c in cases]
    is_mel = np.array([c["group"] == "melanoma" for c in cases])
    plain = np.stack([external.center_tensor(p) for p in paths])
    grey = np.stack([v3.tensor(v3.shades_of_grey(Image.open(p).convert("RGB"))) for p in paths])
    scores = {
        "version 1": melanoma_probability(args.releases / "baseline.onnx", plain),
        "version 3": melanoma_probability(args.out / "version3.onnx", grey),
    }
    # Tuning set, the same images and order as in skin_lesion_v3.develop.
    rows = read_metadata(args.ham_metadata)
    parts = split(rows)
    ham = find_images(args.ham)
    dx = {row["image_id"]: row["dx"] for row in rows}
    tune = [(ham[parts["first_image"][k]], dx[parts["first_image"][k]]) for k in parts["tune"]]
    tune += [(args.images / f"{i}.jpg", y) for i, y in selection["bcn_tune"]]
    tune_grey = np.stack(
        [v3.tensor(v3.shades_of_grey(Image.open(p).convert("RGB"))) for p, _ in tune]
    )
    tune_score = melanoma_probability(args.out / "version3.onnx", tune_grey)
    tune_benign = np.array([y in BENIGN for _, y in tune])
    cut = float(np.quantile(tune_score[tune_benign], 0.95))
    rng = np.random.default_rng(0)
    result: dict = {"note": "post hoc, not part of the plan", "auc": {}}
    pos_idx, neg_idx = np.flatnonzero(is_mel), np.flatnonzero(~is_mel)
    draws = defaultdict(list)
    for _ in range(2000):
        p = rng.choice(pos_idx, len(pos_idx))
        n = rng.choice(neg_idx, len(neg_idx))
        for name, s in scores.items():
            draws[name].append(auc(s[p], s[n]))
        draws["difference"].append(draws["version 3"][-1] - draws["version 1"][-1])
    for name, s in scores.items():
        result["auc"][name] = {
            "value": round(auc(s[pos_idx], s[neg_idx]), 4),
            "bootstrap_95": [round(float(np.quantile(draws[name], q)), 4) for q in (0.025, 0.975)],
        }
    result["auc_difference_bootstrap_95"] = [
        round(float(np.quantile(draws["difference"], q)), 4) for q in (0.025, 0.975)
    ]
    found = int((scores["version 3"][pos_idx] >= cut).sum())
    kept = int((scores["version 3"][neg_idx] < cut).sum())
    result["version_3_at_tuning_cut"] = {
        "cut": round(cut, 4),
        "melanoma_found": found,
        "melanoma_count": len(pos_idx),
        "melanoma_rate_95": [round(x, 4) for x in clopper_pearson(found, len(pos_idx), 0.95)],
        "benign_not_called": kept,
        "benign_count": len(neg_idx),
        "benign_rate_95": [round(x, 4) for x in clopper_pearson(kept, len(neg_idx), 0.95)],
    }
    args.result.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
