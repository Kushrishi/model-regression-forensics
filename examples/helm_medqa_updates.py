"""Compare published snapshot updates of five language models on MedQA, from HELM's own runs.

Carries out examples/helm_medqa_updates/PROTOCOL.md.

    python examples/helm_medqa_updates.py fetch OUT
    # then, for each pair folder P in OUT:
    prediction-diff import OUT/P/policy.json OUT/P/predictions.csv OUT/P/report
    prediction-diff discover OUT/P/policy.json OUT/P/predictions.csv \\
        --texts OUT/P/texts.csv --seed 0 --json OUT/P/discover.json
    python examples/helm_medqa_updates.py summary OUT examples/helm_medqa_updates/result.json

``fetch`` reads HELM Lite's public run files from Google Cloud Storage (Apache
2.0; MedQA questions are MIT-licensed). Question texts are written to
``texts.csv`` for the group search and are not committed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import string
import urllib.parse
import urllib.request
from pathlib import Path

BUCKET = "https://storage.googleapis.com/crfm-helm-public/lite/benchmark_output/runs/"
# (HELM release, old snapshot, HELM release, new snapshot), fixed in the protocol.
PAIRS = (
    ("v1.4.0", "openai_gpt-4o-2024-05-13", "v1.10.0", "openai_gpt-4o-2024-08-06"),
    ("v1.5.0", "google_gemini-1.5-pro-001", "v1.10.0", "google_gemini-1.5-pro-002"),
    ("v1.5.0", "google_gemini-1.5-flash-001", "v1.10.0", "google_gemini-1.5-flash-002"),
    ("v1.0.0", "anthropic_claude-2.0", "v1.0.0", "anthropic_claude-2.1"),
    ("v1.0.0", "anthropic_claude-instant-v1", "v1.0.0", "anthropic_claude-instant-1.2"),
)
MAXIMUM_DROP = 0.01
NO_ANSWER = "no answer"


def get(release: str, model: str, name: str) -> object:
    path = f"{release}/med_qa:model={model}/{name}"
    with urllib.request.urlopen(BUCKET + urllib.parse.quote(path), timeout=120) as response:
        return json.load(response)


def prompts(release: str, model: str) -> dict[str, str]:
    return {
        r["instance_id"]: hashlib.sha256(r["request"]["prompt"].encode()).hexdigest()
        for r in get(release, model, "display_requests.json")
    }


def short(model: str) -> str:
    return model.split("_", 1)[1]


def fetch(args: argparse.Namespace) -> None:
    for old_release, old, new_release, new in PAIRS:
        old_prompts, new_prompts = prompts(old_release, old), prompts(new_release, new)
        if old_prompts != new_prompts or len(old_prompts) != 1000:
            raise SystemExit(f"{old} -> {new}: prompts differ, so the pair is not eligible")
        instances = {i["id"]: i for i in get(old_release, old, "instances.json")}
        expected, texts = {}, {}
        for key, item in instances.items():
            letters = [
                string.ascii_uppercase[k]
                for k, ref in enumerate(item["references"])
                if "correct" in ref["tags"]
            ]
            (expected[key],) = letters
            options = " ".join(
                f"{string.ascii_uppercase[k]}. {ref['output']['text']}"
                for k, ref in enumerate(item["references"])
            )
            texts[key] = f"{item['input']['text']} {options}"
        folder = args.out / f"{short(old)}__{short(new)}"
        folder.mkdir(parents=True, exist_ok=True)
        rows, mismatches = [], 0
        roles = (("baseline", old_release, old), ("candidate", new_release, new))
        for role, release, model in roles:
            seen = set()
            for item in get(release, model, "display_predictions.json"):
                key = item["instance_id"]
                text = item["predicted_text"].strip()
                options = string.ascii_uppercase[: len(instances[key]["references"])]
                observed = text if len(text) == 1 and text in options else NO_ANSWER
                helm_right = item["stats"].get("exact_match")
                if helm_right is not None and bool(helm_right) != (observed == expected[key]):
                    mismatches += 1
                rows.append((role, key, observed))
                seen.add(key)
            if seen != set(instances):
                raise SystemExit(f"{model}: predictions do not cover the 1,000 questions")
        ids = sorted(instances)
        policy = {
            "cases": [{"case_id": k, "expected": expected[k]} for k in ids],
            "slices": [
                {
                    "name": "all 1,000 questions",
                    "case_ids": ids,
                    "maximum_accuracy_drop": MAXIMUM_DROP,
                }
            ],
            "declared_changes": {"candidate": f"{short(new)} replaces {short(old)}"},
        }
        (folder / "policy.json").write_text(json.dumps(policy, indent=1) + "\n")
        with (folder / "predictions.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["release_id", "case_id", "observed"])
            writer.writerows(rows)
        with (folder / "texts.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["case_id", "text"])
            writer.writerows((k, texts[k]) for k in ids)
        (folder / "provenance.json").write_text(
            json.dumps(
                {
                    "baseline": f"{old_release} {old}",
                    "candidate": f"{new_release} {new}",
                    "identical_prompts": len(old_prompts),
                    "helm_exact_match_disagreements": mismatches,
                },
                indent=1,
            )
            + "\n"
        )
        print(folder.name, "disagreements with HELM exact_match:", mismatches)


def summary(args: argparse.Namespace) -> None:
    pairs = []
    for old_release, old, new_release, new in PAIRS:
        folder = args.out / f"{short(old)}__{short(new)}"
        report = json.loads((folder / "report" / "report.json").read_text())
        candidate = report["candidate"]
        flips = candidate["paired_outcomes"]
        (limit,) = candidate["slices"]
        discover = json.loads((folder / "discover.json").read_text())
        provenance = json.loads((folder / "provenance.json").read_text())
        predicted: dict[str, dict[str, str]] = {}
        with (folder / "predictions.csv").open(newline="") as handle:
            for row in csv.DictReader(handle):
                predicted.setdefault(row["case_id"], {})[row["release_id"]] = row["observed"]
        changed = sum(p["baseline"] != p["candidate"] for p in predicted.values())
        no_answer = {
            role: sum(p[role] == NO_ANSWER for p in predicted.values())
            for role in ("baseline", "candidate")
        }
        pairs.append(
            {
                "baseline": short(old),
                "candidate": short(new),
                "helm_releases": [old_release, new_release],
                "questions": flips["case_count"],
                "baseline_accuracy": limit["baseline_accuracy"],
                "candidate_accuracy": limit["candidate_accuracy"],
                "accuracy_change": flips["accuracy_change"],
                "accuracy_change_interval": limit["accuracy_change_interval"],
                "largest_drop_not_excluded": limit["largest_drop_not_excluded"],
                "evidence": limit["evidence"],
                "cases_to_decide": limit["cases_to_decide"],
                "newly_wrong": flips["negative_flips"],
                "newly_right": flips["positive_flips"],
                "negative_flip_rate": flips["negative_flip_rate"],
                "negative_flip_rate_interval": flips["negative_flip_rate_interval"],
                "answers_changed": changed,
                "no_answer": no_answer,
                "groups_searched": discover.get("groups_enumerated"),
                "groups_found_worse": len(discover.get("regressed_slices", [])),
                "helm_exact_match_disagreements": provenance["helm_exact_match_disagreements"],
            }
        )
    result = {"protocol": "examples/helm_medqa_updates/PROTOCOL.md", "pairs": pairs}
    args.result.write_text(json.dumps(result, indent=1) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    stages = parser.add_subparsers(dest="stage", required=True)
    one = stages.add_parser("fetch")
    one.add_argument("out", type=Path)
    two = stages.add_parser("summary")
    two.add_argument("out", type=Path)
    two.add_argument("result", type=Path)
    args = parser.parse_args()
    {"fetch": fetch, "summary": summary}[args.stage](args)


if __name__ == "__main__":
    main()
