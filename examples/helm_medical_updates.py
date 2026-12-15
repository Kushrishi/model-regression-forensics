"""Vendor model updates on 1,089 medical MMLU questions, with a no-update control, from HELM's runs.

Carries out examples/helm_medical_updates/PROTOCOL.md.

    python examples/helm_medical_updates.py fetch OUT
    # then, for each folder P in OUT/updates and OUT/pooled_medqa:
    prediction-diff import P/policy.json P/predictions.csv P/report
    # and for each folder P in OUT/updates:
    prediction-diff import P/policy_subjects.json P/predictions.csv P/report_subjects
    prediction-diff discover P/policy.json P/predictions.csv \\
        --texts P/texts.csv --seed 0 --json P/discover.json
    python examples/helm_medical_updates.py summary OUT examples/helm_medical_updates/result.json

``fetch`` reads HELM's public run files from Google Cloud Storage (Apache 2.0).
MMLU (MIT), MedQA (MIT), MedMCQA (MIT) and HEAD-QA (MIT) question texts are
written to ``texts.csv`` for the group search only and are not committed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import string
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from prediction_diff.flip_metrics import clopper_pearson

ROOT = "https://storage.googleapis.com/crfm-helm-public/"
SUBJECTS = (
    "anatomy",
    "clinical_knowledge",
    "college_biology",
    "college_medicine",
    "medical_genetics",
    "professional_medicine",
)
# (HELM MMLU release, old snapshot, HELM MMLU release, new snapshot, kind), fixed in the protocol.
UPDATES = (
    ("v1.3.0", "openai_gpt-4o-2024-05-13", "v1.10.0", "openai_gpt-4o-2024-08-06", "update"),
    ("v1.4.0", "google_gemini-1.5-pro-001", "v1.10.0", "google_gemini-1.5-pro-002", "update"),
    ("v1.4.0", "google_gemini-1.5-flash-001", "v1.10.0", "google_gemini-1.5-flash-002", "update"),
    (
        "v1.2.0",
        "google_gemini-1.5-pro-preview-0409",
        "v1.4.0",
        "google_gemini-1.5-pro-001",
        "preview",
    ),
    (
        "v1.3.0",
        "google_gemini-1.5-flash-preview-0514",
        "v1.4.0",
        "google_gemini-1.5-flash-001",
        "preview",
    ),
)
# The same three updates in HELM Lite's MedQA runs (examples/helm_medqa_updates).
MEDQA_RELEASES = {
    "openai_gpt-4o-2024-05-13": ("v1.4.0", "v1.10.0"),
    "google_gemini-1.5-pro-001": ("v1.5.0", "v1.10.0"),
    "google_gemini-1.5-flash-001": ("v1.5.0", "v1.10.0"),
}
# No-update control: the same model and prompts stored in two MedHELM releases.
CONTROL_RELEASES = ("v3.0.0", "v4.0.0")
CONTROL_SCENARIOS = ("med_qa", "med_mcqa", "head_qa:language=en,category=None")
CONTROL_MODELS = (
    "anthropic_claude-3-5-sonnet-20241022",
    "anthropic_claude-3-7-sonnet-20250219",
    "google_gemini-1.5-pro-001",
    "google_gemini-2.0-flash-001",
    "meta_llama-3.3-70b-instruct",
    "openai_gpt-4o-2024-05-13",
    "openai_gpt-4o-mini-2024-07-18",
)
MAXIMUM_DROP = 0.01
SUBJECT_DROP = 0.05
NO_ANSWER = "no answer"


def get(path: str) -> object:
    with urllib.request.urlopen(ROOT + urllib.parse.quote(path), timeout=120) as response:
        return json.load(response)


def mmlu_run(release: str, model: str, subject: str) -> str:
    return (
        f"mmlu/benchmark_output/runs/{release}/mmlu:subject={subject},"
        f"method=multiple_choice_joint,model={model},eval_split=test,groups=mmlu_{subject}"
    )


def medqa_run(release: str, model: str) -> str:
    return f"lite/benchmark_output/runs/{release}/med_qa:model={model}"


def control_run(release: str, scenario: str, model: str) -> str:
    deployment = "stanfordhealthcare_" + model.split("_", 1)[1]
    return (
        f"medhelm/benchmark_output/runs/{release}/{scenario},model={model},"
        f"model_deployment={deployment}"
        if ":" in scenario
        else f"medhelm/benchmark_output/runs/{release}/{scenario}:model={model},"
        f"model_deployment={deployment}"
    )


def short(model: str) -> str:
    return model.split("_", 1)[1]


def load_run(run: str, prefix: str) -> dict:
    """Prompts, correct letters, texts and answers of one stored run, keyed by prefix + instance."""
    requests = get(f"{run}/display_requests.json")
    instances = get(f"{run}/instances.json")
    predictions = get(f"{run}/display_predictions.json")
    run_data: dict = {"prompt": {}, "expected": {}, "text": {}, "observed": {}, "runtime": {}}
    run_data["mismatches"] = 0
    for r in requests:
        prompt = json.dumps([r["request"].get("prompt"), r["request"].get("messages")])
        run_data["prompt"][prefix + r["instance_id"]] = hashlib.sha256(prompt.encode()).hexdigest()
    options = {}
    for item in instances:
        key = prefix + item["id"]
        letters = string.ascii_uppercase[: len(item["references"])]
        (run_data["expected"][key],) = [
            letters[k] for k, ref in enumerate(item["references"]) if "correct" in ref["tags"]
        ]
        options[key] = letters
        choices = " ".join(
            f"{letters[k]}. {ref['output']['text']}" for k, ref in enumerate(item["references"])
        )
        run_data["text"][key] = f"{item['input']['text']} {choices}"
    for item in predictions:
        key = prefix + item["instance_id"]
        text = item["predicted_text"].strip()
        observed = text if len(text) == 1 and text in options[key] else NO_ANSWER
        helm_right = item["stats"].get("exact_match")
        if helm_right is not None and bool(helm_right) != (observed == run_data["expected"][key]):
            run_data["mismatches"] += 1
        run_data["observed"][key] = observed
        run_data["runtime"][key] = item["stats"].get("inference_runtime")
    if set(run_data["observed"]) != set(run_data["expected"]):
        raise SystemExit(f"{run}: predictions do not cover the questions")
    return run_data


def load_subject(job: tuple[str, str, str]) -> dict:
    release, model, subject = job
    return load_run(mmlu_run(release, model, subject), f"{subject}/")


def merge(parts: list[dict]) -> dict:
    out: dict = {k: {} for k in ("prompt", "expected", "text", "observed", "runtime")}
    out["mismatches"] = 0
    for part in parts:
        for k in out:
            if k == "mismatches":
                out[k] += part[k]
            else:
                out[k].update(part[k])
    return out


def write_pair(folder: Path, old: dict, new: dict, label: str, subjects: dict | None) -> dict:
    if old["prompt"] != new["prompt"] or old["expected"] != new["expected"]:
        raise SystemExit(f"{folder.name}: prompts differ, so the pair is not eligible")
    folder.mkdir(parents=True, exist_ok=True)
    ids = sorted(old["expected"])
    cases = [{"case_id": k, "expected": old["expected"][k]} for k in ids]
    overall = {
        "name": f"all {len(ids):,} questions",
        "case_ids": ids,
        "maximum_accuracy_drop": MAXIMUM_DROP,
    }
    declared = {"candidate": label}
    policy = {"cases": cases, "slices": [overall], "declared_changes": declared}
    (folder / "policy.json").write_text(json.dumps(policy, indent=1) + "\n")
    if subjects is not None:
        slices = [
            {"name": name, "case_ids": sorted(members), "maximum_accuracy_drop": SUBJECT_DROP}
            for name, members in subjects.items()
        ]
        policy = {"cases": cases, "slices": slices, "declared_changes": declared}
        (folder / "policy_subjects.json").write_text(json.dumps(policy, indent=1) + "\n")
    with (folder / "predictions.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["release_id", "case_id", "observed"])
        for role, run_data in (("baseline", old), ("candidate", new)):
            writer.writerows((role, k, run_data["observed"][k]) for k in ids)
    with (folder / "texts.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case_id", "text"])
        writer.writerows((k, old["text"][k]) for k in ids)
    copied = all(
        old["runtime"][k] is not None and old["runtime"][k] == new["runtime"][k] for k in ids
    )
    provenance = {
        "questions": len(ids),
        "helm_exact_match_disagreements": old["mismatches"] + new["mismatches"],
        "copied": copied,
    }
    (folder / "provenance.json").write_text(json.dumps(provenance, indent=1) + "\n")
    return provenance


def fetch(args: argparse.Namespace) -> None:
    with ThreadPoolExecutor(8) as pool:
        for old_release, old, new_release, new, _kind in UPDATES:
            parts_old = list(pool.map(load_subject, [(old_release, old, s) for s in SUBJECTS]))
            parts_new = list(pool.map(load_subject, [(new_release, new, s) for s in SUBJECTS]))
            subjects = {
                s.replace("_", " "): set(p["expected"])
                for s, p in zip(SUBJECTS, parts_old, strict=True)
            }
            a, b = merge(parts_old), merge(parts_new)
            name = f"{short(old)}__{short(new)}"
            label = f"{short(new)} replaces {short(old)}"
            print(name, write_pair(args.out / "updates" / name, a, b, label, subjects))
            if old in MEDQA_RELEASES:
                medqa_old, medqa_new = MEDQA_RELEASES[old]
                qa_old = load_run(medqa_run(medqa_old, old), "medqa/")
                qa_new = load_run(medqa_run(medqa_new, new), "medqa/")
                pooled = write_pair(
                    args.out / "pooled_medqa" / name,
                    merge([a, qa_old]),
                    merge([b, qa_new]),
                    label,
                    None,
                )
                print(name, "with MedQA", pooled)
        jobs = [(s, m) for s in CONTROL_SCENARIOS for m in CONTROL_MODELS]

        def control(job: tuple[str, str]) -> tuple[str, dict]:
            scenario, model = job
            runs = [load_run(control_run(r, scenario, model), "") for r in CONTROL_RELEASES]
            name = f"{scenario.split(':')[0]}__{short(model)}"
            label = f"{short(model)} again, {CONTROL_RELEASES[1]}"
            return name, write_pair(args.out / "control" / name, runs[0], runs[1], label, None)

        for name, provenance in pool.map(control, jobs):
            print(name, provenance)


def exact_interval(k: int, n: int) -> list[float]:
    return list(clopper_pearson(k, n, 0.95))


def counts(folder: Path) -> dict:
    predicted: dict[str, dict[str, str]] = {}
    with (folder / "predictions.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            predicted.setdefault(row["case_id"], {})[row["release_id"]] = row["observed"]
    expected = {
        c["case_id"]: c["expected"]
        for c in json.loads((folder / "policy.json").read_text())["cases"]
    }
    n = len(predicted)
    changed = sum(p["baseline"] != p["candidate"] for p in predicted.values())
    newly_wrong = sum(p["baseline"] == expected[k] != p["candidate"] for k, p in predicted.items())
    return {
        "questions": n,
        "answers_changed": changed,
        "answers_changed_interval": exact_interval(changed, n),
        "newly_wrong": newly_wrong,
        "no_answer": {
            r: sum(p[r] == NO_ANSWER for p in predicted.values()) for r in ("baseline", "candidate")
        },
    }


def limit_row(folder: Path, report: str = "report") -> dict:
    candidate = json.loads((folder / report / "report.json").read_text())["candidate"]
    flips = candidate["paired_outcomes"]
    rows = []
    for limit in candidate["slices"]:
        rows.append(
            {
                "name": limit["name"],
                "baseline_accuracy": limit["baseline_accuracy"],
                "candidate_accuracy": limit["candidate_accuracy"],
                "accuracy_change_interval": limit["accuracy_change_interval"],
                "largest_drop_not_excluded": limit["largest_drop_not_excluded"],
                "evidence": limit["evidence"],
                "cases_to_decide": limit["cases_to_decide"],
            }
        )
    return {
        "accuracy_change": flips["accuracy_change"],
        "newly_right": flips["positive_flips"],
        "negative_flip_rate": flips["negative_flip_rate"],
        "negative_flip_rate_interval": flips["negative_flip_rate_interval"],
        "limits": rows,
    }


def summary(args: argparse.Namespace) -> None:
    control = []
    for scenario in CONTROL_SCENARIOS:
        for model in CONTROL_MODELS:
            folder = args.out / "control" / f"{scenario.split(':')[0]}__{short(model)}"
            provenance = json.loads((folder / "provenance.json").read_text())
            control.append(
                {
                    "scenario": scenario.split(":")[0],
                    "model": short(model),
                    **provenance,
                    **counts(folder),
                }
            )
    repeats = [c for c in control if not c["copied"]]
    pooled_changed = sum(c["answers_changed"] for c in repeats)
    pooled_questions = sum(c["questions"] for c in repeats)
    pooled_wrong = sum(c["newly_wrong"] for c in repeats)
    control_summary = {
        "repeats": len(control),
        "copied": len(control) - len(repeats),
        "answers_changed": pooled_changed,
        "questions": pooled_questions,
        "answers_changed_rate_interval": exact_interval(pooled_changed, pooled_questions)
        if repeats
        else None,
        "negative_flip_rate": pooled_wrong / pooled_questions if repeats else None,
        "negative_flip_rate_interval": exact_interval(pooled_wrong, pooled_questions)
        if repeats
        else None,
    }
    updates = []
    for old_release, old, new_release, new, kind in UPDATES:
        name = f"{short(old)}__{short(new)}"
        folder = args.out / "updates" / name
        provenance = json.loads((folder / "provenance.json").read_text())
        discover = json.loads((folder / "discover.json").read_text())
        row = {
            "baseline": short(old),
            "candidate": short(new),
            "kind": kind,
            "helm_releases": [old_release, new_release],
            **counts(folder),
            **limit_row(folder),
            "subject_limits": limit_row(folder, "report_subjects")["limits"],
            "groups_searched": discover["groups_enumerated"],
            "groups_testable": discover["groups_testable"],
            "groups_found_worse": len(discover["regressed_groups"]),
            "helm_exact_match_disagreements": provenance["helm_exact_match_disagreements"],
        }
        matched = [c for c in repeats if c["model"] == short(old)]
        reference = None
        if matched:
            k = sum(c["newly_wrong"] for c in matched)
            n = sum(c["questions"] for c in matched)
            reference = {
                "source": "same model",
                "newly_wrong": k,
                "questions": n,
                "interval": exact_interval(k, n),
            }
        elif repeats:
            reference = {
                "source": "all models",
                "newly_wrong": pooled_wrong,
                "questions": pooled_questions,
                "interval": control_summary["negative_flip_rate_interval"],
            }
        row["control"] = reference
        row["beyond_control"] = (
            None
            if reference is None
            else row["negative_flip_rate_interval"][0] > reference["interval"][1]
        )
        pooled_folder = args.out / "pooled_medqa" / name
        if pooled_folder.exists():
            row["with_medqa"] = {**counts(pooled_folder), **limit_row(pooled_folder)}
        updates.append(row)
    result = {
        "protocol": "examples/helm_medical_updates/PROTOCOL.md",
        "control": control_summary,
        "control_repeats": control,
        "updates": updates,
    }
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
