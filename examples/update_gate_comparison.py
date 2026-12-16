"""How does Prediction Diff's release decision compare with other update gates?

Carries out docs/update-gate-comparison.md. Each simulated release has 3,700 test
cases in ten disjoint groups (two each of 50, 100, 200, 500 and 1,000 cases) and a
limit on the whole set: no group, and not the whole set, may lose more than 2
accuracy points. Every method sees the same simulated releases and gives one
decision per release: go (ship) or not.

* ``prediction_diff``: this tool's ``add_limit_evidence`` (Tango score interval
  per limit, Bonferroni-simultaneous at 95%); go when every limit is met.
* ``nemo_gate``: NeMo Evaluator 0.3.0's ``nel gate`` rule, one benchmark per group
  plus one for all cases, all ``critical``, ``max_drop`` 0.02, metric ``pass@1``.
  Its own functions compute the paired-delta t interval and apply the threshold;
  go when every benchmark passes. A fidelity check runs the real ``gate_runs`` on
  written result bundles for the first releases of each condition.
* ``rift``: rift-eval 1.0.0's ``compare_runs`` on all cases (exact McNemar); go
  unless the drop is significant at 0.05, which is when ``rift diff`` exits 1.
* ``threshold``: a point-estimate change threshold as in MLflow's
  ``MetricThreshold`` and TensorFlow Model Analysis change thresholds,
  re-implemented from their documentation; go when every observed drop is at
  most 2 points.

Secondary variants, reported but not ranked: ``nemo_gate_bonferroni`` (NeMo's
interval at the same Bonferroni level as Prediction Diff, a setting the tool does
not offer) and ``rift_subgroups`` (rift's per-group McNemar tests with its
Benjamini-Hochberg helper; go unless any group or the whole set shows a
significant drop).

Needs prediction-diff, nemo-evaluator==0.3.0 and rift-eval==1.0.0 (Python 3.12):

    python examples/update_gate_comparison.py --runs 2000 --jobs 6 \
        --out docs/assets/update-gate-comparison.json
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from prediction_diff.release_compare import add_limit_evidence

SIZES = [50, 50, 100, 100, 200, 200, 500, 500, 1000, 1000]
BASELINE_ACCURACY = 0.85
MAX_DROP = 0.02
SEED = 20261216

# Each condition: flip probabilities (right->wrong, wrong->right) for the other
# groups, and optionally one harmed group (index into SIZES) with its own.
CONDITIONS = {
    "null_churn": {"rest": (0.03, 0.03), "harmed": None},
    "null_low_churn": {"rest": (0.005, 0.005), "harmed": None},
    "harm_50_low_churn": {"rest": (0.005, 0.005), "harmed": (0, (0.05, 0.0))},
    "harm_200_low_churn": {"rest": (0.005, 0.005), "harmed": (4, (0.05, 0.0))},
    "harm_1000_churn": {"rest": (0.03, 0.03), "harmed": (8, (0.06, 0.03))},
    "harm_50_churn": {"rest": (0.03, 0.03), "harmed": (0, (0.08, 0.03))},
}
NULL = ["null_churn", "null_low_churn"]
HARM = [name for name in CONDITIONS if name not in NULL]
RANKED = ["prediction_diff", "nemo_gate", "rift", "threshold"]
VARIANTS = ["nemo_gate_bonferroni", "rift_subgroups"]


def simulate(rng: np.random.Generator, condition: dict) -> tuple[np.ndarray, np.ndarray, list]:
    """Baseline and candidate correctness (0/1) per case, and the group index lists."""
    base, cand, groups, start = [], [], [], 0
    for index, size in enumerate(SIZES):
        harmed = condition["harmed"]
        right_to_wrong, wrong_to_right = (
            harmed[1] if harmed and harmed[0] == index else condition["rest"]
        )
        # Cells: both right, right->wrong, wrong->right, both wrong.
        cells = [
            BASELINE_ACCURACY - right_to_wrong,
            right_to_wrong,
            wrong_to_right,
            1 - BASELINE_ACCURACY - wrong_to_right,
        ]
        draw = rng.choice(4, size=size, p=cells)
        base.append(np.isin(draw, (0, 1)).astype(int))
        cand.append(np.isin(draw, (0, 2)).astype(int))
        groups.append(list(range(start, start + size)))
        start += size
    return np.concatenate(base), np.concatenate(cand), groups


def limits(groups: list, total: int) -> list[tuple[str, list[int]]]:
    return [(f"group_{i}", g) for i, g in enumerate(groups)] + [("all", list(range(total)))]


def prediction_diff_go(base, cand, named) -> bool:
    rows = []
    for name, idx in named:
        b, c = base[idx], cand[idx]
        rows.append(
            {
                "name": name,
                "count": len(idx),
                "regressed_case_ids": [str(i) for i in np.flatnonzero((b == 1) & (c == 0))],
                "improved_case_ids": [str(i) for i in np.flatnonzero((b == 0) & (c == 1))],
                "maximum_accuracy_drop": MAX_DROP,
                "baseline_accuracy": float(b.mean()),
                "candidate_accuracy": float(c.mean()),
            }
        )
    summary = add_limit_evidence(rows)
    return len(summary["met"]) == len(rows)


def nemo_status(base, cand, idx, confidence: float = 0.95) -> str:
    from nemo_evaluator.config.gate_policy import Direction, ResolvedBenchmarkPolicy, Tier
    from nemo_evaluator.engine.gate import (
        BenchmarkGateResult,
        _apply_thresholds,
        _paired_delta_ci,
    )

    policy = ResolvedBenchmarkPolicy(
        tier=Tier.critical,
        max_drop=MAX_DROP,
        max_relative_drop=None,
        relative_guard_below=None,
        metric="pass@1",
        direction=Direction.higher_is_better,
    )
    b, c = base[idx].astype(float), cand[idx].astype(float)
    result = BenchmarkGateResult(tier="critical", max_drop_threshold=MAX_DROP)
    result.baseline_score = round(float(b.mean()), 6)
    result.candidate_score = round(float(c.mean()), 6)
    deltas = list(c - b)
    result.delta = round(float(np.mean(deltas)), 6)
    lower, upper = _paired_delta_ci(deltas, confidence=confidence)
    result.delta_ci_lower, result.delta_ci_upper = lower, upper
    _apply_thresholds(result, policy, allow_point_estimate=False)
    return result.status


def nemo_go(base, cand, named, confidence: float = 0.95) -> bool:
    return all(nemo_status(base, cand, idx, confidence) == "PASS" for _, idx in named)


def nemo_gate_runs_go(base, cand, named) -> bool:
    """The real `nel gate` path: write bundles and results.jsonl, run gate_runs."""
    from nemo_evaluator.config.gate_policy import GatePolicy
    from nemo_evaluator.engine.gate import gate_runs

    policy = GatePolicy.model_validate(
        {
            "defaults": {"tier": "critical", "max_drop": MAX_DROP, "metric": "pass@1"},
            "benchmarks": {name: {} for name, _ in named},
        }
    )
    with tempfile.TemporaryDirectory() as tmp:
        for side, values in (("baseline", base), ("candidate", cand)):
            for name, idx in named:
                folder = Path(tmp, side, name)
                folder.mkdir(parents=True)
                Path(folder, "eval-0.json").write_text(
                    json.dumps({"run_id": side, "benchmark": {"name": name, "scores": {}}})
                )
                Path(folder, "results.jsonl").write_text(
                    "".join(
                        json.dumps({"problem_idx": k, "repeat": 0, "reward": int(values[i])}) + "\n"
                        for k, i in enumerate(idx)
                    )
                )
        report = gate_runs(Path(tmp, "baseline"), Path(tmp, "candidate"), policy)
    return report.verdict == "GO"


def rift_go(base, cand) -> bool:
    from rift.comparator import compare_runs

    drift = compare_runs(list(base), list(cand), "baseline", "candidate", "release")
    return not (drift.significant and drift.delta < 0)


def rift_subgroups_go(base, cand, named) -> bool:
    from rift.comparator import _mcnemar_exact, benjamini_hochberg

    p_values, deltas = [], []
    for _, idx in named:
        b, c = base[idx].astype(float), cand[idx].astype(float)
        p_values.append(_mcnemar_exact(b, c))
        deltas.append(float(c.mean() - b.mean()))
    _, rejected = benjamini_hochberg(p_values, alpha=0.05)
    return not any(r and d < 0 for r, d in zip(rejected, deltas, strict=True))


def threshold_go(base, cand, named) -> bool:
    return all(base[idx].mean() - cand[idx].mean() <= MAX_DROP + 1e-12 for _, idx in named)


def run_condition(c_index: int, cname: str, runs: int, fidelity: int, seed: int) -> tuple:
    condition = CONDITIONS[cname]
    total = sum(SIZES)
    bonferroni = 1 - 0.05 / (len(SIZES) + 1)
    rng = np.random.default_rng([seed, c_index])
    counts = {m: 0 for m in RANKED + VARIANTS}
    agree = 0
    started = time.time()
    for r in range(runs):
        base, cand, groups = simulate(rng, condition)
        named = limits(groups, total)
        decisions = {
            "prediction_diff": prediction_diff_go(base, cand, named),
            "nemo_gate": nemo_go(base, cand, named),
            "rift": rift_go(base, cand),
            "threshold": threshold_go(base, cand, named),
            "nemo_gate_bonferroni": nemo_go(base, cand, named, bonferroni),
            "rift_subgroups": rift_subgroups_go(base, cand, named),
        }
        for m, go in decisions.items():
            counts[m] += go
        if r < fidelity:
            agree += nemo_gate_runs_go(base, cand, named) == decisions["nemo_gate"]
    print(cname, f"{time.time() - started:.0f}s", file=sys.stderr, flush=True)
    return cname, counts, agree


def run(runs: int, fidelity: int, seed: int = SEED, jobs: int = 1) -> dict:
    out: dict = {"conditions": {}, "fidelity": {}}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = [
            pool.submit(run_condition, i, name, runs, fidelity, seed)
            for i, name in enumerate(CONDITIONS)
        ]
        for future in futures:
            cname, counts, agree = future.result()
            out["conditions"][cname] = {
                "runs": runs,
                "go_rate": {m: counts[m] / runs for m in counts},
                "go_count": counts,
            }
            out["fidelity"][cname] = {"checked": min(fidelity, runs), "agree": agree}
    return out


def rank(result: dict) -> dict:
    cond = result["conditions"]
    worst_harm = {m: max(cond[c]["go_rate"][m] for c in HARM) for m in RANKED}
    null_go = {m: sum(cond[c]["go_rate"][m] for c in NULL) / len(NULL) for m in RANKED}
    eligible = sorted((m for m in RANKED if worst_harm[m] <= 0.05), key=lambda m: -null_go[m])
    rest = sorted((m for m in RANKED if worst_harm[m] > 0.05), key=lambda m: worst_harm[m])
    return {
        "worst_wrong_go_rate": worst_harm,
        "mean_null_go_rate": null_go,
        "eligible": eligible,
        "primary_order": eligible + rest,
        "order_ignoring_safety": sorted(RANKED, key=lambda m: -null_go[m]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=int, default=2000)
    parser.add_argument("--fidelity", type=int, default=25)
    parser.add_argument("--seed", type=int, default=SEED, help="change only for code checks")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.runs, args.fidelity, args.seed, args.jobs)
    result["rank"] = rank(result)
    result["setup"] = {
        "sizes": SIZES,
        "baseline_accuracy": BASELINE_ACCURACY,
        "max_drop": MAX_DROP,
        "seed": args.seed,
        "conditions": {
            k: {"rest": v["rest"], "harmed": v["harmed"]} for k, v in CONDITIONS.items()
        },
        "versions": {"nemo-evaluator": "0.3.0", "rift-eval": "1.0.0"},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
