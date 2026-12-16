"""How does prediction-diff discover compare with Domino and error-cluster k-means?

Carries out docs/group-search-comparison.md. Same semi-synthetic benchmark as
examples/discover_benchmark.py (1,969 real Banking77 messages and baseline
predictions, simulated candidate, the same seed and conditions), with three more
group searches run on the same runs and the same 128-dimension text embedding:

* ``discover``: this tool, defaults (error rate held at 5% per run).
* ``domino``: the Domino mixture model (Eyuboglu et al., ICLR 2022), with
  DominoSlicer's defaults: PCA to 128 dimensions, 25 diagonal components,
  "confusion" start, both label weights 1. Label = the baseline was right;
  prediction = the candidate was right. Reported group: the members of the
  top-ranked component (DominoSlicer's ranking) among those where the candidate
  is right less often than the baseline. Domino has no stopping rule, so it
  reports a group in every run.
* ``kmeans``: error-cluster k-means, a simple baseline: k-means (k = 25, scikit-learn
  defaults) on the
  same embedding; reported group = the cluster with the most new errors minus new
  fixes, if that is above zero.
* ``domino_tested`` and ``kmeans_tested``: each fitted on a random half of the
  cases; its top group is then tested on the other half with a one-sided sign test
  (new errors against new fixes, p <= 0.05) and reported only if it passes.

Scoring is examples/discover_benchmark.py's: a reported group that shares no case
with the planted group is a false report, and the planted group is found when a
reported group has at least half of its new errors inside it.

    python examples/group_search_comparison.py --runs 500 --jobs 5 \
        --out docs/assets/group-search-comparison.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parent))
from discover_benchmark import hidden_groups, score  # noqa: E402
from slice_benchmark import load, simulate  # noqa: E402
from third_party.domino_mixture import DominoMixture  # noqa: E402

from prediction_diff.discover import _unit_rows, discover_regressed_groups, text_embeddings

METHODS = ("discover", "domino", "kmeans", "domino_tested", "kmeans_tested")
COMPONENTS = 25


def domino_groups(x: np.ndarray, before: np.ndarray, after: np.ndarray, fit: np.ndarray, seed: int):
    """DominoSlicer.fit on the rows ``fit``; components ranked as DominoSlicer ranks them."""
    pca = PCA(n_components=min(128, x.shape[1])).fit(x[fit])
    z = pca.transform(x[fit])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = DominoMixture(
            n_components=COMPONENTS,
            covariance_type="diag",
            init_params="confusion",
            max_iter=100,
            confusion_noise=1e-3,
            y_log_likelihood_weight=1,
            y_hat_log_likelihood_weight=1,
            random_state=seed,
        ).fit(z, before[fit].astype(int), after[fit].astype(float))
    order = (-np.abs((model.y_hat_probs - model.y_probs).max(axis=1))).argsort()
    worse = [k for k in order if model.y_hat_probs[k, 1] < model.y_probs[k, 1]]

    def assign(rows: np.ndarray) -> np.ndarray:
        prob = model.predict_proba(
            pca.transform(x[rows]), before[rows].astype(int), after[rows].astype(float)
        )
        return prob.argmax(axis=1)

    return worse, assign


def kmeans_groups(x: np.ndarray, net: np.ndarray, fit: np.ndarray, seed: int):
    model = KMeans(n_clusters=COMPONENTS, random_state=seed).fit(x[fit])
    totals = np.bincount(model.labels_, weights=net[fit], minlength=COMPONENTS)
    worse = [k for k in np.argsort(-totals, kind="stable") if totals[k] > 0]
    return worse, lambda rows: model.predict(x[rows])


def sign_test(negative: int, positive: int) -> bool:
    if negative + positive == 0:
        return False
    return binomtest(negative, negative + positive, 0.5, alternative="greater").pvalue <= 0.05


def run_condition(job: tuple) -> dict:
    (name, kind, rate), runs, base_seed, cache = job
    done: dict[int, dict] = {}
    log = cache / f"{name}-{rate}.jsonl" if cache else None
    if log and log.exists():  # each run is saved, so a stopped job resumes
        for line in log.read_text().splitlines():
            entry = json.loads(line)
            done[entry["run"]] = entry["scores"]
    expected, baseline, texts = load()
    labels = sorted(set(expected.values()))
    keys = sorted(texts)
    x = _unit_rows(text_embeddings([texts[k] for k in keys]))
    embeddings = dict(zip(keys, x.tolist(), strict=True))
    intents, words = hidden_groups(texts, expected)
    word_names = sorted(words)
    started = time.time()
    rng = random.Random(f"{base_seed}:{name}:{rate}")
    tallies = {m: {"false": 0, "found": 0} for m in METHODS}
    for run in range(runs):
        if kind == "intent":
            planted = rng.choice(intents)
        elif kind == "word":
            planted = words[rng.choice(word_names)]
        else:
            planted = frozenset()
        negative, positive = simulate(expected, baseline, labels, planted, rate, rng)
        if run in done:
            for method, (false, hit) in done[run].items():
                tallies[method]["false"] += false
                tallies[method]["found"] += hit
            continue
        first = dict(baseline)
        second = {}
        for key, truth in expected.items():
            if key in negative:
                first[key], second[key] = truth, "__wrong__"
            elif key in positive:
                first[key], second[key] = "__wrong__", truth
            else:
                second[key] = first[key]
        found = discover_regressed_groups(expected, first, second, embeddings)["regressed_groups"]
        before = np.array([first[k] == expected[k] for k in keys])
        after = np.array([second[k] == expected[k] for k in keys])
        net = after.astype(int) * -1 + before.astype(int)  # 1 new error, -1 new fix
        seed = run  # separate from rng, so the simulated runs match discover_benchmark.py
        everyone = np.arange(len(keys))
        half = np.random.default_rng(seed).permutation(len(keys))
        fit_rows, test_rows = np.sort(half[: len(keys) // 2]), np.sort(half[len(keys) // 2 :])
        reported = {"discover": [frozenset(g["case_ids"]) for g in found]}
        for method, build in (
            ("domino", partial(domino_groups, x, before, after, seed=seed)),
            ("kmeans", partial(kmeans_groups, x, net, seed=seed)),
        ):
            worse, assign = build(everyone)
            member = assign(everyone) == worse[0] if worse else None
            reported[method] = (
                [frozenset(k for k, m in zip(keys, member, strict=True) if m)] if worse else []
            )
            # Held-out version: fit on one half, test the top group on the other.
            worse_half, assign_half = build(fit_rows)
            reported[f"{method}_tested"] = []
            if worse_half:
                top = worse_half[0]
                held = test_rows[assign_half(test_rows) == top]
                n_new = int((net[held] == 1).sum())
                n_fix = int((net[held] == -1).sum())
                if sign_test(n_new, n_fix):
                    member = assign_half(everyone) == top
                    reported[f"{method}_tested"] = [
                        frozenset(k for k, m in zip(keys, member, strict=True) if m)
                    ]
        scores = {}
        for method, groups in reported.items():
            false, hit = score(groups, planted, negative)
            scores[method] = [bool(false), bool(hit)]
            tallies[method]["false"] += false
            tallies[method]["found"] += hit
        if log:
            with log.open("a") as handle:
                handle.write(json.dumps({"run": run, "scores": scores}) + "\n")
        if run % 50 == 49:
            print(name, rate, run + 1, f"{time.time() - started:.0f}s", flush=True)
    row = {"condition": name, "rate": rate, "runs": runs}
    for method, t in tallies.items():
        row[method] = {
            "false_report_runs": t["false"] / runs,
            "found": t["found"] / runs if kind else None,
        }
    print(json.dumps(row), f"{time.time() - started:.0f}s", flush=True)
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--cache", type=Path, help="folder for per-run results, to resume")
    args = parser.parse_args()
    conditions = [("null", None, 0.0)] + [
        (kind, kind, rate) for kind in ("intent", "word") for rate in (0.4, 0.6)
    ]
    if args.cache:
        args.cache.mkdir(parents=True, exist_ok=True)
    jobs = [(c, args.runs, args.seed, args.cache) for c in conditions]
    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(run_condition, jobs))
    if args.out:
        args.out.write_text(json.dumps({"seed": args.seed, "results": results}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
