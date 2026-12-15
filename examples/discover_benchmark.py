"""Can prediction-diff discover find a group that got worse when no metadata column names it?

Semi-synthetic benchmark on the 1,969 real Banking77 test messages, labels and
baseline predictions in examples/deployment_comparison, simulated exactly as in
examples/slice_benchmark.py (about 4% churn with the releases' roles swapped at
random, so no group is truly worse in null runs). In planted runs one hidden
group also loses accuracy: each case the baseline got right is made wrong with
probability ``rate``. Hidden groups are of two kinds, neither of which appears
in the metadata:

* ``intent``: every message of one intent chosen at random (about 25 messages);
* ``word``: every message containing one content word chosen at random among
  words found in 30 to 120 messages (for example "refund" or "apple").

Methods:

* ``discover``: this tool on the message texts (TF-IDF embedding), defaults;
* ``slices``: prediction-diff slices on what a team might log without the intent: word
  count, has a digit, ends with a question mark, first word (Tarone).

A reported group sharing no case with the planted group is a false report. The
planted group counts as found when some reported group has at least half of its
new errors inside the planted group.

    python examples/discover_benchmark.py --runs 200 --out docs/assets/discover-benchmark.json
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from slice_benchmark import load, simulate  # noqa: E402

from prediction_diff.discover import _unit_rows, discover_regressed_groups, text_embeddings
from prediction_diff.slice_finder import _upper_tail, enumerate_slices, tarone_threshold

STOP = set(
    "a an the i my me to is it of in on for and or can do how what why when this that was "
    "be have has with from you your are not at if there will get".split()
)


def surface_metadata(texts):
    rows = {}
    for key, text in texts.items():
        words = text.split()
        rows[key] = {
            "words": str(len(words)),
            "has_digit": "yes" if re.search(r"\d", text) else "no",
            "question": "yes" if text.rstrip().endswith("?") else "no",
            "first_word": words[0].lower().strip(",.?!") if words else "",
        }
    return rows


def hidden_groups(texts, expected):
    by_intent = {}
    for key, label in expected.items():
        by_intent.setdefault(label, set()).add(key)
    intents = [frozenset(v) for v in by_intent.values() if len(v) >= 20]
    by_word = {}
    for key, text in texts.items():
        for word in set(re.findall(r"[a-z']+", text.lower())):
            if word not in STOP and len(word) > 2:
                by_word.setdefault(word, set()).add(key)
    words = {w: frozenset(v) for w, v in by_word.items() if 30 <= len(v) <= 120}
    return intents, words


def slices_report(slices, negative, positive, alpha=0.05):
    counted = [(m, len(m & negative), len(m & positive)) for _, m in slices]
    threshold, _ = tarone_threshold([n + p for _, n, p in counted], alpha)
    return [m for m, n, p in counted if n + p and _upper_tail(n, n + p) <= threshold]


def score(reported, planted, negative):
    false = any(not (m & planted) for m in reported) if planted else bool(reported)
    found = bool(planted) and any(
        len(m & negative & planted) >= 0.5 * max(1, len(m & negative)) and m & negative & planted
        for m in reported
    )
    return false, found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    expected, baseline, texts = load()
    labels = sorted(set(expected.values()))
    vectors = _unit_rows(text_embeddings([texts[k] for k in sorted(texts)]))
    embeddings = dict(zip(sorted(texts), vectors.tolist(), strict=True))
    slices = enumerate_slices(surface_metadata(texts), min_support=20)
    intents, words = hidden_groups(texts, expected)
    word_names = sorted(words)
    conditions = [("null", None, 0.0)] + [
        (kind, kind, rate) for kind in ("intent", "word") for rate in (0.4, 0.6)
    ]
    results = []
    started = time.time()
    for name, kind, rate in conditions:
        rng = random.Random(f"{args.seed}:{name}:{rate}")
        tallies = {m: {"false": 0, "found": 0} for m in ("discover", "slices")}
        for _run in range(args.runs):
            if kind == "intent":
                planted = rng.choice(intents)
            elif kind == "word":
                planted = words[rng.choice(word_names)]
            else:
                planted = frozenset()
            negative, positive = simulate(expected, baseline, labels, planted, rate, rng)
            first = dict(baseline)
            second = {}
            for key, truth in expected.items():
                if key in negative:
                    first[key], second[key] = truth, "__wrong__"
                elif key in positive:
                    first[key], second[key] = "__wrong__", truth
                else:
                    second[key] = first[key]
            found = discover_regressed_groups(expected, first, second, embeddings)[
                "regressed_groups"
            ]
            reported = {
                "discover": [frozenset(g["case_ids"]) for g in found],
                "slices": slices_report(slices, negative, positive),
            }
            for method, groups in reported.items():
                false, hit = score(groups, planted, negative)
                tallies[method]["false"] += false
                tallies[method]["found"] += hit
        row = {"condition": name, "rate": rate, "runs": args.runs}
        for method, t in tallies.items():
            row[method] = {
                "false_report_runs": t["false"] / args.runs,
                "found": t["found"] / args.runs if kind else None,
            }
        results.append(row)
        print(json.dumps(row), f"{time.time() - started:.0f}s", flush=True)
    if args.out:
        args.out.write_text(json.dumps({"seed": args.seed, "results": results}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
