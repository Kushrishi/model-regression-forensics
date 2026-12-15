"""Worked example: compare two versions of a search engine by per-query hits.

    python examples/search_outcomes.py OUT [--data data.tar.gz]

Uses SciFact (Wadden et al., EMNLP 2020; CC BY-NC 2.0): 5,183 paper abstracts
and 1,109 scientific claims from its train and dev splits, each with the
abstracts it cites. A query is a **hit** when a cited abstract is in the top 10.

* baseline: BM25 over title and abstract, lower-cased words, a short stop list.
* candidate, ``--change stemming`` (default): the same, plus Porter stemming
  ("mutations" and "mutation" match).
* candidate, ``--change short-index``: the baseline engine indexing only each
  abstract's title and first three sentences, a smaller and cheaper index.

The script downloads the data from the dataset's own S3 bucket (or reads
``--data``), checks its SHA-256, runs both engines and writes, into OUT:

* ``outcomes.csv``: case_id,baseline,candidate as hit or miss
* ``metadata.csv``: per-query columns fixed before any result was seen
  (claim_words, has_number, has_acronym, cited_abstracts, split)
* ``texts.csv``: the claim text, for ``prediction-diff discover`` (CC BY-NC 2.0; not
  committed to this repository)

Then, as in docs/pass-fail-outcomes.md::

    prediction-diff outcomes OUT/outcomes.csv OUT/inputs
    prediction-diff import OUT/inputs/policy.json OUT/inputs/predictions.csv OUT/report
    prediction-diff slices OUT/inputs/policy.json OUT/inputs/predictions.csv OUT/metadata.csv
    prediction-diff discover OUT/inputs/policy.json OUT/inputs/predictions.csv --texts OUT/texts.csv

Requires NumPy and NLTK (``pip install numpy nltk``); runs in about a minute.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import tarfile
import urllib.request
from collections import Counter
from pathlib import Path

URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
SHA256 = "11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be"
STOP = set(
    "a an the of in on and or to for with by is are was were be been as at from that this "
    "these those it its".split()
)
WORD = re.compile(r"[a-z0-9]+")
TOP = 10
CHANGES = {"stemming": {"stem": True}, "short-index": {"stem": False, "sentences": 3}}


def load(data: Path | None) -> tuple[list[dict], list[tuple[str, dict]]]:
    content = data.read_bytes() if data else urllib.request.urlopen(URL, timeout=60).read()
    if hashlib.sha256(content).hexdigest() != SHA256:
        raise SystemExit("SciFact archive SHA-256 does not match")
    with tarfile.open(fileobj=io.BytesIO(content)) as archive:

        def lines(name):
            member = archive.extractfile(f"data/{name}")
            return [json.loads(line) for line in member.read().decode().splitlines() if line]

        corpus = lines("corpus.jsonl")
        claims = [(split, c) for split in ("train", "dev") for c in lines(f"claims_{split}.jsonl")]
    return corpus, claims


def tokenizer(stem: bool):
    cache: dict[str, str] = {}
    stemmer = None
    if stem:
        from nltk.stem import PorterStemmer

        stemmer = PorterStemmer()

    def tokens(text: str) -> list[str]:
        words = [w for w in WORD.findall(text.lower()) if w not in STOP]
        if stemmer is not None:
            words = [cache.setdefault(w, stemmer.stem(w)) for w in words]
        return words

    return tokens


def bm25(corpus: list[dict], stem: bool, sentences: int | None = None, k1=0.9, b=0.4):
    import numpy as np

    tokens = tokenizer(stem)
    docs = [tokens(d["title"] + " " + " ".join(d["abstract"][:sentences])) for d in corpus]
    lengths = np.array([len(d) for d in docs], dtype=float)
    norm = k1 * (1 - b + b * lengths / lengths.mean())
    postings: dict[str, list[tuple[int, int]]] = {}
    for index, doc in enumerate(docs):
        for term, count in Counter(doc).items():
            postings.setdefault(term, []).append((index, count))
    n = len(docs)
    idf = {t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in postings.items()}
    ids = [d["doc_id"] for d in corpus]

    def search(query: str) -> list[int]:
        scores = np.zeros(n)
        for term in set(tokens(query)):
            for index, count in postings.get(term, ()):
                scores[index] += idf[term] * count * (k1 + 1) / (count + norm[index])
        order = np.lexsort((np.arange(n), -scores))[:TOP]
        return [ids[i] for i in order]

    return search


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--data", type=Path, help="Local copy of SciFact data.tar.gz")
    parser.add_argument(
        "--change",
        choices=sorted(CHANGES),
        default="stemming",
        help="stemming: add Porter stemming; short-index: index title and first 3 sentences only",
    )
    args = parser.parse_args()
    corpus, claims = load(args.data)
    engines = {
        "baseline": bm25(corpus, stem=False),
        "candidate": bm25(corpus, **CHANGES[args.change]),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    with (
        (args.out / "outcomes.csv").open("w", newline="") as o,
        (args.out / "metadata.csv").open("w", newline="") as m,
        (args.out / "texts.csv").open("w", newline="") as t,
    ):
        outcomes, metadata, texts = csv.writer(o), csv.writer(m), csv.writer(t)
        outcomes.writerow(["case_id", "baseline", "candidate"])
        metadata.writerow(
            ["case_id", "claim_words", "has_number", "has_acronym", "cited_abstracts", "split"]
        )
        texts.writerow(["case_id", "text"])
        for split, claim in claims:
            case = f"claim-{claim['id']}"
            cited = set(claim["cited_doc_ids"])
            text = claim["claim"]
            row = [case]
            for engine in engines.values():
                row.append("hit" if cited & set(engine(text)) else "miss")
            outcomes.writerow(row)
            metadata.writerow(
                [
                    case,
                    len(text.split()),
                    "yes" if re.search(r"\d", text) else "no",
                    "yes" if re.search(r"\b[A-Z][A-Za-z0-9-]*[A-Z0-9]\b", text) else "no",
                    len(cited),
                    split,
                ]
            )
            texts.writerow([case, text])
    print(f"wrote {len(claims)} queries to {args.out}")


if __name__ == "__main__":
    main()
