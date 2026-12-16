# How the group search compares with Domino and error-cluster k-means

## Plan

Fixed on 16 December 2026, before the comparison was run. The script is
[`examples/group_search_comparison.py`](../examples/group_search_comparison.py).

**Question.** When one group of inputs got worse after an update and no logged
column names it, how often does `prediction-diff discover` find it, and how often
does it raise a false alarm, compared with the best-known published slice
discovery method and with a simple baseline?

**Comparable.** Domino (Eyuboglu et al., "Domino: Discovering Systematic Errors
with Cross-Modal Embeddings", ICLR 2022), the method that the slice discovery
literature most often uses as its reference. Its released package (0.1.5) pins
scikit-learn 0.24.2 and torch, so it cannot be installed beside this project. Its
mixture model is copied into
[`examples/third_party/domino_mixture.py`](../examples/third_party/domino_mixture.py)
(Apache 2.0) with only the changes current scikit-learn needs, each marked. On
a random test input and seed it gives the same slice memberships as the original
under scikit-learn 0.24.2 (largest difference 1e-14, checked before this plan).
DominoSlicer's own steps (PCA, then the mixture, then ranking components) are
reproduced in the script with its default settings.

**Simple baseline.** Error-cluster k-means: k-means with 25 clusters on the same
embedding, reporting the cluster with the most new errors minus new fixes.

**Data and simulation.** Exactly those of
[`examples/discover_benchmark.py`](../examples/discover_benchmark.py): 1,969 real
Banking77 messages and baseline predictions, a simulated candidate with about 4%
churn, and in planted runs one hidden intent or one content word whose correct
answers are broken with probability 0.4 or 0.6. The same seed gives the same
simulated runs, so `discover`'s results here repeat that benchmark's first runs.
All methods use the same 128-dimension text embedding.

**How Domino is pointed at an update.** Domino looks for slices where one model's
predictions disagree with the labels. Here its label is "the baseline was right"
and its prediction is "the candidate was right", so a slice where the candidate is
right less often than the baseline is a slice that got worse. Its report is the
top-ranked such component.

**Two ways to run Domino and k-means.** As published, neither has a stopping
rule: each reports a group in every run, so each also reports one when nothing got
worse. Each is also run with a held-out check: fitted on a random half of the
cases, with its top group reported only if, on the other half, that group's new
errors outnumber its new fixes (one-sided sign test, p ≤ 0.05).

**Measures.** For each method, over 500 runs per condition: the share of runs
with a false report (a reported group that shares no case with the planted one;
in no-change runs, any report), and the share of planted runs in which the
planted group was found (a reported group with at least half of its new errors
inside it). These are the benchmark's existing definitions.

**Rank.** Methods are ranked by how often they find the planted group, among
methods whose false-report rate in no-change runs is within 5%. Methods without
a stopping rule are ranked separately, and their false-report rate is stated
next to their finding rate.

**What this cannot show.** The candidate is simulated, the data is one text
dataset, and the embedding is the tool's built-in TF-IDF one. Domino was built
for one model's errors on images with a cross-modal embedding, not for a change
between two models, so this tests one fair adaptation of it, not every use.

## Result

Run on 16 December 2026: 500 runs per condition, seed 20261214
([data](assets/group-search-comparison.json)). The comparison script gained one
change after the plan was fixed, before the run finished: it saves each run's
scores so that a stopped job resumes (tooling only; what is computed did not
change).

**Share of runs with a false report** (in no-change runs, any report):

| Condition | discover | Domino | k-means | Domino, held-out check | k-means, held-out check |
| --- | --- | --- | --- | --- | --- |
| Nothing got worse | 2.0% | 100% | 100% | 0.0% | 0.4% |
| One intent, 40% of right answers broken | 0.8% | 20.6% | 11.8% | 0.0% | 0.0% |
| One intent, 60% | 0.2% | 9.2% | 4.0% | 0.0% | 0.0% |
| One word, 40% | 0.0% | 10.8% | 3.2% | 0.0% | 0.2% |
| One word, 60% | 0.0% | 3.2% | 2.6% | 0.0% | 0.0% |

**Share of planted runs in which the planted group was found:**

| Condition | discover | Domino | k-means | Domino, held-out check | k-means, held-out check |
| --- | --- | --- | --- | --- | --- |
| One intent, 40% | 45.6% | 72.8% | 75.8% | 2.6% | 11.4% |
| One intent, 60% | 73.2% | 89.0% | 90.8% | 4.8% | 30.0% |
| One word, 40% | 64.2% | 82.8% | 67.8% | 6.8% | 23.4% |
| One word, 60% | 84.6% | 93.8% | 79.4% | 12.8% | 31.8% |

**Rank.** Among the methods that keep false reports within 5% when nothing got
worse, `discover` ranks first in all four planted conditions, finding the group
2 to 18 times as often as Domino or k-means with a held-out check. Ranked without
that requirement, it is last of three in three conditions and second in one: Domino and k-means, which always name a group, name the planted
one more often (73% to 94%), but they also name a group in every run where
nothing got worse, and a wrong group in up to 21% of planted runs.

So the trade is explicit. Domino is the better tool for exploring a model that is
known to have a problem. When the question is whether an update made any group
worse, and "no" must be a possible answer, `discover` is the only one of these
that both finds groups often and stays quiet when nothing changed.

The `discover` column differs slightly from the published
[benchmark](find-groups-without-metadata.md#benchmark) (for example 73.2% against
74.2% for one intent at 60%), although the seed and conditions are the same.
The cause is the number of threads the linear algebra library uses: this run used
one, and the published benchmark used the default. Rerunning the published
benchmark's first 40 runs per condition with one thread gave exactly this run's
`discover` results (for example 42.5% against 40.0% with the default for one
intent at 40%). Tiny rounding differences between thread counts can move a case
from one k-means cell to another, so `discover`'s findings are repeatable on one
machine and setting but can differ slightly between them. That is a limit of the
tool, now stated here and in the trust report.

**Limits.** One text dataset, a simulated candidate and the tool's own TF-IDF
embedding, which suits `discover`'s neighbourhood groups. Domino was built for
image models with cross-modal embeddings, and the held-out check halves the data
each method can use, which is one way to give Domino a stopping rule but not the
only one. 500 runs give each rate a simulation error of up to about 2 points.
