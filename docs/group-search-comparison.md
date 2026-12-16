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
