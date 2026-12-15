# Find which groups of cases got worse

Declared limits answer "did the groups I named stay within their limits?". They
cannot point at a group you did not think to name. `prediction-diff slices` searches every
group that your per-case metadata defines and reports the ones where the candidate
is shown to be less accurate than the baseline, while keeping the chance of any
false report at 5%.

## Run it

Add a CSV with a `case_id` column and any metadata you log per test case:

```csv
case_id,digit,ink,width
digits-97,4,312,6
digits-1337,2,288,7
```

```bash
prediction-diff slices policy.json predictions.csv metadata.csv --json groups.json
```

It prints a Markdown table and, with `--json`, the full result including the IDs of
the new errors in each group. `--fail-on-regression` makes the exit status 1 when any
group is found, for use as a CI gate.

## Example

[`examples/slice_finder.py`](../examples/slice_finder.py) retrains a digits
classifier after a data-cleaning step that drops faint training images. The
threshold was set too high and two thirds of the training images went. Overall
accuracy fell 4.2 points, which says something broke but not where. From three
logged columns (true digit, total ink, drawn width) the finder reports:

| Group | Cases | New errors | Fixed | Accuracy | Change (interval) |
| --- | ---: | ---: | ---: | --- | --- |
| width = 6 | 687 | 36 | 6 | 96.8% to 92.4% | −4.4 pts (−7.2 to −2.0) |
| digit = 1 | 91 | 17 | 1 | 96.7% to 79.1% | −17.6 pts (−30.9 to −6.6) |
| digit = 1 and width = 6 | 37 | 12 | 0 | 100.0% to 67.6% | −32.4 pts (−54.3 to −11.1) |
| ink < 285 and width = 6 | 154 | 14 | 2 | 93.5% to 85.7% | −7.8 pts (−16.1 to −1.1) |
| 285 <= ink < 312 | 224 | 14 | 2 | 97.8% to 92.4% | −5.4 pts (−11.3 to −0.8) |
| ink < 285 | 223 | 19 | 5 | 92.4% to 86.1% | −6.3 pts (−13.0 to −0.5) |

The digit 1, which is drawn with little ink, lost the most, and faint images lost
more than average. Run on the seed-rerun example instead, where the change is
training randomness only, it reports no group.

## How it decides

1. **List groups from the metadata alone.** Every value of every column, and every
   pair of values from two columns, with at least 20 cases. Numeric columns with
   more than 12 distinct values are split at their quartiles. The list is fixed
   before any prediction is looked at.
2. **Test each group.** Count new errors and fixes inside it. An exact one-sided
   McNemar test asks whether new errors outnumber fixes by more than chance.
3. **Correct for the search.** Tarone's method (Biometrics, 1990): a group with *d*
   changed answers can never reach a p-value below 0.5<sup>*d*</sup>, so groups
   that could not be significant are not counted. This keeps the familywise error
   at 5% and is never less powerful than Bonferroni.
4. **Report** each group found with its accuracy change and a Tango score interval
   at the same familywise level.

Settings: `--alpha` (default 0.05), `--min-support` (20), `--max-depth` (1 or 2),
`--numeric-bins` (4). Cases are treated as independent; duplicated or correlated
cases make the result too optimistic.

## Benchmark

[`examples/slice_benchmark.py`](../examples/slice_benchmark.py) uses the 1,969 real
Banking77 test messages, their labels and the real baseline predictions, with five
metadata columns derived from the text (word count, has a digit, ends with a
question mark, first word, intent): 197 groups. The candidate is simulated so the
truth is known. In *null* runs the candidate differs from the baseline on about 4%
of cases with no group truly worse. In *planted* runs one group is also given a real
regression: each case the baseline got right is made wrong with probability 20% or
40%. A reported group that shares no case with the planted group is a false report.
1,000 runs per row ([results](assets/slice-benchmark.json)).

**Runs with at least one false report** (lower is better):

| Scenario | This tool | Bonferroni | No correction | Observed drop ≥ 5 pts |
| --- | ---: | ---: | ---: | ---: |
| Nothing changed | 1.4% | 0.1% | 35.5% | 100% |
| One intent (37 cases), 40% | 0.0% | 0.0% | 7.2% | 100% |
| Messages with a digit (46 cases), 40% | 0.8% | 0.2% | 24.9% | 100% |
| Shortest 10% of messages (196 cases), 40% | 0.4% | 0.2% | 23.0% | 85.0% |

**Runs where the planted group was found** (higher is better):

| Scenario | This tool | Bonferroni | No correction | Observed drop ≥ 5 pts |
| --- | ---: | ---: | ---: | ---: |
| One intent, 20% | 10.8% | 1.9% | 67.2% | 98.7% |
| One intent, 40% | 80.8% | 51.3% | 99.1% | 100% |
| Messages with a digit, 20% | 28.8% | 8.1% | 82.2% | 99.7% |
| Messages with a digit, 40% | 92.3% | 73.4% | 99.9% | 100% |
| Shortest 10%, 20% | 98.8% | 95.9% | 99.9% | 100% |

The observed-drop rule, a point-estimate threshold like those slice dashboards use, finds every
planted group but also reports about 10 groups that did not get worse in every run
where nothing changed. No correction reports at least one false group in a third of
those runs. This tool keeps false reports under 5% in every scenario and finds far
more real regressions than Bonferroni, most clearly for small groups. Small groups
with mild regressions (37 cases, 20%) are usually missed: there are too few changed
answers to tell them from chance, and the tool says nothing rather than guess.

The "shortest 10%" group is not one of the metadata values; it is found through the
word-count quartile that contains it.

## Related tools

Slice-finding tools such as SliceFinder (Chung et al., 2019), SliceLine (Sagadeeva
and Boehm, 2021) and Domino (Eyuboglu et al., 2022) look for groups where one model
is weak. They rank groups by error size and, apart from SliceFinder's
false-discovery option, do not bound false reports. This tool asks a narrower
question, where one release is worse than another on the same cases, and makes the
false-report rate the default guarantee.
