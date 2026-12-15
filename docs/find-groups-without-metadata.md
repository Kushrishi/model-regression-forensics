# Find groups that got worse without metadata

[`prediction-diff slices`](find-regressed-groups.md) searches the groups your metadata spells
out. A regression often sits in a group nobody logged: one kind of request, one
phrasing, one sort of image. `prediction-diff discover` looks for those groups among inputs
that are similar to each other, and keeps the same guarantee: the chance of
reporting any group that did not truly get worse is held at 5%.

## Run it

From the input texts (CSV with `case_id,text`, or JSON `{case_id: text}`):

```bash
pip install 'prediction-diff[discover]'   # adds NumPy
prediction-diff discover policy.json predictions.csv --texts inputs.csv --json groups.json
```

From your own embeddings, for images, audio or anything else (CSV with `case_id`
and one column per dimension, for example a sentence encoder's output or the
classifier's last hidden layer):

```bash
prediction-diff discover policy.json predictions.csv --embeddings embeddings.csv --describe-texts inputs.csv
```

It prints a Markdown table. For each group it gives the words that set it apart,
its most common expected labels, the change in accuracy with an interval, and in
the JSON every case and every new error, so you can read the examples and name
the group. `--fail-on-regression` makes the exit status 1 when a group is found.

## How it decides

1. **Embed.** Texts become TF-IDF vectors of words, word pairs and character
   3- to 5-grams, reduced to 128 dimensions with a truncated SVD. This needs no
   model download and gives the same result every time. Supplied embeddings are
   used as they are, centred and scaled to unit length.
2. **List groups of similar inputs from the embedding alone**, before any
   prediction is read: the cells of k-means clusterings with 8, 16, 32, 64 and 128
   clusters (cosine distance), and the 15, 25 and 40 nearest neighbours of every
   case. Duplicates are dropped, as are groups under 15 cases. On Banking77 this
   gives about 6,000 groups.
3. **Test and correct** exactly as `prediction-diff slices` does: an exact one-sided McNemar
   test per group, and Tarone's correction for the search. Most neighbourhoods
   contain too few changed answers to ever reach significance, so they do not
   weaken the correction.
4. **Merge** findings that overlap: a group more than half inside a stronger
   reported group is dropped.

Because the groups are fixed before the outcomes are looked at, the familywise
guarantee is the same as for metadata groups. Cases are treated as independent;
near-duplicate inputs make the result too optimistic.

## Benchmark

[`examples/discover_benchmark.py`](../examples/discover_benchmark.py) uses the
1,969 real Banking77 test messages, labels and baseline predictions, with the
candidate simulated exactly as in the [metadata benchmark](find-regressed-groups.md#benchmark).
The planted group is one a team would not have as a column: every message of one
intent (about 25 messages), or every message containing one content word found
in 30 to 120 messages (for example "refund"). Each case the baseline got right is
made wrong with probability 40% or 60%. `prediction-diff slices` is given the columns a team
might log without the intent: word count, has a digit, ends with a question
mark, first word. 500 runs per row ([results](assets/discover-benchmark.json)).

| Scenario | Found by `prediction-diff discover` | Found by `prediction-diff slices` on logged columns |
| --- | ---: | ---: |
| One intent, 40% | 45.0% | 0.8% |
| One intent, 60% | 74.2% | 3.6% |
| Messages with one word, 40% | 65.6% | 19.6% |
| Messages with one word, 60% | 84.0% | 45.6% |

**Runs with at least one false report:** 2.0% when nothing changed (`prediction-diff slices`
0.4%), and at most 0.6% in every planted scenario. A planted group counts as found
when a reported group has at least half of its new errors inside it.

When the regression follows a column you logged, `prediction-diff slices` is more powerful
and its groups are easier to name; use both. The TF-IDF embedding groups texts by
shared words and spellings, not meaning: two ways of asking the same thing with
different words can fall in different groups. A sentence encoder passed with
`--embeddings` removes that limit.

## Example on images

The [digits example](../examples/slice_finder.py) drops faint training images
before retraining. Run on the 64 raw pixel values of each test image, with no
metadata at all:

```bash
python examples/discover_digits.py examples/slice_finder /tmp/digits-embeddings.csv
prediction-diff discover examples/slice_finder/policy.json examples/slice_finder/predictions.csv \
    --embeddings /tmp/digits-embeddings.csv
```

it reports two groups: 65 images that are mostly 2s and 1s (14 new errors, 0
fixed) and 40 that are mostly 6s and 1s (12 new errors, 0 fixed). 1s make up 20%
and 45% of them, against about 10% of all test images; the 1 is the digit the
metadata search found had lost the most. The pixel search gets there without
being told which column to log, but its groups are less clean than "digit = 1",
and naming them takes a look at the examples.

## Related work

Domino (Eyuboglu et al., ICLR 2022) and LADDER (2024) discover groups where one
model errs, in cross-modal embeddings, and describe them in words. They rank
groups and do not bound false reports. `prediction-diff discover` asks the narrower release
question, where the candidate is worse than the baseline on the same cases, and
makes the false-report bound the default.
